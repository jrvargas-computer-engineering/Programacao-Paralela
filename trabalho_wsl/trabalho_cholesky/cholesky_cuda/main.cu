/* Inversao de um lote de matrizes hermitianas definidas positivas por
 * Cholesky, versao CUDA 2: uma thread por matriz, com as matrizes intercaladas
 * na memoria da GPU para que as leituras de um warp sejam coalescidas.
 *
 * Uso: ./cholesky_cuda <entrada.bin> <resultados.csv> [saida.bin]
 *   entrada.bin:    lote gerado por ../cholesky_sequencial/gerar_matrizes
 *   resultados.csv: acrescenta uma linha
 *                   versao,n,matrizes,tempo_s,tempo_h2d_s,tempo_kernel_s,
 *                   tempo_d2h_s,tempo_transposicao_s,erro_max
 *                   (o cabecalho e escrito se o arquivo estiver vazio)
 *   saida.bin:      opcional, grava as inversas no mesmo formato da entrada
 *
 * As 3 etapas sao as funcoes de ../cholesky_sequencial/cholesky.c, compiladas
 * tambem para a GPU pela marca HD (__host__ __device__). Cada thread inverte
 * matrizes inteiras, percorrendo o lote com um grid-stride loop.
 *
 * O arquivo guarda cada matriz contigua. Na GPU o lote e transposto para que o
 * elemento (i, j) de todas as matrizes fique em posicoes vizinhas: threads
 * vizinhas, que tratam matrizes vizinhas, leem enderecos vizinhos.
 *
 * Nada e impresso na tela; erros vao para logs/erro_<data>_<hora>.log.
 * tempo_s = copia para a GPU + kernels (transposicoes e inversao) + copia de
 * volta (eventos CUDA). */
#include <stdio.h>
#include <stdlib.h>

/* Inclui o codigo-fonte (nao so o cabecalho): o kernel chama essas funcoes, e
 * sem compilacao separada (-rdc) elas precisam estar na mesma unidade. */
#include "cholesky.c"
#include "lote.h"

#define VERSAO "cuda_v2"

/* Threads por bloco: multiplo de 32 (tamanho do warp) */
#define THREADS_POR_BLOCO 256

/* Transposicao em ladrilhos de LADO x LADO elementos, com blocos de LADO x
 * LINHAS_LADRILHO threads */
#define LADO 32
#define LINHAS_LADRILHO 8

#define CUDA_CHECK(chamada)                                                  \
    do {                                                                     \
        cudaError_t erro_ = (chamada);                                       \
        if (erro_ != cudaSuccess) {                                          \
            log_erro("%s: %s (%s:%d)", #chamada, cudaGetErrorString(erro_),  \
                     __FILE__, __LINE__);                                    \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

/* Memoria da GPU: entrada, inversas, area de trabalho de cada thread do grid e
 * o indicador de matriz invalida */
typedef struct {
    cplx               *A;
    cplx               *inversas;
    cplx               *W;
    double             *inv_diag;
    unsigned long long *falha;
} memoria_gpu;

typedef struct {
    double h2d, kernel, d2h, transposicao;
} tempos_gpu;

/* ---------------------------------------------------------------------------
 * Kernels
 * ------------------------------------------------------------------------- */

/* saida = entrada transposta; entrada tem linhas x colunas elementos. Cada
 * bloco copia um ladrilho LADO x LADO para a memoria compartilhada lendo linhas
 * da entrada e o escreve lendo colunas do ladrilho: as leituras e as escritas na
 * memoria global sao em enderecos vizinhos. A coluna extra do ladrilho evita
 * que as threads de um warp caiam no mesmo banco da memoria compartilhada.
 * Os ladrilhos sao percorridos em grid-stride, entao qualquer grade serve. */
__global__ void transpoe(const cplx *entrada, cplx *saida, size_t linhas, size_t colunas) {
    __shared__ cplx ladrilho[LADO][LADO + 1];
    const size_t ladrilhos_x = (colunas + LADO - 1) / LADO;
    const size_t ladrilhos_y = (linhas + LADO - 1) / LADO;

    for (size_t ly = blockIdx.y; ly < ladrilhos_y; ly += gridDim.y) {
        for (size_t lx = blockIdx.x; lx < ladrilhos_x; lx += gridDim.x) {
            size_t col = lx * LADO + threadIdx.x;
            for (int k = threadIdx.y; k < LADO; k += LINHAS_LADRILHO) {
                size_t lin = ly * LADO + k;
                if (lin < linhas && col < colunas)
                    ladrilho[k][threadIdx.x] = entrada[lin * colunas + col];
            }
            __syncthreads();

            size_t lin_saida = lx * LADO;
            size_t col_saida = ly * LADO + threadIdx.x;
            for (int k = threadIdx.y; k < LADO; k += LINHAS_LADRILHO) {
                if (lin_saida + k < colunas && col_saida < linhas)
                    saida[(lin_saida + k) * linhas + col_saida] = ladrilho[threadIdx.x][k];
            }
            __syncthreads();
        }
    }
}

/* Cada thread inverte as matrizes m = t, t + passo, t + 2*passo, ... (grid-
 * stride loop), entao qualquer tamanho de grid cobre o lote inteiro. A e
 * inversas estao intercaladas: a matriz m comeca em A + m e os elementos dela
 * estao a count posicoes um do outro. A area de trabalho da thread t (W e
 * inv_diag) e intercalada do mesmo jeito, com passo igual ao numero de threads.
 *
 * Se uma matriz nao for definida positiva, falha recebe o menor m * n + pivo
 * entre as que falharam (atomicMin: varias threads podem escrever ao mesmo
 * tempo). Comeca com o maior valor possivel, que significa "nenhuma falha". */
__global__ void inverte_lote(int n, long long count, const cplx *A, cplx *inversas,
                             cplx *W, double *inv_diag, unsigned long long *falha) {
    long long t     = threadIdx.x + (long long)blockIdx.x * blockDim.x;
    long long passo = (long long)gridDim.x * blockDim.x;

    for (long long m = t; m < count; m += passo) {
        int pivo = cholesky_inverse(n, A + m, inversas + m, (size_t)count,
                                    W + t, inv_diag + t, (size_t)passo);
        if (pivo >= 0)
            atomicMin(falha, (unsigned long long)m * n + pivo);
    }
}

/* ---------------------------------------------------------------------------
 * Host
 * ------------------------------------------------------------------------- */

/* Memoria pinned: a GPU copia mais rapido de e para ela */
static void *aloca_pinned(size_t bytes) {
    void *p = NULL;
    return cudaMallocHost(&p, bytes) == cudaSuccess ? p : NULL;
}

static void libera_pinned(void *p) { cudaFreeHost(p); }

/* Numero de blocos multiplo do numero de SMs, o suficiente para ocupar todos
 * os SMs com o maximo de threads residentes. Se o lote for menor que isso, so
 * os blocos necessarios (threads sem matriz nao ajudam). O grid-stride loop
 * cobre o resto. */
static long long escolhe_blocos(long long count) {
    int dispositivo;
    cudaDeviceProp props;
    CUDA_CHECK(cudaGetDevice(&dispositivo));
    CUDA_CHECK(cudaGetDeviceProperties(&props, dispositivo));
    long long blocos = (long long)props.multiProcessorCount *
                       (props.maxThreadsPerMultiProcessor / THREADS_POR_BLOCO);
    long long necessarios = (count + THREADS_POR_BLOCO - 1) / THREADS_POR_BLOCO;
    return necessarios < blocos ? necessarios : blocos;
}

static memoria_gpu aloca_gpu(int n, long long count, long long threads) {
    const size_t nn = (size_t)n * n;
    const size_t bytes_lote = (size_t)count * nn * sizeof(cplx);
    memoria_gpu g;
    CUDA_CHECK(cudaMalloc(&g.A, bytes_lote));
    CUDA_CHECK(cudaMalloc(&g.inversas, bytes_lote));
    CUDA_CHECK(cudaMalloc(&g.W, (size_t)threads * nn * sizeof(cplx)));
    CUDA_CHECK(cudaMalloc(&g.inv_diag, (size_t)threads * n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&g.falha, sizeof *g.falha));
    CUDA_CHECK(cudaMemset(g.falha, 0xff, sizeof *g.falha));  /* "nenhuma falha" */
    return g;
}

static void libera_gpu(memoria_gpu *g) {
    cudaFree(g->A);
    cudaFree(g->inversas);
    cudaFree(g->W);
    cudaFree(g->inv_diag);
    cudaFree(g->falha);
}

/* Grade para transpor uma matriz linhas x colunas: um bloco por ladrilho, ate
 * 65535 blocos em cada direcao (limite de y); o grid-stride do kernel cobre o
 * resto. */
static void transpoe_na_gpu(const cplx *entrada, cplx *saida, size_t linhas, size_t colunas) {
    size_t lx = (colunas + LADO - 1) / LADO;
    size_t ly = (linhas + LADO - 1) / LADO;
    lx = lx < 1 ? 1 : (lx > 65535 ? 65535 : lx);
    ly = ly < 1 ? 1 : (ly > 65535 ? 65535 : ly);
    dim3 grade((unsigned int)lx, (unsigned int)ly);
    dim3 bloco(LADO, LINHAS_LADRILHO);
    transpoe<<<grade, bloco>>>(entrada, saida, linhas, colunas);
    CUDA_CHECK(cudaGetLastError());
}

static double segundos(cudaEvent_t inicio, cudaEvent_t fim) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, inicio, fim));
    return ms * 1e-3;
}

/* Copia o lote para a GPU, intercala, inverte, volta ao formato do arquivo e
 * copia as inversas de volta, medindo cada parte com eventos. Usa so os dois
 * buffers do lote: a entrada chega em g->inversas, e intercalada em g->A, as
 * inversas vao para g->inversas e voltam ao formato normal em g->A. */
static tempos_gpu inverte_na_gpu(const memoria_gpu *g, int n, long long count,
                                 long long blocos, const cplx *A, cplx *inversas) {
    const size_t nn = (size_t)n * n;
    const size_t bytes_lote = (size_t)count * nn * sizeof(cplx);

    /* Lancamentos vazios: carregam os kernels na GPU antes da medida */
    transpoe_na_gpu(g->A, g->inversas, 0, 0);
    inverte_lote<<<1, 1>>>(n, 0, g->A, g->inversas, g->W, g->inv_diag, g->falha);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev[6];
    for (int i = 0; i < 6; i++) CUDA_CHECK(cudaEventCreate(&ev[i]));

    CUDA_CHECK(cudaEventRecord(ev[0]));
    CUDA_CHECK(cudaMemcpy(g->inversas, A, bytes_lote, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev[1]));
    transpoe_na_gpu(g->inversas, g->A, (size_t)count, nn);
    CUDA_CHECK(cudaEventRecord(ev[2]));
    inverte_lote<<<(unsigned int)blocos, THREADS_POR_BLOCO>>>(n, count, g->A, g->inversas,
                                                             g->W, g->inv_diag, g->falha);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev[3]));
    transpoe_na_gpu(g->inversas, g->A, nn, (size_t)count);
    CUDA_CHECK(cudaEventRecord(ev[4]));
    CUDA_CHECK(cudaMemcpy(inversas, g->A, bytes_lote, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev[5]));
    CUDA_CHECK(cudaEventSynchronize(ev[5]));
    CUDA_CHECK(cudaDeviceSynchronize());     /* erro durante a execucao dos kernels */

    tempos_gpu t;
    t.h2d          = segundos(ev[0], ev[1]);
    t.kernel       = segundos(ev[1], ev[4]);
    t.d2h          = segundos(ev[4], ev[5]);
    t.transposicao = segundos(ev[1], ev[2]) + segundos(ev[3], ev[4]);
    for (int i = 0; i < 6; i++) cudaEventDestroy(ev[i]);
    return t;
}

/* Registra no log a primeira matriz invalida, se houver. Retorna 1 se houve. */
static int houve_falha(const memoria_gpu *g, int n) {
    unsigned long long falha;
    CUDA_CHECK(cudaMemcpy(&falha, g->falha, sizeof falha, cudaMemcpyDeviceToHost));
    if (falha == ~0ULL) return 0;
    log_erro("matriz %llu: pivo %llu <= 0, A nao e hermitiana definida positiva",
             falha / n, falha % n);
    return 1;
}

int main(int argc, char **argv) {
    log_init(argc, argv);
    if (argc < 3) {
        log_erro("uso: %s <entrada.bin> <resultados.csv> [saida.bin]", argv[0]);
        return 1;
    }

    /* Cria o contexto da GPU antes de tudo: a primeira chamada da API CUDA
     * leva centenas de ms e nao pode cair dentro do tempo medido. */
    CUDA_CHECK(cudaFree(0));

    cabecalho_t h;
    cplx *A = read_batch(argv[1], &h, aloca_pinned, libera_pinned);
    if (A == NULL) {
        return 1;
    }
    const int n = h.n;
    const long long count = (long long)h.count;

    cplx *inversas = (cplx *)aloca_pinned((size_t)count * n * n * sizeof(cplx));
    if (inversas == NULL) {
        log_erro("sem memoria pinned para as inversas");
        return 1;
    }

    const long long blocos = escolhe_blocos(count);
    memoria_gpu g = aloca_gpu(n, count, blocos * THREADS_POR_BLOCO);
    const tempos_gpu t = inverte_na_gpu(&g, n, count, blocos, A, inversas);
    if (houve_falha(&g, n)) {
        return 1;
    }

    double erro_max = batch_error(n, count, A, inversas);
    if (erro_max > LIMITE_ERRO) {
        log_erro("max |A*A^-1 - I| = %.4e, acima de %g", erro_max, LIMITE_ERRO);
        return 1;
    }
    if (argc > 3 && !write_batch(argv[3], &h, inversas)) {
        return 1;
    }
    if (!append_result(argv[2],
                       "versao,n,matrizes,tempo_s,tempo_h2d_s,tempo_kernel_s,tempo_d2h_s,"
                       "tempo_transposicao_s,erro_max",
                       "%s,%d,%lld,%.6f,%.6f,%.6f,%.6f,%.6f,%.4e", VERSAO, n, count,
                       t.h2d + t.kernel + t.d2h, t.h2d, t.kernel, t.d2h, t.transposicao,
                       erro_max)) {
        return 1;
    }

    libera_gpu(&g);
    libera_pinned(A);
    libera_pinned(inversas);
    return 0;
}
