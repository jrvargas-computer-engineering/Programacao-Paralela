/* Inversao de um lote de matrizes hermitianas definidas positivas por
 * Cholesky (versao sequencial em C).
 *
 * Uso: ./cholesky <entrada.bin> <resultados.csv> [saida.bin]
 *   entrada.bin:    lote gerado por gerar_matrizes
 *   resultados.csv: acrescenta uma linha versao,n,matrizes,tempo_s,erro_max
 *                   (o cabecalho e escrito se o arquivo estiver vazio)
 *   saida.bin:      opcional, grava as inversas no mesmo formato (para
 *                   comparar depois com a versao em GPU)
 *
 * Nada e impresso na tela. Erros vao para logs/erro_<data>_<hora>.log (o
 * arquivo so e criado se houver erro). O tempo medido cobre o laco de inversao
 * do lote inteiro: leitura, escrita e verificacao ficam de fora. */
#define _POSIX_C_SOURCE 200112L
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "cholesky.h"
#include "lote.h"

static double agora(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    log_init(argc, argv);
    if (argc < 3) {
        log_erro("uso: %s <entrada.bin> <resultados.csv> [saida.bin]", argv[0]);
        return 1;
    }

    cabecalho_t h;
    cplx *A = read_batch(argv[1], &h, malloc, free);
    if (A == NULL) {
        return 1;
    }
    const int n = h.n;
    const size_t nn = (size_t)n * n;
    const long long count = (long long)h.count;

    cplx *inverse = (cplx *)malloc((size_t)count * nn * sizeof(cplx));

    /* Area de trabalho (G e depois G^-1), reaproveitada a cada matriz */
    cplx   *W        = (cplx *)malloc(nn * sizeof(cplx));
    double *inv_diag = (double *)malloc((size_t)n * sizeof(double));
    if (!inverse || !W || !inv_diag) {
        log_erro("sem memoria para as inversas");
        return 1;
    }

    /* malloc so reserva enderecos: a memoria e entregue na primeira escrita,
     * pagina por pagina. Sem este memset essas falhas de pagina cairiam dentro
     * do tempo medido (~30% a mais com 100.000 matrizes 16x16). A ja foi
     * tocada pelo fread; W e inv_diag sao pequenos. */
    memset(inverse, 0, (size_t)count * nn * sizeof(cplx));

    double t0 = agora();
    for (long long b = 0; b < count; b++) {
        int pivo = cholesky_inverse(n, &A[b * nn], &inverse[b * nn], 1, W, inv_diag, 1);
        if (pivo >= 0) {
            log_erro("matriz %lld: pivo %d <= 0, A nao e hermitiana definida "
                     "positiva", b, pivo);
            return 1;
        }
    }
    double tempo = agora() - t0;

    double erro_max = batch_error(n, count, A, inverse);
    if (erro_max > LIMITE_ERRO) {
        log_erro("max |A*A^-1 - I| = %.4e, acima de %g", erro_max, LIMITE_ERRO);
        return 1;
    }
    if (argc > 3 && !write_batch(argv[3], &h, inverse)) {
        return 1;
    }
    if (!append_result(argv[2], "versao,n,matrizes,tempo_s,erro_max",
                       "sequencial,%d,%lld,%.6f,%.4e", n, count, tempo, erro_max)) {
        return 1;
    }

    free(A); free(inverse);
    free(W); free(inv_diag);
    return 0;
}
