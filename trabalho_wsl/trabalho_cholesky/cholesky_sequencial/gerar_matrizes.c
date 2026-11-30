/* Gera lotes de matrizes hermitianas definidas positivas para os testes de
 * desempenho da inversao por Cholesky (sequencial x GPU).
 *
 * Cada matriz e A = (H^H H) / L + SIGMA2 * I, n x n, com H de L x n (L = 2n
 * linhas) e elementos complexos gaussianos CN(0, 1). E a matriz que o
 * equalizador MMSE inverte (Gram do canal mais o termo de ruido): sempre
 * hermitiana definida positiva e bem condicionada, entao a inversao sem
 * pivotamento funciona e o erro pode ser conferido. H so existe aqui: o
 * arquivo guarda apenas as matrizes A.
 *
 * Formato do arquivo (binario, little-endian):
 *     cabecalho de 24 bytes:
 *         char    magic[4]  = "CHOL"
 *         int32   versao    = 1
 *         int32   n         (dimensao de cada matriz)
 *         int32   reservado = 0
 *         int64   count     (numero de matrizes)
 *     dados: count * n * n complexos, cada um (re, im) em double, matriz por
 *     matriz, linha a linha. E o layout de um vetor de "cplx" em C.
 *
 * Uso:
 *     ./gerar_matrizes                       todos os tamanhos
 *     ./gerar_matrizes small medium          so alguns
 *     ./gerar_matrizes -n 64 medium          outra dimensao (dados/medium_n64.bin)
 *     ./gerar_matrizes --count 5000 [--seed S]   tamanho personalizado
 *     -o <pasta>                             pasta de saida (padrao dados/)
 *
 * Gerador aleatorio proprio (xoshiro256**): a mesma semente da as mesmas
 * matrizes em qualquer maquina, sem depender de biblioteca externa. */
#define _POSIX_C_SOURCE 200112L
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "complexo.h"

#define SIGMA2 0.1  /* variancia do ruido somada a diagonal: garante A definida positiva */
#define PI     3.14159265358979323846

/* Nomes dos conjuntos de dados do PolyBench; o numero de matrizes nao depende de n */
static const struct {
    const char *nome;
    int64_t     count;
    uint64_t    semente;
} TAMANHOS[] = {
    {"small",      1000,   1},
    {"medium",     10000,  2},
    {"large",      100000, 3},
    {"extralarge", 500000, 4},
};
#define NUM_TAMANHOS ((int)(sizeof TAMANHOS / sizeof TAMANHOS[0]))

/* xoshiro256** (Blackman e Vigna), estado inicial expandido da semente por
 * splitmix64, como recomendam os autores. */
static uint64_t estado[4];

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void semear(uint64_t semente) {
    for (int i = 0; i < 4; i++) estado[i] = splitmix64(&semente);
}

static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static uint64_t proximo(void) {
    uint64_t r = rotl(estado[1] * 5, 7) * 9;
    uint64_t t = estado[1] << 17;
    estado[2] ^= estado[0];
    estado[3] ^= estado[1];
    estado[1] ^= estado[2];
    estado[0] ^= estado[3];
    estado[2] ^= t;
    estado[3] = rotl(estado[3], 45);
    return r;
}

/* Uniforme em [0, 1) com 53 bits */
static double uniforme(void) { return (proximo() >> 11) * 0x1.0p-53; }

/* CN(0, 1) por Box-Muller: o par de normais vira as partes real e imaginaria,
 * cada uma com variancia 1/2. 1 - u fica em (0, 1], entao o log e finito. */
static cplx normal_complexa(void) {
    double r = sqrt(-log(1.0 - uniforme()));
    double t = 2.0 * PI * uniforme();
    return cplx_make(r * cos(t), r * sin(t));
}

/* A = H^H H / L + SIGMA2 * I. So a metade de cima e calculada; a de baixo e o
 * conjugado e a diagonal sai exatamente real. */
static void gerar_matriz(int n, int L, cplx *H, cplx *A) {
    for (int k = 0; k < L * n; k++) H[k] = normal_complexa();

    for (int i = 0; i < n; i++) {
        double d = 0.0;
        for (int l = 0; l < L; l++) d += cplx_abs2(H[l * n + i]);
        A[i * n + i] = cplx_make(d / L + SIGMA2, 0.0);

        for (int j = i + 1; j < n; j++) {
            cplx s = cplx_make(0.0, 0.0);
            for (int l = 0; l < L; l++)
                s = cplx_add(s, cplx_mul(cplx_conj(H[l * n + i]), H[l * n + j]));
            s = cplx_scale(s, 1.0 / L);
            A[i * n + j] = s;
            A[j * n + i] = cplx_conj(s);
        }
    }
}

static void escrever_i32(FILE *f, int32_t v) {
    unsigned char b[4];
    for (int i = 0; i < 4; i++) b[i] = (unsigned char)((uint32_t)v >> (8 * i));
    fwrite(b, 1, 4, f);
}

static void escrever_i64(FILE *f, int64_t v) {
    unsigned char b[8];
    for (int i = 0; i < 8; i++) b[i] = (unsigned char)((uint64_t)v >> (8 * i));
    fwrite(b, 1, 8, f);
}

/* Os dados vao como a memoria de um vetor de cplx: little-endian em x86-64 e
 * nas GPUs, que e onde o trabalho roda. */
static int gerar(const char *caminho, int64_t count, int n, uint64_t semente) {
    /* Linhas de H. Nao afeta o tempo da inversao (o Cholesky faz as mesmas
     * operacoes para qualquer A), so o condicionamento: L = 2n deixa A bem
     * condicionada (numero de condicao ~17 para n = 16). */
    int L = 2 * n;
    FILE *f = fopen(caminho, "wb");
    if (f == NULL) {
        fprintf(stderr, "Erro: nao foi possivel criar %s: %s\n", caminho, strerror(errno));
        return 0;
    }
    cplx *H = malloc((size_t)L * n * sizeof(cplx));
    cplx *A = malloc((size_t)n * n * sizeof(cplx));
    if (H == NULL || A == NULL) {
        fprintf(stderr, "Erro: sem memoria para n = %d\n", n);
        free(H);
        free(A);
        fclose(f);
        remove(caminho);
        return 0;
    }

    printf("Gerando %lld matrizes %dx%d (%.0f MB) em %s\n", (long long)count, n, n,
           (24.0 + (double)count * n * n * sizeof(cplx)) / 1e6, caminho);
    fflush(stdout);

    semear(semente);
    fwrite("CHOL", 1, 4, f);
    escrever_i32(f, 1);
    escrever_i32(f, n);
    escrever_i32(f, 0);
    escrever_i64(f, count);
    for (int64_t m = 0; m < count; m++) {
        gerar_matriz(n, L, H, A);
        fwrite(A, sizeof(cplx), (size_t)n * n, f);
    }

    int ok = !ferror(f);
    if (fclose(f) != 0) ok = 0;
    free(H);
    free(A);
    if (!ok) {
        fprintf(stderr, "Erro: falha ao gravar %s\n", caminho);
        remove(caminho);
    }
    return ok;
}

static void uso(const char *prog) {
    fprintf(stderr,
            "Uso: %s [-o pasta] [-n dim] [tamanho...]\n"
            "     %s [-o pasta] [-n dim] --count C [--seed S]\n"
            "tamanhos: small medium large extralarge (padrao: todos)\n",
            prog, prog);
    exit(1);
}

static long long ler_inteiro(const char *prog, const char *opcao, const char *s, long long minimo) {
    char *fim;
    errno = 0;
    long long v = strtoll(s, &fim, 10);
    if (errno != 0 || *s == '\0' || *fim != '\0' || v < minimo) {
        fprintf(stderr, "Erro: valor invalido para %s: %s\n", opcao, s);
        uso(prog);
    }
    return v;
}

int main(int argc, char **argv) {
    const char *pasta = "dados";
    int n = 16;
    long long count = -1;
    unsigned long long semente_count = 0;
    int escolhidos[NUM_TAMANHOS] = {0};
    int algum = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "-o") == 0 || strcmp(a, "--dir") == 0) {
            if (++i >= argc) uso(argv[0]);
            pasta = argv[i];
        } else if (strcmp(a, "-n") == 0) {
            if (++i >= argc) uso(argv[0]);
            n = (int)ler_inteiro(argv[0], "-n", argv[i], 1);
        } else if (strcmp(a, "--count") == 0) {
            if (++i >= argc) uso(argv[0]);
            count = ler_inteiro(argv[0], "--count", argv[i], 1);
        } else if (strcmp(a, "--seed") == 0) {
            if (++i >= argc) uso(argv[0]);
            semente_count = (unsigned long long)ler_inteiro(argv[0], "--seed", argv[i], 0);
        } else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            uso(argv[0]);
        } else {
            int t = 0;
            while (t < NUM_TAMANHOS && strcmp(a, TAMANHOS[t].nome) != 0) t++;
            if (t == NUM_TAMANHOS) {
                fprintf(stderr, "Erro: tamanho desconhecido '%s'\n", a);
                uso(argv[0]);
            }
            escolhidos[t] = 1;
            algum = 1;
        }
    }
    if (n > 4096) {
        fprintf(stderr, "Erro: n = %d grande demais\n", n);
        return 1;
    }

    if (mkdir(pasta, 0777) != 0 && errno != EEXIST) {
        fprintf(stderr, "Erro: nao foi possivel criar a pasta %s: %s\n", pasta, strerror(errno));
        return 1;
    }

    char caminho[4096];
    if (count > 0) {
        snprintf(caminho, sizeof caminho, "%s/matrizes_n%d_%lld.bin", pasta, n, count);
        return gerar(caminho, count, n, semente_count) ? 0 : 1;
    }
    for (int t = 0; t < NUM_TAMANHOS; t++) {
        if (algum && !escolhidos[t]) continue;
        snprintf(caminho, sizeof caminho, "%s/%s_n%d.bin", pasta, TAMANHOS[t].nome, n);
        if (!gerar(caminho, TAMANHOS[t].count, n, TAMANHOS[t].semente)) return 1;
    }
    return 0;
}
