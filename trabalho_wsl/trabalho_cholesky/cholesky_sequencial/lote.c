#define _POSIX_C_SOURCE 200112L
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include "lote.h"

#define DIR_LOGS "logs"

static char  log_nome[64];
static char  log_inicio[32];
static char  log_comando[512];
static FILE *log_arq = NULL;

void log_init(int argc, char **argv) {
    time_t t = time(NULL);
    struct tm tm;
    localtime_r(&t, &tm);
    strftime(log_nome, sizeof log_nome, DIR_LOGS "/erro_%Y-%m-%d_%H-%M-%S.log", &tm);
    strftime(log_inicio, sizeof log_inicio, "%Y-%m-%d %H:%M:%S", &tm);

    size_t usado = 0;
    log_comando[0] = '\0';
    for (int i = 0; i < argc && usado < sizeof log_comando; i++)
        usado += snprintf(log_comando + usado, sizeof log_comando - usado,
                          i ? " %s" : "%s", argv[i]);
}

void log_erro(const char *fmt, ...) {
    if (log_arq == NULL) {
        mkdir(DIR_LOGS, 0777);  /* falha se ja existe, sem problema */
        log_arq = fopen(log_nome, "a");
        if (log_arq == NULL) log_arq = stderr;
        fprintf(log_arq, "[%s] %s\n", log_inicio, log_comando);
    }
    va_list ap;
    va_start(ap, fmt);
    fprintf(log_arq, "Erro: ");
    vfprintf(log_arq, fmt, ap);
    fputc('\n', log_arq);
    va_end(ap);
    fflush(log_arq);
}

cplx *read_batch(const char *filename, cabecalho_t *h,
                 void *(*alocar)(size_t), void (*liberar)(void *)) {
    FILE *f = fopen(filename, "rb");
    if (f == NULL) {
        log_erro("nao foi possivel abrir %s", filename);
        return NULL;
    }
    if (fread(h, sizeof *h, 1, f) != 1 || memcmp(h->magic, "CHOL", 4) != 0 ||
        h->versao != 1 || h->n <= 0 || h->count <= 0) {
        log_erro("%s nao e um lote valido de gerar_matrizes", filename);
        fclose(f);
        return NULL;
    }

    size_t total = (size_t)h->count * h->n * h->n;
    cplx *A = (cplx *)alocar(total * sizeof(cplx));
    if (A == NULL) {
        log_erro("sem memoria para %lld matrizes %dx%d",
                 (long long)h->count, h->n, h->n);
        fclose(f);
        return NULL;
    }
    if (fread(A, sizeof(cplx), total, f) != total) {
        log_erro("%s termina antes do esperado", filename);
        liberar(A);
        fclose(f);
        return NULL;
    }
    fclose(f);
    return A;
}

int write_batch(const char *filename, const cabecalho_t *h, const cplx *M) {
    FILE *f = fopen(filename, "wb");
    if (f == NULL) {
        log_erro("nao foi possivel escrever em %s", filename);
        return 0;
    }
    size_t total = (size_t)h->count * h->n * h->n;
    int ok = fwrite(h, sizeof *h, 1, f) == 1 && fwrite(M, sizeof(cplx), total, f) == total;
    fclose(f);
    if (!ok) log_erro("falha ao gravar %s", filename);
    return ok;
}

int append_result(const char *filename, const char *cabecalho, const char *fmt, ...) {
    FILE *f = fopen(filename, "a");
    if (f == NULL) {
        log_erro("nao foi possivel escrever em %s", filename);
        return 0;
    }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)
        fprintf(f, "%s\n", cabecalho);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(f, fmt, ap);
    va_end(ap);
    fputc('\n', f);
    int ok = !ferror(f);
    if (fclose(f) != 0) ok = 0;
    if (!ok) log_erro("falha ao gravar %s", filename);
    return ok;
}

static double identity_error(int n, const cplx *A, const cplx *X) {
    double worst = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            cplx acc = cplx_make(0.0, 0.0);
            for (int k = 0; k < n; k++)
                acc = cplx_add(acc, cplx_mul(A[i * n + k], X[k * n + j]));
            if (i == j) acc.re -= 1.0;
            worst = fmax(worst, sqrt(cplx_abs2(acc)));
        }
    }
    return worst;
}

double batch_error(int n, long long count, const cplx *A, const cplx *X) {
    const size_t nn = (size_t)n * n;
    double worst = 0.0;
    for (long long b = 0; b < count; b++)
        worst = fmax(worst, identity_error(n, &A[b * nn], &X[b * nn]));
    return worst;
}
