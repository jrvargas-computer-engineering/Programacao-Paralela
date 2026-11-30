#ifndef LOTE_H
#define LOTE_H

/* Partes comuns as versoes sequencial e CUDA: log de erros, leitura e gravacao
 * do lote no formato de gerar_matrizes, CSV de resultados e verificacao. */

#include <stddef.h>
#include <stdint.h>
#include "complexo.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Acima disso o erro indica bug, nao arredondamento */
#define LIMITE_ERRO 1e-8

/* Cabecalho de 24 bytes do formato de gerar_matrizes */
typedef struct {
    char    magic[4];   /* "CHOL" */
    int32_t versao;     /* 1 */
    int32_t n;
    int32_t reservado;
    int64_t count;
} cabecalho_t;

/* O arquivo logs/erro_<data>_<hora>.log usa o horario de log_init e so e
 * criado no primeiro erro; se nao puder ser aberto, os erros vao para stderr. */
void log_init(int argc, char **argv);
void log_erro(const char *fmt, ...);

/* Le o lote inteiro num buffer obtido de alocar (malloc, memoria pinned...).
 * Retorna NULL em caso de erro, ja registrado no log. */
cplx *read_batch(const char *filename, cabecalho_t *h,
                 void *(*alocar)(size_t), void (*liberar)(void *));
int write_batch(const char *filename, const cabecalho_t *h, const cplx *M);

/* Acrescenta ao CSV a linha formatada por fmt; escreve o cabecalho antes se o
 * arquivo estiver vazio. */
int append_result(const char *filename, const char *cabecalho, const char *fmt, ...);

/* max |A * X - I| entre todas as matrizes do lote */
double batch_error(int n, long long count, const cplx *A, const cplx *X);

#ifdef __cplusplus
}
#endif

#endif /* LOTE_H */
