#ifndef CHOLESKY_H
#define CHOLESKY_H

#include <stddef.h>
#include "complexo.h"

/* Matrizes n x n guardadas linha a linha, com um passo entre elementos
 * consecutivos: M[i][j] = M[(i * n + j) * passo]. Na CPU o passo e 1 (cada
 * matriz contigua). Na GPU as matrizes do lote ficam intercaladas: o passo e o
 * numero de matrizes, e o elemento (i, j) de todas elas fica em posicoes
 * vizinhas. A deve ser hermitiana definida positiva.
 *
 * pl e o passo de A e da inversa; pt, o de W e inv_diag (inv_diag[j * pt]).
 *
 * Etapas, na ordem:
 *   1. A -> G      fatoracao de Cholesky, A = G * G^H, G triangular inferior
 *   2. G -> G^-1   substituicao direta, no mesmo buffer de G
 *   3. G^-1 -> A^-1 = (G^-1)^H * G^-1, so a metade de cima; a de baixo e o
 *                  conjugado (A^-1 tambem e hermitiana)
 *
 * W (n x n) e inv_diag (n) sao areas de trabalho. So o triangulo inferior de W
 * e usado. inv_diag guarda 1 / G[j][j], que e real. */

/* Retorna -1 se deu certo, ou o indice do primeiro pivo <= 0 (A nao e
 * hermitiana definida positiva). Nao imprime nada: quem chama decide o que
 * fazer com o erro. */
HD int  cholesky_factor(int n, const cplx *A, size_t pl, cplx *W, double *inv_diag, size_t pt);
HD void forward_substitution(int n, cplx *W, const double *inv_diag, size_t pt);
HD void hermitian_inverse(int n, const cplx *W, size_t pt, cplx *inverse, size_t pl);

/* Encadeia as tres etapas. Retorna como cholesky_factor. */
HD int cholesky_inverse(int n, const cplx *A, cplx *inverse, size_t pl,
                        cplx *W, double *inv_diag, size_t pt);

#endif /* CHOLESKY_H */
