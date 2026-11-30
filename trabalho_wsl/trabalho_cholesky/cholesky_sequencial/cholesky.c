#include <math.h>
#include "cholesky.h"

/* Cholesky por colunas: para cada coluna j,
 *   G[j][j] = sqrt(A[j][j] - soma_{k<j} |G[j][k]|^2)
 *   G[i][j] = (A[i][j] - soma_{k<j} G[i][k] * conj(G[j][k])) / G[j][j],  i > j
 * So o triangulo inferior de A e lido. A diagonal de G e real, entao a divisao
 * vira uma multiplicacao pelo inverso real guardado em inv_diag. */
HD int cholesky_factor(int n, const cplx *A, cplx *W, double *inv_diag) {
    for (int j = 0; j < n; j++) {
        double d = A[j * n + j].re;
        for (int k = 0; k < j; k++) {
            d -= cplx_abs2(W[j * n + k]);
        }
        if (!(d > 0.0)) {
            return j;
        }
        double g = sqrt(d);
        double inv_g = 1.0 / g;
        W[j * n + j] = cplx_make(g, 0.0);
        inv_diag[j] = inv_g;

        for (int i = j + 1; i < n; i++) {
            cplx s = A[i * n + j];
            for (int k = 0; k < j; k++) {
                s = cplx_sub(s, cplx_mul(W[i * n + k], cplx_conj(W[j * n + k])));
            }
            W[i * n + j] = cplx_scale(s, inv_g);
        }
    }
    return -1;
}

/* Resolve G * Y = I, Y = G^-1 triangular inferior, uma coluna por vez:
 *   Y[c][c] = 1 / G[c][c]
 *   Y[l][c] = -(soma_{k=c}^{l-1} G[l][k] * Y[k][c]) / G[l][l],  l > c
 * Y sobrescreve G em W. Na coluna c, a linha l le G[l][k] para k >= c (ainda
 * nao sobrescritos: a posicao [l][c] e lida antes de ser escrita e as colunas
 * > c so mudam depois) e Y[k][c] para k < l (ja calculados). A diagonal de G
 * nao e mais lida: os inversos ja estao em inv_diag. */
HD void forward_substitution(int n, cplx *W, const double *inv_diag) {
    for (int c = 0; c < n; c++) {
        W[c * n + c] = cplx_make(inv_diag[c], 0.0);

        for (int l = c + 1; l < n; l++) {
            cplx s = cplx_make(0.0, 0.0);
            for (int k = c; k < l; k++) {
                s = cplx_add(s, cplx_mul(W[l * n + k], W[k * n + c]));
            }
            W[l * n + c] = cplx_scale(s, -inv_diag[l]);
        }
    }
}

/* A^-1 = Y^H * Y:  inverse[i][j] = soma_{k=max(i,j)}^{n-1} conj(Y[k][i]) * Y[k][j]
 * (Y triangular inferior: Y[k][i] = 0 para k < i). Calcula so i <= j e espelha
 * o conjugado. A diagonal e real: soma de |Y[k][i]|^2. */
HD void hermitian_inverse(int n, const cplx *W, cplx *inverse) {
    for (int i = 0; i < n; i++) {
        double d = 0.0;
        for (int k = i; k < n; k++) {
            d += cplx_abs2(W[k * n + i]);
        }
        inverse[i * n + i] = cplx_make(d, 0.0);

        for (int j = i + 1; j < n; j++) {
            cplx s = cplx_make(0.0, 0.0);
            for (int k = j; k < n; k++) {
                s = cplx_add(s, cplx_mul(cplx_conj(W[k * n + i]), W[k * n + j]));
            }
            inverse[i * n + j] = s;
            inverse[j * n + i] = cplx_conj(s);
        }
    }
}

HD int cholesky_inverse(int n, const cplx *A, cplx *inverse, cplx *W, double *inv_diag) {
    int pivo = cholesky_factor(n, A, W, inv_diag);
    if (pivo >= 0) {
        return pivo;
    }
    forward_substitution(n, W, inv_diag);
    hermitian_inverse(n, W, inverse);
    return -1;
}
