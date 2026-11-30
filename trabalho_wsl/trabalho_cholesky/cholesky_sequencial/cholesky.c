#include <math.h>
#include "cholesky.h"

/* Elemento (i, j) de uma matriz com passo p entre elementos */
#define EL(M, i, j, p) (M)[((size_t)(i) * n + (j)) * (p)]

/* Cholesky por colunas: para cada coluna j,
 *   G[j][j] = sqrt(A[j][j] - soma_{k<j} |G[j][k]|^2)
 *   G[i][j] = (A[i][j] - soma_{k<j} G[i][k] * conj(G[j][k])) / G[j][j],  i > j
 * So o triangulo inferior de A e lido. A diagonal de G e real, entao a divisao
 * vira uma multiplicacao pelo inverso real guardado em inv_diag. */
HD int cholesky_factor(int n, const cplx *A, size_t pl, cplx *W, double *inv_diag, size_t pt) {
    for (int j = 0; j < n; j++) {
        double d = EL(A, j, j, pl).re;
        for (int k = 0; k < j; k++) {
            d -= cplx_abs2(EL(W, j, k, pt));
        }
        if (!(d > 0.0)) {
            return j;
        }
        double g = sqrt(d);
        double inv_g = 1.0 / g;
        EL(W, j, j, pt) = cplx_make(g, 0.0);
        inv_diag[j * pt] = inv_g;

        for (int i = j + 1; i < n; i++) {
            cplx s = EL(A, i, j, pl);
            for (int k = 0; k < j; k++) {
                s = cplx_sub(s, cplx_mul(EL(W, i, k, pt), cplx_conj(EL(W, j, k, pt))));
            }
            EL(W, i, j, pt) = cplx_scale(s, inv_g);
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
HD void forward_substitution(int n, cplx *W, const double *inv_diag, size_t pt) {
    for (int c = 0; c < n; c++) {
        EL(W, c, c, pt) = cplx_make(inv_diag[c * pt], 0.0);

        for (int l = c + 1; l < n; l++) {
            cplx s = cplx_make(0.0, 0.0);
            for (int k = c; k < l; k++) {
                s = cplx_add(s, cplx_mul(EL(W, l, k, pt), EL(W, k, c, pt)));
            }
            EL(W, l, c, pt) = cplx_scale(s, -inv_diag[l * pt]);
        }
    }
}

/* A^-1 = Y^H * Y:  inverse[i][j] = soma_{k=max(i,j)}^{n-1} conj(Y[k][i]) * Y[k][j]
 * (Y triangular inferior: Y[k][i] = 0 para k < i). Calcula so i <= j e espelha
 * o conjugado. A diagonal e real: soma de |Y[k][i]|^2. */
HD void hermitian_inverse(int n, const cplx *W, size_t pt, cplx *inverse, size_t pl) {
    for (int i = 0; i < n; i++) {
        double d = 0.0;
        for (int k = i; k < n; k++) {
            d += cplx_abs2(EL(W, k, i, pt));
        }
        EL(inverse, i, i, pl) = cplx_make(d, 0.0);

        for (int j = i + 1; j < n; j++) {
            cplx s = cplx_make(0.0, 0.0);
            for (int k = j; k < n; k++) {
                s = cplx_add(s, cplx_mul(cplx_conj(EL(W, k, i, pt)), EL(W, k, j, pt)));
            }
            EL(inverse, i, j, pl) = s;
            EL(inverse, j, i, pl) = cplx_conj(s);
        }
    }
}

HD int cholesky_inverse(int n, const cplx *A, cplx *inverse, size_t pl,
                        cplx *W, double *inv_diag, size_t pt) {
    int pivo = cholesky_factor(n, A, pl, W, inv_diag, pt);
    if (pivo >= 0) {
        return pivo;
    }
    forward_substitution(n, W, inv_diag, pt);
    hermitian_inverse(n, W, pt, inverse, pl);
    return -1;
}
