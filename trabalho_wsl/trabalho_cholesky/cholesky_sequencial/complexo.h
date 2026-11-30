#ifndef COMPLEXO_H
#define COMPLEXO_H

/* Numero complexo em double. Struct em vez de <complex.h> porque o nvcc/hipcc
 * compila como C++ e o "double complex" do C99 nao funciona dentro de kernels.
 *
 * HD marca as funcoes que tambem rodam na GPU: no nvcc vira __host__ __device__
 * (compiladas para CPU e GPU); no gcc nao vira nada. Assim a versao CUDA usa
 * exatamente o mesmo codigo da sequencial. */
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

typedef struct {
    double re;
    double im;
} cplx;

HD static inline cplx cplx_make(double re, double im) {
    cplx z;
    z.re = re;
    z.im = im;
    return z;
}

HD static inline cplx cplx_add(cplx x, cplx y) { return cplx_make(x.re + y.re, x.im + y.im); }
HD static inline cplx cplx_sub(cplx x, cplx y) { return cplx_make(x.re - y.re, x.im - y.im); }
HD static inline cplx cplx_neg(cplx x)         { return cplx_make(-x.re, -x.im); }
HD static inline cplx cplx_conj(cplx x)        { return cplx_make(x.re, -x.im); }
HD static inline cplx cplx_scale(cplx x, double a) { return cplx_make(a * x.re, a * x.im); }

HD static inline cplx cplx_mul(cplx x, cplx y) {
    return cplx_make(x.re * y.re - x.im * y.im, x.re * y.im + x.im * y.re);
}

HD static inline double cplx_abs2(cplx x) { return x.re * x.re + x.im * x.im; }

#endif /* COMPLEXO_H */
