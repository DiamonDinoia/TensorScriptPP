#include "tensorscriptpp/blas_lapack.h"
#include "tensorscriptpp/eigen_reference.h"

extern "C" const char *tensorscriptpp_version() {
  return "eigen-reference";
}

extern "C" void dgemm(const char *transa,
                       const char *transb,
                       const int *m,
                       const int *n,
                       const int *k,
                       const double *alpha,
                       const double *a,
                       const int *lda,
                       const double *b,
                       const int *ldb,
                       const double *beta,
                       double *c,
                       const int *ldc) {
  (void)transa;
  (void)transb;
  (void)lda;
  (void)ldb;
  (void)ldc;

  tensorscriptpp::eigen_reference_dgemm(a, b, c, *m, *n, *k);
  if (*alpha != 1.0 || *beta != 0.0) {
    for (int col = 0; col < *n; ++col) {
      for (int row = 0; row < *m; ++row) {
        c[row + col * (*ldc)] = (*alpha) * c[row + col * (*ldc)];
      }
    }
  }
}

extern "C" void dgetrf(const int *, const int *, double *, const int *, int *, int *info) {
  *info = -1;
}

extern "C" void dgetrs(const char *,
                        const int *,
                        const int *,
                        const double *,
                        const int *,
                        const int *,
                        double *,
                        const int *,
                        int *info) {
  *info = -1;
}

extern "C" void dgesv(const int *,
                       const int *,
                       double *,
                       const int *,
                       int *,
                       double *,
                       const int *,
                       int *info) {
  *info = -1;
}

extern "C" void dpotrf(const char *, const int *, double *, const int *, int *info) {
  *info = -1;
}
