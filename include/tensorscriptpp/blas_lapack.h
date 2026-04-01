#pragma once

#if defined(_WIN32)
#  define TENSORSCRIPTPP_EXPORT __declspec(dllexport)
#else
#  define TENSORSCRIPTPP_EXPORT
#endif

extern "C" {

TENSORSCRIPTPP_EXPORT const char *tensorscriptpp_version();

TENSORSCRIPTPP_EXPORT void dgemm(const char *transa,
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
                                 const int *ldc);

TENSORSCRIPTPP_EXPORT void dgetrf(const int *m,
                                  const int *n,
                                  double *a,
                                  const int *lda,
                                  int *ipiv,
                                  int *info);

TENSORSCRIPTPP_EXPORT void dgetrs(const char *trans,
                                  const int *n,
                                  const int *nrhs,
                                  const double *a,
                                  const int *lda,
                                  const int *ipiv,
                                  double *b,
                                  const int *ldb,
                                  int *info);

TENSORSCRIPTPP_EXPORT void dgesv(const int *n,
                                 const int *nrhs,
                                 double *a,
                                 const int *lda,
                                 int *ipiv,
                                 double *b,
                                 const int *ldb,
                                 int *info);

TENSORSCRIPTPP_EXPORT void dpotrf(const char *uplo,
                                  const int *n,
                                  double *a,
                                  const int *lda,
                                  int *info);

}
