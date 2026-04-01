#include "tensorscriptpp/blas_lapack.h"

#include <cctype>

namespace {

inline bool is_transpose(const char *flag) {
  return flag && (std::toupper(static_cast<unsigned char>(*flag)) == 'T');
}

inline double load_matrix(const double *data,
                          int row,
                          int col,
                          int ld,
                          bool transposed) {
  return transposed ? data[col + row * ld] : data[row + col * ld];
}

}  // namespace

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
  const bool ta = is_transpose(transa);
  const bool tb = is_transpose(transb);

  for (int col = 0; col < *n; ++col) {
    for (int row = 0; row < *m; ++row) {
      double sum = 0.0;
      for (int inner = 0; inner < *k; ++inner) {
        const double av = load_matrix(a, row, inner, *lda, ta);
        const double bv = load_matrix(b, inner, col, *ldb, tb);
        sum += av * bv;
      }
      c[row + col * (*ldc)] =
          (*alpha) * sum + (*beta) * c[row + col * (*ldc)];
    }
  }
}
