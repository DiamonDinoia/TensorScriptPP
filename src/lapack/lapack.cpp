#include "tensorscriptpp/blas_lapack.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <vector>

namespace {

inline double &at(double *a, int lda, int row, int col) {
  return a[row + col * lda];
}

inline double at(const double *a, int lda, int row, int col) {
  return a[row + col * lda];
}

void swap_rows(double *a, int lda, int ncols, int r1, int r2) {
  if (r1 == r2) {
    return;
  }
  for (int col = 0; col < ncols; ++col) {
    std::swap(at(a, lda, r1, col), at(a, lda, r2, col));
  }
}

}  // namespace

extern "C" void dgetrf(const int *m,
                        const int *n,
                        double *a,
                        const int *lda,
                        int *ipiv,
                        int *info) {
  *info = 0;
  const int mn = std::min(*m, *n);

  for (int j = 0; j < mn; ++j) {
    int pivot = j;
    double pivot_abs = std::fabs(at(a, *lda, j, j));
    for (int row = j + 1; row < *m; ++row) {
      const double candidate = std::fabs(at(a, *lda, row, j));
      if (candidate > pivot_abs) {
        pivot_abs = candidate;
        pivot = row;
      }
    }

    ipiv[j] = pivot + 1;
    swap_rows(a, *lda, *n, j, pivot);

    const double diag = at(a, *lda, j, j);
    if (diag == 0.0) {
      if (*info == 0) {
        *info = j + 1;
      }
      continue;
    }

    for (int row = j + 1; row < *m; ++row) {
      at(a, *lda, row, j) /= diag;
      const double lij = at(a, *lda, row, j);
      for (int col = j + 1; col < *n; ++col) {
        at(a, *lda, row, col) -= lij * at(a, *lda, j, col);
      }
    }
  }
}

extern "C" void dgetrs(const char *trans,
                        const int *n,
                        const int *nrhs,
                        const double *a,
                        const int *lda,
                        const int *ipiv,
                        double *b,
                        const int *ldb,
                        int *info) {
  *info = 0;
  const char mode = trans ? std::toupper(static_cast<unsigned char>(*trans)) : 'N';
  if (mode != 'N') {
    *info = -1;
    return;
  }

  for (int i = 0; i < *n; ++i) {
    const int pivot = ipiv[i] - 1;
    if (pivot != i) {
      swap_rows(b, *ldb, *nrhs, i, pivot);
    }
  }

  for (int rhs = 0; rhs < *nrhs; ++rhs) {
    for (int row = 1; row < *n; ++row) {
      double value = at(b, *ldb, row, rhs);
      for (int col = 0; col < row; ++col) {
        value -= at(a, *lda, row, col) * at(b, *ldb, col, rhs);
      }
      at(b, *ldb, row, rhs) = value;
    }
  }

  for (int rhs = 0; rhs < *nrhs; ++rhs) {
    for (int row = *n - 1; row >= 0; --row) {
      double value = at(b, *ldb, row, rhs);
      for (int col = row + 1; col < *n; ++col) {
        value -= at(a, *lda, row, col) * at(b, *ldb, col, rhs);
      }
      const double diag = at(a, *lda, row, row);
      if (diag == 0.0) {
        *info = row + 1;
        return;
      }
      at(b, *ldb, row, rhs) = value / diag;
    }
  }
}

extern "C" void dgesv(const int *n,
                       const int *nrhs,
                       double *a,
                       const int *lda,
                       int *ipiv,
                       double *b,
                       const int *ldb,
                       int *info) {
  dgetrf(n, n, a, lda, ipiv, info);
  if (*info != 0) {
    return;
  }
  const char trans = 'N';
  dgetrs(&trans, n, nrhs, a, lda, ipiv, b, ldb, info);
}

extern "C" void dpotrf(const char *uplo,
                        const int *n,
                        double *a,
                        const int *lda,
                        int *info) {
  *info = 0;
  const char mode = uplo ? std::toupper(static_cast<unsigned char>(*uplo)) : 'L';
  const bool lower = mode != 'U';

  if (lower) {
    for (int j = 0; j < *n; ++j) {
      double diag = at(a, *lda, j, j);
      for (int k = 0; k < j; ++k) {
        diag -= at(a, *lda, j, k) * at(a, *lda, j, k);
      }
      if (diag <= 0.0) {
        *info = j + 1;
        return;
      }
      at(a, *lda, j, j) = std::sqrt(diag);
      for (int i = j + 1; i < *n; ++i) {
        double value = at(a, *lda, i, j);
        for (int k = 0; k < j; ++k) {
          value -= at(a, *lda, i, k) * at(a, *lda, j, k);
        }
        at(a, *lda, i, j) = value / at(a, *lda, j, j);
      }
      for (int col = j + 1; col < *n; ++col) {
        at(a, *lda, j, col) = 0.0;
      }
    }
  } else {
    for (int j = 0; j < *n; ++j) {
      double diag = at(a, *lda, j, j);
      for (int k = 0; k < j; ++k) {
        diag -= at(a, *lda, k, j) * at(a, *lda, k, j);
      }
      if (diag <= 0.0) {
        *info = j + 1;
        return;
      }
      at(a, *lda, j, j) = std::sqrt(diag);
      for (int col = j + 1; col < *n; ++col) {
        double value = at(a, *lda, j, col);
        for (int k = 0; k < j; ++k) {
          value -= at(a, *lda, k, j) * at(a, *lda, k, col);
        }
        at(a, *lda, j, col) = value / at(a, *lda, j, j);
      }
      for (int row = j + 1; row < *n; ++row) {
        at(a, *lda, row, j) = 0.0;
      }
    }
  }
}
