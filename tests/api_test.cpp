#include "tensorscriptpp/blas_lapack.h"
#include "tensorscriptpp/eigen_reference.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <tuple>
#include <vector>

#include <Eigen/Dense>

namespace {

std::vector<double> make_matrix(int rows, int cols, int seed) {
  std::vector<double> out(rows * cols);
  for (int col = 0; col < cols; ++col) {
    for (int row = 0; row < rows; ++row) {
      const int index = row + col * rows;
      out[index] = static_cast<double>(((seed + 3 * row + 5 * col + 7 * index) % 19) - 9) /
                   5.0;
    }
  }
  return out;
}

std::vector<double> transpose_col_major(const std::vector<double>& data, int rows, int cols) {
  std::vector<double> out(cols * rows);
  for (int col = 0; col < cols; ++col) {
    for (int row = 0; row < rows; ++row) {
      out[col + row * cols] = data[row + col * rows];
    }
  }
  return out;
}

std::vector<double> multiply_reference(const std::vector<double>& a,
                                       const std::vector<double>& b,
                                       int m,
                                       int n,
                                       int k,
                                       bool transa,
                                       bool transb) {
  auto a_eff = transa ? transpose_col_major(a, k, m) : a;
  auto b_eff = transb ? transpose_col_major(b, n, k) : b;
  std::vector<double> out(m * n, 0.0);
  tensorscriptpp::eigen_reference_dgemm(a_eff.data(), b_eff.data(), out.data(), m, n, k);
  return out;
}

std::vector<double> matmul_with_api(const std::vector<double>& a,
                                    const std::vector<double>& b,
                                    int m,
                                    int n,
                                    int k,
                                    bool transa,
                                    bool transb,
                                    double alpha = 1.0,
                                    double beta = 0.0,
                                    double initial = 0.0) {
  const char ta = transa ? 'T' : 'N';
  const char tb = transb ? 'T' : 'N';
  const int lda = transa ? k : m;
  const int ldb = transb ? n : k;
  const int ldc = m;
  std::vector<double> c(m * n, initial);
  dgemm(&ta,
        &tb,
        &m,
        &n,
        &k,
        &alpha,
        a.data(),
        &lda,
        b.data(),
        &ldb,
        &beta,
        c.data(),
        &ldc);
  return c;
}

std::vector<double> make_spd_matrix(int n, int seed) {
  auto base = make_matrix(n, n, seed);
  std::vector<double> out(n * n, 0.0);
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < n; ++row) {
      double sum = 0.0;
      for (int inner = 0; inner < n; ++inner) {
        sum += base[row + inner * n] * base[col + inner * n];
      }
      out[row + col * n] = sum;
    }
  }
  for (int i = 0; i < n; ++i) {
    out[i + i * n] += static_cast<double>(n);
  }
  return out;
}

double residual_inf_norm(const std::vector<double>& a,
                         const std::vector<double>& x,
                         const std::vector<double>& b,
                         int n,
                         int nrhs) {
  double max_norm = 0.0;
  for (int rhs = 0; rhs < nrhs; ++rhs) {
    for (int row = 0; row < n; ++row) {
      double value = -b[row + rhs * n];
      for (int col = 0; col < n; ++col) {
        value += a[row + col * n] * x[col + rhs * n];
      }
      max_norm = std::max(max_norm, std::fabs(value));
    }
  }
  return max_norm;
}

double max_abs_value(const std::vector<double>& data) {
  double max_value = 0.0;
  for (double value : data) {
    max_value = std::max(max_value, std::fabs(value));
  }
  return max_value;
}

double normalized_gemm_error(const std::vector<double>& actual,
                             const std::vector<double>& expected,
                             const std::vector<double>& a,
                             const std::vector<double>& b,
                             int k) {
  const double eps = std::numeric_limits<double>::epsilon();
  const double scale = std::max({1.0, max_abs_value(a), max_abs_value(b), max_abs_value(expected)});
  return tensorscriptpp::max_abs_diff(actual.data(), expected.data(), static_cast<int>(actual.size())) /
         (scale * std::max(1, k) * eps);
}

double normalized_linear_residual(const std::vector<double>& a,
                                  const std::vector<double>& x,
                                  const std::vector<double>& b,
                                  int n,
                                  int nrhs) {
  const double eps = std::numeric_limits<double>::epsilon();
  const double numerator = residual_inf_norm(a, x, b, n, nrhs);
  const double denominator =
      (max_abs_value(a) * max_abs_value(x) + max_abs_value(b) + 1.0) * n * eps;
  return numerator / denominator;
}

double solution_diff_vs_eigen(const std::vector<double>& a,
                              const std::vector<double>& x,
                              const std::vector<double>& b,
                              int n,
                              int nrhs) {
  Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> lhs(
      a.data(), n, n);
  Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> rhs(
      b.data(), n, nrhs);
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> ref =
      lhs.fullPivLu().solve(rhs);
  return tensorscriptpp::max_abs_diff(ref.data(), x.data(), n * nrhs);
}

double reciprocal_condition_estimate(const std::vector<double>& a, int n) {
  Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> lhs(
      a.data(), n, n);
  const double norm = lhs.template lpNorm<Eigen::Infinity>();
  const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> inverse =
      lhs.fullPivLu().inverse();
  const double inverse_norm = inverse.template lpNorm<Eigen::Infinity>();
  if (norm == 0.0 || inverse_norm == 0.0) {
    return 0.0;
  }
  return 1.0 / (norm * inverse_norm);
}

double normalized_cholesky_residual(const std::vector<double>& factor,
                                    const std::vector<double>& original,
                                    int n,
                                    char uplo) {
  std::vector<double> recon(n * n, 0.0);
  if (uplo == 'L') {
    for (int col = 0; col < n; ++col) {
      for (int row = 0; row < n; ++row) {
        double sum = 0.0;
        for (int inner = 0; inner <= std::min(row, col); ++inner) {
          sum += factor[row + inner * n] * factor[col + inner * n];
        }
        recon[row + col * n] = sum;
      }
    }
  } else {
    for (int col = 0; col < n; ++col) {
      for (int row = 0; row < n; ++row) {
        double sum = 0.0;
        for (int inner = 0; inner <= std::min(row, col); ++inner) {
          sum += factor[inner + row * n] * factor[inner + col * n];
        }
        recon[row + col * n] = sum;
      }
    }
  }
  const double eps = std::numeric_limits<double>::epsilon();
  return tensorscriptpp::max_abs_diff(recon.data(), original.data(), n * n) /
         ((max_abs_value(original) + 1.0) * n * eps);
}

class DgemmShapeTest
    : public ::testing::TestWithParam<std::tuple<int, int, int, bool, bool>> {};

TEST_P(DgemmShapeTest, MatchesReferenceForRaggedShapesAndTransposeModes) {
  const auto [m, n, k, transa, transb] = GetParam();
  const auto a = make_matrix(transa ? k : m, transa ? m : k, 11 + m + 2 * k);
  const auto b = make_matrix(transb ? n : k, transb ? k : n, 17 + n + 3 * k);

  const auto actual = matmul_with_api(a, b, m, n, k, transa, transb);
  const auto expected = multiply_reference(a, b, m, n, k, transa, transb);

  EXPECT_LT(normalized_gemm_error(actual, expected, a, b, k), 32.0)
      << "m=" << m << " n=" << n << " k=" << k
      << " transa=" << transa << " transb=" << transb;
}

INSTANTIATE_TEST_SUITE_P(
    NonPowerOfTwoShapes,
    DgemmShapeTest,
    ::testing::Values(std::make_tuple(1, 1, 1, false, false),
                      std::make_tuple(1, 7, 3, false, false),
                      std::make_tuple(3, 5, 7, false, false),
                      std::make_tuple(5, 3, 7, false, false),
                      std::make_tuple(7, 11, 5, false, false),
                      std::make_tuple(11, 7, 13, false, false),
                      std::make_tuple(9, 5, 3, true, false),
                      std::make_tuple(5, 9, 3, false, true),
                      std::make_tuple(7, 5, 9, true, true),
                      std::make_tuple(13, 15, 17, false, false),
                      std::make_tuple(17, 13, 15, false, false)));

TEST(DgemmEdgeCases, HonorsBetaAndZeroInnerDimension) {
  const int m = 3;
  const int n = 5;
  const int k = 0;
  const auto a = std::vector<double>{};
  const auto b = std::vector<double>{};
  const auto c = matmul_with_api(a, b, m, n, k, false, false, 2.0, 3.0, 1.25);

  for (double value : c) {
    EXPECT_DOUBLE_EQ(value, 3.75);
  }
}

TEST(ApiSurface, VersionStringIsPresent) {
  ASSERT_NE(tensorscriptpp_version(), nullptr);
  EXPECT_STREQ(tensorscriptpp_version(), "0.1.0");
}

TEST(DgetrfEdgeCases, DetectsSingularTrailingPivot) {
  const int m = 3;
  const int n = 3;
  const int lda = 3;
  std::vector<double> a = {
      1.0, 2.0, 3.0,
      2.0, 4.0, 6.0,
      3.0, 6.0, 9.0};
  std::array<int, 3> ipiv = {0, 0, 0};
  int info = 0;

  dgetrf(&m, &n, a.data(), &lda, ipiv.data(), &info);

  EXPECT_EQ(info, 2);
}

TEST(DgetrfEdgeCases, HandlesRectangularFactorization) {
  const int m = 5;
  const int n = 3;
  const int lda = 5;
  auto a = make_matrix(m, n, 77);
  std::vector<int> ipiv(std::min(m, n), 0);
  int info = 0;

  dgetrf(&m, &n, a.data(), &lda, ipiv.data(), &info);

  EXPECT_EQ(info, 0);
  for (int pivot : ipiv) {
    EXPECT_GE(pivot, 1);
    EXPECT_LE(pivot, m);
  }
}

class DgesvShapeTest : public ::testing::TestWithParam<std::tuple<int, int>> {};

TEST_P(DgesvShapeTest, SolvesSystemsWithMultipleRhsAndOddSizes) {
  const auto [n, nrhs] = GetParam();
  const int lda = n;
  const int ldb = n;
  auto a = make_spd_matrix(n, 23 + n);
  const auto a_original = a;
  auto b = make_matrix(n, nrhs, 31 + 2 * n + nrhs);
  const auto b_original = b;
  std::vector<int> ipiv(n, 0);
  int info = 0;

  dgesv(&n, &nrhs, a.data(), &lda, ipiv.data(), b.data(), &ldb, &info);

  ASSERT_EQ(info, 0);
  EXPECT_LT(normalized_linear_residual(a_original, b, b_original, n, nrhs), 128.0);

  const double eps = std::numeric_limits<double>::epsilon();
  const double rcond = reciprocal_condition_estimate(a_original, n);
  const double kappa = rcond > 0.0 ? 1.0 / rcond : std::numeric_limits<double>::infinity();
  const double forward_tol =
      std::max(1.0, max_abs_value(b)) * std::max(64.0, 64.0 * kappa * eps);
  EXPECT_LT(solution_diff_vs_eigen(a_original, b, b_original, n, nrhs), forward_tol);
}

INSTANTIATE_TEST_SUITE_P(NonPowerOfTwoSolveShapes,
                         DgesvShapeTest,
                         ::testing::Values(std::make_tuple(1, 1),
                                           std::make_tuple(3, 1),
                                           std::make_tuple(5, 2),
                                           std::make_tuple(7, 3),
                                           std::make_tuple(9, 2),
                                           std::make_tuple(11, 4)));

TEST(DgetrsEdgeCases, RejectsUnsupportedTransposeMode) {
  const char trans = 'T';
  const int n = 3;
  const int nrhs = 1;
  const int lda = 3;
  const int ldb = 3;
  std::array<double, 9> a = {1.0, 0.0, 0.0,
                             0.0, 1.0, 0.0,
                             0.0, 0.0, 1.0};
  std::array<double, 3> b = {1.0, 2.0, 3.0};
  std::array<int, 3> ipiv = {1, 2, 3};
  int info = 0;

  dgetrs(&trans, &n, &nrhs, a.data(), &lda, ipiv.data(), b.data(), &ldb, &info);

  EXPECT_EQ(info, -1);
}

TEST(DgetrsEdgeCases, ReportsZeroDiagonalOnBacksolve) {
  const char trans = 'N';
  const int n = 3;
  const int nrhs = 1;
  const int lda = 3;
  const int ldb = 3;
  std::array<double, 9> lu = {1.0, 0.0, 0.0,
                              0.0, 0.0, 0.0,
                              0.0, 0.0, 2.0};
  std::array<double, 3> b = {1.0, 2.0, 3.0};
  std::array<int, 3> ipiv = {1, 2, 3};
  int info = 0;

  dgetrs(&trans, &n, &nrhs, lu.data(), &lda, ipiv.data(), b.data(), &ldb, &info);

  EXPECT_EQ(info, 2);
}

class DpotrfShapeTest : public ::testing::TestWithParam<std::tuple<int, char>> {};

TEST_P(DpotrfShapeTest, HandlesOddSizesForBothTriangleModes) {
  const auto [n, uplo] = GetParam();
  const int lda = n;
  auto a = make_spd_matrix(n, 57 + n);
  const auto original = a;
  int info = 0;

  dpotrf(&uplo, &n, a.data(), &lda, &info);

  ASSERT_EQ(info, 0);
  if (uplo == 'L') {
    for (int col = 0; col < n; ++col) {
      for (int row = 0; row < col; ++row) {
        EXPECT_DOUBLE_EQ(a[row + col * n], 0.0);
      }
    }
  } else {
    for (int col = 0; col < n; ++col) {
      for (int row = col + 1; row < n; ++row) {
        EXPECT_DOUBLE_EQ(a[row + col * n], 0.0);
      }
    }
  }

  if (uplo == 'L') {
    for (int col = 0; col < n; ++col) {
      for (int row = 0; row < n; ++row) {
        (void)row;
      }
    }
  }

  EXPECT_LT(normalized_cholesky_residual(a, original, n, uplo), 128.0);
}

INSTANTIATE_TEST_SUITE_P(NonPowerOfTwoCholeskyShapes,
                         DpotrfShapeTest,
                         ::testing::Values(std::make_tuple(1, 'L'),
                                           std::make_tuple(1, 'U'),
                                           std::make_tuple(3, 'L'),
                                           std::make_tuple(3, 'U'),
                                           std::make_tuple(5, 'L'),
                                           std::make_tuple(7, 'U'),
                                           std::make_tuple(9, 'L')));

TEST(DpotrfEdgeCases, ReportsNonPositiveDefiniteInput) {
  const int n = 3;
  const int lda = 3;
  const char uplo = 'L';
  std::array<double, 9> a = {
      1.0, 2.0, 3.0,
      2.0, 1.0, 4.0,
      3.0, 4.0, 1.0};
  int info = 0;

  dpotrf(&uplo, &n, a.data(), &lda, &info);

  EXPECT_GT(info, 0);
}

}  // namespace
