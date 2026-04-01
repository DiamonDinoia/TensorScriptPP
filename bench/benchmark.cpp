#include "tensorscriptpp/blas_lapack.h"
#include "tensorscriptpp/eigen_reference.h"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

std::vector<double> make_matrix(int rows, int cols, unsigned int seed) {
  std::srand(seed);
  std::vector<double> out(rows * cols);
  for (double &value : out) {
    value = (static_cast<double>(std::rand()) / RAND_MAX) - 0.5;
  }
  return out;
}

double run_dgemm(int n, int iterations) {
  const char trans = 'N';
  const double alpha = 1.0;
  const double beta = 0.0;
  const int lda = n;
  const int ldb = n;
  const int ldc = n;
  auto a = make_matrix(n, n, 1);
  auto b = make_matrix(n, n, 2);
  std::vector<double> c(n * n, 0.0);

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i) {
    std::fill(c.begin(), c.end(), 0.0);
    dgemm(&trans,
          &trans,
          &n,
          &n,
          &n,
          &alpha,
          a.data(),
          &lda,
          b.data(),
          &ldb,
          &beta,
          c.data(),
          &ldc);
  }
  const auto elapsed = std::chrono::steady_clock::now() - start;
  return std::chrono::duration<double, std::milli>(elapsed).count() / iterations;
}

double run_eigen(int n, int iterations) {
  auto a = make_matrix(n, n, 1);
  auto b = make_matrix(n, n, 2);
  std::vector<double> c(n * n, 0.0);

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i) {
    tensorscriptpp::eigen_reference_dgemm(a.data(), b.data(), c.data(), n, n, n);
  }
  const auto elapsed = std::chrono::steady_clock::now() - start;
  return std::chrono::duration<double, std::milli>(elapsed).count() / iterations;
}

}  // namespace

int main() {
  std::cout << "TensorScript++ benchmark\n";
  std::cout << "version: " << tensorscriptpp_version() << "\n\n";
  std::cout << std::left << std::setw(8) << "N" << std::setw(18) << "dgemm(ms)"
            << std::setw(18) << "eigen-ref(ms)" << "\n";

  for (int n : {128, 256, 512}) {
    const double tsp_ms = run_dgemm(n, 3);
    const double eig_ms = run_eigen(n, 3);
    std::cout << std::left << std::setw(8) << n << std::setw(18) << tsp_ms
              << std::setw(18) << eig_ms << "\n";
  }

  return 0;
}
