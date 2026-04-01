#include "tensorscriptpp/eigen_reference.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace tensorscriptpp {

void eigen_reference_dgemm(const double *a,
                           const double *b,
                           double *c,
                           int m,
                           int n,
                           int k) {
  Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>>
      lhs(a, m, k);
  Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>>
      rhs(b, k, n);
  Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> out(
      c, m, n);
  out.noalias() = lhs * rhs;
}

double max_abs_diff(const double *lhs, const double *rhs, int count) {
  double diff = 0.0;
  for (int i = 0; i < count; ++i) {
    diff = std::max(diff, std::fabs(lhs[i] - rhs[i]));
  }
  return diff;
}

}  // namespace tensorscriptpp
