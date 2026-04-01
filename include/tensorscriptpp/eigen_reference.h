#pragma once

namespace tensorscriptpp {

void eigen_reference_dgemm(const double *a,
                           const double *b,
                           double *c,
                           int m,
                           int n,
                           int k);

double max_abs_diff(const double *lhs, const double *rhs, int count);

}
