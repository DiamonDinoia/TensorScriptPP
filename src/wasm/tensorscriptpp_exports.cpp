#include "tensorscriptpp/blas_lapack.h"

int tensorscriptpp_wasm_exports_anchor() {
  return tensorscriptpp_version() != nullptr ? 0 : 1;
}
