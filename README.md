# TensorScript++

TensorScript++ is a C++-first linear algebra project that exposes BLAS/LAPACK-style entry points, builds to WebAssembly with CMake + Emscripten, and includes a thin TypeScript loader plus a MIP/Numbl package template for testing and benchmarking.

## Current scope

This bootstrap implements:

- BLAS `dgemm`
- LAPACK `dgetrf`, `dgetrs`, `dgesv`, `dpotrf`
- A WebAssembly build target exporting standard BLAS/LAPACK symbol names
- An Eigen-based reference backend for tests and benchmarking
- A native benchmark executable
- A TypeScript loader/helper package
- A MIP/Numbl package template under `packages/mip/tensorscriptpp`

## Repository layout

- `include/tensorscriptpp/`: public headers
- `src/blas/`: BLAS kernels
- `src/lapack/`: LAPACK kernels
- `src/backends/eigen/`: Eigen reference implementations
- `src/wasm/`: WASM-specific entry point wiring
- `tests/`: GoogleTest-based tests
- `bench/`: native benchmarks
- `ts/`: thin TypeScript loader
- `packages/mip/`: MIP/Numbl package template

## Build

Native:

```bash
cmake --preset native-debug
cmake --build --preset build-native-debug
ctest --test-dir build/native-debug
```

WASM:

```bash
emcmake cmake --preset wasm-release
cmake --build --preset build-wasm-release
```

If you already have a local Eigen checkout, point CMake at it to avoid network fetches:

```bash
cmake --preset native-debug -DTENSORSCRIPTPP_EIGEN_SOURCE_DIR=/home/marco/repos/eigen
```

## MIP / Numbl

The package template at `packages/mip/tensorscriptpp/releases/0.1.0` follows the `mip-core` `prepare.yaml` + `build_script` flow. The Numbl-facing wrappers are JS companions that expect a colocated `tensorscriptpp.wasm` artifact exposing `dgemm` and `dgesv`.
