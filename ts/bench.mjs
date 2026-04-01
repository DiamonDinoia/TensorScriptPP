import { readFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";

function randomMatrix(rows, cols, seed) {
  let state = seed | 0;
  const out = new Float64Array(rows * cols);
  for (let i = 0; i < out.length; i++) {
    state = (1664525 * state + 1013904223) | 0;
    out[i] = ((state >>> 0) / 0xffffffff) - 0.5;
  }
  return out;
}

async function instantiate(buffer) {
  const imports = {
    env: {
      emscripten_notify_memory_growth: () => {},
    },
    wasi_snapshot_preview1: {
      fd_close: () => 0,
      fd_seek: () => 0,
      fd_write: () => 0,
      fd_read: () => 0,
      fd_fdstat_get: () => 0,
      fd_prestat_get: () => -1,
      fd_prestat_dir_name: () => -1,
      environ_sizes_get: () => 0,
      environ_get: () => 0,
      args_sizes_get: () => 0,
      args_get: () => 0,
      proc_exit: () => 0,
      clock_time_get: () => 0,
    },
  };
  const result = await WebAssembly.instantiate(buffer, imports);
  return result.instance.exports;
}

async function loadModule(path) {
  const data = await readFile(path);
  const buffer = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
  return instantiate(buffer);
}

function readCString(memory, ptr) {
  const bytes = new Uint8Array(memory.buffer);
  let end = ptr;
  while (bytes[end] !== 0) end += 1;
  return new TextDecoder().decode(bytes.slice(ptr, end));
}

function moduleVersion(module) {
  return module.tensorscriptpp_version
    ? readCString(module.memory, module.tensorscriptpp_version())
    : "unknown";
}

function runDgemm(module, a, b, m, n, k) {
  const aPtr = module.malloc(a.byteLength);
  const bPtr = module.malloc(b.byteLength);
  const cPtr = module.malloc(m * n * 8);
  const transaPtr = module.malloc(1);
  const transbPtr = module.malloc(1);
  const intPtr = module.malloc(6 * 4);
  const scalarPtr = module.malloc(2 * 8);

  new Float64Array(module.memory.buffer, aPtr, a.length).set(a);
  new Float64Array(module.memory.buffer, bPtr, b.length).set(b);
  new Uint8Array(module.memory.buffer, transaPtr, 1)[0] = "N".charCodeAt(0);
  new Uint8Array(module.memory.buffer, transbPtr, 1)[0] = "N".charCodeAt(0);

  const ints = new Int32Array(module.memory.buffer, intPtr, 6);
  ints[0] = m;
  ints[1] = n;
  ints[2] = k;
  ints[3] = m;
  ints[4] = k;
  ints[5] = m;

  const scalars = new Float64Array(module.memory.buffer, scalarPtr, 2);
  scalars[0] = 1.0;
  scalars[1] = 0.0;

  module.dgemm(
    transaPtr,
    transbPtr,
    intPtr,
    intPtr + 4,
    intPtr + 8,
    scalarPtr,
    aPtr,
    intPtr + 12,
    bPtr,
    intPtr + 16,
    scalarPtr + 8,
    cPtr,
    intPtr + 20,
  );

  const out = new Float64Array(m * n);
  out.set(new Float64Array(module.memory.buffer, cPtr, m * n));

  module.free(aPtr);
  module.free(bPtr);
  module.free(cPtr);
  module.free(transaPtr);
  module.free(transbPtr);
  module.free(intPtr);
  module.free(scalarPtr);

  return out;
}

function maxDiff(lhs, rhs) {
  let diff = 0;
  for (let i = 0; i < lhs.length; i++) diff = Math.max(diff, Math.abs(lhs[i] - rhs[i]));
  return diff;
}

async function timeBackend(backend, a, b, m, n, k, iterations) {
  const start = performance.now();
  for (let i = 0; i < iterations; i++) runDgemm(backend.module, a, b, m, n, k);
  return (performance.now() - start) / iterations;
}

async function main() {
  const baseDir = dirname(fileURLToPath(import.meta.url));
  const wasmDir = join(baseDir, "wasm");
  const backends = [
    { id: "tensorscriptpp", module: await loadModule(join(wasmDir, "tensorscriptpp.wasm")) },
    { id: "eigen", module: await loadModule(join(wasmDir, "eigen.wasm")) },
  ];

  console.log("TensorScript++ WASM benchmark");
  for (const backend of backends) {
    console.log(`  ${backend.id}: ${moduleVersion(backend.module)}`);
  }
  console.log("");
  console.log("shape           | tensorscriptpp ms | eigen ms | tsp/eigen | max diff");

  for (const [m, n, k] of [
    [127, 127, 127],
    [255, 255, 255],
    [511, 511, 511],
    [192, 144, 224],
  ]) {
    const a = randomMatrix(m, k, m + n + k);
    const b = randomMatrix(k, n, m * n + k);
    const tspResult = runDgemm(backends[0].module, a, b, m, n, k);
    const eigResult = runDgemm(backends[1].module, a, b, m, n, k);
    const tspMs = await timeBackend(backends[0], a, b, m, n, k, 5);
    const eigMs = await timeBackend(backends[1], a, b, m, n, k, 5);
    const shape = `${m}x${k} * ${k}x${n}`.padEnd(15, " ");
    console.log(
      `${shape} | ${tspMs.toFixed(3).padStart(17)} | ${eigMs.toFixed(3).padStart(8)} | ${(
        tspMs / eigMs
      )
        .toFixed(2)
        .padStart(9)} | ${maxDiff(tspResult, eigResult).toExponential(2)}`
    );
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
