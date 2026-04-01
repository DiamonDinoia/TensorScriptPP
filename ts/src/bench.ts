import { performance } from "node:perf_hooks";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  dgemm,
  loadTensorScriptPPFromFile,
  moduleVersion,
  randomMatrix,
  type TensorScriptPPModule,
} from "./index.js";

type Backend = {
  id: string;
  module: TensorScriptPPModule;
};

async function loadBackends(): Promise<Backend[]> {
  const baseDir = join(dirname(fileURLToPath(import.meta.url)), "..", "wasm");
  const backends = await Promise.all([
    loadTensorScriptPPFromFile(join(baseDir, "tensorscriptpp.wasm")).then(module => ({
      id: `tensorscriptpp (${moduleVersion(module)})`,
      module,
    })),
    loadTensorScriptPPFromFile(join(baseDir, "eigen.wasm")).then(module => ({
      id: `eigen (${moduleVersion(module)})`,
      module,
    })),
  ]);
  return backends;
}

async function timeBackend(
  backend: Backend,
  a: Float64Array,
  b: Float64Array,
  m: number,
  n: number,
  k: number,
  iterations: number
): Promise<number> {
  const start = performance.now();
  for (let i = 0; i < iterations; i++) {
    await dgemm(backend.module, a, b, m, n, k);
  }
  return (performance.now() - start) / iterations;
}

async function verifyAgreement(
  backends: Backend[],
  a: Float64Array,
  b: Float64Array,
  m: number,
  n: number,
  k: number
): Promise<number> {
  const results = await Promise.all(backends.map(backend => dgemm(backend.module, a, b, m, n, k)));
  const lhs = results[0];
  const rhs = results[1];
  let maxDiff = 0;
  for (let i = 0; i < lhs.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(lhs[i] - rhs[i]));
  }
  return maxDiff;
}

async function main(): Promise<void> {
  const backends = await loadBackends();
  const shapes: Array<[number, number, number]> = [
    [127, 127, 127],
    [255, 255, 255],
    [511, 511, 511],
    [192, 144, 224],
  ];

  console.log("TensorScript++ WASM benchmark");
  console.log(backends.map(backend => backend.id).join(" vs "));
  console.log("");
  console.log("shape           | tensorscriptpp ms | eigen ms | ratio | max diff");

  for (const [m, n, k] of shapes) {
    const a = randomMatrix(m, k, m + n + k);
    const b = randomMatrix(k, n, m * n + k);
    const maxDiff = await verifyAgreement(backends, a, b, m, n, k);
    const tspMs = await timeBackend(backends[0], a, b, m, n, k, 5);
    const eigMs = await timeBackend(backends[1], a, b, m, n, k, 5);
    const ratio = eigMs > 0 ? (tspMs / eigMs).toFixed(2) : "inf";
    const label = `${m}x${k} * ${k}x${n}`.padEnd(15, " ");
    console.log(
      `${label} | ${tspMs.toFixed(3).padStart(17)} | ${eigMs
        .toFixed(3)
        .padStart(8)} | ${ratio.padStart(5)} | ${maxDiff.toExponential(2)}`
    );
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
