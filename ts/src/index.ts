export interface TensorScriptPPModule {
  memory: WebAssembly.Memory;
  tensorscriptpp_version?: () => number;
  malloc(size: number): number;
  free(ptr: number): void;
  dgemm(
    transa: number,
    transb: number,
    m: number,
    n: number,
    k: number,
    alpha: number,
    a: number,
    lda: number,
    b: number,
    ldb: number,
    beta: number,
    c: number,
    ldc: number
  ): void;
}

const textDecoder = new TextDecoder();

async function instantiate(buffer: ArrayBuffer): Promise<WebAssembly.Instance> {
  const imports = {
    env: {
      emscripten_notify_memory_growth: () => {}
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
      clock_time_get: () => 0
    }
  };
  const result = await WebAssembly.instantiate(buffer, imports);
  return result.instance;
}

export async function loadTensorScriptPP(
  source: string | URL | ArrayBuffer
): Promise<TensorScriptPPModule> {
  const buffer =
    source instanceof ArrayBuffer
      ? source
      : await fetch(source).then(resp => resp.arrayBuffer());
  return instantiate(buffer).then(instance => instance.exports as unknown as TensorScriptPPModule);
}

export async function loadTensorScriptPPFromFile(path: string): Promise<TensorScriptPPModule> {
  const fs = await import("node:fs/promises");
  const data = await fs.readFile(path);
  const buffer = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
  return loadTensorScriptPP(buffer);
}

export function readCString(module: TensorScriptPPModule, ptr: number): string {
  const bytes = new Uint8Array(module.memory.buffer);
  let end = ptr;
  while (bytes[end] !== 0) end += 1;
  return textDecoder.decode(bytes.slice(ptr, end));
}

export function moduleVersion(module: TensorScriptPPModule): string {
  if (!module.tensorscriptpp_version) return "unknown";
  return readCString(module, module.tensorscriptpp_version());
}

export async function dgemm(
  module: TensorScriptPPModule,
  a: Float64Array,
  b: Float64Array,
  m: number,
  n: number,
  k: number
): Promise<Float64Array> {
  const bytesA = a.byteLength;
  const bytesB = b.byteLength;
  const bytesC = m * n * 8;
  const aPtr = module.malloc(bytesA);
  const bPtr = module.malloc(bytesB);
  const cPtr = module.malloc(bytesC);
  const transPtrA = module.malloc(1);
  const transPtrB = module.malloc(1);
  const mPtr = module.malloc(4);
  const nPtr = module.malloc(4);
  const kPtr = module.malloc(4);
  const ldaPtr = module.malloc(4);
  const ldbPtr = module.malloc(4);
  const ldcPtr = module.malloc(4);
  const alphaPtr = module.malloc(8);
  const betaPtr = module.malloc(8);
  new Float64Array(module.memory.buffer, aPtr, a.length).set(a);
  new Float64Array(module.memory.buffer, bPtr, b.length).set(b);
  new Uint8Array(module.memory.buffer, transPtrA, 1)[0] = "N".charCodeAt(0);
  new Uint8Array(module.memory.buffer, transPtrB, 1)[0] = "N".charCodeAt(0);
  new Int32Array(module.memory.buffer, mPtr, 1)[0] = m;
  new Int32Array(module.memory.buffer, nPtr, 1)[0] = n;
  new Int32Array(module.memory.buffer, kPtr, 1)[0] = k;
  new Int32Array(module.memory.buffer, ldaPtr, 1)[0] = m;
  new Int32Array(module.memory.buffer, ldbPtr, 1)[0] = k;
  new Int32Array(module.memory.buffer, ldcPtr, 1)[0] = m;
  new Float64Array(module.memory.buffer, alphaPtr, 1)[0] = 1.0;
  new Float64Array(module.memory.buffer, betaPtr, 1)[0] = 0.0;
  module.dgemm(
    transPtrA,
    transPtrB,
    mPtr,
    nPtr,
    kPtr,
    alphaPtr,
    aPtr,
    ldaPtr,
    bPtr,
    ldbPtr,
    betaPtr,
    cPtr,
    ldcPtr
  );
  const c = new Float64Array(m * n);
  c.set(new Float64Array(module.memory.buffer, cPtr, m * n));
  module.free(aPtr);
  module.free(bPtr);
  module.free(cPtr);
  module.free(transPtrA);
  module.free(transPtrB);
  module.free(mPtr);
  module.free(nPtr);
  module.free(kPtr);
  module.free(ldaPtr);
  module.free(ldbPtr);
  module.free(ldcPtr);
  module.free(alphaPtr);
  module.free(betaPtr);
  return c;
}

export function randomMatrix(rows: number, cols: number, seed: number): Float64Array {
  let state = seed | 0;
  const out = new Float64Array(rows * cols);
  for (let i = 0; i < out.length; i++) {
    state = (1664525 * state + 1013904223) | 0;
    out[i] = ((state >>> 0) / 0xffffffff) - 0.5;
  }
  return out;
}
