// wasm: tensorscriptpp
register({
  resolve: function () {
    return {
      outputTypes: [{ kind: "tensor", dtype: "double" }],
      apply: function (args) {
        if (!wasm) {
          throw new Error("TensorScript++ WASM module is not loaded");
        }
        var a = args[0];
        var b = args[1];
        var m = a.shape[0];
        var k = a.shape[1];
        var n = b.shape[1];
        var bytesA = a.data.length * 8;
        var bytesB = b.data.length * 8;
        var bytesC = m * n * 8;
        var aPtr = wasm.exports.malloc(bytesA);
        var bPtr = wasm.exports.malloc(bytesB);
        var cPtr = wasm.exports.malloc(bytesC);
        new Float64Array(wasm.exports.memory.buffer, aPtr, a.data.length).set(a.data);
        new Float64Array(wasm.exports.memory.buffer, bPtr, b.data.length).set(b.data);

        var trans = new Uint8Array(wasm.exports.memory.buffer, wasm.exports.malloc(1), 1);
        trans[0] = "N".charCodeAt(0);
        var scratch = new Int32Array(wasm.exports.memory.buffer, wasm.exports.malloc(7 * 4), 7);
        var alphaBeta = new Float64Array(wasm.exports.memory.buffer, wasm.exports.malloc(2 * 8), 2);
        scratch[0] = m;
        scratch[1] = n;
        scratch[2] = k;
        scratch[3] = m;
        scratch[4] = k;
        scratch[5] = m;
        alphaBeta[0] = 1.0;
        alphaBeta[1] = 0.0;

        wasm.exports.dgemm(
          trans.byteOffset,
          trans.byteOffset,
          scratch.byteOffset,
          scratch.byteOffset + 4,
          scratch.byteOffset + 8,
          alphaBeta.byteOffset,
          aPtr,
          scratch.byteOffset + 12,
          bPtr,
          scratch.byteOffset + 16,
          alphaBeta.byteOffset + 8,
          cPtr,
          scratch.byteOffset + 20
        );

        var out = new Float64Array(m * n);
        out.set(new Float64Array(wasm.exports.memory.buffer, cPtr, m * n));
        wasm.exports.free(aPtr);
        wasm.exports.free(bPtr);
        wasm.exports.free(cPtr);
        wasm.exports.free(trans.byteOffset);
        wasm.exports.free(scratch.byteOffset);
        wasm.exports.free(alphaBeta.byteOffset);
        return RTV.tensor(out, [m, n]);
      },
    };
  },
});
