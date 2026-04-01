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
        var n = a.shape[0];
        var nrhs = b.shape[1] || 1;
        var aPtr = wasm.exports.malloc(a.data.length * 8);
        var bPtr = wasm.exports.malloc(b.data.length * 8);
        var pivPtr = wasm.exports.malloc(n * 4);
        var intsPtr = wasm.exports.malloc(5 * 4);
        new Float64Array(wasm.exports.memory.buffer, aPtr, a.data.length).set(a.data);
        new Float64Array(wasm.exports.memory.buffer, bPtr, b.data.length).set(b.data);
        var ints = new Int32Array(wasm.exports.memory.buffer, intsPtr, 5);
        ints[0] = n;
        ints[1] = nrhs;
        ints[2] = n;
        ints[3] = b.shape[0];
        ints[4] = 0;

        wasm.exports.dgesv(
          intsPtr,
          intsPtr + 4,
          aPtr,
          intsPtr + 8,
          pivPtr,
          bPtr,
          intsPtr + 12,
          intsPtr + 16
        );

        if (ints[4] !== 0) {
          throw new Error("dgesv failed with info=" + ints[4]);
        }

        var out = new Float64Array(b.data.length);
        out.set(new Float64Array(wasm.exports.memory.buffer, bPtr, b.data.length));
        wasm.exports.free(aPtr);
        wasm.exports.free(bPtr);
        wasm.exports.free(pivPtr);
        wasm.exports.free(intsPtr);
        return RTV.tensor(out, b.shape);
      },
    };
  },
});
