// Baseline (direct translation) of TileOps MoeGroupedGemmNopad3WGFusedActFwdOp on the
// ame_current target. Scalar FP32 reference loop (test_fused_moe_experts.py:569-585):
// every row slot belongs to expert e = max{j : offsets[j] <= slot}; for each output n:
//   gate = sum_k a[slot,k] * b[e, n, k]
//   up   = sum_k a[slot,k] * b[e, ffn+n, k]
//   c[slot,n] = silu(gate) * up        (silu(g) = g / (1 + exp(-g)), on the f32 accumulator)
// silu/sigmoid use the exp polynomial recipe (no libm): exp(d) = 2^n * e^fr with
// n = rne(d*log2e), fr = d - n*ln2, e^fr by a 7th-order Taylor. Every product loads
// both operands from memory inside the innermost loop; no AME matrix state is used.
module {
  func.func @ame_moe_gg_act(%a: !llvm.ptr, %b: !llvm.ptr, %sizes: !llvm.ptr, %offsets: !llvm.ptr, %out: !llvm.ptr, %numel: i64, %e: i64, %ffn: i64, %k: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %ok = arith.constant 0 : i32
    %zero_i = arith.constant 0 : i32
    %c127 = arith.constant 127 : i32
    %c23 = arith.constant 23 : i32
    %cm126 = arith.constant -126 : i32
    %zero_f = arith.constant 0.0 : f32
    %one_f = arith.constant 1.0 : f32
    %c_log2e = arith.constant 1.4426950408889634 : f32
    %c_off = arith.constant 12582912.0 : f32
    %c_ln2 = arith.constant 0.6931471805599453 : f32
    %c7 = arith.constant 0.0001984126984126984 : f32
    %c6 = arith.constant 0.001388888888888889 : f32
    %c5 = arith.constant 0.008333333333333333 : f32
    %c4 = arith.constant 0.041666666666666664 : f32
    %c3 = arith.constant 0.16666666666666666 : f32
    %c2 = arith.constant 0.5 : f32
    %f2 = arith.muli %two, %ffn : i64
    %gu = llvm.alloca %f2 x f32 : (i64) -> !llvm.ptr
    // ---- experts: rows [offsets[e], offsets[e+1]) ----
    scf.for %ei = %zero to %e step %one : i64 {
      %op = llvm.getelementptr %offsets[%ei] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %ostart32 = llvm.load %op : !llvm.ptr -> i32
      %sp = llvm.getelementptr %sizes[%ei] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %cnt32 = llvm.load %sp : !llvm.ptr -> i32
      %ostart = arith.extsi %ostart32 : i32 to i64
      %cnt = arith.extsi %cnt32 : i32 to i64
      %oend = arith.addi %ostart, %cnt : i64
      %haswork = arith.cmpi sgt, %cnt, %zero : i64
      scf.if %haswork {
        %e2f = arith.muli %ei, %f2 : i64
        %ebase = arith.muli %e2f, %k : i64
        scf.for %slot = %ostart to %oend step %one : i64 {
          %sk = arith.muli %slot, %k : i64
          // gu[n] = sum_k a[slot,k] * b[e,n,k]   (n < 2*ffn)
          scf.for %n = %zero to %f2 step %one : i64 {
            %acc = scf.for %kk = %zero to %k step %one iter_args(%s = %zero_f) -> f32 : i64 {
              %ai = arith.addi %sk, %kk : i64
              %ap = llvm.getelementptr %a[%ai] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %av = llvm.load %ap : !llvm.ptr -> f32
              %nk = arith.muli %n, %k : i64
              %wn = arith.addi %ebase, %nk : i64
              %wi = arith.addi %wn, %kk : i64
              %wp = llvm.getelementptr %b[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wv = llvm.load %wp : !llvm.ptr -> f32
              %pr = arith.mulf %av, %wv : f32
              %ns = arith.addf %s, %pr : f32
              scf.yield %ns : f32
            }
            %gp = llvm.getelementptr %gu[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %acc, %gp : f32, !llvm.ptr
          }
          // c[slot,n] = silu(gu[n]) * gu[ffn+n]
          scf.for %n = %zero to %ffn step %one : i64 {
            %gp = llvm.getelementptr %gu[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %g = llvm.load %gp : !llvm.ptr -> f32
            %nf = arith.addi %ffn, %n : i64
            %up = llvm.getelementptr %gu[%nf] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %u = llvm.load %up : !llvm.ptr -> f32
            %d = arith.negf %g : f32
            %y = arith.mulf %d, %c_log2e : f32
            %ya = arith.addf %y, %c_off : f32
            %ys = arith.subf %ya, %c_off : f32
            %ni = arith.fptosi %ys : f32 to i32
            %nc = arith.minsi %ni, %c127 : i32
            %nfv = arith.sitofp %nc : i32 to f32
            %nl = arith.mulf %nfv, %c_ln2 : f32
            %fr = arith.subf %d, %nl : f32
            %p7 = arith.mulf %fr, %c7 : f32
            %p6 = arith.addf %p7, %c6 : f32
            %p6b = arith.mulf %p6, %fr : f32
            %p5 = arith.addf %p6b, %c5 : f32
            %p5b = arith.mulf %p5, %fr : f32
            %p4 = arith.addf %p5b, %c4 : f32
            %p4b = arith.mulf %p4, %fr : f32
            %p3 = arith.addf %p4b, %c3 : f32
            %p3b = arith.mulf %p3, %fr : f32
            %p2 = arith.addf %p3b, %c2 : f32
            %p2b = arith.mulf %p2, %fr : f32
            %p1 = arith.addf %p2b, %one_f : f32
            %p1b = arith.mulf %p1, %fr : f32
            %p = arith.addf %p1b, %one_f : f32
            %n127 = arith.addi %nc, %c127 : i32
            %sh = arith.shli %n127, %c23 : i32
            %sf = arith.bitcast %sh : i32 to f32
            %rs = arith.mulf %p, %sf : f32
            %low = arith.cmpi slt, %nc, %cm126 : i32
            %ev = arith.select %low, %zero_f, %rs : f32
            %den = arith.addf %one_f, %ev : f32
            %sg = arith.divf %one_f, %den : f32
            %sv = arith.mulf %g, %sg : f32
            %cv = arith.mulf %sv, %u : f32
            %of0 = arith.muli %slot, %ffn : i64
            %oi = arith.addi %of0, %n : i64
            %opn = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %cv, %opn : f32, !llvm.ptr
          }
        }
      }
    }
    return %ok : i32
  }
}
