// Baseline (direct translation) of TileOps FusedMoEExpertsNopadPersistent3WGFwdOp on the
// ame_current target. Scalar FP32 reference loop: for every (token, k) pair with expert
// e = topk_ids[t][k] (the nopad permute/unpermute only move rows, so the pairs are
// processed directly):
//   gu[n]  = sum_h hidden[t][h] * w1[e][n][h]        (n < 2F)
//   act[j] = silu(gu[j]) * gu[F+j]                    (j < F)
//   down[h] = sum_j act[j] * w2[e][h][j]              (h < H)
//   out[t][h] += topk_w[t][k] * down[h]
// silu/sigmoid use the exp polynomial recipe (no libm): exp(d) = 2^n * e^fr with
// n = rne(d*log2e), fr = d - n*ln2, e^fr by a 7th-order Taylor. Every product loads
// both operands from memory inside the innermost loop; no AME matrix state is used.
module {
  func.func @ame_moe_experts(%hidden: !llvm.ptr, %w1: !llvm.ptr, %w2: !llvm.ptr, %topk_w: !llvm.ptr, %topk_ids: !llvm.ptr, %out: !llvm.ptr, %t: i64, %e: i64, %k: i64, %h: i64, %f: i64) -> i32 {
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
    %neg_inf_i = arith.constant -8388608 : i32
    %neg_inf = arith.bitcast %neg_inf_i : i32 to f32
    %f2 = arith.muli %two, %f : i64
    %gu = llvm.alloca %f2 x f32 : (i64) -> !llvm.ptr
    %act = llvm.alloca %f x f32 : (i64) -> !llvm.ptr
    %down = llvm.alloca %h x f32 : (i64) -> !llvm.ptr
    // ---- zero the output (the driver fills it with 0xa5) ----
    %th = arith.muli %t, %h : i64
    scf.for %i = %zero to %th step %one : i64 {
      %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %zero_f, %op : f32, !llvm.ptr
    }
    // ---- experts: per (token, k) pair: gate_up GEMM, silu*up, down GEMM, weighted accumulate ----
    scf.for %ti = %zero to %t step %one : i64 {
      %tik = arith.muli %ti, %k : i64
      %th0 = arith.muli %ti, %h : i64
      scf.for %ki = %zero to %k step %one : i64 {
        %idx = arith.addi %tik, %ki : i64
        %ip = llvm.getelementptr %topk_ids[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %eid32 = llvm.load %ip : !llvm.ptr -> i32
        %wp = llvm.getelementptr %topk_w[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %wgt = llvm.load %wp : !llvm.ptr -> f32
        %eid = arith.extsi %eid32 : i32 to i64
        // gu[n] = sum_h hidden[t][h] * w1[e][n][h]
        scf.for %n = %zero to %f2 step %one : i64 {
          %acc = scf.for %hh = %zero to %h step %one iter_args(%a = %zero_f) -> f32 : i64 {
            %xi = arith.addi %th0, %hh : i64
            %xp = llvm.getelementptr %hidden[%xi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %xv = llvm.load %xp : !llvm.ptr -> f32
            %en = arith.muli %eid, %f2 : i64
            %en1 = arith.addi %en, %n : i64
            %en2 = arith.muli %en1, %h : i64
            %wi = arith.addi %en2, %hh : i64
            %wpt = llvm.getelementptr %w1[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %wv = llvm.load %wpt : !llvm.ptr -> f32
            %pr = arith.mulf %xv, %wv : f32
            %na = arith.addf %a, %pr : f32
            scf.yield %na : f32
          }
          %gp = llvm.getelementptr %gu[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %acc, %gp : f32, !llvm.ptr
        }
        // act[j] = silu(gu[j]) * gu[F+j], silu(g) = g / (1 + exp(-g))
        scf.for %j = %zero to %f step %one : i64 {
          %gp = llvm.getelementptr %gu[%j] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %g = llvm.load %gp : !llvm.ptr -> f32
          %ju = arith.addi %f, %j : i64
          %up = llvm.getelementptr %gu[%ju] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %u = llvm.load %up : !llvm.ptr -> f32
          %d = arith.negf %g : f32
          %y = arith.mulf %d, %c_log2e : f32
          %ya = arith.addf %y, %c_off : f32
          %ys = arith.subf %ya, %c_off : f32
          %ni = arith.fptosi %ys : f32 to i32
          %nc = arith.minsi %ni, %c127 : i32
          %nf = arith.sitofp %nc : i32 to f32
          %nl = arith.mulf %nf, %c_ln2 : f32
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
          %av = arith.mulf %sv, %u : f32
          %ap = llvm.getelementptr %act[%j] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %av, %ap : f32, !llvm.ptr
        }
        // down[hh] = sum_j act[j] * w2[e][hh][j]
        scf.for %hh = %zero to %h step %one : i64 {
          %acc = scf.for %jj = %zero to %f step %one iter_args(%a = %zero_f) -> f32 : i64 {
            %ap = llvm.getelementptr %act[%jj] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %av = llvm.load %ap : !llvm.ptr -> f32
            %eh = arith.muli %eid, %h : i64
            %eh1 = arith.addi %eh, %hh : i64
            %eh2 = arith.muli %eh1, %f : i64
            %wi = arith.addi %eh2, %jj : i64
            %wpt = llvm.getelementptr %w2[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %wv = llvm.load %wpt : !llvm.ptr -> f32
            %pr = arith.mulf %av, %wv : f32
            %na = arith.addf %a, %pr : f32
            scf.yield %na : f32
          }
          %dp = llvm.getelementptr %down[%hh] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %acc, %dp : f32, !llvm.ptr
        }
        // out[t][hh] += weight * down[hh]
        scf.for %hh = %zero to %h step %one : i64 {
          %dp = llvm.getelementptr %down[%hh] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %dv = llvm.load %dp : !llvm.ptr -> f32
          %wd = arith.mulf %wgt, %dv : f32
          %oi = arith.addi %th0, %hh : i64
          %op = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %ov = llvm.load %op : !llvm.ptr -> f32
          %nv = arith.addf %ov, %wd : f32
          llvm.store %nv, %op : f32, !llvm.ptr
        }
      }
    }
    return %ok : i32
  }
}
