// Baseline (direct translation) of TileOps FusedMoeFwdCbFwdOp on the ame_current target.
// Routing (fused_topk, sigmoid + correction_bias, renormalize): s_e = sigmoid(gating[t,e]),
// K-pass argmax on s_e + cb[e] (strict >, ties -> lower index), weights = unbiased s_e divided
// by their sum. Experts per (t,k): gate_up = hidden[t] @ w1[e].T, act = silu(gate_up[:F]) *
// gate_up[F:], down = act @ w2[e].T, out[t] += weight * down. Finally out *= 2.827.
// exp/sigmoid use the Taylor polynomial recipe (no libm). No AME matrix state in the baseline.
module {
  func.func @ame_fused_moe_cb(%hidden: !llvm.ptr, %gating: !llvm.ptr, %cb: !llvm.ptr, %w1: !llvm.ptr, %w2: !llvm.ptr, %out: !llvm.ptr, %t: i64, %e: i64, %k: i64, %h: i64, %f: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %ok = arith.constant 0 : i32
    %neg_one = arith.constant -1 : i64
    %c127 = arith.constant 127 : i32
    %c23 = arith.constant 23 : i32
    %cm126 = arith.constant -126 : i32
    %zero_f = arith.constant 0.0 : f32
    %one_f = arith.constant 1.0 : f32
    %neg_inf_bits = arith.constant -8388608 : i32
    %neg_inf = arith.bitcast %neg_inf_bits : i32 to f32
    %c_log2e = arith.constant 1.4426950408889634 : f32
    %c_off = arith.constant 12582912.0 : f32
    %c_ln2 = arith.constant 0.6931471805599453 : f32
    %c7 = arith.constant 0.0001984126984126984 : f32
    %c6 = arith.constant 0.001388888888888889 : f32
    %c5 = arith.constant 0.008333333333333333 : f32
    %c4 = arith.constant 0.041666666666666664 : f32
    %c3 = arith.constant 0.16666666666666666 : f32
    %c2 = arith.constant 0.5 : f32
    %scale = arith.constant 2.827 : f32
    %f2 = arith.muli %two, %f : i64
    // scratch: scores per token [E], ids [T*K], weights [T*K], gate_up [2F], act [F], down [H]
    %SC = llvm.alloca %e x f32 : (i64) -> !llvm.ptr
    %BI = llvm.alloca %e x f32 : (i64) -> !llvm.ptr
    %tk = arith.muli %t, %k : i64
    %IDS = llvm.alloca %tk x i64 : (i64) -> !llvm.ptr
    %WT = llvm.alloca %tk x f32 : (i64) -> !llvm.ptr
    %GU = llvm.alloca %f2 x f32 : (i64) -> !llvm.ptr
    %ACT = llvm.alloca %f x f32 : (i64) -> !llvm.ptr
    %DN = llvm.alloca %h x f32 : (i64) -> !llvm.ptr
    %th = arith.muli %t, %h : i64
    scf.for %i = %zero to %th step %one : i64 {
      %op0 = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %zero_f, %op0 : f32, !llvm.ptr
    }
    // ---- routing: per token, sigmoid scores, biased K-pass argmax, renormalize ----
    scf.for %ti = %zero to %t step %one : i64 {
      %te = arith.muli %ti, %e : i64
      %tik = arith.muli %ti, %k : i64
      scf.for %ei = %zero to %e step %one : i64 {
        %gi = arith.addi %te, %ei : i64
        %gp = llvm.getelementptr %gating[%gi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %g = llvm.load %gp : !llvm.ptr -> f32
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
        %sp = llvm.getelementptr %SC[%ei] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %sg, %sp : f32, !llvm.ptr
        %bp = llvm.getelementptr %cb[%ei] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %bv = llvm.load %bp : !llvm.ptr -> f32
        %bb = arith.addf %sg, %bv : f32
        %bip = llvm.getelementptr %BI[%ei] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %bb, %bip : f32, !llvm.ptr
      }
      scf.for %ki = %zero to %k step %one : i64 {
        // argmax over BI (strict >, ties -> lower index)
        %b0p = llvm.getelementptr %BI[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %b0 = llvm.load %b0p : !llvm.ptr -> f32
        %best:2 = scf.for %ei = %one to %e step %one iter_args(%bi = %zero, %bv_best = %b0) -> (i64, f32) : i64 {
          %bp = llvm.getelementptr %BI[%ei] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %bv = llvm.load %bp : !llvm.ptr -> f32
          %gt = arith.cmpf ogt, %bv, %bv_best : f32
          %nbi = arith.select %gt, %ei, %bi : i64
          %nbv = arith.select %gt, %bv, %bv_best : f32
          scf.yield %nbi, %nbv : i64, f32
        }
        %tki = arith.addi %tik, %ki : i64
        %idp = llvm.getelementptr %IDS[%tki] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %best#0, %idp : i64, !llvm.ptr
        %scp = llvm.getelementptr %SC[%best#0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %sv = llvm.load %scp : !llvm.ptr -> f32
        %wtp = llvm.getelementptr %WT[%tki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %sv, %wtp : f32, !llvm.ptr
        %bmp = llvm.getelementptr %BI[%best#0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %neg_inf, %bmp : f32, !llvm.ptr
      }
      // renormalize: w_k /= sum_k w_k
      %sumr = scf.for %ki = %zero to %k step %one iter_args(%s = %zero_f) -> f32 : i64 {
        %tki = arith.addi %tik, %ki : i64
        %wtp = llvm.getelementptr %WT[%tki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %wv = llvm.load %wtp : !llvm.ptr -> f32
        %ns = arith.addf %s, %wv : f32
        scf.yield %ns : f32
      }
      %inv = arith.divf %one_f, %sumr : f32
      scf.for %ki = %zero to %k step %one : i64 {
        %tki = arith.addi %tik, %ki : i64
        %wtp = llvm.getelementptr %WT[%tki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %wv = llvm.load %wtp : !llvm.ptr -> f32
        %wn = arith.mulf %wv, %inv : f32
        llvm.store %wn, %wtp : f32, !llvm.ptr
      }
    }
    // ---- experts: for each (t,k) pair, gate_up / silu_and_mul / down, accumulate weighted ----
    scf.for %ti = %zero to %t step %one : i64 {
      %tik = arith.muli %ti, %k : i64
      %th0 = arith.muli %ti, %h : i64
      scf.for %ki = %zero to %k step %one : i64 {
        %idx = arith.addi %tik, %ki : i64
        %idp = llvm.getelementptr %IDS[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %eid = llvm.load %idp : !llvm.ptr -> i64
        %wp = llvm.getelementptr %WT[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %wgt = llvm.load %wp : !llvm.ptr -> f32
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
          %gp = llvm.getelementptr %GU[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %acc, %gp : f32, !llvm.ptr
        }
        scf.for %j = %zero to %f step %one : i64 {
          %gp = llvm.getelementptr %GU[%j] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %g = llvm.load %gp : !llvm.ptr -> f32
          %ju = arith.addi %f, %j : i64
          %up = llvm.getelementptr %GU[%ju] : (!llvm.ptr, i64) -> !llvm.ptr, f32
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
          %ap = llvm.getelementptr %ACT[%j] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %av, %ap : f32, !llvm.ptr
        }
        scf.for %hh = %zero to %h step %one : i64 {
          %acc = scf.for %jj = %zero to %f step %one iter_args(%a = %zero_f) -> f32 : i64 {
            %ap = llvm.getelementptr %ACT[%jj] : (!llvm.ptr, i64) -> !llvm.ptr, f32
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
          %dp = llvm.getelementptr %DN[%hh] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %acc, %dp : f32, !llvm.ptr
        }
        scf.for %hh = %zero to %h step %one : i64 {
          %dp = llvm.getelementptr %DN[%hh] : (!llvm.ptr, i64) -> !llvm.ptr, f32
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
    // ---- routed scaling factor ----
    scf.for %i = %zero to %th step %one : i64 {
      %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %ov = llvm.load %op : !llvm.ptr -> f32
      %nv = arith.mulf %ov, %scale : f32
      llvm.store %nv, %op : f32, !llvm.ptr
    }
    return %ok : i32
  }
}
