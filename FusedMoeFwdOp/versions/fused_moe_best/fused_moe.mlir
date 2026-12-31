// Candidate fused_moe v4 (expert-grouped counting sort, M=2 token rows x N=4 output rows,
// register accumulators, explicit llvm.intr.fma, K step unrolled, ame_current).
//
// Routing = softmax (Taylor exp recipe, RNE via 1.5*2^23) + K-pass argmax (strict >, ties ->
// lower index), weight = p_e.  The T*K (token,k) pairs are grouped by expert id with a counting
// sort (exactly the nopad permute), then each expert processes its pairs two rows at a time
// (M=2) with four output rows (N=4) held in FP registers across the whole reduction, so every
// weight load is shared by 2 tokens.  Odd pair counts use a zero row for the pad token and skip
// its stores.  gate_up and down share the blocked loop; the weighted sum is a final per-token
// pass (no read-modify-write of out).  Shapes with 2F % 4 != 0 or H % 4 != 0 take the direct
// loop.  silu/sigmoid use the exp polynomial recipe (no libm): exp(d) = 2^n * e^fr, Taylor(7)
// (routing) and Taylor(4) fma-Horner (silu, r2a).  r2a: silu loop with 6 pointer iter_args,
// copysign rounding (fsgnj.s), branch-free exponent clamp; final pass specialised for K == 2.
module {
  func.func @ame_fused_moe(%hidden: !llvm.ptr, %gating: !llvm.ptr, %w1: !llvm.ptr, %w2: !llvm.ptr, %out: !llvm.ptr, %t: i64, %e: i64, %k: i64, %h: i64, %f: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %three = arith.constant 3 : i64
    %four = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %ok = arith.constant 0 : i32
    %c127 = arith.constant 127 : i32
    %c23 = arith.constant 23 : i32
    %cm126 = arith.constant -126 : i32
    %zero_i = arith.constant 0 : i32
    %one_i = arith.constant 1 : i32
    %neg_one_i = arith.constant -1 : i32
    %neg_one_f = arith.constant -1.0 : f32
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
    %c_neg_log2e = arith.constant -1.4426950408889634 : f32
    %c_neg_ln2 = arith.constant -0.6931471805599453 : f32
    %c31 = arith.constant 31 : i32
    %neg_inf_i = arith.constant -8388608 : i32
    %neg_inf = arith.bitcast %neg_inf_i : i32 to f32
    %f2 = arith.muli %two, %f : i64
    %tk = arith.muli %t, %k : i64
    %tkh = arith.muli %tk, %h : i64
    %ep1 = arith.addi %e, %one : i64
    %fr4 = arith.remsi %f2, %four : i64
    %hr4 = arith.remsi %h, %four : i64
    %fok = arith.cmpi eq, %fr4, %zero : i64
    %hok = arith.cmpi eq, %hr4, %zero : i64
    %friendly = arith.andi %fok, %hok : i1
    %ex = llvm.alloca %e x f32 : (i64) -> !llvm.ptr
    %ids = llvm.alloca %tk x i32 : (i64) -> !llvm.ptr
    %wts = llvm.alloca %tk x f32 : (i64) -> !llvm.ptr
    %DN = llvm.alloca %tkh x f32 : (i64) -> !llvm.ptr
    %GU4 = arith.muli %two, %f2 : i64
    %GU = llvm.alloca %GU4 x f32 : (i64) -> !llvm.ptr
    %ACT2 = arith.muli %two, %f : i64
    %ACT = llvm.alloca %ACT2 x f32 : (i64) -> !llvm.ptr
    %gu = llvm.alloca %f2 x f32 : (i64) -> !llvm.ptr
    %act = llvm.alloca %f x f32 : (i64) -> !llvm.ptr
    %down = llvm.alloca %h x f32 : (i64) -> !llvm.ptr
    %ZR = llvm.alloca %h x i32 : (i64) -> !llvm.ptr
    %CNT = llvm.alloca %e x i32 : (i64) -> !llvm.ptr
    %FILL = llvm.alloca %e x i32 : (i64) -> !llvm.ptr
    %OFF = llvm.alloca %ep1 x i32 : (i64) -> !llvm.ptr
    %PERM = llvm.alloca %tk x i32 : (i64) -> !llvm.ptr
    %TPRM = llvm.alloca %tk x i32 : (i64) -> !llvm.ptr
    // ---- routing per token: max, exp(d), sum, K-pass argmax ----
    scf.for %ti = %zero to %t step %one : i64 {
      %te = arith.muli %ti, %e : i64
      %mx = scf.for %j = %zero to %e step %one iter_args(%m = %neg_inf) -> f32 : i64 {
        %gj = arith.addi %te, %j : i64
        %gp = llvm.getelementptr %gating[%gj] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %gv = llvm.load %gp : !llvm.ptr -> f32
        %nm = arith.maximumf %m, %gv : f32
        scf.yield %nm : f32
      }
      %sum = scf.for %j = %zero to %e step %one iter_args(%s = %zero_f) -> f32 : i64 {
        %gj = arith.addi %te, %j : i64
        %gp = llvm.getelementptr %gating[%gj] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %gv = llvm.load %gp : !llvm.ptr -> f32
        %d = arith.subf %gv, %mx : f32
        %ry = arith.mulf %d, %c_log2e : f32
        %rya = arith.addf %ry, %c_off : f32
        %rys = arith.subf %rya, %c_off : f32
        %rni0 = arith.fptosi %rys : f32 to i32
        %rni = arith.maxsi %rni0, %cm126 : i32
        %rnf = arith.sitofp %rni : i32 to f32
        %rnl = arith.mulf %rnf, %c_ln2 : f32
        %rfr = arith.subf %d, %rnl : f32
        %rq0a = arith.mulf %rfr, %c7 : f32
        %rq0b = arith.mulf %rq0a, %rfr : f32
        %rq1a = arith.addf %rq0b, %c6 : f32
        %rq1b = arith.mulf %rq1a, %rfr : f32
        %rq2a = arith.addf %rq1b, %c5 : f32
        %rq2b = arith.mulf %rq2a, %rfr : f32
        %rq3a = arith.addf %rq2b, %c4 : f32
        %rq3b = arith.mulf %rq3a, %rfr : f32
        %rq4a = arith.addf %rq3b, %c3 : f32
        %rq4b = arith.mulf %rq4a, %rfr : f32
        %rq5a = arith.addf %rq4b, %c2 : f32
        %rq5b = arith.mulf %rq5a, %rfr : f32
        %rp1 = arith.addf %rq5b, %one_f : f32
        %rp1b = arith.mulf %rp1, %rfr : f32
        %rp = arith.addf %rp1b, %one_f : f32
        %rn127 = arith.addi %rni, %c127 : i32
        %rsh = arith.shli %rn127, %c23 : i32
        %rsf = arith.bitcast %rsh : i32 to f32
        %rr = arith.mulf %rp, %rsf : f32
        %ep = llvm.getelementptr %ex[%j] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %rr, %ep : f32, !llvm.ptr
        %ns = arith.addf %s, %rr : f32
        scf.yield %ns : f32
      }
      %inv = arith.divf %one_f, %sum : f32
      %tik = arith.muli %ti, %k : i64
      scf.for %ki = %zero to %k step %one : i64 {
        %best:2 = scf.for %j = %zero to %e step %one iter_args(%bv = %neg_inf, %bi = %zero_i) -> (f32, i32) : i64 {
          %ep = llvm.getelementptr %ex[%j] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %ev = llvm.load %ep : !llvm.ptr -> f32
          %gt = arith.cmpf ogt, %ev, %bv : f32
          %nbv = arith.select %gt, %ev, %bv : f32
          %nj = arith.trunci %j : i64 to i32
          %nbi = arith.select %gt, %nj, %bi : i32
          scf.yield %nbv, %nbi : f32, i32
        }
        %w = arith.mulf %best#0, %inv : f32
        %idx = arith.addi %tik, %ki : i64
        %ip = llvm.getelementptr %ids[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %best#1, %ip : i32, !llvm.ptr
        %wp = llvm.getelementptr %wts[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %w, %wp : f32, !llvm.ptr
        %bidx = arith.extsi %best#1 : i32 to i64
        %bp = llvm.getelementptr %ex[%bidx] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %neg_inf, %bp : f32, !llvm.ptr
      }
    }
    // ---- blocked path when 2F % 4 == 0 and H % 4 == 0, else the direct loop ----
    %rc = scf.if %friendly -> (i32) {
      scf.for %zi = %zero to %h step %one : i64 {
        %zp = llvm.getelementptr %ZR[%zi] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %zero_i, %zp : i32, !llvm.ptr
      }
      // ---- counting sort of the T*K pairs by expert id: PERM[slot]=pair, TPRM[slot]=token ----
      scf.for %ci = %zero to %e step %one : i64 {
        %cp = llvm.getelementptr %CNT[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %zero_i, %cp : i32, !llvm.ptr
      }
      scf.for %i = %zero to %tk step %one : i64 {
        %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %ev = llvm.load %ip : !llvm.ptr -> i32
        %el = arith.extsi %ev : i32 to i64
        %cp = llvm.getelementptr %CNT[%el] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %c = llvm.load %cp : !llvm.ptr -> i32
        %cn = arith.addi %c, %one_i : i32
        llvm.store %cn, %cp : i32, !llvm.ptr
      }
      %o0p = llvm.getelementptr %OFF[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %zero_i, %o0p : i32, !llvm.ptr
      %ps = scf.for %ei = %zero to %e step %one iter_args(%acc = %zero_i) -> (i32) : i64 {
        %cp = llvm.getelementptr %CNT[%ei] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %c = llvm.load %cp : !llvm.ptr -> i32
        %op = llvm.getelementptr %OFF[%ei] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %acc, %op : i32, !llvm.ptr
        %fp = llvm.getelementptr %FILL[%ei] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %acc, %fp : i32, !llvm.ptr
        %na = arith.addi %acc, %c : i32
        scf.yield %na : i32
      }
      %oEp = llvm.getelementptr %OFF[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %ps, %oEp : i32, !llvm.ptr
      scf.for %ti = %zero to %t step %one : i64 {
        %tik = arith.muli %ti, %k : i64
        %ti32 = arith.trunci %ti : i64 to i32
        scf.for %ki = %zero to %k step %one : i64 {
          %idx = arith.addi %tik, %ki : i64
          %ip = llvm.getelementptr %ids[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %ev = llvm.load %ip : !llvm.ptr -> i32
          %el = arith.extsi %ev : i32 to i64
          %fp = llvm.getelementptr %FILL[%el] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %cur = llvm.load %fp : !llvm.ptr -> i32
          %il = arith.trunci %idx : i64 to i32
          %pp = llvm.getelementptr %PERM[%cur] : (!llvm.ptr, i32) -> !llvm.ptr, i32
          llvm.store %il, %pp : i32, !llvm.ptr
          %tp = llvm.getelementptr %TPRM[%cur] : (!llvm.ptr, i32) -> !llvm.ptr, i32
          llvm.store %ti32, %tp : i32, !llvm.ptr
          %c1 = arith.addi %cur, %one_i : i32
          llvm.store %c1, %fp : i32, !llvm.ptr
        }
      }
      // ---- hoisted strides for the unrolled K step ----
      %two_h = arith.muli %two, %h : i64
      %three_h = arith.muli %three, %h : i64
      %two_f = arith.muli %two, %f : i64
      %three_f = arith.muli %three, %f : i64
      scf.for %ej = %zero to %e step %one : i64 {
        %osp = llvm.getelementptr %OFF[%ej] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %ostart = llvm.load %osp : !llvm.ptr -> i32
        %oei = arith.addi %ej, %one : i64
        %oep = llvm.getelementptr %OFF[%oei] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %oend = llvm.load %oep : !llvm.ptr -> i32
        %cnt = arith.subi %oend, %ostart : i32
        %haswork = arith.cmpi sgt, %cnt, %zero_i : i32
        scf.if %haswork {
          %w1base = arith.muli %ej, %f2 : i64
          %w1base2 = arith.muli %w1base, %h : i64
          %w1p = llvm.getelementptr %w1[%w1base2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %w2base = arith.muli %ej, %h : i64
          %w2base2 = arith.muli %w2base, %f : i64
          %w2p = llvm.getelementptr %w2[%w2base2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %cntp1 = arith.addi %cnt, %one_i : i32
          %mt = arith.shrsi %cntp1, %one_i : i32
          %mt64 = arith.extsi %mt : i32 to i64
          scf.for %mb = %zero to %mt64 step %one : i64 {
            %mb2 = arith.muli %mb, %two : i64
            %mb2i = arith.trunci %mb2 : i64 to i32
            %c0 = arith.addi %ostart, %mb2i : i32
            %c1 = arith.addi %c0, %one_i : i32
            %p0p = llvm.getelementptr %PERM[%c0] : (!llvm.ptr, i32) -> !llvm.ptr, i32
            %p0i = llvm.load %p0p : !llvm.ptr -> i32
            %t0p = llvm.getelementptr %TPRM[%c0] : (!llvm.ptr, i32) -> !llvm.ptr, i32
            %t0i = llvm.load %t0p : !llvm.ptr -> i32
            %c1v = arith.cmpi slt, %c1, %oend : i32
            %c1c = arith.select %c1v, %c1, %c0 : i32
            %p1p = llvm.getelementptr %PERM[%c1c] : (!llvm.ptr, i32) -> !llvm.ptr, i32
            %p1i = llvm.load %p1p : !llvm.ptr -> i32
            %t1p = llvm.getelementptr %TPRM[%c1c] : (!llvm.ptr, i32) -> !llvm.ptr, i32
            %t1i = llvm.load %t1p : !llvm.ptr -> i32
            %p1s = arith.select %c1v, %p1i, %neg_one_i : i32
            %p0 = arith.extsi %p0i : i32 to i64
            %p1 = arith.extsi %p1s : i32 to i64
            %t0 = arith.extsi %t0i : i32 to i64
            %t1i32 = arith.select %c1v, %t1i, %zero_i : i32
            %t1 = arith.extsi %t1i32 : i32 to i64
            %t0h = arith.muli %t0, %h : i64
            %t1h = arith.muli %t1, %h : i64
            %xrow0 = llvm.getelementptr %hidden[%t0h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %xrow1 = llvm.getelementptr %hidden[%t1h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %has1 = arith.cmpi sge, %p1, %zero : i64
            %xrow1s = arith.select %has1, %xrow1, %ZR : !llvm.ptr
            %dn0 = arith.muli %p0, %h : i64
            %dn1 = arith.muli %p1, %h : i64
            // ---- gate_up: GU[m][n] = sum_h hidden[t_m][h] * w1[e][n][h], 4 rows x 2 token rows ----
            scf.for %n0 = %zero to %f2 step %four : i64 {
              %nb = arith.muli %n0, %h : i64
              %wp0 = llvm.getelementptr %w1p[%nb] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wp1 = llvm.getelementptr %wp0[%h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wp2 = llvm.getelementptr %wp0[%two_h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wp3 = llvm.getelementptr %wp0[%three_h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %gres:14 = scf.for %gi = %zero to %h step %one iter_args(%gpx0 = %xrow0, %gpx1 = %xrow1s, %gpw0 = %wp0, %gpw1 = %wp1, %gpw2 = %wp2, %gpw3 = %wp3, %ga00 = %zero_f, %ga01 = %zero_f, %ga02 = %zero_f, %ga03 = %zero_f, %ga10 = %zero_f, %ga11 = %zero_f, %ga12 = %zero_f, %ga13 = %zero_f) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) : i64 {
                %gx0_0 = llvm.load %gpx0 : !llvm.ptr -> f32
                %gx1_0 = llvm.load %gpx1 : !llvm.ptr -> f32
                %gw0_0 = llvm.load %gpw0 : !llvm.ptr -> f32
                %gw1_0 = llvm.load %gpw1 : !llvm.ptr -> f32
                %gw2_0 = llvm.load %gpw2 : !llvm.ptr -> f32
                %gw3_0 = llvm.load %gpw3 : !llvm.ptr -> f32
                %gb00_0 = llvm.intr.fma(%gx0_0, %gw0_0, %ga00) : (f32, f32, f32) -> f32
                %gb01_0 = llvm.intr.fma(%gx0_0, %gw1_0, %ga01) : (f32, f32, f32) -> f32
                %gb02_0 = llvm.intr.fma(%gx0_0, %gw2_0, %ga02) : (f32, f32, f32) -> f32
                %gb03_0 = llvm.intr.fma(%gx0_0, %gw3_0, %ga03) : (f32, f32, f32) -> f32
                %gb10_0 = llvm.intr.fma(%gx1_0, %gw0_0, %ga10) : (f32, f32, f32) -> f32
                %gb11_0 = llvm.intr.fma(%gx1_0, %gw1_0, %ga11) : (f32, f32, f32) -> f32
                %gb12_0 = llvm.intr.fma(%gx1_0, %gw2_0, %ga12) : (f32, f32, f32) -> f32
                %gb13_0 = llvm.intr.fma(%gx1_0, %gw3_0, %ga13) : (f32, f32, f32) -> f32
                %gpn0 = llvm.getelementptr %gpx0[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %gpn1 = llvm.getelementptr %gpx1[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %gpn2 = llvm.getelementptr %gpw0[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %gpn3 = llvm.getelementptr %gpw1[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %gpn4 = llvm.getelementptr %gpw2[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %gpn5 = llvm.getelementptr %gpw3[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                scf.yield %gpn0, %gpn1, %gpn2, %gpn3, %gpn4, %gpn5, %gb00_0, %gb01_0, %gb02_0, %gb03_0, %gb10_0, %gb11_0, %gb12_0, %gb13_0 : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32
              }
              %g0 = llvm.getelementptr %GU[%n0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %g0a = llvm.getelementptr %g0[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %gres#6, %g0a : f32, !llvm.ptr
              %g0b = llvm.getelementptr %g0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %gres#7, %g0b : f32, !llvm.ptr
              %g0c = llvm.getelementptr %g0[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %gres#8, %g0c : f32, !llvm.ptr
              %g0d = llvm.getelementptr %g0[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %gres#9, %g0d : f32, !llvm.ptr
              %n0f2 = arith.addi %n0, %f2 : i64
              %g1 = llvm.getelementptr %GU[%n0f2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %g1a = llvm.getelementptr %g1[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %gres#10, %g1a : f32, !llvm.ptr
              %g1c = llvm.getelementptr %g1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %gres#11, %g1c : f32, !llvm.ptr
              %g1d = llvm.getelementptr %g1[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %gres#12, %g1d : f32, !llvm.ptr
              %g1e = llvm.getelementptr %g1[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %gres#13, %g1e : f32, !llvm.ptr
            }
            // ---- act[m][j] = silu(GU[m][j]) * GU[m][F+j]; 6 pointer iter_args, Taylor(4) fma ----
            // GU layout per M=2 block: row0 = GU[0..2F), row1 = GU[2F..4F); ACT row0 = ACT[0..F), row1 = ACT[F..2F)
            %up0i = llvm.getelementptr %GU[%f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %gp1i = llvm.getelementptr %GU[%f2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %j1f0 = arith.addi %f2, %f : i64
            %up1i = llvm.getelementptr %GU[%j1f0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %ap1i = llvm.getelementptr %ACT[%f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.for %j = %zero to %f step %one iter_args(%gp0 = %GU, %up0 = %up0i, %gp1 = %gp1i, %up1 = %up1i, %ap0 = %ACT, %ap1 = %ap1i) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
              %gv0 = llvm.load %gp0 : !llvm.ptr -> f32
              %uv0 = llvm.load %up0 : !llvm.ptr -> f32
              %s0_d = arith.subf %zero_f, %gv0 : f32
              %s0_y = arith.mulf %gv0, %c_neg_log2e : f32
              %s0_h = llvm.intr.copysign(%c2, %s0_y) : (f32, f32) -> f32
              %s0_ya = arith.addf %s0_y, %s0_h : f32
              %s0_ni = arith.fptosi %s0_ya : f32 to i32
              %s0_nc = arith.minsi %s0_ni, %c127 : i32
              %s0_nf = arith.sitofp %s0_nc : i32 to f32
              %s0_fr = llvm.intr.fma(%s0_nf, %c_neg_ln2, %s0_d) : (f32, f32, f32) -> f32
              %s0_t4 = llvm.intr.fma(%s0_fr, %c4, %c3) : (f32, f32, f32) -> f32
              %s0_t3 = llvm.intr.fma(%s0_fr, %s0_t4, %c2) : (f32, f32, f32) -> f32
              %s0_t2 = llvm.intr.fma(%s0_fr, %s0_t3, %one_f) : (f32, f32, f32) -> f32
              %s0_pp = llvm.intr.fma(%s0_fr, %s0_t2, %one_f) : (f32, f32, f32) -> f32
              %s0_n127 = arith.addi %s0_nc, %c127 : i32
              %s0_neg = arith.shrsi %s0_n127, %c31 : i32
              %s0_nneg = arith.xori %s0_neg, %neg_one_i : i32
              %s0_n127c = arith.andi %s0_n127, %s0_nneg : i32
              %s0_sh = arith.shli %s0_n127c, %c23 : i32
              %s0_sf = arith.bitcast %s0_sh : i32 to f32
              %s0_ev = arith.mulf %s0_pp, %s0_sf : f32
              %s0_den = arith.addf %one_f, %s0_ev : f32
              %s0_sg = arith.divf %one_f, %s0_den : f32
              %s0_sv = arith.mulf %gv0, %s0_sg : f32
              %s0_av = arith.mulf %s0_sv, %uv0 : f32
              llvm.store %s0_av, %ap0 : f32, !llvm.ptr
              %gv1 = llvm.load %gp1 : !llvm.ptr -> f32
              %uv1 = llvm.load %up1 : !llvm.ptr -> f32
              %s1_d = arith.subf %zero_f, %gv1 : f32
              %s1_y = arith.mulf %gv1, %c_neg_log2e : f32
              %s1_h = llvm.intr.copysign(%c2, %s1_y) : (f32, f32) -> f32
              %s1_ya = arith.addf %s1_y, %s1_h : f32
              %s1_ni = arith.fptosi %s1_ya : f32 to i32
              %s1_nc = arith.minsi %s1_ni, %c127 : i32
              %s1_nf = arith.sitofp %s1_nc : i32 to f32
              %s1_fr = llvm.intr.fma(%s1_nf, %c_neg_ln2, %s1_d) : (f32, f32, f32) -> f32
              %s1_t4 = llvm.intr.fma(%s1_fr, %c4, %c3) : (f32, f32, f32) -> f32
              %s1_t3 = llvm.intr.fma(%s1_fr, %s1_t4, %c2) : (f32, f32, f32) -> f32
              %s1_t2 = llvm.intr.fma(%s1_fr, %s1_t3, %one_f) : (f32, f32, f32) -> f32
              %s1_pp = llvm.intr.fma(%s1_fr, %s1_t2, %one_f) : (f32, f32, f32) -> f32
              %s1_n127 = arith.addi %s1_nc, %c127 : i32
              %s1_neg = arith.shrsi %s1_n127, %c31 : i32
              %s1_nneg = arith.xori %s1_neg, %neg_one_i : i32
              %s1_n127c = arith.andi %s1_n127, %s1_nneg : i32
              %s1_sh = arith.shli %s1_n127c, %c23 : i32
              %s1_sf = arith.bitcast %s1_sh : i32 to f32
              %s1_ev = arith.mulf %s1_pp, %s1_sf : f32
              %s1_den = arith.addf %one_f, %s1_ev : f32
              %s1_sg = arith.divf %one_f, %s1_den : f32
              %s1_sv = arith.mulf %gv1, %s1_sg : f32
              %s1_av = arith.mulf %s1_sv, %uv1 : f32
              llvm.store %s1_av, %ap1 : f32, !llvm.ptr
              %gp0n = llvm.getelementptr %gp0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %up0n = llvm.getelementptr %up0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %gp1n = llvm.getelementptr %gp1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %up1n = llvm.getelementptr %up1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %ap0n = llvm.getelementptr %ap0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %ap1n = llvm.getelementptr %ap1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %gp0n, %up0n, %gp1n, %up1n, %ap0n, %ap1n : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr
            }
            // ---- down: DN[p_m][h] = sum_j ACT[m][j] * w2[e][h][j], 4 rows x 2 token rows ----
            scf.for %h0 = %zero to %h step %four : i64 {
              %hb = arith.muli %h0, %f : i64
              %wq0 = llvm.getelementptr %w2p[%hb] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %ap0 = llvm.getelementptr %ACT[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %afb = llvm.getelementptr %ACT[%f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %ap1 = llvm.getelementptr %afb[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wq1 = llvm.getelementptr %wq0[%f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wq2 = llvm.getelementptr %wq0[%two_f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wq3 = llvm.getelementptr %wq0[%three_f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %dres:14 = scf.for %di = %zero to %f step %one iter_args(%dpx0 = %ap0, %dpx1 = %ap1, %dpw0 = %wq0, %dpw1 = %wq1, %dpw2 = %wq2, %dpw3 = %wq3, %da00 = %zero_f, %da01 = %zero_f, %da02 = %zero_f, %da03 = %zero_f, %da10 = %zero_f, %da11 = %zero_f, %da12 = %zero_f, %da13 = %zero_f) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) : i64 {
                %dx0_0 = llvm.load %dpx0 : !llvm.ptr -> f32
                %dx1_0 = llvm.load %dpx1 : !llvm.ptr -> f32
                %dw0_0 = llvm.load %dpw0 : !llvm.ptr -> f32
                %dw1_0 = llvm.load %dpw1 : !llvm.ptr -> f32
                %dw2_0 = llvm.load %dpw2 : !llvm.ptr -> f32
                %dw3_0 = llvm.load %dpw3 : !llvm.ptr -> f32
                %db00_0 = llvm.intr.fma(%dx0_0, %dw0_0, %da00) : (f32, f32, f32) -> f32
                %db01_0 = llvm.intr.fma(%dx0_0, %dw1_0, %da01) : (f32, f32, f32) -> f32
                %db02_0 = llvm.intr.fma(%dx0_0, %dw2_0, %da02) : (f32, f32, f32) -> f32
                %db03_0 = llvm.intr.fma(%dx0_0, %dw3_0, %da03) : (f32, f32, f32) -> f32
                %db10_0 = llvm.intr.fma(%dx1_0, %dw0_0, %da10) : (f32, f32, f32) -> f32
                %db11_0 = llvm.intr.fma(%dx1_0, %dw1_0, %da11) : (f32, f32, f32) -> f32
                %db12_0 = llvm.intr.fma(%dx1_0, %dw2_0, %da12) : (f32, f32, f32) -> f32
                %db13_0 = llvm.intr.fma(%dx1_0, %dw3_0, %da13) : (f32, f32, f32) -> f32
                %dpn0 = llvm.getelementptr %dpx0[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %dpn1 = llvm.getelementptr %dpx1[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %dpn2 = llvm.getelementptr %dpw0[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %dpn3 = llvm.getelementptr %dpw1[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %dpn4 = llvm.getelementptr %dpw2[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %dpn5 = llvm.getelementptr %dpw3[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                scf.yield %dpn0, %dpn1, %dpn2, %dpn3, %dpn4, %dpn5, %db00_0, %db01_0, %db02_0, %db03_0, %db10_0, %db11_0, %db12_0, %db13_0 : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32
              }
              %d0 = llvm.getelementptr %DN[%dn0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %d0p = llvm.getelementptr %d0[%h0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %dres#6, %d0p : f32, !llvm.ptr
              %d0q = llvm.getelementptr %d0p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %dres#7, %d0q : f32, !llvm.ptr
              %d0r = llvm.getelementptr %d0p[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %dres#8, %d0r : f32, !llvm.ptr
              %d0s = llvm.getelementptr %d0p[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %dres#9, %d0s : f32, !llvm.ptr
              scf.if %has1 {
                %d1 = llvm.getelementptr %DN[%dn1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %d1p = llvm.getelementptr %d1[%h0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %dres#10, %d1p : f32, !llvm.ptr
                %d1q = llvm.getelementptr %d1p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %dres#11, %d1q : f32, !llvm.ptr
                %d1r = llvm.getelementptr %d1p[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %dres#12, %d1r : f32, !llvm.ptr
                %d1s = llvm.getelementptr %d1p[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %dres#13, %d1s : f32, !llvm.ptr
              }
            }
          }
        }
      }
      // ---- final pass: out[t][h] = sum_k wts[t*K+k] * DN[t*K+k][h]; K == 2 unrolled ----
      %k2 = arith.cmpi eq, %k, %two : i64
      scf.if %k2 {
        scf.for %ti = %zero to %t step %one : i64 {
          %tik = arith.muli %ti, %two : i64
          %oth = arith.muli %ti, %h : i64
          %tw0p = llvm.getelementptr %wts[%tik] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %tw0 = llvm.load %tw0p : !llvm.ptr -> f32
          %tik1 = arith.addi %tik, %one : i64
          %tw1p = llvm.getelementptr %wts[%tik1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %tw1 = llvm.load %tw1p : !llvm.ptr -> f32
          %dr0 = arith.muli %tik, %h : i64
          %dr1 = arith.muli %tik1, %h : i64
          %dn0b = llvm.getelementptr %DN[%dr0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %dn1b = llvm.getelementptr %DN[%dr1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %outb = llvm.getelementptr %out[%oth] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          scf.for %hi = %zero to %h step %one iter_args(%d0p = %dn0b, %d1p = %dn1b, %op0 = %outb) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
            %dv0 = llvm.load %d0p : !llvm.ptr -> f32
            %dv1 = llvm.load %d1p : !llvm.ptr -> f32
            %p0 = llvm.intr.fma(%tw0, %dv0, %zero_f) : (f32, f32, f32) -> f32
            %acc2 = llvm.intr.fma(%tw1, %dv1, %p0) : (f32, f32, f32) -> f32
            llvm.store %acc2, %op0 : f32, !llvm.ptr
            %d0n = llvm.getelementptr %d0p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %d1n = llvm.getelementptr %d1p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %opn = llvm.getelementptr %op0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.yield %d0n, %d1n, %opn : !llvm.ptr, !llvm.ptr, !llvm.ptr
          }
        }
      } else {
        scf.for %ti = %zero to %t step %one : i64 {
          %tik = arith.muli %ti, %k : i64
          %oth = arith.muli %ti, %h : i64
          scf.for %hi = %zero to %h step %one : i64 {
            %acc = scf.for %ki = %zero to %k step %one iter_args(%s = %zero_f) -> (f32) : i64 {
              %pi = arith.addi %tik, %ki : i64
              %twp = llvm.getelementptr %wts[%pi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %twv = llvm.load %twp : !llvm.ptr -> f32
              %drow = arith.muli %pi, %h : i64
              %dhi = arith.addi %drow, %hi : i64
              %dnp = llvm.getelementptr %DN[%dhi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %dnv = llvm.load %dnp : !llvm.ptr -> f32
              %pr = arith.mulf %twv, %dnv : f32
              %ns = arith.addf %s, %pr : f32
              scf.yield %ns : f32
            }
            %oi = arith.addi %oth, %hi : i64
            %op = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %acc, %op : f32, !llvm.ptr
          }
        }
      }
      scf.yield %ok : i32
    } else {
        scf.for %ti = %zero to %t step %one : i64 {
          %tik = arith.muli %ti, %k : i64
          %th0 = arith.muli %ti, %h : i64
          scf.for %ki = %zero to %k step %one : i64 {
            %idx = arith.addi %tik, %ki : i64
            %ip = llvm.getelementptr %ids[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %eid32 = llvm.load %ip : !llvm.ptr -> i32
            %wp = llvm.getelementptr %wts[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, f32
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
              %d = arith.subf %zero_f, %g : f32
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
      scf.yield %ok : i32
    }
    return %rc : i32
  }
}