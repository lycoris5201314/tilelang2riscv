// Candidate fused_moe_cb_r7: r6 + branch-free M=1 x N=4 path for each expert's trailing single pair (no zero-row pad) for TileOps FusedMoeFwdCbFwdOp
// (ame_current). Routing (fused_topk sigmoid + correction_bias, renormalize): s_e = sigmoid(g),
// K-pass argmax on s_e + cb[e] (strict >, ties -> lower index), w_k = s_k / sum_k s_k, pre-scaled
// by 2.827 into WT. Experts = the accepted moe_experts T1h: the T*K pairs are grouped by expert
// id with a counting sort, each expert processes its pairs two rows at a time (M=2) with four
// output rows (N=4) held in FP registers across the whole reduction (llvm.intr.fma), the down
// rows are written per pair and reduced per token at the end. F % 4 != 0 or H % 4 != 0 take the
// direct scalar loop. exp uses the Taylor(7) polynomial recipe (no libm).
module {
  func.func @ame_fused_moe_cb(%hidden: !llvm.ptr, %gating: !llvm.ptr, %cb: !llvm.ptr, %w1: !llvm.ptr, %w2: !llvm.ptr, %out: !llvm.ptr, %t: i64, %e: i64, %k: i64, %h: i64, %f: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %three = arith.constant 3 : i64
    %four = arith.constant 4 : i64
    %ok = arith.constant 0 : i32
    %zero_i = arith.constant 0 : i32
    %one_i32 = arith.constant 1 : i32
    %neg_one_i = arith.constant -1 : i32
    %c127 = arith.constant 127 : i32
    %c23 = arith.constant 23 : i32
    %cm126 = arith.constant -126 : i32
    %c31 = arith.constant 31 : i32
    %zero_f = arith.constant 0.0 : f32
    %one_f = arith.constant 1.0 : f32
    %neg_inf_bits = arith.constant -8388608 : i32
    %neg_inf = arith.bitcast %neg_inf_bits : i32 to f32
    %c_log2e = arith.constant 1.4426950408889634 : f32
    %c_neg_log2e = arith.constant -1.4426950408889634 : f32
    %c_off = arith.constant 12582912.0 : f32
    %c_neg_ln2 = arith.constant -0.6931471805599453 : f32
    %c7 = arith.constant 0.0001984126984126984 : f32
    %c6 = arith.constant 0.001388888888888889 : f32
    %c5 = arith.constant 0.008333333333333333 : f32
    %c4 = arith.constant 0.041666666666666664 : f32
    %c3 = arith.constant 0.16666666666666666 : f32
    %c2 = arith.constant 0.5 : f32
    %scale = arith.constant 2.827 : f32
    %f2 = arith.muli %two, %f : i64
    %tk = arith.muli %t, %k : i64
    %tkh = arith.muli %tk, %h : i64
    %ep1 = arith.addi %e, %one : i64
    // friendly requires F % 4 == 0 AND H % 4 == 0: the down GEMM writes 4 output rows per
    // step (h0 .. h0+3) without a tail, so H % 4 != 0 would overrun the DN row (found on
    // [5,3,2,10,4]: pc 0 crash). H % 4 != 0 shapes take the direct fallback.
    %fr4 = arith.remsi %f, %four : i64
    %hr4 = arith.remsi %h, %four : i64
    %fok = arith.cmpi eq, %fr4, %zero : i64
    %hok = arith.cmpi eq, %hr4, %zero : i64
    %friendly = arith.andi %fok, %hok : i1
    %DN = llvm.alloca %tkh x f32 : (i64) -> !llvm.ptr
    %gu4 = arith.muli %two, %f2 : i64
    %GU = llvm.alloca %gu4 x f32 : (i64) -> !llvm.ptr
    %act2 = arith.muli %two, %f : i64
    %ACT = llvm.alloca %act2 x f32 : (i64) -> !llvm.ptr
    %CNT = llvm.alloca %e x i32 : (i64) -> !llvm.ptr
    %FILL = llvm.alloca %e x i32 : (i64) -> !llvm.ptr
    %OFF = llvm.alloca %ep1 x i32 : (i64) -> !llvm.ptr
    %PERM = llvm.alloca %tk x i32 : (i64) -> !llvm.ptr
    %IDS = llvm.alloca %tk x i32 : (i64) -> !llvm.ptr
    %WT = llvm.alloca %tk x f32 : (i64) -> !llvm.ptr
    %SC = llvm.alloca %e x f32 : (i64) -> !llvm.ptr
    %BI = llvm.alloca %e x f32 : (i64) -> !llvm.ptr
    %SEL = llvm.alloca %k x f32 : (i64) -> !llvm.ptr
    %rc = scf.if %friendly -> (i32) {
      // ---- routing: per token, sigmoid scores, biased K-pass argmax, renormalize, x 2.827 ----
      scf.for %ti = %zero to %t step %one : i64 {
        %te = arith.muli %ti, %e : i64
        %tik = arith.muli %ti, %k : i64
        scf.for %ei = %zero to %e step %one : i64 {
          %gi = arith.addi %te, %ei : i64
          %gp = llvm.getelementptr %gating[%gi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %g = llvm.load %gp : !llvm.ptr -> f32
          %d = arith.negf %g : f32
          %y = arith.mulf %g, %c_neg_log2e : f32
          %yh = llvm.intr.copysign(%c2, %y) : (f32, f32) -> f32
          %ya = arith.addf %y, %yh : f32
          %ni = arith.fptosi %ya : f32 to i32
          %nc = arith.minsi %ni, %c127 : i32
          %nf = arith.sitofp %nc : i32 to f32
          %fr = llvm.intr.fma(%nf, %c_neg_ln2, %d) : (f32, f32, f32) -> f32
          %t5 = llvm.intr.fma(%fr, %c4, %c3) : (f32, f32, f32) -> f32
          %t4 = llvm.intr.fma(%fr, %t5, %c2) : (f32, f32, f32) -> f32
          %t3 = llvm.intr.fma(%fr, %t4, %one_f) : (f32, f32, f32) -> f32
          %pp = llvm.intr.fma(%fr, %t3, %one_f) : (f32, f32, f32) -> f32
          %n127 = arith.addi %nc, %c127 : i32
          %neg = arith.shrsi %n127, %c31 : i32
          %nneg = arith.xori %neg, %neg_one_i : i32
          %n127c = arith.andi %n127, %nneg : i32
          %sh = arith.shli %n127c, %c23 : i32
          %sf = arith.bitcast %sh : i32 to f32
          %rs = arith.mulf %pp, %sf : f32
          %den = arith.addf %one_f, %rs : f32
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
          %idp = llvm.getelementptr %IDS[%tki] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %best_i = arith.trunci %best#0 : i64 to i32
          llvm.store %best_i, %idp : i32, !llvm.ptr
          %scp = llvm.getelementptr %SC[%best#0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %sv = llvm.load %scp : !llvm.ptr -> f32
          %skp = llvm.getelementptr %SEL[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %sv, %skp : f32, !llvm.ptr
          %bmp = llvm.getelementptr %BI[%best#0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %neg_inf, %bmp : f32, !llvm.ptr
        }
        // renormalize: w_k = s_k * (1 / sum_k s_k), pre-scaled by 2.827
        %sumr = scf.for %ki = %zero to %k step %one iter_args(%s = %zero_f) -> f32 : i64 {
          %skp = llvm.getelementptr %SEL[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %sv = llvm.load %skp : !llvm.ptr -> f32
          %ns = arith.addf %s, %sv : f32
          scf.yield %ns : f32
        }
        %inv0 = arith.divf %one_f, %sumr : f32
        %inv = arith.mulf %inv0, %scale : f32
        scf.for %ki = %zero to %k step %one : i64 {
          %tki = arith.addi %tik, %ki : i64
          %skp = llvm.getelementptr %SEL[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %sv = llvm.load %skp : !llvm.ptr -> f32
          %wn = arith.mulf %sv, %inv : f32
          %wtp = llvm.getelementptr %WT[%tki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %wn, %wtp : f32, !llvm.ptr
        }
      }
      // ---- counting sort of the T*K pairs by expert id (the nopad permute) ----
      scf.for %ci = %zero to %e step %one : i64 {
        %cp = llvm.getelementptr %CNT[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %zero_i, %cp : i32, !llvm.ptr
      }
      scf.for %i = %zero to %tk step %one : i64 {
        %ip = llvm.getelementptr %IDS[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %ev = llvm.load %ip : !llvm.ptr -> i32
        %el = arith.extsi %ev : i32 to i64
        %cp = llvm.getelementptr %CNT[%el] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %c = llvm.load %cp : !llvm.ptr -> i32
        %cn = arith.addi %c, %one_i32 : i32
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
      scf.for %i = %zero to %tk step %one : i64 {
        %ip = llvm.getelementptr %IDS[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %ev = llvm.load %ip : !llvm.ptr -> i32
        %el = arith.extsi %ev : i32 to i64
        %fp = llvm.getelementptr %FILL[%el] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %cur = llvm.load %fp : !llvm.ptr -> i32
        %il = arith.trunci %i : i64 to i32
        %pp = llvm.getelementptr %PERM[%cur] : (!llvm.ptr, i32) -> !llvm.ptr, i32
        %c1 = arith.addi %cur, %one_i32 : i32
        llvm.store %il, %pp : i32, !llvm.ptr
        llvm.store %c1, %fp : i32, !llvm.ptr
      }
      // hoisted strides for the unrolled K step
      %two_h = arith.muli %two, %h : i64
      %three_h = arith.muli %three, %h : i64
      %two_f = arith.muli %two, %f : i64
      %three_f = arith.muli %three, %f : i64
      %n1_k = arith.constant 1 : i64
      %n2_k = arith.constant 2 : i64
      %n3_k = arith.constant 3 : i64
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
          %mt = arith.shrsi %cnt, %one_i32 : i32
          %mt64 = arith.extsi %mt : i32 to i64
          scf.for %mb = %zero to %mt64 step %one : i64 {
            %mb2 = arith.muli %mb, %two : i64
            %mb2i = arith.trunci %mb2 : i64 to i32
            %c0 = arith.addi %ostart, %mb2i : i32
            %c1 = arith.addi %c0, %one_i32 : i32
            %p0p = llvm.getelementptr %PERM[%c0] : (!llvm.ptr, i32) -> !llvm.ptr, i32
            %p0i = llvm.load %p0p : !llvm.ptr -> i32
            %p1p = llvm.getelementptr %PERM[%c1] : (!llvm.ptr, i32) -> !llvm.ptr, i32
            %p1i = llvm.load %p1p : !llvm.ptr -> i32
            %p0 = arith.extsi %p0i : i32 to i64
            %p1 = arith.extsi %p1i : i32 to i64
            %t0 = arith.divsi %p0, %k : i64
            %t1 = arith.divsi %p1, %k : i64
            %t0h = arith.muli %t0, %h : i64
            %t1h = arith.muli %t1, %h : i64
            %xrow0 = llvm.getelementptr %hidden[%t0h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %xrow1 = llvm.getelementptr %hidden[%t1h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %dn0 = arith.muli %p0, %h : i64
            %dn1 = arith.muli %p1, %h : i64
            // ---- gate_up: GU[m][n] = sum_h hidden[t_m][h] * w1[e][n][h], 4 rows x 2 pair-rows ----
            scf.for %n0 = %zero to %f2 step %four : i64 {
              %nb = arith.muli %n0, %h : i64
              %wp0 = llvm.getelementptr %w1p[%nb] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wp1 = llvm.getelementptr %wp0[%h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wp2 = llvm.getelementptr %wp0[%two_h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wp3 = llvm.getelementptr %wp0[%three_h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %r:14 = scf.for %hh = %zero to %h step %one iter_args(%a00 = %zero_f, %a01 = %zero_f, %a10 = %zero_f, %a11 = %zero_f, %a20 = %zero_f, %a21 = %zero_f, %a30 = %zero_f, %a31 = %zero_f, %xp0 = %xrow0, %xp1 = %xrow1, %wp0p = %wp0, %wp1p = %wp1, %wp2p = %wp2, %wp3p = %wp3) -> (f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
                %xa0 = llvm.load %xp0 : !llvm.ptr -> f32
                %xa1 = llvm.load %xp1 : !llvm.ptr -> f32
                %wa0 = llvm.load %wp0p : !llvm.ptr -> f32
                %wa1 = llvm.load %wp1p : !llvm.ptr -> f32
                %wa2 = llvm.load %wp2p : !llvm.ptr -> f32
                %wa3 = llvm.load %wp3p : !llvm.ptr -> f32
                %sb00 = llvm.intr.fma(%xa0, %wa0, %a00) : (f32, f32, f32) -> f32
                %sb01 = llvm.intr.fma(%xa1, %wa0, %a01) : (f32, f32, f32) -> f32
                %sb10 = llvm.intr.fma(%xa0, %wa1, %a10) : (f32, f32, f32) -> f32
                %sb11 = llvm.intr.fma(%xa1, %wa1, %a11) : (f32, f32, f32) -> f32
                %sb20 = llvm.intr.fma(%xa0, %wa2, %a20) : (f32, f32, f32) -> f32
                %sb21 = llvm.intr.fma(%xa1, %wa2, %a21) : (f32, f32, f32) -> f32
                %sb30 = llvm.intr.fma(%xa0, %wa3, %a30) : (f32, f32, f32) -> f32
                %sb31 = llvm.intr.fma(%xa1, %wa3, %a31) : (f32, f32, f32) -> f32
                %xp0n = llvm.getelementptr %xp0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %xp1n = llvm.getelementptr %xp1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %wp0n = llvm.getelementptr %wp0p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %wp1n = llvm.getelementptr %wp1p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %wp2n = llvm.getelementptr %wp2p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %wp3n = llvm.getelementptr %wp3p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %sb00, %sb01, %sb10, %sb11, %sb20, %sb21, %sb30, %sb31, %xp0n, %xp1n, %wp0n, %wp1n, %wp2n, %wp3n : f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr
              }
              %g0 = llvm.getelementptr %GU[%n0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %g0a = llvm.getelementptr %g0[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r#0, %g0a : f32, !llvm.ptr
              %g0b = llvm.getelementptr %g0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r#2, %g0b : f32, !llvm.ptr
              %g0c = llvm.getelementptr %g0[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r#4, %g0c : f32, !llvm.ptr
              %g0d = llvm.getelementptr %g0[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r#6, %g0d : f32, !llvm.ptr
              %n0f2 = arith.addi %n0, %f2 : i64
              %g1 = llvm.getelementptr %GU[%n0f2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %g1a = llvm.getelementptr %g1[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r#1, %g1a : f32, !llvm.ptr
              %g1c = llvm.getelementptr %g1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r#3, %g1c : f32, !llvm.ptr
              %g1d = llvm.getelementptr %g1[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r#5, %g1d : f32, !llvm.ptr
              %g1e = llvm.getelementptr %g1[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r#7, %g1e : f32, !llvm.ptr
            }
            // ---- act[m][j] = silu(GU[m][j]) * GU[m][F+j] (fma form; GU[m] at m*2F, ACT[m] at m*F) ----
            // running pointers for the silu pass: GU rows m*2F and m*2F+F, ACT rows m*F
            %g0s = llvm.getelementptr %GU[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %u0s = llvm.getelementptr %GU[%f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %a0s = llvm.getelementptr %ACT[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %afb0 = llvm.getelementptr %GU[%f2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %g1s = llvm.getelementptr %afb0[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %ufb0 = llvm.getelementptr %afb0[%f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %u1s = llvm.getelementptr %ufb0[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %a1b = llvm.getelementptr %ACT[%f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %a1s = llvm.getelementptr %a1b[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.for %j = %zero to %f step %one iter_args(%g0p = %g0s, %u0p = %u0s, %a0p = %a0s, %g1p = %g1s, %u1p = %u1s, %a1p = %a1s) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
              %gv0 = llvm.load %g0p : !llvm.ptr -> f32
              %uv0 = llvm.load %u0p : !llvm.ptr -> f32
              %s0_d = arith.negf %gv0 : f32
              %s0_y = arith.mulf %gv0, %c_neg_log2e : f32
              %s0_yh = llvm.intr.copysign(%c2, %s0_y) : (f32, f32) -> f32
              %s0_ya = arith.addf %s0_y, %s0_yh : f32
              %s0_ni = arith.fptosi %s0_ya : f32 to i32
              %s0_nc = arith.minsi %s0_ni, %c127 : i32
              %s0_nf = arith.sitofp %s0_nc : i32 to f32
              %s0_fr = llvm.intr.fma(%s0_nf, %c_neg_ln2, %s0_d) : (f32, f32, f32) -> f32
              %s0_t5 = llvm.intr.fma(%s0_fr, %c4, %c3) : (f32, f32, f32) -> f32
              %s0_t4 = llvm.intr.fma(%s0_fr, %s0_t5, %c2) : (f32, f32, f32) -> f32
              %s0_t3 = llvm.intr.fma(%s0_fr, %s0_t4, %one_f) : (f32, f32, f32) -> f32
              %s0_pp = llvm.intr.fma(%s0_fr, %s0_t3, %one_f) : (f32, f32, f32) -> f32
              %s0_n127 = arith.addi %s0_nc, %c127 : i32
              %s0_neg = arith.shrsi %s0_n127, %c31 : i32
              %s0_nneg = arith.xori %s0_neg, %neg_one_i : i32
              %s0_n127c = arith.andi %s0_n127, %s0_nneg : i32
              %s0_sh = arith.shli %s0_n127c, %c23 : i32
              %s0_sf = arith.bitcast %s0_sh : i32 to f32
              %s0_rs = arith.mulf %s0_pp, %s0_sf : f32
              %s0_den = arith.addf %one_f, %s0_rs : f32
              %s0_sg = arith.divf %one_f, %s0_den : f32
              %s0_sv = arith.mulf %gv0, %s0_sg : f32
              %s0_av = arith.mulf %s0_sv, %uv0 : f32
              llvm.store %s0_av, %a0p : f32, !llvm.ptr
              %gv1 = llvm.load %g1p : !llvm.ptr -> f32
              %uv1 = llvm.load %u1p : !llvm.ptr -> f32
              %s1_d = arith.negf %gv1 : f32
              %s1_y = arith.mulf %gv1, %c_neg_log2e : f32
              %s1_yh = llvm.intr.copysign(%c2, %s1_y) : (f32, f32) -> f32
              %s1_ya = arith.addf %s1_y, %s1_yh : f32
              %s1_ni = arith.fptosi %s1_ya : f32 to i32
              %s1_nc = arith.minsi %s1_ni, %c127 : i32
              %s1_nf = arith.sitofp %s1_nc : i32 to f32
              %s1_fr = llvm.intr.fma(%s1_nf, %c_neg_ln2, %s1_d) : (f32, f32, f32) -> f32
              %s1_t5 = llvm.intr.fma(%s1_fr, %c4, %c3) : (f32, f32, f32) -> f32
              %s1_t4 = llvm.intr.fma(%s1_fr, %s1_t5, %c2) : (f32, f32, f32) -> f32
              %s1_t3 = llvm.intr.fma(%s1_fr, %s1_t4, %one_f) : (f32, f32, f32) -> f32
              %s1_pp = llvm.intr.fma(%s1_fr, %s1_t3, %one_f) : (f32, f32, f32) -> f32
              %s1_n127 = arith.addi %s1_nc, %c127 : i32
              %s1_neg = arith.shrsi %s1_n127, %c31 : i32
              %s1_nneg = arith.xori %s1_neg, %neg_one_i : i32
              %s1_n127c = arith.andi %s1_n127, %s1_nneg : i32
              %s1_sh = arith.shli %s1_n127c, %c23 : i32
              %s1_sf = arith.bitcast %s1_sh : i32 to f32
              %s1_rs = arith.mulf %s1_pp, %s1_sf : f32
              %s1_den = arith.addf %one_f, %s1_rs : f32
              %s1_sg = arith.divf %one_f, %s1_den : f32
              %s1_sv = arith.mulf %gv1, %s1_sg : f32
              %s1_av = arith.mulf %s1_sv, %uv1 : f32
              llvm.store %s1_av, %a1p : f32, !llvm.ptr
              %g0n = llvm.getelementptr %g0p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %u0n = llvm.getelementptr %u0p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %a0n = llvm.getelementptr %a0p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %g1n = llvm.getelementptr %g1p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %u1n = llvm.getelementptr %u1p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %a1n = llvm.getelementptr %a1p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %g0n, %u0n, %a0n, %g1n, %u1n, %a1n : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr
            }
            // ---- down: DN[p_m][h] = sum_j ACT[m][j] * w2[e][h][j], 4 rows x 2 pair-rows ----
            scf.for %h0 = %zero to %h step %four : i64 {
              %hb = arith.muli %h0, %f : i64
              %wq0 = llvm.getelementptr %w2p[%hb] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %ap0 = llvm.getelementptr %ACT[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %afb = llvm.getelementptr %ACT[%f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %ap1 = llvm.getelementptr %afb[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wq1 = llvm.getelementptr %wq0[%f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wq2 = llvm.getelementptr %wq0[%two_f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wq3 = llvm.getelementptr %wq0[%three_f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %q:14 = scf.for %jj = %zero to %f step %one iter_args(%b00 = %zero_f, %b01 = %zero_f, %b10 = %zero_f, %b11 = %zero_f, %b20 = %zero_f, %b21 = %zero_f, %b30 = %zero_f, %b31 = %zero_f, %ap0p = %ap0, %ap1p = %ap1, %wq0p = %wq0, %wq1p = %wq1, %wq2p = %wq2, %wq3p = %wq3) -> (f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
                %ya0 = llvm.load %ap0p : !llvm.ptr -> f32
                %ya1 = llvm.load %ap1p : !llvm.ptr -> f32
                %va0 = llvm.load %wq0p : !llvm.ptr -> f32
                %va1 = llvm.load %wq1p : !llvm.ptr -> f32
                %va2 = llvm.load %wq2p : !llvm.ptr -> f32
                %va3 = llvm.load %wq3p : !llvm.ptr -> f32
                %ub00 = llvm.intr.fma(%ya0, %va0, %b00) : (f32, f32, f32) -> f32
                %ub01 = llvm.intr.fma(%ya1, %va0, %b01) : (f32, f32, f32) -> f32
                %ub10 = llvm.intr.fma(%ya0, %va1, %b10) : (f32, f32, f32) -> f32
                %ub11 = llvm.intr.fma(%ya1, %va1, %b11) : (f32, f32, f32) -> f32
                %ub20 = llvm.intr.fma(%ya0, %va2, %b20) : (f32, f32, f32) -> f32
                %ub21 = llvm.intr.fma(%ya1, %va2, %b21) : (f32, f32, f32) -> f32
                %ub30 = llvm.intr.fma(%ya0, %va3, %b30) : (f32, f32, f32) -> f32
                %ub31 = llvm.intr.fma(%ya1, %va3, %b31) : (f32, f32, f32) -> f32
                %ap0n = llvm.getelementptr %ap0p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %ap1n = llvm.getelementptr %ap1p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %wq0n = llvm.getelementptr %wq0p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %wq1n = llvm.getelementptr %wq1p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %wq2n = llvm.getelementptr %wq2p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %wq3n = llvm.getelementptr %wq3p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %ub00, %ub01, %ub10, %ub11, %ub20, %ub21, %ub30, %ub31, %ap0n, %ap1n, %wq0n, %wq1n, %wq2n, %wq3n : f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr
              }
              %d0 = llvm.getelementptr %DN[%dn0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %d0p = llvm.getelementptr %d0[%h0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %q#0, %d0p : f32, !llvm.ptr
              %d0q = llvm.getelementptr %d0p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %q#2, %d0q : f32, !llvm.ptr
              %d0r = llvm.getelementptr %d0p[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %q#4, %d0r : f32, !llvm.ptr
              %d0s = llvm.getelementptr %d0p[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %q#6, %d0s : f32, !llvm.ptr
              %d1 = llvm.getelementptr %DN[%dn1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %d1p = llvm.getelementptr %d1[%h0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %q#1, %d1p : f32, !llvm.ptr
              %d1q = llvm.getelementptr %d1p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %q#3, %d1q : f32, !llvm.ptr
              %d1r = llvm.getelementptr %d1p[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %q#5, %d1r : f32, !llvm.ptr
              %d1s = llvm.getelementptr %d1p[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %q#7, %d1s : f32, !llvm.ptr
            }
          }
        // ---- trailing single pair (odd-count expert), branch-free: trip counts x (cnt & 1) ----
        %m1i = arith.andi %cnt, %one_i32 : i32
        %m1 = arith.extsi %m1i : i32 to i64
        %f2m1 = arith.muli %f2, %m1 : i64
        %fm1 = arith.muli %f, %m1 : i64
        %hm1 = arith.muli %h, %m1 : i64
        %oe1 = arith.subi %oend, %one_i32 : i32
        %spp = llvm.getelementptr %PERM[%oe1] : (!llvm.ptr, i32) -> !llvm.ptr, i32
        %spi = llvm.load %spp : !llvm.ptr -> i32
        %sp = arith.extsi %spi : i32 to i64
        %ts = arith.divsi %sp, %k : i64
        %tsh = arith.muli %ts, %h : i64
        %xrows = llvm.getelementptr %hidden[%tsh] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %dns = arith.muli %sp, %h : i64
        scf.for %n0 = %zero to %f2m1 step %four : i64 {
          %nb = arith.muli %n0, %h : i64
          %up0 = llvm.getelementptr %w1p[%nb] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %up1 = llvm.getelementptr %up0[%h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %up2 = llvm.getelementptr %up0[%two_h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %up3 = llvm.getelementptr %up0[%three_h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %u:9 = scf.for %hh = %zero to %h step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f, %xp = %xrows, %u0p = %up0, %u1p = %up1, %u2p = %up2, %u3p = %up3) -> (f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
            %xa = llvm.load %xp : !llvm.ptr -> f32
            %wa0 = llvm.load %u0p : !llvm.ptr -> f32
            %s0 = llvm.intr.fma(%xa, %wa0, %a0) : (f32, f32, f32) -> f32
            %wa1 = llvm.load %u1p : !llvm.ptr -> f32
            %s1 = llvm.intr.fma(%xa, %wa1, %a1) : (f32, f32, f32) -> f32
            %wa2 = llvm.load %u2p : !llvm.ptr -> f32
            %s2 = llvm.intr.fma(%xa, %wa2, %a2) : (f32, f32, f32) -> f32
            %wa3 = llvm.load %u3p : !llvm.ptr -> f32
            %s3 = llvm.intr.fma(%xa, %wa3, %a3) : (f32, f32, f32) -> f32
            %xpn = llvm.getelementptr %xp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %u0n = llvm.getelementptr %u0p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %u1n = llvm.getelementptr %u1p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %u2n = llvm.getelementptr %u2p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %u3n = llvm.getelementptr %u3p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.yield %s0, %s1, %s2, %s3, %xpn, %u0n, %u1n, %u2n, %u3n : f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr
          }
          %gs = llvm.getelementptr %GU[%n0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %gs0 = llvm.getelementptr %gs[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %u#0, %gs0 : f32, !llvm.ptr
          %gs1 = llvm.getelementptr %gs[%n1_k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %u#1, %gs1 : f32, !llvm.ptr
          %gs2 = llvm.getelementptr %gs[%n2_k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %u#2, %gs2 : f32, !llvm.ptr
          %gs3 = llvm.getelementptr %gs[%n3_k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %u#3, %gs3 : f32, !llvm.ptr
        }
        %sup0i = llvm.getelementptr %GU[%f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        scf.for %j = %zero to %fm1 step %one iter_args(%gp = %GU, %up = %sup0i, %ap = %ACT) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
          %gv = llvm.load %gp : !llvm.ptr -> f32
          %uv = llvm.load %up : !llvm.ptr -> f32
          %s_d = arith.negf %gv : f32
          %s_y = arith.mulf %gv, %c_neg_log2e : f32
          %s_h = llvm.intr.copysign(%c2, %s_y) : (f32, f32) -> f32
          %s_ya = arith.addf %s_y, %s_h : f32
          %s_ni = arith.fptosi %s_ya : f32 to i32
          %s_nc = arith.minsi %s_ni, %c127 : i32
          %s_nf = arith.sitofp %s_nc : i32 to f32
          %s_fr = llvm.intr.fma(%s_nf, %c_neg_ln2, %s_d) : (f32, f32, f32) -> f32
          %s_t5 = llvm.intr.fma(%s_fr, %c4, %c3) : (f32, f32, f32) -> f32
          %s_t4 = llvm.intr.fma(%s_fr, %s_t5, %c2) : (f32, f32, f32) -> f32
          %s_t3 = llvm.intr.fma(%s_fr, %s_t4, %one_f) : (f32, f32, f32) -> f32
          %s_pp = llvm.intr.fma(%s_fr, %s_t3, %one_f) : (f32, f32, f32) -> f32
          %s_n127 = arith.addi %s_nc, %c127 : i32
          %s_neg = arith.shrsi %s_n127, %c31 : i32
          %s_nneg = arith.xori %s_neg, %neg_one_i : i32
          %s_n127c = arith.andi %s_n127, %s_nneg : i32
          %s_sh = arith.shli %s_n127c, %c23 : i32
          %s_sf = arith.bitcast %s_sh : i32 to f32
          %s_rs = arith.mulf %s_pp, %s_sf : f32
          %s_den = arith.addf %one_f, %s_rs : f32
          %s_sg = arith.divf %one_f, %s_den : f32
          %s_sv = arith.mulf %gv, %s_sg : f32
          %s_av = arith.mulf %s_sv, %uv : f32
          llvm.store %s_av, %ap : f32, !llvm.ptr
          %gpn = llvm.getelementptr %gp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %upn = llvm.getelementptr %up[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %apn = llvm.getelementptr %ap[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          scf.yield %gpn, %upn, %apn : !llvm.ptr, !llvm.ptr, !llvm.ptr
        }
        scf.for %h0 = %zero to %hm1 step %four : i64 {
          %hb = arith.muli %h0, %f : i64
          %vq0 = llvm.getelementptr %w2p[%hb] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %vq1 = llvm.getelementptr %vq0[%f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %vq2 = llvm.getelementptr %vq0[%two_f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %vq3 = llvm.getelementptr %vq0[%three_f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %y:9 = scf.for %jj = %zero to %f step %one iter_args(%b0 = %zero_f, %b1 = %zero_f, %b2 = %zero_f, %b3 = %zero_f, %yp = %ACT, %v0p = %vq0, %v1p = %vq1, %v2p = %vq2, %v3p = %vq3) -> (f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
            %ya = llvm.load %yp : !llvm.ptr -> f32
            %va0 = llvm.load %v0p : !llvm.ptr -> f32
            %t0 = llvm.intr.fma(%ya, %va0, %b0) : (f32, f32, f32) -> f32
            %va1 = llvm.load %v1p : !llvm.ptr -> f32
            %t1 = llvm.intr.fma(%ya, %va1, %b1) : (f32, f32, f32) -> f32
            %va2 = llvm.load %v2p : !llvm.ptr -> f32
            %t2 = llvm.intr.fma(%ya, %va2, %b2) : (f32, f32, f32) -> f32
            %va3 = llvm.load %v3p : !llvm.ptr -> f32
            %t3 = llvm.intr.fma(%ya, %va3, %b3) : (f32, f32, f32) -> f32
            %ypn = llvm.getelementptr %yp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v0n = llvm.getelementptr %v0p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v1n = llvm.getelementptr %v1p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v2n = llvm.getelementptr %v2p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v3n = llvm.getelementptr %v3p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.yield %t0, %t1, %t2, %t3, %ypn, %v0n, %v1n, %v2n, %v3n : f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr
          }
          %ds = llvm.getelementptr %DN[%dns] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %dsp = llvm.getelementptr %ds[%h0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %y#0, %dsp : f32, !llvm.ptr
          %ds1 = llvm.getelementptr %dsp[%n1_k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %y#1, %ds1 : f32, !llvm.ptr
          %ds2 = llvm.getelementptr %dsp[%n2_k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %y#2, %ds2 : f32, !llvm.ptr
          %ds3 = llvm.getelementptr %dsp[%n3_k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %y#3, %ds3 : f32, !llvm.ptr
        }
        }
      }
      // ---- final pass: out[t][h] = sum_k WT[t*K+k] * DN[t*K+k][h] (WT already carries 2.827);
      //    K == 2 unrolled (2 loads + 2 fma + store, 3 running pointers), else the loop version ----
      %k2 = arith.cmpi eq, %k, %two : i64
      scf.if %k2 {
        scf.for %ti = %zero to %t step %one : i64 {
          %tik = arith.muli %ti, %two : i64
          %oth = arith.muli %ti, %h : i64
          %tw0p = llvm.getelementptr %WT[%tik] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %tw0 = llvm.load %tw0p : !llvm.ptr -> f32
          %tik1 = arith.addi %tik, %one : i64
          %tw1p = llvm.getelementptr %WT[%tik1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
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
          %wtp = llvm.getelementptr %WT[%tik] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %dnp0 = arith.muli %tik, %h : i64
          %dnp = llvm.getelementptr %DN[%dnp0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %op0 = llvm.getelementptr %out[%oth] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          scf.for %hi = %zero to %h step %one iter_args(%dnp_i = %dnp, %op_i = %op0) -> (!llvm.ptr, !llvm.ptr) : i64 {
            %acc:2 = scf.for %ki = %zero to %k step %one iter_args(%s = %zero_f, %dnp_k = %dnp_i) -> (f32, !llvm.ptr) : i64 {
              %pi = arith.addi %tik, %ki : i64
              %twp = llvm.getelementptr %WT[%pi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %twv = llvm.load %twp : !llvm.ptr -> f32
              %dnv = llvm.load %dnp_k : !llvm.ptr -> f32
              %ns = llvm.intr.fma(%twv, %dnv, %s) : (f32, f32, f32) -> f32
              %dnp_kn = llvm.getelementptr %dnp_k[%h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %ns, %dnp_kn : f32, !llvm.ptr
            }
            llvm.store %acc#0, %op_i : f32, !llvm.ptr
            %dnp_n = llvm.getelementptr %dnp_i[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %op_n = llvm.getelementptr %op_i[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.yield %dnp_n, %op_n : !llvm.ptr, !llvm.ptr
          }
        }
      }
      scf.yield %ok : i32
    } else {
      // ---- direct scalar fallback (same as the baseline, including routing) ----
      %th = arith.muli %t, %h : i64
      scf.for %i = %zero to %th step %one : i64 {
        %op0 = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %zero_f, %op0 : f32, !llvm.ptr
      }
      %guL = llvm.alloca %f2 x f32 : (i64) -> !llvm.ptr
      %actL = llvm.alloca %f x f32 : (i64) -> !llvm.ptr
      %downL = llvm.alloca %h x f32 : (i64) -> !llvm.ptr
      %idL = llvm.alloca %tk x i64 : (i64) -> !llvm.ptr
      %wtL = llvm.alloca %tk x f32 : (i64) -> !llvm.ptr
      %c_ln2 = arith.constant 0.6931471805599453 : f32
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
          %idp = llvm.getelementptr %idL[%tki] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %best#0, %idp : i64, !llvm.ptr
          %scp = llvm.getelementptr %SC[%best#0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %sv = llvm.load %scp : !llvm.ptr -> f32
          %wtp = llvm.getelementptr %wtL[%tki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %sv, %wtp : f32, !llvm.ptr
          %bmp = llvm.getelementptr %BI[%best#0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %neg_inf, %bmp : f32, !llvm.ptr
        }
        %sumr = scf.for %ki = %zero to %k step %one iter_args(%s = %zero_f) -> f32 : i64 {
          %tki = arith.addi %tik, %ki : i64
          %wtp = llvm.getelementptr %wtL[%tki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %wv = llvm.load %wtp : !llvm.ptr -> f32
          %ns = arith.addf %s, %wv : f32
          scf.yield %ns : f32
        }
        %inv = arith.divf %one_f, %sumr : f32
        scf.for %ki = %zero to %k step %one : i64 {
          %tki = arith.addi %tik, %ki : i64
          %wtp = llvm.getelementptr %wtL[%tki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %wv = llvm.load %wtp : !llvm.ptr -> f32
          %wn = arith.mulf %wv, %inv : f32
          llvm.store %wn, %wtp : f32, !llvm.ptr
        }
      }
      scf.for %ti = %zero to %t step %one : i64 {
        %tik = arith.muli %ti, %k : i64
        %th0 = arith.muli %ti, %h : i64
        scf.for %ki = %zero to %k step %one : i64 {
          %idx = arith.addi %tik, %ki : i64
          %idp = llvm.getelementptr %idL[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %eid = llvm.load %idp : !llvm.ptr -> i64
          %wp = llvm.getelementptr %wtL[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, f32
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
            %gp = llvm.getelementptr %guL[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %acc, %gp : f32, !llvm.ptr
          }
          scf.for %j = %zero to %f step %one : i64 {
            %gp = llvm.getelementptr %guL[%j] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %g = llvm.load %gp : !llvm.ptr -> f32
            %ju = arith.addi %f, %j : i64
            %up = llvm.getelementptr %guL[%ju] : (!llvm.ptr, i64) -> !llvm.ptr, f32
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
            %ap = llvm.getelementptr %actL[%j] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %av, %ap : f32, !llvm.ptr
          }
          scf.for %hh = %zero to %h step %one : i64 {
            %acc = scf.for %jj = %zero to %f step %one iter_args(%a = %zero_f) -> f32 : i64 {
              %ap = llvm.getelementptr %actL[%jj] : (!llvm.ptr, i64) -> !llvm.ptr, f32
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
            %dp = llvm.getelementptr %downL[%hh] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %acc, %dp : f32, !llvm.ptr
          }
          scf.for %hh = %zero to %h step %one : i64 {
            %dp = llvm.getelementptr %downL[%hh] : (!llvm.ptr, i64) -> !llvm.ptr, f32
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
      scf.for %i = %zero to %th step %one : i64 {
        %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %ov = llvm.load %op : !llvm.ptr -> f32
        %nv = arith.mulf %ov, %scale : f32
        llvm.store %nv, %op : f32, !llvm.ptr
      }
      scf.yield %ok : i32
    }
    return %rc : i32
  }
}
