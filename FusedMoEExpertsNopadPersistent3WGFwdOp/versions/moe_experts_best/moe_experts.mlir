// Candidate T1ad: scalar register-blocked path for TileOps
// FusedMoEExpertsNopadPersistent3WGFwdOp (ame_current).
//
// T1/T2 (no AME matrix state): the T*K (token,k) pairs are grouped by expert id with a
// counting sort (exactly the nopad permute), then each expert processes its pairs two rows
// at a time (M=2) with four output rows (N=4) held in FP registers across the whole
// reduction. One unrolled (x2) K step = 12 loads + 32 fmul + 32 fadd + 3 pointer bumps,
// about 2.9 inst/MAC instead of ~8.6 in the direct translation. Addresses are strength
// reduced through iter_args, expert weight bases are hoisted, and the down GEMM reuses the
// same blocked loop and the weighted reduce is a final per-token pass over per-pair down
// rows (K == 2 unrolled: 2 loads + 2 fma + store per output element; pointers as iter_args),
// rows (a single store per DN element: folding the reduce into the down epilogue as an
// out[t] += tw*acc read-modify-write was measured 2.3% slower on the no-cache target).
// The silu loop carries 6 pointers as iter_args (no per-element stack reload), exp(-g) =
// 2^n * e^fr with e^fr Taylor(4) and the exponent clamped to >= 0 with srai/xori/and (no
// compare+select). Shapes with F % 4 != 0 or H % 4 != 0 take the direct loop: the down GEMM
// writes 4 output rows (h0..h0+3) per step without a tail, so H % 4 != 0 would overrun the
// (token,k) row (observed on [4,2,2,2,4]: max_rel_err 30).
module {
  func.func @ame_moe_experts(%hidden: !llvm.ptr, %w1: !llvm.ptr, %w2: !llvm.ptr, %topk_w: !llvm.ptr, %topk_ids: !llvm.ptr, %out: !llvm.ptr, %t: i64, %e: i64, %k: i64, %h: i64, %f: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %three = arith.constant 3 : i64
    %four = arith.constant 4 : i64
    %ok = arith.constant 0 : i32
    %gap0 = arith.addi %zero, %zero : i64
    %zero_i = arith.constant 0 : i32
    %one_i32 = arith.constant 1 : i32
    %neg_one_i = arith.constant -1 : i32
    %c31 = arith.constant 31 : i32
    %c127 = arith.constant 127 : i32
    %c23 = arith.constant 23 : i32
    %gap1 = arith.addi %zero, %zero : i64
    %cm126 = arith.constant -126 : i32
    %zero_f = arith.constant 0.0 : f32
    %one_f = arith.constant 1.0 : f32
    %c_log2e = arith.constant 1.4426950408889634 : f32
    %c_off = arith.constant 12582912.0 : f32
    %c_ln2 = arith.constant 0.6931471805599453 : f32
    %gap2 = arith.addi %zero, %zero : i64
    %c_neg_ln2 = arith.constant -0.6931471805599453 : f32
    %c7 = arith.constant 0.0001984126984126984 : f32
    %c6 = arith.constant 0.001388888888888889 : f32
    %c5 = arith.constant 0.008333333333333333 : f32
    %c4 = arith.constant 0.041666666666666664 : f32
    %c3 = arith.constant 0.16666666666666666 : f32
    %gap3 = arith.addi %zero, %zero : i64
    %c2 = arith.constant 0.5 : f32
    %f2 = arith.muli %two, %f : i64
    %tk = arith.muli %t, %k : i64
    %tkh = arith.muli %tk, %h : i64
    %ep1 = arith.addi %e, %one : i64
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
    %ZR = llvm.alloca %h x i32 : (i64) -> !llvm.ptr
    %CNT = llvm.alloca %e x i32 : (i64) -> !llvm.ptr
    %FILL = llvm.alloca %e x i32 : (i64) -> !llvm.ptr
    %OFF = llvm.alloca %ep1 x i32 : (i64) -> !llvm.ptr
    %PERM = llvm.alloca %tk x i32 : (i64) -> !llvm.ptr
    %rc = scf.if %friendly -> (i32) {
      scf.for %zi = %zero to %h step %one : i64 {
        %zp = llvm.getelementptr %ZR[%zi] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %zero_i, %zp : i32, !llvm.ptr
      }
      scf.for %ci = %zero to %e step %one : i64 {
        %cp = llvm.getelementptr %CNT[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %zero_i, %cp : i32, !llvm.ptr
      }
      scf.for %i = %zero to %tk step %one : i64 {
        %ip = llvm.getelementptr %topk_ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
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
        %ip = llvm.getelementptr %topk_ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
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
          %cntp1 = arith.addi %cnt, %one_i32 : i32
          %mt = arith.shrsi %cntp1, %one_i32 : i32
          %mt64 = arith.extsi %mt : i32 to i64
          scf.for %mb = %zero to %mt64 step %one : i64 {
            %mb2 = arith.muli %mb, %two : i64
            %mb2i = arith.trunci %mb2 : i64 to i32
            %c0 = arith.addi %ostart, %mb2i : i32
            %c1 = arith.addi %c0, %one_i32 : i32
            %p0p = llvm.getelementptr %PERM[%c0] : (!llvm.ptr, i32) -> !llvm.ptr, i32
            %p0i = llvm.load %p0p : !llvm.ptr -> i32
            %c1v = arith.cmpi slt, %c1, %oend : i32
            %c1c = arith.select %c1v, %c1, %c0 : i32
            %p1p = llvm.getelementptr %PERM[%c1c] : (!llvm.ptr, i32) -> !llvm.ptr, i32
            %p1i = llvm.load %p1p : !llvm.ptr -> i32
            %p1s = arith.select %c1v, %p1i, %neg_one_i : i32
            %p0 = arith.extsi %p0i : i32 to i64
            %p1 = arith.extsi %p1s : i32 to i64
            %t0 = arith.divsi %p0, %k : i64
            %t1 = arith.divsi %p1, %k : i64
            %t0h = arith.muli %t0, %h : i64
            %t1h = arith.muli %t1, %h : i64
            %xrow0 = llvm.getelementptr %hidden[%t0h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %xrow1 = llvm.getelementptr %hidden[%t1h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %has1 = arith.cmpi sge, %p1, %zero : i64
            %xrow1s = arith.select %has1, %xrow1, %ZR : !llvm.ptr
            %dn0 = arith.muli %p0, %h : i64
            %dn1 = arith.muli %p1, %h : i64
            // ---- gate_up: GU[m][n] = sum_h hidden[t_m][h] * w1[e][n][h], 4 rows x 2 pair-rows ----
            scf.for %n0 = %zero to %f2 step %four : i64 {
              %nb = arith.muli %n0, %h : i64
              %wp0 = llvm.getelementptr %w1p[%nb] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wp1 = llvm.getelementptr %wp0[%h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wp2 = llvm.getelementptr %wp0[%two_h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wp3 = llvm.getelementptr %wp0[%three_h] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %r:14 = scf.for %hh = %zero to %h step %one iter_args(%a00 = %zero_f, %a01 = %zero_f, %a10 = %zero_f, %a11 = %zero_f, %a20 = %zero_f, %a21 = %zero_f, %a30 = %zero_f, %a31 = %zero_f, %xp0 = %xrow0, %xp1 = %xrow1s, %wp0p = %wp0, %wp1p = %wp1, %wp2p = %wp2, %wp3p = %wp3) -> (f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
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
            // ---- act[m][j] = silu(GU[m][j]) * GU[m][F+j]; pointer iter_args, exponent clamped >= 0 ----
            %up0i = llvm.getelementptr %GU[%f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %gp1i = llvm.getelementptr %GU[%f2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %j1f0 = arith.addi %f2, %f : i64
            %up1i = llvm.getelementptr %GU[%j1f0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %ap1i = llvm.getelementptr %ACT[%f] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.for %j = %zero to %f step %one iter_args(%gp0 = %GU, %up0 = %up0i, %gp1 = %gp1i, %up1 = %up1i, %ap0 = %ACT, %ap1 = %ap1i) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
                %gv0 = llvm.load %gp0 : !llvm.ptr -> f32
                %uv0 = llvm.load %up0 : !llvm.ptr -> f32
                %s0_d = arith.negf %gv0 : f32
                %s0_y = arith.mulf %s0_d, %c_log2e : f32
                %s0_ya = arith.addf %s0_y, %c_off : f32
                %s0_ys = arith.subf %s0_ya, %c_off : f32
                %s0_ni = arith.fptosi %s0_ys : f32 to i32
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
                %s0_ev = arith.mulf %s0_pp, %s0_sf : f32
                %s0_den = arith.addf %one_f, %s0_ev : f32
                %s0_sg = arith.divf %one_f, %s0_den : f32
                %s0_sv = arith.mulf %gv0, %s0_sg : f32
                %s0_av = arith.mulf %s0_sv, %uv0 : f32
                llvm.store %s0_av, %ap0 : f32, !llvm.ptr
                %gv1 = llvm.load %gp1 : !llvm.ptr -> f32
                %uv1 = llvm.load %up1 : !llvm.ptr -> f32
                %s1_d = arith.negf %gv1 : f32
                %s1_y = arith.mulf %s1_d, %c_log2e : f32
                %s1_ya = arith.addf %s1_y, %c_off : f32
                %s1_ys = arith.subf %s1_ya, %c_off : f32
                %s1_ni = arith.fptosi %s1_ys : f32 to i32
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
              scf.if %has1 {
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
          }
        }
      }
      // ---- final pass: out[t][h] = sum_k topk_w[t*K+k] * DN[t*K+k][h]; K == 2 unrolled ----
      %k2 = arith.cmpi eq, %k, %two : i64
      scf.if %k2 {
        scf.for %ti = %zero to %t step %one : i64 {
          %tik = arith.muli %ti, %two : i64
          %oth = arith.muli %ti, %h : i64
          %tw0p = llvm.getelementptr %topk_w[%tik] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %tw0 = llvm.load %tw0p : !llvm.ptr -> f32
          %tik1 = arith.addi %tik, %one : i64
          %tw1p = llvm.getelementptr %topk_w[%tik1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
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
              %twp = llvm.getelementptr %topk_w[%pi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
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
      // ---- direct scalar fallback (same as the baseline) ----
      %th = arith.muli %t, %h : i64
      scf.for %i = %zero to %th step %one : i64 {
        %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %zero_f, %op : f32, !llvm.ptr
      }
      %guL = llvm.alloca %f2 x f32 : (i64) -> !llvm.ptr
      %actL = llvm.alloca %f x f32 : (i64) -> !llvm.ptr
      %downL = llvm.alloca %h x f32 : (i64) -> !llvm.ptr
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
            %p4 = arith.mulf %fr, %c4 : f32
            %p4b = arith.addf %p4, %c3 : f32
            %p4b2 = arith.mulf %p4b, %fr : f32
            %p2 = arith.addf %p4b2, %c2 : f32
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
      scf.yield %ok : i32
    }
    return %rc : i32
  }
}
