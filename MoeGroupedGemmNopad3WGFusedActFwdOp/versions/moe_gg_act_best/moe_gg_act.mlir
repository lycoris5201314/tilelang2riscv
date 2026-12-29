// Candidate moe_gg_act_t7: software-pipelined K loop for TileOps
// MoeGroupedGemmNopad3WGFusedActFwdOp (ame_current).
//
// Two-pass structure (GEMM -> GU scratch, then silu(g)*u) with rows 2 at a time (div-free row loop) and
// 2 gate + 2 up columns in 8 FP accumulators. The K loop is software-pipelined: step kk's
// 6 operand values are loaded in iteration kk-1 and carried in iter_args, so each iteration issues the
// next step's loads first and then runs the fma chain on values that have already arrived. On gem5 MinorCPU
// (no caches, LSQ queue of 1) the empty loop body alone costs 125 cycles/iteration and the exposed load
// latency another ~67; pipelining removes the latter without lengthening the body (unrolling x2 instead
// exposed 12 serial loads and regressed 46%). ffn % N_REG != 0 -> direct loop. silu via the exp recipe.
module {
  func.func @ame_moe_gg_act(%a: !llvm.ptr, %b: !llvm.ptr, %sizes: !llvm.ptr, %offsets: !llvm.ptr, %out: !llvm.ptr, %numel: i64, %e: i64, %ffn: i64, %k: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %three = arith.constant 3 : i64
    %four = arith.constant 4 : i64
    %ok = arith.constant 0 : i32
    %zero_i = arith.constant 0 : i32
    %c127 = arith.constant 127 : i32
    %c23 = arith.constant 23 : i32
    %cm126 = arith.constant -126 : i32
    %zero_f = arith.constant 0.0 : f32
    %one_f = arith.constant 1.0 : f32
    %c_log2e = arith.constant 1.4426950408889634 : f32
    %c_off = arith.constant 12582912.0 : f32
    %c_neg_ln2 = arith.constant -0.6931471805599453 : f32
    %c7 = arith.constant 0.0001984126984126984 : f32
    %c6 = arith.constant 0.001388888888888889 : f32
    %c5 = arith.constant 0.008333333333333333 : f32
    %c4 = arith.constant 0.041666666666666664 : f32
    %c3 = arith.constant 0.16666666666666666 : f32
    %c2 = arith.constant 0.5 : f32
    %f2 = arith.muli %two, %ffn : i64
    %fr = arith.remsi %ffn, %two : i64
    %fok = arith.cmpi eq, %fr, %zero : i64
    %ZR = llvm.alloca %k x f32 : (i64) -> !llvm.ptr
    %nf2 = arith.muli %numel, %f2 : i64
    %GU = llvm.alloca %nf2 x f32 : (i64) -> !llvm.ptr
    %rc = scf.if %fok -> (i32) {
      scf.for %zi = %zero to %k step %one : i64 {
        %zp = llvm.getelementptr %ZR[%zi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %zero_f, %zp : f32, !llvm.ptr
      }
      %ffn_k = arith.muli %ffn, %k : i64
      scf.for %ei = %zero to %e step %one : i64 {
        %op = llvm.getelementptr %offsets[%ei] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %ostart32 = llvm.load %op : !llvm.ptr -> i32
        %sp = llvm.getelementptr %sizes[%ei] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %cnt32 = llvm.load %sp : !llvm.ptr -> i32
        %haswork = arith.cmpi sgt, %cnt32, %zero_i : i32
        scf.if %haswork {
          %ostart = arith.extsi %ostart32 : i32 to i64
          %cnt = arith.extsi %cnt32 : i32 to i64
          %e2f = arith.muli %ei, %f2 : i64
          %ebase = arith.muli %e2f, %k : i64
          %bp = llvm.getelementptr %b[%ebase] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %oend = arith.addi %ostart, %cnt : i64
          scf.for %rb = %ostart to %oend step %two : i64 {
            %r0 = arith.addi %rb, %zero : i64
            %r0k = arith.muli %r0, %k : i64
            %x0 = llvm.getelementptr %a[%r0k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %r1 = arith.addi %r0, %one : i64
            %r1k = arith.muli %r1, %k : i64
            %x1 = llvm.getelementptr %a[%r1k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %has1 = arith.cmpi slt, %r1, %oend : i64
            %x1s = arith.select %has1, %x1, %ZR : !llvm.ptr
            scf.for %n0 = %zero to %ffn step %two : i64 {
              %nb = arith.muli %n0, %k : i64
              %wg0 = llvm.getelementptr %bp[%nb] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wg1 = llvm.getelementptr %wg0[%k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %unb = arith.addi %nb, %ffn_k : i64
              %wu0 = llvm.getelementptr %bp[%unb] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wu1 = llvm.getelementptr %wu0[%k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v0_p = llvm.getelementptr %x0[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v00 = llvm.load %v0_p : !llvm.ptr -> f32
              %v1_p = llvm.getelementptr %x1s[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v10 = llvm.load %v1_p : !llvm.ptr -> f32
              %v2_p = llvm.getelementptr %wg0[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v20 = llvm.load %v2_p : !llvm.ptr -> f32
              %v3_p = llvm.getelementptr %wg1[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v30 = llvm.load %v3_p : !llvm.ptr -> f32
              %v4_p = llvm.getelementptr %wu0[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v40 = llvm.load %v4_p : !llvm.ptr -> f32
              %v5_p = llvm.getelementptr %wu1[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v50 = llvm.load %v5_p : !llvm.ptr -> f32
              %r:20 = scf.for %kk = %one to %k step %one iter_args(%a00 = %zero_f, %a01 = %zero_f, %a02 = %zero_f, %a03 = %zero_f, %a10 = %zero_f, %a11 = %zero_f, %a12 = %zero_f, %a13 = %zero_f, %xp0 = %x0, %xp1 = %x1s, %wg0p = %wg0, %wg1p = %wg1, %wu0p = %wu0, %wu1p = %wu1, %v0 = %v00, %v1 = %v10, %v2 = %v20, %v3 = %v30, %v4 = %v40, %v5 = %v50) -> (f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, f32, f32, f32, f32, f32, f32) : i64 {
                %xp0n = llvm.getelementptr %xp0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v0n = llvm.load %xp0n : !llvm.ptr -> f32
                %xp1n = llvm.getelementptr %xp1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v1n = llvm.load %xp1n : !llvm.ptr -> f32
                %wg0pn = llvm.getelementptr %wg0p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v2n = llvm.load %wg0pn : !llvm.ptr -> f32
                %wg1pn = llvm.getelementptr %wg1p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v3n = llvm.load %wg1pn : !llvm.ptr -> f32
                %wu0pn = llvm.getelementptr %wu0p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v4n = llvm.load %wu0pn : !llvm.ptr -> f32
                %wu1pn = llvm.getelementptr %wu1p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v5n = llvm.load %wu1pn : !llvm.ptr -> f32
                %s00 = llvm.intr.fma(%v0, %v2, %a00) : (f32, f32, f32) -> f32
                %s01 = llvm.intr.fma(%v0, %v3, %a01) : (f32, f32, f32) -> f32
                %s02 = llvm.intr.fma(%v0, %v4, %a02) : (f32, f32, f32) -> f32
                %s03 = llvm.intr.fma(%v0, %v5, %a03) : (f32, f32, f32) -> f32
                %s10 = llvm.intr.fma(%v1, %v2, %a10) : (f32, f32, f32) -> f32
                %s11 = llvm.intr.fma(%v1, %v3, %a11) : (f32, f32, f32) -> f32
                %s12 = llvm.intr.fma(%v1, %v4, %a12) : (f32, f32, f32) -> f32
                %s13 = llvm.intr.fma(%v1, %v5, %a13) : (f32, f32, f32) -> f32
                scf.yield %s00, %s01, %s02, %s03, %s10, %s11, %s12, %s13, %xp0n, %xp1n, %wg0pn, %wg1pn, %wu0pn, %wu1pn, %v0n, %v1n, %v2n, %v3n, %v4n, %v5n : f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, f32, f32, f32, f32, f32, f32
              }
              %e00 = llvm.intr.fma(%r#14, %r#16, %r#0) : (f32, f32, f32) -> f32
              %e01 = llvm.intr.fma(%r#14, %r#17, %r#1) : (f32, f32, f32) -> f32
              %e02 = llvm.intr.fma(%r#14, %r#18, %r#2) : (f32, f32, f32) -> f32
              %e03 = llvm.intr.fma(%r#14, %r#19, %r#3) : (f32, f32, f32) -> f32
              %e10 = llvm.intr.fma(%r#15, %r#16, %r#4) : (f32, f32, f32) -> f32
              %e11 = llvm.intr.fma(%r#15, %r#17, %r#5) : (f32, f32, f32) -> f32
              %e12 = llvm.intr.fma(%r#15, %r#18, %r#6) : (f32, f32, f32) -> f32
              %e13 = llvm.intr.fma(%r#15, %r#19, %r#7) : (f32, f32, f32) -> f32
              %r0f2 = arith.muli %r0, %f2 : i64
              %gr0 = arith.addi %r0f2, %n0 : i64
              %gp0 = llvm.getelementptr %GU[%gr0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %up0 = llvm.getelementptr %gp0[%ffn] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %e00, %gp0 : f32, !llvm.ptr
              llvm.store %e02, %up0 : f32, !llvm.ptr
              %gp0_1 = llvm.getelementptr %gp0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %e01, %gp0_1 : f32, !llvm.ptr
              %up0_1 = llvm.getelementptr %up0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %e03, %up0_1 : f32, !llvm.ptr
              scf.if %has1 {
                %r1f2 = arith.muli %r1, %f2 : i64
                %gr1 = arith.addi %r1f2, %n0 : i64
                %gp1 = llvm.getelementptr %GU[%gr1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %up1 = llvm.getelementptr %gp1[%ffn] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %e10, %gp1 : f32, !llvm.ptr
                llvm.store %e12, %up1 : f32, !llvm.ptr
                %gp1_1 = llvm.getelementptr %gp1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %e11, %gp1_1 : f32, !llvm.ptr
                %up1_1 = llvm.getelementptr %up1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %e13, %up1_1 : f32, !llvm.ptr
              }
            }
          }
        }
      }
      scf.for %row = %zero to %numel step %one : i64 {
        %rowf2 = arith.muli %row, %f2 : i64
        %gbase = llvm.getelementptr %GU[%rowf2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %ubase = llvm.getelementptr %gbase[%ffn] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %rowf = arith.muli %row, %ffn : i64
        %obase = llvm.getelementptr %out[%rowf] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        scf.for %n = %zero to %ffn step %one : i64 {
          %gn = llvm.getelementptr %gbase[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %g = llvm.load %gn : !llvm.ptr -> f32
          %un = llvm.getelementptr %ubase[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %u = llvm.load %un : !llvm.ptr -> f32
          %s_d = arith.negf %g : f32
          %s_y = arith.mulf %s_d, %c_log2e : f32
          %s_ya = arith.addf %s_y, %c_off : f32
          %s_ys = arith.subf %s_ya, %c_off : f32
          %s_ni = arith.fptosi %s_ys : f32 to i32
          %s_nc = arith.minsi %s_ni, %c127 : i32
          %s_nf = arith.sitofp %s_nc : i32 to f32
          %s_fr = llvm.intr.fma(%s_nf, %c_neg_ln2, %s_d) : (f32, f32, f32) -> f32
          %s_t7 = arith.mulf %s_fr, %c7 : f32
          %s_t6 = llvm.intr.fma(%s_fr, %s_t7, %c6) : (f32, f32, f32) -> f32
          %s_t5 = llvm.intr.fma(%s_fr, %s_t6, %c5) : (f32, f32, f32) -> f32
          %s_t4 = llvm.intr.fma(%s_fr, %s_t5, %c4) : (f32, f32, f32) -> f32
          %s_t3 = llvm.intr.fma(%s_fr, %s_t4, %c3) : (f32, f32, f32) -> f32
          %s_t2 = llvm.intr.fma(%s_fr, %s_t3, %c2) : (f32, f32, f32) -> f32
          %s_t1 = llvm.intr.fma(%s_fr, %s_t2, %one_f) : (f32, f32, f32) -> f32
          %s_pp = llvm.intr.fma(%s_fr, %s_t1, %one_f) : (f32, f32, f32) -> f32
          %s_n127 = arith.addi %s_nc, %c127 : i32
          %s_sh = arith.shli %s_n127, %c23 : i32
          %s_sf = arith.bitcast %s_sh : i32 to f32
          %s_rs = arith.mulf %s_pp, %s_sf : f32
          %s_low = arith.cmpi slt, %s_nc, %cm126 : i32
          %s_ev = arith.select %s_low, %zero_f, %s_rs : f32
          %s_den = arith.addf %one_f, %s_ev : f32
          %s_sg = arith.divf %one_f, %s_den : f32
          %s_sv = arith.mulf %g, %s_sg : f32
          %s_cv = arith.mulf %s_sv, %u : f32
          %on = llvm.getelementptr %obase[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %s_cv, %on : f32, !llvm.ptr
        }
      }
      scf.yield %ok : i32
    } else {
      %guL = llvm.alloca %f2 x f32 : (i64) -> !llvm.ptr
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
              %gp = llvm.getelementptr %guL[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %acc, %gp : f32, !llvm.ptr
            }
            scf.for %n = %zero to %ffn step %one : i64 {
              %gp = llvm.getelementptr %guL[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %g = llvm.load %gp : !llvm.ptr -> f32
              %nf = arith.addi %ffn, %n : i64
              %up = llvm.getelementptr %guL[%nf] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %u = llvm.load %up : !llvm.ptr -> f32
              %s_d = arith.negf %g : f32
              %s_y = arith.mulf %s_d, %c_log2e : f32
              %s_ya = arith.addf %s_y, %c_off : f32
              %s_ys = arith.subf %s_ya, %c_off : f32
              %s_ni = arith.fptosi %s_ys : f32 to i32
              %s_nc = arith.minsi %s_ni, %c127 : i32
              %s_nf = arith.sitofp %s_nc : i32 to f32
              %s_fr = llvm.intr.fma(%s_nf, %c_neg_ln2, %s_d) : (f32, f32, f32) -> f32
              %s_t7 = arith.mulf %s_fr, %c7 : f32
              %s_t6 = llvm.intr.fma(%s_fr, %s_t7, %c6) : (f32, f32, f32) -> f32
              %s_t5 = llvm.intr.fma(%s_fr, %s_t6, %c5) : (f32, f32, f32) -> f32
              %s_t4 = llvm.intr.fma(%s_fr, %s_t5, %c4) : (f32, f32, f32) -> f32
              %s_t3 = llvm.intr.fma(%s_fr, %s_t4, %c3) : (f32, f32, f32) -> f32
              %s_t2 = llvm.intr.fma(%s_fr, %s_t3, %c2) : (f32, f32, f32) -> f32
              %s_t1 = llvm.intr.fma(%s_fr, %s_t2, %one_f) : (f32, f32, f32) -> f32
              %s_pp = llvm.intr.fma(%s_fr, %s_t1, %one_f) : (f32, f32, f32) -> f32
              %s_n127 = arith.addi %s_nc, %c127 : i32
              %s_sh = arith.shli %s_n127, %c23 : i32
              %s_sf = arith.bitcast %s_sh : i32 to f32
              %s_rs = arith.mulf %s_pp, %s_sf : f32
              %s_low = arith.cmpi slt, %s_nc, %cm126 : i32
              %s_ev = arith.select %s_low, %zero_f, %s_rs : f32
              %s_den = arith.addf %one_f, %s_ev : f32
              %s_sg = arith.divf %one_f, %s_den : f32
              %s_sv = arith.mulf %g, %s_sg : f32
              %s_cv = arith.mulf %s_sv, %u : f32
              %of0 = arith.muli %slot, %ffn : i64
              %oi = arith.addi %of0, %n : i64
              %opn = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %s_cv, %opn : f32, !llvm.ptr
            }
          }
        }
      }
      scf.yield %ok : i32
    }
    return %rc : i32
  }
}
