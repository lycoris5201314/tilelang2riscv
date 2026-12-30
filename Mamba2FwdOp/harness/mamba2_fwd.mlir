// Baseline (direct translation) of TileOps Mamba2FwdOp on the ame_current target.
// Scalar FP32 chain DaCumsum -> CB -> SSDChunkState -> SSDStatePassing -> SSDChunkScan
// (tileops/testing/mamba2_reference.py::mamba2_fwd_ref; all intermediates FP32, dt_out is
// not rounded to the input dtype; return_final_states=True, initial states = 0):
//   d[t,h]        = softplus(dt[t,h] + dt_bias[h])  (d > 20 -> d), clamp(d, 0, inf)
//   dA[c,l]       = sum_{i<=l} d[c,i] * A[h]          (chunk-local inclusive cumsum)
//   cb[c,l,s]     = sum_n C[l,n] * B[s,n]             (s <= l, else 0)
//   states[p,n]   = sum_l x[l,p] * B[l,n] * exp(dA[c,Q-1] - dA[c,l]) * d[c,l]
//   s_{c+1}       = exp(dA[c,Q-1]) * s_c + states ;   prev[c] = s_c
//   y[l,p]        = exp(dA[c,l]) * sum_n C[l,n] * prev[c][p,n]
//                + sum_{s<=l} cb[c,l,s] * exp(dA[c,l] - dA[c,s]) * d[c,s] * x[s,p]
//   final_states[h,p,n] = s_{NC}
// Transcendentals are the scalar recipes of the task spec: exp = range reduction (1.5*2^23
// rounding) + 7th-order Taylor; log = exponent/mantissa split + odd atanh series;
// softplus = log(1 + exp(d)) with the >20 bypass. No AME state is used.
// ABI (fixed by the driver): ame_mamba2_fwd(x, dt, a, b, c, dt_bias, out, b, s, h, p, g, n, q) -> i32.
module {
  func.func @ame_mamba2_fwd(%x: !llvm.ptr, %dt: !llvm.ptr, %a: !llvm.ptr, %bmat: !llvm.ptr, %cmat: !llvm.ptr, %dtb: !llvm.ptr, %out: !llvm.ptr, %b: i64, %s: i64, %h: i64, %p: i64, %g: i64, %n: i64, %q: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %ok = arith.constant 0 : i32
    %zero_f = arith.constant 0.0 : f32
    %one_f = arith.constant 1.0 : f32
    %two_f = arith.constant 2.0 : f32
    %twenty_f = arith.constant 20.0 : f32
    %c_log2e = arith.constant 1.4426950408889634 : f32
    // 1.5*2^23: (y + magic) - magic rounds y to the nearest integer for |y| < 2^22 at both signs.
    %c_magic = arith.constant 12582912.0 : f32
    %c_ln2 = arith.constant 0.6931471805599453 : f32
    %c_1_5040 = arith.constant 0.0001984126984126984 : f32
    %c_1_720 = arith.constant 0.001388888888888889 : f32
    %c_1_120 = arith.constant 0.008333333333333333 : f32
    %c_1_24 = arith.constant 0.041666666666666664 : f32
    %c_1_6 = arith.constant 0.16666666666666666 : f32
    %c_half = arith.constant 0.5 : f32
    %c_1_3 = arith.constant 0.3333333333333333 : f32
    %c_1_5 = arith.constant 0.2 : f32
    %c_1_7 = arith.constant 0.14285714285714285 : f32
    %c_1_9 = arith.constant 0.1111111111111111 : f32
    %c_1_11 = arith.constant 0.09090909090909091 : f32
    %zero_i = arith.constant 0 : i32
    %c_127 = arith.constant 127 : i32
    %c_23 = arith.constant 23 : i32
    %c_255 = arith.constant 255 : i32
    %c_m126 = arith.constant -126 : i32
    %nc = arith.divsi %s, %q : i64
    %hpg = arith.divsi %h, %g : i64
    %gn = arith.muli %g, %n : i64
    %qq = arith.muli %q, %q : i64
    %pn = arith.muli %p, %n : i64
    %hp = arith.muli %h, %p : i64
    %bs_n = arith.muli %b, %s : i64
    %bh = arith.muli %b, %h : i64
    // y block size = B*S*H*P elements; final_states start right after it in the output buffer.
    %yblk_n = arith.muli %bs_n, %hp : i64
    %bhnc = arith.muli %bh, %nc : i64
    %dtab = arith.muli %bhnc, %q : i64
    %bnc = arith.muli %b, %nc : i64
    %cbtab = arith.muli %bnc, %gn : i64
    %cbtab_1 = arith.muli %cbtab, %qq : i64
    %dbuf = llvm.alloca %dtab x f32 : (i64) -> !llvm.ptr
    %dabuf = llvm.alloca %dtab x f32 : (i64) -> !llvm.ptr
    %cbbuf = llvm.alloca %cbtab_1 x f32 : (i64) -> !llvm.ptr
    %stbuf = llvm.alloca %pn x f32 : (i64) -> !llvm.ptr
    %nwbuf = llvm.alloca %pn x f32 : (i64) -> !llvm.ptr
    // ---------------- Step 1: DaCumsum ----------------
    scf.for %bi = %zero to %b step %one : i64 {
      %bs = arith.muli %bi, %s : i64
      %bh_i = arith.muli %bi, %h : i64
      scf.for %hh = %zero to %h step %one : i64 {
        %ap = llvm.getelementptr %a[%hh] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %av = llvm.load %ap : !llvm.ptr -> f32
        %dbp = llvm.getelementptr %dtb[%hh] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %dbv = llvm.load %dbp : !llvm.ptr -> f32
        %bh_h = arith.addi %bh_i, %hh : i64
        %bhc = arith.muli %bh_h, %nc : i64
        scf.for %c = %zero to %nc step %one : i64 {
          %bh_cc = arith.addi %bhc, %c : i64
          %dbase = arith.muli %bh_cc, %q : i64
          %cq = arith.muli %c, %q : i64
          %sc = arith.addi %bs, %cq : i64
          %acc0 = arith.constant 0.0 : f32
          scf.for %l = %zero to %q step %one iter_args(%acc =  %acc0) -> f32 : i64 {
            %tl = arith.addi %sc, %l : i64
            %tlh = arith.muli %tl, %h : i64
            %ti = arith.addi %tlh, %hh : i64
            %dtp = llvm.getelementptr %dt[%ti] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %dtv = llvm.load %dtp : !llvm.ptr -> f32
            %dv = arith.addf %dtv, %dbv : f32
            // softplus(dv) = log(1 + exp(dv)), bypass when dv > 20
            %ey = arith.mulf %dv, %c_log2e : f32
            %eyr = arith.addf %ey, %c_magic : f32
            %enf = arith.subf %eyr, %c_magic : f32
            %eni = arith.fptosi %enf : f32 to i32
            %enl = arith.mulf %enf, %c_ln2 : f32
            %ef = arith.subf %dv, %enl : f32
            %et = arith.mulf %ef, %c_1_5040 : f32
            %et_1 = arith.addf %et, %c_1_720 : f32
            %et_2 = arith.mulf %et_1, %ef : f32
            %et_3 = arith.addf %et_2, %c_1_120 : f32
            %et_4 = arith.mulf %et_3, %ef : f32
            %et_5 = arith.addf %et_4, %c_1_24 : f32
            %et_6 = arith.mulf %et_5, %ef : f32
            %et_7 = arith.addf %et_6, %c_1_6 : f32
            %et_8 = arith.mulf %et_7, %ef : f32
            %et_9 = arith.addf %et_8, %c_half : f32
            %et_10 = arith.mulf %et_9, %ef : f32
            %et_11 = arith.addf %et_10, %one_f : f32
            %er = arith.mulf %et_11, %ef : f32
            %er_1 = arith.addf %er, %one_f : f32
            %esmall = arith.cmpi slt, %eni, %c_m126 : i32
            %eei = arith.addi %eni, %c_127 : i32
            %esh = arith.shli %eei, %c_23 : i32
            %esb = arith.select %esmall, %zero_i, %esh : i32
            %esf = arith.bitcast %esb : i32 to f32
            %ex = arith.mulf %er_1, %esf : f32
            %ze = arith.addf %ex, %one_f : f32
            // log(ze)
            %lb = arith.bitcast %ze : f32 to i32
            %lesh = arith.shrui %lb, %c_23 : i32
            %le8 = arith.andi %lesh, %c_255 : i32
            %lei = arith.subi %le8, %c_127 : i32
            %lme = arith.subi %c_127, %lei : i32
            %lme8 = arith.andi %lme, %c_255 : i32
            %lmsh = arith.shli %lme8, %c_23 : i32
            %lmsc = arith.bitcast %lmsh : i32 to f32
            %lm = arith.mulf %ze, %lmsc : f32
            %lnm = arith.subf %lm, %one_f : f32
            %ldm = arith.addf %lm, %one_f : f32
            %ls = arith.divf %lnm, %ldm : f32
            %ls2 = arith.mulf %ls, %ls : f32
            %lu = arith.mulf %ls2, %c_1_11 : f32
            %lu_1 = arith.addf %lu, %c_1_9 : f32
            %lu_2 = arith.mulf %lu_1, %ls2 : f32
            %lu_3 = arith.addf %lu_2, %c_1_7 : f32
            %lu_4 = arith.mulf %lu_3, %ls2 : f32
            %lu_5 = arith.addf %lu_4, %c_1_5 : f32
            %lu_6 = arith.mulf %lu_5, %ls2 : f32
            %lu_7 = arith.addf %lu_6, %c_1_3 : f32
            %lu_8 = arith.mulf %lu_7, %ls2 : f32
            %lpoly = arith.addf %lu_8, %one_f : f32
            %llm = arith.mulf %ls, %lpoly : f32
            %llm_1 = arith.mulf %llm, %two_f : f32
            %lef = arith.sitofp %lei : i32 to f32
            %lel = arith.mulf %lef, %c_ln2 : f32
            %lg = arith.addf %lel, %llm_1 : f32
            %big = arith.cmpf ogt, %dv, %twenty_f : f32
            %d1 = arith.select %big, %dv, %lg : f32
            %d = arith.maxnumf %d1, %zero_f : f32
            %di = arith.addi %dbase, %l : i64
            %dp = llvm.getelementptr %dbuf[%di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %d, %dp : f32, !llvm.ptr
            %da = arith.mulf %d, %av : f32
            %acc2 = arith.addf %acc, %da : f32
            %dap = llvm.getelementptr %dabuf[%di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %acc2, %dap : f32, !llvm.ptr
            scf.yield %acc2 : f32
          }
        }
      }
    }
    // ---------------- Step 2: CB ----------------
    scf.for %bi_1 = %zero to %b step %one : i64 {
      %bs = arith.muli %bi_1, %s : i64
      %bnc_i = arith.muli %bi_1, %nc : i64
      scf.for %c = %zero to %nc step %one : i64 {
        %bc = arith.addi %bnc_i, %c : i64
        %cq = arith.muli %c, %q : i64
        %sc = arith.addi %bs, %cq : i64
        scf.for %gg = %zero to %g step %one : i64 {
          %bcg = arith.muli %bc, %g : i64
          %bcg_1 = arith.addi %bcg, %gg : i64
          %obase = arith.muli %bcg_1, %qq : i64
          scf.for %l = %zero to %q step %one : i64 {
            %tl = arith.addi %sc, %l : i64
            %tlg = arith.muli %tl, %g : i64
            %tlg_1 = arith.addi %tlg, %gg : i64
            %cbase = arith.muli %tlg_1, %n : i64
            %lq = arith.muli %l, %q : i64
            scf.for %ss = %zero to %q step %one : i64 {
              %le = arith.cmpi sle, %ss, %l : i64
              %cbv = scf.if %le -> (f32) {
                %acc0 = arith.constant 0.0 : f32
                %acc = scf.for %nn = %zero to %n step %one iter_args(%ai =  %acc0) -> f32 : i64 {
                  %ci = arith.addi %cbase, %nn : i64
                  %cp = llvm.getelementptr %cmat[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %cv = llvm.load %cp : !llvm.ptr -> f32
                  %ts = arith.addi %sc, %ss : i64
                  %tsg = arith.muli %ts, %g : i64
                  %tsg_1 = arith.addi %tsg, %gg : i64
                  %bbase = arith.muli %tsg_1, %n : i64
                  %bidx = arith.addi %bbase, %nn : i64
                  %bp = llvm.getelementptr %bmat[%bidx] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %bv = llvm.load %bp : !llvm.ptr -> f32
                  %pr = arith.mulf %cv, %bv : f32
                  %acc2 = arith.addf %ai, %pr : f32
                  scf.yield %acc2 : f32
                }
                scf.yield %acc : f32
              } else {
                scf.yield %zero_f : f32
              }
              %oi = arith.addi %obase, %lq : i64
              %oi_1 = arith.addi %oi, %ss : i64
              %op = llvm.getelementptr %cbbuf[%oi_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %cbv, %op : f32, !llvm.ptr
            }
          }
        }
      }
    }
    // ---------------- Steps 3-5 per (b, h): chunk state, state passing, chunk scan ----------------
    scf.for %bi_1 = %zero to %b step %one : i64 {
      %bs = arith.muli %bi_1, %s : i64
      %bh_i = arith.muli %bi_1, %h : i64
      scf.for %hh = %zero to %h step %one : i64 {
        %grp = arith.divsi %hh, %hpg : i64
        %bh_h = arith.addi %bh_i, %hh : i64
        %bhc = arith.muli %bh_h, %nc : i64
        %bc_i = arith.muli %bi_1, %nc : i64
        // final_states[b,h,p,n] = stbuf[p,n], written after the y block (out + b*s*h*p)
        %fbase0 = arith.muli %bh_h, %pn : i64
        %fbase = arith.addi %yblk_n, %fbase0 : i64
        // prev (state entering chunk 0) = 0
        scf.for %i = %zero to %pn step %one : i64 {
          %sp = llvm.getelementptr %stbuf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %zero_f, %sp : f32, !llvm.ptr
        }
        scf.for %c = %zero to %nc step %one : i64 {
          %bh_cc = arith.addi %bhc, %c : i64
          %dbase = arith.muli %bh_cc, %q : i64
          %bc = arith.addi %bc_i, %c : i64
          %bcg = arith.muli %bc, %g : i64
          %bcg_1 = arith.addi %bcg, %grp : i64
          %cbbase = arith.muli %bcg_1, %qq : i64
          %cq = arith.muli %c, %q : i64
          %sc = arith.addi %bs, %cq : i64
          %qm1 = arith.subi %q, %one : i64
          %dendi = arith.addi %dbase, %qm1 : i64
          %dendp = llvm.getelementptr %dabuf[%dendi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %dend = llvm.load %dendp : !llvm.ptr -> f32
          // exp(dA[c,Q-1])
          %xy = arith.mulf %dend, %c_log2e : f32
          %xyr = arith.addf %xy, %c_magic : f32
          %xnf = arith.subf %xyr, %c_magic : f32
          %xni = arith.fptosi %xnf : f32 to i32
          %xnl = arith.mulf %xnf, %c_ln2 : f32
          %xf = arith.subf %dend, %xnl : f32
          %xt = arith.mulf %xf, %c_1_5040 : f32
          %xt_1 = arith.addf %xt, %c_1_720 : f32
          %xt_2 = arith.mulf %xt_1, %xf : f32
          %xt_3 = arith.addf %xt_2, %c_1_120 : f32
          %xt_4 = arith.mulf %xt_3, %xf : f32
          %xt_5 = arith.addf %xt_4, %c_1_24 : f32
          %xt_6 = arith.mulf %xt_5, %xf : f32
          %xt_7 = arith.addf %xt_6, %c_1_6 : f32
          %xt_8 = arith.mulf %xt_7, %xf : f32
          %xt_9 = arith.addf %xt_8, %c_half : f32
          %xt_10 = arith.mulf %xt_9, %xf : f32
          %xt_11 = arith.addf %xt_10, %one_f : f32
          %xr = arith.mulf %xt_11, %xf : f32
          %xr_1 = arith.addf %xr, %one_f : f32
          %xsmall = arith.cmpi slt, %xni, %c_m126 : i32
          %xei = arith.addi %xni, %c_127 : i32
          %xsh = arith.shli %xei, %c_23 : i32
          %xsb = arith.select %xsmall, %zero_i, %xsh : i32
          %xsf = arith.bitcast %xsb : i32 to f32
          %eend = arith.mulf %xr_1, %xsf : f32
          // next state: nwbuf[p,n] = eend * stbuf[p,n] + sum_l x[l,p] * B[l,n] * exp(dend - dA[l]) * d[l]
          scf.for %pp = %zero to %p step %one : i64 {
            %pn_i = arith.muli %pp, %n : i64
            scf.for %nn = %zero to %n step %one : i64 {
              %si = arith.addi %pn_i, %nn : i64
              %stp = llvm.getelementptr %stbuf[%si] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %stv = llvm.load %stp : !llvm.ptr -> f32
              %acc0 = arith.constant 0.0 : f32
              %cs = scf.for %l = %zero to %q step %one iter_args(%acc =  %acc0) -> f32 : i64 {
                %tl = arith.addi %sc, %l : i64
                %tlh = arith.muli %tl, %h : i64
                %tlh_1 = arith.addi %tlh, %hh : i64
                %xi0 = arith.muli %tlh_1, %p : i64
                %xi = arith.addi %xi0, %pp : i64
                %xp = llvm.getelementptr %x[%xi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %xv = llvm.load %xp : !llvm.ptr -> f32
                %tlg = arith.muli %tl, %g : i64
                %tlg_1 = arith.addi %tlg, %grp : i64
                %bb = arith.muli %tlg_1, %n : i64
                %bi2 = arith.addi %bb, %nn : i64
                %bp = llvm.getelementptr %bmat[%bi2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bv = llvm.load %bp : !llvm.ptr -> f32
                %di = arith.addi %dbase, %l : i64
                %dap = llvm.getelementptr %dabuf[%di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %dal = llvm.load %dap : !llvm.ptr -> f32
                %dd = arith.subf %dend, %dal : f32
                // exp(dd)
                %wy = arith.mulf %dd, %c_log2e : f32
                %wyr = arith.addf %wy, %c_magic : f32
                %wnf = arith.subf %wyr, %c_magic : f32
                %wni = arith.fptosi %wnf : f32 to i32
                %wnl = arith.mulf %wnf, %c_ln2 : f32
                %wf = arith.subf %dd, %wnl : f32
                %wt = arith.mulf %wf, %c_1_5040 : f32
                %wt_1 = arith.addf %wt, %c_1_720 : f32
                %wt_2 = arith.mulf %wt_1, %wf : f32
                %wt_3 = arith.addf %wt_2, %c_1_120 : f32
                %wt_4 = arith.mulf %wt_3, %wf : f32
                %wt_5 = arith.addf %wt_4, %c_1_24 : f32
                %wt_6 = arith.mulf %wt_5, %wf : f32
                %wt_7 = arith.addf %wt_6, %c_1_6 : f32
                %wt_8 = arith.mulf %wt_7, %wf : f32
                %wt_9 = arith.addf %wt_8, %c_half : f32
                %wt_10 = arith.mulf %wt_9, %wf : f32
                %wt_11 = arith.addf %wt_10, %one_f : f32
                %wr = arith.mulf %wt_11, %wf : f32
                %wr_1 = arith.addf %wr, %one_f : f32
                %wsmall = arith.cmpi slt, %wni, %c_m126 : i32
                %wei = arith.addi %wni, %c_127 : i32
                %wsh = arith.shli %wei, %c_23 : i32
                %wsb = arith.select %wsmall, %zero_i, %wsh : i32
                %wsf = arith.bitcast %wsb : i32 to f32
                %we = arith.mulf %wr_1, %wsf : f32
                %dp = llvm.getelementptr %dbuf[%di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %dv2 = llvm.load %dp : !llvm.ptr -> f32
                %wv = arith.mulf %we, %dv2 : f32
                %pr = arith.mulf %xv, %bv : f32
                %pr_1 = arith.mulf %pr, %wv : f32
                %acc2 = arith.addf %acc, %pr_1 : f32
                scf.yield %acc2 : f32
              }
              %sc_v = arith.mulf %eend, %stv : f32
              %nw = arith.addf %sc_v, %cs : f32
              %nwp = llvm.getelementptr %nwbuf[%si] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %nw, %nwp : f32, !llvm.ptr
            }
          }
          // y for chunk c: stbuf still holds prev[c]
          scf.for %l = %zero to %q step %one : i64 {
            %di = arith.addi %dbase, %l : i64
            %dap = llvm.getelementptr %dabuf[%di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %dal = llvm.load %dap : !llvm.ptr -> f32
            // exp(dA[c,l])
            %ay = arith.mulf %dal, %c_log2e : f32
            %ayr = arith.addf %ay, %c_magic : f32
            %anf = arith.subf %ayr, %c_magic : f32
            %ani = arith.fptosi %anf : f32 to i32
            %anl = arith.mulf %anf, %c_ln2 : f32
            %af = arith.subf %dal, %anl : f32
            %at = arith.mulf %af, %c_1_5040 : f32
            %at_1 = arith.addf %at, %c_1_720 : f32
            %at_2 = arith.mulf %at_1, %af : f32
            %at_3 = arith.addf %at_2, %c_1_120 : f32
            %at_4 = arith.mulf %at_3, %af : f32
            %at_5 = arith.addf %at_4, %c_1_24 : f32
            %at_6 = arith.mulf %at_5, %af : f32
            %at_7 = arith.addf %at_6, %c_1_6 : f32
            %at_8 = arith.mulf %at_7, %af : f32
            %at_9 = arith.addf %at_8, %c_half : f32
            %at_10 = arith.mulf %at_9, %af : f32
            %at_11 = arith.addf %at_10, %one_f : f32
            %ar = arith.mulf %at_11, %af : f32
            %ar_1 = arith.addf %ar, %one_f : f32
            %asmall = arith.cmpi slt, %ani, %c_m126 : i32
            %aei = arith.addi %ani, %c_127 : i32
            %ash = arith.shli %aei, %c_23 : i32
            %asb = arith.select %asmall, %zero_i, %ash : i32
            %asf = arith.bitcast %asb : i32 to f32
            %eL = arith.mulf %ar_1, %asf : f32
            %tl = arith.addi %sc, %l : i64
            %tlh = arith.muli %tl, %h : i64
            %tlh_1 = arith.addi %tlh, %hh : i64
            %tlg = arith.muli %tl, %g : i64
            %tlg_1 = arith.addi %tlg, %grp : i64
            %cbase = arith.muli %tlg_1, %n : i64
            %xbase = arith.muli %tlh_1, %p : i64
            %lq = arith.muli %l, %q : i64
            %cbl = arith.addi %cbbase, %lq : i64
            scf.for %pp_1 = %zero to %p step %one : i64 {
              // history: eL * sum_n C[l,n] * stbuf[pp,n]
              %h0 = arith.constant 0.0 : f32
              %yh = scf.for %nn = %zero to %n step %one iter_args(%ai =  %h0) -> f32 : i64 {
                %ci = arith.addi %cbase, %nn : i64
                %cp = llvm.getelementptr %cmat[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %cv = llvm.load %cp : !llvm.ptr -> f32
                %pn_i = arith.muli %pp_1, %n : i64
                %si = arith.addi %pn_i, %nn : i64
                %stp = llvm.getelementptr %stbuf[%si] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %stv = llvm.load %stp : !llvm.ptr -> f32
                %pr = arith.mulf %cv, %stv : f32
                %acc2 = arith.addf %ai, %pr : f32
                scf.yield %acc2 : f32
              }
              %yh2 = arith.mulf %eL, %yh : f32
              // intra: sum_{s<=l} cb[l,s] * exp(dA[l]-dA[s]) * d[s] * x[s,p]
              %lp1 = arith.addi %l, %one : i64
              %i0 = arith.constant 0.0 : f32
              %yi = scf.for %ss = %zero to %lp1 step %one iter_args(%ai_1 =  %i0) -> f32 : i64 {
                %oi = arith.addi %cbl, %ss : i64
                %op = llvm.getelementptr %cbbuf[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %cbv = llvm.load %op : !llvm.ptr -> f32
                %dsi = arith.addi %dbase, %ss : i64
                %dsp = llvm.getelementptr %dabuf[%dsi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %das = llvm.load %dsp : !llvm.ptr -> f32
                %dd = arith.subf %dal, %das : f32
                // exp(dd)
                %by = arith.mulf %dd, %c_log2e : f32
                %byr = arith.addf %by, %c_magic : f32
                %bnf = arith.subf %byr, %c_magic : f32
                %bni = arith.fptosi %bnf : f32 to i32
                %bnl = arith.mulf %bnf, %c_ln2 : f32
                %bf = arith.subf %dd, %bnl : f32
                %bt = arith.mulf %bf, %c_1_5040 : f32
                %bt_1 = arith.addf %bt, %c_1_720 : f32
                %bt_2 = arith.mulf %bt_1, %bf : f32
                %bt_3 = arith.addf %bt_2, %c_1_120 : f32
                %bt_4 = arith.mulf %bt_3, %bf : f32
                %bt_5 = arith.addf %bt_4, %c_1_24 : f32
                %bt_6 = arith.mulf %bt_5, %bf : f32
                %bt_7 = arith.addf %bt_6, %c_1_6 : f32
                %bt_8 = arith.mulf %bt_7, %bf : f32
                %bt_9 = arith.addf %bt_8, %c_half : f32
                %bt_10 = arith.mulf %bt_9, %bf : f32
                %bt_11 = arith.addf %bt_10, %one_f : f32
                %br = arith.mulf %bt_11, %bf : f32
                %br_1 = arith.addf %br, %one_f : f32
                %bsmall = arith.cmpi slt, %bni, %c_m126 : i32
                %bei = arith.addi %bni, %c_127 : i32
                %bsh = arith.shli %bei, %c_23 : i32
                %bsb = arith.select %bsmall, %zero_i, %bsh : i32
                %bsf = arith.bitcast %bsb : i32 to f32
                %be = arith.mulf %br_1, %bsf : f32
                %ddp = llvm.getelementptr %dbuf[%dsi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %dsv = llvm.load %ddp : !llvm.ptr -> f32
                %ts = arith.addi %sc, %ss : i64
                %tsh = arith.muli %ts, %h : i64
                %tsh_1 = arith.addi %tsh, %hh : i64
                %xsb_1 = arith.muli %tsh_1, %p : i64
                %xsi = arith.addi %xsb_1, %pp_1 : i64
                %xsp = llvm.getelementptr %x[%xsi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %xsv = llvm.load %xsp : !llvm.ptr -> f32
                %pr = arith.mulf %cbv, %be : f32
                %pr_1 = arith.mulf %pr, %dsv : f32
                %pr_2 = arith.mulf %pr_1, %xsv : f32
                %acc2 = arith.addf %ai_1, %pr_2 : f32
                scf.yield %acc2 : f32
              }
              %yv = arith.addf %yh2, %yi : f32
              %yi2 = arith.addi %xbase, %pp_1 : i64
              %yp = llvm.getelementptr %out[%yi2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %yv, %yp : f32, !llvm.ptr
            }
          }
          // stbuf = nwbuf (state entering the next chunk)
          scf.for %i_1 = %zero to %pn step %one : i64 {
            %nwp = llvm.getelementptr %nwbuf[%i_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %nwv = llvm.load %nwp : !llvm.ptr -> f32
            %sp = llvm.getelementptr %stbuf[%i_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %nwv, %sp : f32, !llvm.ptr
          }
        }
        // final_states[b,h,p,n] = stbuf[p,n]
        scf.for %i_1 = %zero to %pn step %one : i64 {
          %sp = llvm.getelementptr %stbuf[%i_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %stv = llvm.load %sp : !llvm.ptr -> f32
          %fi = arith.addi %fbase, %i_1 : i64
          %fp = llvm.getelementptr %out[%fi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %stv, %fp : f32, !llvm.ptr
        }
      }
    }
    return %ok : i32
  }
}
