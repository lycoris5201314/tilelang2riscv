// Baseline (direct translation) of TileOps SSDChunkScanFwdOp on the ame_current target.
// Scalar FP32 reference loop mirroring testing/mamba2_reference.py:98-157:
//   out[b,cQ+l,h,p] = exp(dA[b,h,c,l]) * sum_n C[b,cQ+l,g(h),n] * ps[b,c,h,p,n]
//                   + sum_{s<=l} cb[b,c,g(h),l,s] * exp(dA[b,h,c,l] - dA[b,h,c,s]) * dt[b,h,c,s] * x[b,cQ+s,h,p]
// exp() is the scalar f32 Taylor recipe (x < -90 -> 0). No AME matrix state; ABI fixed by the driver.
module {
  func.func private @exp_f32(%x: f32) -> f32 {
    %log2e = arith.constant 1.4426950408889634 : f32
    %two_pow_23_5 = arith.constant 12582912.0 : f32
    %ln2 = arith.constant 0.6931471805599453 : f32
    %c2 = arith.constant 0.5 : f32
    %c3 = arith.constant 0.16666667163372040 : f32
    %c4 = arith.constant 0.04166666790843010 : f32
    %c5 = arith.constant 0.00833333109323978 : f32
    %c6 = arith.constant 0.001388883811848116 : f32
    %c7 = arith.constant 0.000198409589531630 : f32
    %c8 = arith.constant 0.00002480158730158730 : f32
    %zero_f = arith.constant 0.0 : f32
    %one_f = arith.constant 1.0 : f32
    %neg90 = arith.constant -90.0 : f32
    %zero_i = arith.constant 0 : i32
    %sh23 = arith.constant 23 : i32
    %c127 = arith.constant 127 : i32
    %nm126 = arith.constant -126 : i32
    %y = arith.mulf %x, %log2e : f32
    %nf0 = arith.addf %y, %two_pow_23_5 : f32
    %nf = arith.subf %nf0, %two_pow_23_5 : f32
    %ni = arith.fptosi %nf : f32 to i32
    %nf_f = arith.sitofp %ni : i32 to f32
    %nf_ln2 = arith.mulf %nf_f, %ln2 : f32
    %f = arith.subf %x, %nf_ln2 : f32
    // r = 1 + f*(1 + f*(1/2 + f*(1/6 + f*(1/24 + f*(1/120 + f*(1/720 + f*(1/5040 + f/40320)))))))
    %t8 = arith.mulf %f, %c8 : f32
    %r8 = arith.addf %t8, %c7 : f32
    %t7 = arith.mulf %f, %r8 : f32
    %r7 = arith.addf %t7, %c6 : f32
    %t6 = arith.mulf %f, %r7 : f32
    %r6 = arith.addf %t6, %c5 : f32
    %t5 = arith.mulf %f, %r6 : f32
    %r5 = arith.addf %t5, %c4 : f32
    %t4 = arith.mulf %f, %r5 : f32
    %r4 = arith.addf %t4, %c3 : f32
    %t3 = arith.mulf %f, %r4 : f32
    %r3 = arith.addf %t3, %c2 : f32
    %t2 = arith.mulf %f, %r3 : f32
    %r2 = arith.addf %t2, %one_f : f32
    %t1 = arith.mulf %f, %r2 : f32
    %r = arith.addf %t1, %one_f : f32
    %shift = arith.addi %ni, %c127 : i32
    %shift2 = arith.shli %shift, %sh23 : i32
    %sb = arith.bitcast %shift2 : i32 to f32
    %res = arith.mulf %r, %sb : f32
    %too_small = arith.cmpi slt, %ni, %nm126 : i32
    %under = arith.cmpf olt, %x, %neg90 : f32
    %is_zero = arith.ori %too_small, %under : i1
    %res2 = arith.select %is_zero, %zero_f, %res : f32
    return %res2 : f32
  }
  func.func @ame_ssd_chunk_scan(%x: !llvm.ptr, %cb: !llvm.ptr, %da: !llvm.ptr, %c: !llvm.ptr, %ps: !llvm.ptr, %dt: !llvm.ptr, %out: !llvm.ptr, %b: i64, %s: i64, %h: i64, %p: i64, %g: i64, %n: i64, %q: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %zero_f = arith.constant 0.0 : f32
    %ok = arith.constant 0 : i32
    %nc = arith.divsi %s, %q : i64
    %hpg = arith.divsi %h, %g : i64
    scf.for %bi = %zero to %b step %one : i64 {
      scf.for %ci = %zero to %nc step %one : i64 {
        scf.for %hi = %zero to %h step %one : i64 {
          %gi = arith.divsi %hi, %hpg : i64
          %pbc = arith.muli %bi, %nc : i64
          %pbc1 = arith.addi %pbc, %ci : i64
          %pbc2 = arith.muli %pbc1, %h : i64
          %pbh = arith.addi %pbc2, %hi : i64
          %ps_base = arith.muli %pbh, %p : i64
          %ps_base2 = arith.muli %ps_base, %n : i64
          %dbh = arith.muli %bi, %h : i64
          %dbh1 = arith.addi %dbh, %hi : i64
          %dbc = arith.muli %dbh1, %nc : i64
          %dbc1 = arith.addi %dbc, %ci : i64
          %da_base = arith.muli %dbc1, %q : i64
          %cbc = arith.muli %bi, %nc : i64
          %cbc1 = arith.addi %cbc, %ci : i64
          %cbc2 = arith.muli %cbc1, %g : i64
          %cbg = arith.addi %cbc2, %gi : i64
          %qq = arith.muli %q, %q : i64
          %cb_base = arith.muli %cbg, %qq : i64
          %bs = arith.muli %bi, %s : i64
          scf.for %l = %zero to %q step %one : i64 {
            %dal_i = arith.addi %da_base, %l : i64
            %dal_p = llvm.getelementptr %da[%dal_i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %dal = llvm.load %dal_p : !llvm.ptr -> f32
            %exp_l = func.call @exp_f32(%dal) : (f32) -> f32
            scf.for %pi = %zero to %p step %one : i64 {
              %acc = scf.for %ni = %zero to %n step %one iter_args(%a = %zero_f) -> f32 : i64 {
                %cl = arith.muli %ci, %q : i64
                %cl1 = arith.addi %cl, %l : i64
                %xs = arith.addi %bs, %cl1 : i64
                %xg = arith.muli %xs, %g : i64
                %xg1 = arith.addi %xg, %gi : i64
                %cn = arith.muli %xg1, %n : i64
                %c_i = arith.addi %cn, %ni : i64
                %c_p = llvm.getelementptr %c[%c_i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %cv = llvm.load %c_p : !llvm.ptr -> f32
                %psr = arith.muli %pi, %n : i64
                %ps_i = arith.addi %ps_base2, %psr : i64
                %ps_i2 = arith.addi %ps_i, %ni : i64
                %ps_p = llvm.getelementptr %ps[%ps_i2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv = llvm.load %ps_p : !llvm.ptr -> f32
                %prod = arith.mulf %cv, %pv : f32
                %sum = arith.addf %a, %prod : f32
                scf.yield %sum : f32
              }
              %yoff = arith.mulf %acc, %exp_l : f32
              %l1 = arith.addi %l, %one : i64
              %ydiag = scf.for %si = %zero to %l1 step %one iter_args(%a2 = %zero_f) -> f32 : i64 {
                %lq = arith.muli %l, %q : i64
                %cb_i = arith.addi %cb_base, %lq : i64
                %cb_i2 = arith.addi %cb_i, %si : i64
                %cb_p = llvm.getelementptr %cb[%cb_i2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %cbv = llvm.load %cb_p : !llvm.ptr -> f32
                %das_i = arith.addi %da_base, %si : i64
                %das_p = llvm.getelementptr %da[%das_i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %das = llvm.load %das_p : !llvm.ptr -> f32
                %dd = arith.subf %dal, %das : f32
                %ex = func.call @exp_f32(%dd) : (f32) -> f32
                %dt_i = arith.addi %da_base, %si : i64
                %dt_p = llvm.getelementptr %dt[%dt_i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %dtv = llvm.load %dt_p : !llvm.ptr -> f32
                %w = arith.mulf %cbv, %ex : f32
                %w2 = arith.mulf %w, %dtv : f32
                %cl2 = arith.muli %ci, %q : i64
                %cl3 = arith.addi %cl2, %si : i64
                %xs2 = arith.addi %bs, %cl3 : i64
                %xh = arith.muli %xs2, %h : i64
                %xh1 = arith.addi %xh, %hi : i64
                %xp_i = arith.muli %xh1, %p : i64
                %xp_i2 = arith.addi %xp_i, %pi : i64
                %x_p = llvm.getelementptr %x[%xp_i2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %xv = llvm.load %x_p : !llvm.ptr -> f32
                %t = arith.mulf %w2, %xv : f32
                %sum2 = arith.addf %a2, %t : f32
                scf.yield %sum2 : f32
              }
              %ov = arith.addf %yoff, %ydiag : f32
              %cl4 = arith.muli %ci, %q : i64
              %cl5 = arith.addi %cl4, %l : i64
              %xs3 = arith.addi %bs, %cl5 : i64
              %xh2 = arith.muli %xs3, %h : i64
              %xh3 = arith.addi %xh2, %hi : i64
              %op_i = arith.muli %xh3, %p : i64
              %op_i2 = arith.addi %op_i, %pi : i64
              %o_p = llvm.getelementptr %out[%op_i2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %ov, %o_p : f32, !llvm.ptr
            }
          }
        }
      }
    }
    return %ok : i32
  }
}
