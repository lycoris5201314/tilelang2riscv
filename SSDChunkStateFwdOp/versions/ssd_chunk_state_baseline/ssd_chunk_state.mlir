// Baseline (direct translation) of TileOps SSDChunkStateFwdOp on the ame_current target.
// Scalar FP32 reference loop. For each (batch, chunk, head) the per-position weight
// w[l] = exp(min(dA_cumsum[b,h,c,Q-1] - dA_cumsum[b,h,c,l], 0)) * dt[b,h,c,l] is formed
// once (scalar exp: range reduction to |f| <= ln2/2 + 7th-order Taylor series, the
// kernel cannot call libm), then
//   states[b,c,h,p,n] = sum_l x[b,cQ+l,h,p] * Bmat[b,cQ+l,g,n] * w[l],  g = h // (H//G).
// Output layout is (B, NC, H, P, N). No AME matrix state is used; the ABI is fixed by
// the driver: ame_ssd_chunk_state(x, bmat, dt, da, out, b, s, h, p, g, n, q) -> i32.
module {
  func.func @ame_ssd_chunk_state(%x: !llvm.ptr, %bmat: !llvm.ptr, %dt: !llvm.ptr, %da: !llvm.ptr, %out: !llvm.ptr, %b: i64, %s: i64, %h: i64, %p: i64, %g: i64, %n: i64, %q: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %ok = arith.constant 0 : i32
    %zero_f = arith.constant 0.0 : f32
    %c_log2e = arith.constant 1.4426950408889634 : f32
    // 1.5*2^23: (y + magic) - magic rounds y to the nearest integer for |y| < 2^22 at both
    // signs (the sum stays in [2^23, 2^24) where f32 spacing is 1; with 2^23 a negative y
    // lands below 2^23, spacing 0.5, and nf becomes a half-integer).
    %c_magic = arith.constant 12582912.0 : f32
    %c_ln2 = arith.constant 0.6931471805599453 : f32
    %c_1_5040 = arith.constant 0.0001984126984126984 : f32
    %c_1_720 = arith.constant 0.001388888888888889 : f32
    %c_1_120 = arith.constant 0.008333333333333333 : f32
    %c_1_24 = arith.constant 0.041666666666666664 : f32
    %c_1_6 = arith.constant 0.16666666666666666 : f32
    %c_half = arith.constant 0.5 : f32
    %c_one_f = arith.constant 1.0 : f32
    %zero_i = arith.constant 0 : i32
    %c_127 = arith.constant 127 : i32
    %c_23 = arith.constant 23 : i32
    %c_m126 = arith.constant -126 : i32
    %nc = arith.divsi %s, %q : i64
    %hpg = arith.divsi %h, %g : i64
    %qm1 = arith.subi %q, %one : i64
    %hp = arith.muli %h, %p : i64
    %gn = arith.muli %g, %n : i64
    %wbuf = llvm.alloca %q x f32 : (i64) -> !llvm.ptr
    scf.for %bi = %zero to %b step %one : i64 {
      scf.for %c = %zero to %nc step %one : i64 {
        scf.for %hh = %zero to %h step %one : i64 {
          // dt/dA_cumsum base for (b, h, c): ((bi*h + hh)*nc + c)*q
          %bh = arith.muli %bi, %h : i64
          %bh_h = arith.addi %bh, %hh : i64
          %bh_nc = arith.muli %bh_h, %nc : i64
          %bh_c = arith.addi %bh_nc, %c : i64
          %dtbase = arith.muli %bh_c, %q : i64
          %dAend_i = arith.addi %dtbase, %qm1 : i64
          %dAend_p = llvm.getelementptr %da[%dAend_i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %dAend = llvm.load %dAend_p : !llvm.ptr -> f32
          // w[l] = exp(min(dAend - dA_cumsum[l], 0)) * dt[l]
          scf.for %l = %zero to %q step %one : i64 {
            %dli = arith.addi %dtbase, %l : i64
            %dlp = llvm.getelementptr %da[%dli] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %dl = llvm.load %dlp : !llvm.ptr -> f32
            %d0 = arith.subf %dAend, %dl : f32
            %d = arith.minnumf %d0, %zero_f : f32
            %y = arith.mulf %d, %c_log2e : f32
            %yr = arith.addf %y, %c_magic : f32
            %nf = arith.subf %yr, %c_magic : f32
            %ni = arith.fptosi %nf : f32 to i32
            %nln = arith.mulf %nf, %c_ln2 : f32
            %f = arith.subf %d, %nln : f32
            %e7 = arith.mulf %f, %c_1_5040 : f32
            %e6 = arith.addf %e7, %c_1_720 : f32
            %e6m = arith.mulf %e6, %f : f32
            %e5 = arith.addf %e6m, %c_1_120 : f32
            %e5m = arith.mulf %e5, %f : f32
            %e4 = arith.addf %e5m, %c_1_24 : f32
            %e4m = arith.mulf %e4, %f : f32
            %e3 = arith.addf %e4m, %c_1_6 : f32
            %e3m = arith.mulf %e3, %f : f32
            %e2 = arith.addf %e3m, %c_half : f32
            %e2m = arith.mulf %e2, %f : f32
            %e1 = arith.addf %e2m, %c_one_f : f32
            %e1m = arith.mulf %e1, %f : f32
            %r = arith.addf %e1m, %c_one_f : f32
            %small = arith.cmpi slt, %ni, %c_m126 : i32
            %ei = arith.addi %ni, %c_127 : i32
            %sh = arith.shli %ei, %c_23 : i32
            %sbits = arith.select %small, %zero_i, %sh : i32
            %sf = arith.bitcast %sbits : i32 to f32
            %ev = arith.mulf %r, %sf : f32
            %dtp = llvm.getelementptr %dt[%dli] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %dtv = llvm.load %dtp : !llvm.ptr -> f32
            %wv = arith.mulf %ev, %dtv : f32
            %wp = llvm.getelementptr %wbuf[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %wv, %wp : f32, !llvm.ptr
          }
          %grp = arith.divsi %hh, %hpg : i64
          // sequence-row base (b, c): bi*s + c*q ; x row l at (row + l)*h + hh, Bmat row l at (row + l)*g + grp
          %bs = arith.muli %bi, %s : i64
          %cq = arith.muli %c, %q : i64
          %srow = arith.addi %bs, %cq : i64
          %xrow0 = arith.muli %srow, %h : i64
          %xrow = arith.addi %xrow0, %hh : i64
          %xbase = arith.muli %xrow, %p : i64
          %brow0 = arith.muli %srow, %g : i64
          %brow = arith.addi %brow0, %grp : i64
          %bbase = arith.muli %brow, %n : i64
          // output base ((bi*nc + c)*h + hh)*p*n  (states[b,c,h,p,n], P rows of N)
          %bnc = arith.muli %bi, %nc : i64
          %bnc_c = arith.addi %bnc, %c : i64
          %orow0 = arith.muli %bnc_c, %h : i64
          %orow = arith.addi %orow0, %hh : i64
          %opn = arith.muli %orow, %p : i64
          %obase = arith.muli %opn, %n : i64
          scf.for %pp = %zero to %p step %one : i64 {
            %xp0 = arith.addi %xbase, %pp : i64
            scf.for %nn = %zero to %n step %one : i64 {
              %bn0 = arith.addi %bbase, %nn : i64
              %acc = scf.for %l = %zero to %q step %one iter_args(%a = %zero_f) -> f32 : i64 {
                %lx = arith.muli %l, %hp : i64
                %xi = arith.addi %xp0, %lx : i64
                %xp = llvm.getelementptr %x[%xi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %xv = llvm.load %xp : !llvm.ptr -> f32
                %lb = arith.muli %l, %gn : i64
                %bi2 = arith.addi %bn0, %lb : i64
                %bp = llvm.getelementptr %bmat[%bi2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bv = llvm.load %bp : !llvm.ptr -> f32
                %wp2 = llvm.getelementptr %wbuf[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %wv2 = llvm.load %wp2 : !llvm.ptr -> f32
                %prod = arith.mulf %xv, %bv : f32
                %prod2 = arith.mulf %prod, %wv2 : f32
                %sum = arith.addf %a, %prod2 : f32
                scf.yield %sum : f32
              }
              %on = arith.muli %pp, %n : i64
              %oi0 = arith.addi %obase, %on : i64
              %oi = arith.addi %oi0, %nn : i64
              %op = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %acc, %op : f32, !llvm.ptr
            }
          }
        }
      }
    }
    return %ok : i32
  }
}
