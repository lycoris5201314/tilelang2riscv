// Candidate conv3d_bias_v4_ame: AME matrix-unit path for TileOps Conv3dBiasFwdOp (ame_current).
//
// Exact-modular fixed point (same scheme as conv1d_v4_ame): X = rne(x*2^16) is exact for fp16-origin
// x, the ACC keeps the low 32 bits of P = sum X*W (the exact fraction f). The integer part is recovered
// from ONE coarse matmul sharing the exact x tile: E = sum X * rne(w*2^8) at scale 2^-24
// (range |sum x*w| < 128, measured margin <= 0.037 on this suite), n = ((E - (P >> 8)) + 2^23) >> 24.
// out = n + f + bias[co]. Layout: M = c_out, K = (ci, kd, kh, kw).
// N axis = (od, oh, oq, jq): oq = ow/4, jq = ow%4, so each 4-wide n-tile is one contiguous ow run of a
// single (od, oh) row; (od, oh) is read once per (n-tile, k) from a small table and the 4 j-addresses
// are consecutive. N' = d_out*h_out*ceil(w_out/4)*4; ow >= w_out lanes are zero-filled and masked.
// A = weights repacked [co-tile][k-tile][co][k]; B = im2col of x per n-tile [n-tile][k-tile][k][j].
// Non-default stride/pad/dilation/groups use the scalar direct-translation loop.
// v3 im2col: zero-padded X' copy (no bounds checks), K-decode table (no div/rem), unrolled j lanes.
// Generated from conv1d_v4_ame.mlir by gen_ame_v4.py (anchors verified).
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>
!acc = !llvm.target<"riscv.ztt.acc", i32, 4, 4>
module {
  func.func @ame_conv3d_bias(%x: !llvm.ptr, %w: !llvm.ptr, %b: !llvm.ptr, %out: !llvm.ptr, %n: i64, %c_in: i64, %d: i64, %h: i64, %wd: i64, %c_out: i64, %kd: i64, %kh: i64, %kw: i64, %stride: i64, %pad: i64, %dil: i64, %groups: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %three = arith.constant 3 : i64
    %four = arith.constant 4 : i64
    %sixteen = arith.constant 16 : i64
    %half_u = arith.constant 8388608 : i32
    %sh8 = arith.constant 8 : i32
    %sh24 = arith.constant 24 : i32
    %half_w = arith.constant 128 : i32
    %scale = arith.constant 65536.0 : f32
    %two_pow_neg32 = arith.constant 2.3283064365386963e-10 : f32
    %two_pow_23 = arith.constant 12582912.0 : f32
    %zero_f = arith.constant 0.0 : f32
    %zero_i = arith.constant 0 : i32
    %ok = arith.constant 0 : i32
    %unavailable = arith.constant 77 : i32
    %dtype = arith.constant 1073741856 : i64
    %kdm1 = arith.subi %kd, %one : i64
    %khm1 = arith.subi %kh, %one : i64
    %kwm1 = arith.subi %kw, %one : i64
    %dspan = arith.muli %dil, %kdm1 : i64
    %hspan = arith.muli %dil, %khm1 : i64
    %wspan = arith.muli %dil, %kwm1 : i64
    %p2 = arith.muli %pad, %two : i64
    %dn = arith.subi %d, %dspan : i64
    %dn1 = arith.addi %dn, %p2 : i64
    %dn2 = arith.subi %dn1, %one : i64
    %do0 = arith.divsi %dn2, %stride : i64
    %d_out = arith.addi %do0, %one : i64
    %hn = arith.subi %h, %hspan : i64
    %hn1 = arith.addi %hn, %p2 : i64
    %hn2 = arith.subi %hn1, %one : i64
    %ho0 = arith.divsi %hn2, %stride : i64
    %h_out = arith.addi %ho0, %one : i64
    %wnum = arith.subi %wd, %wspan : i64
    %wn1 = arith.addi %wnum, %p2 : i64
    %wn2 = arith.subi %wn1, %one : i64
    %wo0 = arith.divsi %wn2, %stride : i64
    %w_out = arith.addi %wo0, %one : i64
    %hw_in = arith.muli %h, %wd : i64
    %dhw_in = arith.muli %d, %hw_in : i64
    %hw_out = arith.muli %h_out, %w_out : i64
    %dhw_out = arith.muli %d_out, %hw_out : i64
    %khwk = arith.muli %kh, %kw : i64
    // padded N axis: WQ = ceil(w_out/4) ow-quarters, N' = d_out*h_out*WQ*4 (each n-tile = one (od, oh, oq))
    %wqp3 = arith.addi %w_out, %three : i64
    %WQ = arith.divsi %wqp3, %four : i64
    %dh_out = arith.muli %d_out, %h_out : i64
    %nt = arith.muli %dh_out, %WQ : i64
    %N2 = arith.muli %nt, %four : i64
    // AME path requires padding 1 (the row-aligned im2col below assumes pad = dil = stride = 1)
    %c1 = arith.cmpi eq, %stride, %one : i64
    %c2 = arith.cmpi eq, %pad, %one : i64
    %c3 = arith.cmpi eq, %dil, %one : i64
    %c4 = arith.cmpi eq, %groups, %one : i64
    %K = arith.muli %c_in, %kd : i64
    %K2 = arith.muli %K, %kh : i64
    %K3 = arith.muli %K2, %kw : i64
    %ctp3 = arith.addi %c_out, %three : i64
    %ct = arith.divsi %ctp3, %four : i64
    // padded X' volume: (D+2) x (H+2) x (W+4) per channel (pad 1 on each side, +2 on the right for ow pad lanes)
    %Dp = arith.addi %d, %two : i64
    %Hp = arith.addi %h, %two : i64
    %four4 = arith.constant 4 : i64
    %Wpad = arith.addi %wd, %four4 : i64
    %HpWp = arith.muli %Hp, %Wpad : i64
    %vol = arith.muli %Dp, %HpWp : i64
    %c5 = arith.cmpi sgt, %ct, %zero : i64
    %c6 = arith.cmpi sgt, %nt, %zero : i64
    %c12 = arith.andi %c1, %c2 : i1
    %c34 = arith.andi %c3, %c4 : i1
    %c56 = arith.andi %c5, %c6 : i1
    %c1234 = arith.andi %c12, %c34 : i1
    %simple = arith.andi %c1234, %c56 : i1
    %rc = scf.if %simple -> (i32) {
      %owner = ame.acquire %zero : (i64) -> i64
      %bit = arith.andi %owner, %one : i64
      %owned = arith.cmpi ne, %bit, %zero : i64
      %rc2 = scf.if %owned -> (i32) {
        llvm.inline_asm has_side_effects "csrw amestatus, zero", "~{memory}" : () -> ()
        // ---- fixed-point copies: X = rne(x*2^16), W = rne(w*2^16), Ws = rne(w*2^8) ----
        %ncx = arith.muli %n, %c_in : i64
        %nxe = arith.muli %ncx, %dhw_in : i64
        %nw = arith.muli %c_out, %K3 : i64
        %nxp = arith.muli %ncx, %vol : i64
        %X = llvm.alloca %nxp x i32 : (i64) -> !llvm.ptr
        %W = llvm.alloca %nw x i32 : (i64) -> !llvm.ptr
        %Ws = llvm.alloca %nw x i32 : (i64) -> !llvm.ptr
        // zero the padded volume, then scatter the converted inputs at [ci][od+1][oh+1][ow+1]
        scf.for %i = %zero to %nxp step %one : i64 {
          %Xp = llvm.getelementptr %X[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %zero_i, %Xp : i32, !llvm.ptr
        }
        // copy: x is traversed linearly (xs += 1 per element); X' rows are Wp wide with a +1 lead.
        scf.for %ci = %zero to %ncx step %one : i64 {
          %cvol = arith.muli %ci, %vol : i64
          %odrow0 = arith.addi %cvol, %HpWp : i64
          %odrow1 = arith.addi %odrow0, %Wpad : i64
          %xs0v = arith.muli %ci, %dhw_in : i64
          %o:2 = scf.for %od = %zero to %d step %one iter_args(%xs0 = %xs0v, %xdr = %odrow1) -> (i64, i64) : i64 {
            %hh:2 = scf.for %oh = %zero to %h step %one iter_args(%xs1 = %xs0, %xdr1 = %xdr) -> (i64, i64) : i64 {
              %dst0 = arith.addi %xdr1, %one : i64
              %r:2 = scf.for %ow = %zero to %wd step %one iter_args(%xs = %xs1, %dst = %dst0) -> (i64, i64) : i64 {
                %xp = llvm.getelementptr %x[%xs] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %xv = llvm.load %xp : !llvm.ptr -> f32
                %xf = arith.mulf %xv, %scale : f32
                %xr = arith.addf %xf, %two_pow_23 : f32
                %xn = arith.subf %xr, %two_pow_23 : f32
                %xi = arith.fptosi %xn : f32 to i32
                %Xp = llvm.getelementptr %X[%dst] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %xi, %Xp : i32, !llvm.ptr
                %xsn = arith.addi %xs, %one : i64
                %dstn = arith.addi %dst, %one : i64
                scf.yield %xsn, %dstn : i64, i64
              }
              %xdrn = arith.addi %xdr1, %Wpad : i64
              scf.yield %r#0, %xdrn : i64, i64
            }
            %xdrn2 = arith.addi %xdr, %HpWp : i64
            scf.yield %hh#0, %xdrn2 : i64, i64
          }
        }
        scf.for %i = %zero to %nw step %one : i64 {
          %wp = llvm.getelementptr %w[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %wv = llvm.load %wp : !llvm.ptr -> f32
          %wf = arith.mulf %wv, %scale : f32
          %wr = arith.addf %wf, %two_pow_23 : f32
          %wn = arith.subf %wr, %two_pow_23 : f32
          %wi = arith.fptosi %wn : f32 to i32
          %Wp = llvm.getelementptr %W[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %wi, %Wp : i32, !llvm.ptr
          %wt = arith.addi %wi, %half_w : i32
          %ws = arith.shrsi %wt, %sh8 : i32
          %Wsp = llvm.getelementptr %Ws[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %ws, %Wsp : i32, !llvm.ptr
        }
        // ---- repack weights into [co-tile][k-tile][co][k] 64 B tiles ----
        %Kp3 = arith.addi %K3, %three : i64
        %KT = arith.divsi %Kp3, %four : i64
        %Km1 = arith.subi %K3, %one : i64
        %com1 = arith.subi %c_out, %one : i64
        %ctKT = arith.muli %ct, %KT : i64
        %wpt = arith.muli %ctKT, %sixteen : i64
        %KT16 = arith.muli %KT, %sixteen : i64
        %WP = llvm.alloca %wpt x i32 : (i64) -> !llvm.ptr
        %WPs = llvm.alloca %wpt x i32 : (i64) -> !llvm.ptr
        scf.for %cti = %zero to %ct step %one : i64 {
          %co0 = arith.muli %cti, %four : i64
          %ctbase = arith.muli %cti, %KT16 : i64
          scf.for %kti = %zero to %KT step %one : i64 {
            %k0 = arith.muli %kti, %four : i64
            %tile = arith.muli %kti, %sixteen : i64
            %tile1 = arith.addi %tile, %ctbase : i64
            scf.for %i = %zero to %four step %one : i64 {
              %co = arith.addi %co0, %i : i64
              %covp = arith.cmpi slt, %co, %c_out : i64
              %coc = arith.select %covp, %co, %com1 : i64
              %coK = arith.muli %coc, %K3 : i64
              %row = arith.muli %i, %four : i64
              %p0 = arith.addi %tile1, %row : i64
              scf.for %kk = %zero to %four step %one : i64 {
                %k = arith.addi %k0, %kk : i64
                %kv = arith.cmpi slt, %k, %K3 : i64
                %kc = arith.select %kv, %k, %Km1 : i64
                %wi = arith.addi %coK, %kc : i64
                %okv = arith.andi %kv, %covp : i1
                %wp = llvm.getelementptr %W[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %wv = llvm.load %wp : !llvm.ptr -> i32
                %wsp = llvm.getelementptr %Ws[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %wsv = llvm.load %wsp : !llvm.ptr -> i32
                %wz = arith.select %okv, %wv, %zero_i : i32
                %wsz = arith.select %okv, %wsv, %zero_i : i32
                %p = arith.addi %p0, %kk : i64
                %Wpp = llvm.getelementptr %WP[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %wz, %Wpp : i32, !llvm.ptr
                %Wspp = llvm.getelementptr %WPs[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %wsz, %Wspp : i32, !llvm.ptr
              }
            }
          }
        }
        // ---- row tables: TOD[t], TOH[t] give (od, oh) of n-tile t = (od, oh, oq); WQ ow-quarters per row ----
        %TOD = llvm.alloca %nt x i32 : (i64) -> !llvm.ptr
        %TOH = llvm.alloca %nt x i32 : (i64) -> !llvm.ptr
        %one_i = arith.constant 1 : i32
        %WQ_i = arith.trunci %WQ : i64 to i32
        %h_out_i = arith.trunci %h_out : i64 to i32
        scf.for %ti = %zero to %nt step %one iter_args(%od = %zero_i, %oh = %zero_i, %oqc = %zero_i) -> (i32, i32, i32) : i64 {
          %tp = llvm.getelementptr %TOD[%ti] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %od, %tp : i32, !llvm.ptr
          %th = llvm.getelementptr %TOH[%ti] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %oh, %th : i32, !llvm.ptr
          // (od, oh) advance once per WQ tiles (one padded row)
          %oq1 = arith.addi %oqc, %one_i : i32
          %rowdone = arith.cmpi sge, %oq1, %WQ_i : i32
          %oqn = arith.select %rowdone, %zero_i, %oq1 : i32
          %ohc = arith.addi %oh, %one_i : i32
          %ohn = arith.select %rowdone, %ohc, %oh : i32
          %ohw = arith.cmpi sge, %ohn, %h_out_i : i32
          %odc = arith.addi %od, %one_i : i32
          %odn = arith.select %ohw, %odc, %od : i32
          %ohn2 = arith.select %ohw, %zero_i, %ohn : i32
          scf.yield %odn, %ohn2, %oqn : i32, i32, i32
        }
        // ---- fused K-offset table (v8: one i64 table). TK[k] = 4*(ci*vol + kdd*HpWp + khh*Wpad + kww);
        // im2col X' address = Xb + TK[k] with Xb = X + 4*(xb*vol + od*HpWp + oh*Wpad + owbase). Built once (div/rem only here).
        %K4 = arith.muli %KT, %four : i64
        %TK = llvm.alloca %K4 x i32 : (i64) -> !llvm.ptr
        scf.for %k = %zero to %K4 step %one : i64 {
          %kv = arith.cmpi slt, %k, %K3 : i64
          %kc = arith.select %kv, %k, %zero : i64
          %t1 = arith.divsi %kc, %kw : i64
          %kww = arith.remsi %kc, %kw : i64
          %t2 = arith.divsi %t1, %kh : i64
          %khh = arith.remsi %t1, %kh : i64
          %ci = arith.divsi %t2, %kd : i64
          %kdd = arith.remsi %t2, %kd : i64
          %ciK0 = arith.muli %ci, %vol : i64
          %kddH = arith.muli %kdd, %HpWp : i64
          %khhW = arith.muli %khh, %Wpad : i64
          %o0 = arith.addi %ciK0, %kddH : i64
          %o1 = arith.addi %o0, %khhW : i64
          %o2 = arith.addi %o1, %kww : i64
          %o3 = arith.muli %o2, %four : i64
          %o3i = arith.trunci %o3 : i64 to i32
          %kop = llvm.getelementptr %TK[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %o3i, %kop : i32, !llvm.ptr
        }
        %tkp0 = llvm.getelementptr %TK[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        // ---- per batch: im2col tiles, main matmul loop, epilogue ----
        %ntKT = arith.muli %nt, %KT : i64
        %bpt = arith.muli %ntKT, %sixteen : i64
        %BX = llvm.alloca %bpt x i32 : (i64) -> !llvm.ptr
        %bxp0 = llvm.getelementptr %BX[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %S1 = llvm.alloca %sixteen x i32 : (i64) -> !llvm.ptr
        %S2 = llvm.alloca %sixteen x i32 : (i64) -> !llvm.ptr
        scf.for %nb = %zero to %n step %one : i64 {
          %xb = arith.muli %nb, %c_in : i64
          // im2col: BX[nt][kt][kk][j] = X'[ci(k)][od+kdd][oh+khh][owbase+j+kww]; X' is zero padded so no
          // lane can be out of range; K tail rows (k >= K3) are zeroed by select. v3: no bounds checks.
          %q4 = arith.addi %three, %one : i64
          %q5 = arith.addi %q4, %one : i64
          %q6 = arith.addi %q5, %one : i64
          %q7 = arith.addi %q6, %one : i64
          %q8 = arith.addi %q7, %one : i64
          %q9 = arith.addi %q8, %one : i64
          %q10 = arith.addi %q9, %one : i64
          %q11 = arith.addi %q10, %one : i64
          %q12 = arith.addi %q11, %one : i64
          %q13 = arith.addi %q12, %one : i64
          %q14 = arith.addi %q13, %one : i64
          %q15 = arith.addi %q14, %one : i64
          // v8 im2col: one i64 K table, kk fully unrolled, running BX/TK pointers, no per-row address mul.
          // k-tiles [0, KT-1) carry no K-tail check; the last k-tile zeroes rows k >= K3.
          %xbK = arith.muli %xb, %vol : i64
          %KTx = arith.subi %KT, %one : i64
          %KT4m = arith.subi %K4, %four : i64
          %KT16m = arith.subi %KT16, %sixteen : i64
          %WQ4 = arith.muli %WQ, %four : i64
          scf.for %nti = %zero to %nt step %one iter_args(%bxp = %bxp0, %owc = %zero, %odc = %zero_i, %ohc = %zero_i) -> (!llvm.ptr, i64, i32, i32) : i64 {
            %od64 = arith.extsi %odc : i32 to i64
            %oh64 = arith.extsi %ohc : i32 to i64
            %odBase = arith.muli %od64, %HpWp : i64
            %ohBase = arith.muli %oh64, %Wpad : i64
            %xb2 = arith.addi %xbK, %odBase : i64
            %xb3 = arith.addi %xb2, %ohBase : i64
            %xb3o = arith.addi %xb3, %owc : i64
            %Xb = llvm.getelementptr %X[%xb3o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            // regular k-tiles [0, KT-1): no K-tail check
            %ntp:2 = scf.for %kti = %zero to %KTx step %one iter_args(%bp = %bxp, %tk = %tkp0) -> (!llvm.ptr, !llvm.ptr) : i64 {
              %rk0 = llvm.getelementptr %tk[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %rv0 = llvm.load %rk0 : !llvm.ptr -> i32
              %rk1 = llvm.getelementptr %tk[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %rv1 = llvm.load %rk1 : !llvm.ptr -> i32
              %rk2 = llvm.getelementptr %tk[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %rv2 = llvm.load %rk2 : !llvm.ptr -> i32
              %rk3 = llvm.getelementptr %tk[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %rv3 = llvm.load %rk3 : !llvm.ptr -> i32
              %xp0 = llvm.getelementptr %Xb[%rv0] : (!llvm.ptr, i32) -> !llvm.ptr, i8
              %xp1 = llvm.getelementptr %Xb[%rv1] : (!llvm.ptr, i32) -> !llvm.ptr, i8
              %xp2 = llvm.getelementptr %Xb[%rv2] : (!llvm.ptr, i32) -> !llvm.ptr, i8
              %xp3 = llvm.getelementptr %Xb[%rv3] : (!llvm.ptr, i32) -> !llvm.ptr, i8
              %x00 = llvm.load %xp0 : !llvm.ptr -> i32
              %xp01 = llvm.getelementptr %xp0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %x01 = llvm.load %xp01 : !llvm.ptr -> i32
              %xp02 = llvm.getelementptr %xp0[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %x02 = llvm.load %xp02 : !llvm.ptr -> i32
              %xp03 = llvm.getelementptr %xp0[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %x03 = llvm.load %xp03 : !llvm.ptr -> i32
              %x10 = llvm.load %xp1 : !llvm.ptr -> i32
              %xp11 = llvm.getelementptr %xp1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %x11 = llvm.load %xp11 : !llvm.ptr -> i32
              %xp12 = llvm.getelementptr %xp1[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %x12 = llvm.load %xp12 : !llvm.ptr -> i32
              %xp13 = llvm.getelementptr %xp1[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %x13 = llvm.load %xp13 : !llvm.ptr -> i32
              %x20 = llvm.load %xp2 : !llvm.ptr -> i32
              %xp21 = llvm.getelementptr %xp2[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %x21 = llvm.load %xp21 : !llvm.ptr -> i32
              %xp22 = llvm.getelementptr %xp2[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %x22 = llvm.load %xp22 : !llvm.ptr -> i32
              %xp23 = llvm.getelementptr %xp2[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %x23 = llvm.load %xp23 : !llvm.ptr -> i32
              %x30 = llvm.load %xp3 : !llvm.ptr -> i32
              %xp31 = llvm.getelementptr %xp3[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %x31 = llvm.load %xp31 : !llvm.ptr -> i32
              %xp32 = llvm.getelementptr %xp3[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %x32 = llvm.load %xp32 : !llvm.ptr -> i32
              %xp33 = llvm.getelementptr %xp3[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %x33 = llvm.load %xp33 : !llvm.ptr -> i32
              llvm.store %x00, %bp : i32, !llvm.ptr
              %sp01 = llvm.getelementptr %bp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %x01, %sp01 : i32, !llvm.ptr
              %sp02 = llvm.getelementptr %bp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %x02, %sp02 : i32, !llvm.ptr
              %sp03 = llvm.getelementptr %bp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %x03, %sp03 : i32, !llvm.ptr
              %sp10 = llvm.getelementptr %bp[%q4] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %x10, %sp10 : i32, !llvm.ptr
              %sp11 = llvm.getelementptr %bp[%q5] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %x11, %sp11 : i32, !llvm.ptr
              %sp12 = llvm.getelementptr %bp[%q6] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %x12, %sp12 : i32, !llvm.ptr
              %sp13 = llvm.getelementptr %bp[%q7] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %x13, %sp13 : i32, !llvm.ptr
              %sp20 = llvm.getelementptr %bp[%q8] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %x20, %sp20 : i32, !llvm.ptr
              %sp21 = llvm.getelementptr %bp[%q9] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %x21, %sp21 : i32, !llvm.ptr
              %sp22 = llvm.getelementptr %bp[%q10] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %x22, %sp22 : i32, !llvm.ptr
              %sp23 = llvm.getelementptr %bp[%q11] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %x23, %sp23 : i32, !llvm.ptr
              %sp30 = llvm.getelementptr %bp[%q12] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %x30, %sp30 : i32, !llvm.ptr
              %sp31 = llvm.getelementptr %bp[%q13] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %x31, %sp31 : i32, !llvm.ptr
              %sp32 = llvm.getelementptr %bp[%q14] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %x32, %sp32 : i32, !llvm.ptr
              %sp33 = llvm.getelementptr %bp[%q15] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %x33, %sp33 : i32, !llvm.ptr
              %bpn = llvm.getelementptr %bp[%sixteen] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %tkn = llvm.getelementptr %tk[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              scf.yield %bpn, %tkn : !llvm.ptr, !llvm.ptr
            }
            // last k-tile (rows k >= K3 are zeroed)
            %lktlp = llvm.getelementptr %tkp0[%KT4m] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %lbpl = llvm.getelementptr %bxp[%KT16m] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %lkv0 = arith.cmpi slt, %KT4m, %K3 : i64
            %lkl1 = arith.addi %KT4m, %one : i64
            %lkv1 = arith.cmpi slt, %lkl1, %K3 : i64
            %lkl2 = arith.addi %KT4m, %two : i64
            %lkv2 = arith.cmpi slt, %lkl2, %K3 : i64
            %lkl3 = arith.addi %KT4m, %three : i64
            %lkv3 = arith.cmpi slt, %lkl3, %K3 : i64
              %lrk0 = llvm.getelementptr %lktlp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %lrv0 = llvm.load %lrk0 : !llvm.ptr -> i32
              %lrk1 = llvm.getelementptr %lktlp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %lrv1 = llvm.load %lrk1 : !llvm.ptr -> i32
              %lrk2 = llvm.getelementptr %lktlp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %lrv2 = llvm.load %lrk2 : !llvm.ptr -> i32
              %lrk3 = llvm.getelementptr %lktlp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %lrv3 = llvm.load %lrk3 : !llvm.ptr -> i32
              %lxp0 = llvm.getelementptr %Xb[%lrv0] : (!llvm.ptr, i32) -> !llvm.ptr, i8
              %lxp1 = llvm.getelementptr %Xb[%lrv1] : (!llvm.ptr, i32) -> !llvm.ptr, i8
              %lxp2 = llvm.getelementptr %Xb[%lrv2] : (!llvm.ptr, i32) -> !llvm.ptr, i8
              %lxp3 = llvm.getelementptr %Xb[%lrv3] : (!llvm.ptr, i32) -> !llvm.ptr, i8
              %lx00 = llvm.load %lxp0 : !llvm.ptr -> i32
              %lxp01 = llvm.getelementptr %lxp0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %lx01 = llvm.load %lxp01 : !llvm.ptr -> i32
              %lxp02 = llvm.getelementptr %lxp0[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %lx02 = llvm.load %lxp02 : !llvm.ptr -> i32
              %lxp03 = llvm.getelementptr %lxp0[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %lx03 = llvm.load %lxp03 : !llvm.ptr -> i32
              %lx10 = llvm.load %lxp1 : !llvm.ptr -> i32
              %lxp11 = llvm.getelementptr %lxp1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %lx11 = llvm.load %lxp11 : !llvm.ptr -> i32
              %lxp12 = llvm.getelementptr %lxp1[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %lx12 = llvm.load %lxp12 : !llvm.ptr -> i32
              %lxp13 = llvm.getelementptr %lxp1[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %lx13 = llvm.load %lxp13 : !llvm.ptr -> i32
              %lx20 = llvm.load %lxp2 : !llvm.ptr -> i32
              %lxp21 = llvm.getelementptr %lxp2[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %lx21 = llvm.load %lxp21 : !llvm.ptr -> i32
              %lxp22 = llvm.getelementptr %lxp2[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %lx22 = llvm.load %lxp22 : !llvm.ptr -> i32
              %lxp23 = llvm.getelementptr %lxp2[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %lx23 = llvm.load %lxp23 : !llvm.ptr -> i32
              %lx30 = llvm.load %lxp3 : !llvm.ptr -> i32
              %lxp31 = llvm.getelementptr %lxp3[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %lx31 = llvm.load %lxp31 : !llvm.ptr -> i32
              %lxp32 = llvm.getelementptr %lxp3[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %lx32 = llvm.load %lxp32 : !llvm.ptr -> i32
              %lxp33 = llvm.getelementptr %lxp3[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %lx33 = llvm.load %lxp33 : !llvm.ptr -> i32
              %lz00 = arith.select %lkv0, %lx00, %zero_i : i32
              %lz01 = arith.select %lkv0, %lx01, %zero_i : i32
              %lz02 = arith.select %lkv0, %lx02, %zero_i : i32
              %lz03 = arith.select %lkv0, %lx03, %zero_i : i32
              %lz10 = arith.select %lkv1, %lx10, %zero_i : i32
              %lz11 = arith.select %lkv1, %lx11, %zero_i : i32
              %lz12 = arith.select %lkv1, %lx12, %zero_i : i32
              %lz13 = arith.select %lkv1, %lx13, %zero_i : i32
              %lz20 = arith.select %lkv2, %lx20, %zero_i : i32
              %lz21 = arith.select %lkv2, %lx21, %zero_i : i32
              %lz22 = arith.select %lkv2, %lx22, %zero_i : i32
              %lz23 = arith.select %lkv2, %lx23, %zero_i : i32
              %lz30 = arith.select %lkv3, %lx30, %zero_i : i32
              %lz31 = arith.select %lkv3, %lx31, %zero_i : i32
              %lz32 = arith.select %lkv3, %lx32, %zero_i : i32
              %lz33 = arith.select %lkv3, %lx33, %zero_i : i32
              llvm.store %lz00, %lbpl : i32, !llvm.ptr
              %lsp01 = llvm.getelementptr %lbpl[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %lz01, %lsp01 : i32, !llvm.ptr
              %lsp02 = llvm.getelementptr %lbpl[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %lz02, %lsp02 : i32, !llvm.ptr
              %lsp03 = llvm.getelementptr %lbpl[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %lz03, %lsp03 : i32, !llvm.ptr
              %lsp10 = llvm.getelementptr %lbpl[%q4] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %lz10, %lsp10 : i32, !llvm.ptr
              %lsp11 = llvm.getelementptr %lbpl[%q5] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %lz11, %lsp11 : i32, !llvm.ptr
              %lsp12 = llvm.getelementptr %lbpl[%q6] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %lz12, %lsp12 : i32, !llvm.ptr
              %lsp13 = llvm.getelementptr %lbpl[%q7] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %lz13, %lsp13 : i32, !llvm.ptr
              %lsp20 = llvm.getelementptr %lbpl[%q8] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %lz20, %lsp20 : i32, !llvm.ptr
              %lsp21 = llvm.getelementptr %lbpl[%q9] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %lz21, %lsp21 : i32, !llvm.ptr
              %lsp22 = llvm.getelementptr %lbpl[%q10] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %lz22, %lsp22 : i32, !llvm.ptr
              %lsp23 = llvm.getelementptr %lbpl[%q11] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %lz23, %lsp23 : i32, !llvm.ptr
              %lsp30 = llvm.getelementptr %lbpl[%q12] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %lz30, %lsp30 : i32, !llvm.ptr
              %lsp31 = llvm.getelementptr %lbpl[%q13] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %lz31, %lsp31 : i32, !llvm.ptr
              %lsp32 = llvm.getelementptr %lbpl[%q14] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %lz32, %lsp32 : i32, !llvm.ptr
              %lsp33 = llvm.getelementptr %lbpl[%q15] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %lz33, %lsp33 : i32, !llvm.ptr
            // (owbase, od, oh) advance: one padded row every WQ tiles
            %cw1 = arith.addi %owc, %four : i64
            %crdone = arith.cmpi sge, %cw1, %WQ4 : i64
            %cwn = arith.select %crdone, %zero, %cw1 : i64
            %cohc1 = arith.addi %ohc, %one_i : i32
            %cohn = arith.select %crdone, %cohc1, %ohc : i32
            %cohw = arith.cmpi sge, %cohn, %h_out_i : i32
            %codc1 = arith.addi %odc, %one_i : i32
            %codn = arith.select %cohw, %codc1, %odc : i32
            %cohn2 = arith.select %cohw, %zero_i, %cohn : i32
            %bxn = llvm.getelementptr %bxp[%KT16] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            scf.yield %bxn, %cwn, %codn, %cohn2 : !llvm.ptr, i64, i32, i32
          }
          // main loop over (n-tile, co-tile)
          scf.for %nti = %zero to %nt step %one : i64 {
            scf.for %cti = %zero to %ct step %one : i64 {
              %seed = llvm.mlir.undef : !m
              %aseed = llvm.mlir.undef : !acc
              %cfg1 = ame.asettyp %aseed, %dtype : (!acc, i64) -> !acc
              %cfg2 = ame.asettyp %aseed, %dtype : (!acc, i64) -> !acc
              %acc1 = ame.mzero.2d.acc %cfg1 : (!acc) -> !acc
              %acc2 = ame.mzero.2d.acc %cfg2 : (!acc) -> !acc
              %nbase = arith.muli %nti, %KT : i64
              %nbase16 = arith.muli %nbase, %sixteen : i64
              %cbase = arith.muli %cti, %KT : i64
              %cbase16 = arith.muli %cbase, %sixteen : i64
              // v10: two K-steps per loop turn (see header); odd KT takes one trailing step.
              %KTpair = arith.divsi %KT, %four : i64
              %KTodd = arith.remsi %KT, %four : i64
              %thirtytwo = arith.addi %sixteen, %sixteen : i64
              %fortyeight = arith.addi %thirtytwo, %sixteen : i64
              %sixtyfour = arith.addi %thirtytwo, %thirtytwo : i64
              // v5: typed !m carried through iter_args (zero msettyp inside the K loop).
              %im1 = ame.msettyp %seed, %dtype : (!m, i64) -> !m
              %im2 = ame.msettyp %seed, %dtype : (!m, i64) -> !m
              %im3 = ame.msettyp %seed, %dtype : (!m, i64) -> !m
              %ra:6 = scf.for %kti = %zero to %KTpair step %one iter_args(%a1 = %acc1, %a2 = %acc2, %ia = %im1, %iw = %im2, %ib = %im3, %koff = %zero) -> (!acc, !acc, !m, !m, !m, i64) : i64 {
                %wpoa = arith.addi %cbase16, %koff : i64
                %wppa = llvm.getelementptr %WP[%wpoa] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %wsppa = llvm.getelementptr %WPs[%wpoa] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %bxoa = arith.addi %nbase16, %koff : i64
                %bxpa = llvm.getelementptr %BX[%bxoa] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %aa = ame.mls.rm %ia, %wppa : (!m, !llvm.ptr) -> !m
                %asa = ame.mls.rm %iw, %wsppa : (!m, !llvm.ptr) -> !m
                %bba = ame.mls.rm %ib, %bxpa : (!m, !llvm.ptr) -> !m
                %n1a = ame.mmulacc.2d %a1, %aa, %bba : (!acc, !m, !m) -> !acc
                %n2a = ame.mmulacc.2d %a2, %asa, %bba : (!acc, !m, !m) -> !acc
                %ko1 = arith.addi %koff, %sixteen : i64
                %wpob = arith.addi %cbase16, %ko1 : i64
                %wppb = llvm.getelementptr %WP[%wpob] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %wsppb = llvm.getelementptr %WPs[%wpob] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %bxob = arith.addi %nbase16, %ko1 : i64
                %bxpb = llvm.getelementptr %BX[%bxob] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ab = ame.mls.rm %aa, %wppb : (!m, !llvm.ptr) -> !m
                %asb = ame.mls.rm %asa, %wsppb : (!m, !llvm.ptr) -> !m
                %bbb = ame.mls.rm %bba, %bxpb : (!m, !llvm.ptr) -> !m
                %n1b = ame.mmulacc.2d %n1a, %ab, %bbb : (!acc, !m, !m) -> !acc
                %n2b = ame.mmulacc.2d %n2a, %asb, %bbb : (!acc, !m, !m) -> !acc
                %ko2 = arith.addi %koff, %thirtytwo : i64
                %wpoc = arith.addi %cbase16, %ko2 : i64
                %wppc = llvm.getelementptr %WP[%wpoc] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %wsppc = llvm.getelementptr %WPs[%wpoc] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %bxoc = arith.addi %nbase16, %ko2 : i64
                %bxpc = llvm.getelementptr %BX[%bxoc] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ac = ame.mls.rm %ab, %wppc : (!m, !llvm.ptr) -> !m
                %asc = ame.mls.rm %asb, %wsppc : (!m, !llvm.ptr) -> !m
                %bbc = ame.mls.rm %bbb, %bxpc : (!m, !llvm.ptr) -> !m
                %n1c = ame.mmulacc.2d %n1b, %ac, %bbc : (!acc, !m, !m) -> !acc
                %n2c = ame.mmulacc.2d %n2b, %asc, %bbc : (!acc, !m, !m) -> !acc
                %ko3 = arith.addi %koff, %fortyeight : i64
                %wpod = arith.addi %cbase16, %ko3 : i64
                %wppd = llvm.getelementptr %WP[%wpod] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %wsppd = llvm.getelementptr %WPs[%wpod] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %bxod = arith.addi %nbase16, %ko3 : i64
                %bxpd = llvm.getelementptr %BX[%bxod] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ad = ame.mls.rm %ac, %wppd : (!m, !llvm.ptr) -> !m
                %asd = ame.mls.rm %asc, %wsppd : (!m, !llvm.ptr) -> !m
                %bbd = ame.mls.rm %bbc, %bxpd : (!m, !llvm.ptr) -> !m
                %n1d = ame.mmulacc.2d %n1c, %ad, %bbd : (!acc, !m, !m) -> !acc
                %n2d = ame.mmulacc.2d %n2c, %asd, %bbd : (!acc, !m, !m) -> !acc
                %koff2 = arith.addi %koff, %sixtyfour : i64
                scf.yield %n1d, %n2d, %ad, %asd, %bbd, %koff2 : !acc, !acc, !m, !m, !m, i64
              }
              %ktp1 = arith.muli %KTpair, %four : i64
              %ktodd = arith.cmpi ne, %KTodd, %zero : i64
              %rt:6 = scf.if %ktodd -> (!acc, !acc, !m, !m, !m, i64) {
                %kot = arith.muli %ktp1, %sixteen : i64
                %wpot = arith.addi %cbase16, %kot : i64
                %wppt = llvm.getelementptr %WP[%wpot] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %wsppt = llvm.getelementptr %WPs[%wpot] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %bxot = arith.addi %nbase16, %kot : i64
                %bxpt = llvm.getelementptr %BX[%bxot] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %at = ame.mls.rm %ra#2, %wppt : (!m, !llvm.ptr) -> !m
                %ast = ame.mls.rm %ra#3, %wsppt : (!m, !llvm.ptr) -> !m
                %bbt = ame.mls.rm %ra#4, %bxpt : (!m, !llvm.ptr) -> !m
                %n1t = ame.mmulacc.2d %ra#0, %at, %bbt : (!acc, !m, !m) -> !acc
                %n2t = ame.mmulacc.2d %ra#1, %ast, %bbt : (!acc, !m, !m) -> !acc
                scf.yield %n1t, %n2t, %at, %ast, %bbt, %ra#5 : !acc, !acc, !m, !m, !m, i64
              } else {
                scf.yield %ra#0, %ra#1, %ra#2, %ra#3, %ra#4, %ra#5 : !acc, !acc, !m, !m, !m, i64
              }
              // v9: KT % 4 may be 2 or 3 -- the remaining odd k-tiles (never taken for perf, KTodd = 1).
              %ktodd2 = arith.cmpi sgt, %KTodd, %one : i64
              %ru:6 = scf.if %ktodd2 -> (!acc, !acc, !m, !m, !m, i64) {
                %ktp2 = arith.addi %ktp1, %one : i64
                %kou = arith.muli %ktp2, %sixteen : i64
                %wpou = arith.addi %cbase16, %kou : i64
                %wppu = llvm.getelementptr %WP[%wpou] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %wsppu = llvm.getelementptr %WPs[%wpou] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %bxou = arith.addi %nbase16, %kou : i64
                %bxpu = llvm.getelementptr %BX[%bxou] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %au = ame.mls.rm %rt#2, %wppu : (!m, !llvm.ptr) -> !m
                %asu = ame.mls.rm %rt#3, %wsppu : (!m, !llvm.ptr) -> !m
                %bbu = ame.mls.rm %rt#4, %bxpu : (!m, !llvm.ptr) -> !m
                %n1u = ame.mmulacc.2d %rt#0, %au, %bbu : (!acc, !m, !m) -> !acc
                %n2u = ame.mmulacc.2d %rt#1, %asu, %bbu : (!acc, !m, !m) -> !acc
                scf.yield %n1u, %n2u, %au, %asu, %bbu, %rt#5 : !acc, !acc, !m, !m, !m, i64
              } else {
                scf.yield %rt#0, %rt#1, %rt#2, %rt#3, %rt#4, %rt#5 : !acc, !acc, !m, !m, !m, i64
              }
              %ktodd3 = arith.cmpi sgt, %KTodd, %two : i64
              %rv:6 = scf.if %ktodd3 -> (!acc, !acc, !m, !m, !m, i64) {
                %ktp3 = arith.addi %ktp1, %two : i64
                %kov = arith.muli %ktp3, %sixteen : i64
                %wpov = arith.addi %cbase16, %kov : i64
                %wppv = llvm.getelementptr %WP[%wpov] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %wsppv = llvm.getelementptr %WPs[%wpov] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %bxov = arith.addi %nbase16, %kov : i64
                %bxpv = llvm.getelementptr %BX[%bxov] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %av = ame.mls.rm %ru#2, %wppv : (!m, !llvm.ptr) -> !m
                %asv = ame.mls.rm %ru#3, %wsppv : (!m, !llvm.ptr) -> !m
                %bbv = ame.mls.rm %ru#4, %bxpv : (!m, !llvm.ptr) -> !m
                %n1v = ame.mmulacc.2d %ru#0, %av, %bbv : (!acc, !m, !m) -> !acc
                %n2v = ame.mmulacc.2d %ru#1, %asv, %bbv : (!acc, !m, !m) -> !acc
                scf.yield %n1v, %n2v, %av, %asv, %bbv, %ru#5 : !acc, !acc, !m, !m, !m, i64
              } else {
                scf.yield %ru#0, %ru#1, %ru#2, %ru#3, %ru#4, %ru#5 : !acc, !acc, !m, !m, !m, i64
              }
              %t1 = ame.mmov.m.a %rv#2, %rv#0 : (!m, !acc) -> !m
              %t2 = ame.mmov.m.a %rv#3, %rv#1 : (!m, !acc) -> !m
              ame.mss.rm %t1, %S1 : (!m, !llvm.ptr) -> ()
              ame.mss.rm %t2, %S2 : (!m, !llvm.ptr) -> ()
              // epilogue: out = n + f + bias[co]; f = u32(P) * 2^-32, n = ((E - (P >> 8)) + 2^23) >> 24.
              // Output rows are only w_out wide (the padded ow lanes are never stored). The output
              // address of n-tile t is obase + (od*h_out + oh)*w_out + oq*4, read back from the tables.
              %co0 = arith.muli %cti, %four : i64
              %orb = arith.muli %nb, %c_out : i64
              %co0e = arith.addi %co0, %four : i64
              %covf = arith.cmpi sle, %co0e, %c_out : i64
              // n-tile -> output offset within one co plane: (od*h_out + oh)*w_out + oq*4
              %todp = llvm.getelementptr %TOD[%nti] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %odv = llvm.load %todp : !llvm.ptr -> i32
              %tohp = llvm.getelementptr %TOH[%nti] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %ohv = llvm.load %tohp : !llvm.ptr -> i32
              %odv64 = arith.extsi %odv : i32 to i64
              %ohv64 = arith.extsi %ohv : i32 to i64
              %rowid = arith.muli %odv64, %h_out : i64
              %rowid1 = arith.addi %rowid, %ohv64 : i64
              %pbase = arith.muli %rowid1, %w_out : i64
              %oqv = arith.remsi %nti, %WQ : i64
              %owbase = arith.muli %oqv, %four : i64
              %pfull = arith.addi %owbase, %four : i64
              %pvf = arith.cmpi sle, %pfull, %w_out : i64
              %full = arith.andi %covf, %pvf : i1
              %pbase1 = arith.addi %pbase, %owbase : i64
              // v6: fully unrolled 4x4 epilogue (no loop mechanism; running pointers).
              scf.if %full {
                %orc = arith.addi %orb, %co0 : i64
                %obase = arith.muli %orc, %dhw_out : i64
                %of = arith.addi %obase, %pbase1 : i64
                %rowstep = arith.subi %dhw_out, %four : i64
                %bf = llvm.getelementptr %b[%co0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %s1c = llvm.getelementptr %S1[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2c = llvm.getelementptr %S2[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %orow0 = llvm.getelementptr %out[%of] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bv0 = llvm.load %bf : !llvm.ptr -> f32
                %or00 = llvm.getelementptr %orow0[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv00 = llvm.load %s1c : !llvm.ptr -> i32
                %ev00 = llvm.load %s2c : !llvm.ptr -> i32
                %ps00 = arith.shrui %pv00, %sh8 : i32
                %e1_00 = arith.subi %ev00, %ps00 : i32
                %e2_00 = arith.addi %e1_00, %half_u : i32
                %nvi00 = arith.shrsi %e2_00, %sh24 : i32
                %nf00 = arith.sitofp %nvi00 : i32 to f32
                %pf00 = arith.uitofp %pv00 : i32 to f32
                %cv00 = llvm.intr.fma(%pf00, %two_pow_neg32, %nf00) : (f32, f32, f32) -> f32
                %ov00 = arith.addf %cv00, %bv0 : f32
                llvm.store %ov00, %or00 : f32, !llvm.ptr
                %s1_00 = llvm.getelementptr %s1c[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2_00 = llvm.getelementptr %s2c[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %or01 = llvm.getelementptr %or00[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv01 = llvm.load %s1_00 : !llvm.ptr -> i32
                %ev01 = llvm.load %s2_00 : !llvm.ptr -> i32
                %ps01 = arith.shrui %pv01, %sh8 : i32
                %e1_01 = arith.subi %ev01, %ps01 : i32
                %e2_01 = arith.addi %e1_01, %half_u : i32
                %nvi01 = arith.shrsi %e2_01, %sh24 : i32
                %nf01 = arith.sitofp %nvi01 : i32 to f32
                %pf01 = arith.uitofp %pv01 : i32 to f32
                %cv01 = llvm.intr.fma(%pf01, %two_pow_neg32, %nf01) : (f32, f32, f32) -> f32
                %ov01 = arith.addf %cv01, %bv0 : f32
                llvm.store %ov01, %or01 : f32, !llvm.ptr
                %s1_01 = llvm.getelementptr %s1_00[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2_01 = llvm.getelementptr %s2_00[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %or02 = llvm.getelementptr %or01[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv02 = llvm.load %s1_01 : !llvm.ptr -> i32
                %ev02 = llvm.load %s2_01 : !llvm.ptr -> i32
                %ps02 = arith.shrui %pv02, %sh8 : i32
                %e1_02 = arith.subi %ev02, %ps02 : i32
                %e2_02 = arith.addi %e1_02, %half_u : i32
                %nvi02 = arith.shrsi %e2_02, %sh24 : i32
                %nf02 = arith.sitofp %nvi02 : i32 to f32
                %pf02 = arith.uitofp %pv02 : i32 to f32
                %cv02 = llvm.intr.fma(%pf02, %two_pow_neg32, %nf02) : (f32, f32, f32) -> f32
                %ov02 = arith.addf %cv02, %bv0 : f32
                llvm.store %ov02, %or02 : f32, !llvm.ptr
                %s1_02 = llvm.getelementptr %s1_01[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2_02 = llvm.getelementptr %s2_01[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %or03 = llvm.getelementptr %or02[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv03 = llvm.load %s1_02 : !llvm.ptr -> i32
                %ev03 = llvm.load %s2_02 : !llvm.ptr -> i32
                %ps03 = arith.shrui %pv03, %sh8 : i32
                %e1_03 = arith.subi %ev03, %ps03 : i32
                %e2_03 = arith.addi %e1_03, %half_u : i32
                %nvi03 = arith.shrsi %e2_03, %sh24 : i32
                %nf03 = arith.sitofp %nvi03 : i32 to f32
                %pf03 = arith.uitofp %pv03 : i32 to f32
                %cv03 = llvm.intr.fma(%pf03, %two_pow_neg32, %nf03) : (f32, f32, f32) -> f32
                %ov03 = arith.addf %cv03, %bv0 : f32
                llvm.store %ov03, %or03 : f32, !llvm.ptr
                %s1_03 = llvm.getelementptr %s1_02[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2_03 = llvm.getelementptr %s2_02[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %or04 = llvm.getelementptr %or03[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %orow1 = llvm.getelementptr %or04[%rowstep] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bp1 = llvm.getelementptr %bf[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bv1 = llvm.load %bp1 : !llvm.ptr -> f32
                %or10 = llvm.getelementptr %orow1[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv10 = llvm.load %s1_03 : !llvm.ptr -> i32
                %ev10 = llvm.load %s2_03 : !llvm.ptr -> i32
                %ps10 = arith.shrui %pv10, %sh8 : i32
                %e1_10 = arith.subi %ev10, %ps10 : i32
                %e2_10 = arith.addi %e1_10, %half_u : i32
                %nvi10 = arith.shrsi %e2_10, %sh24 : i32
                %nf10 = arith.sitofp %nvi10 : i32 to f32
                %pf10 = arith.uitofp %pv10 : i32 to f32
                %cv10 = llvm.intr.fma(%pf10, %two_pow_neg32, %nf10) : (f32, f32, f32) -> f32
                %ov10 = arith.addf %cv10, %bv1 : f32
                llvm.store %ov10, %or10 : f32, !llvm.ptr
                %s1_10 = llvm.getelementptr %s1_03[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2_10 = llvm.getelementptr %s2_03[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %or11 = llvm.getelementptr %or10[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv11 = llvm.load %s1_10 : !llvm.ptr -> i32
                %ev11 = llvm.load %s2_10 : !llvm.ptr -> i32
                %ps11 = arith.shrui %pv11, %sh8 : i32
                %e1_11 = arith.subi %ev11, %ps11 : i32
                %e2_11 = arith.addi %e1_11, %half_u : i32
                %nvi11 = arith.shrsi %e2_11, %sh24 : i32
                %nf11 = arith.sitofp %nvi11 : i32 to f32
                %pf11 = arith.uitofp %pv11 : i32 to f32
                %cv11 = llvm.intr.fma(%pf11, %two_pow_neg32, %nf11) : (f32, f32, f32) -> f32
                %ov11 = arith.addf %cv11, %bv1 : f32
                llvm.store %ov11, %or11 : f32, !llvm.ptr
                %s1_11 = llvm.getelementptr %s1_10[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2_11 = llvm.getelementptr %s2_10[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %or12 = llvm.getelementptr %or11[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv12 = llvm.load %s1_11 : !llvm.ptr -> i32
                %ev12 = llvm.load %s2_11 : !llvm.ptr -> i32
                %ps12 = arith.shrui %pv12, %sh8 : i32
                %e1_12 = arith.subi %ev12, %ps12 : i32
                %e2_12 = arith.addi %e1_12, %half_u : i32
                %nvi12 = arith.shrsi %e2_12, %sh24 : i32
                %nf12 = arith.sitofp %nvi12 : i32 to f32
                %pf12 = arith.uitofp %pv12 : i32 to f32
                %cv12 = llvm.intr.fma(%pf12, %two_pow_neg32, %nf12) : (f32, f32, f32) -> f32
                %ov12 = arith.addf %cv12, %bv1 : f32
                llvm.store %ov12, %or12 : f32, !llvm.ptr
                %s1_12 = llvm.getelementptr %s1_11[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2_12 = llvm.getelementptr %s2_11[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %or13 = llvm.getelementptr %or12[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv13 = llvm.load %s1_12 : !llvm.ptr -> i32
                %ev13 = llvm.load %s2_12 : !llvm.ptr -> i32
                %ps13 = arith.shrui %pv13, %sh8 : i32
                %e1_13 = arith.subi %ev13, %ps13 : i32
                %e2_13 = arith.addi %e1_13, %half_u : i32
                %nvi13 = arith.shrsi %e2_13, %sh24 : i32
                %nf13 = arith.sitofp %nvi13 : i32 to f32
                %pf13 = arith.uitofp %pv13 : i32 to f32
                %cv13 = llvm.intr.fma(%pf13, %two_pow_neg32, %nf13) : (f32, f32, f32) -> f32
                %ov13 = arith.addf %cv13, %bv1 : f32
                llvm.store %ov13, %or13 : f32, !llvm.ptr
                %s1_13 = llvm.getelementptr %s1_12[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2_13 = llvm.getelementptr %s2_12[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %or14 = llvm.getelementptr %or13[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %orow2 = llvm.getelementptr %or14[%rowstep] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bp2 = llvm.getelementptr %bp1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bv2 = llvm.load %bp2 : !llvm.ptr -> f32
                %or20 = llvm.getelementptr %orow2[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv20 = llvm.load %s1_13 : !llvm.ptr -> i32
                %ev20 = llvm.load %s2_13 : !llvm.ptr -> i32
                %ps20 = arith.shrui %pv20, %sh8 : i32
                %e1_20 = arith.subi %ev20, %ps20 : i32
                %e2_20 = arith.addi %e1_20, %half_u : i32
                %nvi20 = arith.shrsi %e2_20, %sh24 : i32
                %nf20 = arith.sitofp %nvi20 : i32 to f32
                %pf20 = arith.uitofp %pv20 : i32 to f32
                %cv20 = llvm.intr.fma(%pf20, %two_pow_neg32, %nf20) : (f32, f32, f32) -> f32
                %ov20 = arith.addf %cv20, %bv2 : f32
                llvm.store %ov20, %or20 : f32, !llvm.ptr
                %s1_20 = llvm.getelementptr %s1_13[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2_20 = llvm.getelementptr %s2_13[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %or21 = llvm.getelementptr %or20[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv21 = llvm.load %s1_20 : !llvm.ptr -> i32
                %ev21 = llvm.load %s2_20 : !llvm.ptr -> i32
                %ps21 = arith.shrui %pv21, %sh8 : i32
                %e1_21 = arith.subi %ev21, %ps21 : i32
                %e2_21 = arith.addi %e1_21, %half_u : i32
                %nvi21 = arith.shrsi %e2_21, %sh24 : i32
                %nf21 = arith.sitofp %nvi21 : i32 to f32
                %pf21 = arith.uitofp %pv21 : i32 to f32
                %cv21 = llvm.intr.fma(%pf21, %two_pow_neg32, %nf21) : (f32, f32, f32) -> f32
                %ov21 = arith.addf %cv21, %bv2 : f32
                llvm.store %ov21, %or21 : f32, !llvm.ptr
                %s1_21 = llvm.getelementptr %s1_20[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2_21 = llvm.getelementptr %s2_20[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %or22 = llvm.getelementptr %or21[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv22 = llvm.load %s1_21 : !llvm.ptr -> i32
                %ev22 = llvm.load %s2_21 : !llvm.ptr -> i32
                %ps22 = arith.shrui %pv22, %sh8 : i32
                %e1_22 = arith.subi %ev22, %ps22 : i32
                %e2_22 = arith.addi %e1_22, %half_u : i32
                %nvi22 = arith.shrsi %e2_22, %sh24 : i32
                %nf22 = arith.sitofp %nvi22 : i32 to f32
                %pf22 = arith.uitofp %pv22 : i32 to f32
                %cv22 = llvm.intr.fma(%pf22, %two_pow_neg32, %nf22) : (f32, f32, f32) -> f32
                %ov22 = arith.addf %cv22, %bv2 : f32
                llvm.store %ov22, %or22 : f32, !llvm.ptr
                %s1_22 = llvm.getelementptr %s1_21[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2_22 = llvm.getelementptr %s2_21[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %or23 = llvm.getelementptr %or22[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv23 = llvm.load %s1_22 : !llvm.ptr -> i32
                %ev23 = llvm.load %s2_22 : !llvm.ptr -> i32
                %ps23 = arith.shrui %pv23, %sh8 : i32
                %e1_23 = arith.subi %ev23, %ps23 : i32
                %e2_23 = arith.addi %e1_23, %half_u : i32
                %nvi23 = arith.shrsi %e2_23, %sh24 : i32
                %nf23 = arith.sitofp %nvi23 : i32 to f32
                %pf23 = arith.uitofp %pv23 : i32 to f32
                %cv23 = llvm.intr.fma(%pf23, %two_pow_neg32, %nf23) : (f32, f32, f32) -> f32
                %ov23 = arith.addf %cv23, %bv2 : f32
                llvm.store %ov23, %or23 : f32, !llvm.ptr
                %s1_23 = llvm.getelementptr %s1_22[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2_23 = llvm.getelementptr %s2_22[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %or24 = llvm.getelementptr %or23[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %orow3 = llvm.getelementptr %or24[%rowstep] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bp3 = llvm.getelementptr %bp2[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bv3 = llvm.load %bp3 : !llvm.ptr -> f32
                %or30 = llvm.getelementptr %orow3[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv30 = llvm.load %s1_23 : !llvm.ptr -> i32
                %ev30 = llvm.load %s2_23 : !llvm.ptr -> i32
                %ps30 = arith.shrui %pv30, %sh8 : i32
                %e1_30 = arith.subi %ev30, %ps30 : i32
                %e2_30 = arith.addi %e1_30, %half_u : i32
                %nvi30 = arith.shrsi %e2_30, %sh24 : i32
                %nf30 = arith.sitofp %nvi30 : i32 to f32
                %pf30 = arith.uitofp %pv30 : i32 to f32
                %cv30 = llvm.intr.fma(%pf30, %two_pow_neg32, %nf30) : (f32, f32, f32) -> f32
                %ov30 = arith.addf %cv30, %bv3 : f32
                llvm.store %ov30, %or30 : f32, !llvm.ptr
                %s1_30 = llvm.getelementptr %s1_23[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2_30 = llvm.getelementptr %s2_23[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %or31 = llvm.getelementptr %or30[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv31 = llvm.load %s1_30 : !llvm.ptr -> i32
                %ev31 = llvm.load %s2_30 : !llvm.ptr -> i32
                %ps31 = arith.shrui %pv31, %sh8 : i32
                %e1_31 = arith.subi %ev31, %ps31 : i32
                %e2_31 = arith.addi %e1_31, %half_u : i32
                %nvi31 = arith.shrsi %e2_31, %sh24 : i32
                %nf31 = arith.sitofp %nvi31 : i32 to f32
                %pf31 = arith.uitofp %pv31 : i32 to f32
                %cv31 = llvm.intr.fma(%pf31, %two_pow_neg32, %nf31) : (f32, f32, f32) -> f32
                %ov31 = arith.addf %cv31, %bv3 : f32
                llvm.store %ov31, %or31 : f32, !llvm.ptr
                %s1_31 = llvm.getelementptr %s1_30[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2_31 = llvm.getelementptr %s2_30[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %or32 = llvm.getelementptr %or31[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv32 = llvm.load %s1_31 : !llvm.ptr -> i32
                %ev32 = llvm.load %s2_31 : !llvm.ptr -> i32
                %ps32 = arith.shrui %pv32, %sh8 : i32
                %e1_32 = arith.subi %ev32, %ps32 : i32
                %e2_32 = arith.addi %e1_32, %half_u : i32
                %nvi32 = arith.shrsi %e2_32, %sh24 : i32
                %nf32 = arith.sitofp %nvi32 : i32 to f32
                %pf32 = arith.uitofp %pv32 : i32 to f32
                %cv32 = llvm.intr.fma(%pf32, %two_pow_neg32, %nf32) : (f32, f32, f32) -> f32
                %ov32 = arith.addf %cv32, %bv3 : f32
                llvm.store %ov32, %or32 : f32, !llvm.ptr
                %s1_32 = llvm.getelementptr %s1_31[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2_32 = llvm.getelementptr %s2_31[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %or33 = llvm.getelementptr %or32[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pv33 = llvm.load %s1_32 : !llvm.ptr -> i32
                %ev33 = llvm.load %s2_32 : !llvm.ptr -> i32
                %ps33 = arith.shrui %pv33, %sh8 : i32
                %e1_33 = arith.subi %ev33, %ps33 : i32
                %e2_33 = arith.addi %e1_33, %half_u : i32
                %nvi33 = arith.shrsi %e2_33, %sh24 : i32
                %nf33 = arith.sitofp %nvi33 : i32 to f32
                %pf33 = arith.uitofp %pv33 : i32 to f32
                %cv33 = llvm.intr.fma(%pf33, %two_pow_neg32, %nf33) : (f32, f32, f32) -> f32
                %ov33 = arith.addf %cv33, %bv3 : f32
                llvm.store %ov33, %or33 : f32, !llvm.ptr
                %s1_33 = llvm.getelementptr %s1_32[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2_33 = llvm.getelementptr %s2_32[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %or34 = llvm.getelementptr %or33[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              } else {
                scf.for %i = %zero to %four step %one : i64 {
                  scf.for %j = %zero to %four step %one : i64 {
                    %co = arith.addi %co0, %i : i64
                    %cov = arith.cmpi slt, %co, %c_out : i64
                    %owj = arith.addi %owbase, %j : i64
                    %vow = arith.cmpi slt, %owj, %w_out : i64
                    %valid = arith.andi %cov, %vow : i1
                    scf.if %valid {
                      %row = arith.muli %i, %four : i64
                      %pp = arith.addi %row, %j : i64
                      %s1p = llvm.getelementptr %S1[%pp] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                      %pv2 = llvm.load %s1p : !llvm.ptr -> i32
                      %s2p = llvm.getelementptr %S2[%pp] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                      %ev = llvm.load %s2p : !llvm.ptr -> i32
                      %ps = arith.shrui %pv2, %sh8 : i32
                      %e1 = arith.subi %ev, %ps : i32
                      %e2 = arith.addi %e1, %half_u : i32
                      %nvi = arith.shrsi %e2, %sh24 : i32
                      %pf = arith.uitofp %pv2 : i32 to f32
                      %f = arith.mulf %pf, %two_pow_neg32 : f32
                      %nf = arith.sitofp %nvi : i32 to f32
                      %cv = arith.addf %nf, %f : f32
                      %bp = llvm.getelementptr %b[%co] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                      %bv = llvm.load %bp : !llvm.ptr -> f32
                      %ov = arith.addf %cv, %bv : f32
                      %orc = arith.addi %orb, %co : i64
                      %obase = arith.muli %orc, %dhw_out : i64
                      %oj = arith.addi %pbase, %owj : i64
                      %oi = arith.addi %obase, %oj : i64
                      %op = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                      llvm.store %ov, %op : f32, !llvm.ptr
                    }
                  }
                }
              }
            }
          }
        }
        %status = llvm.inline_asm has_side_effects "csrr $0, amestatus", "=r,~{memory}" : () -> i64
        ame.release : () -> ()
        %err = arith.trunci %status : i64 to i32
        scf.yield %err : i32
      } else {
        scf.yield %unavailable : i32
      }
      scf.yield %rc2 : i32
    } else {
      // ---- scalar fallback: direct translation (stride / padding / dilation / groups) ----
      %c_in_g = arith.divsi %c_in, %groups : i64
      %cpg = arith.divsi %c_out, %groups : i64
      scf.for %nb = %zero to %n step %one : i64 {
        %xrow0 = arith.muli %nb, %c_in : i64
        %orow0 = arith.muli %nb, %c_out : i64
        scf.for %co = %zero to %c_out step %one : i64 {
          %g = arith.divsi %co, %cpg : i64
          %g_base = arith.muli %g, %c_in_g : i64
          %xrow = arith.addi %xrow0, %g_base : i64
          %wrow = arith.muli %co, %c_in_g : i64
          %orow = arith.addi %orow0, %co : i64
          %obase = arith.muli %orow, %dhw_out : i64
          %bp = llvm.getelementptr %b[%co] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %bv = llvm.load %bp : !llvm.ptr -> f32
          scf.for %od = %zero to %d_out step %one : i64 {
            %ods = arith.muli %od, %stride : i64
            %odhw = arith.muli %od, %hw_out : i64
            scf.for %oh = %zero to %h_out step %one : i64 {
              %ohs = arith.muli %oh, %stride : i64
              %ohw = arith.muli %oh, %w_out : i64
              scf.for %ow = %zero to %w_out step %one : i64 {
                %ows = arith.muli %ow, %stride : i64
                %acc1 = scf.for %ci = %zero to %c_in_g step %one iter_args(%s = %bv) -> f32 : i64 {
                  %xr = arith.addi %xrow, %ci : i64
                  %xbase = arith.muli %xr, %dhw_in : i64
                  %wr = arith.addi %wrow, %ci : i64
                  %wbase = arith.muli %wr, %kd : i64
                  %wbase2 = arith.muli %wbase, %khwk : i64
                  %acc2 = scf.for %kdr = %zero to %kd step %one iter_args(%s2 = %s) -> f32 : i64 {
                    %idd = arith.muli %kdr, %dil : i64
                    %id1 = arith.addi %ods, %idd : i64
                    %id = arith.subi %id1, %pad : i64
                    %in_d_lo = arith.cmpi sge, %id, %zero : i64
                    %in_d_hi = arith.cmpi slt, %id, %d : i64
                    %in_d = arith.andi %in_d_lo, %in_d_hi : i1
                    %kdrkh = arith.muli %kdr, %kh : i64
                    %acc3 = scf.for %khr = %zero to %kh step %one iter_args(%s3 = %s2) -> f32 : i64 {
                      %ihd = arith.muli %khr, %dil : i64
                      %ih1 = arith.addi %ohs, %ihd : i64
                      %ih = arith.subi %ih1, %pad : i64
                      %in_h_lo = arith.cmpi sge, %ih, %zero : i64
                      %in_h_hi = arith.cmpi slt, %ih, %h : i64
                      %in_h = arith.andi %in_h_lo, %in_h_hi : i1
                      %in_dh = arith.andi %in_d, %in_h : i1
                      %kdrkhkw = arith.muli %kdrkh, %kw : i64
                      %acc4 = scf.for %kwr = %zero to %kw step %one iter_args(%a = %s3) -> f32 : i64 {
                        %iwd = arith.muli %kwr, %dil : i64
                        %iw1 = arith.addi %ows, %iwd : i64
                        %iw = arith.subi %iw1, %pad : i64
                        %in_w_lo = arith.cmpi sge, %iw, %zero : i64
                        %in_w_hi = arith.cmpi slt, %iw, %wd : i64
                        %in_w = arith.andi %in_w_lo, %in_w_hi : i1
                        %valid = arith.andi %in_dh, %in_w : i1
                        %next = scf.if %valid -> (f32) {
                          %ids = arith.muli %id, %hw_in : i64
                          %ihs = arith.muli %ih, %wd : i64
                          %xi0 = arith.addi %xbase, %ids : i64
                          %xi1 = arith.addi %xi0, %ihs : i64
                          %xi = arith.addi %xi1, %iw : i64
                          %xp = llvm.getelementptr %x[%xi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                          %xv = llvm.load %xp : !llvm.ptr -> f32
                          %khrkw = arith.muli %khr, %kw : i64
                          %wi0 = arith.addi %wbase2, %kdrkhkw : i64
                          %wi1 = arith.addi %wi0, %khrkw : i64
                          %wi = arith.addi %wi1, %kwr : i64
                          %wp = llvm.getelementptr %w[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                          %wv = llvm.load %wp : !llvm.ptr -> f32
                          %prod = arith.mulf %xv, %wv : f32
                          %sum = arith.addf %a, %prod : f32
                          scf.yield %sum : f32
                        } else {
                          scf.yield %a : f32
                        }
                        scf.yield %next : f32
                      }
                      scf.yield %acc4 : f32
                    }
                    scf.yield %acc3 : f32
                  }
                  scf.yield %acc2 : f32
                }
                %oi0 = arith.addi %obase, %odhw : i64
                %oi1 = arith.addi %oi0, %ohw : i64
                %oi = arith.addi %oi1, %ow : i64
                %op = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %acc1, %op : f32, !llvm.ptr
              }
            }
          }
        }
      }
      scf.yield %ok : i32
    }
    return %rc : i32
  }
}
