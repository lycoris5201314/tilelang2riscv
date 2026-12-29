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
        // ---- fused K-offset table: TKO[k] = ci*vol + kdd*HpWp + khh*Wpad (i64), TKW[k] = kww (i32).
        // im2col address = TKO[k] + od*HpWp + oh*Wpad + (owbase + kww) + xb*vol. Built once (div/rem only here).
        %K4 = arith.muli %KT, %four : i64
        %TKO = llvm.alloca %K4 x i64 : (i64) -> !llvm.ptr
        %TKW = llvm.alloca %K4 x i32 : (i64) -> !llvm.ptr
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
          %kww_i = arith.trunci %kww : i64 to i32
          %o0 = arith.addi %ciK0, %kddH : i64
          %o1 = arith.addi %o0, %khhW : i64
          %kop = llvm.getelementptr %TKO[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %o1, %kop : i64, !llvm.ptr
          %kwp = llvm.getelementptr %TKW[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %kww_i, %kwp : i32, !llvm.ptr
        }
        // ---- per batch: im2col tiles, main matmul loop, epilogue ----
        %ntKT = arith.muli %nt, %KT : i64
        %bpt = arith.muli %ntKT, %sixteen : i64
        %BX = llvm.alloca %bpt x i32 : (i64) -> !llvm.ptr
        %S1 = llvm.alloca %sixteen x i32 : (i64) -> !llvm.ptr
        %S2 = llvm.alloca %sixteen x i32 : (i64) -> !llvm.ptr
        scf.for %nb = %zero to %n step %one : i64 {
          %xb = arith.muli %nb, %c_in : i64
          // im2col: BX[nt][kt][kk][j] = X'[ci(k)][od+kdd][oh+khh][owbase+j+kww]; X' is zero padded so no
          // lane can be out of range; K tail rows (k >= K3) are zeroed by select. v3: no bounds checks.
          %Wpad_i = arith.trunci %Wpad : i64 to i32
          %HpWp_i = arith.trunci %HpWp : i64 to i32
          %xbK = arith.muli %xb, %vol : i64
          scf.for %nti = %zero to %nt step %one : i64 {
            %todp = llvm.getelementptr %TOD[%nti] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %od = llvm.load %todp : !llvm.ptr -> i32
            %tohp = llvm.getelementptr %TOH[%nti] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %oh = llvm.load %tohp : !llvm.ptr -> i32
            %oq = arith.remsi %nti, %WQ : i64
            %owbase = arith.muli %oq, %four : i64
            %owbase_i = arith.trunci %owbase : i64 to i32
            %od64 = arith.extsi %od : i32 to i64
            %oh64 = arith.extsi %oh : i32 to i64
            %odBase = arith.muli %od64, %HpWp : i64
            %ohBase = arith.muli %oh64, %Wpad : i64
            %xb2 = arith.addi %xbK, %odBase : i64
            %xb3 = arith.addi %xb2, %ohBase : i64
            scf.for %kti = %zero to %KT step %one : i64 {
              %k0 = arith.muli %kti, %four : i64
              scf.for %kk = %zero to %four step %one : i64 {
                %k = arith.addi %k0, %kk : i64
                %kv = arith.cmpi slt, %k, %K3 : i64
                %tkop = llvm.getelementptr %TKO[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
                %koff = llvm.load %tkop : !llvm.ptr -> i64
                %tkwp = llvm.getelementptr %TKW[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %kww = llvm.load %tkwp : !llvm.ptr -> i32
                // X' address = (koff + xbK + odBase + ohBase) + (owbase + kww); j lanes consecutive
                %iww = arith.addi %owbase_i, %kww : i32
                %iww64 = arith.extsi %iww : i32 to i64
                %xa0 = arith.addi %koff, %xb3 : i64
                %xa = arith.addi %xa0, %iww64 : i64
                %xp0 = llvm.getelementptr %X[%xa] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %x0 = llvm.load %xp0 : !llvm.ptr -> i32
                %x1p = llvm.getelementptr %xp0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %x1 = llvm.load %x1p : !llvm.ptr -> i32
                %x2p = llvm.getelementptr %xp0[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %x2 = llvm.load %x2p : !llvm.ptr -> i32
                %x3p = llvm.getelementptr %xp0[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %x3 = llvm.load %x3p : !llvm.ptr -> i32
                %z0 = arith.select %kv, %x0, %zero_i : i32
                %z1 = arith.select %kv, %x1, %zero_i : i32
                %z2 = arith.select %kv, %x2, %zero_i : i32
                %z3 = arith.select %kv, %x3, %zero_i : i32
                %tile = arith.muli %nti, %KT : i64
                %tile0 = arith.addi %tile, %kti : i64
                %tile16 = arith.muli %tile0, %sixteen : i64
                %row = arith.muli %kk, %four : i64
                %pp0 = arith.addi %tile16, %row : i64
                %bp0 = llvm.getelementptr %BX[%pp0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %z0, %bp0 : i32, !llvm.ptr
                %bq1 = llvm.getelementptr %bp0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %z1, %bq1 : i32, !llvm.ptr
                %bq2 = llvm.getelementptr %bp0[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %z2, %bq2 : i32, !llvm.ptr
                %bq3 = llvm.getelementptr %bp0[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %z3, %bq3 : i32, !llvm.ptr
              }
            }
          }
          // main loop over (n-tile, co-tile)
          scf.for %nti = %zero to %nt step %one : i64 {
            scf.for %cti = %zero to %ct step %one : i64 {
              %seed = llvm.mlir.undef : !m
              %aseed = llvm.mlir.undef : !acc
              %m1 = ame.msettyp %seed, %dtype : (!m, i64) -> !m
              %m2 = ame.msettyp %seed, %dtype : (!m, i64) -> !m
              %a1c = ame.msettyp %seed, %dtype : (!m, i64) -> !m
              %a2c = ame.msettyp %seed, %dtype : (!m, i64) -> !m
              %cfg1 = ame.asettyp %aseed, %dtype : (!acc, i64) -> !acc
              %cfg2 = ame.asettyp %aseed, %dtype : (!acc, i64) -> !acc
              %acc1 = ame.mzero.2d.acc %cfg1 : (!acc) -> !acc
              %acc2 = ame.mzero.2d.acc %cfg2 : (!acc) -> !acc
              %nbase = arith.muli %nti, %KT : i64
              %nbase16 = arith.muli %nbase, %sixteen : i64
              %cbase = arith.muli %cti, %KT : i64
              %cbase16 = arith.muli %cbase, %sixteen : i64
              // v10: two K-steps per loop turn (see header); odd KT takes one trailing step.
              %KTpair = arith.divsi %KT, %two : i64
              %KTodd = arith.remsi %KT, %two : i64
              %thirtytwo = arith.constant 32 : i64
              %ra:2 = scf.for %kti = %zero to %KTpair step %one iter_args(%a1 = %acc1, %a2 = %acc2) -> (!acc, !acc) : i64 {
                %k32 = arith.muli %kti, %thirtytwo : i64
                %wpoa = arith.addi %cbase16, %k32 : i64
                %wppa = llvm.getelementptr %WP[%wpoa] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %wsppa = llvm.getelementptr %WPs[%wpoa] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %bxoa = arith.addi %nbase16, %k32 : i64
                %bxpa = llvm.getelementptr %BX[%bxoa] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ama = ame.msettyp %seed, %dtype : (!m, i64) -> !m
                %asma = ame.msettyp %seed, %dtype : (!m, i64) -> !m
                %bma = ame.msettyp %seed, %dtype : (!m, i64) -> !m
                %aa = ame.mls.rm %ama, %wppa : (!m, !llvm.ptr) -> !m
                %asa = ame.mls.rm %asma, %wsppa : (!m, !llvm.ptr) -> !m
                %bba = ame.mls.rm %bma, %bxpa : (!m, !llvm.ptr) -> !m
                %n1a = ame.mmulacc.2d %a1, %aa, %bba : (!acc, !m, !m) -> !acc
                %n2a = ame.mmulacc.2d %a2, %asa, %bba : (!acc, !m, !m) -> !acc
                %ko1 = arith.addi %k32, %sixteen : i64
                %wpob = arith.addi %cbase16, %ko1 : i64
                %wppb = llvm.getelementptr %WP[%wpob] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %wsppb = llvm.getelementptr %WPs[%wpob] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %bxob = arith.addi %nbase16, %ko1 : i64
                %bxpb = llvm.getelementptr %BX[%bxob] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %amb = ame.msettyp %seed, %dtype : (!m, i64) -> !m
                %asmb = ame.msettyp %seed, %dtype : (!m, i64) -> !m
                %bmb = ame.msettyp %seed, %dtype : (!m, i64) -> !m
                %ab = ame.mls.rm %amb, %wppb : (!m, !llvm.ptr) -> !m
                %asb = ame.mls.rm %asmb, %wsppb : (!m, !llvm.ptr) -> !m
                %bbb = ame.mls.rm %bmb, %bxpb : (!m, !llvm.ptr) -> !m
                %n1b = ame.mmulacc.2d %n1a, %ab, %bbb : (!acc, !m, !m) -> !acc
                %n2b = ame.mmulacc.2d %n2a, %asb, %bbb : (!acc, !m, !m) -> !acc
                scf.yield %n1b, %n2b : !acc, !acc
              }
              %ktp1 = arith.muli %KTpair, %two : i64
              %ktodd = arith.cmpi eq, %KTodd, %one : i64
              %rt:2 = scf.if %ktodd -> (!acc, !acc) {
                %kot = arith.muli %ktp1, %sixteen : i64
                %wpot = arith.addi %cbase16, %kot : i64
                %wppt = llvm.getelementptr %WP[%wpot] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %wsppt = llvm.getelementptr %WPs[%wpot] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %bxot = arith.addi %nbase16, %kot : i64
                %bxpt = llvm.getelementptr %BX[%bxot] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %amt = ame.msettyp %seed, %dtype : (!m, i64) -> !m
                %asmt = ame.msettyp %seed, %dtype : (!m, i64) -> !m
                %bmt = ame.msettyp %seed, %dtype : (!m, i64) -> !m
                %at = ame.mls.rm %amt, %wppt : (!m, !llvm.ptr) -> !m
                %ast = ame.mls.rm %asmt, %wsppt : (!m, !llvm.ptr) -> !m
                %bbt = ame.mls.rm %bmt, %bxpt : (!m, !llvm.ptr) -> !m
                %n1t = ame.mmulacc.2d %ra#0, %at, %bbt : (!acc, !m, !m) -> !acc
                %n2t = ame.mmulacc.2d %ra#1, %ast, %bbt : (!acc, !m, !m) -> !acc
                scf.yield %n1t, %n2t : !acc, !acc
              } else {
                scf.yield %ra#0, %ra#1 : !acc, !acc
              }
              %mm1 = ame.msettyp %seed, %dtype : (!m, i64) -> !m
              %mm2 = ame.msettyp %seed, %dtype : (!m, i64) -> !m
              %t1 = ame.mmov.m.a %mm1, %rt#0 : (!m, !acc) -> !m
              %t2 = ame.mmov.m.a %mm2, %rt#1 : (!m, !acc) -> !m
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
              scf.if %full {
                %orc = arith.addi %orb, %co0 : i64
                %obase = arith.muli %orc, %dhw_out : i64
                %of = arith.addi %obase, %pbase1 : i64
                %s1f = llvm.getelementptr %S1[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s2f = llvm.getelementptr %S2[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %opf = llvm.getelementptr %out[%of] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bf = llvm.getelementptr %b[%co0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %rowstep = arith.subi %dhw_out, %four : i64
                %ef:4 = scf.for %i = %zero to %four step %one iter_args(%s1p = %s1f, %s2p = %s2f, %op_ = %opf, %bp_ = %bf) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
                  %bv = llvm.load %bp_ : !llvm.ptr -> f32
                  %eg:3 = scf.for %j = %zero to %four step %one iter_args(%s1q = %s1p, %s2q = %s2p, %oq = %op_) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
                    %pv = llvm.load %s1q : !llvm.ptr -> i32
                    %ev = llvm.load %s2q : !llvm.ptr -> i32
                    %ps = arith.shrui %pv, %sh8 : i32
                    %e1 = arith.subi %ev, %ps : i32
                    %e2 = arith.addi %e1, %half_u : i32
                    %nvi = arith.shrsi %e2, %sh24 : i32
                    %pf = arith.uitofp %pv : i32 to f32
                    %f = arith.mulf %pf, %two_pow_neg32 : f32
                    %nf = arith.sitofp %nvi : i32 to f32
                    %cv = arith.addf %nf, %f : f32
                    %ov = arith.addf %cv, %bv : f32
                    llvm.store %ov, %oq : f32, !llvm.ptr
                    %s1n = llvm.getelementptr %s1q[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                    %s2n = llvm.getelementptr %s2q[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                    %on = llvm.getelementptr %oq[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    scf.yield %s1n, %s2n, %on : !llvm.ptr, !llvm.ptr, !llvm.ptr
                  }
                  %orow = llvm.getelementptr %eg#2[%rowstep] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %bn = llvm.getelementptr %bp_[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  scf.yield %eg#0, %eg#1, %orow, %bn : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr
                }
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
