// Candidate v4_ame (v3 + single-pass weight repack, loop-free full-tile epilogue): AME matrix-unit path for TileOps Conv3dFwdOp (ame_current).
//
// Exact-modular fixed point (same scheme as conv1d_v4_ame): X = rne(x*2^16) (exact for
// fp16-origin x), W = rne(w*2^16); the ACC keeps the low 32 bits of P = sum X*W, i.e. the
// exact fraction f. Integer part from ONE coarse matmul sharing the X tile:
// E = sum X * rne(w*2^8) at scale 2^-24, n = ((E - (P >> 8)) + 2^23) >> 24 (numpy check
// sim_conv3d_w8.py: int-margin <= 0.038, worst tolerance ratio 0.36 on the suite shapes).
//
// Layout: the convolution is a GEMM with K = Cin*kD*kH*kW and the output plane
// (od, oh, ow) flattened row-major as the N dimension. A = weights repacked
// [co-tile][k-tile][co][k]; B = im2col of the zero-padded X volume per sp-tile
// [sp-tile][k-tile][k][j]. Changes vs v2 (disassembly of v2 showed the im2col inner
// loop at ~14 inst/element because the i64 offset tables were loaded as two words and
// every element paid a 2-way mask):
//   - offset tables XPOFF / XPB are i32 (one lw instead of lw+lwu+slli+or),
//   - taps with k >= K point at an appended zero slot of XP, so the K tail needs no mask,
//   - position bases for the 4 columns of a sp-tile are hoisted out of the k loop and
//     the j loop is fully unrolled (4 stores per tap),
//   - fully-interior sp-tiles take a mask-free im2col path; only the last sp-tile masks.
// Ceil tile grids; tails (K, c_out, plane) are zero-padded / masked. Non-default
// stride/dilation/groups use the scalar reference loop.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>
!acc = !llvm.target<"riscv.ztt.acc", i32, 4, 4>
module {
  func.func @ame_conv3d(%x: !llvm.ptr, %w: !llvm.ptr, %out: !llvm.ptr, %n: i64, %c_in: i64, %d: i64, %h: i64, %wd: i64, %c_out: i64, %kd: i64, %kh: i64, %kw: i64, %stride: i64, %pad: i64, %dil: i64, %groups: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %three = arith.constant 3 : i64
    %four = arith.constant 4 : i64
    %p5 = arith.constant 5 : i64
    %p6 = arith.constant 6 : i64
    %p7 = arith.constant 7 : i64
    %p8 = arith.constant 8 : i64
    %p9 = arith.constant 9 : i64
    %p10 = arith.constant 10 : i64
    %p11 = arith.constant 11 : i64
    %p12 = arith.constant 12 : i64
    %p13 = arith.constant 13 : i64
    %p14 = arith.constant 14 : i64
    %p15 = arith.constant 15 : i64
    %sixteen = arith.constant 16 : i64
    %sh8 = arith.constant 8 : i32
    %sh24 = arith.constant 24 : i32
    %half_u = arith.constant 8388608 : i32
    %half_w = arith.constant 128 : i32
    %scale = arith.constant 65536.0 : f32
    %two_pow_neg32 = arith.constant 2.3283064365386963e-10 : f32
    %two_pow_23 = arith.constant 12582912.0 : f32
    %zero_f = arith.constant 0.0 : f32
    %zero_i = arith.constant 0 : i32
    %ok = arith.constant 0 : i32
    %unavailable = arith.constant 77 : i32
    %dtype = arith.constant 1073741856 : i64
    %thirtytwo = arith.addi %sixteen, %sixteen : i64
    // ---- output geometry ----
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
    %wn = arith.subi %wd, %wspan : i64
    %wn1 = arith.addi %wn, %p2 : i64
    %wn2 = arith.subi %wn1, %one : i64
    %wo0 = arith.divsi %wn2, %stride : i64
    %w_out = arith.addi %wo0, %one : i64
    %hw_out = arith.muli %h_out, %w_out : i64
    %dhw_out = arith.muli %d_out, %hw_out : i64
    // ---- route selection: stride 1, dilation 1, groups 1, at least one full tile each ----
    %c1 = arith.cmpi eq, %stride, %one : i64
    %c3 = arith.cmpi eq, %dil, %one : i64
    %c4 = arith.cmpi eq, %groups, %one : i64
    %khkw = arith.muli %kh, %kw : i64
    %kdkhkw = arith.muli %kd, %khkw : i64
    %K = arith.muli %c_in, %kdkhkw : i64
    %Kp3 = arith.addi %K, %three : i64
    %KT = arith.divsi %Kp3, %four : i64
    %cop3 = arith.addi %c_out, %three : i64
    %ct = arith.divsi %cop3, %four : i64
    %Pp3 = arith.addi %dhw_out, %three : i64
    %st = arith.divsi %Pp3, %four : i64
    %cKT = arith.cmpi sgt, %KT, %zero : i64
    %cct = arith.cmpi sgt, %ct, %zero : i64
    %cst = arith.cmpi sgt, %st, %zero : i64
    %c13 = arith.andi %c1, %c3 : i1
    %c134 = arith.andi %c13, %c4 : i1
    %c134K = arith.andi %c134, %cKT : i1
    %c134Kc = arith.andi %c134K, %cct : i1
    %simple = arith.andi %c134Kc, %cst : i1
    %rc = scf.if %simple -> (i32) {
      %owner = ame.acquire %zero : (i64) -> i64
      %bit = arith.andi %owner, %one : i64
      %owned = arith.cmpi ne, %bit, %zero : i64
      %rc2 = scf.if %owned -> (i32) {
        llvm.inline_asm has_side_effects "csrw amestatus, zero", "~{memory}" : () -> ()
        // ---- fixed-point weights repacked directly into [co-tile][k-tile][co][k] 64 B tiles:
        //      WP = rne(w*2^16), WPs = (WP + 128) >> 8; out-of-range (co, k) -> 0 (single pass,
        //      no intermediate W/Ws arrays) ----
        %Km1 = arith.subi %K, %one : i64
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
              %coK = arith.muli %coc, %K : i64
              %row = arith.muli %i, %four : i64
              %p0 = arith.addi %tile1, %row : i64
              scf.for %kk = %zero to %four step %one : i64 {
                %k = arith.addi %k0, %kk : i64
                %kv = arith.cmpi slt, %k, %K : i64
                %kc = arith.select %kv, %k, %Km1 : i64
                %wi = arith.addi %coK, %kc : i64
                %okv = arith.andi %kv, %covp : i1
                %wp = llvm.getelementptr %w[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %wv = llvm.load %wp : !llvm.ptr -> f32
                %wf = arith.mulf %wv, %scale : f32
                %wr = arith.addf %wf, %two_pow_23 : f32
                %wnr = arith.subf %wr, %two_pow_23 : f32
                %wni = arith.fptosi %wnr : f32 to i32
                %wt = arith.addi %wni, %half_w : i32
                %wss = arith.shrsi %wt, %sh8 : i32
                %wz = arith.select %okv, %wni, %zero_i : i32
                %wsz = arith.select %okv, %wss, %zero_i : i32
                %p = arith.addi %p0, %kk : i64
                %Wpp = llvm.getelementptr %WP[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %wz, %Wpp : i32, !llvm.ptr
                %Wspp = llvm.getelementptr %WPs[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %wsz, %Wspp : i32, !llvm.ptr
              }
            }
          }
        }
        // ---- precomputed tap offsets (i32): xpoff[k] = ci*dhwp + a*hwp + b*wpd + c for k < K;
        //      taps with k >= K point at the appended zero slot (offset cxdhwp) ----
        %dp = arith.addi %d, %p2 : i64
        %hp = arith.addi %h, %p2 : i64
        %wpd = arith.addi %wd, %p2 : i64
        %hwp = arith.muli %hp, %wpd : i64
        %dhwp = arith.muli %dp, %hwp : i64
        %cxdhwp = arith.muli %c_in, %dhwp : i64
        %KT4 = arith.muli %KT, %four : i64
        %zs = arith.trunci %cxdhwp : i64 to i32
        %XPOFF = llvm.alloca %KT4 x i32 : (i64) -> !llvm.ptr
        scf.for %k = %zero to %KT4 step %one : i64 {
          %kvalid = arith.cmpi slt, %k, %K : i64
          %kc = arith.select %kvalid, %k, %Km1 : i64
          %ci = arith.divsi %kc, %kdkhkw : i64
          %r = arith.remsi %kc, %kdkhkw : i64
          %a = arith.divsi %r, %khkw : i64
          %r2 = arith.remsi %r, %khkw : i64
          %b = arith.divsi %r2, %kw : i64
          %c = arith.remsi %r2, %kw : i64
          %cio = arith.muli %ci, %dhwp : i64
          %ao = arith.muli %a, %hwp : i64
          %bo = arith.muli %b, %wpd : i64
          %o1 = arith.addi %cio, %ao : i64
          %o2 = arith.addi %o1, %bo : i64
          %o3 = arith.addi %o2, %c : i64
          %o3i = arith.trunci %o3 : i64 to i32
          %oval = arith.select %kvalid, %o3i, %zs : i32
          %op = llvm.getelementptr %XPOFF[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %oval, %op : i32, !llvm.ptr
        }
        // ---- precomputed position bases (i32): xpb[j] = od*hwp + oh*wpd + ow (j < dhw_out) ----
        %XPB = llvm.alloca %dhw_out x i32 : (i64) -> !llvm.ptr
        scf.for %j = %zero to %dhw_out step %one : i64 {
          %od = arith.divsi %j, %hw_out : i64
          %r = arith.remsi %j, %hw_out : i64
          %oh = arith.divsi %r, %w_out : i64
          %ow = arith.remsi %r, %w_out : i64
          %odo = arith.muli %od, %hwp : i64
          %oho = arith.muli %oh, %wpd : i64
          %o1 = arith.addi %odo, %oho : i64
          %o2 = arith.addi %o1, %ow : i64
          %o2i = arith.trunci %o2 : i64 to i32
          %op = llvm.getelementptr %XPB[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %o2i, %op : i32, !llvm.ptr
        }
        // ---- per-batch scratch (XP has one appended zero slot per batch for the K tail) ----
        %stKT = arith.muli %st, %KT : i64
        %bpt = arith.muli %stKT, %sixteen : i64
        %BX = llvm.alloca %bpt x i32 : (i64) -> !llvm.ptr
        %S1 = llvm.alloca %sixteen x i32 : (i64) -> !llvm.ptr
        %S2 = llvm.alloca %sixteen x i32 : (i64) -> !llvm.ptr
        %cxp1 = arith.addi %cxdhwp, %one : i64
        %ncx = arith.muli %n, %c_in : i64
        %ncxp1 = arith.muli %n, %cxp1 : i64
        %XP = llvm.alloca %ncxp1 x i32 : (i64) -> !llvm.ptr
        %hw_x = arith.muli %h, %wd : i64
        %dhw_x = arith.muli %hw_x, %d : i64
        %ncx_dhw = arith.muli %c_in, %dhw_x : i64
        %dhm1 = arith.subi %dhw_out, %one : i64
        %spfull = arith.muli %st, %four : i64
        %spm1 = arith.subi %st, %one : i64
        scf.for %b = %zero to %n step %one : i64 {
          // ---- zero-padded fixed-point volume XP[b][ci][id+pad][ih+pad][iw+pad] + zero slot ----
          %bb = arith.muli %b, %cxp1 : i64
          %xpc0 = llvm.getelementptr %XP[%bb] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %zf = scf.for %i = %zero to %cxp1 step %one iter_args(%pp = %xpc0) -> (!llvm.ptr) : i64 {
            llvm.store %zero_i, %pp : i32, !llvm.ptr
            %pn = llvm.getelementptr %pp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            scf.yield %pn : !llvm.ptr
          }
          %xbx = arith.muli %b, %ncx_dhw : i64
          scf.for %ci = %zero to %c_in step %one : i64 {
            %cib = arith.muli %ci, %dhwp : i64
            %cixb = arith.muli %ci, %dhw_x : i64
            scf.for %id = %zero to %d step %one : i64 {
              %idp = arith.addi %id, %pad : i64
              %idpb = arith.muli %idp, %hwp : i64
              %idb = arith.muli %id, %hw_x : i64
              scf.for %ih = %zero to %h step %one : i64 {
                %ihp = arith.addi %ih, %pad : i64
                %ihpb = arith.muli %ihp, %wpd : i64
                %ihb = arith.muli %ih, %wd : i64
                %d0 = arith.addi %bb, %cib : i64
                %d1 = arith.addi %d0, %idpb : i64
                %d2 = arith.addi %d1, %ihpb : i64
                %d3 = arith.addi %d2, %pad : i64
                %s0 = arith.addi %xbx, %cixb : i64
                %s1 = arith.addi %s0, %idb : i64
                %s2 = arith.addi %s1, %ihb : i64
                %dpp0 = llvm.getelementptr %XP[%d3] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %spp0 = llvm.getelementptr %x[%s2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.for %iw = %zero to %wd step %one iter_args(%dp_ = %dpp0, %sp_ = %spp0) -> (!llvm.ptr, !llvm.ptr) : i64 {
                  %xv = llvm.load %sp_ : !llvm.ptr -> f32
                  %xf = arith.mulf %xv, %scale : f32
                  %xr = arith.addf %xf, %two_pow_23 : f32
                  %xn = arith.subf %xr, %two_pow_23 : f32
                  %xi = arith.fptosi %xn : f32 to i32
                  llvm.store %xi, %dp_ : i32, !llvm.ptr
                  %dpn = llvm.getelementptr %dp_[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  %spn = llvm.getelementptr %sp_[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  scf.yield %dpn, %spn : !llvm.ptr, !llvm.ptr
                }
              }
            }
          }
          // ---- im2col: BX[sp][kt][kk][j] = XP[b][ci(k)][od(j)+a][oh(j)+b][ow(j)+c]] ----
          // K tail taps read the appended zero slot through XPOFF, so only the position
          // tail (last sp-tile) needs a mask; the 4 column bases are hoisted out of the k loop.
          scf.for %sp = %zero to %st step %one : i64 {
            %j0 = arith.muli %sp, %four : i64
            %spbase = arith.muli %sp, %KT : i64
            %j1 = arith.addi %j0, %one : i64
            %j2 = arith.addi %j0, %two : i64
            %j3 = arith.addi %j0, %three : i64
            %jv0 = arith.cmpi slt, %j0, %dhw_out : i64
            %jv1 = arith.cmpi slt, %j1, %dhw_out : i64
            %jv2 = arith.cmpi slt, %j2, %dhw_out : i64
            %jv3 = arith.cmpi slt, %j3, %dhw_out : i64
            %jc0 = arith.select %jv0, %j0, %dhm1 : i64
            %jc1 = arith.select %jv1, %j1, %dhm1 : i64
            %jc2 = arith.select %jv2, %j2, %dhm1 : i64
            %jc3 = arith.select %jv3, %j3, %dhm1 : i64
            %jb0 = llvm.getelementptr %XPB[%jc0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %jo0 = llvm.load %jb0 : !llvm.ptr -> i32
            %jb1 = llvm.getelementptr %XPB[%jc1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %jo1 = llvm.load %jb1 : !llvm.ptr -> i32
            %jb2 = llvm.getelementptr %XPB[%jc2] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %jo2 = llvm.load %jb2 : !llvm.ptr -> i32
            %jb3 = llvm.getelementptr %XPB[%jc3] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %jo3 = llvm.load %jb3 : !llvm.ptr -> i32
            %jo0e = arith.extui %jo0 : i32 to i64
            %jo1e = arith.extui %jo1 : i32 to i64
            %jo2e = arith.extui %jo2 : i32 to i64
            %jo3e = arith.extui %jo3 : i32 to i64
            %j0e = arith.addi %j0, %four : i64
            %full = arith.cmpi sle, %j0e, %dhw_out : i64
            scf.for %kt = %zero to %KT step %one : i64 {
              %k0 = arith.muli %kt, %four : i64
              %tile0 = arith.addi %spbase, %kt : i64
              %tile = arith.muli %tile0, %sixteen : i64
              scf.for %kk = %zero to %four step %one : i64 {
                %k = arith.addi %k0, %kk : i64
                %kop = llvm.getelementptr %XPOFF[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %koff32 = llvm.load %kop : !llvm.ptr -> i32
                %koff = arith.extui %koff32 : i32 to i64
                %kobb = arith.addi %koff, %bb : i64
                %row = arith.muli %kk, %four : i64
                %p0 = arith.addi %tile, %row : i64
                scf.if %full {
                  // interior sp-tile: no mask
                  %xi0 = arith.addi %kobb, %jo0e : i64
                  %xp0 = llvm.getelementptr %XP[%xi0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  %xv0 = llvm.load %xp0 : !llvm.ptr -> i32
                  %bp0 = llvm.getelementptr %BX[%p0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  llvm.store %xv0, %bp0 : i32, !llvm.ptr
                  %p1 = arith.addi %p0, %one : i64
                  %xi1 = arith.addi %kobb, %jo1e : i64
                  %xp1 = llvm.getelementptr %XP[%xi1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  %xv1 = llvm.load %xp1 : !llvm.ptr -> i32
                  %bp1 = llvm.getelementptr %BX[%p1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  llvm.store %xv1, %bp1 : i32, !llvm.ptr
                  %q2 = arith.addi %p0, %two : i64
                  %xi2 = arith.addi %kobb, %jo2e : i64
                  %xp2 = llvm.getelementptr %XP[%xi2] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  %xv2 = llvm.load %xp2 : !llvm.ptr -> i32
                  %bp2 = llvm.getelementptr %BX[%q2] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  llvm.store %xv2, %bp2 : i32, !llvm.ptr
                  %p3 = arith.addi %p0, %three : i64
                  %xi3 = arith.addi %kobb, %jo3e : i64
                  %xp3 = llvm.getelementptr %XP[%xi3] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  %xv3 = llvm.load %xp3 : !llvm.ptr -> i32
                  %bp3 = llvm.getelementptr %BX[%p3] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  llvm.store %xv3, %bp3 : i32, !llvm.ptr
                } else {
                  // last sp-tile: mask the columns beyond the plane
                  %xi0 = arith.addi %kobb, %jo0e : i64
                  %xp0 = llvm.getelementptr %XP[%xi0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  %xv0 = llvm.load %xp0 : !llvm.ptr -> i32
                  %xz0 = arith.select %jv0, %xv0, %zero_i : i32
                  %bp0 = llvm.getelementptr %BX[%p0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  llvm.store %xz0, %bp0 : i32, !llvm.ptr
                  %p1 = arith.addi %p0, %one : i64
                  %xi1 = arith.addi %kobb, %jo1e : i64
                  %xp1 = llvm.getelementptr %XP[%xi1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  %xv1 = llvm.load %xp1 : !llvm.ptr -> i32
                  %xz1 = arith.select %jv1, %xv1, %zero_i : i32
                  %bp1 = llvm.getelementptr %BX[%p1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  llvm.store %xz1, %bp1 : i32, !llvm.ptr
                  %q2 = arith.addi %p0, %two : i64
                  %xi2 = arith.addi %kobb, %jo2e : i64
                  %xp2 = llvm.getelementptr %XP[%xi2] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  %xv2 = llvm.load %xp2 : !llvm.ptr -> i32
                  %xz2 = arith.select %jv2, %xv2, %zero_i : i32
                  %bp2 = llvm.getelementptr %BX[%q2] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  llvm.store %xz2, %bp2 : i32, !llvm.ptr
                  %p3 = arith.addi %p0, %three : i64
                  %xi3 = arith.addi %kobb, %jo3e : i64
                  %xp3 = llvm.getelementptr %XP[%xi3] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  %xv3 = llvm.load %xp3 : !llvm.ptr -> i32
                  %xz3 = arith.select %jv3, %xv3, %zero_i : i32
                  %bp3 = llvm.getelementptr %BX[%p3] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  llvm.store %xz3, %bp3 : i32, !llvm.ptr
                }
              }
            }
          }
          // ---- main loop over (co-tile, sp-tile) ----
          // v5: 3 !m carried as K-loop iter_args (0 msettyp in loop), 4 dead msettyp dropped, epilogue mmov reuses carried !m.
          // v6: K loop unrolled x2 (two k-tiles per turn): step-b mls reuse step-a !m; halves the per-turn overhead.
          %orb = arith.muli %b, %c_out : i64
          scf.for %cti = %zero to %ct step %one : i64 {
            %cbase = arith.muli %cti, %KT : i64
            %cbase16 = arith.muli %cbase, %sixteen : i64
            %co0 = arith.muli %cti, %four : i64
            %co0e = arith.addi %co0, %four : i64
            %covf = arith.cmpi sle, %co0e, %c_out : i64
            scf.for %sp = %zero to %st step %one : i64 {
              %seed = llvm.mlir.undef : !m
              %aseed = llvm.mlir.undef : !acc
              %cfg1 = ame.asettyp %aseed, %dtype : (!acc, i64) -> !acc
              %cfg2 = ame.asettyp %aseed, %dtype : (!acc, i64) -> !acc
              %acc1 = ame.mzero.2d.acc %cfg1 : (!acc) -> !acc
              %acc2 = ame.mzero.2d.acc %cfg2 : (!acc) -> !acc
              %lbase = arith.muli %sp, %KT : i64
              %lbase16 = arith.muli %lbase, %sixteen : i64
              %KTpair = arith.divsi %KT, %two : i64
              %KTodd = arith.remsi %KT, %two : i64
              %im1 = ame.msettyp %seed, %dtype : (!m, i64) -> !m
              %im2 = ame.msettyp %seed, %dtype : (!m, i64) -> !m
              %im3 = ame.msettyp %seed, %dtype : (!m, i64) -> !m
              %ra:5 = scf.for %kti = %zero to %KTpair step %one iter_args(%a1 = %acc1, %a2 = %acc2, %ia = %im1, %is = %im2, %ix = %im3) -> (!acc, !acc, !m, !m, !m) : i64 {
                %ko = arith.muli %kti, %thirtytwo : i64
                %wpo = arith.addi %cbase16, %ko : i64
                %bxo = arith.addi %lbase16, %ko : i64
                %wpp = llvm.getelementptr %WP[%wpo] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %wspp = llvm.getelementptr %WPs[%wpo] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %bxp = llvm.getelementptr %BX[%bxo] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %wpo1 = arith.addi %wpo, %sixteen : i64
                %bxo1 = arith.addi %bxo, %sixteen : i64
                %wpp1 = llvm.getelementptr %WP[%wpo1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %wspp1 = llvm.getelementptr %WPs[%wpo1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %bxp1 = llvm.getelementptr %BX[%bxo1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %a = ame.mls.rm %ia, %wpp : (!m, !llvm.ptr) -> !m
                %as = ame.mls.rm %is, %wspp : (!m, !llvm.ptr) -> !m
                %bbm = ame.mls.rm %ix, %bxp : (!m, !llvm.ptr) -> !m
                %raf = ame.mmulacc.2d %a1, %a, %bbm : (!acc, !m, !m) -> !acc
                %ras = ame.mmulacc.2d %a2, %as, %bbm : (!acc, !m, !m) -> !acc
                %a1m = ame.mls.rm %a, %wpp1 : (!m, !llvm.ptr) -> !m
                %as1 = ame.mls.rm %as, %wspp1 : (!m, !llvm.ptr) -> !m
                %bbm1 = ame.mls.rm %bbm, %bxp1 : (!m, !llvm.ptr) -> !m
                %saf = ame.mmulacc.2d %raf, %a1m, %bbm1 : (!acc, !m, !m) -> !acc
                %sas = ame.mmulacc.2d %ras, %as1, %bbm1 : (!acc, !m, !m) -> !acc
                scf.yield %saf, %sas, %a1m, %as1, %bbm1 : !acc, !acc, !m, !m, !m
              }
              %ktodd_c = arith.cmpi eq, %KTodd, %one : i64
              %rp2:5 = scf.if %ktodd_c -> (!acc, !acc, !m, !m, !m) {
                %koT = arith.muli %KTpair, %thirtytwo : i64
                %wpoT = arith.addi %cbase16, %koT : i64
                %bxoT = arith.addi %lbase16, %koT : i64
                %wppT = llvm.getelementptr %WP[%wpoT] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %wsppT = llvm.getelementptr %WPs[%wpoT] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %bxpT = llvm.getelementptr %BX[%bxoT] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %aT = ame.mls.rm %ra#2, %wppT : (!m, !llvm.ptr) -> !m
                %asT = ame.mls.rm %ra#3, %wsppT : (!m, !llvm.ptr) -> !m
                %bbmT = ame.mls.rm %ra#4, %bxpT : (!m, !llvm.ptr) -> !m
                %naf = ame.mmulacc.2d %ra#0, %aT, %bbmT : (!acc, !m, !m) -> !acc
                %nas = ame.mmulacc.2d %ra#1, %asT, %bbmT : (!acc, !m, !m) -> !acc
                scf.yield %naf, %nas, %aT, %asT, %bbmT : !acc, !acc, !m, !m, !m
              } else {
                scf.yield %ra#0, %ra#1, %ra#2, %ra#3, %ra#4 : !acc, !acc, !m, !m, !m
              }
              %t1 = ame.mmov.m.a %rp2#2, %rp2#0 : (!m, !acc) -> !m
              %t2 = ame.mmov.m.a %rp2#3, %rp2#1 : (!m, !acc) -> !m
              ame.mss.rm %t1, %S1 : (!m, !llvm.ptr) -> ()
              ame.mss.rm %t2, %S2 : (!m, !llvm.ptr) -> ()
              // epilogue: out = n + f, f = u32(P)*2^-32, n = ((E - (P >> 8)) + 2^23) >> 24
              %lo0 = arith.muli %sp, %four : i64
              %loe = arith.addi %lo0, %four : i64
              %lovf = arith.cmpi sle, %loe, %dhw_out : i64
              %full = arith.andi %covf, %lovf : i1
              scf.if %full {
                // full 4x4 tile: 16 elements, no loops (row step dhw_out, column step 1)
                %orc = arith.addi %orb, %co0 : i64
                %obase = arith.muli %orc, %dhw_out : i64
                %of = arith.addi %obase, %lo0 : i64
                %opf = llvm.getelementptr %out[%of] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %r1 = arith.addi %dhw_out, %zero : i64
                %r2 = arith.addi %r1, %dhw_out : i64
                %r3 = arith.addi %r2, %dhw_out : i64
                %r1j1 = arith.addi %r1, %one : i64
                %r1j2 = arith.addi %r1, %two : i64
                %r1j3 = arith.addi %r1, %three : i64
                %r2j1 = arith.addi %r2, %one : i64
                %r2j2 = arith.addi %r2, %two : i64
                %r2j3 = arith.addi %r2, %three : i64
                %r3j1 = arith.addi %r3, %one : i64
                %r3j2 = arith.addi %r3, %two : i64
                %r3j3 = arith.addi %r3, %three : i64
                %s1p0 = llvm.getelementptr %S1[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv0 = llvm.load %s1p0 : !llvm.ptr -> i32
                %s2p0 = llvm.getelementptr %S2[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ev0 = llvm.load %s2p0 : !llvm.ptr -> i32
                %ps0 = arith.shrui %pv0, %sh8 : i32
                %e1_0 = arith.subi %ev0, %ps0 : i32
                %e2_0 = arith.addi %e1_0, %half_u : i32
                %nvi0 = arith.shrsi %e2_0, %sh24 : i32
                %pf0 = arith.uitofp %pv0 : i32 to f32
                %ff0 = arith.mulf %pf0, %two_pow_neg32 : f32
                %nf0 = arith.sitofp %nvi0 : i32 to f32
                %ov0 = arith.addf %nf0, %ff0 : f32
                %op0 = llvm.getelementptr %opf[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov0, %op0 : f32, !llvm.ptr
                %s1p1 = llvm.getelementptr %S1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv1 = llvm.load %s1p1 : !llvm.ptr -> i32
                %s2p1 = llvm.getelementptr %S2[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ev1 = llvm.load %s2p1 : !llvm.ptr -> i32
                %ps1 = arith.shrui %pv1, %sh8 : i32
                %e1_1 = arith.subi %ev1, %ps1 : i32
                %e2_1 = arith.addi %e1_1, %half_u : i32
                %nvi1 = arith.shrsi %e2_1, %sh24 : i32
                %pf1 = arith.uitofp %pv1 : i32 to f32
                %ff1 = arith.mulf %pf1, %two_pow_neg32 : f32
                %nf1 = arith.sitofp %nvi1 : i32 to f32
                %ov1 = arith.addf %nf1, %ff1 : f32
                %op1 = llvm.getelementptr %opf[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov1, %op1 : f32, !llvm.ptr
                %s1p2 = llvm.getelementptr %S1[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv2 = llvm.load %s1p2 : !llvm.ptr -> i32
                %s2p2 = llvm.getelementptr %S2[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ev2 = llvm.load %s2p2 : !llvm.ptr -> i32
                %ps2 = arith.shrui %pv2, %sh8 : i32
                %e1_2 = arith.subi %ev2, %ps2 : i32
                %e2_2 = arith.addi %e1_2, %half_u : i32
                %nvi2 = arith.shrsi %e2_2, %sh24 : i32
                %pf2 = arith.uitofp %pv2 : i32 to f32
                %ff2 = arith.mulf %pf2, %two_pow_neg32 : f32
                %nf2 = arith.sitofp %nvi2 : i32 to f32
                %ov2 = arith.addf %nf2, %ff2 : f32
                %op2 = llvm.getelementptr %opf[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov2, %op2 : f32, !llvm.ptr
                %s1p3 = llvm.getelementptr %S1[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv3 = llvm.load %s1p3 : !llvm.ptr -> i32
                %s2p3 = llvm.getelementptr %S2[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ev3 = llvm.load %s2p3 : !llvm.ptr -> i32
                %ps3 = arith.shrui %pv3, %sh8 : i32
                %e1_3 = arith.subi %ev3, %ps3 : i32
                %e2_3 = arith.addi %e1_3, %half_u : i32
                %nvi3 = arith.shrsi %e2_3, %sh24 : i32
                %pf3 = arith.uitofp %pv3 : i32 to f32
                %ff3 = arith.mulf %pf3, %two_pow_neg32 : f32
                %nf3 = arith.sitofp %nvi3 : i32 to f32
                %ov3 = arith.addf %nf3, %ff3 : f32
                %op3 = llvm.getelementptr %opf[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov3, %op3 : f32, !llvm.ptr
                %s1p4 = llvm.getelementptr %S1[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv4 = llvm.load %s1p4 : !llvm.ptr -> i32
                %s2p4 = llvm.getelementptr %S2[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ev4 = llvm.load %s2p4 : !llvm.ptr -> i32
                %ps4 = arith.shrui %pv4, %sh8 : i32
                %e1_4 = arith.subi %ev4, %ps4 : i32
                %e2_4 = arith.addi %e1_4, %half_u : i32
                %nvi4 = arith.shrsi %e2_4, %sh24 : i32
                %pf4 = arith.uitofp %pv4 : i32 to f32
                %ff4 = arith.mulf %pf4, %two_pow_neg32 : f32
                %nf4 = arith.sitofp %nvi4 : i32 to f32
                %ov4 = arith.addf %nf4, %ff4 : f32
                %op4 = llvm.getelementptr %opf[%r1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov4, %op4 : f32, !llvm.ptr
                %s1p5 = llvm.getelementptr %S1[%p5] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv5 = llvm.load %s1p5 : !llvm.ptr -> i32
                %s2p5 = llvm.getelementptr %S2[%p5] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ev5 = llvm.load %s2p5 : !llvm.ptr -> i32
                %ps5 = arith.shrui %pv5, %sh8 : i32
                %e1_5 = arith.subi %ev5, %ps5 : i32
                %e2_5 = arith.addi %e1_5, %half_u : i32
                %nvi5 = arith.shrsi %e2_5, %sh24 : i32
                %pf5 = arith.uitofp %pv5 : i32 to f32
                %ff5 = arith.mulf %pf5, %two_pow_neg32 : f32
                %nf5 = arith.sitofp %nvi5 : i32 to f32
                %ov5 = arith.addf %nf5, %ff5 : f32
                %op5 = llvm.getelementptr %opf[%r1j1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov5, %op5 : f32, !llvm.ptr
                %s1p6 = llvm.getelementptr %S1[%p6] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv6 = llvm.load %s1p6 : !llvm.ptr -> i32
                %s2p6 = llvm.getelementptr %S2[%p6] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ev6 = llvm.load %s2p6 : !llvm.ptr -> i32
                %ps6 = arith.shrui %pv6, %sh8 : i32
                %e1_6 = arith.subi %ev6, %ps6 : i32
                %e2_6 = arith.addi %e1_6, %half_u : i32
                %nvi6 = arith.shrsi %e2_6, %sh24 : i32
                %pf6 = arith.uitofp %pv6 : i32 to f32
                %ff6 = arith.mulf %pf6, %two_pow_neg32 : f32
                %nf6 = arith.sitofp %nvi6 : i32 to f32
                %ov6 = arith.addf %nf6, %ff6 : f32
                %op6 = llvm.getelementptr %opf[%r1j2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov6, %op6 : f32, !llvm.ptr
                %s1p7 = llvm.getelementptr %S1[%p7] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv7 = llvm.load %s1p7 : !llvm.ptr -> i32
                %s2p7 = llvm.getelementptr %S2[%p7] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ev7 = llvm.load %s2p7 : !llvm.ptr -> i32
                %ps7 = arith.shrui %pv7, %sh8 : i32
                %e1_7 = arith.subi %ev7, %ps7 : i32
                %e2_7 = arith.addi %e1_7, %half_u : i32
                %nvi7 = arith.shrsi %e2_7, %sh24 : i32
                %pf7 = arith.uitofp %pv7 : i32 to f32
                %ff7 = arith.mulf %pf7, %two_pow_neg32 : f32
                %nf7 = arith.sitofp %nvi7 : i32 to f32
                %ov7 = arith.addf %nf7, %ff7 : f32
                %op7 = llvm.getelementptr %opf[%r1j3] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov7, %op7 : f32, !llvm.ptr
                %s1p8 = llvm.getelementptr %S1[%p8] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv8 = llvm.load %s1p8 : !llvm.ptr -> i32
                %s2p8 = llvm.getelementptr %S2[%p8] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ev8 = llvm.load %s2p8 : !llvm.ptr -> i32
                %ps8 = arith.shrui %pv8, %sh8 : i32
                %e1_8 = arith.subi %ev8, %ps8 : i32
                %e2_8 = arith.addi %e1_8, %half_u : i32
                %nvi8 = arith.shrsi %e2_8, %sh24 : i32
                %pf8 = arith.uitofp %pv8 : i32 to f32
                %ff8 = arith.mulf %pf8, %two_pow_neg32 : f32
                %nf8 = arith.sitofp %nvi8 : i32 to f32
                %ov8 = arith.addf %nf8, %ff8 : f32
                %op8 = llvm.getelementptr %opf[%r2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov8, %op8 : f32, !llvm.ptr
                %s1p9 = llvm.getelementptr %S1[%p9] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv9 = llvm.load %s1p9 : !llvm.ptr -> i32
                %s2p9 = llvm.getelementptr %S2[%p9] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ev9 = llvm.load %s2p9 : !llvm.ptr -> i32
                %ps9 = arith.shrui %pv9, %sh8 : i32
                %e1_9 = arith.subi %ev9, %ps9 : i32
                %e2_9 = arith.addi %e1_9, %half_u : i32
                %nvi9 = arith.shrsi %e2_9, %sh24 : i32
                %pf9 = arith.uitofp %pv9 : i32 to f32
                %ff9 = arith.mulf %pf9, %two_pow_neg32 : f32
                %nf9 = arith.sitofp %nvi9 : i32 to f32
                %ov9 = arith.addf %nf9, %ff9 : f32
                %op9 = llvm.getelementptr %opf[%r2j1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov9, %op9 : f32, !llvm.ptr
                %s1p10 = llvm.getelementptr %S1[%p10] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv10 = llvm.load %s1p10 : !llvm.ptr -> i32
                %s2p10 = llvm.getelementptr %S2[%p10] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ev10 = llvm.load %s2p10 : !llvm.ptr -> i32
                %ps10 = arith.shrui %pv10, %sh8 : i32
                %e1_10 = arith.subi %ev10, %ps10 : i32
                %e2_10 = arith.addi %e1_10, %half_u : i32
                %nvi10 = arith.shrsi %e2_10, %sh24 : i32
                %pf10 = arith.uitofp %pv10 : i32 to f32
                %ff10 = arith.mulf %pf10, %two_pow_neg32 : f32
                %nf10 = arith.sitofp %nvi10 : i32 to f32
                %ov10 = arith.addf %nf10, %ff10 : f32
                %op10 = llvm.getelementptr %opf[%r2j2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov10, %op10 : f32, !llvm.ptr
                %s1p11 = llvm.getelementptr %S1[%p11] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv11 = llvm.load %s1p11 : !llvm.ptr -> i32
                %s2p11 = llvm.getelementptr %S2[%p11] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ev11 = llvm.load %s2p11 : !llvm.ptr -> i32
                %ps11 = arith.shrui %pv11, %sh8 : i32
                %e1_11 = arith.subi %ev11, %ps11 : i32
                %e2_11 = arith.addi %e1_11, %half_u : i32
                %nvi11 = arith.shrsi %e2_11, %sh24 : i32
                %pf11 = arith.uitofp %pv11 : i32 to f32
                %ff11 = arith.mulf %pf11, %two_pow_neg32 : f32
                %nf11 = arith.sitofp %nvi11 : i32 to f32
                %ov11 = arith.addf %nf11, %ff11 : f32
                %op11 = llvm.getelementptr %opf[%r2j3] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov11, %op11 : f32, !llvm.ptr
                %s1p12 = llvm.getelementptr %S1[%p12] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv12 = llvm.load %s1p12 : !llvm.ptr -> i32
                %s2p12 = llvm.getelementptr %S2[%p12] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ev12 = llvm.load %s2p12 : !llvm.ptr -> i32
                %ps12 = arith.shrui %pv12, %sh8 : i32
                %e1_12 = arith.subi %ev12, %ps12 : i32
                %e2_12 = arith.addi %e1_12, %half_u : i32
                %nvi12 = arith.shrsi %e2_12, %sh24 : i32
                %pf12 = arith.uitofp %pv12 : i32 to f32
                %ff12 = arith.mulf %pf12, %two_pow_neg32 : f32
                %nf12 = arith.sitofp %nvi12 : i32 to f32
                %ov12 = arith.addf %nf12, %ff12 : f32
                %op12 = llvm.getelementptr %opf[%r3] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov12, %op12 : f32, !llvm.ptr
                %s1p13 = llvm.getelementptr %S1[%p13] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv13 = llvm.load %s1p13 : !llvm.ptr -> i32
                %s2p13 = llvm.getelementptr %S2[%p13] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ev13 = llvm.load %s2p13 : !llvm.ptr -> i32
                %ps13 = arith.shrui %pv13, %sh8 : i32
                %e1_13 = arith.subi %ev13, %ps13 : i32
                %e2_13 = arith.addi %e1_13, %half_u : i32
                %nvi13 = arith.shrsi %e2_13, %sh24 : i32
                %pf13 = arith.uitofp %pv13 : i32 to f32
                %ff13 = arith.mulf %pf13, %two_pow_neg32 : f32
                %nf13 = arith.sitofp %nvi13 : i32 to f32
                %ov13 = arith.addf %nf13, %ff13 : f32
                %op13 = llvm.getelementptr %opf[%r3j1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov13, %op13 : f32, !llvm.ptr
                %s1p14 = llvm.getelementptr %S1[%p14] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv14 = llvm.load %s1p14 : !llvm.ptr -> i32
                %s2p14 = llvm.getelementptr %S2[%p14] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ev14 = llvm.load %s2p14 : !llvm.ptr -> i32
                %ps14 = arith.shrui %pv14, %sh8 : i32
                %e1_14 = arith.subi %ev14, %ps14 : i32
                %e2_14 = arith.addi %e1_14, %half_u : i32
                %nvi14 = arith.shrsi %e2_14, %sh24 : i32
                %pf14 = arith.uitofp %pv14 : i32 to f32
                %ff14 = arith.mulf %pf14, %two_pow_neg32 : f32
                %nf14 = arith.sitofp %nvi14 : i32 to f32
                %ov14 = arith.addf %nf14, %ff14 : f32
                %op14 = llvm.getelementptr %opf[%r3j2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov14, %op14 : f32, !llvm.ptr
                %s1p15 = llvm.getelementptr %S1[%p15] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv15 = llvm.load %s1p15 : !llvm.ptr -> i32
                %s2p15 = llvm.getelementptr %S2[%p15] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ev15 = llvm.load %s2p15 : !llvm.ptr -> i32
                %ps15 = arith.shrui %pv15, %sh8 : i32
                %e1_15 = arith.subi %ev15, %ps15 : i32
                %e2_15 = arith.addi %e1_15, %half_u : i32
                %nvi15 = arith.shrsi %e2_15, %sh24 : i32
                %pf15 = arith.uitofp %pv15 : i32 to f32
                %ff15 = arith.mulf %pf15, %two_pow_neg32 : f32
                %nf15 = arith.sitofp %nvi15 : i32 to f32
                %ov15 = arith.addf %nf15, %ff15 : f32
                %op15 = llvm.getelementptr %opf[%r3j3] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov15, %op15 : f32, !llvm.ptr
              } else {
                scf.for %i = %zero to %four step %one : i64 {
                  scf.for %j = %zero to %four step %one : i64 {
                    %co = arith.addi %co0, %i : i64
                    %jj = arith.addi %lo0, %j : i64
                    %cov = arith.cmpi slt, %co, %c_out : i64
                    %jv = arith.cmpi slt, %jj, %dhw_out : i64
                    %valid = arith.andi %cov, %jv : i1
                    scf.if %valid {
                      %row = arith.muli %i, %four : i64
                      %p = arith.addi %row, %j : i64
                      %s1p = llvm.getelementptr %S1[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                      %pv = llvm.load %s1p : !llvm.ptr -> i32
                      %s2p = llvm.getelementptr %S2[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                      %ev = llvm.load %s2p : !llvm.ptr -> i32
                      %ps = arith.shrui %pv, %sh8 : i32
                      %e1 = arith.subi %ev, %ps : i32
                      %e2 = arith.addi %e1, %half_u : i32
                      %nvi = arith.shrsi %e2, %sh24 : i32
                      %pf = arith.uitofp %pv : i32 to f32
                      %f = arith.mulf %pf, %two_pow_neg32 : f32
                      %nf = arith.sitofp %nvi : i32 to f32
                      %ov = arith.addf %nf, %f : f32
                      %orc = arith.addi %orb, %co : i64
                      %obase = arith.muli %orc, %dhw_out : i64
                      %oi = arith.addi %obase, %jj : i64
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
      // ---- scalar fallback: direct translation (groups / stride / dilation) ----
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
          scf.for %od = %zero to %d_out step %one : i64 {
            %ods = arith.muli %od, %stride : i64
            %odhw = arith.muli %od, %hw_out : i64
            scf.for %oh = %zero to %h_out step %one : i64 {
              %ohs = arith.muli %oh, %stride : i64
              %ohw = arith.muli %oh, %w_out : i64
              scf.for %ow = %zero to %w_out step %one : i64 {
                %ows = arith.muli %ow, %stride : i64
                %acc1 = scf.for %ci = %zero to %c_in_g step %one iter_args(%s = %zero_f) -> f32 : i64 {
                  %xr = arith.addi %xrow, %ci : i64
                  %xbase0 = arith.muli %xr, %d : i64
                  %xbase1 = arith.muli %xbase0, %h : i64
                  %xbase = arith.muli %xbase1, %wd : i64
                  %wr = arith.addi %wrow, %ci : i64
                  %wbase0 = arith.muli %wr, %khkw : i64
                  %wbase = arith.muli %wbase0, %kd : i64
                  %acc2 = scf.for %kdr = %zero to %kd step %one iter_args(%s2 = %s) -> f32 : i64 {
                    %idd = arith.muli %kdr, %dil : i64
                    %id1 = arith.addi %ods, %idd : i64
                    %id = arith.subi %id1, %pad : i64
                    %in_d_lo = arith.cmpi sge, %id, %zero : i64
                    %in_d_hi = arith.cmpi slt, %id, %d : i64
                    %in_d = arith.andi %in_d_lo, %in_d_hi : i1
                    %wdrow = arith.muli %kdr, %khkw : i64
                    %acc3 = scf.for %khr = %zero to %kh step %one iter_args(%s3 = %s2) -> f32 : i64 {
                      %ihd = arith.muli %khr, %dil : i64
                      %ih1 = arith.addi %ohs, %ihd : i64
                      %ih = arith.subi %ih1, %pad : i64
                      %in_h_lo = arith.cmpi sge, %ih, %zero : i64
                      %in_h_hi = arith.cmpi slt, %ih, %h : i64
                      %in_h = arith.andi %in_h_lo, %in_h_hi : i1
                      %in_dh = arith.andi %in_d, %in_h : i1
                      %wrow2 = arith.muli %khr, %kw : i64
                      %acc4 = scf.for %kwr = %zero to %kw step %one iter_args(%a = %s3) -> f32 : i64 {
                        %iwd = arith.muli %kwr, %dil : i64
                        %iw1 = arith.addi %ows, %iwd : i64
                        %iw = arith.subi %iw1, %pad : i64
                        %in_w_lo = arith.cmpi sge, %iw, %zero : i64
                        %in_w_hi = arith.cmpi slt, %iw, %wd : i64
                        %in_w = arith.andi %in_w_lo, %in_w_hi : i1
                        %valid = arith.andi %in_dh, %in_w : i1
                        %next = scf.if %valid -> (f32) {
                          %ids = arith.muli %id, %h : i64
                          %idh = arith.addi %ids, %ih : i64
                          %idhs = arith.muli %idh, %wd : i64
                          %xi = arith.addi %xbase, %idhs : i64
                          %xi1 = arith.addi %xi, %iw : i64
                          %xp = llvm.getelementptr %x[%xi1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                          %xv = llvm.load %xp : !llvm.ptr -> f32
                          %wi0 = arith.addi %wbase, %wdrow : i64
                          %wi1 = arith.addi %wi0, %wrow2 : i64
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
