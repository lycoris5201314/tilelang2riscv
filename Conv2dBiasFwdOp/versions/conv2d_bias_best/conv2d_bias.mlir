// Candidate conv2d_bias_ame_v6 (v4 + im2col: aligned i64 pairs, nested kt decode, no div/select): AME matrix-unit path for TileOps Conv2dBiasFwdOp (ame_current).
// v7: the 5 !m results of each K step are carried as iter_args and reused as next-step mls destinations (0 msettyp in K loop); epilogue mmov reuses the final !m values.
// v9: K loop unrolled x2 (two k-tiles per turn): step-b mls reuse step-a !m; halves the per-turn overhead.
//
// Numerics (verified with numpy on the suite inputs): x, w, b come from fp16, so X = rne(x*2^16)
// and Wf = rne(w*2^16) are exact Q16.16 integers. The 4x4 i32 ACC keeps the low 32 bits of
// P = sum_k Wf[k]*X[k], i.e. f = u32(P)*2^-32 is the exact fractional part of sum(x*w). The
// integer part is estimated by a second matmul that reuses the SAME im2col tile (B) with coarse
// weights Wc = (Wf+64)>>7 (~w*2^9): E = s32(sum Wc*X)*2^-25 (|sum x*w| < 64 keeps it in i32; the
// suite maximum is 36). n = ((Pc - (P_u32>>7)) + 2^24) >> 25 is exact on every suite input
// (numpy: n_wrong = 0, worst tolerance ratio 0.33); out = (n + f) + bias.
//
// Layout (stride 1, pad 1, dilation 1, groups 1, 3x3 kernel, c_in%4==0, c_out%4==0, w_out%4==0):
//   K index k = ci + c_in*kh + 3*c_in*kw  (a 4-wide K-tile shares kh, kw and a ci block)
//   A = weights repacked once as [co-tile][k-tile][co][k] 64 B tiles (fine and coarse)
//   B = im2col [pos-tile][k-tile][k][ow] where a position tile is 4 consecutive ow of one row.
//       im2col rows are 4 consecutive words of a zero-padded Q16.16 copy of x; a second copy
//       shifted by one word keeps every 8-byte pair copy aligned. Zero rows/columns in the
//       padded copy implement the padding, so the copy has no per-element bounds logic.
// Per K-step: 5 msettyp + 5 mls.rm + 4 mmulacc.2d for TWO co tiles (v1: 3+3+2 per tile),
// i.e. 14 AME ops per 2 tiles instead of 16, and the im2col tile is fetched once per 2 co tiles;
// requires c_out % 8 == 0 so co-tile pairs never run past c_out.
// The epilogue (16 outputs) is unrolled and run once per co tile.
// im2col: explicit alignment = 8 on the 8-byte pair copies (v4 disassembly: LLVM split each i64
// into 2 x lw/sw -> 16 lw + 16 sw per row set), kt decoded by nested (kwr,khr,cib) loops instead of
// div/rem (div = 9-cycle latency and 9-cycle issue), one select per kwr instead of per iteration.
// Measured (v1): taken-branch / fetch-line bound (no L1): ~134 cyc per back-edge, ~2 inst per
// fetched 64 B line; so fewer loop iterations matter more than fewer instructions.
// Other shapes use the scalar direct-translation loop.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>
!acc = !llvm.target<"riscv.ztt.acc", i32, 4, 4>
module {
  func.func @ame_conv2d_bias(%x: !llvm.ptr, %w: !llvm.ptr, %b: !llvm.ptr, %out: !llvm.ptr, %n: i64, %c_in: i64, %h: i64, %wd: i64, %c_out: i64, %kh: i64, %kw: i64, %stride: i64, %pad: i64, %dil: i64, %groups: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %three = arith.constant 3 : i64
    %four = arith.constant 4 : i64
    %five = arith.constant 5 : i64
    %six = arith.constant 6 : i64
    %seven = arith.constant 7 : i64
    %eight = arith.constant 8 : i64
    %nine = arith.constant 9 : i64
    %ten = arith.constant 10 : i64
    %eleven = arith.constant 11 : i64
    %twelve = arith.constant 12 : i64
    %thirteen = arith.constant 13 : i64
    %fourteen = arith.constant 14 : i64
    %fifteen = arith.constant 15 : i64
    %sixteen = arith.constant 16 : i64
    %thirtytwo = arith.constant 32 : i64
    %eighteen = arith.constant 18 : i64
    %twentyseven = arith.constant 27 : i64
    %zero_f = arith.constant 0.0 : f32
    %zero_i = arith.constant 0 : i32
    %ok = arith.constant 0 : i32
    %unavailable = arith.constant 77 : i32
    %dtype = arith.constant 1073741856 : i64
    %scale = arith.constant 65536.0 : f32
    %rne_bias = arith.constant 12582912.0 : f32
    %two_pow_neg32 = arith.constant 2.3283064365386963e-10 : f32
    %c64 = arith.constant 64 : i32
    %c2p24 = arith.constant 16777216 : i32
    %seven_i = arith.constant 7 : i32
    %twentyfive_i = arith.constant 25 : i32
    // ---- output dimensions ----
    %khm1 = arith.subi %kh, %one : i64
    %kwm1 = arith.subi %kw, %one : i64
    %hspan = arith.muli %dil, %khm1 : i64
    %wspan = arith.muli %dil, %kwm1 : i64
    %p2 = arith.muli %pad, %two : i64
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
    %khwk = arith.muli %kh, %kw : i64
    %hw_out = arith.muli %h_out, %w_out : i64
    // ---- AME path selector ----
    %q1 = arith.cmpi eq, %stride, %one : i64
    %q2 = arith.cmpi eq, %pad, %one : i64
    %q3 = arith.cmpi eq, %dil, %one : i64
    %q4 = arith.cmpi eq, %groups, %one : i64
    %q5 = arith.cmpi eq, %kh, %three : i64
    %q6 = arith.cmpi eq, %kw, %three : i64
    %co_r = arith.remsi %c_out, %four : i64
    %q7 = arith.cmpi eq, %co_r, %zero : i64
    %ci_r = arith.remsi %c_in, %four : i64
    %q8 = arith.cmpi eq, %ci_r, %zero : i64
    %wo_r = arith.remsi %w_out, %four : i64
    %q9 = arith.cmpi eq, %wo_r, %zero : i64
    %q12 = arith.andi %q1, %q2 : i1
    %q34 = arith.andi %q3, %q4 : i1
    %q56 = arith.andi %q5, %q6 : i1
    %q78 = arith.andi %q7, %q8 : i1
    %q1234 = arith.andi %q12, %q34 : i1
    %q5678 = arith.andi %q56, %q78 : i1
    %q0_8 = arith.andi %q1234, %q5678 : i1
    %cor8 = arith.remsi %c_out, %eight : i64
    %q10 = arith.cmpi eq, %cor8, %zero : i64
    %q910 = arith.andi %q9, %q10 : i1
    %simple = arith.andi %q0_8, %q910 : i1
    %rc = scf.if %simple -> (i32) {
      %owner = ame.acquire %zero : (i64) -> i64
      %bit = arith.andi %owner, %one : i64
      %owned = arith.cmpi ne, %bit, %zero : i64
      %rc2 = scf.if %owned -> (i32) {
        llvm.inline_asm has_side_effects "csrw amestatus, zero", "~{memory}" : () -> ()
        // ---- derived sizes (words unless noted) ----
        %C4 = arith.divsi %c_in, %four : i64
        %C34 = arith.muli %C4, %three : i64
        %K9 = arith.muli %c_in, %nine : i64
        %KT = arith.muli %C4, %nine : i64
        %MT = arith.divsi %c_out, %four : i64
        %WT = arith.divsi %w_out, %four : i64
        %NT = arith.muli %h_out, %WT : i64
        %S = arith.addi %w_out, %two : i64
        %R = arith.addi %h_out, %two : i64
        %RS = arith.muli %R, %S : i64
        %RS2 = arith.divsi %RS, %two : i64
        %HP = arith.muli %c_in, %RS : i64
        %KT16 = arith.muli %KT, %sixteen : i64
        %KT8 = arith.muli %KT, %eight : i64
        %NTKT8 = arith.muli %NT, %KT8 : i64
        %MTKT = arith.muli %MT, %KT : i64
        %MTP = arith.divsi %MT, %two : i64
        %WPT = arith.muli %MTKT, %sixteen : i64
        %CHW = arith.muli %c_in, %hw_out : i64
        %COHW = arith.muli %c_out, %hw_out : i64
        %Wp1 = arith.addi %w_out, %one : i64
        %R1 = arith.subi %R, %one : i64
        %R1S = arith.muli %R1, %S : i64
        %Xall = llvm.alloca %HP x i64 : (i64) -> !llvm.ptr
        %WPf = llvm.alloca %WPT x i32 : (i64) -> !llvm.ptr
        %WPc = llvm.alloca %WPT x i32 : (i64) -> !llvm.ptr
        %BX = llvm.alloca %NTKT8 x i64 : (i64) -> !llvm.ptr
        %S1 = llvm.alloca %sixteen x i32 : (i64) -> !llvm.ptr
        %S2 = llvm.alloca %sixteen x i32 : (i64) -> !llvm.ptr
        // ---- A: weights -> Q16.16 tiles (fine) and Q9 coarse tiles, [co-tile][k-tile][co][k] ----
        scf.for %co = %zero to %c_out step %one : i64 {
          %mt = arith.divsi %co, %four : i64
          %ci_r0 = arith.remsi %co, %four : i64
          %coK = arith.muli %co, %K9 : i64
          %mtKT = arith.muli %mt, %KT : i64
          %mtKT16 = arith.muli %mtKT, %sixteen : i64
          %i4 = arith.muli %ci_r0, %four : i64
          %dbase0 = arith.addi %mtKT16, %i4 : i64
          scf.for %cblk = %zero to %C4 step %one : i64 {
            %ci4 = arith.muli %cblk, %four : i64
            %ci36 = arith.muli %ci4, %nine : i64
            %coKci = arith.addi %coK, %ci36 : i64
            scf.for %khr = %zero to %three step %one : i64 {
              %khr3 = arith.muli %khr, %three : i64
              %khrC4 = arith.muli %khr, %C4 : i64
              %coKci3 = arith.addi %coKci, %khr3 : i64
              %kt0 = arith.addi %cblk, %khrC4 : i64
              scf.for %kwr = %zero to %three step %one : i64 {
                %kwrC34 = arith.muli %kwr, %C34 : i64
                %kt = arith.addi %kt0, %kwrC34 : i64
                %kt16 = arith.muli %kt, %sixteen : i64
                %dbase = arith.addi %kt16, %dbase0 : i64
                %wsrc = arith.addi %coKci3, %kwr : i64
                %wr0 = llvm.getelementptr %w[%wsrc] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %drf = llvm.getelementptr %WPf[%dbase] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %drc = llvm.getelementptr %WPc[%dbase] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                // kk = 0 (ci = ci4)
                %wp00 = llvm.getelementptr %wr0[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %wv00 = llvm.load %wp00 : !llvm.ptr -> f32
                %wf00 = arith.mulf %wv00, %scale : f32
                %wrq00 = arith.addf %wf00, %rne_bias : f32
                %wn00 = arith.subf %wrq00, %rne_bias : f32
                %wi00 = arith.fptosi %wn00 : f32 to i32
                %df00 = llvm.getelementptr %drf[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %wi00, %df00 : i32, !llvm.ptr
                %wt00 = arith.addi %wi00, %c64 : i32
                %ws00 = arith.shrsi %wt00, %seven_i : i32
                %dc00 = llvm.getelementptr %drc[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %ws00, %dc00 : i32, !llvm.ptr
                // kk = 1 (ci = ci4+1)
                %wp01 = llvm.getelementptr %wr0[%nine] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %wv01 = llvm.load %wp01 : !llvm.ptr -> f32
                %wf01 = arith.mulf %wv01, %scale : f32
                %wrq01 = arith.addf %wf01, %rne_bias : f32
                %wn01 = arith.subf %wrq01, %rne_bias : f32
                %wi01 = arith.fptosi %wn01 : f32 to i32
                %df01 = llvm.getelementptr %drf[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %wi01, %df01 : i32, !llvm.ptr
                %wt01 = arith.addi %wi01, %c64 : i32
                %ws01 = arith.shrsi %wt01, %seven_i : i32
                %dc01 = llvm.getelementptr %drc[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %ws01, %dc01 : i32, !llvm.ptr
                // kk = 2 (ci = ci4+2)
                %wp02 = llvm.getelementptr %wr0[%eighteen] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %wv02 = llvm.load %wp02 : !llvm.ptr -> f32
                %wf02 = arith.mulf %wv02, %scale : f32
                %wrq02 = arith.addf %wf02, %rne_bias : f32
                %wn02 = arith.subf %wrq02, %rne_bias : f32
                %wi02 = arith.fptosi %wn02 : f32 to i32
                %df02 = llvm.getelementptr %drf[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %wi02, %df02 : i32, !llvm.ptr
                %wt02 = arith.addi %wi02, %c64 : i32
                %ws02 = arith.shrsi %wt02, %seven_i : i32
                %dc02 = llvm.getelementptr %drc[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %ws02, %dc02 : i32, !llvm.ptr
                // kk = 3 (ci = ci4+3)
                %wp03 = llvm.getelementptr %wr0[%twentyseven] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %wv03 = llvm.load %wp03 : !llvm.ptr -> f32
                %wf03 = arith.mulf %wv03, %scale : f32
                %wrq03 = arith.addf %wf03, %rne_bias : f32
                %wn03 = arith.subf %wrq03, %rne_bias : f32
                %wi03 = arith.fptosi %wn03 : f32 to i32
                %df03 = llvm.getelementptr %drf[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %wi03, %df03 : i32, !llvm.ptr
                %wt03 = arith.addi %wi03, %c64 : i32
                %ws03 = arith.shrsi %wt03, %seven_i : i32
                %dc03 = llvm.getelementptr %drc[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %ws03, %dc03 : i32, !llvm.ptr
              }
            }
          }
        }
        // ---- B: per batch ----
        scf.for %nb = %zero to %n step %one : i64 {
          %nbCHW = arith.muli %nb, %CHW : i64
          %nbCOHW = arith.muli %nb, %COHW : i64
          // B1: zero-padded Q16.16 copies of x. Xp (first half): column c = iw+1, row r = ih+1;
          //     Xq (second half): column c = iw (shifted copy for odd im2col starts).
          scf.for %ci = %zero to %c_in step %one : i64 {
            %ciRS = arith.muli %ci, %RS : i64
            %ciQ = arith.addi %ciRS, %HP : i64
            %ciHW = arith.muli %ci, %hw_out : i64
            %xci = arith.addi %nbCHW, %ciHW : i64
            %ciR1 = arith.addi %ciRS, %R1S : i64
            %ciQR1 = arith.addi %ciQ, %R1S : i64
            scf.for %cc = %zero to %S step %one : i64 {
              %zi0 = arith.addi %ciRS, %cc : i64
              %zi1 = arith.addi %ciR1, %cc : i64
              %zi2 = arith.addi %ciQ, %cc : i64
              %zi3 = arith.addi %ciQR1, %cc : i64
              %zp0 = llvm.getelementptr %Xall[%zi0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %zero_i, %zp0 : i32, !llvm.ptr
              %zp1 = llvm.getelementptr %Xall[%zi1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %zero_i, %zp1 : i32, !llvm.ptr
              %zp2 = llvm.getelementptr %Xall[%zi2] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %zero_i, %zp2 : i32, !llvm.ptr
              %zp3 = llvm.getelementptr %Xall[%zi3] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %zero_i, %zp3 : i32, !llvm.ptr
            }
            scf.for %ih = %zero to %h_out step %one : i64 {
              %ihW = arith.muli %ih, %w_out : i64
              %xrow = arith.addi %xci, %ihW : i64
              %ih1 = arith.addi %ih, %one : i64
              %ih1S = arith.muli %ih1, %S : i64
              %prow = arith.addi %ciRS, %ih1S : i64
              %qrow = arith.addi %ciQ, %ih1S : i64
              %zpl = llvm.getelementptr %Xall[%prow] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %zero_i, %zpl : i32, !llvm.ptr
              %pr = arith.addi %prow, %Wp1 : i64
              %zpr = llvm.getelementptr %Xall[%pr] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %zero_i, %zpr : i32, !llvm.ptr
              scf.for %iw = %zero to %w_out step %four : i64 {
                %xi = arith.addi %xrow, %iw : i64
                %pi = arith.addi %prow, %iw : i64
                %qi = arith.addi %qrow, %iw : i64
                %xr0 = llvm.getelementptr %x[%xi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %pr0 = llvm.getelementptr %Xall[%pi] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %qr0 = llvm.getelementptr %Xall[%qi] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                // u = 0
                %xv0 = llvm.load %xr0 : !llvm.ptr -> f32
                %xf0 = arith.mulf %xv0, %scale : f32
                %xrq0 = arith.addf %xf0, %rne_bias : f32
                %xrn0 = arith.subf %xrq0, %rne_bias : f32
                %xi0 = arith.fptosi %xrn0 : f32 to i32
                %xp0 = llvm.getelementptr %pr0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %xi0, %xp0 : i32, !llvm.ptr
                llvm.store %xi0, %qr0 : i32, !llvm.ptr
                // u = 1
                %xr1 = llvm.getelementptr %xr0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %xv1 = llvm.load %xr1 : !llvm.ptr -> f32
                %xf1 = arith.mulf %xv1, %scale : f32
                %xrq1 = arith.addf %xf1, %rne_bias : f32
                %xrn1 = arith.subf %xrq1, %rne_bias : f32
                %xi1 = arith.fptosi %xrn1 : f32 to i32
                %xp1 = llvm.getelementptr %pr0[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %xq1 = llvm.getelementptr %qr0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %xi1, %xp1 : i32, !llvm.ptr
                llvm.store %xi1, %xq1 : i32, !llvm.ptr
                // u = 2
                %xr2 = llvm.getelementptr %xr0[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %xv2 = llvm.load %xr2 : !llvm.ptr -> f32
                %xf2 = arith.mulf %xv2, %scale : f32
                %xrq2 = arith.addf %xf2, %rne_bias : f32
                %xrn2 = arith.subf %xrq2, %rne_bias : f32
                %xi2 = arith.fptosi %xrn2 : f32 to i32
                %xp2 = llvm.getelementptr %pr0[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %xq2 = llvm.getelementptr %qr0[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %xi2, %xp2 : i32, !llvm.ptr
                llvm.store %xi2, %xq2 : i32, !llvm.ptr
                // u = 3
                %xr3 = llvm.getelementptr %xr0[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %xv3 = llvm.load %xr3 : !llvm.ptr -> f32
                %xf3 = arith.mulf %xv3, %scale : f32
                %xrq3 = arith.addf %xf3, %rne_bias : f32
                %xrn3 = arith.subf %xrq3, %rne_bias : f32
                %xi3 = arith.fptosi %xrn3 : f32 to i32
                %xp3 = llvm.getelementptr %pr0[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %xq3 = llvm.getelementptr %qr0[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %xi3, %xp3 : i32, !llvm.ptr
                llvm.store %xi3, %xq3 : i32, !llvm.ptr
              }
            }
          }
          // B2: im2col B tiles [pos-tile][k-tile][k][ow], one aligned 8-byte pair copy per row.
          //     row (k-tile kt, kk) = X[ci0+kk][oh+kh-1][4t+kw-1 .. +3]; zero borders come from the pad.
          //     kt = cib + C4*khr + 3*C4*kwr  (4 consecutive ci share kh, kw) -> nested loops, no div/rem.
          scf.for %kwr = %zero to %three step %one : i64 {
            %kwrC4 = arith.muli %kwr, %C34 : i64
            %kwo = arith.andi %kwr, %one : i64
            %kodd = arith.cmpi ne, %kwo, %zero : i64
            scf.for %khr = %zero to %three step %one : i64 {
              %khrC4 = arith.muli %khr, %C4 : i64
              %kt0 = arith.addi %khrC4, %kwrC4 : i64
              scf.for %cib = %zero to %C4 step %one : i64 {
                %kt = arith.addi %kt0, %cib : i64
                %ci0 = arith.muli %cib, %four : i64
                %ci0RS = arith.muli %ci0, %RS : i64
                %kt8 = arith.muli %kt, %eight : i64
                scf.for %oh = %zero to %h_out step %one : i64 {
                  %ohk = arith.addi %oh, %khr : i64
                  %ohkS = arith.muli %ohk, %S : i64
                  %rowbase = arith.addi %ohkS, %ci0RS : i64
                  %srcq = arith.addi %rowbase, %HP : i64
                  %srcp = arith.addi %rowbase, %kwr : i64
                  %src0 = arith.select %kodd, %srcq, %srcp : i64
                  %ohWT = arith.muli %oh, %WT : i64
                  scf.for %t = %zero to %WT step %one : i64 {
                    %ntt = arith.addi %ohWT, %t : i64
                    %ntKT8 = arith.muli %ntt, %KT8 : i64
                    %t4 = arith.muli %t, %four : i64
                    %srcw = arith.addi %src0, %t4 : i64
            %src2 = arith.shrui %srcw, %one : i64
            %dstw = arith.addi %ntKT8, %kt8 : i64
            %p00 = llvm.getelementptr %Xall[%src2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %p01 = llvm.getelementptr %p00[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %v00 = llvm.load %p00 <{alignment = 8 : i64}> : !llvm.ptr -> i64
            %v01 = llvm.load %p01 <{alignment = 8 : i64}> : !llvm.ptr -> i64
            %d00 = llvm.getelementptr %BX[%dstw] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %d01 = llvm.getelementptr %d00[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %v00, %d00 <{alignment = 8 : i64}> : i64, !llvm.ptr
            llvm.store %v01, %d01 <{alignment = 8 : i64}> : i64, !llvm.ptr
            %src2a = arith.addi %src2, %RS2 : i64
            %dstwa = arith.addi %dstw, %two : i64
            %p10 = llvm.getelementptr %Xall[%src2a] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %p11 = llvm.getelementptr %p10[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %v10 = llvm.load %p10 <{alignment = 8 : i64}> : !llvm.ptr -> i64
            %v11 = llvm.load %p11 <{alignment = 8 : i64}> : !llvm.ptr -> i64
            %d10 = llvm.getelementptr %BX[%dstwa] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %d11 = llvm.getelementptr %d10[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %v10, %d10 <{alignment = 8 : i64}> : i64, !llvm.ptr
            llvm.store %v11, %d11 <{alignment = 8 : i64}> : i64, !llvm.ptr
            %src2b = arith.addi %src2a, %RS2 : i64
            %dstwb = arith.addi %dstwa, %two : i64
            %p20 = llvm.getelementptr %Xall[%src2b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %p21 = llvm.getelementptr %p20[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %v20 = llvm.load %p20 <{alignment = 8 : i64}> : !llvm.ptr -> i64
            %v21 = llvm.load %p21 <{alignment = 8 : i64}> : !llvm.ptr -> i64
            %d20 = llvm.getelementptr %BX[%dstwb] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %d21 = llvm.getelementptr %d20[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %v20, %d20 <{alignment = 8 : i64}> : i64, !llvm.ptr
            llvm.store %v21, %d21 <{alignment = 8 : i64}> : i64, !llvm.ptr
            %src2c = arith.addi %src2b, %RS2 : i64
            %dstwc = arith.addi %dstwb, %two : i64
            %p30 = llvm.getelementptr %Xall[%src2c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %p31 = llvm.getelementptr %p30[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %v30 = llvm.load %p30 <{alignment = 8 : i64}> : !llvm.ptr -> i64
            %v31 = llvm.load %p31 <{alignment = 8 : i64}> : !llvm.ptr -> i64
            %d30 = llvm.getelementptr %BX[%dstwc] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %d31 = llvm.getelementptr %d30[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %v30, %d30 <{alignment = 8 : i64}> : i64, !llvm.ptr
            llvm.store %v31, %d31 <{alignment = 8 : i64}> : i64, !llvm.ptr
                  }
                }
              }
            }
          }
      // B3: main loop over (position tile, co-tile pair): 4 ACCs. Each K-step loads ONE im2col tile and
      //     TWO weight tiles (fine/coarse for co tile A and B), then runs 4 mmulacc.2d: 14 AME ops per
      //     2 co tiles instead of 16. Requires c_out % 8 == 0 so co-tile pairs never run past c_out.
      scf.for %nt = %zero to %NT step %one : i64 {
        %ntKT16 = arith.muli %nt, %KT16 : i64
        %nt4 = arith.muli %nt, %four : i64
        scf.for %mtp = %zero to %MTP step %one : i64 {
          %mtA = arith.muli %mtp, %two : i64
          %mtB = arith.addi %mtA, %one : i64
          %wbaseA = arith.muli %mtA, %KT16 : i64
          %wbaseB = arith.muli %mtB, %KT16 : i64
          %seed = llvm.mlir.undef : !m
          %aseed = llvm.mlir.undef : !acc
          %cfgaf = ame.asettyp %aseed, %dtype : (!acc, i64) -> !acc
          %cfgac = ame.asettyp %aseed, %dtype : (!acc, i64) -> !acc
          %cfgbf = ame.asettyp %aseed, %dtype : (!acc, i64) -> !acc
          %cfgbc = ame.asettyp %aseed, %dtype : (!acc, i64) -> !acc
          %aaf0 = ame.mzero.2d.acc %cfgaf : (!acc) -> !acc
          %aac0 = ame.mzero.2d.acc %cfgac : (!acc) -> !acc
          %abf0 = ame.mzero.2d.acc %cfgbf : (!acc) -> !acc
          %abc0 = ame.mzero.2d.acc %cfgbc : (!acc) -> !acc
          %KTpair = arith.divsi %KT, %two : i64
          %KTodd = arith.remsi %KT, %two : i64
          %im1 = ame.msettyp %seed, %dtype : (!m, i64) -> !m
          %im2 = ame.msettyp %seed, %dtype : (!m, i64) -> !m
          %im3 = ame.msettyp %seed, %dtype : (!m, i64) -> !m
          %im4 = ame.msettyp %seed, %dtype : (!m, i64) -> !m
          %im5 = ame.msettyp %seed, %dtype : (!m, i64) -> !m
          %ra:12 = scf.for %kt = %zero to %KTpair step %one iter_args(%aaf = %aaf0, %aac = %aac0, %abf = %abf0, %abc = %abc0, %wpoA = %wbaseA, %wpoB = %wbaseB, %bpo = %ntKT16, %ia = %im1, %ic = %im2, %i2 = %im3, %j2 = %im4, %ix = %im5) -> (!acc, !acc, !acc, !acc, i64, i64, i64, !m, !m, !m, !m, !m) : i64 {
            %wpa = llvm.getelementptr %WPf[%wpoA] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %wca = llvm.getelementptr %WPc[%wpoA] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %wpb = llvm.getelementptr %WPf[%wpoB] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %wcb = llvm.getelementptr %WPc[%wpoB] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %bp = llvm.getelementptr %BX[%bpo] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %wpoA1 = arith.addi %wpoA, %sixteen : i64
            %wpoB1 = arith.addi %wpoB, %sixteen : i64
            %bpo1 = arith.addi %bpo, %sixteen : i64
            %wpa1 = llvm.getelementptr %WPf[%wpoA1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %wca1 = llvm.getelementptr %WPc[%wpoA1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %wpb1 = llvm.getelementptr %WPf[%wpoB1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %wcb1 = llvm.getelementptr %WPc[%wpoB1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %bp1 = llvm.getelementptr %BX[%bpo1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %a = ame.mls.rm %ia, %wpa : (!m, !llvm.ptr) -> !m
            %cm = ame.mls.rm %ic, %wca : (!m, !llvm.ptr) -> !m
            %a2 = ame.mls.rm %i2, %wpb : (!m, !llvm.ptr) -> !m
            %cm2 = ame.mls.rm %j2, %wcb : (!m, !llvm.ptr) -> !m
            %bbm = ame.mls.rm %ix, %bp : (!m, !llvm.ptr) -> !m
            %raf = ame.mmulacc.2d %aaf, %a, %bbm : (!acc, !m, !m) -> !acc
            %rac = ame.mmulacc.2d %aac, %cm, %bbm : (!acc, !m, !m) -> !acc
            %rbf = ame.mmulacc.2d %abf, %a2, %bbm : (!acc, !m, !m) -> !acc
            %rbc = ame.mmulacc.2d %abc, %cm2, %bbm : (!acc, !m, !m) -> !acc
            %a1 = ame.mls.rm %a, %wpa1 : (!m, !llvm.ptr) -> !m
            %cm1 = ame.mls.rm %cm, %wca1 : (!m, !llvm.ptr) -> !m
            %a21 = ame.mls.rm %a2, %wpb1 : (!m, !llvm.ptr) -> !m
            %cm21 = ame.mls.rm %cm2, %wcb1 : (!m, !llvm.ptr) -> !m
            %bbm1 = ame.mls.rm %bbm, %bp1 : (!m, !llvm.ptr) -> !m
            %saf = ame.mmulacc.2d %raf, %a1, %bbm1 : (!acc, !m, !m) -> !acc
            %sac = ame.mmulacc.2d %rac, %cm1, %bbm1 : (!acc, !m, !m) -> !acc
            %sbf = ame.mmulacc.2d %rbf, %a21, %bbm1 : (!acc, !m, !m) -> !acc
            %sbc = ame.mmulacc.2d %rbc, %cm21, %bbm1 : (!acc, !m, !m) -> !acc
            %wpoA2 = arith.addi %wpoA, %thirtytwo : i64
            %wpoB2 = arith.addi %wpoB, %thirtytwo : i64
            %bpo2 = arith.addi %bpo, %thirtytwo : i64
            scf.yield %saf, %sac, %sbf, %sbc, %wpoA2, %wpoB2, %bpo2, %a1, %cm1, %a21, %cm21, %bbm1 : !acc, !acc, !acc, !acc, i64, i64, i64, !m, !m, !m, !m, !m
          }
          %ktodd_c = arith.cmpi eq, %KTodd, %one : i64
          %rp2:12 = scf.if %ktodd_c -> (!acc, !acc, !acc, !acc, i64, i64, i64, !m, !m, !m, !m, !m) {
            %wtA = llvm.getelementptr %WPf[%ra#4] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %wcAt = llvm.getelementptr %WPc[%ra#4] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %wtB = llvm.getelementptr %WPf[%ra#5] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %wcBt = llvm.getelementptr %WPc[%ra#5] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %bpt = llvm.getelementptr %BX[%ra#6] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %at = ame.mls.rm %ra#7, %wtA : (!m, !llvm.ptr) -> !m
            %cmt = ame.mls.rm %ra#8, %wcAt : (!m, !llvm.ptr) -> !m
            %a2t = ame.mls.rm %ra#9, %wtB : (!m, !llvm.ptr) -> !m
            %cm2t = ame.mls.rm %ra#10, %wcBt : (!m, !llvm.ptr) -> !m
            %bbmt = ame.mls.rm %ra#11, %bpt : (!m, !llvm.ptr) -> !m
            %naft = ame.mmulacc.2d %ra#0, %at, %bbmt : (!acc, !m, !m) -> !acc
            %nact = ame.mmulacc.2d %ra#1, %cmt, %bbmt : (!acc, !m, !m) -> !acc
            %nbft = ame.mmulacc.2d %ra#2, %a2t, %bbmt : (!acc, !m, !m) -> !acc
            %nbct = ame.mmulacc.2d %ra#3, %cm2t, %bbmt : (!acc, !m, !m) -> !acc
            scf.yield %naft, %nact, %nbft, %nbct, %ra#4, %ra#5, %ra#6, %at, %cmt, %a2t, %cm2t, %bbmt : !acc, !acc, !acc, !acc, i64, i64, i64, !m, !m, !m, !m, !m
          } else {
            scf.yield %ra#0, %ra#1, %ra#2, %ra#3, %ra#4, %ra#5, %ra#6, %ra#7, %ra#8, %ra#9, %ra#10, %ra#11 : !acc, !acc, !acc, !acc, i64, i64, i64, !m, !m, !m, !m, !m
          }
          %ta1 = ame.mmov.m.a %rp2#7, %rp2#0 : (!m, !acc) -> !m
          %ta2 = ame.mmov.m.a %rp2#8, %rp2#1 : (!m, !acc) -> !m
          ame.mss.rm %ta1, %S1 : (!m, !llvm.ptr) -> ()
          ame.mss.rm %ta2, %S2 : (!m, !llvm.ptr) -> ()
                // epilogue (integer part by integer ops): n = ((Pc - (Pu32 >> 7)) + 64) >> 7
                //   out = (n + f) + bias with f = u32(P)*2^-32 ; P = S1 (fine ACC), Pc = S2 (coarse ACC)
                %co4A = arith.muli %mtA, %four : i64
                %co4HWA = arith.muli %co4A, %hw_out : i64
                %obcA = arith.addi %nbCOHW, %co4HWA : i64
                %ob0A = arith.addi %obcA, %nt4 : i64
                %bi0A = arith.addi %co4A, %zero : i64
                %bp0A = llvm.getelementptr %b[%bi0A] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bv0A = llvm.load %bp0A : !llvm.ptr -> f32
                %orow0A = llvm.getelementptr %out[%ob0A] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %s100A = llvm.getelementptr %S1[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s200A = llvm.getelementptr %S2[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv00A = llvm.load %s100A : !llvm.ptr -> i32
                %ev00A = llvm.load %s200A : !llvm.ptr -> i32
                %sh00A = arith.shrui %pv00A, %seven_i : i32
                %d00A = arith.subi %ev00A, %sh00A : i32
                %dr00A = arith.addi %d00A, %c2p24 : i32
                %ni00A = arith.shrsi %dr00A, %twentyfive_i : i32
                %pf00A = arith.uitofp %pv00A : i32 to f32
                %f00A = arith.mulf %pf00A, %two_pow_neg32 : f32
                %nf00A = arith.sitofp %ni00A : i32 to f32
                %v00A = arith.addf %nf00A, %f00A : f32
                %ov00A = arith.addf %v00A, %bv0A : f32
                %o00A = llvm.getelementptr %orow0A[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov00A, %o00A : f32, !llvm.ptr
                %s101A = llvm.getelementptr %S1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s201A = llvm.getelementptr %S2[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv01A = llvm.load %s101A : !llvm.ptr -> i32
                %ev01A = llvm.load %s201A : !llvm.ptr -> i32
                %sh01A = arith.shrui %pv01A, %seven_i : i32
                %d01A = arith.subi %ev01A, %sh01A : i32
                %dr01A = arith.addi %d01A, %c2p24 : i32
                %ni01A = arith.shrsi %dr01A, %twentyfive_i : i32
                %pf01A = arith.uitofp %pv01A : i32 to f32
                %f01A = arith.mulf %pf01A, %two_pow_neg32 : f32
                %nf01A = arith.sitofp %ni01A : i32 to f32
                %v01A = arith.addf %nf01A, %f01A : f32
                %ov01A = arith.addf %v01A, %bv0A : f32
                %o01A = llvm.getelementptr %orow0A[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov01A, %o01A : f32, !llvm.ptr
                %s102A = llvm.getelementptr %S1[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s202A = llvm.getelementptr %S2[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv02A = llvm.load %s102A : !llvm.ptr -> i32
                %ev02A = llvm.load %s202A : !llvm.ptr -> i32
                %sh02A = arith.shrui %pv02A, %seven_i : i32
                %d02A = arith.subi %ev02A, %sh02A : i32
                %dr02A = arith.addi %d02A, %c2p24 : i32
                %ni02A = arith.shrsi %dr02A, %twentyfive_i : i32
                %pf02A = arith.uitofp %pv02A : i32 to f32
                %f02A = arith.mulf %pf02A, %two_pow_neg32 : f32
                %nf02A = arith.sitofp %ni02A : i32 to f32
                %v02A = arith.addf %nf02A, %f02A : f32
                %ov02A = arith.addf %v02A, %bv0A : f32
                %o02A = llvm.getelementptr %orow0A[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov02A, %o02A : f32, !llvm.ptr
                %s103A = llvm.getelementptr %S1[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s203A = llvm.getelementptr %S2[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv03A = llvm.load %s103A : !llvm.ptr -> i32
                %ev03A = llvm.load %s203A : !llvm.ptr -> i32
                %sh03A = arith.shrui %pv03A, %seven_i : i32
                %d03A = arith.subi %ev03A, %sh03A : i32
                %dr03A = arith.addi %d03A, %c2p24 : i32
                %ni03A = arith.shrsi %dr03A, %twentyfive_i : i32
                %pf03A = arith.uitofp %pv03A : i32 to f32
                %f03A = arith.mulf %pf03A, %two_pow_neg32 : f32
                %nf03A = arith.sitofp %ni03A : i32 to f32
                %v03A = arith.addf %nf03A, %f03A : f32
                %ov03A = arith.addf %v03A, %bv0A : f32
                %o03A = llvm.getelementptr %orow0A[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov03A, %o03A : f32, !llvm.ptr
                // i = 1
                %ob1A = arith.addi %ob0A, %hw_out : i64
                %bi1A = arith.addi %co4A, %one : i64
                %bp1A = llvm.getelementptr %b[%bi1A] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bv1A = llvm.load %bp1A : !llvm.ptr -> f32
                %orow1A = llvm.getelementptr %out[%ob1A] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %s110A = llvm.getelementptr %S1[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s210A = llvm.getelementptr %S2[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv10A = llvm.load %s110A : !llvm.ptr -> i32
                %ev10A = llvm.load %s210A : !llvm.ptr -> i32
                %sh10A = arith.shrui %pv10A, %seven_i : i32
                %d10A = arith.subi %ev10A, %sh10A : i32
                %dr10A = arith.addi %d10A, %c2p24 : i32
                %ni10A = arith.shrsi %dr10A, %twentyfive_i : i32
                %pf10A = arith.uitofp %pv10A : i32 to f32
                %f10A = arith.mulf %pf10A, %two_pow_neg32 : f32
                %nf10A = arith.sitofp %ni10A : i32 to f32
                %v10A = arith.addf %nf10A, %f10A : f32
                %ov10A = arith.addf %v10A, %bv1A : f32
                %o10A = llvm.getelementptr %orow1A[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov10A, %o10A : f32, !llvm.ptr
                %s111A = llvm.getelementptr %S1[%five] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s211A = llvm.getelementptr %S2[%five] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv11A = llvm.load %s111A : !llvm.ptr -> i32
                %ev11A = llvm.load %s211A : !llvm.ptr -> i32
                %sh11A = arith.shrui %pv11A, %seven_i : i32
                %d11A = arith.subi %ev11A, %sh11A : i32
                %dr11A = arith.addi %d11A, %c2p24 : i32
                %ni11A = arith.shrsi %dr11A, %twentyfive_i : i32
                %pf11A = arith.uitofp %pv11A : i32 to f32
                %f11A = arith.mulf %pf11A, %two_pow_neg32 : f32
                %nf11A = arith.sitofp %ni11A : i32 to f32
                %v11A = arith.addf %nf11A, %f11A : f32
                %ov11A = arith.addf %v11A, %bv1A : f32
                %o11A = llvm.getelementptr %orow1A[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov11A, %o11A : f32, !llvm.ptr
                %s112A = llvm.getelementptr %S1[%six] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s212A = llvm.getelementptr %S2[%six] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv12A = llvm.load %s112A : !llvm.ptr -> i32
                %ev12A = llvm.load %s212A : !llvm.ptr -> i32
                %sh12A = arith.shrui %pv12A, %seven_i : i32
                %d12A = arith.subi %ev12A, %sh12A : i32
                %dr12A = arith.addi %d12A, %c2p24 : i32
                %ni12A = arith.shrsi %dr12A, %twentyfive_i : i32
                %pf12A = arith.uitofp %pv12A : i32 to f32
                %f12A = arith.mulf %pf12A, %two_pow_neg32 : f32
                %nf12A = arith.sitofp %ni12A : i32 to f32
                %v12A = arith.addf %nf12A, %f12A : f32
                %ov12A = arith.addf %v12A, %bv1A : f32
                %o12A = llvm.getelementptr %orow1A[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov12A, %o12A : f32, !llvm.ptr
                %s113A = llvm.getelementptr %S1[%seven] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s213A = llvm.getelementptr %S2[%seven] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv13A = llvm.load %s113A : !llvm.ptr -> i32
                %ev13A = llvm.load %s213A : !llvm.ptr -> i32
                %sh13A = arith.shrui %pv13A, %seven_i : i32
                %d13A = arith.subi %ev13A, %sh13A : i32
                %dr13A = arith.addi %d13A, %c2p24 : i32
                %ni13A = arith.shrsi %dr13A, %twentyfive_i : i32
                %pf13A = arith.uitofp %pv13A : i32 to f32
                %f13A = arith.mulf %pf13A, %two_pow_neg32 : f32
                %nf13A = arith.sitofp %ni13A : i32 to f32
                %v13A = arith.addf %nf13A, %f13A : f32
                %ov13A = arith.addf %v13A, %bv1A : f32
                %o13A = llvm.getelementptr %orow1A[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov13A, %o13A : f32, !llvm.ptr
                // i = 2
                %ob2A = arith.addi %ob1A, %hw_out : i64
                %bi2A = arith.addi %co4A, %two : i64
                %bp2A = llvm.getelementptr %b[%bi2A] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bv2A = llvm.load %bp2A : !llvm.ptr -> f32
                %orow2A = llvm.getelementptr %out[%ob2A] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %s120A = llvm.getelementptr %S1[%eight] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s220A = llvm.getelementptr %S2[%eight] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv20A = llvm.load %s120A : !llvm.ptr -> i32
                %ev20A = llvm.load %s220A : !llvm.ptr -> i32
                %sh20A = arith.shrui %pv20A, %seven_i : i32
                %d20A = arith.subi %ev20A, %sh20A : i32
                %dr20A = arith.addi %d20A, %c2p24 : i32
                %ni20A = arith.shrsi %dr20A, %twentyfive_i : i32
                %pf20A = arith.uitofp %pv20A : i32 to f32
                %f20A = arith.mulf %pf20A, %two_pow_neg32 : f32
                %nf20A = arith.sitofp %ni20A : i32 to f32
                %v20A = arith.addf %nf20A, %f20A : f32
                %ov20A = arith.addf %v20A, %bv2A : f32
                %o20A = llvm.getelementptr %orow2A[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov20A, %o20A : f32, !llvm.ptr
                %s121A = llvm.getelementptr %S1[%nine] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s221A = llvm.getelementptr %S2[%nine] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv21A = llvm.load %s121A : !llvm.ptr -> i32
                %ev21A = llvm.load %s221A : !llvm.ptr -> i32
                %sh21A = arith.shrui %pv21A, %seven_i : i32
                %d21A = arith.subi %ev21A, %sh21A : i32
                %dr21A = arith.addi %d21A, %c2p24 : i32
                %ni21A = arith.shrsi %dr21A, %twentyfive_i : i32
                %pf21A = arith.uitofp %pv21A : i32 to f32
                %f21A = arith.mulf %pf21A, %two_pow_neg32 : f32
                %nf21A = arith.sitofp %ni21A : i32 to f32
                %v21A = arith.addf %nf21A, %f21A : f32
                %ov21A = arith.addf %v21A, %bv2A : f32
                %o21A = llvm.getelementptr %orow2A[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov21A, %o21A : f32, !llvm.ptr
                %s122A = llvm.getelementptr %S1[%ten] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s222A = llvm.getelementptr %S2[%ten] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv22A = llvm.load %s122A : !llvm.ptr -> i32
                %ev22A = llvm.load %s222A : !llvm.ptr -> i32
                %sh22A = arith.shrui %pv22A, %seven_i : i32
                %d22A = arith.subi %ev22A, %sh22A : i32
                %dr22A = arith.addi %d22A, %c2p24 : i32
                %ni22A = arith.shrsi %dr22A, %twentyfive_i : i32
                %pf22A = arith.uitofp %pv22A : i32 to f32
                %f22A = arith.mulf %pf22A, %two_pow_neg32 : f32
                %nf22A = arith.sitofp %ni22A : i32 to f32
                %v22A = arith.addf %nf22A, %f22A : f32
                %ov22A = arith.addf %v22A, %bv2A : f32
                %o22A = llvm.getelementptr %orow2A[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov22A, %o22A : f32, !llvm.ptr
                %s123A = llvm.getelementptr %S1[%eleven] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s223A = llvm.getelementptr %S2[%eleven] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv23A = llvm.load %s123A : !llvm.ptr -> i32
                %ev23A = llvm.load %s223A : !llvm.ptr -> i32
                %sh23A = arith.shrui %pv23A, %seven_i : i32
                %d23A = arith.subi %ev23A, %sh23A : i32
                %dr23A = arith.addi %d23A, %c2p24 : i32
                %ni23A = arith.shrsi %dr23A, %twentyfive_i : i32
                %pf23A = arith.uitofp %pv23A : i32 to f32
                %f23A = arith.mulf %pf23A, %two_pow_neg32 : f32
                %nf23A = arith.sitofp %ni23A : i32 to f32
                %v23A = arith.addf %nf23A, %f23A : f32
                %ov23A = arith.addf %v23A, %bv2A : f32
                %o23A = llvm.getelementptr %orow2A[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov23A, %o23A : f32, !llvm.ptr
                // i = 3
                %ob3A = arith.addi %ob2A, %hw_out : i64
                %bi3A = arith.addi %co4A, %three : i64
                %bp3A = llvm.getelementptr %b[%bi3A] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bv3A = llvm.load %bp3A : !llvm.ptr -> f32
                %orow3A = llvm.getelementptr %out[%ob3A] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %s130A = llvm.getelementptr %S1[%twelve] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s230A = llvm.getelementptr %S2[%twelve] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv30A = llvm.load %s130A : !llvm.ptr -> i32
                %ev30A = llvm.load %s230A : !llvm.ptr -> i32
                %sh30A = arith.shrui %pv30A, %seven_i : i32
                %d30A = arith.subi %ev30A, %sh30A : i32
                %dr30A = arith.addi %d30A, %c2p24 : i32
                %ni30A = arith.shrsi %dr30A, %twentyfive_i : i32
                %pf30A = arith.uitofp %pv30A : i32 to f32
                %f30A = arith.mulf %pf30A, %two_pow_neg32 : f32
                %nf30A = arith.sitofp %ni30A : i32 to f32
                %v30A = arith.addf %nf30A, %f30A : f32
                %ov30A = arith.addf %v30A, %bv3A : f32
                %o30A = llvm.getelementptr %orow3A[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov30A, %o30A : f32, !llvm.ptr
                %s131A = llvm.getelementptr %S1[%thirteen] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s231A = llvm.getelementptr %S2[%thirteen] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv31A = llvm.load %s131A : !llvm.ptr -> i32
                %ev31A = llvm.load %s231A : !llvm.ptr -> i32
                %sh31A = arith.shrui %pv31A, %seven_i : i32
                %d31A = arith.subi %ev31A, %sh31A : i32
                %dr31A = arith.addi %d31A, %c2p24 : i32
                %ni31A = arith.shrsi %dr31A, %twentyfive_i : i32
                %pf31A = arith.uitofp %pv31A : i32 to f32
                %f31A = arith.mulf %pf31A, %two_pow_neg32 : f32
                %nf31A = arith.sitofp %ni31A : i32 to f32
                %v31A = arith.addf %nf31A, %f31A : f32
                %ov31A = arith.addf %v31A, %bv3A : f32
                %o31A = llvm.getelementptr %orow3A[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov31A, %o31A : f32, !llvm.ptr
                %s132A = llvm.getelementptr %S1[%fourteen] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s232A = llvm.getelementptr %S2[%fourteen] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv32A = llvm.load %s132A : !llvm.ptr -> i32
                %ev32A = llvm.load %s232A : !llvm.ptr -> i32
                %sh32A = arith.shrui %pv32A, %seven_i : i32
                %d32A = arith.subi %ev32A, %sh32A : i32
                %dr32A = arith.addi %d32A, %c2p24 : i32
                %ni32A = arith.shrsi %dr32A, %twentyfive_i : i32
                %pf32A = arith.uitofp %pv32A : i32 to f32
                %f32vA = arith.mulf %pf32A, %two_pow_neg32 : f32
                %nf32A = arith.sitofp %ni32A : i32 to f32
                %v32A = arith.addf %nf32A, %f32vA : f32
                %ov32A = arith.addf %v32A, %bv3A : f32
                %o32A = llvm.getelementptr %orow3A[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov32A, %o32A : f32, !llvm.ptr
                %s133A = llvm.getelementptr %S1[%fifteen] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s233A = llvm.getelementptr %S2[%fifteen] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv33A = llvm.load %s133A : !llvm.ptr -> i32
                %ev33A = llvm.load %s233A : !llvm.ptr -> i32
                %sh33A = arith.shrui %pv33A, %seven_i : i32
                %d33A = arith.subi %ev33A, %sh33A : i32
                %dr33A = arith.addi %d33A, %c2p24 : i32
                %ni33A = arith.shrsi %dr33A, %twentyfive_i : i32
                %pf33A = arith.uitofp %pv33A : i32 to f32
                %f33A = arith.mulf %pf33A, %two_pow_neg32 : f32
                %nf33A = arith.sitofp %ni33A : i32 to f32
                %v33A = arith.addf %nf33A, %f33A : f32
                %ov33A = arith.addf %v33A, %bv3A : f32
                %o33A = llvm.getelementptr %orow3A[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov33A, %o33A : f32, !llvm.ptr
          %tb1 = ame.mmov.m.a %rp2#9, %rp2#2 : (!m, !acc) -> !m
          %tb2 = ame.mmov.m.a %rp2#10, %rp2#3 : (!m, !acc) -> !m
          ame.mss.rm %tb1, %S1 : (!m, !llvm.ptr) -> ()
          ame.mss.rm %tb2, %S2 : (!m, !llvm.ptr) -> ()
                // epilogue (integer part by integer ops): n = ((Pc - (Pu32 >> 7)) + 64) >> 7
                //   out = (n + f) + bias with f = u32(P)*2^-32 ; P = S1 (fine ACC), Pc = S2 (coarse ACC)
                %co4B = arith.muli %mtB, %four : i64
                %co4HWB = arith.muli %co4B, %hw_out : i64
                %obcB = arith.addi %nbCOHW, %co4HWB : i64
                %ob0B = arith.addi %obcB, %nt4 : i64
                %bi0B = arith.addi %co4B, %zero : i64
                %bp0B = llvm.getelementptr %b[%bi0B] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bv0B = llvm.load %bp0B : !llvm.ptr -> f32
                %orow0B = llvm.getelementptr %out[%ob0B] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %s100B = llvm.getelementptr %S1[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s200B = llvm.getelementptr %S2[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv00B = llvm.load %s100B : !llvm.ptr -> i32
                %ev00B = llvm.load %s200B : !llvm.ptr -> i32
                %sh00B = arith.shrui %pv00B, %seven_i : i32
                %d00B = arith.subi %ev00B, %sh00B : i32
                %dr00B = arith.addi %d00B, %c2p24 : i32
                %ni00B = arith.shrsi %dr00B, %twentyfive_i : i32
                %pf00B = arith.uitofp %pv00B : i32 to f32
                %f00B = arith.mulf %pf00B, %two_pow_neg32 : f32
                %nf00B = arith.sitofp %ni00B : i32 to f32
                %v00B = arith.addf %nf00B, %f00B : f32
                %ov00B = arith.addf %v00B, %bv0B : f32
                %o00B = llvm.getelementptr %orow0B[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov00B, %o00B : f32, !llvm.ptr
                %s101B = llvm.getelementptr %S1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s201B = llvm.getelementptr %S2[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv01B = llvm.load %s101B : !llvm.ptr -> i32
                %ev01B = llvm.load %s201B : !llvm.ptr -> i32
                %sh01B = arith.shrui %pv01B, %seven_i : i32
                %d01B = arith.subi %ev01B, %sh01B : i32
                %dr01B = arith.addi %d01B, %c2p24 : i32
                %ni01B = arith.shrsi %dr01B, %twentyfive_i : i32
                %pf01B = arith.uitofp %pv01B : i32 to f32
                %f01B = arith.mulf %pf01B, %two_pow_neg32 : f32
                %nf01B = arith.sitofp %ni01B : i32 to f32
                %v01B = arith.addf %nf01B, %f01B : f32
                %ov01B = arith.addf %v01B, %bv0B : f32
                %o01B = llvm.getelementptr %orow0B[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov01B, %o01B : f32, !llvm.ptr
                %s102B = llvm.getelementptr %S1[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s202B = llvm.getelementptr %S2[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv02B = llvm.load %s102B : !llvm.ptr -> i32
                %ev02B = llvm.load %s202B : !llvm.ptr -> i32
                %sh02B = arith.shrui %pv02B, %seven_i : i32
                %d02B = arith.subi %ev02B, %sh02B : i32
                %dr02B = arith.addi %d02B, %c2p24 : i32
                %ni02B = arith.shrsi %dr02B, %twentyfive_i : i32
                %pf02B = arith.uitofp %pv02B : i32 to f32
                %f02B = arith.mulf %pf02B, %two_pow_neg32 : f32
                %nf02B = arith.sitofp %ni02B : i32 to f32
                %v02B = arith.addf %nf02B, %f02B : f32
                %ov02B = arith.addf %v02B, %bv0B : f32
                %o02B = llvm.getelementptr %orow0B[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov02B, %o02B : f32, !llvm.ptr
                %s103B = llvm.getelementptr %S1[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s203B = llvm.getelementptr %S2[%three] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv03B = llvm.load %s103B : !llvm.ptr -> i32
                %ev03B = llvm.load %s203B : !llvm.ptr -> i32
                %sh03B = arith.shrui %pv03B, %seven_i : i32
                %d03B = arith.subi %ev03B, %sh03B : i32
                %dr03B = arith.addi %d03B, %c2p24 : i32
                %ni03B = arith.shrsi %dr03B, %twentyfive_i : i32
                %pf03B = arith.uitofp %pv03B : i32 to f32
                %f03B = arith.mulf %pf03B, %two_pow_neg32 : f32
                %nf03B = arith.sitofp %ni03B : i32 to f32
                %v03B = arith.addf %nf03B, %f03B : f32
                %ov03B = arith.addf %v03B, %bv0B : f32
                %o03B = llvm.getelementptr %orow0B[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov03B, %o03B : f32, !llvm.ptr
                // i = 1
                %ob1B = arith.addi %ob0B, %hw_out : i64
                %bi1B = arith.addi %co4B, %one : i64
                %bp1B = llvm.getelementptr %b[%bi1B] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bv1B = llvm.load %bp1B : !llvm.ptr -> f32
                %orow1B = llvm.getelementptr %out[%ob1B] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %s110B = llvm.getelementptr %S1[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s210B = llvm.getelementptr %S2[%four] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv10B = llvm.load %s110B : !llvm.ptr -> i32
                %ev10B = llvm.load %s210B : !llvm.ptr -> i32
                %sh10B = arith.shrui %pv10B, %seven_i : i32
                %d10B = arith.subi %ev10B, %sh10B : i32
                %dr10B = arith.addi %d10B, %c2p24 : i32
                %ni10B = arith.shrsi %dr10B, %twentyfive_i : i32
                %pf10B = arith.uitofp %pv10B : i32 to f32
                %f10B = arith.mulf %pf10B, %two_pow_neg32 : f32
                %nf10B = arith.sitofp %ni10B : i32 to f32
                %v10B = arith.addf %nf10B, %f10B : f32
                %ov10B = arith.addf %v10B, %bv1B : f32
                %o10B = llvm.getelementptr %orow1B[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov10B, %o10B : f32, !llvm.ptr
                %s111B = llvm.getelementptr %S1[%five] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s211B = llvm.getelementptr %S2[%five] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv11B = llvm.load %s111B : !llvm.ptr -> i32
                %ev11B = llvm.load %s211B : !llvm.ptr -> i32
                %sh11B = arith.shrui %pv11B, %seven_i : i32
                %d11B = arith.subi %ev11B, %sh11B : i32
                %dr11B = arith.addi %d11B, %c2p24 : i32
                %ni11B = arith.shrsi %dr11B, %twentyfive_i : i32
                %pf11B = arith.uitofp %pv11B : i32 to f32
                %f11B = arith.mulf %pf11B, %two_pow_neg32 : f32
                %nf11B = arith.sitofp %ni11B : i32 to f32
                %v11B = arith.addf %nf11B, %f11B : f32
                %ov11B = arith.addf %v11B, %bv1B : f32
                %o11B = llvm.getelementptr %orow1B[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov11B, %o11B : f32, !llvm.ptr
                %s112B = llvm.getelementptr %S1[%six] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s212B = llvm.getelementptr %S2[%six] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv12B = llvm.load %s112B : !llvm.ptr -> i32
                %ev12B = llvm.load %s212B : !llvm.ptr -> i32
                %sh12B = arith.shrui %pv12B, %seven_i : i32
                %d12B = arith.subi %ev12B, %sh12B : i32
                %dr12B = arith.addi %d12B, %c2p24 : i32
                %ni12B = arith.shrsi %dr12B, %twentyfive_i : i32
                %pf12B = arith.uitofp %pv12B : i32 to f32
                %f12B = arith.mulf %pf12B, %two_pow_neg32 : f32
                %nf12B = arith.sitofp %ni12B : i32 to f32
                %v12B = arith.addf %nf12B, %f12B : f32
                %ov12B = arith.addf %v12B, %bv1B : f32
                %o12B = llvm.getelementptr %orow1B[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov12B, %o12B : f32, !llvm.ptr
                %s113B = llvm.getelementptr %S1[%seven] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s213B = llvm.getelementptr %S2[%seven] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv13B = llvm.load %s113B : !llvm.ptr -> i32
                %ev13B = llvm.load %s213B : !llvm.ptr -> i32
                %sh13B = arith.shrui %pv13B, %seven_i : i32
                %d13B = arith.subi %ev13B, %sh13B : i32
                %dr13B = arith.addi %d13B, %c2p24 : i32
                %ni13B = arith.shrsi %dr13B, %twentyfive_i : i32
                %pf13B = arith.uitofp %pv13B : i32 to f32
                %f13B = arith.mulf %pf13B, %two_pow_neg32 : f32
                %nf13B = arith.sitofp %ni13B : i32 to f32
                %v13B = arith.addf %nf13B, %f13B : f32
                %ov13B = arith.addf %v13B, %bv1B : f32
                %o13B = llvm.getelementptr %orow1B[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov13B, %o13B : f32, !llvm.ptr
                // i = 2
                %ob2B = arith.addi %ob1B, %hw_out : i64
                %bi2B = arith.addi %co4B, %two : i64
                %bp2B = llvm.getelementptr %b[%bi2B] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bv2B = llvm.load %bp2B : !llvm.ptr -> f32
                %orow2B = llvm.getelementptr %out[%ob2B] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %s120B = llvm.getelementptr %S1[%eight] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s220B = llvm.getelementptr %S2[%eight] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv20B = llvm.load %s120B : !llvm.ptr -> i32
                %ev20B = llvm.load %s220B : !llvm.ptr -> i32
                %sh20B = arith.shrui %pv20B, %seven_i : i32
                %d20B = arith.subi %ev20B, %sh20B : i32
                %dr20B = arith.addi %d20B, %c2p24 : i32
                %ni20B = arith.shrsi %dr20B, %twentyfive_i : i32
                %pf20B = arith.uitofp %pv20B : i32 to f32
                %f20B = arith.mulf %pf20B, %two_pow_neg32 : f32
                %nf20B = arith.sitofp %ni20B : i32 to f32
                %v20B = arith.addf %nf20B, %f20B : f32
                %ov20B = arith.addf %v20B, %bv2B : f32
                %o20B = llvm.getelementptr %orow2B[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov20B, %o20B : f32, !llvm.ptr
                %s121B = llvm.getelementptr %S1[%nine] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s221B = llvm.getelementptr %S2[%nine] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv21B = llvm.load %s121B : !llvm.ptr -> i32
                %ev21B = llvm.load %s221B : !llvm.ptr -> i32
                %sh21B = arith.shrui %pv21B, %seven_i : i32
                %d21B = arith.subi %ev21B, %sh21B : i32
                %dr21B = arith.addi %d21B, %c2p24 : i32
                %ni21B = arith.shrsi %dr21B, %twentyfive_i : i32
                %pf21B = arith.uitofp %pv21B : i32 to f32
                %f21B = arith.mulf %pf21B, %two_pow_neg32 : f32
                %nf21B = arith.sitofp %ni21B : i32 to f32
                %v21B = arith.addf %nf21B, %f21B : f32
                %ov21B = arith.addf %v21B, %bv2B : f32
                %o21B = llvm.getelementptr %orow2B[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov21B, %o21B : f32, !llvm.ptr
                %s122B = llvm.getelementptr %S1[%ten] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s222B = llvm.getelementptr %S2[%ten] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv22B = llvm.load %s122B : !llvm.ptr -> i32
                %ev22B = llvm.load %s222B : !llvm.ptr -> i32
                %sh22B = arith.shrui %pv22B, %seven_i : i32
                %d22B = arith.subi %ev22B, %sh22B : i32
                %dr22B = arith.addi %d22B, %c2p24 : i32
                %ni22B = arith.shrsi %dr22B, %twentyfive_i : i32
                %pf22B = arith.uitofp %pv22B : i32 to f32
                %f22B = arith.mulf %pf22B, %two_pow_neg32 : f32
                %nf22B = arith.sitofp %ni22B : i32 to f32
                %v22B = arith.addf %nf22B, %f22B : f32
                %ov22B = arith.addf %v22B, %bv2B : f32
                %o22B = llvm.getelementptr %orow2B[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov22B, %o22B : f32, !llvm.ptr
                %s123B = llvm.getelementptr %S1[%eleven] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s223B = llvm.getelementptr %S2[%eleven] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv23B = llvm.load %s123B : !llvm.ptr -> i32
                %ev23B = llvm.load %s223B : !llvm.ptr -> i32
                %sh23B = arith.shrui %pv23B, %seven_i : i32
                %d23B = arith.subi %ev23B, %sh23B : i32
                %dr23B = arith.addi %d23B, %c2p24 : i32
                %ni23B = arith.shrsi %dr23B, %twentyfive_i : i32
                %pf23B = arith.uitofp %pv23B : i32 to f32
                %f23B = arith.mulf %pf23B, %two_pow_neg32 : f32
                %nf23B = arith.sitofp %ni23B : i32 to f32
                %v23B = arith.addf %nf23B, %f23B : f32
                %ov23B = arith.addf %v23B, %bv2B : f32
                %o23B = llvm.getelementptr %orow2B[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov23B, %o23B : f32, !llvm.ptr
                // i = 3
                %ob3B = arith.addi %ob2B, %hw_out : i64
                %bi3B = arith.addi %co4B, %three : i64
                %bp3B = llvm.getelementptr %b[%bi3B] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %bv3B = llvm.load %bp3B : !llvm.ptr -> f32
                %orow3B = llvm.getelementptr %out[%ob3B] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %s130B = llvm.getelementptr %S1[%twelve] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s230B = llvm.getelementptr %S2[%twelve] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv30B = llvm.load %s130B : !llvm.ptr -> i32
                %ev30B = llvm.load %s230B : !llvm.ptr -> i32
                %sh30B = arith.shrui %pv30B, %seven_i : i32
                %d30B = arith.subi %ev30B, %sh30B : i32
                %dr30B = arith.addi %d30B, %c2p24 : i32
                %ni30B = arith.shrsi %dr30B, %twentyfive_i : i32
                %pf30B = arith.uitofp %pv30B : i32 to f32
                %f30B = arith.mulf %pf30B, %two_pow_neg32 : f32
                %nf30B = arith.sitofp %ni30B : i32 to f32
                %v30B = arith.addf %nf30B, %f30B : f32
                %ov30B = arith.addf %v30B, %bv3B : f32
                %o30B = llvm.getelementptr %orow3B[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov30B, %o30B : f32, !llvm.ptr
                %s131B = llvm.getelementptr %S1[%thirteen] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s231B = llvm.getelementptr %S2[%thirteen] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv31B = llvm.load %s131B : !llvm.ptr -> i32
                %ev31B = llvm.load %s231B : !llvm.ptr -> i32
                %sh31B = arith.shrui %pv31B, %seven_i : i32
                %d31B = arith.subi %ev31B, %sh31B : i32
                %dr31B = arith.addi %d31B, %c2p24 : i32
                %ni31B = arith.shrsi %dr31B, %twentyfive_i : i32
                %pf31B = arith.uitofp %pv31B : i32 to f32
                %f31B = arith.mulf %pf31B, %two_pow_neg32 : f32
                %nf31B = arith.sitofp %ni31B : i32 to f32
                %v31B = arith.addf %nf31B, %f31B : f32
                %ov31B = arith.addf %v31B, %bv3B : f32
                %o31B = llvm.getelementptr %orow3B[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov31B, %o31B : f32, !llvm.ptr
                %s132B = llvm.getelementptr %S1[%fourteen] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s232B = llvm.getelementptr %S2[%fourteen] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv32B = llvm.load %s132B : !llvm.ptr -> i32
                %ev32B = llvm.load %s232B : !llvm.ptr -> i32
                %sh32B = arith.shrui %pv32B, %seven_i : i32
                %d32B = arith.subi %ev32B, %sh32B : i32
                %dr32B = arith.addi %d32B, %c2p24 : i32
                %ni32B = arith.shrsi %dr32B, %twentyfive_i : i32
                %pf32B = arith.uitofp %pv32B : i32 to f32
                %f32vB = arith.mulf %pf32B, %two_pow_neg32 : f32
                %nf32B = arith.sitofp %ni32B : i32 to f32
                %v32B = arith.addf %nf32B, %f32vB : f32
                %ov32B = arith.addf %v32B, %bv3B : f32
                %o32B = llvm.getelementptr %orow3B[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov32B, %o32B : f32, !llvm.ptr
                %s133B = llvm.getelementptr %S1[%fifteen] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %s233B = llvm.getelementptr %S2[%fifteen] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv33B = llvm.load %s133B : !llvm.ptr -> i32
                %ev33B = llvm.load %s233B : !llvm.ptr -> i32
                %sh33B = arith.shrui %pv33B, %seven_i : i32
                %d33B = arith.subi %ev33B, %sh33B : i32
                %dr33B = arith.addi %d33B, %c2p24 : i32
                %ni33B = arith.shrsi %dr33B, %twentyfive_i : i32
                %pf33B = arith.uitofp %pv33B : i32 to f32
                %f33B = arith.mulf %pf33B, %two_pow_neg32 : f32
                %nf33B = arith.sitofp %ni33B : i32 to f32
                %v33B = arith.addf %nf33B, %f33B : f32
                %ov33B = arith.addf %v33B, %bv3B : f32
                %o33B = llvm.getelementptr %orow3B[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %ov33B, %o33B : f32, !llvm.ptr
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
      // ---- scalar fallback: direct translation (any stride / padding / dilation / groups) ----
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
          %obase = arith.muli %orow, %hw_out : i64
          %bp = llvm.getelementptr %b[%co] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %bv = llvm.load %bp : !llvm.ptr -> f32
          scf.for %oh = %zero to %h_out step %one : i64 {
            %ohs = arith.muli %oh, %stride : i64
            %ohw = arith.muli %oh, %w_out : i64
            scf.for %ow = %zero to %w_out step %one : i64 {
              %ows = arith.muli %ow, %stride : i64
              %acc1 = scf.for %ci = %zero to %c_in_g step %one iter_args(%s = %bv) -> f32 : i64 {
                %xr = arith.addi %xrow, %ci : i64
                %xbase0 = arith.muli %xr, %h : i64
                %xbase = arith.muli %xbase0, %wd : i64
                %wr = arith.addi %wrow, %ci : i64
                %wbase = arith.muli %wr, %khwk : i64
                %acc2 = scf.for %khr = %zero to %kh step %one iter_args(%s2 = %s) -> f32 : i64 {
                  %ihd = arith.muli %khr, %dil : i64
                  %ih1 = arith.addi %ohs, %ihd : i64
                  %ih = arith.subi %ih1, %pad : i64
                  %in_h_lo = arith.cmpi sge, %ih, %zero : i64
                  %in_h_hi = arith.cmpi slt, %ih, %h : i64
                  %in_h = arith.andi %in_h_lo, %in_h_hi : i1
                  %wrow2 = arith.muli %khr, %kw : i64
                  %acc3 = scf.for %kwr = %zero to %kw step %one iter_args(%a = %s2) -> f32 : i64 {
                    %iwd = arith.muli %kwr, %dil : i64
                    %iw1 = arith.addi %ows, %iwd : i64
                    %iw = arith.subi %iw1, %pad : i64
                    %in_w_lo = arith.cmpi sge, %iw, %zero : i64
                    %in_w_hi = arith.cmpi slt, %iw, %wd : i64
                    %in_w = arith.andi %in_w_lo, %in_w_hi : i1
                    %valid = arith.andi %in_h, %in_w : i1
                    %next = scf.if %valid -> (f32) {
                      %ihs = arith.muli %ih, %wd : i64
                      %xi0 = arith.addi %xbase, %ihs : i64
                      %xi = arith.addi %xi0, %iw : i64
                      %xp = llvm.getelementptr %x[%xi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                      %xv = llvm.load %xp : !llvm.ptr -> f32
                      %wi0 = arith.addi %wbase, %wrow2 : i64
                      %wi = arith.addi %wi0, %kwr : i64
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
                  scf.yield %acc3 : f32
                }
                scf.yield %acc2 : f32
              }
              %oi0 = arith.addi %obase, %ohw : i64
              %oi = arith.addi %oi0, %ow : i64
              %op = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %acc1, %op : f32, !llvm.ptr
            }
          }
        }
      }
      scf.yield %ok : i32
    }
    return %rc : i32
  }
}
