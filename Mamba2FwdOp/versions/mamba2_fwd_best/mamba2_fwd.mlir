// Candidate v5c for TileOps Mamba2FwdOp (ame_current): v5 scan with the per-block overhead removed.
// Chunk 0 skips the history loop (initial state is 0 by contract, so its history term is exactly 0).
// History = (4 l)x(4 p) register GEMM over n reading stT[n,p] (transposed state scratch kept by the
// state-copy pass). The 4 intra loops reuse the history accumulators (acc *= eL[l] first, so the
// 16 history registers die 4 at a time -> no spill) and store straight to out; C row pointers ride
// the l4 loop as iter_args; out/x/g row pointers are running pointers. Op order per element == baseline.
module {
  func.func @ame_mamba2_fwd(%x: !llvm.ptr, %dt: !llvm.ptr, %a: !llvm.ptr, %bmat: !llvm.ptr, %cmat: !llvm.ptr, %dtb: !llvm.ptr, %out: !llvm.ptr, %b: i64, %s: i64, %h: i64, %p: i64, %g: i64, %n: i64, %q: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %ok = arith.constant 0 : i32
    %two = arith.constant 2 : i64
    %three = arith.constant 3 : i64
    %brk_i = arith.addi %zero, %one : i64
    %zero_f = arith.constant 0.0 : f32
    %one_f = arith.constant 1.0 : f32
    %two_f = arith.constant 2.0 : f32
    %twenty_f = arith.constant 20.0 : f32
    %brk_f = arith.addf %zero_f, %zero_f : f32
    %log2e = arith.constant 1.4426950408889634 : f32
    %magic = arith.constant 12582912.0 : f32
    %ln2 = arith.constant 0.6931471805599453 : f32
    %c5040 = arith.constant 0.0001984126984126984 : f32
    %c720 = arith.constant 0.001388888888888889 : f32
    %c120 = arith.constant 0.008333333333333333 : f32
    %brk_f2 = arith.addf %log2e, %zero_f : f32
    %c24 = arith.constant 0.041666666666666664 : f32
    %c6 = arith.constant 0.16666666666666666 : f32
    %half = arith.constant 0.5 : f32
    %c13 = arith.constant 0.3333333333333333 : f32
    %c15 = arith.constant 0.2 : f32
    %c17 = arith.constant 0.14285714285714285 : f32
    %brk_f3 = arith.addf %c24, %zero_f : f32
    %c19 = arith.constant 0.1111111111111111 : f32
    %c111 = arith.constant 0.09090909090909091 : f32
    %zero_i = arith.constant 0 : i32
    %c127 = arith.constant 127 : i32
    %c23 = arith.constant 23 : i32
    %c255 = arith.constant 255 : i32
    %brk_i2 = arith.addi %two, %one : i64
    %m126 = arith.constant -126 : i32
    %four = arith.constant 4 : i64
    %nc = arith.divsi %s, %q : i64
    %hpg = arith.divsi %h, %g : i64
    %gn = arith.muli %g, %n : i64
    %qq = arith.muli %q, %q : i64
    %pn = arith.muli %p, %n : i64
    %hp = arith.muli %h, %p : i64
    %brk_e = arith.addi %gn, %zero : i64
    %bs_n = arith.muli %b, %s : i64
    %bh = arith.muli %b, %h : i64
    %yblk_n = arith.muli %bs_n, %hp : i64
    %bhnc = arith.muli %bh, %nc : i64
    %dtab = arith.muli %bhnc, %q : i64
    %bnc = arith.muli %b, %nc : i64
    %cbtab = arith.muli %bnc, %gn : i64
    %cbtab_1 = arith.muli %cbtab, %qq : i64
    %pt = arith.divsi %p, %four : i64
    %nt = arith.divsi %n, %four : i64
    %lt = arith.divsi %q, %four : i64
    %dbuf = llvm.alloca %dtab x f32 : (i64) -> !llvm.ptr
    %dabuf = llvm.alloca %dtab x f32 : (i64) -> !llvm.ptr
    %cbbuf = llvm.alloca %cbtab_1 x f32 : (i64) -> !llvm.ptr
    %stbuf = llvm.alloca %pn x f32 : (i64) -> !llvm.ptr
    %nwbuf = llvm.alloca %pn x f32 : (i64) -> !llvm.ptr
    %stT = llvm.alloca %pn x f32 : (i64) -> !llvm.ptr
    %wbuf = llvm.alloca %q x f32 : (i64) -> !llvm.ptr
    %elbuf = llvm.alloca %q x f32 : (i64) -> !llvm.ptr
    %gbuf = llvm.alloca %qq x f32 : (i64) -> !llvm.ptr
    scf.for %bi = %zero to %b step %one : i64 {
      %i1 = arith.muli %bi, %s : i64
      %i2 = arith.muli %bi, %h : i64
      scf.for %hh = %zero to %h step %one : i64 {
        %p3 = llvm.getelementptr %a[%hh] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %v4 = llvm.load %p3 : !llvm.ptr -> f32
        %p5 = llvm.getelementptr %dtb[%hh] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %v6 = llvm.load %p5 : !llvm.ptr -> f32
        %i7 = arith.addi %i2, %hh : i64
        %i8 = arith.muli %i7, %nc : i64
        scf.for %c = %zero to %nc step %one : i64 {
          %i9 = arith.addi %i8, %c : i64
          %i10 = arith.muli %i9, %q : i64
          %i11 = arith.muli %c, %q : i64
          %i12 = arith.addi %i1, %i11 : i64
          %r13:1 = scf.for %l = %zero to %q step %one iter_args(%acc = %zero_f) -> (f32) : i64 {
            %i14 = arith.addi %i12, %l : i64
            %i15 = arith.muli %i14, %h : i64
            %i16 = arith.addi %i15, %hh : i64
            %p17 = llvm.getelementptr %dt[%i16] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v18 = llvm.load %p17 : !llvm.ptr -> f32
            %a19 = arith.addf %v18, %v6 : f32
            %m20 = arith.mulf %a19, %log2e : f32
            %a21 = arith.addf %m20, %magic : f32
            %s22 = arith.subf %a21, %magic : f32
            %ni23 = arith.fptosi %s22 : f32 to i32
            %m24 = arith.mulf %s22, %ln2 : f32
            %s25 = arith.subf %a19, %m24 : f32
            %m26 = arith.mulf %s25, %c5040 : f32
            %a27 = arith.addf %m26, %c720 : f32
            %m28 = arith.mulf %a27, %s25 : f32
            %a29 = arith.addf %m28, %c120 : f32
            %m30 = arith.mulf %a29, %s25 : f32
            %a31 = arith.addf %m30, %c24 : f32
            %m32 = arith.mulf %a31, %s25 : f32
            %a33 = arith.addf %m32, %c6 : f32
            %m34 = arith.mulf %a33, %s25 : f32
            %a35 = arith.addf %m34, %half : f32
            %m36 = arith.mulf %a35, %s25 : f32
            %a37 = arith.addf %m36, %one_f : f32
            %m38 = arith.mulf %a37, %s25 : f32
            %a39 = arith.addf %m38, %one_f : f32
            %sm40 = arith.cmpi slt, %ni23, %m126 : i32
            %ei41 = arith.addi %ni23, %c127 : i32
            %sh42 = arith.shli %ei41, %c23 : i32
            %sb43 = arith.select %sm40, %zero_i, %sh42 : i32
            %sf44 = arith.bitcast %sb43 : i32 to f32
            %m45 = arith.mulf %a39, %sf44 : f32
            %a46 = arith.addf %m45, %one_f : f32
            %lb47 = arith.bitcast %a46 : f32 to i32
            %ls48 = arith.shrui %lb47, %c23 : i32
            %le49 = arith.andi %ls48, %c255 : i32
            %li50 = arith.subi %le49, %c127 : i32
            %lm51 = arith.subi %c127, %li50 : i32
            %l852 = arith.andi %lm51, %c255 : i32
            %lh53 = arith.shli %l852, %c23 : i32
            %lc54 = arith.bitcast %lh53 : i32 to f32
            %m55 = arith.mulf %a46, %lc54 : f32
            %s56 = arith.subf %m55, %one_f : f32
            %a57 = arith.addf %m55, %one_f : f32
            %ld58 = arith.divf %s56, %a57 : f32
            %m59 = arith.mulf %ld58, %ld58 : f32
            %m60 = arith.mulf %m59, %c111 : f32
            %a61 = arith.addf %m60, %c19 : f32
            %m62 = arith.mulf %a61, %m59 : f32
            %a63 = arith.addf %m62, %c17 : f32
            %m64 = arith.mulf %a63, %m59 : f32
            %a65 = arith.addf %m64, %c15 : f32
            %m66 = arith.mulf %a65, %m59 : f32
            %a67 = arith.addf %m66, %c13 : f32
            %m68 = arith.mulf %a67, %m59 : f32
            %a69 = arith.addf %m68, %one_f : f32
            %m70 = arith.mulf %ld58, %a69 : f32
            %m71 = arith.mulf %m70, %two_f : f32
            %lf72 = arith.sitofp %li50 : i32 to f32
            %m73 = arith.mulf %lf72, %ln2 : f32
            %a74 = arith.addf %m73, %m71 : f32
            %bg75 = arith.cmpf ogt, %a19, %twenty_f : f32
            %d176 = arith.select %bg75, %a19, %a74 : f32
            %dd77 = arith.maxnumf %d176, %zero_f : f32
            %i78 = arith.addi %i10, %l : i64
            %p79 = llvm.getelementptr %dbuf[%i78] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %dd77, %p79 : f32, !llvm.ptr
            %m80 = arith.mulf %dd77, %v4 : f32
            %a81 = arith.addf %acc, %m80 : f32
            %p82 = llvm.getelementptr %dabuf[%i78] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %a81, %p82 : f32, !llvm.ptr
            scf.yield %a81 : f32
          }
        }
      }
    }
    scf.for %bi_1 = %zero to %b step %one : i64 {
      %i83 = arith.muli %bi_1, %s : i64
      %i84 = arith.muli %bi_1, %nc : i64
      scf.for %c = %zero to %nc step %one : i64 {
        %i85 = arith.addi %i84, %c : i64
        %i86 = arith.muli %c, %q : i64
        %i87 = arith.addi %i83, %i86 : i64
        scf.for %gg = %zero to %g step %one : i64 {
          %i88 = arith.muli %i85, %g : i64
          %i89 = arith.addi %i88, %gg : i64
          %i90 = arith.muli %i89, %qq : i64
          scf.for %l = %zero to %q step %one : i64 {
            %i91 = arith.addi %i87, %l : i64
            %i92 = arith.muli %i91, %g : i64
            %i93 = arith.addi %i92, %gg : i64
            %i94 = arith.muli %i93, %n : i64
            %p95 = llvm.getelementptr %cmat[%i94] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i96 = arith.muli %l, %q : i64
            scf.for %ss = %zero to %q step %one : i64 {
              %le97 = arith.cmpi sle, %ss, %l : i64
              %cbv = scf.if %le97 -> (f32) {
                %i98 = arith.addi %i87, %ss : i64
                %i99 = arith.muli %i98, %g : i64
                %i100 = arith.addi %i99, %gg : i64
                %i101 = arith.muli %i100, %n : i64
                %p102 = llvm.getelementptr %bmat[%i101] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %r103:3 = scf.for %nn4 = %zero to %nt step %one iter_args(%ai = %zero_f, %cp = %p95, %bp = %p102) -> (f32, !llvm.ptr, !llvm.ptr) : i64 {
                  %p104 = llvm.getelementptr %cp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %v105 = llvm.load %p104 : !llvm.ptr -> f32
                  %p106 = llvm.getelementptr %bp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %v107 = llvm.load %p106 : !llvm.ptr -> f32
                  %m108 = arith.mulf %v105, %v107 : f32
                  %a109 = arith.addf %ai, %m108 : f32
                  %p110 = llvm.getelementptr %cp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %v111 = llvm.load %p110 : !llvm.ptr -> f32
                  %p112 = llvm.getelementptr %bp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %v113 = llvm.load %p112 : !llvm.ptr -> f32
                  %m114 = arith.mulf %v111, %v113 : f32
                  %a115 = arith.addf %a109, %m114 : f32
                  %p116 = llvm.getelementptr %cp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %v117 = llvm.load %p116 : !llvm.ptr -> f32
                  %p118 = llvm.getelementptr %bp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %v119 = llvm.load %p118 : !llvm.ptr -> f32
                  %m120 = arith.mulf %v117, %v119 : f32
                  %a121 = arith.addf %a115, %m120 : f32
                  %p122 = llvm.getelementptr %cp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %v123 = llvm.load %p122 : !llvm.ptr -> f32
                  %p124 = llvm.getelementptr %bp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %v125 = llvm.load %p124 : !llvm.ptr -> f32
                  %m127 = arith.mulf %v123, %v125 : f32
                  %a128 = arith.addf %a121, %m127 : f32
                  %p129 = llvm.getelementptr %cp[%four] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %p130 = llvm.getelementptr %bp[%four] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  scf.yield %a128, %p129, %p130 : f32, !llvm.ptr, !llvm.ptr
                }
                scf.yield %r103#0 : f32
              } else {
                scf.yield %zero_f : f32
              }
              %i131 = arith.addi %i90, %i96 : i64
              %i132 = arith.addi %i131, %ss : i64
              %p133 = llvm.getelementptr %cbbuf[%i132] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %cbv, %p133 : f32, !llvm.ptr
            }
          }
        }
      }
    }
    scf.for %bi_1 = %zero to %b step %one : i64 {
      %i134 = arith.muli %bi_1, %s : i64
      %i135 = arith.muli %bi_1, %h : i64
      scf.for %hh = %zero to %h step %one : i64 {
        %grp136 = arith.divsi %hh, %hpg : i64
        %i137 = arith.addi %i135, %hh : i64
        %i138 = arith.muli %i137, %nc : i64
        %i139 = arith.muli %bi_1, %nc : i64
        %i140 = arith.muli %i137, %pn : i64
        %i141 = arith.addi %yblk_n, %i140 : i64
        scf.for %i = %zero to %pn step %one : i64 {
          %p142 = llvm.getelementptr %stbuf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %zero_f, %p142 : f32, !llvm.ptr
          %p143 = llvm.getelementptr %stT[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %zero_f, %p143 : f32, !llvm.ptr
        }
        scf.for %c = %zero to %nc step %one : i64 {
          %i144 = arith.addi %i138, %c : i64
          %i145 = arith.muli %i144, %q : i64
          %i146 = arith.addi %i139, %c : i64
          %i147 = arith.muli %i146, %g : i64
          %i148 = arith.addi %i147, %grp136 : i64
          %i149 = arith.muli %i148, %qq : i64
          %i150 = arith.muli %c, %q : i64
          %i151 = arith.addi %i134, %i150 : i64
          %i152 = arith.subi %q, %one : i64
          %i153 = arith.addi %i145, %i152 : i64
          %p154 = llvm.getelementptr %dabuf[%i153] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v155 = llvm.load %p154 : !llvm.ptr -> f32
          %m156 = arith.mulf %v155, %log2e : f32
          %a157 = arith.addf %m156, %magic : f32
          %s158 = arith.subf %a157, %magic : f32
          %ni159 = arith.fptosi %s158 : f32 to i32
          %m160 = arith.mulf %s158, %ln2 : f32
          %s161 = arith.subf %v155, %m160 : f32
          %m162 = arith.mulf %s161, %c5040 : f32
          %a163 = arith.addf %m162, %c720 : f32
          %m164 = arith.mulf %a163, %s161 : f32
          %a165 = arith.addf %m164, %c120 : f32
          %m166 = arith.mulf %a165, %s161 : f32
          %a167 = arith.addf %m166, %c24 : f32
          %m168 = arith.mulf %a167, %s161 : f32
          %a169 = arith.addf %m168, %c6 : f32
          %m170 = arith.mulf %a169, %s161 : f32
          %a171 = arith.addf %m170, %half : f32
          %m172 = arith.mulf %a171, %s161 : f32
          %a173 = arith.addf %m172, %one_f : f32
          %m174 = arith.mulf %a173, %s161 : f32
          %a175 = arith.addf %m174, %one_f : f32
          %sm176 = arith.cmpi slt, %ni159, %m126 : i32
          %ei177 = arith.addi %ni159, %c127 : i32
          %sh178 = arith.shli %ei177, %c23 : i32
          %sb179 = arith.select %sm176, %zero_i, %sh178 : i32
          %sf180 = arith.bitcast %sb179 : i32 to f32
          %m181 = arith.mulf %a175, %sf180 : f32
          scf.for %l = %zero to %q step %one : i64 {
            %i182 = arith.addi %i145, %l : i64
            %p183 = llvm.getelementptr %dabuf[%i182] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v184 = llvm.load %p183 : !llvm.ptr -> f32
            %s185 = arith.subf %v155, %v184 : f32
            %m186 = arith.mulf %s185, %log2e : f32
            %a187 = arith.addf %m186, %magic : f32
            %s188 = arith.subf %a187, %magic : f32
            %ni189 = arith.fptosi %s188 : f32 to i32
            %m190 = arith.mulf %s188, %ln2 : f32
            %s191 = arith.subf %s185, %m190 : f32
            %m192 = arith.mulf %s191, %c5040 : f32
            %a193 = arith.addf %m192, %c720 : f32
            %m194 = arith.mulf %a193, %s191 : f32
            %a195 = arith.addf %m194, %c120 : f32
            %m196 = arith.mulf %a195, %s191 : f32
            %a197 = arith.addf %m196, %c24 : f32
            %m198 = arith.mulf %a197, %s191 : f32
            %a199 = arith.addf %m198, %c6 : f32
            %m200 = arith.mulf %a199, %s191 : f32
            %a201 = arith.addf %m200, %half : f32
            %m202 = arith.mulf %a201, %s191 : f32
            %a203 = arith.addf %m202, %one_f : f32
            %m204 = arith.mulf %a203, %s191 : f32
            %a205 = arith.addf %m204, %one_f : f32
            %sm206 = arith.cmpi slt, %ni189, %m126 : i32
            %ei207 = arith.addi %ni189, %c127 : i32
            %sh208 = arith.shli %ei207, %c23 : i32
            %sb209 = arith.select %sm206, %zero_i, %sh208 : i32
            %sf210 = arith.bitcast %sb209 : i32 to f32
            %m211 = arith.mulf %a205, %sf210 : f32
            %p212 = llvm.getelementptr %dbuf[%i182] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v213 = llvm.load %p212 : !llvm.ptr -> f32
            %m214 = arith.mulf %m211, %v213 : f32
            %p215 = llvm.getelementptr %wbuf[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %m214, %p215 : f32, !llvm.ptr
          }
          %i216 = arith.muli %i151, %h : i64
          %i217 = arith.addi %i216, %hh : i64
          %i218 = arith.muli %i217, %p : i64
          %i219 = arith.muli %i151, %g : i64
          %i220 = arith.addi %i219, %grp136 : i64
          %i221 = arith.muli %i220, %n : i64
          scf.for %pb = %zero to %pt step %one : i64 {
            %i222 = arith.muli %pb, %four : i64
            %i223 = arith.addi %i218, %i222 : i64
            %p224 = llvm.getelementptr %x[%i223] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i225 = arith.muli %pb, %four : i64
            %i226 = arith.muli %i225, %n : i64
            scf.for %nb = %zero to %nt step %one : i64 {
              %i227 = arith.muli %nb, %four : i64
              %i228 = arith.addi %i221, %i227 : i64
              %p229 = llvm.getelementptr %bmat[%i228] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p230 = llvm.getelementptr %wbuf[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %r231:19 = scf.for %l = %zero to %q step %one iter_args(%a00 = %zero_f, %a01 = %zero_f, %a02 = %zero_f, %a03 = %zero_f, %a10 = %zero_f, %a11 = %zero_f, %a12 = %zero_f, %a13 = %zero_f, %a20 = %zero_f, %a21 = %zero_f, %a22 = %zero_f, %a23 = %zero_f, %a30 = %zero_f, %a31 = %zero_f, %a32 = %zero_f, %a33 = %zero_f, %xp = %p224, %bp = %p229, %wp = %p230) -> (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
                %p232 = llvm.getelementptr %xp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v233 = llvm.load %p232 : !llvm.ptr -> f32
                %p234 = llvm.getelementptr %xp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v235 = llvm.load %p234 : !llvm.ptr -> f32
                %p236 = llvm.getelementptr %xp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v237 = llvm.load %p236 : !llvm.ptr -> f32
                %p238 = llvm.getelementptr %xp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v239 = llvm.load %p238 : !llvm.ptr -> f32
                %p240 = llvm.getelementptr %bp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v241 = llvm.load %p240 : !llvm.ptr -> f32
                %p242 = llvm.getelementptr %bp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v243 = llvm.load %p242 : !llvm.ptr -> f32
                %p244 = llvm.getelementptr %bp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v245 = llvm.load %p244 : !llvm.ptr -> f32
                %p246 = llvm.getelementptr %bp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v247 = llvm.load %p246 : !llvm.ptr -> f32
                %v248 = llvm.load %wp : !llvm.ptr -> f32
                %m249 = arith.mulf %v233, %v241 : f32
                %m250 = arith.mulf %m249, %v248 : f32
                %a251 = arith.addf %a00, %m250 : f32
                %m252 = arith.mulf %v233, %v243 : f32
                %m253 = arith.mulf %m252, %v248 : f32
                %a254 = arith.addf %a01, %m253 : f32
                %m255 = arith.mulf %v233, %v245 : f32
                %m256 = arith.mulf %m255, %v248 : f32
                %a257 = arith.addf %a02, %m256 : f32
                %m258 = arith.mulf %v233, %v247 : f32
                %m259 = arith.mulf %m258, %v248 : f32
                %a260 = arith.addf %a03, %m259 : f32
                %m261 = arith.mulf %v235, %v241 : f32
                %m262 = arith.mulf %m261, %v248 : f32
                %a263 = arith.addf %a10, %m262 : f32
                %m264 = arith.mulf %v235, %v243 : f32
                %m265 = arith.mulf %m264, %v248 : f32
                %a266 = arith.addf %a11, %m265 : f32
                %m267 = arith.mulf %v235, %v245 : f32
                %m268 = arith.mulf %m267, %v248 : f32
                %a269 = arith.addf %a12, %m268 : f32
                %m270 = arith.mulf %v235, %v247 : f32
                %m271 = arith.mulf %m270, %v248 : f32
                %a272 = arith.addf %a13, %m271 : f32
                %m273 = arith.mulf %v237, %v241 : f32
                %m274 = arith.mulf %m273, %v248 : f32
                %a275 = arith.addf %a20, %m274 : f32
                %m276 = arith.mulf %v237, %v243 : f32
                %m277 = arith.mulf %m276, %v248 : f32
                %a278 = arith.addf %a21, %m277 : f32
                %m279 = arith.mulf %v237, %v245 : f32
                %m280 = arith.mulf %m279, %v248 : f32
                %a281 = arith.addf %a22, %m280 : f32
                %m282 = arith.mulf %v237, %v247 : f32
                %m283 = arith.mulf %m282, %v248 : f32
                %a284 = arith.addf %a23, %m283 : f32
                %m285 = arith.mulf %v239, %v241 : f32
                %m286 = arith.mulf %m285, %v248 : f32
                %a287 = arith.addf %a30, %m286 : f32
                %m288 = arith.mulf %v239, %v243 : f32
                %m289 = arith.mulf %m288, %v248 : f32
                %a290 = arith.addf %a31, %m289 : f32
                %m291 = arith.mulf %v239, %v245 : f32
                %m292 = arith.mulf %m291, %v248 : f32
                %a293 = arith.addf %a32, %m292 : f32
                %m294 = arith.mulf %v239, %v247 : f32
                %m295 = arith.mulf %m294, %v248 : f32
                %a296 = arith.addf %a33, %m295 : f32
                %p297 = llvm.getelementptr %xp[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p298 = llvm.getelementptr %bp[%gn] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p299 = llvm.getelementptr %wp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a251, %a254, %a257, %a260, %a263, %a266, %a269, %a272, %a275, %a278, %a281, %a284, %a287, %a290, %a293, %a296, %p297, %p298, %p299 : f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr
              }
              %i300 = arith.muli %nb, %four : i64
              %i301 = arith.addi %i226, %i300 : i64
              %i302 = arith.muli %zero, %n : i64
              %i303 = arith.addi %i301, %i302 : i64
              %i304 = arith.addi %i303, %zero : i64
              %p305 = llvm.getelementptr %stbuf[%i304] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v306 = llvm.load %p305 : !llvm.ptr -> f32
              %m307 = arith.mulf %m181, %v306 : f32
              %a308 = arith.addf %m307, %r231#0 : f32
              %p309 = llvm.getelementptr %nwbuf[%i304] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a308, %p309 : f32, !llvm.ptr
              %i310 = arith.muli %zero, %n : i64
              %i311 = arith.addi %i301, %i310 : i64
              %i312 = arith.addi %i311, %one : i64
              %p313 = llvm.getelementptr %stbuf[%i312] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v314 = llvm.load %p313 : !llvm.ptr -> f32
              %m315 = arith.mulf %m181, %v314 : f32
              %a316 = arith.addf %m315, %r231#1 : f32
              %p317 = llvm.getelementptr %nwbuf[%i312] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a316, %p317 : f32, !llvm.ptr
              %i318 = arith.muli %zero, %n : i64
              %i319 = arith.addi %i301, %i318 : i64
              %i320 = arith.addi %i319, %two : i64
              %p321 = llvm.getelementptr %stbuf[%i320] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v322 = llvm.load %p321 : !llvm.ptr -> f32
              %m323 = arith.mulf %m181, %v322 : f32
              %a324 = arith.addf %m323, %r231#2 : f32
              %p325 = llvm.getelementptr %nwbuf[%i320] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a324, %p325 : f32, !llvm.ptr
              %i326 = arith.muli %zero, %n : i64
              %i327 = arith.addi %i301, %i326 : i64
              %i328 = arith.addi %i327, %three : i64
              %p329 = llvm.getelementptr %stbuf[%i328] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v330 = llvm.load %p329 : !llvm.ptr -> f32
              %m331 = arith.mulf %m181, %v330 : f32
              %a332 = arith.addf %m331, %r231#3 : f32
              %p333 = llvm.getelementptr %nwbuf[%i328] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a332, %p333 : f32, !llvm.ptr
              %i334 = arith.muli %one, %n : i64
              %i335 = arith.addi %i301, %i334 : i64
              %i336 = arith.addi %i335, %zero : i64
              %p337 = llvm.getelementptr %stbuf[%i336] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v338 = llvm.load %p337 : !llvm.ptr -> f32
              %m339 = arith.mulf %m181, %v338 : f32
              %a340 = arith.addf %m339, %r231#4 : f32
              %p341 = llvm.getelementptr %nwbuf[%i336] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a340, %p341 : f32, !llvm.ptr
              %i342 = arith.muli %one, %n : i64
              %i343 = arith.addi %i301, %i342 : i64
              %i344 = arith.addi %i343, %one : i64
              %p345 = llvm.getelementptr %stbuf[%i344] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v346 = llvm.load %p345 : !llvm.ptr -> f32
              %m347 = arith.mulf %m181, %v346 : f32
              %a348 = arith.addf %m347, %r231#5 : f32
              %p349 = llvm.getelementptr %nwbuf[%i344] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a348, %p349 : f32, !llvm.ptr
              %i350 = arith.muli %one, %n : i64
              %i351 = arith.addi %i301, %i350 : i64
              %i352 = arith.addi %i351, %two : i64
              %p353 = llvm.getelementptr %stbuf[%i352] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v354 = llvm.load %p353 : !llvm.ptr -> f32
              %m355 = arith.mulf %m181, %v354 : f32
              %a356 = arith.addf %m355, %r231#6 : f32
              %p357 = llvm.getelementptr %nwbuf[%i352] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a356, %p357 : f32, !llvm.ptr
              %i358 = arith.muli %one, %n : i64
              %i359 = arith.addi %i301, %i358 : i64
              %i360 = arith.addi %i359, %three : i64
              %p361 = llvm.getelementptr %stbuf[%i360] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v362 = llvm.load %p361 : !llvm.ptr -> f32
              %m363 = arith.mulf %m181, %v362 : f32
              %a364 = arith.addf %m363, %r231#7 : f32
              %p365 = llvm.getelementptr %nwbuf[%i360] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a364, %p365 : f32, !llvm.ptr
              %i366 = arith.muli %two, %n : i64
              %i367 = arith.addi %i301, %i366 : i64
              %i368 = arith.addi %i367, %zero : i64
              %p369 = llvm.getelementptr %stbuf[%i368] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v370 = llvm.load %p369 : !llvm.ptr -> f32
              %m371 = arith.mulf %m181, %v370 : f32
              %a372 = arith.addf %m371, %r231#8 : f32
              %p373 = llvm.getelementptr %nwbuf[%i368] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a372, %p373 : f32, !llvm.ptr
              %i374 = arith.muli %two, %n : i64
              %i375 = arith.addi %i301, %i374 : i64
              %i376 = arith.addi %i375, %one : i64
              %p377 = llvm.getelementptr %stbuf[%i376] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v378 = llvm.load %p377 : !llvm.ptr -> f32
              %m379 = arith.mulf %m181, %v378 : f32
              %a380 = arith.addf %m379, %r231#9 : f32
              %p381 = llvm.getelementptr %nwbuf[%i376] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a380, %p381 : f32, !llvm.ptr
              %i382 = arith.muli %two, %n : i64
              %i383 = arith.addi %i301, %i382 : i64
              %i384 = arith.addi %i383, %two : i64
              %p385 = llvm.getelementptr %stbuf[%i384] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v386 = llvm.load %p385 : !llvm.ptr -> f32
              %m387 = arith.mulf %m181, %v386 : f32
              %a388 = arith.addf %m387, %r231#10 : f32
              %p389 = llvm.getelementptr %nwbuf[%i384] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a388, %p389 : f32, !llvm.ptr
              %i390 = arith.muli %two, %n : i64
              %i391 = arith.addi %i301, %i390 : i64
              %i392 = arith.addi %i391, %three : i64
              %p393 = llvm.getelementptr %stbuf[%i392] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v394 = llvm.load %p393 : !llvm.ptr -> f32
              %m395 = arith.mulf %m181, %v394 : f32
              %a396 = arith.addf %m395, %r231#11 : f32
              %p397 = llvm.getelementptr %nwbuf[%i392] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a396, %p397 : f32, !llvm.ptr
              %i398 = arith.muli %three, %n : i64
              %i399 = arith.addi %i301, %i398 : i64
              %i400 = arith.addi %i399, %zero : i64
              %p401 = llvm.getelementptr %stbuf[%i400] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v402 = llvm.load %p401 : !llvm.ptr -> f32
              %m403 = arith.mulf %m181, %v402 : f32
              %a404 = arith.addf %m403, %r231#12 : f32
              %p405 = llvm.getelementptr %nwbuf[%i400] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a404, %p405 : f32, !llvm.ptr
              %i406 = arith.muli %three, %n : i64
              %i407 = arith.addi %i301, %i406 : i64
              %i408 = arith.addi %i407, %one : i64
              %p409 = llvm.getelementptr %stbuf[%i408] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v410 = llvm.load %p409 : !llvm.ptr -> f32
              %m411 = arith.mulf %m181, %v410 : f32
              %a412 = arith.addf %m411, %r231#13 : f32
              %p413 = llvm.getelementptr %nwbuf[%i408] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a412, %p413 : f32, !llvm.ptr
              %i414 = arith.muli %three, %n : i64
              %i415 = arith.addi %i301, %i414 : i64
              %i416 = arith.addi %i415, %two : i64
              %p417 = llvm.getelementptr %stbuf[%i416] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v418 = llvm.load %p417 : !llvm.ptr -> f32
              %m419 = arith.mulf %m181, %v418 : f32
              %a420 = arith.addf %m419, %r231#14 : f32
              %p421 = llvm.getelementptr %nwbuf[%i416] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a420, %p421 : f32, !llvm.ptr
              %i422 = arith.muli %three, %n : i64
              %i423 = arith.addi %i301, %i422 : i64
              %i424 = arith.addi %i423, %three : i64
              %p425 = llvm.getelementptr %stbuf[%i424] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v426 = llvm.load %p425 : !llvm.ptr -> f32
              %m427 = arith.mulf %m181, %v426 : f32
              %a428 = arith.addf %m427, %r231#15 : f32
              %p429 = llvm.getelementptr %nwbuf[%i424] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a428, %p429 : f32, !llvm.ptr
            }
          }
          scf.for %l = %zero to %q step %one : i64 {
            %i430 = arith.addi %i145, %l : i64
            %p431 = llvm.getelementptr %dabuf[%i430] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v432 = llvm.load %p431 : !llvm.ptr -> f32
            %m433 = arith.mulf %v432, %log2e : f32
            %a434 = arith.addf %m433, %magic : f32
            %s435 = arith.subf %a434, %magic : f32
            %ni436 = arith.fptosi %s435 : f32 to i32
            %m437 = arith.mulf %s435, %ln2 : f32
            %s438 = arith.subf %v432, %m437 : f32
            %m439 = arith.mulf %s438, %c5040 : f32
            %a440 = arith.addf %m439, %c720 : f32
            %m441 = arith.mulf %a440, %s438 : f32
            %a442 = arith.addf %m441, %c120 : f32
            %m443 = arith.mulf %a442, %s438 : f32
            %a444 = arith.addf %m443, %c24 : f32
            %m445 = arith.mulf %a444, %s438 : f32
            %a446 = arith.addf %m445, %c6 : f32
            %m447 = arith.mulf %a446, %s438 : f32
            %a448 = arith.addf %m447, %half : f32
            %m449 = arith.mulf %a448, %s438 : f32
            %a450 = arith.addf %m449, %one_f : f32
            %m451 = arith.mulf %a450, %s438 : f32
            %a452 = arith.addf %m451, %one_f : f32
            %sm453 = arith.cmpi slt, %ni436, %m126 : i32
            %ei454 = arith.addi %ni436, %c127 : i32
            %sh455 = arith.shli %ei454, %c23 : i32
            %sb456 = arith.select %sm453, %zero_i, %sh455 : i32
            %sf457 = arith.bitcast %sb456 : i32 to f32
            %m458 = arith.mulf %a452, %sf457 : f32
            %p459 = llvm.getelementptr %elbuf[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %m458, %p459 : f32, !llvm.ptr
          }
          scf.for %l = %zero to %q step %one : i64 {
            %i460 = arith.addi %i145, %l : i64
            %p461 = llvm.getelementptr %dabuf[%i460] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v462 = llvm.load %p461 : !llvm.ptr -> f32
            %i463 = arith.muli %l, %q : i64
            %i464 = arith.addi %i149, %i463 : i64
            scf.for %ss = %zero to %l step %one : i64 {
              %i465 = arith.addi %i464, %ss : i64
              %p466 = llvm.getelementptr %cbbuf[%i465] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v467 = llvm.load %p466 : !llvm.ptr -> f32
              %i468 = arith.addi %i145, %ss : i64
              %p469 = llvm.getelementptr %dabuf[%i468] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v470 = llvm.load %p469 : !llvm.ptr -> f32
              %s471 = arith.subf %v462, %v470 : f32
              %m472 = arith.mulf %s471, %log2e : f32
              %a473 = arith.addf %m472, %magic : f32
              %s474 = arith.subf %a473, %magic : f32
              %ni475 = arith.fptosi %s474 : f32 to i32
              %m476 = arith.mulf %s474, %ln2 : f32
              %s477 = arith.subf %s471, %m476 : f32
              %m478 = arith.mulf %s477, %c5040 : f32
              %a479 = arith.addf %m478, %c720 : f32
              %m480 = arith.mulf %a479, %s477 : f32
              %a481 = arith.addf %m480, %c120 : f32
              %m482 = arith.mulf %a481, %s477 : f32
              %a483 = arith.addf %m482, %c24 : f32
              %m484 = arith.mulf %a483, %s477 : f32
              %a485 = arith.addf %m484, %c6 : f32
              %m486 = arith.mulf %a485, %s477 : f32
              %a487 = arith.addf %m486, %half : f32
              %m488 = arith.mulf %a487, %s477 : f32
              %a489 = arith.addf %m488, %one_f : f32
              %m490 = arith.mulf %a489, %s477 : f32
              %a491 = arith.addf %m490, %one_f : f32
              %sm492 = arith.cmpi slt, %ni475, %m126 : i32
              %ei493 = arith.addi %ni475, %c127 : i32
              %sh494 = arith.shli %ei493, %c23 : i32
              %sb495 = arith.select %sm492, %zero_i, %sh494 : i32
              %sf496 = arith.bitcast %sb495 : i32 to f32
              %m497 = arith.mulf %a491, %sf496 : f32
              %p498 = llvm.getelementptr %dbuf[%i468] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v499 = llvm.load %p498 : !llvm.ptr -> f32
              %i500 = arith.addi %i463, %ss : i64
              %m501 = arith.mulf %v467, %m497 : f32
              %m502 = arith.mulf %m501, %v499 : f32
              %p503 = llvm.getelementptr %gbuf[%i500] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %m502, %p503 : f32, !llvm.ptr
            }
            %i504 = arith.addi %i464, %l : i64
            %p505 = llvm.getelementptr %cbbuf[%i504] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v506 = llvm.load %p505 : !llvm.ptr -> f32
            %p507 = llvm.getelementptr %dbuf[%i460] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v508 = llvm.load %p507 : !llvm.ptr -> f32
            %i509 = arith.addi %i463, %l : i64
            %m510 = arith.mulf %v506, %v508 : f32
            %p511 = llvm.getelementptr %gbuf[%i509] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %m510, %p511 : f32, !llvm.ptr
          }
          %cn512 = arith.cmpi ne, %c, %zero : i64
          %nb513 = arith.select %cn512, %n, %zero : i64
          %i514 = arith.muli %i151, %g : i64
          %i515 = arith.addi %i514, %grp136 : i64
          %i516 = arith.muli %i515, %n : i64
          %i517 = arith.muli %i151, %h : i64
          %i518 = arith.addi %i517, %hh : i64
          %i519 = arith.muli %i518, %p : i64
          scf.for %pb = %zero to %pt step %one : i64 {
            %i520 = arith.muli %pb, %four : i64
            %p521 = llvm.getelementptr %stT[%i520] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i522 = arith.muli %i151, %h : i64
            %i523 = arith.addi %i522, %hh : i64
            %i524 = arith.muli %i523, %p : i64
            %i525 = arith.addi %i524, %i520 : i64
            %p526 = llvm.getelementptr %x[%i525] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i527 = arith.addi %i519, %i520 : i64
            %p528 = llvm.getelementptr %out[%i527] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p529 = llvm.getelementptr %gbuf[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i530 = arith.muli %zero, %gn : i64
            %i531 = arith.addi %i516, %i530 : i64
            %p532 = llvm.getelementptr %cmat[%i531] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i533 = arith.muli %one, %gn : i64
            %i534 = arith.addi %i516, %i533 : i64
            %p535 = llvm.getelementptr %cmat[%i534] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i536 = arith.muli %two, %gn : i64
            %i537 = arith.addi %i516, %i536 : i64
            %p538 = llvm.getelementptr %cmat[%i537] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i539 = arith.muli %three, %gn : i64
            %i540 = arith.addi %i516, %i539 : i64
            %p541 = llvm.getelementptr %cmat[%i540] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %r542:6 = scf.for %l4 = %zero to %lt step %one iter_args(%c40 = %p532, %c41 = %p535, %c42 = %p538, %c43 = %p541, %orow = %p528, %grow = %p529) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
              %r543:21 = scf.for %nn = %zero to %nb513 step %one iter_args(%h00 = %zero_f, %h01 = %zero_f, %h02 = %zero_f, %h03 = %zero_f, %h10 = %zero_f, %h11 = %zero_f, %h12 = %zero_f, %h13 = %zero_f, %h20 = %zero_f, %h21 = %zero_f, %h22 = %zero_f, %h23 = %zero_f, %h30 = %zero_f, %h31 = %zero_f, %h32 = %zero_f, %h33 = %zero_f, %sp = %p521, %cp0 = %c40, %cp1 = %c41, %cp2 = %c42, %cp3 = %c43) -> (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
                %p544 = llvm.getelementptr %sp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v545 = llvm.load %p544 : !llvm.ptr -> f32
                %p546 = llvm.getelementptr %sp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v547 = llvm.load %p546 : !llvm.ptr -> f32
                %p548 = llvm.getelementptr %sp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v549 = llvm.load %p548 : !llvm.ptr -> f32
                %p550 = llvm.getelementptr %sp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v551 = llvm.load %p550 : !llvm.ptr -> f32
                %v552 = llvm.load %cp0 : !llvm.ptr -> f32
                %v553 = llvm.load %cp1 : !llvm.ptr -> f32
                %v554 = llvm.load %cp2 : !llvm.ptr -> f32
                %v555 = llvm.load %cp3 : !llvm.ptr -> f32
                %m556 = arith.mulf %v552, %v545 : f32
                %a557 = arith.addf %h00, %m556 : f32
                %m558 = arith.mulf %v552, %v547 : f32
                %a559 = arith.addf %h01, %m558 : f32
                %m560 = arith.mulf %v552, %v549 : f32
                %a561 = arith.addf %h02, %m560 : f32
                %m562 = arith.mulf %v552, %v551 : f32
                %a563 = arith.addf %h03, %m562 : f32
                %m564 = arith.mulf %v553, %v545 : f32
                %a565 = arith.addf %h10, %m564 : f32
                %m566 = arith.mulf %v553, %v547 : f32
                %a567 = arith.addf %h11, %m566 : f32
                %m568 = arith.mulf %v553, %v549 : f32
                %a569 = arith.addf %h12, %m568 : f32
                %m570 = arith.mulf %v553, %v551 : f32
                %a571 = arith.addf %h13, %m570 : f32
                %m572 = arith.mulf %v554, %v545 : f32
                %a573 = arith.addf %h20, %m572 : f32
                %m574 = arith.mulf %v554, %v547 : f32
                %a575 = arith.addf %h21, %m574 : f32
                %m576 = arith.mulf %v554, %v549 : f32
                %a577 = arith.addf %h22, %m576 : f32
                %m578 = arith.mulf %v554, %v551 : f32
                %a579 = arith.addf %h23, %m578 : f32
                %m580 = arith.mulf %v555, %v545 : f32
                %a581 = arith.addf %h30, %m580 : f32
                %m582 = arith.mulf %v555, %v547 : f32
                %a583 = arith.addf %h31, %m582 : f32
                %m584 = arith.mulf %v555, %v549 : f32
                %a585 = arith.addf %h32, %m584 : f32
                %m586 = arith.mulf %v555, %v551 : f32
                %a587 = arith.addf %h33, %m586 : f32
                %p588 = llvm.getelementptr %sp[%p] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p589 = llvm.getelementptr %cp0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p590 = llvm.getelementptr %cp1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p591 = llvm.getelementptr %cp2[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p592 = llvm.getelementptr %cp3[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a557, %a559, %a561, %a563, %a565, %a567, %a569, %a571, %a573, %a575, %a577, %a579, %a581, %a583, %a585, %a587, %p588, %p589, %p590, %p591, %p592 : f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr
              }
              %i593 = arith.muli %l4, %four : i64
              %i594 = arith.addi %i593, %zero : i64
              %p595 = llvm.getelementptr %elbuf[%i594] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v596 = llvm.load %p595 : !llvm.ptr -> f32
              %m597 = arith.mulf %r543#0, %v596 : f32
              %m598 = arith.mulf %r543#1, %v596 : f32
              %m599 = arith.mulf %r543#2, %v596 : f32
              %m600 = arith.mulf %r543#3, %v596 : f32
              %i601 = arith.muli %l4, %four : i64
              %i602 = arith.addi %i601, %one : i64
              %r603:6 = scf.for %ss = %zero to %i602 step %one iter_args(%y00 = %m597, %y01 = %m598, %y02 = %m599, %y03 = %m600, %gp = %grow, %xp = %p526) -> (f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) : i64 {
                %v604 = llvm.load %gp : !llvm.ptr -> f32
                %p605 = llvm.getelementptr %xp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v606 = llvm.load %p605 : !llvm.ptr -> f32
                %p607 = llvm.getelementptr %xp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v608 = llvm.load %p607 : !llvm.ptr -> f32
                %p609 = llvm.getelementptr %xp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v610 = llvm.load %p609 : !llvm.ptr -> f32
                %p611 = llvm.getelementptr %xp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v612 = llvm.load %p611 : !llvm.ptr -> f32
                %m613 = arith.mulf %v604, %v606 : f32
                %a614 = arith.addf %y00, %m613 : f32
                %m615 = arith.mulf %v604, %v608 : f32
                %a616 = arith.addf %y01, %m615 : f32
                %m617 = arith.mulf %v604, %v610 : f32
                %a618 = arith.addf %y02, %m617 : f32
                %m619 = arith.mulf %v604, %v612 : f32
                %a620 = arith.addf %y03, %m619 : f32
                %p621 = llvm.getelementptr %gp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p622 = llvm.getelementptr %xp[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a614, %a616, %a618, %a620, %p621, %p622 : f32, f32, f32, f32, !llvm.ptr, !llvm.ptr
              }
              %p623 = llvm.getelementptr %orow[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r603#0, %p623 : f32, !llvm.ptr
              %p624 = llvm.getelementptr %orow[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r603#1, %p624 : f32, !llvm.ptr
              %p625 = llvm.getelementptr %orow[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r603#2, %p625 : f32, !llvm.ptr
              %p626 = llvm.getelementptr %orow[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r603#3, %p626 : f32, !llvm.ptr
              %p627 = llvm.getelementptr %orow[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p628 = llvm.getelementptr %grow[%q] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i629 = arith.muli %l4, %four : i64
              %i630 = arith.addi %i629, %one : i64
              %p631 = llvm.getelementptr %elbuf[%i630] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v632 = llvm.load %p631 : !llvm.ptr -> f32
              %m633 = arith.mulf %r543#4, %v632 : f32
              %m634 = arith.mulf %r543#5, %v632 : f32
              %m635 = arith.mulf %r543#6, %v632 : f32
              %m636 = arith.mulf %r543#7, %v632 : f32
              %i637 = arith.muli %l4, %four : i64
              %i638 = arith.addi %i637, %two : i64
              %r639:6 = scf.for %ss = %zero to %i638 step %one iter_args(%y10 = %m633, %y11 = %m634, %y12 = %m635, %y13 = %m636, %gp = %p628, %xp = %p526) -> (f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) : i64 {
                %v640 = llvm.load %gp : !llvm.ptr -> f32
                %p641 = llvm.getelementptr %xp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v642 = llvm.load %p641 : !llvm.ptr -> f32
                %p643 = llvm.getelementptr %xp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v644 = llvm.load %p643 : !llvm.ptr -> f32
                %p645 = llvm.getelementptr %xp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v646 = llvm.load %p645 : !llvm.ptr -> f32
                %p647 = llvm.getelementptr %xp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v648 = llvm.load %p647 : !llvm.ptr -> f32
                %m649 = arith.mulf %v640, %v642 : f32
                %a650 = arith.addf %y10, %m649 : f32
                %m651 = arith.mulf %v640, %v644 : f32
                %a652 = arith.addf %y11, %m651 : f32
                %m653 = arith.mulf %v640, %v646 : f32
                %a654 = arith.addf %y12, %m653 : f32
                %m655 = arith.mulf %v640, %v648 : f32
                %a656 = arith.addf %y13, %m655 : f32
                %p657 = llvm.getelementptr %gp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p658 = llvm.getelementptr %xp[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a650, %a652, %a654, %a656, %p657, %p658 : f32, f32, f32, f32, !llvm.ptr, !llvm.ptr
              }
              %p659 = llvm.getelementptr %p627[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r639#0, %p659 : f32, !llvm.ptr
              %p660 = llvm.getelementptr %p627[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r639#1, %p660 : f32, !llvm.ptr
              %p661 = llvm.getelementptr %p627[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r639#2, %p661 : f32, !llvm.ptr
              %p662 = llvm.getelementptr %p627[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r639#3, %p662 : f32, !llvm.ptr
              %p663 = llvm.getelementptr %p627[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p664 = llvm.getelementptr %p628[%q] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i665 = arith.muli %l4, %four : i64
              %i666 = arith.addi %i665, %two : i64
              %p667 = llvm.getelementptr %elbuf[%i666] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v668 = llvm.load %p667 : !llvm.ptr -> f32
              %m669 = arith.mulf %r543#8, %v668 : f32
              %m670 = arith.mulf %r543#9, %v668 : f32
              %m671 = arith.mulf %r543#10, %v668 : f32
              %m672 = arith.mulf %r543#11, %v668 : f32
              %i673 = arith.muli %l4, %four : i64
              %i674 = arith.addi %i673, %three : i64
              %r675:6 = scf.for %ss = %zero to %i674 step %one iter_args(%y20 = %m669, %y21 = %m670, %y22 = %m671, %y23 = %m672, %gp = %p664, %xp = %p526) -> (f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) : i64 {
                %v676 = llvm.load %gp : !llvm.ptr -> f32
                %p677 = llvm.getelementptr %xp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v678 = llvm.load %p677 : !llvm.ptr -> f32
                %p679 = llvm.getelementptr %xp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v680 = llvm.load %p679 : !llvm.ptr -> f32
                %p681 = llvm.getelementptr %xp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v682 = llvm.load %p681 : !llvm.ptr -> f32
                %p683 = llvm.getelementptr %xp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v684 = llvm.load %p683 : !llvm.ptr -> f32
                %m685 = arith.mulf %v676, %v678 : f32
                %a686 = arith.addf %y20, %m685 : f32
                %m687 = arith.mulf %v676, %v680 : f32
                %a688 = arith.addf %y21, %m687 : f32
                %m689 = arith.mulf %v676, %v682 : f32
                %a690 = arith.addf %y22, %m689 : f32
                %m691 = arith.mulf %v676, %v684 : f32
                %a692 = arith.addf %y23, %m691 : f32
                %p693 = llvm.getelementptr %gp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p694 = llvm.getelementptr %xp[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a686, %a688, %a690, %a692, %p693, %p694 : f32, f32, f32, f32, !llvm.ptr, !llvm.ptr
              }
              %p695 = llvm.getelementptr %p663[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r675#0, %p695 : f32, !llvm.ptr
              %p696 = llvm.getelementptr %p663[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r675#1, %p696 : f32, !llvm.ptr
              %p697 = llvm.getelementptr %p663[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r675#2, %p697 : f32, !llvm.ptr
              %p698 = llvm.getelementptr %p663[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r675#3, %p698 : f32, !llvm.ptr
              %p699 = llvm.getelementptr %p663[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p700 = llvm.getelementptr %p664[%q] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i701 = arith.muli %l4, %four : i64
              %i702 = arith.addi %i701, %three : i64
              %p703 = llvm.getelementptr %elbuf[%i702] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v704 = llvm.load %p703 : !llvm.ptr -> f32
              %m705 = arith.mulf %r543#12, %v704 : f32
              %m706 = arith.mulf %r543#13, %v704 : f32
              %m707 = arith.mulf %r543#14, %v704 : f32
              %m708 = arith.mulf %r543#15, %v704 : f32
              %i709 = arith.muli %l4, %four : i64
              %k710 = arith.constant 4 : i64
              %i711 = arith.addi %i709, %k710 : i64
              %r712:6 = scf.for %ss = %zero to %i711 step %one iter_args(%y30 = %m705, %y31 = %m706, %y32 = %m707, %y33 = %m708, %gp = %p700, %xp = %p526) -> (f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) : i64 {
                %v713 = llvm.load %gp : !llvm.ptr -> f32
                %p714 = llvm.getelementptr %xp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v715 = llvm.load %p714 : !llvm.ptr -> f32
                %p716 = llvm.getelementptr %xp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v717 = llvm.load %p716 : !llvm.ptr -> f32
                %p718 = llvm.getelementptr %xp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v719 = llvm.load %p718 : !llvm.ptr -> f32
                %p720 = llvm.getelementptr %xp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v721 = llvm.load %p720 : !llvm.ptr -> f32
                %m722 = arith.mulf %v713, %v715 : f32
                %a723 = arith.addf %y30, %m722 : f32
                %m724 = arith.mulf %v713, %v717 : f32
                %a725 = arith.addf %y31, %m724 : f32
                %m726 = arith.mulf %v713, %v719 : f32
                %a727 = arith.addf %y32, %m726 : f32
                %m728 = arith.mulf %v713, %v721 : f32
                %a729 = arith.addf %y33, %m728 : f32
                %p730 = llvm.getelementptr %gp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p731 = llvm.getelementptr %xp[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a723, %a725, %a727, %a729, %p730, %p731 : f32, f32, f32, f32, !llvm.ptr, !llvm.ptr
              }
              %p732 = llvm.getelementptr %p699[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r712#0, %p732 : f32, !llvm.ptr
              %p733 = llvm.getelementptr %p699[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r712#1, %p733 : f32, !llvm.ptr
              %p734 = llvm.getelementptr %p699[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r712#2, %p734 : f32, !llvm.ptr
              %p735 = llvm.getelementptr %p699[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r712#3, %p735 : f32, !llvm.ptr
              %p736 = llvm.getelementptr %p699[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p737 = llvm.getelementptr %p700[%q] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i738 = arith.muli %gn, %four : i64
              %p739 = llvm.getelementptr %c40[%i738] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p740 = llvm.getelementptr %c41[%i738] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p741 = llvm.getelementptr %c42[%i738] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p742 = llvm.getelementptr %c43[%i738] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %p739, %p740, %p741, %p742, %p736, %p737 : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr
            }
          }
          scf.for %i = %zero to %pn step %one : i64 {
            %p743 = llvm.getelementptr %nwbuf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v744 = llvm.load %p743 : !llvm.ptr -> f32
            %p745 = llvm.getelementptr %stbuf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v744, %p745 : f32, !llvm.ptr
          }
          scf.for %pp = %zero to %p step %one : i64 {
            %i746 = arith.muli %pp, %n : i64
            %p747 = llvm.getelementptr %nwbuf[%i746] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p748 = llvm.getelementptr %stT[%pp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %r749:2 = scf.for %nn = %zero to %n step %one iter_args(%nr = %p747, %wt = %p748) -> (!llvm.ptr, !llvm.ptr) : i64 {
              %v750 = llvm.load %nr : !llvm.ptr -> f32
              llvm.store %v750, %wt : f32, !llvm.ptr
              %p751 = llvm.getelementptr %nr[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p752 = llvm.getelementptr %wt[%p] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %p751, %p752 : !llvm.ptr, !llvm.ptr
            }
          }
        }
        scf.for %i_1 = %zero to %pn step %one : i64 {
          %p753 = llvm.getelementptr %stbuf[%i_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v754 = llvm.load %p753 : !llvm.ptr -> f32
          %i755 = arith.addi %i141, %i_1 : i64
          %p756 = llvm.getelementptr %out[%i755] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v754, %p756 : f32, !llvm.ptr
        }
      }
    }
    return %ok : i32
  }
}
