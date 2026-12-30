// Candidate v6 for TileOps Mamba2FwdOp (ame_current): v5c scan + restructured chunk state.
// chunk_state: bw[l,n] = B[l,n]*w[l] table per (b,h,c) so the hot l loop is 2 instr per MAC
// (fmul x*bw; fadd acc); the state recurrence eend*st folds into the accumulator init, the result is
// written back to stbuf (no nwbuf, no copy pass). Scan = v5c: history as (4 l)x(4 p) register GEMM over n
// via stT[n,p] (chunk 0 skipped: the initial state is 0 by contract), intra loops reuse the accumulators.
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
    %stT = llvm.alloca %pn x f32 : (i64) -> !llvm.ptr
    %wbuf = llvm.alloca %q x f32 : (i64) -> !llvm.ptr
    %elbuf = llvm.alloca %q x f32 : (i64) -> !llvm.ptr
    %gbuf = llvm.alloca %qq x f32 : (i64) -> !llvm.ptr
    %qn = arith.muli %q, %n : i64
    %bwbuf = llvm.alloca %qn x f32 : (i64) -> !llvm.ptr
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
          %i152 = arith.muli %i151, %g : i64
          %i153 = arith.addi %i152, %grp136 : i64
          %i154 = arith.muli %i153, %n : i64
          %i155 = arith.subi %q, %one : i64
          %i156 = arith.addi %i145, %i155 : i64
          %p157 = llvm.getelementptr %dabuf[%i156] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v158 = llvm.load %p157 : !llvm.ptr -> f32
          %m159 = arith.mulf %v158, %log2e : f32
          %a160 = arith.addf %m159, %magic : f32
          %s161 = arith.subf %a160, %magic : f32
          %ni162 = arith.fptosi %s161 : f32 to i32
          %m163 = arith.mulf %s161, %ln2 : f32
          %s164 = arith.subf %v158, %m163 : f32
          %m165 = arith.mulf %s164, %c5040 : f32
          %a166 = arith.addf %m165, %c720 : f32
          %m167 = arith.mulf %a166, %s164 : f32
          %a168 = arith.addf %m167, %c120 : f32
          %m169 = arith.mulf %a168, %s164 : f32
          %a170 = arith.addf %m169, %c24 : f32
          %m171 = arith.mulf %a170, %s164 : f32
          %a172 = arith.addf %m171, %c6 : f32
          %m173 = arith.mulf %a172, %s164 : f32
          %a174 = arith.addf %m173, %half : f32
          %m175 = arith.mulf %a174, %s164 : f32
          %a176 = arith.addf %m175, %one_f : f32
          %m177 = arith.mulf %a176, %s164 : f32
          %a178 = arith.addf %m177, %one_f : f32
          %sm179 = arith.cmpi slt, %ni162, %m126 : i32
          %ei180 = arith.addi %ni162, %c127 : i32
          %sh181 = arith.shli %ei180, %c23 : i32
          %sb182 = arith.select %sm179, %zero_i, %sh181 : i32
          %sf183 = arith.bitcast %sb182 : i32 to f32
          %m184 = arith.mulf %a178, %sf183 : f32
          scf.for %l = %zero to %q step %one : i64 {
            %i185 = arith.addi %i145, %l : i64
            %p186 = llvm.getelementptr %dabuf[%i185] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v187 = llvm.load %p186 : !llvm.ptr -> f32
            %s188 = arith.subf %v158, %v187 : f32
            %m189 = arith.mulf %s188, %log2e : f32
            %a190 = arith.addf %m189, %magic : f32
            %s191 = arith.subf %a190, %magic : f32
            %ni192 = arith.fptosi %s191 : f32 to i32
            %m193 = arith.mulf %s191, %ln2 : f32
            %s194 = arith.subf %s188, %m193 : f32
            %m195 = arith.mulf %s194, %c5040 : f32
            %a196 = arith.addf %m195, %c720 : f32
            %m197 = arith.mulf %a196, %s194 : f32
            %a198 = arith.addf %m197, %c120 : f32
            %m199 = arith.mulf %a198, %s194 : f32
            %a200 = arith.addf %m199, %c24 : f32
            %m201 = arith.mulf %a200, %s194 : f32
            %a202 = arith.addf %m201, %c6 : f32
            %m203 = arith.mulf %a202, %s194 : f32
            %a204 = arith.addf %m203, %half : f32
            %m205 = arith.mulf %a204, %s194 : f32
            %a206 = arith.addf %m205, %one_f : f32
            %m207 = arith.mulf %a206, %s194 : f32
            %a208 = arith.addf %m207, %one_f : f32
            %sm209 = arith.cmpi slt, %ni192, %m126 : i32
            %ei210 = arith.addi %ni192, %c127 : i32
            %sh211 = arith.shli %ei210, %c23 : i32
            %sb212 = arith.select %sm209, %zero_i, %sh211 : i32
            %sf213 = arith.bitcast %sb212 : i32 to f32
            %m214 = arith.mulf %a208, %sf213 : f32
            %p215 = llvm.getelementptr %dbuf[%i185] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v216 = llvm.load %p215 : !llvm.ptr -> f32
            %m217 = arith.mulf %m214, %v216 : f32
            %p218 = llvm.getelementptr %wbuf[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %m217, %p218 : f32, !llvm.ptr
          }
          scf.for %l = %zero to %q step %one : i64 {
            %p219 = llvm.getelementptr %wbuf[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v220 = llvm.load %p219 : !llvm.ptr -> f32
            %i221 = arith.muli %l, %gn : i64
            %i222 = arith.muli %l, %n : i64
            scf.for %nb = %zero to %nt step %one : i64 {
              %i223 = arith.muli %nb, %four : i64
              %i224 = arith.addi %i221, %i223 : i64
              %i225 = arith.addi %i154, %i224 : i64
              %i226 = arith.muli %nb, %four : i64
              %i227 = arith.addi %i222, %i226 : i64
              %p228 = llvm.getelementptr %bmat[%i225] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p229 = llvm.getelementptr %bwbuf[%i227] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p230 = llvm.getelementptr %p228[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v231 = llvm.load %p230 : !llvm.ptr -> f32
              %m232 = arith.mulf %v231, %v220 : f32
              %p233 = llvm.getelementptr %p229[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %m232, %p233 : f32, !llvm.ptr
              %p234 = llvm.getelementptr %p228[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v235 = llvm.load %p234 : !llvm.ptr -> f32
              %m236 = arith.mulf %v235, %v220 : f32
              %p237 = llvm.getelementptr %p229[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %m236, %p237 : f32, !llvm.ptr
              %p238 = llvm.getelementptr %p228[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v239 = llvm.load %p238 : !llvm.ptr -> f32
              %m240 = arith.mulf %v239, %v220 : f32
              %p241 = llvm.getelementptr %p229[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %m240, %p241 : f32, !llvm.ptr
              %p242 = llvm.getelementptr %p228[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v243 = llvm.load %p242 : !llvm.ptr -> f32
              %m244 = arith.mulf %v243, %v220 : f32
              %p245 = llvm.getelementptr %p229[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %m244, %p245 : f32, !llvm.ptr
            }
          }
          %i246 = arith.muli %i151, %h : i64
          %i247 = arith.addi %i246, %hh : i64
          %i248 = arith.muli %i247, %p : i64
          %i249 = arith.muli %two, %n : i64
          %i250 = arith.muli %three, %n : i64
          scf.for %pb = %zero to %pt step %one : i64 {
            %i251 = arith.muli %pb, %four : i64
            %i252 = arith.addi %i248, %i251 : i64
            %p253 = llvm.getelementptr %x[%i252] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i254 = arith.muli %pb, %four : i64
            %i255 = arith.muli %i254, %n : i64
            scf.for %nb = %zero to %nt step %one : i64 {
              %i256 = arith.muli %nb, %four : i64
              %p257 = llvm.getelementptr %bwbuf[%i256] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i258 = arith.muli %nb, %four : i64
              %i259 = arith.addi %i255, %i258 : i64
              %p260 = llvm.getelementptr %stbuf[%i259] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i261 = arith.addi %i259, %n : i64
              %p262 = llvm.getelementptr %stbuf[%i261] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i263 = arith.addi %i259, %i249 : i64
              %p264 = llvm.getelementptr %stbuf[%i263] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i265 = arith.addi %i259, %i250 : i64
              %p266 = llvm.getelementptr %stbuf[%i265] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p267 = llvm.getelementptr %p260[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v268 = llvm.load %p267 : !llvm.ptr -> f32
              %m269 = arith.mulf %m184, %v268 : f32
              %p270 = llvm.getelementptr %p260[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v271 = llvm.load %p270 : !llvm.ptr -> f32
              %m272 = arith.mulf %m184, %v271 : f32
              %p273 = llvm.getelementptr %p260[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v274 = llvm.load %p273 : !llvm.ptr -> f32
              %m275 = arith.mulf %m184, %v274 : f32
              %p276 = llvm.getelementptr %p260[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v277 = llvm.load %p276 : !llvm.ptr -> f32
              %m278 = arith.mulf %m184, %v277 : f32
              %p279 = llvm.getelementptr %p262[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v280 = llvm.load %p279 : !llvm.ptr -> f32
              %m281 = arith.mulf %m184, %v280 : f32
              %p282 = llvm.getelementptr %p262[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v283 = llvm.load %p282 : !llvm.ptr -> f32
              %m284 = arith.mulf %m184, %v283 : f32
              %p285 = llvm.getelementptr %p262[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v286 = llvm.load %p285 : !llvm.ptr -> f32
              %m287 = arith.mulf %m184, %v286 : f32
              %p288 = llvm.getelementptr %p262[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v289 = llvm.load %p288 : !llvm.ptr -> f32
              %m290 = arith.mulf %m184, %v289 : f32
              %p291 = llvm.getelementptr %p264[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v292 = llvm.load %p291 : !llvm.ptr -> f32
              %m293 = arith.mulf %m184, %v292 : f32
              %p294 = llvm.getelementptr %p264[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v295 = llvm.load %p294 : !llvm.ptr -> f32
              %m296 = arith.mulf %m184, %v295 : f32
              %p297 = llvm.getelementptr %p264[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v298 = llvm.load %p297 : !llvm.ptr -> f32
              %m299 = arith.mulf %m184, %v298 : f32
              %p300 = llvm.getelementptr %p264[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v301 = llvm.load %p300 : !llvm.ptr -> f32
              %m302 = arith.mulf %m184, %v301 : f32
              %p303 = llvm.getelementptr %p266[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v304 = llvm.load %p303 : !llvm.ptr -> f32
              %m305 = arith.mulf %m184, %v304 : f32
              %p306 = llvm.getelementptr %p266[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v307 = llvm.load %p306 : !llvm.ptr -> f32
              %m308 = arith.mulf %m184, %v307 : f32
              %p309 = llvm.getelementptr %p266[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v310 = llvm.load %p309 : !llvm.ptr -> f32
              %m311 = arith.mulf %m184, %v310 : f32
              %p312 = llvm.getelementptr %p266[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v313 = llvm.load %p312 : !llvm.ptr -> f32
              %m314 = arith.mulf %m184, %v313 : f32
              %r315:18 = scf.for %l = %zero to %q step %one iter_args(%a00 = %m269, %a01 = %m272, %a02 = %m275, %a03 = %m278, %a10 = %m281, %a11 = %m284, %a12 = %m287, %a13 = %m290, %a20 = %m293, %a21 = %m296, %a22 = %m299, %a23 = %m302, %a30 = %m305, %a31 = %m308, %a32 = %m311, %a33 = %m314, %xp = %p253, %bp = %p257) -> (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) : i64 {
                %p316 = llvm.getelementptr %xp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v317 = llvm.load %p316 : !llvm.ptr -> f32
                %p318 = llvm.getelementptr %xp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v319 = llvm.load %p318 : !llvm.ptr -> f32
                %p320 = llvm.getelementptr %xp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v321 = llvm.load %p320 : !llvm.ptr -> f32
                %p322 = llvm.getelementptr %xp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v323 = llvm.load %p322 : !llvm.ptr -> f32
                %p324 = llvm.getelementptr %bp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v325 = llvm.load %p324 : !llvm.ptr -> f32
                %p326 = llvm.getelementptr %bp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v327 = llvm.load %p326 : !llvm.ptr -> f32
                %p328 = llvm.getelementptr %bp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v329 = llvm.load %p328 : !llvm.ptr -> f32
                %p330 = llvm.getelementptr %bp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v331 = llvm.load %p330 : !llvm.ptr -> f32
                %m332 = arith.mulf %v317, %v325 : f32
                %a333 = arith.addf %a00, %m332 : f32
                %m334 = arith.mulf %v317, %v327 : f32
                %a335 = arith.addf %a01, %m334 : f32
                %m336 = arith.mulf %v317, %v329 : f32
                %a337 = arith.addf %a02, %m336 : f32
                %m338 = arith.mulf %v317, %v331 : f32
                %a339 = arith.addf %a03, %m338 : f32
                %m340 = arith.mulf %v319, %v325 : f32
                %a341 = arith.addf %a10, %m340 : f32
                %m342 = arith.mulf %v319, %v327 : f32
                %a343 = arith.addf %a11, %m342 : f32
                %m344 = arith.mulf %v319, %v329 : f32
                %a345 = arith.addf %a12, %m344 : f32
                %m346 = arith.mulf %v319, %v331 : f32
                %a347 = arith.addf %a13, %m346 : f32
                %m348 = arith.mulf %v321, %v325 : f32
                %a349 = arith.addf %a20, %m348 : f32
                %m350 = arith.mulf %v321, %v327 : f32
                %a351 = arith.addf %a21, %m350 : f32
                %m352 = arith.mulf %v321, %v329 : f32
                %a353 = arith.addf %a22, %m352 : f32
                %m354 = arith.mulf %v321, %v331 : f32
                %a355 = arith.addf %a23, %m354 : f32
                %m356 = arith.mulf %v323, %v325 : f32
                %a357 = arith.addf %a30, %m356 : f32
                %m358 = arith.mulf %v323, %v327 : f32
                %a359 = arith.addf %a31, %m358 : f32
                %m360 = arith.mulf %v323, %v329 : f32
                %a361 = arith.addf %a32, %m360 : f32
                %m362 = arith.mulf %v323, %v331 : f32
                %a363 = arith.addf %a33, %m362 : f32
                %p364 = llvm.getelementptr %xp[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p365 = llvm.getelementptr %bp[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a333, %a335, %a337, %a339, %a341, %a343, %a345, %a347, %a349, %a351, %a353, %a355, %a357, %a359, %a361, %a363, %p364, %p365 : f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr
              }
              %p366 = llvm.getelementptr %p260[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r315#0, %p366 : f32, !llvm.ptr
              %p367 = llvm.getelementptr %p260[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r315#1, %p367 : f32, !llvm.ptr
              %p368 = llvm.getelementptr %p260[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r315#2, %p368 : f32, !llvm.ptr
              %p369 = llvm.getelementptr %p260[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r315#3, %p369 : f32, !llvm.ptr
              %p370 = llvm.getelementptr %p262[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r315#4, %p370 : f32, !llvm.ptr
              %p371 = llvm.getelementptr %p262[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r315#5, %p371 : f32, !llvm.ptr
              %p372 = llvm.getelementptr %p262[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r315#6, %p372 : f32, !llvm.ptr
              %p373 = llvm.getelementptr %p262[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r315#7, %p373 : f32, !llvm.ptr
              %p374 = llvm.getelementptr %p264[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r315#8, %p374 : f32, !llvm.ptr
              %p375 = llvm.getelementptr %p264[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r315#9, %p375 : f32, !llvm.ptr
              %p376 = llvm.getelementptr %p264[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r315#10, %p376 : f32, !llvm.ptr
              %p377 = llvm.getelementptr %p264[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r315#11, %p377 : f32, !llvm.ptr
              %p378 = llvm.getelementptr %p266[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r315#12, %p378 : f32, !llvm.ptr
              %p379 = llvm.getelementptr %p266[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r315#13, %p379 : f32, !llvm.ptr
              %p380 = llvm.getelementptr %p266[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r315#14, %p380 : f32, !llvm.ptr
              %p381 = llvm.getelementptr %p266[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r315#15, %p381 : f32, !llvm.ptr
            }
          }
          scf.for %l = %zero to %q step %one : i64 {
            %i382 = arith.addi %i145, %l : i64
            %p383 = llvm.getelementptr %dabuf[%i382] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v384 = llvm.load %p383 : !llvm.ptr -> f32
            %m385 = arith.mulf %v384, %log2e : f32
            %a386 = arith.addf %m385, %magic : f32
            %s387 = arith.subf %a386, %magic : f32
            %ni388 = arith.fptosi %s387 : f32 to i32
            %m389 = arith.mulf %s387, %ln2 : f32
            %s390 = arith.subf %v384, %m389 : f32
            %m391 = arith.mulf %s390, %c5040 : f32
            %a392 = arith.addf %m391, %c720 : f32
            %m393 = arith.mulf %a392, %s390 : f32
            %a394 = arith.addf %m393, %c120 : f32
            %m395 = arith.mulf %a394, %s390 : f32
            %a396 = arith.addf %m395, %c24 : f32
            %m397 = arith.mulf %a396, %s390 : f32
            %a398 = arith.addf %m397, %c6 : f32
            %m399 = arith.mulf %a398, %s390 : f32
            %a400 = arith.addf %m399, %half : f32
            %m401 = arith.mulf %a400, %s390 : f32
            %a402 = arith.addf %m401, %one_f : f32
            %m403 = arith.mulf %a402, %s390 : f32
            %a404 = arith.addf %m403, %one_f : f32
            %sm405 = arith.cmpi slt, %ni388, %m126 : i32
            %ei406 = arith.addi %ni388, %c127 : i32
            %sh407 = arith.shli %ei406, %c23 : i32
            %sb408 = arith.select %sm405, %zero_i, %sh407 : i32
            %sf409 = arith.bitcast %sb408 : i32 to f32
            %m410 = arith.mulf %a404, %sf409 : f32
            %p411 = llvm.getelementptr %elbuf[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %m410, %p411 : f32, !llvm.ptr
          }
          scf.for %l = %zero to %q step %one : i64 {
            %i412 = arith.addi %i145, %l : i64
            %p413 = llvm.getelementptr %dabuf[%i412] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v414 = llvm.load %p413 : !llvm.ptr -> f32
            %i415 = arith.muli %l, %q : i64
            %i416 = arith.addi %i149, %i415 : i64
            scf.for %ss = %zero to %l step %one : i64 {
              %i417 = arith.addi %i416, %ss : i64
              %p418 = llvm.getelementptr %cbbuf[%i417] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v419 = llvm.load %p418 : !llvm.ptr -> f32
              %i420 = arith.addi %i145, %ss : i64
              %p421 = llvm.getelementptr %dabuf[%i420] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v422 = llvm.load %p421 : !llvm.ptr -> f32
              %s423 = arith.subf %v414, %v422 : f32
              %m424 = arith.mulf %s423, %log2e : f32
              %a425 = arith.addf %m424, %magic : f32
              %s426 = arith.subf %a425, %magic : f32
              %ni427 = arith.fptosi %s426 : f32 to i32
              %m428 = arith.mulf %s426, %ln2 : f32
              %s429 = arith.subf %s423, %m428 : f32
              %m430 = arith.mulf %s429, %c5040 : f32
              %a431 = arith.addf %m430, %c720 : f32
              %m432 = arith.mulf %a431, %s429 : f32
              %a433 = arith.addf %m432, %c120 : f32
              %m434 = arith.mulf %a433, %s429 : f32
              %a435 = arith.addf %m434, %c24 : f32
              %m436 = arith.mulf %a435, %s429 : f32
              %a437 = arith.addf %m436, %c6 : f32
              %m438 = arith.mulf %a437, %s429 : f32
              %a439 = arith.addf %m438, %half : f32
              %m440 = arith.mulf %a439, %s429 : f32
              %a441 = arith.addf %m440, %one_f : f32
              %m442 = arith.mulf %a441, %s429 : f32
              %a443 = arith.addf %m442, %one_f : f32
              %sm444 = arith.cmpi slt, %ni427, %m126 : i32
              %ei445 = arith.addi %ni427, %c127 : i32
              %sh446 = arith.shli %ei445, %c23 : i32
              %sb447 = arith.select %sm444, %zero_i, %sh446 : i32
              %sf448 = arith.bitcast %sb447 : i32 to f32
              %m449 = arith.mulf %a443, %sf448 : f32
              %p450 = llvm.getelementptr %dbuf[%i420] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v451 = llvm.load %p450 : !llvm.ptr -> f32
              %i452 = arith.addi %i415, %ss : i64
              %m453 = arith.mulf %v419, %m449 : f32
              %m454 = arith.mulf %m453, %v451 : f32
              %p455 = llvm.getelementptr %gbuf[%i452] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %m454, %p455 : f32, !llvm.ptr
            }
            %i456 = arith.addi %i416, %l : i64
            %p457 = llvm.getelementptr %cbbuf[%i456] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v458 = llvm.load %p457 : !llvm.ptr -> f32
            %p459 = llvm.getelementptr %dbuf[%i412] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v460 = llvm.load %p459 : !llvm.ptr -> f32
            %i461 = arith.addi %i415, %l : i64
            %m462 = arith.mulf %v458, %v460 : f32
            %p463 = llvm.getelementptr %gbuf[%i461] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %m462, %p463 : f32, !llvm.ptr
          }
          %cn464 = arith.cmpi ne, %c, %zero : i64
          %nb465 = arith.select %cn464, %n, %zero : i64
          %i466 = arith.muli %i151, %g : i64
          %i467 = arith.addi %i466, %grp136 : i64
          %i468 = arith.muli %i467, %n : i64
          %i469 = arith.muli %i151, %h : i64
          %i470 = arith.addi %i469, %hh : i64
          %i471 = arith.muli %i470, %p : i64
          scf.for %pb = %zero to %pt step %one : i64 {
            %i472 = arith.muli %pb, %four : i64
            %p473 = llvm.getelementptr %stT[%i472] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i474 = arith.muli %i151, %h : i64
            %i475 = arith.addi %i474, %hh : i64
            %i476 = arith.muli %i475, %p : i64
            %i477 = arith.addi %i476, %i472 : i64
            %p478 = llvm.getelementptr %x[%i477] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i479 = arith.addi %i471, %i472 : i64
            %p480 = llvm.getelementptr %out[%i479] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p481 = llvm.getelementptr %gbuf[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i482 = arith.muli %zero, %gn : i64
            %i483 = arith.addi %i468, %i482 : i64
            %p484 = llvm.getelementptr %cmat[%i483] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i485 = arith.muli %one, %gn : i64
            %i486 = arith.addi %i468, %i485 : i64
            %p487 = llvm.getelementptr %cmat[%i486] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i488 = arith.muli %two, %gn : i64
            %i489 = arith.addi %i468, %i488 : i64
            %p490 = llvm.getelementptr %cmat[%i489] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i491 = arith.muli %three, %gn : i64
            %i492 = arith.addi %i468, %i491 : i64
            %p493 = llvm.getelementptr %cmat[%i492] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %r494:6 = scf.for %l4 = %zero to %lt step %one iter_args(%c40 = %p484, %c41 = %p487, %c42 = %p490, %c43 = %p493, %orow = %p480, %grow = %p481) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
              %r495:21 = scf.for %nn = %zero to %nb465 step %one iter_args(%h00 = %zero_f, %h01 = %zero_f, %h02 = %zero_f, %h03 = %zero_f, %h10 = %zero_f, %h11 = %zero_f, %h12 = %zero_f, %h13 = %zero_f, %h20 = %zero_f, %h21 = %zero_f, %h22 = %zero_f, %h23 = %zero_f, %h30 = %zero_f, %h31 = %zero_f, %h32 = %zero_f, %h33 = %zero_f, %sp = %p473, %cp0 = %c40, %cp1 = %c41, %cp2 = %c42, %cp3 = %c43) -> (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
                %p496 = llvm.getelementptr %sp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v497 = llvm.load %p496 : !llvm.ptr -> f32
                %p498 = llvm.getelementptr %sp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v499 = llvm.load %p498 : !llvm.ptr -> f32
                %p500 = llvm.getelementptr %sp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v501 = llvm.load %p500 : !llvm.ptr -> f32
                %p502 = llvm.getelementptr %sp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v503 = llvm.load %p502 : !llvm.ptr -> f32
                %v504 = llvm.load %cp0 : !llvm.ptr -> f32
                %v505 = llvm.load %cp1 : !llvm.ptr -> f32
                %v506 = llvm.load %cp2 : !llvm.ptr -> f32
                %v507 = llvm.load %cp3 : !llvm.ptr -> f32
                %m508 = arith.mulf %v504, %v497 : f32
                %a509 = arith.addf %h00, %m508 : f32
                %m510 = arith.mulf %v504, %v499 : f32
                %a511 = arith.addf %h01, %m510 : f32
                %m512 = arith.mulf %v504, %v501 : f32
                %a513 = arith.addf %h02, %m512 : f32
                %m514 = arith.mulf %v504, %v503 : f32
                %a515 = arith.addf %h03, %m514 : f32
                %m516 = arith.mulf %v505, %v497 : f32
                %a517 = arith.addf %h10, %m516 : f32
                %m518 = arith.mulf %v505, %v499 : f32
                %a519 = arith.addf %h11, %m518 : f32
                %m520 = arith.mulf %v505, %v501 : f32
                %a521 = arith.addf %h12, %m520 : f32
                %m522 = arith.mulf %v505, %v503 : f32
                %a523 = arith.addf %h13, %m522 : f32
                %m524 = arith.mulf %v506, %v497 : f32
                %a525 = arith.addf %h20, %m524 : f32
                %m526 = arith.mulf %v506, %v499 : f32
                %a527 = arith.addf %h21, %m526 : f32
                %m528 = arith.mulf %v506, %v501 : f32
                %a529 = arith.addf %h22, %m528 : f32
                %m530 = arith.mulf %v506, %v503 : f32
                %a531 = arith.addf %h23, %m530 : f32
                %m532 = arith.mulf %v507, %v497 : f32
                %a533 = arith.addf %h30, %m532 : f32
                %m534 = arith.mulf %v507, %v499 : f32
                %a535 = arith.addf %h31, %m534 : f32
                %m536 = arith.mulf %v507, %v501 : f32
                %a537 = arith.addf %h32, %m536 : f32
                %m538 = arith.mulf %v507, %v503 : f32
                %a539 = arith.addf %h33, %m538 : f32
                %p540 = llvm.getelementptr %sp[%p] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p541 = llvm.getelementptr %cp0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p542 = llvm.getelementptr %cp1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p543 = llvm.getelementptr %cp2[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p544 = llvm.getelementptr %cp3[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a509, %a511, %a513, %a515, %a517, %a519, %a521, %a523, %a525, %a527, %a529, %a531, %a533, %a535, %a537, %a539, %p540, %p541, %p542, %p543, %p544 : f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr
              }
              %i545 = arith.muli %l4, %four : i64
              %i546 = arith.addi %i545, %zero : i64
              %p547 = llvm.getelementptr %elbuf[%i546] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v548 = llvm.load %p547 : !llvm.ptr -> f32
              %m549 = arith.mulf %r495#0, %v548 : f32
              %m550 = arith.mulf %r495#1, %v548 : f32
              %m551 = arith.mulf %r495#2, %v548 : f32
              %m552 = arith.mulf %r495#3, %v548 : f32
              %i553 = arith.muli %l4, %four : i64
              %i554 = arith.addi %i553, %one : i64
              %r555:6 = scf.for %ss = %zero to %i554 step %one iter_args(%y00 = %m549, %y01 = %m550, %y02 = %m551, %y03 = %m552, %gp = %grow, %xp = %p478) -> (f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) : i64 {
                %v556 = llvm.load %gp : !llvm.ptr -> f32
                %p557 = llvm.getelementptr %xp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v558 = llvm.load %p557 : !llvm.ptr -> f32
                %p559 = llvm.getelementptr %xp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v560 = llvm.load %p559 : !llvm.ptr -> f32
                %p561 = llvm.getelementptr %xp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v562 = llvm.load %p561 : !llvm.ptr -> f32
                %p563 = llvm.getelementptr %xp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v564 = llvm.load %p563 : !llvm.ptr -> f32
                %m565 = arith.mulf %v556, %v558 : f32
                %a566 = arith.addf %y00, %m565 : f32
                %m567 = arith.mulf %v556, %v560 : f32
                %a568 = arith.addf %y01, %m567 : f32
                %m569 = arith.mulf %v556, %v562 : f32
                %a570 = arith.addf %y02, %m569 : f32
                %m571 = arith.mulf %v556, %v564 : f32
                %a572 = arith.addf %y03, %m571 : f32
                %p573 = llvm.getelementptr %gp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p574 = llvm.getelementptr %xp[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a566, %a568, %a570, %a572, %p573, %p574 : f32, f32, f32, f32, !llvm.ptr, !llvm.ptr
              }
              %p575 = llvm.getelementptr %orow[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r555#0, %p575 : f32, !llvm.ptr
              %p576 = llvm.getelementptr %orow[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r555#1, %p576 : f32, !llvm.ptr
              %p577 = llvm.getelementptr %orow[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r555#2, %p577 : f32, !llvm.ptr
              %p578 = llvm.getelementptr %orow[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r555#3, %p578 : f32, !llvm.ptr
              %p579 = llvm.getelementptr %orow[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p580 = llvm.getelementptr %grow[%q] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i581 = arith.muli %l4, %four : i64
              %i582 = arith.addi %i581, %one : i64
              %p583 = llvm.getelementptr %elbuf[%i582] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v584 = llvm.load %p583 : !llvm.ptr -> f32
              %m585 = arith.mulf %r495#4, %v584 : f32
              %m586 = arith.mulf %r495#5, %v584 : f32
              %m587 = arith.mulf %r495#6, %v584 : f32
              %m588 = arith.mulf %r495#7, %v584 : f32
              %i589 = arith.muli %l4, %four : i64
              %i590 = arith.addi %i589, %two : i64
              %r591:6 = scf.for %ss = %zero to %i590 step %one iter_args(%y10 = %m585, %y11 = %m586, %y12 = %m587, %y13 = %m588, %gp = %p580, %xp = %p478) -> (f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) : i64 {
                %v592 = llvm.load %gp : !llvm.ptr -> f32
                %p593 = llvm.getelementptr %xp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v594 = llvm.load %p593 : !llvm.ptr -> f32
                %p595 = llvm.getelementptr %xp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v596 = llvm.load %p595 : !llvm.ptr -> f32
                %p597 = llvm.getelementptr %xp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v598 = llvm.load %p597 : !llvm.ptr -> f32
                %p599 = llvm.getelementptr %xp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v600 = llvm.load %p599 : !llvm.ptr -> f32
                %m601 = arith.mulf %v592, %v594 : f32
                %a602 = arith.addf %y10, %m601 : f32
                %m603 = arith.mulf %v592, %v596 : f32
                %a604 = arith.addf %y11, %m603 : f32
                %m605 = arith.mulf %v592, %v598 : f32
                %a606 = arith.addf %y12, %m605 : f32
                %m607 = arith.mulf %v592, %v600 : f32
                %a608 = arith.addf %y13, %m607 : f32
                %p609 = llvm.getelementptr %gp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p610 = llvm.getelementptr %xp[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a602, %a604, %a606, %a608, %p609, %p610 : f32, f32, f32, f32, !llvm.ptr, !llvm.ptr
              }
              %p611 = llvm.getelementptr %p579[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r591#0, %p611 : f32, !llvm.ptr
              %p612 = llvm.getelementptr %p579[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r591#1, %p612 : f32, !llvm.ptr
              %p613 = llvm.getelementptr %p579[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r591#2, %p613 : f32, !llvm.ptr
              %p614 = llvm.getelementptr %p579[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r591#3, %p614 : f32, !llvm.ptr
              %p615 = llvm.getelementptr %p579[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p616 = llvm.getelementptr %p580[%q] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i617 = arith.muli %l4, %four : i64
              %i618 = arith.addi %i617, %two : i64
              %p619 = llvm.getelementptr %elbuf[%i618] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v620 = llvm.load %p619 : !llvm.ptr -> f32
              %m621 = arith.mulf %r495#8, %v620 : f32
              %m622 = arith.mulf %r495#9, %v620 : f32
              %m623 = arith.mulf %r495#10, %v620 : f32
              %m624 = arith.mulf %r495#11, %v620 : f32
              %i625 = arith.muli %l4, %four : i64
              %i626 = arith.addi %i625, %three : i64
              %r627:6 = scf.for %ss = %zero to %i626 step %one iter_args(%y20 = %m621, %y21 = %m622, %y22 = %m623, %y23 = %m624, %gp = %p616, %xp = %p478) -> (f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) : i64 {
                %v628 = llvm.load %gp : !llvm.ptr -> f32
                %p629 = llvm.getelementptr %xp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v630 = llvm.load %p629 : !llvm.ptr -> f32
                %p631 = llvm.getelementptr %xp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v632 = llvm.load %p631 : !llvm.ptr -> f32
                %p633 = llvm.getelementptr %xp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v634 = llvm.load %p633 : !llvm.ptr -> f32
                %p635 = llvm.getelementptr %xp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v636 = llvm.load %p635 : !llvm.ptr -> f32
                %m637 = arith.mulf %v628, %v630 : f32
                %a638 = arith.addf %y20, %m637 : f32
                %m639 = arith.mulf %v628, %v632 : f32
                %a640 = arith.addf %y21, %m639 : f32
                %m641 = arith.mulf %v628, %v634 : f32
                %a642 = arith.addf %y22, %m641 : f32
                %m643 = arith.mulf %v628, %v636 : f32
                %a644 = arith.addf %y23, %m643 : f32
                %p645 = llvm.getelementptr %gp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p646 = llvm.getelementptr %xp[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a638, %a640, %a642, %a644, %p645, %p646 : f32, f32, f32, f32, !llvm.ptr, !llvm.ptr
              }
              %p647 = llvm.getelementptr %p615[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r627#0, %p647 : f32, !llvm.ptr
              %p648 = llvm.getelementptr %p615[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r627#1, %p648 : f32, !llvm.ptr
              %p649 = llvm.getelementptr %p615[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r627#2, %p649 : f32, !llvm.ptr
              %p650 = llvm.getelementptr %p615[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r627#3, %p650 : f32, !llvm.ptr
              %p651 = llvm.getelementptr %p615[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p652 = llvm.getelementptr %p616[%q] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i653 = arith.muli %l4, %four : i64
              %i654 = arith.addi %i653, %three : i64
              %p655 = llvm.getelementptr %elbuf[%i654] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v656 = llvm.load %p655 : !llvm.ptr -> f32
              %m657 = arith.mulf %r495#12, %v656 : f32
              %m658 = arith.mulf %r495#13, %v656 : f32
              %m659 = arith.mulf %r495#14, %v656 : f32
              %m660 = arith.mulf %r495#15, %v656 : f32
              %i661 = arith.muli %l4, %four : i64
              %k662 = arith.constant 4 : i64
              %i663 = arith.addi %i661, %k662 : i64
              %r664:6 = scf.for %ss = %zero to %i663 step %one iter_args(%y30 = %m657, %y31 = %m658, %y32 = %m659, %y33 = %m660, %gp = %p652, %xp = %p478) -> (f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) : i64 {
                %v665 = llvm.load %gp : !llvm.ptr -> f32
                %p666 = llvm.getelementptr %xp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v667 = llvm.load %p666 : !llvm.ptr -> f32
                %p668 = llvm.getelementptr %xp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v669 = llvm.load %p668 : !llvm.ptr -> f32
                %p670 = llvm.getelementptr %xp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v671 = llvm.load %p670 : !llvm.ptr -> f32
                %p672 = llvm.getelementptr %xp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v673 = llvm.load %p672 : !llvm.ptr -> f32
                %m674 = arith.mulf %v665, %v667 : f32
                %a675 = arith.addf %y30, %m674 : f32
                %m676 = arith.mulf %v665, %v669 : f32
                %a677 = arith.addf %y31, %m676 : f32
                %m678 = arith.mulf %v665, %v671 : f32
                %a679 = arith.addf %y32, %m678 : f32
                %m680 = arith.mulf %v665, %v673 : f32
                %a681 = arith.addf %y33, %m680 : f32
                %p682 = llvm.getelementptr %gp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p683 = llvm.getelementptr %xp[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a675, %a677, %a679, %a681, %p682, %p683 : f32, f32, f32, f32, !llvm.ptr, !llvm.ptr
              }
              %p684 = llvm.getelementptr %p651[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r664#0, %p684 : f32, !llvm.ptr
              %p685 = llvm.getelementptr %p651[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r664#1, %p685 : f32, !llvm.ptr
              %p686 = llvm.getelementptr %p651[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r664#2, %p686 : f32, !llvm.ptr
              %p687 = llvm.getelementptr %p651[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r664#3, %p687 : f32, !llvm.ptr
              %p688 = llvm.getelementptr %p651[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p689 = llvm.getelementptr %p652[%q] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i690 = arith.muli %gn, %four : i64
              %p691 = llvm.getelementptr %c40[%i690] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p692 = llvm.getelementptr %c41[%i690] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p693 = llvm.getelementptr %c42[%i690] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p694 = llvm.getelementptr %c43[%i690] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %p691, %p692, %p693, %p694, %p688, %p689 : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr
            }
          }
          scf.for %pp = %zero to %p step %one : i64 {
            %i695 = arith.muli %pp, %n : i64
            %p696 = llvm.getelementptr %stbuf[%i695] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p697 = llvm.getelementptr %stT[%pp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %r698:2 = scf.for %nn = %zero to %n step %one iter_args(%nr = %p696, %wt = %p697) -> (!llvm.ptr, !llvm.ptr) : i64 {
              %v699 = llvm.load %nr : !llvm.ptr -> f32
              llvm.store %v699, %wt : f32, !llvm.ptr
              %p700 = llvm.getelementptr %nr[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p701 = llvm.getelementptr %wt[%p] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %p700, %p701 : !llvm.ptr, !llvm.ptr
            }
          }
        }
        scf.for %i_1 = %zero to %pn step %one : i64 {
          %p702 = llvm.getelementptr %stbuf[%i_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v703 = llvm.load %p702 : !llvm.ptr -> f32
          %i704 = arith.addi %i141, %i_1 : i64
          %p705 = llvm.getelementptr %out[%i704] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v703, %p705 : f32, !llvm.ptr
        }
      }
    }
    return %ok : i32
  }
}
