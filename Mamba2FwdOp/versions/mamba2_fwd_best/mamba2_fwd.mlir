// Candidate v3 for TileOps Mamba2FwdOp (ame_current): T1 register blocking + strength-reduced
// addressing on top of v2 (T2 invariant tables). chunk_state uses 4x4 output blocks with 16 f32
// accumulators in registers carried through the l loop (1 back-edge per l, not per (p,n,l)); the
// scan processes 4 p's per turn sharing the C[l,n] / g[l,s] loads; CB n-loop unrolled x4.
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
    %bs_n = arith.muli %b, %s : i64
    %bh = arith.muli %b, %h : i64
    %yblk_n = arith.muli %bs_n, %hp : i64   // y block = B*S*H*P elements; final_states follow
    %bhnc = arith.muli %bh, %nc : i64
    %dtab = arith.muli %bhnc, %q : i64
    %bnc = arith.muli %b, %nc : i64
    %cbtab = arith.muli %bnc, %gn : i64
    %cbtab_1 = arith.muli %cbtab, %qq : i64
    %pt = arith.divsi %p, %four : i64
    %nt = arith.divsi %n, %four : i64
    %dbuf = llvm.alloca %dtab x f32 : (i64) -> !llvm.ptr
    %dabuf = llvm.alloca %dtab x f32 : (i64) -> !llvm.ptr
    %cbbuf = llvm.alloca %cbtab_1 x f32 : (i64) -> !llvm.ptr
    %stbuf = llvm.alloca %pn x f32 : (i64) -> !llvm.ptr
    %nwbuf = llvm.alloca %pn x f32 : (i64) -> !llvm.ptr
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
        }
        scf.for %c = %zero to %nc step %one : i64 {
          %i143 = arith.addi %i138, %c : i64
          %i144 = arith.muli %i143, %q : i64
          %i145 = arith.addi %i139, %c : i64
          %i146 = arith.muli %i145, %g : i64
          %i147 = arith.addi %i146, %grp136 : i64
          %i148 = arith.muli %i147, %qq : i64
          %i149 = arith.muli %c, %q : i64
          %i150 = arith.addi %i134, %i149 : i64
          %i151 = arith.subi %q, %one : i64
          %i152 = arith.addi %i144, %i151 : i64
          %p153 = llvm.getelementptr %dabuf[%i152] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v154 = llvm.load %p153 : !llvm.ptr -> f32
          %m155 = arith.mulf %v154, %log2e : f32
          %a156 = arith.addf %m155, %magic : f32
          %s157 = arith.subf %a156, %magic : f32
          %ni158 = arith.fptosi %s157 : f32 to i32
          %m159 = arith.mulf %s157, %ln2 : f32
          %s160 = arith.subf %v154, %m159 : f32
          %m161 = arith.mulf %s160, %c5040 : f32
          %a162 = arith.addf %m161, %c720 : f32
          %m163 = arith.mulf %a162, %s160 : f32
          %a164 = arith.addf %m163, %c120 : f32
          %m165 = arith.mulf %a164, %s160 : f32
          %a166 = arith.addf %m165, %c24 : f32
          %m167 = arith.mulf %a166, %s160 : f32
          %a168 = arith.addf %m167, %c6 : f32
          %m169 = arith.mulf %a168, %s160 : f32
          %a170 = arith.addf %m169, %half : f32
          %m171 = arith.mulf %a170, %s160 : f32
          %a172 = arith.addf %m171, %one_f : f32
          %m173 = arith.mulf %a172, %s160 : f32
          %a174 = arith.addf %m173, %one_f : f32
          %sm175 = arith.cmpi slt, %ni158, %m126 : i32
          %ei176 = arith.addi %ni158, %c127 : i32
          %sh177 = arith.shli %ei176, %c23 : i32
          %sb178 = arith.select %sm175, %zero_i, %sh177 : i32
          %sf179 = arith.bitcast %sb178 : i32 to f32
          %m180 = arith.mulf %a174, %sf179 : f32
          scf.for %l = %zero to %q step %one : i64 {
            %i181 = arith.addi %i144, %l : i64
            %p182 = llvm.getelementptr %dabuf[%i181] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v183 = llvm.load %p182 : !llvm.ptr -> f32
            %s184 = arith.subf %v154, %v183 : f32
            %m185 = arith.mulf %s184, %log2e : f32
            %a186 = arith.addf %m185, %magic : f32
            %s187 = arith.subf %a186, %magic : f32
            %ni188 = arith.fptosi %s187 : f32 to i32
            %m189 = arith.mulf %s187, %ln2 : f32
            %s190 = arith.subf %s184, %m189 : f32
            %m191 = arith.mulf %s190, %c5040 : f32
            %a192 = arith.addf %m191, %c720 : f32
            %m193 = arith.mulf %a192, %s190 : f32
            %a194 = arith.addf %m193, %c120 : f32
            %m195 = arith.mulf %a194, %s190 : f32
            %a196 = arith.addf %m195, %c24 : f32
            %m197 = arith.mulf %a196, %s190 : f32
            %a198 = arith.addf %m197, %c6 : f32
            %m199 = arith.mulf %a198, %s190 : f32
            %a200 = arith.addf %m199, %half : f32
            %m201 = arith.mulf %a200, %s190 : f32
            %a202 = arith.addf %m201, %one_f : f32
            %m203 = arith.mulf %a202, %s190 : f32
            %a204 = arith.addf %m203, %one_f : f32
            %sm205 = arith.cmpi slt, %ni188, %m126 : i32
            %ei206 = arith.addi %ni188, %c127 : i32
            %sh207 = arith.shli %ei206, %c23 : i32
            %sb208 = arith.select %sm205, %zero_i, %sh207 : i32
            %sf209 = arith.bitcast %sb208 : i32 to f32
            %m210 = arith.mulf %a204, %sf209 : f32
            %p211 = llvm.getelementptr %dbuf[%i181] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v212 = llvm.load %p211 : !llvm.ptr -> f32
            %m213 = arith.mulf %m210, %v212 : f32
            %p214 = llvm.getelementptr %wbuf[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %m213, %p214 : f32, !llvm.ptr
          }
          %i215 = arith.muli %i150, %h : i64
          %i216 = arith.addi %i215, %hh : i64
          %i217 = arith.muli %i216, %p : i64
          %i218 = arith.muli %i150, %g : i64
          %i219 = arith.addi %i218, %grp136 : i64
          %i220 = arith.muli %i219, %n : i64
          scf.for %pb = %zero to %pt step %one : i64 {
            %i221 = arith.muli %pb, %four : i64
            %i222 = arith.addi %i217, %i221 : i64
            %p223 = llvm.getelementptr %x[%i222] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i224 = arith.muli %pb, %four : i64
            %i225 = arith.muli %i224, %n : i64
            scf.for %nb = %zero to %nt step %one : i64 {
              %i226 = arith.muli %nb, %four : i64
              %i227 = arith.addi %i220, %i226 : i64
              %p228 = llvm.getelementptr %bmat[%i227] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p229 = llvm.getelementptr %wbuf[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %r230:19 = scf.for %l = %zero to %q step %one iter_args(%a00 = %zero_f, %a01 = %zero_f, %a02 = %zero_f, %a03 = %zero_f, %a10 = %zero_f, %a11 = %zero_f, %a12 = %zero_f, %a13 = %zero_f, %a20 = %zero_f, %a21 = %zero_f, %a22 = %zero_f, %a23 = %zero_f, %a30 = %zero_f, %a31 = %zero_f, %a32 = %zero_f, %a33 = %zero_f, %xp = %p223, %bp = %p228, %wp = %p229) -> (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
                %p231 = llvm.getelementptr %xp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v232 = llvm.load %p231 : !llvm.ptr -> f32
                %p233 = llvm.getelementptr %xp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v234 = llvm.load %p233 : !llvm.ptr -> f32
                %p235 = llvm.getelementptr %xp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v236 = llvm.load %p235 : !llvm.ptr -> f32
                %p237 = llvm.getelementptr %xp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v238 = llvm.load %p237 : !llvm.ptr -> f32
                %p239 = llvm.getelementptr %bp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v240 = llvm.load %p239 : !llvm.ptr -> f32
                %p241 = llvm.getelementptr %bp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v242 = llvm.load %p241 : !llvm.ptr -> f32
                %p243 = llvm.getelementptr %bp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v244 = llvm.load %p243 : !llvm.ptr -> f32
                %p245 = llvm.getelementptr %bp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v246 = llvm.load %p245 : !llvm.ptr -> f32
                %v247 = llvm.load %wp : !llvm.ptr -> f32
                %m248 = arith.mulf %v232, %v240 : f32
                %m249 = arith.mulf %m248, %v247 : f32
                %a250 = arith.addf %a00, %m249 : f32
                %m251 = arith.mulf %v232, %v242 : f32
                %m252 = arith.mulf %m251, %v247 : f32
                %a253 = arith.addf %a01, %m252 : f32
                %m254 = arith.mulf %v232, %v244 : f32
                %m255 = arith.mulf %m254, %v247 : f32
                %a256 = arith.addf %a02, %m255 : f32
                %m257 = arith.mulf %v232, %v246 : f32
                %m258 = arith.mulf %m257, %v247 : f32
                %a259 = arith.addf %a03, %m258 : f32
                %m260 = arith.mulf %v234, %v240 : f32
                %m261 = arith.mulf %m260, %v247 : f32
                %a262 = arith.addf %a10, %m261 : f32
                %m263 = arith.mulf %v234, %v242 : f32
                %m264 = arith.mulf %m263, %v247 : f32
                %a265 = arith.addf %a11, %m264 : f32
                %m266 = arith.mulf %v234, %v244 : f32
                %m267 = arith.mulf %m266, %v247 : f32
                %a268 = arith.addf %a12, %m267 : f32
                %m269 = arith.mulf %v234, %v246 : f32
                %m270 = arith.mulf %m269, %v247 : f32
                %a271 = arith.addf %a13, %m270 : f32
                %m272 = arith.mulf %v236, %v240 : f32
                %m273 = arith.mulf %m272, %v247 : f32
                %a274 = arith.addf %a20, %m273 : f32
                %m275 = arith.mulf %v236, %v242 : f32
                %m276 = arith.mulf %m275, %v247 : f32
                %a277 = arith.addf %a21, %m276 : f32
                %m278 = arith.mulf %v236, %v244 : f32
                %m279 = arith.mulf %m278, %v247 : f32
                %a280 = arith.addf %a22, %m279 : f32
                %m281 = arith.mulf %v236, %v246 : f32
                %m282 = arith.mulf %m281, %v247 : f32
                %a283 = arith.addf %a23, %m282 : f32
                %m284 = arith.mulf %v238, %v240 : f32
                %m285 = arith.mulf %m284, %v247 : f32
                %a286 = arith.addf %a30, %m285 : f32
                %m287 = arith.mulf %v238, %v242 : f32
                %m288 = arith.mulf %m287, %v247 : f32
                %a289 = arith.addf %a31, %m288 : f32
                %m290 = arith.mulf %v238, %v244 : f32
                %m291 = arith.mulf %m290, %v247 : f32
                %a292 = arith.addf %a32, %m291 : f32
                %m293 = arith.mulf %v238, %v246 : f32
                %m294 = arith.mulf %m293, %v247 : f32
                %a295 = arith.addf %a33, %m294 : f32
                %p296 = llvm.getelementptr %xp[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p297 = llvm.getelementptr %bp[%gn] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p298 = llvm.getelementptr %wp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a250, %a253, %a256, %a259, %a262, %a265, %a268, %a271, %a274, %a277, %a280, %a283, %a286, %a289, %a292, %a295, %p296, %p297, %p298 : f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr
              }
              %i299 = arith.muli %nb, %four : i64
              %i300 = arith.addi %i225, %i299 : i64
              %i301 = arith.muli %zero, %n : i64
              %i302 = arith.addi %i300, %i301 : i64
              %i303 = arith.addi %i302, %zero : i64
              %p304 = llvm.getelementptr %stbuf[%i303] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v305 = llvm.load %p304 : !llvm.ptr -> f32
              %m306 = arith.mulf %m180, %v305 : f32
              %a307 = arith.addf %m306, %r230#0 : f32
              %p308 = llvm.getelementptr %nwbuf[%i303] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a307, %p308 : f32, !llvm.ptr
              %i309 = arith.muli %zero, %n : i64
              %i310 = arith.addi %i300, %i309 : i64
              %i311 = arith.addi %i310, %one : i64
              %p312 = llvm.getelementptr %stbuf[%i311] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v313 = llvm.load %p312 : !llvm.ptr -> f32
              %m314 = arith.mulf %m180, %v313 : f32
              %a315 = arith.addf %m314, %r230#1 : f32
              %p316 = llvm.getelementptr %nwbuf[%i311] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a315, %p316 : f32, !llvm.ptr
              %i317 = arith.muli %zero, %n : i64
              %i318 = arith.addi %i300, %i317 : i64
              %i319 = arith.addi %i318, %two : i64
              %p320 = llvm.getelementptr %stbuf[%i319] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v321 = llvm.load %p320 : !llvm.ptr -> f32
              %m322 = arith.mulf %m180, %v321 : f32
              %a323 = arith.addf %m322, %r230#2 : f32
              %p324 = llvm.getelementptr %nwbuf[%i319] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a323, %p324 : f32, !llvm.ptr
              %i325 = arith.muli %zero, %n : i64
              %i326 = arith.addi %i300, %i325 : i64
              %i327 = arith.addi %i326, %three : i64
              %p328 = llvm.getelementptr %stbuf[%i327] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v329 = llvm.load %p328 : !llvm.ptr -> f32
              %m330 = arith.mulf %m180, %v329 : f32
              %a331 = arith.addf %m330, %r230#3 : f32
              %p332 = llvm.getelementptr %nwbuf[%i327] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a331, %p332 : f32, !llvm.ptr
              %i333 = arith.muli %one, %n : i64
              %i334 = arith.addi %i300, %i333 : i64
              %i335 = arith.addi %i334, %zero : i64
              %p336 = llvm.getelementptr %stbuf[%i335] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v337 = llvm.load %p336 : !llvm.ptr -> f32
              %m338 = arith.mulf %m180, %v337 : f32
              %a339 = arith.addf %m338, %r230#4 : f32
              %p340 = llvm.getelementptr %nwbuf[%i335] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a339, %p340 : f32, !llvm.ptr
              %i341 = arith.muli %one, %n : i64
              %i342 = arith.addi %i300, %i341 : i64
              %i343 = arith.addi %i342, %one : i64
              %p344 = llvm.getelementptr %stbuf[%i343] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v345 = llvm.load %p344 : !llvm.ptr -> f32
              %m346 = arith.mulf %m180, %v345 : f32
              %a347 = arith.addf %m346, %r230#5 : f32
              %p348 = llvm.getelementptr %nwbuf[%i343] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a347, %p348 : f32, !llvm.ptr
              %i349 = arith.muli %one, %n : i64
              %i350 = arith.addi %i300, %i349 : i64
              %i351 = arith.addi %i350, %two : i64
              %p352 = llvm.getelementptr %stbuf[%i351] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v353 = llvm.load %p352 : !llvm.ptr -> f32
              %m354 = arith.mulf %m180, %v353 : f32
              %a355 = arith.addf %m354, %r230#6 : f32
              %p356 = llvm.getelementptr %nwbuf[%i351] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a355, %p356 : f32, !llvm.ptr
              %i357 = arith.muli %one, %n : i64
              %i358 = arith.addi %i300, %i357 : i64
              %i359 = arith.addi %i358, %three : i64
              %p360 = llvm.getelementptr %stbuf[%i359] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v361 = llvm.load %p360 : !llvm.ptr -> f32
              %m362 = arith.mulf %m180, %v361 : f32
              %a363 = arith.addf %m362, %r230#7 : f32
              %p364 = llvm.getelementptr %nwbuf[%i359] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a363, %p364 : f32, !llvm.ptr
              %i365 = arith.muli %two, %n : i64
              %i366 = arith.addi %i300, %i365 : i64
              %i367 = arith.addi %i366, %zero : i64
              %p368 = llvm.getelementptr %stbuf[%i367] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v369 = llvm.load %p368 : !llvm.ptr -> f32
              %m370 = arith.mulf %m180, %v369 : f32
              %a371 = arith.addf %m370, %r230#8 : f32
              %p372 = llvm.getelementptr %nwbuf[%i367] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a371, %p372 : f32, !llvm.ptr
              %i373 = arith.muli %two, %n : i64
              %i374 = arith.addi %i300, %i373 : i64
              %i375 = arith.addi %i374, %one : i64
              %p376 = llvm.getelementptr %stbuf[%i375] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v377 = llvm.load %p376 : !llvm.ptr -> f32
              %m378 = arith.mulf %m180, %v377 : f32
              %a379 = arith.addf %m378, %r230#9 : f32
              %p380 = llvm.getelementptr %nwbuf[%i375] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a379, %p380 : f32, !llvm.ptr
              %i381 = arith.muli %two, %n : i64
              %i382 = arith.addi %i300, %i381 : i64
              %i383 = arith.addi %i382, %two : i64
              %p384 = llvm.getelementptr %stbuf[%i383] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v385 = llvm.load %p384 : !llvm.ptr -> f32
              %m386 = arith.mulf %m180, %v385 : f32
              %a387 = arith.addf %m386, %r230#10 : f32
              %p388 = llvm.getelementptr %nwbuf[%i383] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a387, %p388 : f32, !llvm.ptr
              %i389 = arith.muli %two, %n : i64
              %i390 = arith.addi %i300, %i389 : i64
              %i391 = arith.addi %i390, %three : i64
              %p392 = llvm.getelementptr %stbuf[%i391] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v393 = llvm.load %p392 : !llvm.ptr -> f32
              %m394 = arith.mulf %m180, %v393 : f32
              %a395 = arith.addf %m394, %r230#11 : f32
              %p396 = llvm.getelementptr %nwbuf[%i391] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a395, %p396 : f32, !llvm.ptr
              %i397 = arith.muli %three, %n : i64
              %i398 = arith.addi %i300, %i397 : i64
              %i399 = arith.addi %i398, %zero : i64
              %p400 = llvm.getelementptr %stbuf[%i399] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v401 = llvm.load %p400 : !llvm.ptr -> f32
              %m402 = arith.mulf %m180, %v401 : f32
              %a403 = arith.addf %m402, %r230#12 : f32
              %p404 = llvm.getelementptr %nwbuf[%i399] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a403, %p404 : f32, !llvm.ptr
              %i405 = arith.muli %three, %n : i64
              %i406 = arith.addi %i300, %i405 : i64
              %i407 = arith.addi %i406, %one : i64
              %p408 = llvm.getelementptr %stbuf[%i407] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v409 = llvm.load %p408 : !llvm.ptr -> f32
              %m410 = arith.mulf %m180, %v409 : f32
              %a411 = arith.addf %m410, %r230#13 : f32
              %p412 = llvm.getelementptr %nwbuf[%i407] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a411, %p412 : f32, !llvm.ptr
              %i413 = arith.muli %three, %n : i64
              %i414 = arith.addi %i300, %i413 : i64
              %i415 = arith.addi %i414, %two : i64
              %p416 = llvm.getelementptr %stbuf[%i415] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v417 = llvm.load %p416 : !llvm.ptr -> f32
              %m418 = arith.mulf %m180, %v417 : f32
              %a419 = arith.addf %m418, %r230#14 : f32
              %p420 = llvm.getelementptr %nwbuf[%i415] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a419, %p420 : f32, !llvm.ptr
              %i421 = arith.muli %three, %n : i64
              %i422 = arith.addi %i300, %i421 : i64
              %i423 = arith.addi %i422, %three : i64
              %p424 = llvm.getelementptr %stbuf[%i423] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v425 = llvm.load %p424 : !llvm.ptr -> f32
              %m426 = arith.mulf %m180, %v425 : f32
              %a427 = arith.addf %m426, %r230#15 : f32
              %p428 = llvm.getelementptr %nwbuf[%i423] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a427, %p428 : f32, !llvm.ptr
            }
          }
          scf.for %l = %zero to %q step %one : i64 {
            %i429 = arith.addi %i144, %l : i64
            %p430 = llvm.getelementptr %dabuf[%i429] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v431 = llvm.load %p430 : !llvm.ptr -> f32
            %m432 = arith.mulf %v431, %log2e : f32
            %a433 = arith.addf %m432, %magic : f32
            %s434 = arith.subf %a433, %magic : f32
            %ni435 = arith.fptosi %s434 : f32 to i32
            %m436 = arith.mulf %s434, %ln2 : f32
            %s437 = arith.subf %v431, %m436 : f32
            %m438 = arith.mulf %s437, %c5040 : f32
            %a439 = arith.addf %m438, %c720 : f32
            %m440 = arith.mulf %a439, %s437 : f32
            %a441 = arith.addf %m440, %c120 : f32
            %m442 = arith.mulf %a441, %s437 : f32
            %a443 = arith.addf %m442, %c24 : f32
            %m444 = arith.mulf %a443, %s437 : f32
            %a445 = arith.addf %m444, %c6 : f32
            %m446 = arith.mulf %a445, %s437 : f32
            %a447 = arith.addf %m446, %half : f32
            %m448 = arith.mulf %a447, %s437 : f32
            %a449 = arith.addf %m448, %one_f : f32
            %m450 = arith.mulf %a449, %s437 : f32
            %a451 = arith.addf %m450, %one_f : f32
            %sm452 = arith.cmpi slt, %ni435, %m126 : i32
            %ei453 = arith.addi %ni435, %c127 : i32
            %sh454 = arith.shli %ei453, %c23 : i32
            %sb455 = arith.select %sm452, %zero_i, %sh454 : i32
            %sf456 = arith.bitcast %sb455 : i32 to f32
            %m457 = arith.mulf %a451, %sf456 : f32
            %p458 = llvm.getelementptr %elbuf[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %m457, %p458 : f32, !llvm.ptr
          }
          scf.for %l = %zero to %q step %one : i64 {
            %i459 = arith.addi %i144, %l : i64
            %p460 = llvm.getelementptr %dabuf[%i459] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v461 = llvm.load %p460 : !llvm.ptr -> f32
            %i462 = arith.muli %l, %q : i64
            %i463 = arith.addi %i148, %i462 : i64
            scf.for %ss = %zero to %l step %one : i64 {
              %i464 = arith.addi %i463, %ss : i64
              %p465 = llvm.getelementptr %cbbuf[%i464] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v466 = llvm.load %p465 : !llvm.ptr -> f32
              %i467 = arith.addi %i144, %ss : i64
              %p468 = llvm.getelementptr %dabuf[%i467] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v469 = llvm.load %p468 : !llvm.ptr -> f32
              %s470 = arith.subf %v461, %v469 : f32
              %m471 = arith.mulf %s470, %log2e : f32
              %a472 = arith.addf %m471, %magic : f32
              %s473 = arith.subf %a472, %magic : f32
              %ni474 = arith.fptosi %s473 : f32 to i32
              %m475 = arith.mulf %s473, %ln2 : f32
              %s476 = arith.subf %s470, %m475 : f32
              %m477 = arith.mulf %s476, %c5040 : f32
              %a478 = arith.addf %m477, %c720 : f32
              %m479 = arith.mulf %a478, %s476 : f32
              %a480 = arith.addf %m479, %c120 : f32
              %m481 = arith.mulf %a480, %s476 : f32
              %a482 = arith.addf %m481, %c24 : f32
              %m483 = arith.mulf %a482, %s476 : f32
              %a484 = arith.addf %m483, %c6 : f32
              %m485 = arith.mulf %a484, %s476 : f32
              %a486 = arith.addf %m485, %half : f32
              %m487 = arith.mulf %a486, %s476 : f32
              %a488 = arith.addf %m487, %one_f : f32
              %m489 = arith.mulf %a488, %s476 : f32
              %a490 = arith.addf %m489, %one_f : f32
              %sm491 = arith.cmpi slt, %ni474, %m126 : i32
              %ei492 = arith.addi %ni474, %c127 : i32
              %sh493 = arith.shli %ei492, %c23 : i32
              %sb494 = arith.select %sm491, %zero_i, %sh493 : i32
              %sf495 = arith.bitcast %sb494 : i32 to f32
              %m496 = arith.mulf %a490, %sf495 : f32
              %p497 = llvm.getelementptr %dbuf[%i467] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v498 = llvm.load %p497 : !llvm.ptr -> f32
              %i499 = arith.addi %i462, %ss : i64
              %m500 = arith.mulf %v466, %m496 : f32
              %m501 = arith.mulf %m500, %v498 : f32
              %p502 = llvm.getelementptr %gbuf[%i499] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %m501, %p502 : f32, !llvm.ptr
            }
            %i503 = arith.addi %i463, %l : i64
            %p504 = llvm.getelementptr %cbbuf[%i503] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v505 = llvm.load %p504 : !llvm.ptr -> f32
            %p506 = llvm.getelementptr %dbuf[%i459] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v507 = llvm.load %p506 : !llvm.ptr -> f32
            %i508 = arith.addi %i462, %l : i64
            %m509 = arith.mulf %v505, %v507 : f32
            %p510 = llvm.getelementptr %gbuf[%i508] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %m509, %p510 : f32, !llvm.ptr
          }
          scf.for %l = %zero to %q step %one : i64 {
            %i511 = arith.muli %l, %q : i64
            %p512 = llvm.getelementptr %elbuf[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v513 = llvm.load %p512 : !llvm.ptr -> f32
            %i514 = arith.addi %i150, %l : i64
            %i515 = arith.muli %i514, %h : i64
            %i516 = arith.addi %i515, %hh : i64
            %i517 = arith.muli %i514, %g : i64
            %i518 = arith.addi %i517, %grp136 : i64
            %i519 = arith.muli %i518, %n : i64
            %p520 = llvm.getelementptr %cmat[%i519] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i521 = arith.muli %i516, %p : i64
            %i522 = arith.muli %i150, %h : i64
            %i523 = arith.addi %i522, %hh : i64
            %i524 = arith.muli %i523, %p : i64
            %i525 = arith.muli %i524, %one : i64
            %i526 = arith.addi %l, %one : i64
            scf.for %pb = %zero to %pt step %one : i64 {
              %i527 = arith.muli %pb, %four : i64
              %i528 = arith.muli %i527, %n : i64
              %p529 = llvm.getelementptr %stbuf[%i528] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %r530:6 = scf.for %nn = %zero to %n step %one iter_args(%h0 = %zero_f, %h1 = %zero_f, %h2 = %zero_f, %h3 = %zero_f, %cp = %p520, %sp = %p529) -> (f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) : i64 {
                %v531 = llvm.load %cp : !llvm.ptr -> f32
                %v532 = llvm.load %sp : !llvm.ptr -> f32
                %p533 = llvm.getelementptr %sp[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v534 = llvm.load %p533 : !llvm.ptr -> f32
                %i535 = arith.muli %two, %n : i64
                %p536 = llvm.getelementptr %sp[%i535] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v537 = llvm.load %p536 : !llvm.ptr -> f32
                %i538 = arith.muli %three, %n : i64
                %p539 = llvm.getelementptr %sp[%i538] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v540 = llvm.load %p539 : !llvm.ptr -> f32
                %m541 = arith.mulf %v531, %v532 : f32
                %a542 = arith.addf %h0, %m541 : f32
                %m543 = arith.mulf %v531, %v534 : f32
                %a544 = arith.addf %h1, %m543 : f32
                %m545 = arith.mulf %v531, %v537 : f32
                %a546 = arith.addf %h2, %m545 : f32
                %m547 = arith.mulf %v531, %v540 : f32
                %a548 = arith.addf %h3, %m547 : f32
                %p549 = llvm.getelementptr %cp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p550 = llvm.getelementptr %sp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a542, %a544, %a546, %a548, %p549, %p550 : f32, f32, f32, f32, !llvm.ptr, !llvm.ptr
              }
              %i551 = arith.muli %pb, %four : i64
              %i552 = arith.addi %i525, %i551 : i64
              %p553 = llvm.getelementptr %x[%i552] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p554 = llvm.getelementptr %gbuf[%i511] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %r555:6 = scf.for %ss = %zero to %i526 step %one iter_args(%y0 = %zero_f, %y1 = %zero_f, %y2 = %zero_f, %y3 = %zero_f, %gp = %p554, %xp = %p553) -> (f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) : i64 {
                %v556 = llvm.load %gp : !llvm.ptr -> f32
                %v557 = llvm.load %xp : !llvm.ptr -> f32
                %p558 = llvm.getelementptr %xp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v559 = llvm.load %p558 : !llvm.ptr -> f32
                %p560 = llvm.getelementptr %xp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v561 = llvm.load %p560 : !llvm.ptr -> f32
                %p562 = llvm.getelementptr %xp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v563 = llvm.load %p562 : !llvm.ptr -> f32
                %m564 = arith.mulf %v556, %v557 : f32
                %a565 = arith.addf %y0, %m564 : f32
                %m566 = arith.mulf %v556, %v559 : f32
                %a567 = arith.addf %y1, %m566 : f32
                %m568 = arith.mulf %v556, %v561 : f32
                %a569 = arith.addf %y2, %m568 : f32
                %m570 = arith.mulf %v556, %v563 : f32
                %a571 = arith.addf %y3, %m570 : f32
                %p572 = llvm.getelementptr %gp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p573 = llvm.getelementptr %xp[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a565, %a567, %a569, %a571, %p572, %p573 : f32, f32, f32, f32, !llvm.ptr, !llvm.ptr
              }
              %i574 = arith.muli %pb, %four : i64
              %i575 = arith.addi %i521, %i574 : i64
              %m576 = arith.mulf %v513, %r530#0 : f32
              %a577 = arith.addf %m576, %r555#0 : f32
              %i578 = arith.addi %i575, %zero : i64
              %p579 = llvm.getelementptr %out[%i578] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a577, %p579 : f32, !llvm.ptr
              %m580 = arith.mulf %v513, %r530#1 : f32
              %a581 = arith.addf %m580, %r555#1 : f32
              %i582 = arith.addi %i575, %one : i64
              %p583 = llvm.getelementptr %out[%i582] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a581, %p583 : f32, !llvm.ptr
              %m584 = arith.mulf %v513, %r530#2 : f32
              %a585 = arith.addf %m584, %r555#2 : f32
              %i586 = arith.addi %i575, %two : i64
              %p587 = llvm.getelementptr %out[%i586] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a585, %p587 : f32, !llvm.ptr
              %m588 = arith.mulf %v513, %r530#3 : f32
              %a589 = arith.addf %m588, %r555#3 : f32
              %i590 = arith.addi %i575, %three : i64
              %p591 = llvm.getelementptr %out[%i590] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a589, %p591 : f32, !llvm.ptr
            }
          }
          scf.for %i_1 = %zero to %pn step %one : i64 {
            %p592 = llvm.getelementptr %nwbuf[%i_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v593 = llvm.load %p592 : !llvm.ptr -> f32
            %p594 = llvm.getelementptr %stbuf[%i_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v593, %p594 : f32, !llvm.ptr
          }
        }
        scf.for %i_1 = %zero to %pn step %one : i64 {
          %p595 = llvm.getelementptr %stbuf[%i_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v596 = llvm.load %p595 : !llvm.ptr -> f32
          %i597 = arith.addi %i141, %i_1 : i64
          %p598 = llvm.getelementptr %out[%i597] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v596, %p598 : f32, !llvm.ptr
        }
      }
    }
    return %ok : i32
  }
}
