// Candidate v8 for TileOps Mamba2FwdOp (ame_current): v7 with the copy-like loops removed.
// scan runs before chunk_state, so chunk_state writes the new state into stbuf and (transposed) stT
// directly: the stT copy pass is gone, zero-init clears stbuf only, final_states is unrolled x4.
// Same values and op order as v7 (bitwise identical).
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
    %qn = arith.muli %q, %n : i64
    %dbuf = llvm.alloca %dtab x f32 : (i64) -> !llvm.ptr
    %dabuf = llvm.alloca %dtab x f32 : (i64) -> !llvm.ptr
    %cbbuf = llvm.alloca %cbtab_1 x f32 : (i64) -> !llvm.ptr
    %stbuf = llvm.alloca %pn x f32 : (i64) -> !llvm.ptr
    %stT = llvm.alloca %pn x f32 : (i64) -> !llvm.ptr
    %wbuf = llvm.alloca %q x f32 : (i64) -> !llvm.ptr
    %elbuf = llvm.alloca %q x f32 : (i64) -> !llvm.ptr
    %gbuf = llvm.alloca %qq x f32 : (i64) -> !llvm.ptr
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
          %i151 = arith.muli %i150, %g : i64
          %i152 = arith.addi %i151, %grp136 : i64
          %i153 = arith.muli %i152, %n : i64
          %i154 = arith.subi %q, %one : i64
          %i155 = arith.addi %i144, %i154 : i64
          %p156 = llvm.getelementptr %dabuf[%i155] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v157 = llvm.load %p156 : !llvm.ptr -> f32
          %m158 = arith.mulf %v157, %log2e : f32
          %a159 = arith.addf %m158, %magic : f32
          %s160 = arith.subf %a159, %magic : f32
          %ni161 = arith.fptosi %s160 : f32 to i32
          %m162 = arith.mulf %s160, %ln2 : f32
          %s163 = arith.subf %v157, %m162 : f32
          %m164 = arith.mulf %s163, %c5040 : f32
          %a165 = arith.addf %m164, %c720 : f32
          %m166 = arith.mulf %a165, %s163 : f32
          %a167 = arith.addf %m166, %c120 : f32
          %m168 = arith.mulf %a167, %s163 : f32
          %a169 = arith.addf %m168, %c24 : f32
          %m170 = arith.mulf %a169, %s163 : f32
          %a171 = arith.addf %m170, %c6 : f32
          %m172 = arith.mulf %a171, %s163 : f32
          %a173 = arith.addf %m172, %half : f32
          %m174 = arith.mulf %a173, %s163 : f32
          %a175 = arith.addf %m174, %one_f : f32
          %m176 = arith.mulf %a175, %s163 : f32
          %a177 = arith.addf %m176, %one_f : f32
          %sm178 = arith.cmpi slt, %ni161, %m126 : i32
          %ei179 = arith.addi %ni161, %c127 : i32
          %sh180 = arith.shli %ei179, %c23 : i32
          %sb181 = arith.select %sm178, %zero_i, %sh180 : i32
          %sf182 = arith.bitcast %sb181 : i32 to f32
          %m183 = arith.mulf %a177, %sf182 : f32
          scf.for %l = %zero to %q step %one : i64 {
            %i184 = arith.addi %i144, %l : i64
            %p185 = llvm.getelementptr %dabuf[%i184] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v186 = llvm.load %p185 : !llvm.ptr -> f32
            %p187 = llvm.getelementptr %dbuf[%i184] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v188 = llvm.load %p187 : !llvm.ptr -> f32
            %s189 = arith.subf %v157, %v186 : f32
            %m190 = arith.mulf %s189, %log2e : f32
            %a191 = arith.addf %m190, %magic : f32
            %s192 = arith.subf %a191, %magic : f32
            %ni193 = arith.fptosi %s192 : f32 to i32
            %m194 = arith.mulf %s192, %ln2 : f32
            %s195 = arith.subf %s189, %m194 : f32
            %m196 = arith.mulf %s195, %c5040 : f32
            %a197 = arith.addf %m196, %c720 : f32
            %m198 = arith.mulf %a197, %s195 : f32
            %a199 = arith.addf %m198, %c120 : f32
            %m200 = arith.mulf %a199, %s195 : f32
            %a201 = arith.addf %m200, %c24 : f32
            %m202 = arith.mulf %a201, %s195 : f32
            %a203 = arith.addf %m202, %c6 : f32
            %m204 = arith.mulf %a203, %s195 : f32
            %a205 = arith.addf %m204, %half : f32
            %m206 = arith.mulf %a205, %s195 : f32
            %a207 = arith.addf %m206, %one_f : f32
            %m208 = arith.mulf %a207, %s195 : f32
            %a209 = arith.addf %m208, %one_f : f32
            %sm210 = arith.cmpi slt, %ni193, %m126 : i32
            %ei211 = arith.addi %ni193, %c127 : i32
            %sh212 = arith.shli %ei211, %c23 : i32
            %sb213 = arith.select %sm210, %zero_i, %sh212 : i32
            %sf214 = arith.bitcast %sb213 : i32 to f32
            %m215 = arith.mulf %a209, %sf214 : f32
            %m216 = arith.mulf %m215, %v188 : f32
            %p217 = llvm.getelementptr %wbuf[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %m216, %p217 : f32, !llvm.ptr
            %i218 = arith.muli %l, %gn : i64
            %i219 = arith.muli %l, %n : i64
            scf.for %nb = %zero to %nt step %one : i64 {
              %i220 = arith.muli %nb, %four : i64
              %i221 = arith.addi %i218, %i220 : i64
              %i222 = arith.addi %i153, %i221 : i64
              %p223 = llvm.getelementptr %bmat[%i222] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i224 = arith.addi %i219, %i220 : i64
              %p225 = llvm.getelementptr %bwbuf[%i224] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p226 = llvm.getelementptr %p223[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v227 = llvm.load %p226 : !llvm.ptr -> f32
              %m228 = arith.mulf %v227, %m216 : f32
              %p229 = llvm.getelementptr %p225[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %m228, %p229 : f32, !llvm.ptr
              %p230 = llvm.getelementptr %p223[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v231 = llvm.load %p230 : !llvm.ptr -> f32
              %m232 = arith.mulf %v231, %m216 : f32
              %p233 = llvm.getelementptr %p225[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %m232, %p233 : f32, !llvm.ptr
              %p234 = llvm.getelementptr %p223[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v235 = llvm.load %p234 : !llvm.ptr -> f32
              %m236 = arith.mulf %v235, %m216 : f32
              %p237 = llvm.getelementptr %p225[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %m236, %p237 : f32, !llvm.ptr
              %p238 = llvm.getelementptr %p223[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v239 = llvm.load %p238 : !llvm.ptr -> f32
              %m240 = arith.mulf %v239, %m216 : f32
              %p241 = llvm.getelementptr %p225[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %m240, %p241 : f32, !llvm.ptr
            }
            %m242 = arith.mulf %v186, %log2e : f32
            %a243 = arith.addf %m242, %magic : f32
            %s244 = arith.subf %a243, %magic : f32
            %ni245 = arith.fptosi %s244 : f32 to i32
            %m246 = arith.mulf %s244, %ln2 : f32
            %s247 = arith.subf %v186, %m246 : f32
            %m248 = arith.mulf %s247, %c5040 : f32
            %a249 = arith.addf %m248, %c720 : f32
            %m250 = arith.mulf %a249, %s247 : f32
            %a251 = arith.addf %m250, %c120 : f32
            %m252 = arith.mulf %a251, %s247 : f32
            %a253 = arith.addf %m252, %c24 : f32
            %m254 = arith.mulf %a253, %s247 : f32
            %a255 = arith.addf %m254, %c6 : f32
            %m256 = arith.mulf %a255, %s247 : f32
            %a257 = arith.addf %m256, %half : f32
            %m258 = arith.mulf %a257, %s247 : f32
            %a259 = arith.addf %m258, %one_f : f32
            %m260 = arith.mulf %a259, %s247 : f32
            %a261 = arith.addf %m260, %one_f : f32
            %sm262 = arith.cmpi slt, %ni245, %m126 : i32
            %ei263 = arith.addi %ni245, %c127 : i32
            %sh264 = arith.shli %ei263, %c23 : i32
            %sb265 = arith.select %sm262, %zero_i, %sh264 : i32
            %sf266 = arith.bitcast %sb265 : i32 to f32
            %m267 = arith.mulf %a261, %sf266 : f32
            %p268 = llvm.getelementptr %elbuf[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %m267, %p268 : f32, !llvm.ptr
            %i269 = arith.muli %l, %q : i64
            %i270 = arith.addi %i148, %i269 : i64
            scf.for %ss = %zero to %l step %one : i64 {
              %i271 = arith.addi %i270, %ss : i64
              %p272 = llvm.getelementptr %cbbuf[%i271] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v273 = llvm.load %p272 : !llvm.ptr -> f32
              %i274 = arith.addi %i144, %ss : i64
              %p275 = llvm.getelementptr %dabuf[%i274] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v276 = llvm.load %p275 : !llvm.ptr -> f32
              %s277 = arith.subf %v186, %v276 : f32
              %m278 = arith.mulf %s277, %log2e : f32
              %a279 = arith.addf %m278, %magic : f32
              %s280 = arith.subf %a279, %magic : f32
              %ni281 = arith.fptosi %s280 : f32 to i32
              %m282 = arith.mulf %s280, %ln2 : f32
              %s283 = arith.subf %s277, %m282 : f32
              %m284 = arith.mulf %s283, %c5040 : f32
              %a285 = arith.addf %m284, %c720 : f32
              %m286 = arith.mulf %a285, %s283 : f32
              %a287 = arith.addf %m286, %c120 : f32
              %m288 = arith.mulf %a287, %s283 : f32
              %a289 = arith.addf %m288, %c24 : f32
              %m290 = arith.mulf %a289, %s283 : f32
              %a291 = arith.addf %m290, %c6 : f32
              %m292 = arith.mulf %a291, %s283 : f32
              %a293 = arith.addf %m292, %half : f32
              %m294 = arith.mulf %a293, %s283 : f32
              %a295 = arith.addf %m294, %one_f : f32
              %m296 = arith.mulf %a295, %s283 : f32
              %a297 = arith.addf %m296, %one_f : f32
              %sm298 = arith.cmpi slt, %ni281, %m126 : i32
              %ei299 = arith.addi %ni281, %c127 : i32
              %sh300 = arith.shli %ei299, %c23 : i32
              %sb301 = arith.select %sm298, %zero_i, %sh300 : i32
              %sf302 = arith.bitcast %sb301 : i32 to f32
              %m303 = arith.mulf %a297, %sf302 : f32
              %p304 = llvm.getelementptr %dbuf[%i274] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v305 = llvm.load %p304 : !llvm.ptr -> f32
              %m306 = arith.mulf %v273, %m303 : f32
              %m307 = arith.mulf %m306, %v305 : f32
              %i308 = arith.addi %i269, %ss : i64
              %p309 = llvm.getelementptr %gbuf[%i308] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %m307, %p309 : f32, !llvm.ptr
            }
            %i310 = arith.addi %i270, %l : i64
            %p311 = llvm.getelementptr %cbbuf[%i310] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v312 = llvm.load %p311 : !llvm.ptr -> f32
            %m313 = arith.mulf %v312, %v188 : f32
            %i314 = arith.addi %i269, %l : i64
            %p315 = llvm.getelementptr %gbuf[%i314] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %m313, %p315 : f32, !llvm.ptr
          }
          %cn316 = arith.cmpi ne, %c, %zero : i64
          %nb317 = arith.select %cn316, %n, %zero : i64
          %i318 = arith.muli %i150, %g : i64
          %i319 = arith.addi %i318, %grp136 : i64
          %i320 = arith.muli %i319, %n : i64
          %i321 = arith.muli %i150, %h : i64
          %i322 = arith.addi %i321, %hh : i64
          %i323 = arith.muli %i322, %p : i64
          %i324 = arith.muli %gn, %four : i64
          scf.for %pb = %zero to %pt step %one : i64 {
            %i325 = arith.muli %pb, %four : i64
            %p326 = llvm.getelementptr %stT[%i325] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i327 = arith.muli %i150, %h : i64
            %i328 = arith.addi %i327, %hh : i64
            %i329 = arith.muli %i328, %p : i64
            %i330 = arith.addi %i329, %i325 : i64
            %p331 = llvm.getelementptr %x[%i330] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i332 = arith.addi %i323, %i325 : i64
            %p333 = llvm.getelementptr %out[%i332] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p334 = llvm.getelementptr %gbuf[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i335 = arith.muli %zero, %gn : i64
            %i336 = arith.addi %i320, %i335 : i64
            %p337 = llvm.getelementptr %cmat[%i336] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i338 = arith.muli %one, %gn : i64
            %i339 = arith.addi %i320, %i338 : i64
            %p340 = llvm.getelementptr %cmat[%i339] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i341 = arith.muli %two, %gn : i64
            %i342 = arith.addi %i320, %i341 : i64
            %p343 = llvm.getelementptr %cmat[%i342] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i344 = arith.muli %three, %gn : i64
            %i345 = arith.addi %i320, %i344 : i64
            %p346 = llvm.getelementptr %cmat[%i345] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %r347:6 = scf.for %l4 = %zero to %lt step %one iter_args(%c40 = %p337, %c41 = %p340, %c42 = %p343, %c43 = %p346, %orow = %p333, %grow = %p334) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
              %r348:21 = scf.for %nn = %zero to %nb317 step %one iter_args(%h00 = %zero_f, %h01 = %zero_f, %h02 = %zero_f, %h03 = %zero_f, %h10 = %zero_f, %h11 = %zero_f, %h12 = %zero_f, %h13 = %zero_f, %h20 = %zero_f, %h21 = %zero_f, %h22 = %zero_f, %h23 = %zero_f, %h30 = %zero_f, %h31 = %zero_f, %h32 = %zero_f, %h33 = %zero_f, %sp = %p326, %cp0 = %c40, %cp1 = %c41, %cp2 = %c42, %cp3 = %c43) -> (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
                %p349 = llvm.getelementptr %sp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v350 = llvm.load %p349 : !llvm.ptr -> f32
                %p351 = llvm.getelementptr %sp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v352 = llvm.load %p351 : !llvm.ptr -> f32
                %p353 = llvm.getelementptr %sp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v354 = llvm.load %p353 : !llvm.ptr -> f32
                %p355 = llvm.getelementptr %sp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v356 = llvm.load %p355 : !llvm.ptr -> f32
                %v357 = llvm.load %cp0 : !llvm.ptr -> f32
                %v358 = llvm.load %cp1 : !llvm.ptr -> f32
                %v359 = llvm.load %cp2 : !llvm.ptr -> f32
                %v360 = llvm.load %cp3 : !llvm.ptr -> f32
                %m361 = arith.mulf %v357, %v350 : f32
                %a362 = arith.addf %h00, %m361 : f32
                %m363 = arith.mulf %v357, %v352 : f32
                %a364 = arith.addf %h01, %m363 : f32
                %m365 = arith.mulf %v357, %v354 : f32
                %a366 = arith.addf %h02, %m365 : f32
                %m367 = arith.mulf %v357, %v356 : f32
                %a368 = arith.addf %h03, %m367 : f32
                %m369 = arith.mulf %v358, %v350 : f32
                %a370 = arith.addf %h10, %m369 : f32
                %m371 = arith.mulf %v358, %v352 : f32
                %a372 = arith.addf %h11, %m371 : f32
                %m373 = arith.mulf %v358, %v354 : f32
                %a374 = arith.addf %h12, %m373 : f32
                %m375 = arith.mulf %v358, %v356 : f32
                %a376 = arith.addf %h13, %m375 : f32
                %m377 = arith.mulf %v359, %v350 : f32
                %a378 = arith.addf %h20, %m377 : f32
                %m379 = arith.mulf %v359, %v352 : f32
                %a380 = arith.addf %h21, %m379 : f32
                %m381 = arith.mulf %v359, %v354 : f32
                %a382 = arith.addf %h22, %m381 : f32
                %m383 = arith.mulf %v359, %v356 : f32
                %a384 = arith.addf %h23, %m383 : f32
                %m385 = arith.mulf %v360, %v350 : f32
                %a386 = arith.addf %h30, %m385 : f32
                %m387 = arith.mulf %v360, %v352 : f32
                %a388 = arith.addf %h31, %m387 : f32
                %m389 = arith.mulf %v360, %v354 : f32
                %a390 = arith.addf %h32, %m389 : f32
                %m391 = arith.mulf %v360, %v356 : f32
                %a392 = arith.addf %h33, %m391 : f32
                %p393 = llvm.getelementptr %sp[%p] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p394 = llvm.getelementptr %cp0[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p395 = llvm.getelementptr %cp1[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p396 = llvm.getelementptr %cp2[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p397 = llvm.getelementptr %cp3[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a362, %a364, %a366, %a368, %a370, %a372, %a374, %a376, %a378, %a380, %a382, %a384, %a386, %a388, %a390, %a392, %p393, %p394, %p395, %p396, %p397 : f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr
              }
              %i398 = arith.muli %l4, %four : i64
              %p399 = llvm.getelementptr %elbuf[%i398] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v400 = llvm.load %p399 : !llvm.ptr -> f32
              %i401 = arith.addi %i398, %one : i64
              %p402 = llvm.getelementptr %elbuf[%i401] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v403 = llvm.load %p402 : !llvm.ptr -> f32
              %m404 = arith.mulf %r348#0, %v400 : f32
              %m405 = arith.mulf %r348#1, %v400 : f32
              %m406 = arith.mulf %r348#2, %v400 : f32
              %m407 = arith.mulf %r348#3, %v400 : f32
              %m408 = arith.mulf %r348#4, %v403 : f32
              %m409 = arith.mulf %r348#5, %v403 : f32
              %m410 = arith.mulf %r348#6, %v403 : f32
              %m411 = arith.mulf %r348#7, %v403 : f32
              %i412 = arith.addi %i398, %one : i64
              %r413:10 = scf.for %ss = %zero to %i412 step %one iter_args(%ya0 = %m404, %ya1 = %m405, %ya2 = %m406, %ya3 = %m407, %yb0 = %m408, %yb1 = %m409, %yb2 = %m410, %yb3 = %m411, %gp = %grow, %xp = %p331) -> (f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) : i64 {
                %v414 = llvm.load %gp : !llvm.ptr -> f32
                %p415 = llvm.getelementptr %gp[%q] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v416 = llvm.load %p415 : !llvm.ptr -> f32
                %p417 = llvm.getelementptr %xp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v418 = llvm.load %p417 : !llvm.ptr -> f32
                %p419 = llvm.getelementptr %xp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v420 = llvm.load %p419 : !llvm.ptr -> f32
                %p421 = llvm.getelementptr %xp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v422 = llvm.load %p421 : !llvm.ptr -> f32
                %p423 = llvm.getelementptr %xp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v424 = llvm.load %p423 : !llvm.ptr -> f32
                %m425 = arith.mulf %v414, %v418 : f32
                %a426 = arith.addf %ya0, %m425 : f32
                %m427 = arith.mulf %v414, %v420 : f32
                %a428 = arith.addf %ya1, %m427 : f32
                %m429 = arith.mulf %v414, %v422 : f32
                %a430 = arith.addf %ya2, %m429 : f32
                %m431 = arith.mulf %v414, %v424 : f32
                %a432 = arith.addf %ya3, %m431 : f32
                %m433 = arith.mulf %v416, %v418 : f32
                %a434 = arith.addf %yb0, %m433 : f32
                %m435 = arith.mulf %v416, %v420 : f32
                %a436 = arith.addf %yb1, %m435 : f32
                %m437 = arith.mulf %v416, %v422 : f32
                %a438 = arith.addf %yb2, %m437 : f32
                %m439 = arith.mulf %v416, %v424 : f32
                %a440 = arith.addf %yb3, %m439 : f32
                %p441 = llvm.getelementptr %gp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p442 = llvm.getelementptr %xp[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a426, %a428, %a430, %a432, %a434, %a436, %a438, %a440, %p441, %p442 : f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr
              }
              %i443 = arith.addi %i398, %one : i64
              %i444 = arith.muli %one, %q : i64
              %i445 = arith.addi %i444, %i443 : i64
              %p446 = llvm.getelementptr %grow[%i445] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v447 = llvm.load %p446 : !llvm.ptr -> f32
              %i448 = arith.muli %i443, %hp : i64
              %p449 = llvm.getelementptr %p331[%i448] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p450 = llvm.getelementptr %p449[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v451 = llvm.load %p450 : !llvm.ptr -> f32
              %m452 = arith.mulf %v447, %v451 : f32
              %a453 = arith.addf %r413#4, %m452 : f32
              %p454 = llvm.getelementptr %p449[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v455 = llvm.load %p454 : !llvm.ptr -> f32
              %m456 = arith.mulf %v447, %v455 : f32
              %a457 = arith.addf %r413#5, %m456 : f32
              %p458 = llvm.getelementptr %p449[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v459 = llvm.load %p458 : !llvm.ptr -> f32
              %m460 = arith.mulf %v447, %v459 : f32
              %a461 = arith.addf %r413#6, %m460 : f32
              %p462 = llvm.getelementptr %p449[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v463 = llvm.load %p462 : !llvm.ptr -> f32
              %m464 = arith.mulf %v447, %v463 : f32
              %a465 = arith.addf %r413#7, %m464 : f32
              %p466 = llvm.getelementptr %orow[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r413#0, %p466 : f32, !llvm.ptr
              %p467 = llvm.getelementptr %orow[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r413#1, %p467 : f32, !llvm.ptr
              %p468 = llvm.getelementptr %orow[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r413#2, %p468 : f32, !llvm.ptr
              %p469 = llvm.getelementptr %orow[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r413#3, %p469 : f32, !llvm.ptr
              %p470 = llvm.getelementptr %orow[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p471 = llvm.getelementptr %p470[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a453, %p471 : f32, !llvm.ptr
              %p472 = llvm.getelementptr %p470[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a457, %p472 : f32, !llvm.ptr
              %p473 = llvm.getelementptr %p470[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a461, %p473 : f32, !llvm.ptr
              %p474 = llvm.getelementptr %p470[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a465, %p474 : f32, !llvm.ptr
              %p475 = llvm.getelementptr %p470[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i476 = arith.muli %two, %q : i64
              %p477 = llvm.getelementptr %grow[%i476] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i478 = arith.addi %i398, %two : i64
              %p479 = llvm.getelementptr %elbuf[%i478] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v480 = llvm.load %p479 : !llvm.ptr -> f32
              %i481 = arith.addi %i398, %three : i64
              %p482 = llvm.getelementptr %elbuf[%i481] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v483 = llvm.load %p482 : !llvm.ptr -> f32
              %m484 = arith.mulf %r348#8, %v480 : f32
              %m485 = arith.mulf %r348#9, %v480 : f32
              %m486 = arith.mulf %r348#10, %v480 : f32
              %m487 = arith.mulf %r348#11, %v480 : f32
              %m488 = arith.mulf %r348#12, %v483 : f32
              %m489 = arith.mulf %r348#13, %v483 : f32
              %m490 = arith.mulf %r348#14, %v483 : f32
              %m491 = arith.mulf %r348#15, %v483 : f32
              %i492 = arith.addi %i398, %three : i64
              %r493:10 = scf.for %ss = %zero to %i492 step %one iter_args(%ya0 = %m484, %ya1 = %m485, %ya2 = %m486, %ya3 = %m487, %yb0 = %m488, %yb1 = %m489, %yb2 = %m490, %yb3 = %m491, %gp = %p477, %xp = %p331) -> (f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) : i64 {
                %v494 = llvm.load %gp : !llvm.ptr -> f32
                %p495 = llvm.getelementptr %gp[%q] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v496 = llvm.load %p495 : !llvm.ptr -> f32
                %p497 = llvm.getelementptr %xp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v498 = llvm.load %p497 : !llvm.ptr -> f32
                %p499 = llvm.getelementptr %xp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v500 = llvm.load %p499 : !llvm.ptr -> f32
                %p501 = llvm.getelementptr %xp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v502 = llvm.load %p501 : !llvm.ptr -> f32
                %p503 = llvm.getelementptr %xp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v504 = llvm.load %p503 : !llvm.ptr -> f32
                %m505 = arith.mulf %v494, %v498 : f32
                %a506 = arith.addf %ya0, %m505 : f32
                %m507 = arith.mulf %v494, %v500 : f32
                %a508 = arith.addf %ya1, %m507 : f32
                %m509 = arith.mulf %v494, %v502 : f32
                %a510 = arith.addf %ya2, %m509 : f32
                %m511 = arith.mulf %v494, %v504 : f32
                %a512 = arith.addf %ya3, %m511 : f32
                %m513 = arith.mulf %v496, %v498 : f32
                %a514 = arith.addf %yb0, %m513 : f32
                %m515 = arith.mulf %v496, %v500 : f32
                %a516 = arith.addf %yb1, %m515 : f32
                %m517 = arith.mulf %v496, %v502 : f32
                %a518 = arith.addf %yb2, %m517 : f32
                %m519 = arith.mulf %v496, %v504 : f32
                %a520 = arith.addf %yb3, %m519 : f32
                %p521 = llvm.getelementptr %gp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p522 = llvm.getelementptr %xp[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a506, %a508, %a510, %a512, %a514, %a516, %a518, %a520, %p521, %p522 : f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr
              }
              %i523 = arith.addi %i398, %three : i64
              %i524 = arith.muli %one, %q : i64
              %i525 = arith.addi %i524, %i523 : i64
              %p526 = llvm.getelementptr %p477[%i525] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v527 = llvm.load %p526 : !llvm.ptr -> f32
              %i528 = arith.muli %i523, %hp : i64
              %p529 = llvm.getelementptr %p331[%i528] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p530 = llvm.getelementptr %p529[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v531 = llvm.load %p530 : !llvm.ptr -> f32
              %m532 = arith.mulf %v527, %v531 : f32
              %a533 = arith.addf %r493#4, %m532 : f32
              %p534 = llvm.getelementptr %p529[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v535 = llvm.load %p534 : !llvm.ptr -> f32
              %m536 = arith.mulf %v527, %v535 : f32
              %a537 = arith.addf %r493#5, %m536 : f32
              %p538 = llvm.getelementptr %p529[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v539 = llvm.load %p538 : !llvm.ptr -> f32
              %m540 = arith.mulf %v527, %v539 : f32
              %a541 = arith.addf %r493#6, %m540 : f32
              %p542 = llvm.getelementptr %p529[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v543 = llvm.load %p542 : !llvm.ptr -> f32
              %m544 = arith.mulf %v527, %v543 : f32
              %a545 = arith.addf %r493#7, %m544 : f32
              %p546 = llvm.getelementptr %p475[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r493#0, %p546 : f32, !llvm.ptr
              %p547 = llvm.getelementptr %p475[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r493#1, %p547 : f32, !llvm.ptr
              %p548 = llvm.getelementptr %p475[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r493#2, %p548 : f32, !llvm.ptr
              %p549 = llvm.getelementptr %p475[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r493#3, %p549 : f32, !llvm.ptr
              %p550 = llvm.getelementptr %p475[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p551 = llvm.getelementptr %p550[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a533, %p551 : f32, !llvm.ptr
              %p552 = llvm.getelementptr %p550[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a537, %p552 : f32, !llvm.ptr
              %p553 = llvm.getelementptr %p550[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a541, %p553 : f32, !llvm.ptr
              %p554 = llvm.getelementptr %p550[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a545, %p554 : f32, !llvm.ptr
              %p555 = llvm.getelementptr %p550[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i556 = arith.muli %two, %q : i64
              %p557 = llvm.getelementptr %p477[%i556] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p558 = llvm.getelementptr %c40[%i324] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p559 = llvm.getelementptr %c41[%i324] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p560 = llvm.getelementptr %c42[%i324] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p561 = llvm.getelementptr %c43[%i324] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %p558, %p559, %p560, %p561, %p555, %p557 : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr
            }
          }
          %i562 = arith.muli %i150, %h : i64
          %i563 = arith.addi %i562, %hh : i64
          %i564 = arith.muli %i563, %p : i64
          %i565 = arith.muli %two, %n : i64
          %i566 = arith.muli %three, %n : i64
          %i567 = arith.muli %two, %p : i64
          %i568 = arith.muli %three, %p : i64
          scf.for %pb = %zero to %pt step %one : i64 {
            %i569 = arith.muli %pb, %four : i64
            %i570 = arith.addi %i564, %i569 : i64
            %p571 = llvm.getelementptr %x[%i570] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %i572 = arith.muli %i569, %n : i64
            scf.for %nb = %zero to %nt step %one : i64 {
              %i573 = arith.muli %nb, %four : i64
              %p574 = llvm.getelementptr %bwbuf[%i573] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i575 = arith.addi %i572, %i573 : i64
              %p576 = llvm.getelementptr %stbuf[%i575] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i577 = arith.addi %i575, %n : i64
              %p578 = llvm.getelementptr %stbuf[%i577] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i579 = arith.addi %i575, %i565 : i64
              %p580 = llvm.getelementptr %stbuf[%i579] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i581 = arith.addi %i575, %i566 : i64
              %p582 = llvm.getelementptr %stbuf[%i581] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p583 = llvm.getelementptr %p576[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v584 = llvm.load %p583 : !llvm.ptr -> f32
              %m585 = arith.mulf %m183, %v584 : f32
              %p586 = llvm.getelementptr %p576[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v587 = llvm.load %p586 : !llvm.ptr -> f32
              %m588 = arith.mulf %m183, %v587 : f32
              %p589 = llvm.getelementptr %p576[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v590 = llvm.load %p589 : !llvm.ptr -> f32
              %m591 = arith.mulf %m183, %v590 : f32
              %p592 = llvm.getelementptr %p576[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v593 = llvm.load %p592 : !llvm.ptr -> f32
              %m594 = arith.mulf %m183, %v593 : f32
              %p595 = llvm.getelementptr %p578[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v596 = llvm.load %p595 : !llvm.ptr -> f32
              %m597 = arith.mulf %m183, %v596 : f32
              %p598 = llvm.getelementptr %p578[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v599 = llvm.load %p598 : !llvm.ptr -> f32
              %m600 = arith.mulf %m183, %v599 : f32
              %p601 = llvm.getelementptr %p578[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v602 = llvm.load %p601 : !llvm.ptr -> f32
              %m603 = arith.mulf %m183, %v602 : f32
              %p604 = llvm.getelementptr %p578[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v605 = llvm.load %p604 : !llvm.ptr -> f32
              %m606 = arith.mulf %m183, %v605 : f32
              %p607 = llvm.getelementptr %p580[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v608 = llvm.load %p607 : !llvm.ptr -> f32
              %m609 = arith.mulf %m183, %v608 : f32
              %p610 = llvm.getelementptr %p580[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v611 = llvm.load %p610 : !llvm.ptr -> f32
              %m612 = arith.mulf %m183, %v611 : f32
              %p613 = llvm.getelementptr %p580[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v614 = llvm.load %p613 : !llvm.ptr -> f32
              %m615 = arith.mulf %m183, %v614 : f32
              %p616 = llvm.getelementptr %p580[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v617 = llvm.load %p616 : !llvm.ptr -> f32
              %m618 = arith.mulf %m183, %v617 : f32
              %p619 = llvm.getelementptr %p582[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v620 = llvm.load %p619 : !llvm.ptr -> f32
              %m621 = arith.mulf %m183, %v620 : f32
              %p622 = llvm.getelementptr %p582[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v623 = llvm.load %p622 : !llvm.ptr -> f32
              %m624 = arith.mulf %m183, %v623 : f32
              %p625 = llvm.getelementptr %p582[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v626 = llvm.load %p625 : !llvm.ptr -> f32
              %m627 = arith.mulf %m183, %v626 : f32
              %p628 = llvm.getelementptr %p582[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v629 = llvm.load %p628 : !llvm.ptr -> f32
              %m630 = arith.mulf %m183, %v629 : f32
              %r631:18 = scf.for %l = %zero to %q step %one iter_args(%a00 = %m585, %a01 = %m588, %a02 = %m591, %a03 = %m594, %a10 = %m597, %a11 = %m600, %a12 = %m603, %a13 = %m606, %a20 = %m609, %a21 = %m612, %a22 = %m615, %a23 = %m618, %a30 = %m621, %a31 = %m624, %a32 = %m627, %a33 = %m630, %xp = %p571, %bp = %p574) -> (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) : i64 {
                %p632 = llvm.getelementptr %xp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v633 = llvm.load %p632 : !llvm.ptr -> f32
                %p634 = llvm.getelementptr %xp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v635 = llvm.load %p634 : !llvm.ptr -> f32
                %p636 = llvm.getelementptr %xp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v637 = llvm.load %p636 : !llvm.ptr -> f32
                %p638 = llvm.getelementptr %xp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v639 = llvm.load %p638 : !llvm.ptr -> f32
                %p640 = llvm.getelementptr %bp[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v641 = llvm.load %p640 : !llvm.ptr -> f32
                %p642 = llvm.getelementptr %bp[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v643 = llvm.load %p642 : !llvm.ptr -> f32
                %p644 = llvm.getelementptr %bp[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v645 = llvm.load %p644 : !llvm.ptr -> f32
                %p646 = llvm.getelementptr %bp[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v647 = llvm.load %p646 : !llvm.ptr -> f32
                %m648 = arith.mulf %v633, %v641 : f32
                %a649 = arith.addf %a00, %m648 : f32
                %m650 = arith.mulf %v633, %v643 : f32
                %a651 = arith.addf %a01, %m650 : f32
                %m652 = arith.mulf %v633, %v645 : f32
                %a653 = arith.addf %a02, %m652 : f32
                %m654 = arith.mulf %v633, %v647 : f32
                %a655 = arith.addf %a03, %m654 : f32
                %m656 = arith.mulf %v635, %v641 : f32
                %a657 = arith.addf %a10, %m656 : f32
                %m658 = arith.mulf %v635, %v643 : f32
                %a659 = arith.addf %a11, %m658 : f32
                %m660 = arith.mulf %v635, %v645 : f32
                %a661 = arith.addf %a12, %m660 : f32
                %m662 = arith.mulf %v635, %v647 : f32
                %a663 = arith.addf %a13, %m662 : f32
                %m664 = arith.mulf %v637, %v641 : f32
                %a665 = arith.addf %a20, %m664 : f32
                %m666 = arith.mulf %v637, %v643 : f32
                %a667 = arith.addf %a21, %m666 : f32
                %m668 = arith.mulf %v637, %v645 : f32
                %a669 = arith.addf %a22, %m668 : f32
                %m670 = arith.mulf %v637, %v647 : f32
                %a671 = arith.addf %a23, %m670 : f32
                %m672 = arith.mulf %v639, %v641 : f32
                %a673 = arith.addf %a30, %m672 : f32
                %m674 = arith.mulf %v639, %v643 : f32
                %a675 = arith.addf %a31, %m674 : f32
                %m676 = arith.mulf %v639, %v645 : f32
                %a677 = arith.addf %a32, %m676 : f32
                %m678 = arith.mulf %v639, %v647 : f32
                %a679 = arith.addf %a33, %m678 : f32
                %p680 = llvm.getelementptr %xp[%hp] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p681 = llvm.getelementptr %bp[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %a649, %a651, %a653, %a655, %a657, %a659, %a661, %a663, %a665, %a667, %a669, %a671, %a673, %a675, %a677, %a679, %p680, %p681 : f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr
              }
              %i682 = arith.muli %i573, %p : i64
              %i683 = arith.addi %i682, %i569 : i64
              %p684 = llvm.getelementptr %stT[%i683] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i685 = arith.addi %i683, %p : i64
              %p686 = llvm.getelementptr %stT[%i685] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i687 = arith.addi %i683, %i567 : i64
              %p688 = llvm.getelementptr %stT[%i687] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %i689 = arith.addi %i683, %i568 : i64
              %p690 = llvm.getelementptr %stT[%i689] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %p691 = llvm.getelementptr %p576[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#0, %p691 : f32, !llvm.ptr
              %p692 = llvm.getelementptr %p684[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#0, %p692 : f32, !llvm.ptr
              %p693 = llvm.getelementptr %p576[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#1, %p693 : f32, !llvm.ptr
              %p694 = llvm.getelementptr %p686[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#1, %p694 : f32, !llvm.ptr
              %p695 = llvm.getelementptr %p576[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#2, %p695 : f32, !llvm.ptr
              %p696 = llvm.getelementptr %p688[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#2, %p696 : f32, !llvm.ptr
              %p697 = llvm.getelementptr %p576[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#3, %p697 : f32, !llvm.ptr
              %p698 = llvm.getelementptr %p690[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#3, %p698 : f32, !llvm.ptr
              %p699 = llvm.getelementptr %p578[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#4, %p699 : f32, !llvm.ptr
              %p700 = llvm.getelementptr %p684[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#4, %p700 : f32, !llvm.ptr
              %p701 = llvm.getelementptr %p578[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#5, %p701 : f32, !llvm.ptr
              %p702 = llvm.getelementptr %p686[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#5, %p702 : f32, !llvm.ptr
              %p703 = llvm.getelementptr %p578[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#6, %p703 : f32, !llvm.ptr
              %p704 = llvm.getelementptr %p688[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#6, %p704 : f32, !llvm.ptr
              %p705 = llvm.getelementptr %p578[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#7, %p705 : f32, !llvm.ptr
              %p706 = llvm.getelementptr %p690[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#7, %p706 : f32, !llvm.ptr
              %p707 = llvm.getelementptr %p580[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#8, %p707 : f32, !llvm.ptr
              %p708 = llvm.getelementptr %p684[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#8, %p708 : f32, !llvm.ptr
              %p709 = llvm.getelementptr %p580[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#9, %p709 : f32, !llvm.ptr
              %p710 = llvm.getelementptr %p686[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#9, %p710 : f32, !llvm.ptr
              %p711 = llvm.getelementptr %p580[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#10, %p711 : f32, !llvm.ptr
              %p712 = llvm.getelementptr %p688[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#10, %p712 : f32, !llvm.ptr
              %p713 = llvm.getelementptr %p580[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#11, %p713 : f32, !llvm.ptr
              %p714 = llvm.getelementptr %p690[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#11, %p714 : f32, !llvm.ptr
              %p715 = llvm.getelementptr %p582[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#12, %p715 : f32, !llvm.ptr
              %p716 = llvm.getelementptr %p684[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#12, %p716 : f32, !llvm.ptr
              %p717 = llvm.getelementptr %p582[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#13, %p717 : f32, !llvm.ptr
              %p718 = llvm.getelementptr %p686[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#13, %p718 : f32, !llvm.ptr
              %p719 = llvm.getelementptr %p582[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#14, %p719 : f32, !llvm.ptr
              %p720 = llvm.getelementptr %p688[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#14, %p720 : f32, !llvm.ptr
              %p721 = llvm.getelementptr %p582[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#15, %p721 : f32, !llvm.ptr
              %p722 = llvm.getelementptr %p690[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r631#15, %p722 : f32, !llvm.ptr
            }
          }
        }
        scf.for %i_1 = %zero to %pn step %four : i64 {
          %p723 = llvm.getelementptr %stbuf[%i_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %i724 = arith.addi %i141, %i_1 : i64
          %p725 = llvm.getelementptr %out[%i724] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %p726 = llvm.getelementptr %p723[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v727 = llvm.load %p726 : !llvm.ptr -> f32
          %p728 = llvm.getelementptr %p723[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v729 = llvm.load %p728 : !llvm.ptr -> f32
          %p730 = llvm.getelementptr %p723[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v731 = llvm.load %p730 : !llvm.ptr -> f32
          %p732 = llvm.getelementptr %p723[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v733 = llvm.load %p732 : !llvm.ptr -> f32
          %p734 = llvm.getelementptr %p725[%zero] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v727, %p734 : f32, !llvm.ptr
          %p735 = llvm.getelementptr %p725[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v729, %p735 : f32, !llvm.ptr
          %p736 = llvm.getelementptr %p725[%two] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v731, %p736 : f32, !llvm.ptr
          %p737 = llvm.getelementptr %p725[%three] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v733, %p737 : f32, !llvm.ptr
        }
      }
    }
    return %ok : i32
  }
}
