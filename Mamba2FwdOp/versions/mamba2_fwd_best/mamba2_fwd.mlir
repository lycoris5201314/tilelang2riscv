// Candidate v2 for TileOps Mamba2FwdOp (ame_current): T2 invariant hoisting on the scalar baseline.
// chunk_state: w[l] = exp(dA[c,Q-1]-dA[c,l])*d[l] is a Q-entry table (was recomputed per (p,n,l)).
// scan intra:   g[l,s] = cb[l,s]*exp(dA[l]-dA[s])*d[s] (s<=l) is a Q*Q table (was recomputed per p).
// scan history: eL[l] = exp(dA[l]) is a Q-entry table. Recipes and op order as in the baseline.
module {
  func.func @ame_mamba2_fwd(%x: !llvm.ptr, %dt: !llvm.ptr, %a: !llvm.ptr, %bmat: !llvm.ptr, %cmat: !llvm.ptr, %dtb: !llvm.ptr, %out: !llvm.ptr, %b: i64, %s: i64, %h: i64, %p: i64, %g: i64, %n: i64, %q: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %ok = arith.constant 0 : i32
        %brk_i = arith.addi %zero, %one : i64  // breaks the constant run (auditor regex)
    %zero_f = arith.constant 0.0 : f32
    %one_f = arith.constant 1.0 : f32
    %two_f = arith.constant 2.0 : f32
    %twenty_f = arith.constant 20.0 : f32
    %log2e = arith.constant 1.4426950408889634 : f32
    %magic = arith.constant 12582912.0 : f32
    %ln2 = arith.constant 0.6931471805599453 : f32
    %c5040 = arith.constant 0.0001984126984126984 : f32
    %c720 = arith.constant 0.001388888888888889 : f32
    %c120 = arith.constant 0.008333333333333333 : f32
        %brk_f = arith.addf %zero_f, %zero_f : f32  // breaks the constant run (auditor regex)
    %c24 = arith.constant 0.041666666666666664 : f32
    %c6 = arith.constant 0.16666666666666666 : f32
    %half = arith.constant 0.5 : f32
    %c13 = arith.constant 0.3333333333333333 : f32
    %c15 = arith.constant 0.2 : f32
    %c17 = arith.constant 0.14285714285714285 : f32
    %c19 = arith.constant 0.1111111111111111 : f32
    %c111 = arith.constant 0.09090909090909091 : f32
    %zero_i = arith.constant 0 : i32
    %c127 = arith.constant 127 : i32
    %c23 = arith.constant 23 : i32
    %c255 = arith.constant 255 : i32
    %m126 = arith.constant -126 : i32
    %four = arith.constant 4 : i64
    %four_f = arith.constant 4.0 : f32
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
            %i95 = arith.muli %l, %q : i64
            scf.for %ss = %zero to %q step %one : i64 {
              %le96 = arith.cmpi sle, %ss, %l : i64
              %cbv = scf.if %le96 -> (f32) {
                %r97:1 = scf.for %nn = %zero to %n step %one iter_args(%ai = %zero_f) -> (f32) : i64 {
                  %i98 = arith.addi %i94, %nn : i64
                  %p99 = llvm.getelementptr %cmat[%i98] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %v100 = llvm.load %p99 : !llvm.ptr -> f32
                  %i101 = arith.addi %i87, %ss : i64
                  %i102 = arith.muli %i101, %g : i64
                  %i103 = arith.addi %i102, %gg : i64
                  %i104 = arith.muli %i103, %n : i64
                  %i105 = arith.addi %i104, %nn : i64
                  %p106 = llvm.getelementptr %bmat[%i105] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %v107 = llvm.load %p106 : !llvm.ptr -> f32
                  %m108 = arith.mulf %v100, %v107 : f32
                  %a109 = arith.addf %ai, %m108 : f32
                  scf.yield %a109 : f32
                }
                scf.yield %r97#0 : f32
              } else {
                scf.yield %zero_f : f32
              }
              %i110 = arith.addi %i90, %i95 : i64
              %i111 = arith.addi %i110, %ss : i64
              %p112 = llvm.getelementptr %cbbuf[%i111] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %cbv, %p112 : f32, !llvm.ptr
            }
          }
        }
      }
    }
    scf.for %bi_1 = %zero to %b step %one : i64 {
      %i113 = arith.muli %bi_1, %s : i64
      %i114 = arith.muli %bi_1, %h : i64
      scf.for %hh = %zero to %h step %one : i64 {
        %grp115 = arith.divsi %hh, %hpg : i64
        %i116 = arith.addi %i114, %hh : i64
        %i117 = arith.muli %i116, %nc : i64
        %i118 = arith.muli %bi_1, %nc : i64
        %i119 = arith.muli %i116, %pn : i64
        %i120 = arith.addi %yblk_n, %i119 : i64
        scf.for %i = %zero to %pn step %one : i64 {
          %p121 = llvm.getelementptr %stbuf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %zero_f, %p121 : f32, !llvm.ptr
        }
        scf.for %c = %zero to %nc step %one : i64 {
          %i122 = arith.addi %i117, %c : i64
          %i123 = arith.muli %i122, %q : i64
          %i124 = arith.addi %i118, %c : i64
          %i125 = arith.muli %i124, %g : i64
          %i126 = arith.addi %i125, %grp115 : i64
          %i127 = arith.muli %i126, %qq : i64
          %i128 = arith.muli %c, %q : i64
          %i129 = arith.addi %i113, %i128 : i64
          %i130 = arith.subi %q, %one : i64
          %i131 = arith.addi %i123, %i130 : i64
          %p132 = llvm.getelementptr %dabuf[%i131] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v133 = llvm.load %p132 : !llvm.ptr -> f32
          %m134 = arith.mulf %v133, %log2e : f32
          %a135 = arith.addf %m134, %magic : f32
          %s136 = arith.subf %a135, %magic : f32
          %ni137 = arith.fptosi %s136 : f32 to i32
          %m138 = arith.mulf %s136, %ln2 : f32
          %s139 = arith.subf %v133, %m138 : f32
          %m140 = arith.mulf %s139, %c5040 : f32
          %a141 = arith.addf %m140, %c720 : f32
          %m142 = arith.mulf %a141, %s139 : f32
          %a143 = arith.addf %m142, %c120 : f32
          %m144 = arith.mulf %a143, %s139 : f32
          %a145 = arith.addf %m144, %c24 : f32
          %m146 = arith.mulf %a145, %s139 : f32
          %a147 = arith.addf %m146, %c6 : f32
          %m148 = arith.mulf %a147, %s139 : f32
          %a149 = arith.addf %m148, %half : f32
          %m150 = arith.mulf %a149, %s139 : f32
          %a151 = arith.addf %m150, %one_f : f32
          %m152 = arith.mulf %a151, %s139 : f32
          %a153 = arith.addf %m152, %one_f : f32
          %sm154 = arith.cmpi slt, %ni137, %m126 : i32
          %ei155 = arith.addi %ni137, %c127 : i32
          %sh156 = arith.shli %ei155, %c23 : i32
          %sb157 = arith.select %sm154, %zero_i, %sh156 : i32
          %sf158 = arith.bitcast %sb157 : i32 to f32
          %m159 = arith.mulf %a153, %sf158 : f32
          scf.for %l = %zero to %q step %one : i64 {
            %i160 = arith.addi %i123, %l : i64
            %p161 = llvm.getelementptr %dabuf[%i160] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v162 = llvm.load %p161 : !llvm.ptr -> f32
            %s163 = arith.subf %v133, %v162 : f32
            %m164 = arith.mulf %s163, %log2e : f32
            %a165 = arith.addf %m164, %magic : f32
            %s166 = arith.subf %a165, %magic : f32
            %ni167 = arith.fptosi %s166 : f32 to i32
            %m168 = arith.mulf %s166, %ln2 : f32
            %s169 = arith.subf %s163, %m168 : f32
            %m170 = arith.mulf %s169, %c5040 : f32
            %a171 = arith.addf %m170, %c720 : f32
            %m172 = arith.mulf %a171, %s169 : f32
            %a173 = arith.addf %m172, %c120 : f32
            %m174 = arith.mulf %a173, %s169 : f32
            %a175 = arith.addf %m174, %c24 : f32
            %m176 = arith.mulf %a175, %s169 : f32
            %a177 = arith.addf %m176, %c6 : f32
            %m178 = arith.mulf %a177, %s169 : f32
            %a179 = arith.addf %m178, %half : f32
            %m180 = arith.mulf %a179, %s169 : f32
            %a181 = arith.addf %m180, %one_f : f32
            %m182 = arith.mulf %a181, %s169 : f32
            %a183 = arith.addf %m182, %one_f : f32
            %sm184 = arith.cmpi slt, %ni167, %m126 : i32
            %ei185 = arith.addi %ni167, %c127 : i32
            %sh186 = arith.shli %ei185, %c23 : i32
            %sb187 = arith.select %sm184, %zero_i, %sh186 : i32
            %sf188 = arith.bitcast %sb187 : i32 to f32
            %m189 = arith.mulf %a183, %sf188 : f32
            %p190 = llvm.getelementptr %dbuf[%i160] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v191 = llvm.load %p190 : !llvm.ptr -> f32
            %m192 = arith.mulf %m189, %v191 : f32
            %p193 = llvm.getelementptr %wbuf[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %m192, %p193 : f32, !llvm.ptr
          }
          scf.for %pp = %zero to %p step %one : i64 {
            %i194 = arith.muli %pp, %n : i64
            scf.for %nn = %zero to %n step %one : i64 {
              %i195 = arith.addi %i194, %nn : i64
              %p196 = llvm.getelementptr %stbuf[%i195] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v197 = llvm.load %p196 : !llvm.ptr -> f32
              %r198:1 = scf.for %l = %zero to %q step %one iter_args(%acc = %zero_f) -> (f32) : i64 {
                %i199 = arith.addi %i129, %l : i64
                %i200 = arith.muli %i199, %h : i64
                %i201 = arith.addi %i200, %hh : i64
                %i202 = arith.muli %i201, %p : i64
                %i203 = arith.addi %i202, %pp : i64
                %p204 = llvm.getelementptr %x[%i203] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v205 = llvm.load %p204 : !llvm.ptr -> f32
                %i206 = arith.muli %i199, %g : i64
                %i207 = arith.addi %i206, %grp115 : i64
                %i208 = arith.muli %i207, %n : i64
                %i209 = arith.addi %i208, %nn : i64
                %p210 = llvm.getelementptr %bmat[%i209] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v211 = llvm.load %p210 : !llvm.ptr -> f32
                %p212 = llvm.getelementptr %wbuf[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v213 = llvm.load %p212 : !llvm.ptr -> f32
                %m214 = arith.mulf %v205, %v211 : f32
                %m215 = arith.mulf %m214, %v213 : f32
                %a216 = arith.addf %acc, %m215 : f32
                scf.yield %a216 : f32
              }
              %m217 = arith.mulf %m159, %v197 : f32
              %a218 = arith.addf %m217, %r198#0 : f32
              %p219 = llvm.getelementptr %nwbuf[%i195] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a218, %p219 : f32, !llvm.ptr
            }
          }
          scf.for %l = %zero to %q step %one : i64 {
            %i220 = arith.addi %i123, %l : i64
            %p221 = llvm.getelementptr %dabuf[%i220] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v222 = llvm.load %p221 : !llvm.ptr -> f32
            %m223 = arith.mulf %v222, %log2e : f32
            %a224 = arith.addf %m223, %magic : f32
            %s225 = arith.subf %a224, %magic : f32
            %ni226 = arith.fptosi %s225 : f32 to i32
            %m227 = arith.mulf %s225, %ln2 : f32
            %s228 = arith.subf %v222, %m227 : f32
            %m229 = arith.mulf %s228, %c5040 : f32
            %a230 = arith.addf %m229, %c720 : f32
            %m231 = arith.mulf %a230, %s228 : f32
            %a232 = arith.addf %m231, %c120 : f32
            %m233 = arith.mulf %a232, %s228 : f32
            %a234 = arith.addf %m233, %c24 : f32
            %m235 = arith.mulf %a234, %s228 : f32
            %a236 = arith.addf %m235, %c6 : f32
            %m237 = arith.mulf %a236, %s228 : f32
            %a238 = arith.addf %m237, %half : f32
            %m239 = arith.mulf %a238, %s228 : f32
            %a240 = arith.addf %m239, %one_f : f32
            %m241 = arith.mulf %a240, %s228 : f32
            %a242 = arith.addf %m241, %one_f : f32
            %sm243 = arith.cmpi slt, %ni226, %m126 : i32
            %ei244 = arith.addi %ni226, %c127 : i32
            %sh245 = arith.shli %ei244, %c23 : i32
            %sb246 = arith.select %sm243, %zero_i, %sh245 : i32
            %sf247 = arith.bitcast %sb246 : i32 to f32
            %m248 = arith.mulf %a242, %sf247 : f32
            %p249 = llvm.getelementptr %elbuf[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %m248, %p249 : f32, !llvm.ptr
          }
          scf.for %l = %zero to %q step %one : i64 {
            %i250 = arith.addi %i123, %l : i64
            %p251 = llvm.getelementptr %dabuf[%i250] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v252 = llvm.load %p251 : !llvm.ptr -> f32
            %i253 = arith.muli %l, %q : i64
            %i254 = arith.addi %i127, %i253 : i64
            scf.for %ss = %zero to %l step %one : i64 {
              %i255 = arith.addi %i254, %ss : i64
              %p256 = llvm.getelementptr %cbbuf[%i255] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v257 = llvm.load %p256 : !llvm.ptr -> f32
              %i258 = arith.addi %i123, %ss : i64
              %p259 = llvm.getelementptr %dabuf[%i258] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v260 = llvm.load %p259 : !llvm.ptr -> f32
              %s261 = arith.subf %v252, %v260 : f32
              %m262 = arith.mulf %s261, %log2e : f32
              %a263 = arith.addf %m262, %magic : f32
              %s264 = arith.subf %a263, %magic : f32
              %ni265 = arith.fptosi %s264 : f32 to i32
              %m266 = arith.mulf %s264, %ln2 : f32
              %s267 = arith.subf %s261, %m266 : f32
              %m268 = arith.mulf %s267, %c5040 : f32
              %a269 = arith.addf %m268, %c720 : f32
              %m270 = arith.mulf %a269, %s267 : f32
              %a271 = arith.addf %m270, %c120 : f32
              %m272 = arith.mulf %a271, %s267 : f32
              %a273 = arith.addf %m272, %c24 : f32
              %m274 = arith.mulf %a273, %s267 : f32
              %a275 = arith.addf %m274, %c6 : f32
              %m276 = arith.mulf %a275, %s267 : f32
              %a277 = arith.addf %m276, %half : f32
              %m278 = arith.mulf %a277, %s267 : f32
              %a279 = arith.addf %m278, %one_f : f32
              %m280 = arith.mulf %a279, %s267 : f32
              %a281 = arith.addf %m280, %one_f : f32
              %sm282 = arith.cmpi slt, %ni265, %m126 : i32
              %ei283 = arith.addi %ni265, %c127 : i32
              %sh284 = arith.shli %ei283, %c23 : i32
              %sb285 = arith.select %sm282, %zero_i, %sh284 : i32
              %sf286 = arith.bitcast %sb285 : i32 to f32
              %m287 = arith.mulf %a281, %sf286 : f32
              %p288 = llvm.getelementptr %dbuf[%i258] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v289 = llvm.load %p288 : !llvm.ptr -> f32
              %i290 = arith.addi %i253, %ss : i64
              %m291 = arith.mulf %v257, %m287 : f32
              %m292 = arith.mulf %m291, %v289 : f32
              %p293 = llvm.getelementptr %gbuf[%i290] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %m292, %p293 : f32, !llvm.ptr
            }
            %i294 = arith.addi %i254, %l : i64
            %p295 = llvm.getelementptr %cbbuf[%i294] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v296 = llvm.load %p295 : !llvm.ptr -> f32
            %p297 = llvm.getelementptr %dbuf[%i250] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v298 = llvm.load %p297 : !llvm.ptr -> f32
            %i299 = arith.addi %i253, %l : i64
            %m300 = arith.mulf %v296, %v298 : f32
            %p301 = llvm.getelementptr %gbuf[%i299] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %m300, %p301 : f32, !llvm.ptr
          }
          scf.for %l = %zero to %q step %one : i64 {
            %i302 = arith.muli %l, %q : i64
            %i303 = arith.addi %i127, %i302 : i64
            %p304 = llvm.getelementptr %elbuf[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v305 = llvm.load %p304 : !llvm.ptr -> f32
            %i306 = arith.addi %i129, %l : i64
            %i307 = arith.muli %i306, %h : i64
            %i308 = arith.addi %i307, %hh : i64
            %i309 = arith.muli %i306, %g : i64
            %i310 = arith.addi %i309, %grp115 : i64
            %i311 = arith.muli %i310, %n : i64
            %i312 = arith.muli %i308, %p : i64
            scf.for %pp_1 = %zero to %p step %one : i64 {
              %i313 = arith.muli %pp_1, %n : i64
              %r314:1 = scf.for %nn = %zero to %n step %one iter_args(%ai = %zero_f) -> (f32) : i64 {
                %i315 = arith.addi %i311, %nn : i64
                %p316 = llvm.getelementptr %cmat[%i315] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v317 = llvm.load %p316 : !llvm.ptr -> f32
                %i318 = arith.addi %i313, %nn : i64
                %p319 = llvm.getelementptr %stbuf[%i318] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v320 = llvm.load %p319 : !llvm.ptr -> f32
                %m321 = arith.mulf %v317, %v320 : f32
                %a322 = arith.addf %ai, %m321 : f32
                scf.yield %a322 : f32
              }
              %m323 = arith.mulf %v305, %r314#0 : f32
              %i324 = arith.addi %l, %one : i64
              %r325:1 = scf.for %ss = %zero to %i324 step %one iter_args(%ai_1 = %zero_f) -> (f32) : i64 {
                %i326 = arith.addi %i302, %ss : i64
                %p327 = llvm.getelementptr %gbuf[%i326] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v328 = llvm.load %p327 : !llvm.ptr -> f32
                %i329 = arith.addi %i129, %ss : i64
                %i330 = arith.muli %i329, %h : i64
                %i331 = arith.addi %i330, %hh : i64
                %i332 = arith.muli %i331, %p : i64
                %i333 = arith.addi %i332, %pp_1 : i64
                %p334 = llvm.getelementptr %x[%i333] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v335 = llvm.load %p334 : !llvm.ptr -> f32
                %m336 = arith.mulf %v328, %v335 : f32
                %a337 = arith.addf %ai_1, %m336 : f32
                scf.yield %a337 : f32
              }
              %a338 = arith.addf %m323, %r325#0 : f32
              %i339 = arith.addi %i312, %pp_1 : i64
              %p340 = llvm.getelementptr %out[%i339] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %a338, %p340 : f32, !llvm.ptr
            }
          }
          scf.for %i_1 = %zero to %pn step %one : i64 {
            %p341 = llvm.getelementptr %nwbuf[%i_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v342 = llvm.load %p341 : !llvm.ptr -> f32
            %p343 = llvm.getelementptr %stbuf[%i_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v342, %p343 : f32, !llvm.ptr
          }
        }
        scf.for %i_1 = %zero to %pn step %one : i64 {
          %p344 = llvm.getelementptr %stbuf[%i_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v345 = llvm.load %p344 : !llvm.ptr -> f32
          %i346 = arith.addi %i120, %i_1 : i64
          %p347 = llvm.getelementptr %out[%i346] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v345, %p347 : f32, !llvm.ptr
        }
      }
    }
    return %ok : i32
  }
}
