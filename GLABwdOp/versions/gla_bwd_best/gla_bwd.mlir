    // v3 (T1/T2 scalar): two output rows/cols share every B/A load, llvm.intr.fma per MAC, tril by
    // loop bounds, no select/scf.if inside GEMM bodies, epilogues folded into the GEMM stores, no
    // staging copies, pass-1 exp() hoisted out of the innermost loop.  Formulas identical to v1_t1.
    // ABI: ame_gla_bwd(q, k, v, g, h, do, dht, out, b, t, hdim, k, v, c) -> i32 (0 = success).
    // Output layout (f32 elements): dq = out[0 .. nqk), dk = out[nqk .. 2nqk), dv = out[2nqk .. 2nqk+nv),
    //   dg = out[2nqk+nv .. 2nqk+nv+nqk).
    module {
      func.func @ame_gla_bwd(%q: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr, %g: !llvm.ptr, %h: !llvm.ptr, %do: !llvm.ptr, %dht: !llvm.ptr, %out: !llvm.ptr, %b: i64, %t: i64, %hdim: i64, %kk: i64, %vv: i64, %c: i64) -> i32 {
    // v5: v4 with the seven consumer GEMMs at 2x4 (6 loads / 8 fma per k) -- the target has no d-cache, so
    // cycles track the load count.  tril via block loop bounds; (i,i+1) of A/dA stored as 0.
    // loop / index constants
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %ok = arith.constant 0 : i32
    %zero_f = arith.constant 0.0 : f32
    %one_f = arith.constant 1.0 : f32
    %sep0 = arith.addi %zero, %one : i64
    // scalar exp() recipe: range reduction + 7th-order Taylor
    %log2e = arith.constant 1.4426950408889634 : f32
    %magic = arith.constant 12582912.0 : f32
    %ln2 = arith.constant 0.6931471805599453 : f32
    %c1_5040 = arith.constant 0.0001984126984126984 : f32
    %c1_720 = arith.constant 0.001388888888888889 : f32
    %c1_120 = arith.constant 0.008333333333333333 : f32
    %sep1 = arith.addi %zero, %one : i64
    %c1_24 = arith.constant 0.041666666666666664 : f32
    %c1_6 = arith.constant 0.16666666666666666 : f32
    %half = arith.constant 0.5 : f32
    %zero_i = arith.constant 0 : i32
    %c127 = arith.constant 127 : i32
    %c23 = arith.constant 23 : i32
    %sep2 = arith.addi %zero, %one : i64
    %m126 = arith.constant -126 : i32
    %three = arith.addi %two, %one : i64
    %four = arith.addi %two, %two : i64
    // NC = T / C (exact; the driver rejects T % C != 0)
    %nc = arith.divsi %t, %c : i64
    %kf = arith.sitofp %kk : i64 to f32
    %ksq = llvm.intr.sqrt(%kf) : (f32) -> f32
    %scale = arith.divf %one_f, %ksq : f32
    %bth = arith.muli %b, %t : i64
    %bthh = arith.muli %bth, %hdim : i64
    %nqk = arith.muli %bthh, %kk : i64
    %nv = arith.muli %bthh, %vv : i64
    %kv = arith.muli %kk, %vv : i64
    %ck = arith.muli %c, %kk : i64
    %cc = arith.muli %c, %c : i64
    %ncm1 = arith.subi %nc, %one : i64
    %nc_kv = arith.muli %nc, %kv : i64
    %hk = arith.muli %hdim, %kk : i64
    %hv = arith.muli %hdim, %vv : i64
    %chk = arith.muli %c, %hk : i64
    %chv = arith.muli %c, %hv : i64
    // output base offsets (f32 elements): dq = out, dk = out+nqk, dv = out+2nqk, dg = out+2nqk+nv
    %dk_base = arith.addi %nqk, %zero : i64
    %dv_base = arith.addi %dk_base, %nqk : i64
    %dg_base = arith.addi %dv_base, %nv : i64
    // scratch buffers (compact single-head layouts)
    %dhout = llvm.alloca %nc_kv x f32 : (i64) -> !llvm.ptr
    %dh = llvm.alloca %kv x f32 : (i64) -> !llvm.ptr
    %gcum = llvm.alloca %ck x f32 : (i64) -> !llvm.ptr
    %egc = llvm.alloca %ck x f32 : (i64) -> !llvm.ptr
    %eigc = llvm.alloca %ck x f32 : (i64) -> !llvm.ptr
    %qg = llvm.alloca %ck x f32 : (i64) -> !llvm.ptr
    %ku = llvm.alloca %ck x f32 : (i64) -> !llvm.ptr
    %dA = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %A = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %dqi = llvm.alloca %ck x f32 : (i64) -> !llvm.ptr
    %dki = llvm.alloca %ck x f32 : (i64) -> !llvm.ptr
    %dkint = llvm.alloca %ck x f32 : (i64) -> !llvm.ptr
    %dhd = llvm.alloca %kv x f32 : (i64) -> !llvm.ptr
    scf.for %bi = %zero to %b step %one : i64 {
        scf.for %hi = %zero to %hdim step %one : i64 {
            %v1 = arith.muli %bi, %t : i64
            %v2 = arith.muli %v1, %hdim : i64
            %v3 = arith.addi %v2, %hi : i64
            %rowk = arith.muli %v3, %kk : i64
            %rowv = arith.muli %v3, %vv : i64
            %v4 = arith.addi %nc, %one : i64
            %v5 = arith.muli %v4, %hdim : i64
            %v6 = arith.muli %bi, %v5 : i64
            %v7 = arith.addi %v6, %hi : i64
            %h_base = arith.muli %v7, %kv : i64
            %ci_hkv = arith.muli %hdim, %kv : i64
            %v8 = arith.muli %bi, %hdim : i64
            %v9 = arith.addi %v8, %hi : i64
            %dht_base = arith.muli %v9, %kv : i64
            // egl[k] = exp(gl[k]) = egc[(C-1)*K + k]
            %v10 = arith.subi %c, %one : i64
            %gl_base = arith.muli %v10, %kk : i64
            // ============================================================ PASS 1: reverse dh scan
            scf.for %zi = %zero to %kv step %one : i64 {
                %v11 = arith.addi %dht_base, %zi : i64
                %v12 = llvm.getelementptr %dht[%v11] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v13 = llvm.load %v12 : !llvm.ptr -> f32
                %v14 = llvm.getelementptr %dh[%zi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %v13, %v14 : f32, !llvm.ptr
            }
            scf.for %tt = %zero to %nc step %one : i64 {
                %v15 = arith.subi %ncm1, %tt : i64
                %v16 = arith.muli %v15, %c : i64
                %v17 = arith.muli %v16, %hk : i64
                %v18 = arith.addi %rowk, %v17 : i64
                %v19 = arith.muli %v16, %hv : i64
                %v20 = arith.addi %rowv, %v19 : i64
                scf.for %i = %zero to %c step %one : i64 {
                    %v21 = arith.muli %i, %kk : i64
                    %v22 = arith.muli %i, %hk : i64
                    scf.for %j = %zero to %kk step %one : i64 {
                        %v23 = arith.addi %v22, %j : i64
                        %v24 = arith.addi %v23, %v18 : i64
                        %v25 = llvm.getelementptr %g[%v24] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v26 = llvm.load %v25 : !llvm.ptr -> f32
                        %v27 = arith.subi %i, %one : i64
                        %v28 = arith.muli %v27, %kk : i64
                        %v29 = arith.cmpi sgt, %i, %zero : i64
                        %prev29 = scf.if %v29 -> (f32) {
                            %v30 = arith.addi %v28, %j : i64
                            %v31 = llvm.getelementptr %gcum[%v30] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v32 = llvm.load %v31 : !llvm.ptr -> f32
                            scf.yield %v32 : f32
                        } else {
                            scf.yield %zero_f : f32
                        }
                        %v33 = arith.addf %v26, %prev29 : f32
                        %v34 = arith.addi %v21, %j : i64
                        %v35 = llvm.getelementptr %gcum[%v34] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v33, %v35 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v36 = arith.muli %i, %kk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v37 = arith.addi %v36, %kj : i64
                        %v38 = llvm.getelementptr %gcum[%v37] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v39 = llvm.load %v38 : !llvm.ptr -> f32
                        %v40 = arith.mulf %v39, %log2e : f32
                        %v41 = arith.addf %v40, %magic : f32
                        %v42 = arith.subf %v41, %magic : f32
                        %v43 = arith.fptosi %v42 : f32 to i32
                        %v44 = arith.mulf %v42, %ln2 : f32
                        %v45 = arith.subf %v39, %v44 : f32
                        %v46 = arith.mulf %v45, %c1_5040 : f32
                        %v47 = arith.addf %v46, %c1_720 : f32
                        %v48 = arith.mulf %v47, %v45 : f32
                        %v49 = arith.addf %v48, %c1_120 : f32
                        %v50 = arith.mulf %v49, %v45 : f32
                        %v51 = arith.addf %v50, %c1_24 : f32
                        %v52 = arith.mulf %v51, %v45 : f32
                        %v53 = arith.addf %v52, %c1_6 : f32
                        %v54 = arith.mulf %v53, %v45 : f32
                        %v55 = arith.addf %v54, %half : f32
                        %v56 = arith.mulf %v55, %v45 : f32
                        %v57 = arith.addf %v56, %one_f : f32
                        %v58 = arith.mulf %v57, %v45 : f32
                        %v59 = arith.addf %v58, %one_f : f32
                        %v60 = arith.cmpi slt, %v43, %m126 : i32
                        %v61 = arith.addi %v43, %c127 : i32
                        %v62 = arith.shli %v61, %c23 : i32
                        %v63 = arith.select %v60, %zero_i, %v62 : i32
                        %v64 = arith.bitcast %v63 : i32 to f32
                        %v65 = arith.mulf %v59, %v64 : f32
                        %v66 = arith.addi %v36, %kj : i64
                        %v67 = llvm.getelementptr %egc[%v66] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v65, %v67 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v68 = arith.muli %i, %kk : i64
                    %v69 = arith.muli %i, %hk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v70 = arith.addi %v69, %kj : i64
                        %v71 = arith.addi %v18, %v70 : i64
                        %v72 = llvm.getelementptr %q[%v71] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v73 = llvm.load %v72 : !llvm.ptr -> f32
                        %v74 = arith.addi %v68, %kj : i64
                        %v75 = llvm.getelementptr %egc[%v74] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v76 = llvm.load %v75 : !llvm.ptr -> f32
                        %v77 = arith.mulf %v73, %v76 : f32
                        %v78 = arith.mulf %v77, %scale : f32
                        %v79 = arith.addi %v68, %kj : i64
                        %v80 = llvm.getelementptr %qg[%v79] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v78, %v80 : f32, !llvm.ptr
                    }
                }
                %v81 = arith.muli %v15, %kv : i64
                scf.for %zi = %zero to %kv step %one : i64 {
                    %v82 = llvm.getelementptr %dh[%zi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %v83 = llvm.load %v82 : !llvm.ptr -> f32
                    %v84 = arith.addi %v81, %zi : i64
                    %v85 = llvm.getelementptr %dhout[%v84] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v83, %v85 : f32, !llvm.ptr
                }
                scf.for %i = %zero to %kk step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %vv step %four : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %j2 = arith.addi %j, %two : i64
                        %j3 = arith.addi %j, %three : i64
                        %acc:8 = scf.for %kk_ = %zero to %c step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f, %a4 = %zero_f, %a5 = %zero_f, %a6 = %zero_f, %a7 = %zero_f) -> (f32, f32, f32, f32, f32, f32, f32, f32) : i64 {
                            %v86 = arith.muli %kk_, %kk : i64
                            %v87 = arith.addi %v86, %i : i64
                            %v88 = llvm.getelementptr %qg[%v87] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v89 = llvm.load %v88 : !llvm.ptr -> f32
                            %v90 = arith.muli %kk_, %kk : i64
                            %v91 = arith.addi %v90, %i1 : i64
                            %v92 = llvm.getelementptr %qg[%v91] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v93 = llvm.load %v92 : !llvm.ptr -> f32
                            %v94 = arith.muli %kk_, %hv : i64
                            %v95 = arith.addi %v94, %j : i64
                            %v96 = arith.addi %v20, %v95 : i64
                            %v97 = llvm.getelementptr %do[%v96] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v98 = llvm.load %v97 : !llvm.ptr -> f32
                            %v99 = arith.muli %kk_, %hv : i64
                            %v100 = arith.addi %v99, %j1 : i64
                            %v101 = arith.addi %v20, %v100 : i64
                            %v102 = llvm.getelementptr %do[%v101] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v103 = llvm.load %v102 : !llvm.ptr -> f32
                            %v104 = arith.muli %kk_, %hv : i64
                            %v105 = arith.addi %v104, %j2 : i64
                            %v106 = arith.addi %v20, %v105 : i64
                            %v107 = llvm.getelementptr %do[%v106] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v108 = llvm.load %v107 : !llvm.ptr -> f32
                            %v109 = arith.muli %kk_, %hv : i64
                            %v110 = arith.addi %v109, %j3 : i64
                            %v111 = arith.addi %v20, %v110 : i64
                            %v112 = llvm.getelementptr %do[%v111] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v113 = llvm.load %v112 : !llvm.ptr -> f32
                            %v114 = llvm.intr.fma(%v89, %v98, %a0) : (f32, f32, f32) -> f32
                            %v115 = llvm.intr.fma(%v89, %v103, %a1) : (f32, f32, f32) -> f32
                            %v116 = llvm.intr.fma(%v89, %v108, %a2) : (f32, f32, f32) -> f32
                            %v117 = llvm.intr.fma(%v89, %v113, %a3) : (f32, f32, f32) -> f32
                            %v118 = llvm.intr.fma(%v93, %v98, %a4) : (f32, f32, f32) -> f32
                            %v119 = llvm.intr.fma(%v93, %v103, %a5) : (f32, f32, f32) -> f32
                            %v120 = llvm.intr.fma(%v93, %v108, %a6) : (f32, f32, f32) -> f32
                            %v121 = llvm.intr.fma(%v93, %v113, %a7) : (f32, f32, f32) -> f32
                            scf.yield %v114, %v115, %v116, %v117, %v118, %v119, %v120, %v121 : f32, f32, f32, f32, f32, f32, f32, f32
                        }
                        %v122 = arith.addi %gl_base, %i : i64
                        %v123 = llvm.getelementptr %egc[%v122] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v124 = llvm.load %v123 : !llvm.ptr -> f32
                        %v125 = arith.muli %i, %vv : i64
                        %v126 = arith.addi %v125, %j : i64
                        %v127 = llvm.getelementptr %dh[%v126] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v128 = llvm.load %v127 : !llvm.ptr -> f32
                        %v129 = arith.mulf %v124, %v128 : f32
                        %v130 = arith.addf %acc#0, %v129 : f32
                        %v131 = arith.muli %i, %vv : i64
                        %v132 = arith.addi %v131, %j : i64
                        %v133 = llvm.getelementptr %dh[%v132] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v130, %v133 : f32, !llvm.ptr
                        %v134 = arith.addi %gl_base, %i : i64
                        %v135 = llvm.getelementptr %egc[%v134] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v136 = llvm.load %v135 : !llvm.ptr -> f32
                        %v137 = arith.muli %i, %vv : i64
                        %v138 = arith.addi %v137, %j1 : i64
                        %v139 = llvm.getelementptr %dh[%v138] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v140 = llvm.load %v139 : !llvm.ptr -> f32
                        %v141 = arith.mulf %v136, %v140 : f32
                        %v142 = arith.addf %acc#1, %v141 : f32
                        %v143 = arith.muli %i, %vv : i64
                        %v144 = arith.addi %v143, %j1 : i64
                        %v145 = llvm.getelementptr %dh[%v144] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v142, %v145 : f32, !llvm.ptr
                        %v146 = arith.addi %gl_base, %i : i64
                        %v147 = llvm.getelementptr %egc[%v146] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v148 = llvm.load %v147 : !llvm.ptr -> f32
                        %v149 = arith.muli %i, %vv : i64
                        %v150 = arith.addi %v149, %j2 : i64
                        %v151 = llvm.getelementptr %dh[%v150] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v152 = llvm.load %v151 : !llvm.ptr -> f32
                        %v153 = arith.mulf %v148, %v152 : f32
                        %v154 = arith.addf %acc#2, %v153 : f32
                        %v155 = arith.muli %i, %vv : i64
                        %v156 = arith.addi %v155, %j2 : i64
                        %v157 = llvm.getelementptr %dh[%v156] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v154, %v157 : f32, !llvm.ptr
                        %v158 = arith.addi %gl_base, %i : i64
                        %v159 = llvm.getelementptr %egc[%v158] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v160 = llvm.load %v159 : !llvm.ptr -> f32
                        %v161 = arith.muli %i, %vv : i64
                        %v162 = arith.addi %v161, %j3 : i64
                        %v163 = llvm.getelementptr %dh[%v162] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v164 = llvm.load %v163 : !llvm.ptr -> f32
                        %v165 = arith.mulf %v160, %v164 : f32
                        %v166 = arith.addf %acc#3, %v165 : f32
                        %v167 = arith.muli %i, %vv : i64
                        %v168 = arith.addi %v167, %j3 : i64
                        %v169 = llvm.getelementptr %dh[%v168] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v166, %v169 : f32, !llvm.ptr
                        %v170 = arith.addi %gl_base, %i1 : i64
                        %v171 = llvm.getelementptr %egc[%v170] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v172 = llvm.load %v171 : !llvm.ptr -> f32
                        %v173 = arith.muli %i1, %vv : i64
                        %v174 = arith.addi %v173, %j : i64
                        %v175 = llvm.getelementptr %dh[%v174] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v176 = llvm.load %v175 : !llvm.ptr -> f32
                        %v177 = arith.mulf %v172, %v176 : f32
                        %v178 = arith.addf %acc#4, %v177 : f32
                        %v179 = arith.muli %i1, %vv : i64
                        %v180 = arith.addi %v179, %j : i64
                        %v181 = llvm.getelementptr %dh[%v180] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v178, %v181 : f32, !llvm.ptr
                        %v182 = arith.addi %gl_base, %i1 : i64
                        %v183 = llvm.getelementptr %egc[%v182] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v184 = llvm.load %v183 : !llvm.ptr -> f32
                        %v185 = arith.muli %i1, %vv : i64
                        %v186 = arith.addi %v185, %j1 : i64
                        %v187 = llvm.getelementptr %dh[%v186] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v188 = llvm.load %v187 : !llvm.ptr -> f32
                        %v189 = arith.mulf %v184, %v188 : f32
                        %v190 = arith.addf %acc#5, %v189 : f32
                        %v191 = arith.muli %i1, %vv : i64
                        %v192 = arith.addi %v191, %j1 : i64
                        %v193 = llvm.getelementptr %dh[%v192] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v190, %v193 : f32, !llvm.ptr
                        %v194 = arith.addi %gl_base, %i1 : i64
                        %v195 = llvm.getelementptr %egc[%v194] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v196 = llvm.load %v195 : !llvm.ptr -> f32
                        %v197 = arith.muli %i1, %vv : i64
                        %v198 = arith.addi %v197, %j2 : i64
                        %v199 = llvm.getelementptr %dh[%v198] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v200 = llvm.load %v199 : !llvm.ptr -> f32
                        %v201 = arith.mulf %v196, %v200 : f32
                        %v202 = arith.addf %acc#6, %v201 : f32
                        %v203 = arith.muli %i1, %vv : i64
                        %v204 = arith.addi %v203, %j2 : i64
                        %v205 = llvm.getelementptr %dh[%v204] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v202, %v205 : f32, !llvm.ptr
                        %v206 = arith.addi %gl_base, %i1 : i64
                        %v207 = llvm.getelementptr %egc[%v206] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v208 = llvm.load %v207 : !llvm.ptr -> f32
                        %v209 = arith.muli %i1, %vv : i64
                        %v210 = arith.addi %v209, %j3 : i64
                        %v211 = llvm.getelementptr %dh[%v210] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v212 = llvm.load %v211 : !llvm.ptr -> f32
                        %v213 = arith.mulf %v208, %v212 : f32
                        %v214 = arith.addf %acc#7, %v213 : f32
                        %v215 = arith.muli %i1, %vv : i64
                        %v216 = arith.addi %v215, %j3 : i64
                        %v217 = llvm.getelementptr %dh[%v216] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v214, %v217 : f32, !llvm.ptr
                    }
                }
            }
            // ============================================================ PASS 2
            scf.for %ci = %zero to %nc step %one : i64 {
                %v218 = arith.muli %ci, %chk : i64
                %v219 = arith.addi %rowk, %v218 : i64
                %v220 = arith.muli %ci, %chv : i64
                %v221 = arith.addi %rowv, %v220 : i64
                %v222 = arith.muli %ci, %ci_hkv : i64
                %hc_base = arith.addi %h_base, %v222 : i64
                %dhc_base = arith.muli %ci, %kv : i64
                scf.for %i = %zero to %c step %one : i64 {
                    %v223 = arith.muli %i, %kk : i64
                    %v224 = arith.muli %i, %hk : i64
                    scf.for %j = %zero to %kk step %one : i64 {
                        %v225 = arith.addi %v224, %j : i64
                        %v226 = arith.addi %v225, %v219 : i64
                        %v227 = llvm.getelementptr %g[%v226] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v228 = llvm.load %v227 : !llvm.ptr -> f32
                        %v229 = arith.subi %i, %one : i64
                        %v230 = arith.muli %v229, %kk : i64
                        %v231 = arith.cmpi sgt, %i, %zero : i64
                        %prev231 = scf.if %v231 -> (f32) {
                            %v232 = arith.addi %v230, %j : i64
                            %v233 = llvm.getelementptr %gcum[%v232] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v234 = llvm.load %v233 : !llvm.ptr -> f32
                            scf.yield %v234 : f32
                        } else {
                            scf.yield %zero_f : f32
                        }
                        %v235 = arith.addf %v228, %prev231 : f32
                        %v236 = arith.addi %v223, %j : i64
                        %v237 = llvm.getelementptr %gcum[%v236] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v235, %v237 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v238 = arith.muli %i, %kk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v239 = arith.addi %v238, %kj : i64
                        %v240 = llvm.getelementptr %gcum[%v239] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v241 = llvm.load %v240 : !llvm.ptr -> f32
                        %v242 = arith.mulf %v241, %log2e : f32
                        %v243 = arith.addf %v242, %magic : f32
                        %v244 = arith.subf %v243, %magic : f32
                        %v245 = arith.fptosi %v244 : f32 to i32
                        %v246 = arith.mulf %v244, %ln2 : f32
                        %v247 = arith.subf %v241, %v246 : f32
                        %v248 = arith.mulf %v247, %c1_5040 : f32
                        %v249 = arith.addf %v248, %c1_720 : f32
                        %v250 = arith.mulf %v249, %v247 : f32
                        %v251 = arith.addf %v250, %c1_120 : f32
                        %v252 = arith.mulf %v251, %v247 : f32
                        %v253 = arith.addf %v252, %c1_24 : f32
                        %v254 = arith.mulf %v253, %v247 : f32
                        %v255 = arith.addf %v254, %c1_6 : f32
                        %v256 = arith.mulf %v255, %v247 : f32
                        %v257 = arith.addf %v256, %half : f32
                        %v258 = arith.mulf %v257, %v247 : f32
                        %v259 = arith.addf %v258, %one_f : f32
                        %v260 = arith.mulf %v259, %v247 : f32
                        %v261 = arith.addf %v260, %one_f : f32
                        %v262 = arith.cmpi slt, %v245, %m126 : i32
                        %v263 = arith.addi %v245, %c127 : i32
                        %v264 = arith.shli %v263, %c23 : i32
                        %v265 = arith.select %v262, %zero_i, %v264 : i32
                        %v266 = arith.bitcast %v265 : i32 to f32
                        %v267 = arith.mulf %v261, %v266 : f32
                        %v268 = arith.addi %v238, %kj : i64
                        %v269 = llvm.getelementptr %egc[%v268] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v267, %v269 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v270 = arith.muli %i, %kk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v271 = arith.addi %v270, %kj : i64
                        %v272 = llvm.getelementptr %gcum[%v271] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v273 = llvm.load %v272 : !llvm.ptr -> f32
                        %v274 = arith.constant -1.0 : f32
                        %v275 = arith.mulf %v273, %v274 : f32
                        %v276 = arith.mulf %v275, %log2e : f32
                        %v277 = arith.addf %v276, %magic : f32
                        %v278 = arith.subf %v277, %magic : f32
                        %v279 = arith.fptosi %v278 : f32 to i32
                        %v280 = arith.mulf %v278, %ln2 : f32
                        %v281 = arith.subf %v275, %v280 : f32
                        %v282 = arith.mulf %v281, %c1_5040 : f32
                        %v283 = arith.addf %v282, %c1_720 : f32
                        %v284 = arith.mulf %v283, %v281 : f32
                        %v285 = arith.addf %v284, %c1_120 : f32
                        %v286 = arith.mulf %v285, %v281 : f32
                        %v287 = arith.addf %v286, %c1_24 : f32
                        %v288 = arith.mulf %v287, %v281 : f32
                        %v289 = arith.addf %v288, %c1_6 : f32
                        %v290 = arith.mulf %v289, %v281 : f32
                        %v291 = arith.addf %v290, %half : f32
                        %v292 = arith.mulf %v291, %v281 : f32
                        %v293 = arith.addf %v292, %one_f : f32
                        %v294 = arith.mulf %v293, %v281 : f32
                        %v295 = arith.addf %v294, %one_f : f32
                        %v296 = arith.cmpi slt, %v279, %m126 : i32
                        %v297 = arith.addi %v279, %c127 : i32
                        %v298 = arith.shli %v297, %c23 : i32
                        %v299 = arith.select %v296, %zero_i, %v298 : i32
                        %v300 = arith.bitcast %v299 : i32 to f32
                        %v301 = arith.mulf %v295, %v300 : f32
                        %v302 = arith.addi %v270, %kj : i64
                        %v303 = llvm.getelementptr %eigc[%v302] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v301, %v303 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v304 = arith.muli %i, %kk : i64
                    %v305 = arith.muli %i, %hk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v306 = arith.addi %v305, %kj : i64
                        %v307 = arith.addi %v219, %v306 : i64
                        %v308 = llvm.getelementptr %q[%v307] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v309 = llvm.load %v308 : !llvm.ptr -> f32
                        %v310 = arith.addi %v304, %kj : i64
                        %v311 = llvm.getelementptr %egc[%v310] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v312 = llvm.load %v311 : !llvm.ptr -> f32
                        %v313 = arith.mulf %v309, %v312 : f32
                        %v314 = arith.addi %v304, %kj : i64
                        %v315 = llvm.getelementptr %qg[%v314] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v313, %v315 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v316 = arith.muli %i, %kk : i64
                    %v317 = arith.muli %i, %hk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v318 = arith.addi %v317, %kj : i64
                        %v319 = arith.addi %v219, %v318 : i64
                        %v320 = llvm.getelementptr %k[%v319] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v321 = llvm.load %v320 : !llvm.ptr -> f32
                        %v322 = arith.addi %v316, %kj : i64
                        %v323 = llvm.getelementptr %eigc[%v322] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v324 = llvm.load %v323 : !llvm.ptr -> f32
                        %v325 = arith.mulf %v321, %v324 : f32
                        %v326 = arith.addi %v316, %kj : i64
                        %v327 = llvm.getelementptr %ku[%v326] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v325, %v327 : f32, !llvm.ptr
                    }
                }
                // dA = tril(scale * do . v^T)  (2x2 blocks, j<=i; (i,i+1) stored 0)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %i step %two : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %acc:4 = scf.for %kk_ = %zero to %vv step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f) -> (f32, f32, f32, f32) : i64 {
                            %v328 = arith.muli %i, %hv : i64
                            %v329 = arith.addi %v328, %kk_ : i64
                            %v330 = arith.addi %v221, %v329 : i64
                            %v331 = llvm.getelementptr %do[%v330] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v332 = llvm.load %v331 : !llvm.ptr -> f32
                            %v333 = arith.muli %i1, %hv : i64
                            %v334 = arith.addi %v333, %kk_ : i64
                            %v335 = arith.addi %v221, %v334 : i64
                            %v336 = llvm.getelementptr %do[%v335] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v337 = llvm.load %v336 : !llvm.ptr -> f32
                            %v338 = arith.muli %j, %hv : i64
                            %v339 = arith.addi %v338, %kk_ : i64
                            %v340 = arith.addi %v221, %v339 : i64
                            %v341 = llvm.getelementptr %v[%v340] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v342 = llvm.load %v341 : !llvm.ptr -> f32
                            %v343 = arith.muli %j1, %hv : i64
                            %v344 = arith.addi %v343, %kk_ : i64
                            %v345 = arith.addi %v221, %v344 : i64
                            %v346 = llvm.getelementptr %v[%v345] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v347 = llvm.load %v346 : !llvm.ptr -> f32
                            %v348 = llvm.intr.fma(%v332, %v342, %a0) : (f32, f32, f32) -> f32
                            %v349 = llvm.intr.fma(%v332, %v347, %a1) : (f32, f32, f32) -> f32
                            %v350 = llvm.intr.fma(%v337, %v342, %a2) : (f32, f32, f32) -> f32
                            %v351 = llvm.intr.fma(%v337, %v347, %a3) : (f32, f32, f32) -> f32
                            scf.yield %v348, %v349, %v350, %v351 : f32, f32, f32, f32
                        }
                        %v352 = arith.mulf %acc#0, %scale : f32
                        %v353 = arith.muli %i, %c : i64
                        %v354 = arith.addi %v353, %j : i64
                        %v355 = llvm.getelementptr %dA[%v354] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v352, %v355 : f32, !llvm.ptr
                        %v356 = arith.mulf %acc#1, %scale : f32
                        %v357 = arith.muli %i, %c : i64
                        %v358 = arith.addi %v357, %j1 : i64
                        %v359 = llvm.getelementptr %dA[%v358] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v356, %v359 : f32, !llvm.ptr
                        %v360 = arith.mulf %acc#2, %scale : f32
                        %v361 = arith.muli %i1, %c : i64
                        %v362 = arith.addi %v361, %j : i64
                        %v363 = llvm.getelementptr %dA[%v362] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v360, %v363 : f32, !llvm.ptr
                        %v364 = arith.mulf %acc#3, %scale : f32
                        %v365 = arith.muli %i1, %c : i64
                        %v366 = arith.addi %v365, %j1 : i64
                        %v367 = llvm.getelementptr %dA[%v366] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v364, %v367 : f32, !llvm.ptr
                    }
                    %accd:3 = scf.for %kk_ = %zero to %vv step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f) -> (f32, f32, f32) : i64 {
                        %v368 = arith.muli %i, %hv : i64
                        %v369 = arith.addi %v368, %kk_ : i64
                        %v370 = arith.addi %v221, %v369 : i64
                        %v371 = llvm.getelementptr %do[%v370] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v372 = llvm.load %v371 : !llvm.ptr -> f32
                        %v373 = arith.muli %i1, %hv : i64
                        %v374 = arith.addi %v373, %kk_ : i64
                        %v375 = arith.addi %v221, %v374 : i64
                        %v376 = llvm.getelementptr %do[%v375] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v377 = llvm.load %v376 : !llvm.ptr -> f32
                        %v378 = arith.muli %i, %hv : i64
                        %v379 = arith.addi %v378, %kk_ : i64
                        %v380 = arith.addi %v221, %v379 : i64
                        %v381 = llvm.getelementptr %v[%v380] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v382 = llvm.load %v381 : !llvm.ptr -> f32
                        %v383 = arith.muli %i1, %hv : i64
                        %v384 = arith.addi %v383, %kk_ : i64
                        %v385 = arith.addi %v221, %v384 : i64
                        %v386 = llvm.getelementptr %v[%v385] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v387 = llvm.load %v386 : !llvm.ptr -> f32
                        %v388 = llvm.intr.fma(%v372, %v382, %a0) : (f32, f32, f32) -> f32
                        %v389 = llvm.intr.fma(%v377, %v382, %a1) : (f32, f32, f32) -> f32
                        %v390 = llvm.intr.fma(%v377, %v387, %a2) : (f32, f32, f32) -> f32
                        scf.yield %v388, %v389, %v390 : f32, f32, f32
                    }
                    %v391 = arith.muli %i, %c : i64
                    %v392 = arith.mulf %accd#0, %scale : f32
                    %v393 = arith.addi %v391, %i : i64
                    %v394 = llvm.getelementptr %dA[%v393] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v392, %v394 : f32, !llvm.ptr
                    %v395 = arith.mulf %accd#1, %scale : f32
                    %v396 = arith.addi %v391, %c : i64
                    %v397 = arith.addi %v396, %i : i64
                    %v398 = llvm.getelementptr %dA[%v397] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v395, %v398 : f32, !llvm.ptr
                    %v399 = arith.mulf %accd#2, %scale : f32
                    %v400 = arith.addi %v391, %c : i64
                    %v401 = arith.addi %v400, %i1 : i64
                    %v402 = llvm.getelementptr %dA[%v401] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v399, %v402 : f32, !llvm.ptr
                    %v403 = arith.addi %v391, %i1 : i64
                    %v404 = llvm.getelementptr %dA[%v403] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %zero_f, %v404 : f32, !llvm.ptr
                }
                // A = tril(scale * qg . ku^T)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %i step %two : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %acc:4 = scf.for %kk_ = %zero to %kk step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f) -> (f32, f32, f32, f32) : i64 {
                            %v405 = arith.muli %i, %kk : i64
                            %v406 = arith.addi %v405, %kk_ : i64
                            %v407 = llvm.getelementptr %qg[%v406] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v408 = llvm.load %v407 : !llvm.ptr -> f32
                            %v409 = arith.muli %i1, %kk : i64
                            %v410 = arith.addi %v409, %kk_ : i64
                            %v411 = llvm.getelementptr %qg[%v410] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v412 = llvm.load %v411 : !llvm.ptr -> f32
                            %v413 = arith.muli %j, %kk : i64
                            %v414 = arith.addi %v413, %kk_ : i64
                            %v415 = llvm.getelementptr %ku[%v414] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v416 = llvm.load %v415 : !llvm.ptr -> f32
                            %v417 = arith.muli %j1, %kk : i64
                            %v418 = arith.addi %v417, %kk_ : i64
                            %v419 = llvm.getelementptr %ku[%v418] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v420 = llvm.load %v419 : !llvm.ptr -> f32
                            %v421 = llvm.intr.fma(%v408, %v416, %a0) : (f32, f32, f32) -> f32
                            %v422 = llvm.intr.fma(%v408, %v420, %a1) : (f32, f32, f32) -> f32
                            %v423 = llvm.intr.fma(%v412, %v416, %a2) : (f32, f32, f32) -> f32
                            %v424 = llvm.intr.fma(%v412, %v420, %a3) : (f32, f32, f32) -> f32
                            scf.yield %v421, %v422, %v423, %v424 : f32, f32, f32, f32
                        }
                        %v425 = arith.mulf %acc#0, %scale : f32
                        %v426 = arith.muli %i, %c : i64
                        %v427 = arith.addi %v426, %j : i64
                        %v428 = llvm.getelementptr %A[%v427] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v425, %v428 : f32, !llvm.ptr
                        %v429 = arith.mulf %acc#1, %scale : f32
                        %v430 = arith.muli %i, %c : i64
                        %v431 = arith.addi %v430, %j1 : i64
                        %v432 = llvm.getelementptr %A[%v431] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v429, %v432 : f32, !llvm.ptr
                        %v433 = arith.mulf %acc#2, %scale : f32
                        %v434 = arith.muli %i1, %c : i64
                        %v435 = arith.addi %v434, %j : i64
                        %v436 = llvm.getelementptr %A[%v435] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v433, %v436 : f32, !llvm.ptr
                        %v437 = arith.mulf %acc#3, %scale : f32
                        %v438 = arith.muli %i1, %c : i64
                        %v439 = arith.addi %v438, %j1 : i64
                        %v440 = llvm.getelementptr %A[%v439] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v437, %v440 : f32, !llvm.ptr
                    }
                    %accd:3 = scf.for %kk_ = %zero to %kk step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f) -> (f32, f32, f32) : i64 {
                        %v441 = arith.muli %i, %kk : i64
                        %v442 = arith.addi %v441, %kk_ : i64
                        %v443 = llvm.getelementptr %qg[%v442] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v444 = llvm.load %v443 : !llvm.ptr -> f32
                        %v445 = arith.muli %i1, %kk : i64
                        %v446 = arith.addi %v445, %kk_ : i64
                        %v447 = llvm.getelementptr %qg[%v446] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v448 = llvm.load %v447 : !llvm.ptr -> f32
                        %v449 = arith.muli %i, %kk : i64
                        %v450 = arith.addi %v449, %kk_ : i64
                        %v451 = llvm.getelementptr %ku[%v450] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v452 = llvm.load %v451 : !llvm.ptr -> f32
                        %v453 = arith.muli %i1, %kk : i64
                        %v454 = arith.addi %v453, %kk_ : i64
                        %v455 = llvm.getelementptr %ku[%v454] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v456 = llvm.load %v455 : !llvm.ptr -> f32
                        %v457 = llvm.intr.fma(%v444, %v452, %a0) : (f32, f32, f32) -> f32
                        %v458 = llvm.intr.fma(%v448, %v452, %a1) : (f32, f32, f32) -> f32
                        %v459 = llvm.intr.fma(%v448, %v456, %a2) : (f32, f32, f32) -> f32
                        scf.yield %v457, %v458, %v459 : f32, f32, f32
                    }
                    %v460 = arith.muli %i, %c : i64
                    %v461 = arith.mulf %accd#0, %scale : f32
                    %v462 = arith.addi %v460, %i : i64
                    %v463 = llvm.getelementptr %A[%v462] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v461, %v463 : f32, !llvm.ptr
                    %v464 = arith.mulf %accd#1, %scale : f32
                    %v465 = arith.addi %v460, %c : i64
                    %v466 = arith.addi %v465, %i : i64
                    %v467 = llvm.getelementptr %A[%v466] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v464, %v467 : f32, !llvm.ptr
                    %v468 = arith.mulf %accd#2, %scale : f32
                    %v469 = arith.addi %v460, %c : i64
                    %v470 = arith.addi %v469, %i1 : i64
                    %v471 = llvm.getelementptr %A[%v470] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v468, %v471 : f32, !llvm.ptr
                    %v472 = arith.addi %v460, %i1 : i64
                    %v473 = llvm.getelementptr %A[%v472] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %zero_f, %v473 : f32, !llvm.ptr
                }
                scf.for %kj = %zero to %kk step %one : i64 {
                    %v474 = arith.addi %gl_base, %kj : i64
                    %v475 = llvm.getelementptr %egc[%v474] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %v476 = llvm.load %v475 : !llvm.ptr -> f32
                    scf.for %vj = %zero to %vv step %one : i64 {
                        %v477 = arith.muli %kj, %vv : i64
                        %v478 = arith.addi %v477, %vj : i64
                        %v479 = arith.addi %dhc_base, %v478 : i64
                        %v480 = llvm.getelementptr %dhout[%v479] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v481 = llvm.load %v480 : !llvm.ptr -> f32
                        %v482 = arith.mulf %v476, %v481 : f32
                        %v483 = llvm.getelementptr %dhd[%v478] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v482, %v483 : f32, !llvm.ptr
                    }
                }
                // dkint = eigc * (v . dhd^T)  2x2
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %kk step %four : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %j2 = arith.addi %j, %two : i64
                        %j3 = arith.addi %j, %three : i64
                        %acc:8 = scf.for %kk_ = %zero to %vv step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f, %a4 = %zero_f, %a5 = %zero_f, %a6 = %zero_f, %a7 = %zero_f) -> (f32, f32, f32, f32, f32, f32, f32, f32) : i64 {
                            %v484 = arith.muli %i, %hv : i64
                            %v485 = arith.addi %v484, %kk_ : i64
                            %v486 = arith.addi %v221, %v485 : i64
                            %v487 = llvm.getelementptr %v[%v486] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v488 = llvm.load %v487 : !llvm.ptr -> f32
                            %v489 = arith.muli %i1, %hv : i64
                            %v490 = arith.addi %v489, %kk_ : i64
                            %v491 = arith.addi %v221, %v490 : i64
                            %v492 = llvm.getelementptr %v[%v491] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v493 = llvm.load %v492 : !llvm.ptr -> f32
                            %v494 = arith.muli %j, %vv : i64
                            %v495 = arith.addi %v494, %kk_ : i64
                            %v496 = llvm.getelementptr %dhd[%v495] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v497 = llvm.load %v496 : !llvm.ptr -> f32
                            %v498 = arith.muli %j1, %vv : i64
                            %v499 = arith.addi %v498, %kk_ : i64
                            %v500 = llvm.getelementptr %dhd[%v499] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v501 = llvm.load %v500 : !llvm.ptr -> f32
                            %v502 = arith.muli %j2, %vv : i64
                            %v503 = arith.addi %v502, %kk_ : i64
                            %v504 = llvm.getelementptr %dhd[%v503] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v505 = llvm.load %v504 : !llvm.ptr -> f32
                            %v506 = arith.muli %j3, %vv : i64
                            %v507 = arith.addi %v506, %kk_ : i64
                            %v508 = llvm.getelementptr %dhd[%v507] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v509 = llvm.load %v508 : !llvm.ptr -> f32
                            %v510 = llvm.intr.fma(%v488, %v497, %a0) : (f32, f32, f32) -> f32
                            %v511 = llvm.intr.fma(%v488, %v501, %a1) : (f32, f32, f32) -> f32
                            %v512 = llvm.intr.fma(%v488, %v505, %a2) : (f32, f32, f32) -> f32
                            %v513 = llvm.intr.fma(%v488, %v509, %a3) : (f32, f32, f32) -> f32
                            %v514 = llvm.intr.fma(%v493, %v497, %a4) : (f32, f32, f32) -> f32
                            %v515 = llvm.intr.fma(%v493, %v501, %a5) : (f32, f32, f32) -> f32
                            %v516 = llvm.intr.fma(%v493, %v505, %a6) : (f32, f32, f32) -> f32
                            %v517 = llvm.intr.fma(%v493, %v509, %a7) : (f32, f32, f32) -> f32
                            scf.yield %v510, %v511, %v512, %v513, %v514, %v515, %v516, %v517 : f32, f32, f32, f32, f32, f32, f32, f32
                        }
                        %v518 = arith.muli %i, %kk : i64
                        %v519 = arith.addi %v518, %j : i64
                        %v520 = llvm.getelementptr %eigc[%v519] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v521 = llvm.load %v520 : !llvm.ptr -> f32
                        %v522 = arith.mulf %acc#0, %v521 : f32
                        %v523 = arith.muli %i, %kk : i64
                        %v524 = arith.addi %v523, %j : i64
                        %v525 = llvm.getelementptr %dkint[%v524] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v522, %v525 : f32, !llvm.ptr
                        %v526 = arith.muli %i, %kk : i64
                        %v527 = arith.addi %v526, %j1 : i64
                        %v528 = llvm.getelementptr %eigc[%v527] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v529 = llvm.load %v528 : !llvm.ptr -> f32
                        %v530 = arith.mulf %acc#1, %v529 : f32
                        %v531 = arith.muli %i, %kk : i64
                        %v532 = arith.addi %v531, %j1 : i64
                        %v533 = llvm.getelementptr %dkint[%v532] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v530, %v533 : f32, !llvm.ptr
                        %v534 = arith.muli %i, %kk : i64
                        %v535 = arith.addi %v534, %j2 : i64
                        %v536 = llvm.getelementptr %eigc[%v535] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v537 = llvm.load %v536 : !llvm.ptr -> f32
                        %v538 = arith.mulf %acc#2, %v537 : f32
                        %v539 = arith.muli %i, %kk : i64
                        %v540 = arith.addi %v539, %j2 : i64
                        %v541 = llvm.getelementptr %dkint[%v540] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v538, %v541 : f32, !llvm.ptr
                        %v542 = arith.muli %i, %kk : i64
                        %v543 = arith.addi %v542, %j3 : i64
                        %v544 = llvm.getelementptr %eigc[%v543] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v545 = llvm.load %v544 : !llvm.ptr -> f32
                        %v546 = arith.mulf %acc#3, %v545 : f32
                        %v547 = arith.muli %i, %kk : i64
                        %v548 = arith.addi %v547, %j3 : i64
                        %v549 = llvm.getelementptr %dkint[%v548] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v546, %v549 : f32, !llvm.ptr
                        %v550 = arith.muli %i1, %kk : i64
                        %v551 = arith.addi %v550, %j : i64
                        %v552 = llvm.getelementptr %eigc[%v551] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v553 = llvm.load %v552 : !llvm.ptr -> f32
                        %v554 = arith.mulf %acc#4, %v553 : f32
                        %v555 = arith.muli %i1, %kk : i64
                        %v556 = arith.addi %v555, %j : i64
                        %v557 = llvm.getelementptr %dkint[%v556] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v554, %v557 : f32, !llvm.ptr
                        %v558 = arith.muli %i1, %kk : i64
                        %v559 = arith.addi %v558, %j1 : i64
                        %v560 = llvm.getelementptr %eigc[%v559] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v561 = llvm.load %v560 : !llvm.ptr -> f32
                        %v562 = arith.mulf %acc#5, %v561 : f32
                        %v563 = arith.muli %i1, %kk : i64
                        %v564 = arith.addi %v563, %j1 : i64
                        %v565 = llvm.getelementptr %dkint[%v564] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v562, %v565 : f32, !llvm.ptr
                        %v566 = arith.muli %i1, %kk : i64
                        %v567 = arith.addi %v566, %j2 : i64
                        %v568 = llvm.getelementptr %eigc[%v567] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v569 = llvm.load %v568 : !llvm.ptr -> f32
                        %v570 = arith.mulf %acc#6, %v569 : f32
                        %v571 = arith.muli %i1, %kk : i64
                        %v572 = arith.addi %v571, %j2 : i64
                        %v573 = llvm.getelementptr %dkint[%v572] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v570, %v573 : f32, !llvm.ptr
                        %v574 = arith.muli %i1, %kk : i64
                        %v575 = arith.addi %v574, %j3 : i64
                        %v576 = llvm.getelementptr %eigc[%v575] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v577 = llvm.load %v576 : !llvm.ptr -> f32
                        %v578 = arith.mulf %acc#7, %v577 : f32
                        %v579 = arith.muli %i1, %kk : i64
                        %v580 = arith.addi %v579, %j3 : i64
                        %v581 = llvm.getelementptr %dkint[%v580] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v578, %v581 : f32, !llvm.ptr
                    }
                }
                // dq_inter = scale*egc*(do.h^T)  2x2
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %kk step %four : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %j2 = arith.addi %j, %two : i64
                        %j3 = arith.addi %j, %three : i64
                        %acc:8 = scf.for %kk_ = %zero to %vv step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f, %a4 = %zero_f, %a5 = %zero_f, %a6 = %zero_f, %a7 = %zero_f) -> (f32, f32, f32, f32, f32, f32, f32, f32) : i64 {
                            %v582 = arith.muli %i, %hv : i64
                            %v583 = arith.addi %v582, %kk_ : i64
                            %v584 = arith.addi %v221, %v583 : i64
                            %v585 = llvm.getelementptr %do[%v584] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v586 = llvm.load %v585 : !llvm.ptr -> f32
                            %v587 = arith.muli %i1, %hv : i64
                            %v588 = arith.addi %v587, %kk_ : i64
                            %v589 = arith.addi %v221, %v588 : i64
                            %v590 = llvm.getelementptr %do[%v589] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v591 = llvm.load %v590 : !llvm.ptr -> f32
                            %v592 = arith.muli %j, %vv : i64
                            %v593 = arith.addi %v592, %kk_ : i64
                            %v594 = arith.addi %hc_base, %v593 : i64
                            %v595 = llvm.getelementptr %h[%v594] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v596 = llvm.load %v595 : !llvm.ptr -> f32
                            %v597 = arith.muli %j1, %vv : i64
                            %v598 = arith.addi %v597, %kk_ : i64
                            %v599 = arith.addi %hc_base, %v598 : i64
                            %v600 = llvm.getelementptr %h[%v599] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v601 = llvm.load %v600 : !llvm.ptr -> f32
                            %v602 = arith.muli %j2, %vv : i64
                            %v603 = arith.addi %v602, %kk_ : i64
                            %v604 = arith.addi %hc_base, %v603 : i64
                            %v605 = llvm.getelementptr %h[%v604] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v606 = llvm.load %v605 : !llvm.ptr -> f32
                            %v607 = arith.muli %j3, %vv : i64
                            %v608 = arith.addi %v607, %kk_ : i64
                            %v609 = arith.addi %hc_base, %v608 : i64
                            %v610 = llvm.getelementptr %h[%v609] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v611 = llvm.load %v610 : !llvm.ptr -> f32
                            %v612 = llvm.intr.fma(%v586, %v596, %a0) : (f32, f32, f32) -> f32
                            %v613 = llvm.intr.fma(%v586, %v601, %a1) : (f32, f32, f32) -> f32
                            %v614 = llvm.intr.fma(%v586, %v606, %a2) : (f32, f32, f32) -> f32
                            %v615 = llvm.intr.fma(%v586, %v611, %a3) : (f32, f32, f32) -> f32
                            %v616 = llvm.intr.fma(%v591, %v596, %a4) : (f32, f32, f32) -> f32
                            %v617 = llvm.intr.fma(%v591, %v601, %a5) : (f32, f32, f32) -> f32
                            %v618 = llvm.intr.fma(%v591, %v606, %a6) : (f32, f32, f32) -> f32
                            %v619 = llvm.intr.fma(%v591, %v611, %a7) : (f32, f32, f32) -> f32
                            scf.yield %v612, %v613, %v614, %v615, %v616, %v617, %v618, %v619 : f32, f32, f32, f32, f32, f32, f32, f32
                        }
                        %v620 = arith.mulf %acc#0, %scale : f32
                        %v621 = arith.muli %i, %kk : i64
                        %v622 = arith.addi %v621, %j : i64
                        %v623 = llvm.getelementptr %egc[%v622] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v624 = llvm.load %v623 : !llvm.ptr -> f32
                        %v625 = arith.mulf %v620, %v624 : f32
                        %v626 = arith.muli %i, %kk : i64
                        %v627 = arith.addi %v626, %j : i64
                        %v628 = llvm.getelementptr %dqi[%v627] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v625, %v628 : f32, !llvm.ptr
                        %v629 = arith.mulf %acc#1, %scale : f32
                        %v630 = arith.muli %i, %kk : i64
                        %v631 = arith.addi %v630, %j1 : i64
                        %v632 = llvm.getelementptr %egc[%v631] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v633 = llvm.load %v632 : !llvm.ptr -> f32
                        %v634 = arith.mulf %v629, %v633 : f32
                        %v635 = arith.muli %i, %kk : i64
                        %v636 = arith.addi %v635, %j1 : i64
                        %v637 = llvm.getelementptr %dqi[%v636] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v634, %v637 : f32, !llvm.ptr
                        %v638 = arith.mulf %acc#2, %scale : f32
                        %v639 = arith.muli %i, %kk : i64
                        %v640 = arith.addi %v639, %j2 : i64
                        %v641 = llvm.getelementptr %egc[%v640] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v642 = llvm.load %v641 : !llvm.ptr -> f32
                        %v643 = arith.mulf %v638, %v642 : f32
                        %v644 = arith.muli %i, %kk : i64
                        %v645 = arith.addi %v644, %j2 : i64
                        %v646 = llvm.getelementptr %dqi[%v645] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v643, %v646 : f32, !llvm.ptr
                        %v647 = arith.mulf %acc#3, %scale : f32
                        %v648 = arith.muli %i, %kk : i64
                        %v649 = arith.addi %v648, %j3 : i64
                        %v650 = llvm.getelementptr %egc[%v649] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v651 = llvm.load %v650 : !llvm.ptr -> f32
                        %v652 = arith.mulf %v647, %v651 : f32
                        %v653 = arith.muli %i, %kk : i64
                        %v654 = arith.addi %v653, %j3 : i64
                        %v655 = llvm.getelementptr %dqi[%v654] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v652, %v655 : f32, !llvm.ptr
                        %v656 = arith.mulf %acc#4, %scale : f32
                        %v657 = arith.muli %i1, %kk : i64
                        %v658 = arith.addi %v657, %j : i64
                        %v659 = llvm.getelementptr %egc[%v658] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v660 = llvm.load %v659 : !llvm.ptr -> f32
                        %v661 = arith.mulf %v656, %v660 : f32
                        %v662 = arith.muli %i1, %kk : i64
                        %v663 = arith.addi %v662, %j : i64
                        %v664 = llvm.getelementptr %dqi[%v663] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v661, %v664 : f32, !llvm.ptr
                        %v665 = arith.mulf %acc#5, %scale : f32
                        %v666 = arith.muli %i1, %kk : i64
                        %v667 = arith.addi %v666, %j1 : i64
                        %v668 = llvm.getelementptr %egc[%v667] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v669 = llvm.load %v668 : !llvm.ptr -> f32
                        %v670 = arith.mulf %v665, %v669 : f32
                        %v671 = arith.muli %i1, %kk : i64
                        %v672 = arith.addi %v671, %j1 : i64
                        %v673 = llvm.getelementptr %dqi[%v672] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v670, %v673 : f32, !llvm.ptr
                        %v674 = arith.mulf %acc#6, %scale : f32
                        %v675 = arith.muli %i1, %kk : i64
                        %v676 = arith.addi %v675, %j2 : i64
                        %v677 = llvm.getelementptr %egc[%v676] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v678 = llvm.load %v677 : !llvm.ptr -> f32
                        %v679 = arith.mulf %v674, %v678 : f32
                        %v680 = arith.muli %i1, %kk : i64
                        %v681 = arith.addi %v680, %j2 : i64
                        %v682 = llvm.getelementptr %dqi[%v681] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v679, %v682 : f32, !llvm.ptr
                        %v683 = arith.mulf %acc#7, %scale : f32
                        %v684 = arith.muli %i1, %kk : i64
                        %v685 = arith.addi %v684, %j3 : i64
                        %v686 = llvm.getelementptr %egc[%v685] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v687 = llvm.load %v686 : !llvm.ptr -> f32
                        %v688 = arith.mulf %v683, %v687 : f32
                        %v689 = arith.muli %i1, %kk : i64
                        %v690 = arith.addi %v689, %j3 : i64
                        %v691 = llvm.getelementptr %dqi[%v690] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v688, %v691 : f32, !llvm.ptr
                    }
                }
                // dq = egc*(dA.ku) + dq_inter ; dqi and out (2x2, inner j<=i+1 via block bound)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %kk step %four : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %j2 = arith.addi %j, %two : i64
                        %j3 = arith.addi %j, %three : i64
                        %v692 = arith.addi %i, %two : i64
                        %acc:8 = scf.for %kk_ = %zero to %v692 step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f, %a4 = %zero_f, %a5 = %zero_f, %a6 = %zero_f, %a7 = %zero_f) -> (f32, f32, f32, f32, f32, f32, f32, f32) : i64 {
                            %v693 = arith.muli %i, %c : i64
                            %v694 = arith.addi %v693, %kk_ : i64
                            %v695 = llvm.getelementptr %dA[%v694] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v696 = llvm.load %v695 : !llvm.ptr -> f32
                            %v697 = arith.muli %i1, %c : i64
                            %v698 = arith.addi %v697, %kk_ : i64
                            %v699 = llvm.getelementptr %dA[%v698] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v700 = llvm.load %v699 : !llvm.ptr -> f32
                            %v701 = arith.muli %kk_, %kk : i64
                            %v702 = arith.addi %v701, %j : i64
                            %v703 = llvm.getelementptr %ku[%v702] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v704 = llvm.load %v703 : !llvm.ptr -> f32
                            %v705 = arith.muli %kk_, %kk : i64
                            %v706 = arith.addi %v705, %j1 : i64
                            %v707 = llvm.getelementptr %ku[%v706] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v708 = llvm.load %v707 : !llvm.ptr -> f32
                            %v709 = arith.muli %kk_, %kk : i64
                            %v710 = arith.addi %v709, %j2 : i64
                            %v711 = llvm.getelementptr %ku[%v710] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v712 = llvm.load %v711 : !llvm.ptr -> f32
                            %v713 = arith.muli %kk_, %kk : i64
                            %v714 = arith.addi %v713, %j3 : i64
                            %v715 = llvm.getelementptr %ku[%v714] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v716 = llvm.load %v715 : !llvm.ptr -> f32
                            %v717 = llvm.intr.fma(%v696, %v704, %a0) : (f32, f32, f32) -> f32
                            %v718 = llvm.intr.fma(%v696, %v708, %a1) : (f32, f32, f32) -> f32
                            %v719 = llvm.intr.fma(%v696, %v712, %a2) : (f32, f32, f32) -> f32
                            %v720 = llvm.intr.fma(%v696, %v716, %a3) : (f32, f32, f32) -> f32
                            %v721 = llvm.intr.fma(%v700, %v704, %a4) : (f32, f32, f32) -> f32
                            %v722 = llvm.intr.fma(%v700, %v708, %a5) : (f32, f32, f32) -> f32
                            %v723 = llvm.intr.fma(%v700, %v712, %a6) : (f32, f32, f32) -> f32
                            %v724 = llvm.intr.fma(%v700, %v716, %a7) : (f32, f32, f32) -> f32
                            scf.yield %v717, %v718, %v719, %v720, %v721, %v722, %v723, %v724 : f32, f32, f32, f32, f32, f32, f32, f32
                        }
                        %v725 = arith.muli %i, %kk : i64
                        %v726 = arith.addi %v725, %j : i64
                        %v727 = llvm.getelementptr %egc[%v726] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v728 = llvm.load %v727 : !llvm.ptr -> f32
                        %v729 = arith.mulf %acc#0, %v728 : f32
                        %v730 = arith.muli %i, %kk : i64
                        %v731 = arith.addi %v730, %j : i64
                        %v732 = llvm.getelementptr %dqi[%v731] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v733 = llvm.load %v732 : !llvm.ptr -> f32
                        %v734 = arith.addf %v729, %v733 : f32
                        %v735 = arith.muli %i, %kk : i64
                        %v736 = arith.addi %v735, %j : i64
                        %v737 = llvm.getelementptr %dqi[%v736] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v734, %v737 : f32, !llvm.ptr
                        %v738 = arith.muli %i, %hk : i64
                        %v739 = arith.addi %v738, %j : i64
                        %v740 = arith.addi %v219, %v739 : i64
                        %v741 = llvm.getelementptr %out[%v740] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v734, %v741 : f32, !llvm.ptr
                        %v742 = arith.muli %i, %kk : i64
                        %v743 = arith.addi %v742, %j1 : i64
                        %v744 = llvm.getelementptr %egc[%v743] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v745 = llvm.load %v744 : !llvm.ptr -> f32
                        %v746 = arith.mulf %acc#1, %v745 : f32
                        %v747 = arith.muli %i, %kk : i64
                        %v748 = arith.addi %v747, %j1 : i64
                        %v749 = llvm.getelementptr %dqi[%v748] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v750 = llvm.load %v749 : !llvm.ptr -> f32
                        %v751 = arith.addf %v746, %v750 : f32
                        %v752 = arith.muli %i, %kk : i64
                        %v753 = arith.addi %v752, %j1 : i64
                        %v754 = llvm.getelementptr %dqi[%v753] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v751, %v754 : f32, !llvm.ptr
                        %v755 = arith.muli %i, %hk : i64
                        %v756 = arith.addi %v755, %j1 : i64
                        %v757 = arith.addi %v219, %v756 : i64
                        %v758 = llvm.getelementptr %out[%v757] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v751, %v758 : f32, !llvm.ptr
                        %v759 = arith.muli %i, %kk : i64
                        %v760 = arith.addi %v759, %j2 : i64
                        %v761 = llvm.getelementptr %egc[%v760] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v762 = llvm.load %v761 : !llvm.ptr -> f32
                        %v763 = arith.mulf %acc#2, %v762 : f32
                        %v764 = arith.muli %i, %kk : i64
                        %v765 = arith.addi %v764, %j2 : i64
                        %v766 = llvm.getelementptr %dqi[%v765] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v767 = llvm.load %v766 : !llvm.ptr -> f32
                        %v768 = arith.addf %v763, %v767 : f32
                        %v769 = arith.muli %i, %kk : i64
                        %v770 = arith.addi %v769, %j2 : i64
                        %v771 = llvm.getelementptr %dqi[%v770] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v768, %v771 : f32, !llvm.ptr
                        %v772 = arith.muli %i, %hk : i64
                        %v773 = arith.addi %v772, %j2 : i64
                        %v774 = arith.addi %v219, %v773 : i64
                        %v775 = llvm.getelementptr %out[%v774] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v768, %v775 : f32, !llvm.ptr
                        %v776 = arith.muli %i, %kk : i64
                        %v777 = arith.addi %v776, %j3 : i64
                        %v778 = llvm.getelementptr %egc[%v777] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v779 = llvm.load %v778 : !llvm.ptr -> f32
                        %v780 = arith.mulf %acc#3, %v779 : f32
                        %v781 = arith.muli %i, %kk : i64
                        %v782 = arith.addi %v781, %j3 : i64
                        %v783 = llvm.getelementptr %dqi[%v782] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v784 = llvm.load %v783 : !llvm.ptr -> f32
                        %v785 = arith.addf %v780, %v784 : f32
                        %v786 = arith.muli %i, %kk : i64
                        %v787 = arith.addi %v786, %j3 : i64
                        %v788 = llvm.getelementptr %dqi[%v787] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v785, %v788 : f32, !llvm.ptr
                        %v789 = arith.muli %i, %hk : i64
                        %v790 = arith.addi %v789, %j3 : i64
                        %v791 = arith.addi %v219, %v790 : i64
                        %v792 = llvm.getelementptr %out[%v791] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v785, %v792 : f32, !llvm.ptr
                        %v793 = arith.muli %i1, %kk : i64
                        %v794 = arith.addi %v793, %j : i64
                        %v795 = llvm.getelementptr %egc[%v794] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v796 = llvm.load %v795 : !llvm.ptr -> f32
                        %v797 = arith.mulf %acc#4, %v796 : f32
                        %v798 = arith.muli %i1, %kk : i64
                        %v799 = arith.addi %v798, %j : i64
                        %v800 = llvm.getelementptr %dqi[%v799] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v801 = llvm.load %v800 : !llvm.ptr -> f32
                        %v802 = arith.addf %v797, %v801 : f32
                        %v803 = arith.muli %i1, %kk : i64
                        %v804 = arith.addi %v803, %j : i64
                        %v805 = llvm.getelementptr %dqi[%v804] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v802, %v805 : f32, !llvm.ptr
                        %v806 = arith.muli %i1, %hk : i64
                        %v807 = arith.addi %v806, %j : i64
                        %v808 = arith.addi %v219, %v807 : i64
                        %v809 = llvm.getelementptr %out[%v808] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v802, %v809 : f32, !llvm.ptr
                        %v810 = arith.muli %i1, %kk : i64
                        %v811 = arith.addi %v810, %j1 : i64
                        %v812 = llvm.getelementptr %egc[%v811] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v813 = llvm.load %v812 : !llvm.ptr -> f32
                        %v814 = arith.mulf %acc#5, %v813 : f32
                        %v815 = arith.muli %i1, %kk : i64
                        %v816 = arith.addi %v815, %j1 : i64
                        %v817 = llvm.getelementptr %dqi[%v816] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v818 = llvm.load %v817 : !llvm.ptr -> f32
                        %v819 = arith.addf %v814, %v818 : f32
                        %v820 = arith.muli %i1, %kk : i64
                        %v821 = arith.addi %v820, %j1 : i64
                        %v822 = llvm.getelementptr %dqi[%v821] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v819, %v822 : f32, !llvm.ptr
                        %v823 = arith.muli %i1, %hk : i64
                        %v824 = arith.addi %v823, %j1 : i64
                        %v825 = arith.addi %v219, %v824 : i64
                        %v826 = llvm.getelementptr %out[%v825] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v819, %v826 : f32, !llvm.ptr
                        %v827 = arith.muli %i1, %kk : i64
                        %v828 = arith.addi %v827, %j2 : i64
                        %v829 = llvm.getelementptr %egc[%v828] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v830 = llvm.load %v829 : !llvm.ptr -> f32
                        %v831 = arith.mulf %acc#6, %v830 : f32
                        %v832 = arith.muli %i1, %kk : i64
                        %v833 = arith.addi %v832, %j2 : i64
                        %v834 = llvm.getelementptr %dqi[%v833] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v835 = llvm.load %v834 : !llvm.ptr -> f32
                        %v836 = arith.addf %v831, %v835 : f32
                        %v837 = arith.muli %i1, %kk : i64
                        %v838 = arith.addi %v837, %j2 : i64
                        %v839 = llvm.getelementptr %dqi[%v838] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v836, %v839 : f32, !llvm.ptr
                        %v840 = arith.muli %i1, %hk : i64
                        %v841 = arith.addi %v840, %j2 : i64
                        %v842 = arith.addi %v219, %v841 : i64
                        %v843 = llvm.getelementptr %out[%v842] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v836, %v843 : f32, !llvm.ptr
                        %v844 = arith.muli %i1, %kk : i64
                        %v845 = arith.addi %v844, %j3 : i64
                        %v846 = llvm.getelementptr %egc[%v845] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v847 = llvm.load %v846 : !llvm.ptr -> f32
                        %v848 = arith.mulf %acc#7, %v847 : f32
                        %v849 = arith.muli %i1, %kk : i64
                        %v850 = arith.addi %v849, %j3 : i64
                        %v851 = llvm.getelementptr %dqi[%v850] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v852 = llvm.load %v851 : !llvm.ptr -> f32
                        %v853 = arith.addf %v848, %v852 : f32
                        %v854 = arith.muli %i1, %kk : i64
                        %v855 = arith.addi %v854, %j3 : i64
                        %v856 = llvm.getelementptr %dqi[%v855] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v853, %v856 : f32, !llvm.ptr
                        %v857 = arith.muli %i1, %hk : i64
                        %v858 = arith.addi %v857, %j3 : i64
                        %v859 = arith.addi %v219, %v858 : i64
                        %v860 = llvm.getelementptr %out[%v859] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v853, %v860 : f32, !llvm.ptr
                    }
                }
                // dk = eigc*(dA^T.qg) + dkint ; dki and out (2x2, inner i>=j)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %kk step %four : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %j2 = arith.addi %j, %two : i64
                        %j3 = arith.addi %j, %three : i64
                        %acc:8 = scf.for %kk_ = %i to %c step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f, %a4 = %zero_f, %a5 = %zero_f, %a6 = %zero_f, %a7 = %zero_f) -> (f32, f32, f32, f32, f32, f32, f32, f32) : i64 {
                            %v861 = arith.muli %kk_, %c : i64
                            %v862 = arith.addi %v861, %i : i64
                            %v863 = llvm.getelementptr %dA[%v862] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v864 = llvm.load %v863 : !llvm.ptr -> f32
                            %v865 = arith.muli %kk_, %c : i64
                            %v866 = arith.addi %v865, %i1 : i64
                            %v867 = llvm.getelementptr %dA[%v866] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v868 = llvm.load %v867 : !llvm.ptr -> f32
                            %v869 = arith.muli %kk_, %kk : i64
                            %v870 = arith.addi %v869, %j : i64
                            %v871 = llvm.getelementptr %qg[%v870] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v872 = llvm.load %v871 : !llvm.ptr -> f32
                            %v873 = arith.muli %kk_, %kk : i64
                            %v874 = arith.addi %v873, %j1 : i64
                            %v875 = llvm.getelementptr %qg[%v874] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v876 = llvm.load %v875 : !llvm.ptr -> f32
                            %v877 = arith.muli %kk_, %kk : i64
                            %v878 = arith.addi %v877, %j2 : i64
                            %v879 = llvm.getelementptr %qg[%v878] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v880 = llvm.load %v879 : !llvm.ptr -> f32
                            %v881 = arith.muli %kk_, %kk : i64
                            %v882 = arith.addi %v881, %j3 : i64
                            %v883 = llvm.getelementptr %qg[%v882] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v884 = llvm.load %v883 : !llvm.ptr -> f32
                            %v885 = llvm.intr.fma(%v864, %v872, %a0) : (f32, f32, f32) -> f32
                            %v886 = llvm.intr.fma(%v864, %v876, %a1) : (f32, f32, f32) -> f32
                            %v887 = llvm.intr.fma(%v864, %v880, %a2) : (f32, f32, f32) -> f32
                            %v888 = llvm.intr.fma(%v864, %v884, %a3) : (f32, f32, f32) -> f32
                            %v889 = llvm.intr.fma(%v868, %v872, %a4) : (f32, f32, f32) -> f32
                            %v890 = llvm.intr.fma(%v868, %v876, %a5) : (f32, f32, f32) -> f32
                            %v891 = llvm.intr.fma(%v868, %v880, %a6) : (f32, f32, f32) -> f32
                            %v892 = llvm.intr.fma(%v868, %v884, %a7) : (f32, f32, f32) -> f32
                            scf.yield %v885, %v886, %v887, %v888, %v889, %v890, %v891, %v892 : f32, f32, f32, f32, f32, f32, f32, f32
                        }
                        %v893 = arith.muli %i, %kk : i64
                        %v894 = arith.addi %v893, %j : i64
                        %v895 = llvm.getelementptr %eigc[%v894] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v896 = llvm.load %v895 : !llvm.ptr -> f32
                        %v897 = arith.mulf %acc#0, %v896 : f32
                        %v898 = arith.muli %i, %kk : i64
                        %v899 = arith.addi %v898, %j : i64
                        %v900 = llvm.getelementptr %dkint[%v899] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v901 = llvm.load %v900 : !llvm.ptr -> f32
                        %v902 = arith.addf %v897, %v901 : f32
                        %v903 = arith.muli %i, %kk : i64
                        %v904 = arith.addi %v903, %j : i64
                        %v905 = llvm.getelementptr %dki[%v904] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v902, %v905 : f32, !llvm.ptr
                        %v906 = arith.muli %i, %hk : i64
                        %v907 = arith.addi %v906, %j : i64
                        %v908 = arith.addi %v219, %v907 : i64
                        %v909 = arith.addi %dk_base, %v908 : i64
                        %v910 = llvm.getelementptr %out[%v909] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v902, %v910 : f32, !llvm.ptr
                        %v911 = arith.muli %i, %kk : i64
                        %v912 = arith.addi %v911, %j1 : i64
                        %v913 = llvm.getelementptr %eigc[%v912] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v914 = llvm.load %v913 : !llvm.ptr -> f32
                        %v915 = arith.mulf %acc#1, %v914 : f32
                        %v916 = arith.muli %i, %kk : i64
                        %v917 = arith.addi %v916, %j1 : i64
                        %v918 = llvm.getelementptr %dkint[%v917] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v919 = llvm.load %v918 : !llvm.ptr -> f32
                        %v920 = arith.addf %v915, %v919 : f32
                        %v921 = arith.muli %i, %kk : i64
                        %v922 = arith.addi %v921, %j1 : i64
                        %v923 = llvm.getelementptr %dki[%v922] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v920, %v923 : f32, !llvm.ptr
                        %v924 = arith.muli %i, %hk : i64
                        %v925 = arith.addi %v924, %j1 : i64
                        %v926 = arith.addi %v219, %v925 : i64
                        %v927 = arith.addi %dk_base, %v926 : i64
                        %v928 = llvm.getelementptr %out[%v927] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v920, %v928 : f32, !llvm.ptr
                        %v929 = arith.muli %i, %kk : i64
                        %v930 = arith.addi %v929, %j2 : i64
                        %v931 = llvm.getelementptr %eigc[%v930] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v932 = llvm.load %v931 : !llvm.ptr -> f32
                        %v933 = arith.mulf %acc#2, %v932 : f32
                        %v934 = arith.muli %i, %kk : i64
                        %v935 = arith.addi %v934, %j2 : i64
                        %v936 = llvm.getelementptr %dkint[%v935] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v937 = llvm.load %v936 : !llvm.ptr -> f32
                        %v938 = arith.addf %v933, %v937 : f32
                        %v939 = arith.muli %i, %kk : i64
                        %v940 = arith.addi %v939, %j2 : i64
                        %v941 = llvm.getelementptr %dki[%v940] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v938, %v941 : f32, !llvm.ptr
                        %v942 = arith.muli %i, %hk : i64
                        %v943 = arith.addi %v942, %j2 : i64
                        %v944 = arith.addi %v219, %v943 : i64
                        %v945 = arith.addi %dk_base, %v944 : i64
                        %v946 = llvm.getelementptr %out[%v945] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v938, %v946 : f32, !llvm.ptr
                        %v947 = arith.muli %i, %kk : i64
                        %v948 = arith.addi %v947, %j3 : i64
                        %v949 = llvm.getelementptr %eigc[%v948] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v950 = llvm.load %v949 : !llvm.ptr -> f32
                        %v951 = arith.mulf %acc#3, %v950 : f32
                        %v952 = arith.muli %i, %kk : i64
                        %v953 = arith.addi %v952, %j3 : i64
                        %v954 = llvm.getelementptr %dkint[%v953] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v955 = llvm.load %v954 : !llvm.ptr -> f32
                        %v956 = arith.addf %v951, %v955 : f32
                        %v957 = arith.muli %i, %kk : i64
                        %v958 = arith.addi %v957, %j3 : i64
                        %v959 = llvm.getelementptr %dki[%v958] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v956, %v959 : f32, !llvm.ptr
                        %v960 = arith.muli %i, %hk : i64
                        %v961 = arith.addi %v960, %j3 : i64
                        %v962 = arith.addi %v219, %v961 : i64
                        %v963 = arith.addi %dk_base, %v962 : i64
                        %v964 = llvm.getelementptr %out[%v963] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v956, %v964 : f32, !llvm.ptr
                        %v965 = arith.muli %i1, %kk : i64
                        %v966 = arith.addi %v965, %j : i64
                        %v967 = llvm.getelementptr %eigc[%v966] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v968 = llvm.load %v967 : !llvm.ptr -> f32
                        %v969 = arith.mulf %acc#4, %v968 : f32
                        %v970 = arith.muli %i1, %kk : i64
                        %v971 = arith.addi %v970, %j : i64
                        %v972 = llvm.getelementptr %dkint[%v971] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v973 = llvm.load %v972 : !llvm.ptr -> f32
                        %v974 = arith.addf %v969, %v973 : f32
                        %v975 = arith.muli %i1, %kk : i64
                        %v976 = arith.addi %v975, %j : i64
                        %v977 = llvm.getelementptr %dki[%v976] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v974, %v977 : f32, !llvm.ptr
                        %v978 = arith.muli %i1, %hk : i64
                        %v979 = arith.addi %v978, %j : i64
                        %v980 = arith.addi %v219, %v979 : i64
                        %v981 = arith.addi %dk_base, %v980 : i64
                        %v982 = llvm.getelementptr %out[%v981] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v974, %v982 : f32, !llvm.ptr
                        %v983 = arith.muli %i1, %kk : i64
                        %v984 = arith.addi %v983, %j1 : i64
                        %v985 = llvm.getelementptr %eigc[%v984] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v986 = llvm.load %v985 : !llvm.ptr -> f32
                        %v987 = arith.mulf %acc#5, %v986 : f32
                        %v988 = arith.muli %i1, %kk : i64
                        %v989 = arith.addi %v988, %j1 : i64
                        %v990 = llvm.getelementptr %dkint[%v989] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v991 = llvm.load %v990 : !llvm.ptr -> f32
                        %v992 = arith.addf %v987, %v991 : f32
                        %v993 = arith.muli %i1, %kk : i64
                        %v994 = arith.addi %v993, %j1 : i64
                        %v995 = llvm.getelementptr %dki[%v994] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v992, %v995 : f32, !llvm.ptr
                        %v996 = arith.muli %i1, %hk : i64
                        %v997 = arith.addi %v996, %j1 : i64
                        %v998 = arith.addi %v219, %v997 : i64
                        %v999 = arith.addi %dk_base, %v998 : i64
                        %v1000 = llvm.getelementptr %out[%v999] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v992, %v1000 : f32, !llvm.ptr
                        %v1001 = arith.muli %i1, %kk : i64
                        %v1002 = arith.addi %v1001, %j2 : i64
                        %v1003 = llvm.getelementptr %eigc[%v1002] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1004 = llvm.load %v1003 : !llvm.ptr -> f32
                        %v1005 = arith.mulf %acc#6, %v1004 : f32
                        %v1006 = arith.muli %i1, %kk : i64
                        %v1007 = arith.addi %v1006, %j2 : i64
                        %v1008 = llvm.getelementptr %dkint[%v1007] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1009 = llvm.load %v1008 : !llvm.ptr -> f32
                        %v1010 = arith.addf %v1005, %v1009 : f32
                        %v1011 = arith.muli %i1, %kk : i64
                        %v1012 = arith.addi %v1011, %j2 : i64
                        %v1013 = llvm.getelementptr %dki[%v1012] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1010, %v1013 : f32, !llvm.ptr
                        %v1014 = arith.muli %i1, %hk : i64
                        %v1015 = arith.addi %v1014, %j2 : i64
                        %v1016 = arith.addi %v219, %v1015 : i64
                        %v1017 = arith.addi %dk_base, %v1016 : i64
                        %v1018 = llvm.getelementptr %out[%v1017] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1010, %v1018 : f32, !llvm.ptr
                        %v1019 = arith.muli %i1, %kk : i64
                        %v1020 = arith.addi %v1019, %j3 : i64
                        %v1021 = llvm.getelementptr %eigc[%v1020] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1022 = llvm.load %v1021 : !llvm.ptr -> f32
                        %v1023 = arith.mulf %acc#7, %v1022 : f32
                        %v1024 = arith.muli %i1, %kk : i64
                        %v1025 = arith.addi %v1024, %j3 : i64
                        %v1026 = llvm.getelementptr %dkint[%v1025] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1027 = llvm.load %v1026 : !llvm.ptr -> f32
                        %v1028 = arith.addf %v1023, %v1027 : f32
                        %v1029 = arith.muli %i1, %kk : i64
                        %v1030 = arith.addi %v1029, %j3 : i64
                        %v1031 = llvm.getelementptr %dki[%v1030] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1028, %v1031 : f32, !llvm.ptr
                        %v1032 = arith.muli %i1, %hk : i64
                        %v1033 = arith.addi %v1032, %j3 : i64
                        %v1034 = arith.addi %v219, %v1033 : i64
                        %v1035 = arith.addi %dk_base, %v1034 : i64
                        %v1036 = llvm.getelementptr %out[%v1035] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1028, %v1036 : f32, !llvm.ptr
                    }
                }
                // dv = A^T.do + ku.dhd ; out (2x2, inner j>=i)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %vv step %four : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %j2 = arith.addi %j, %two : i64
                        %j3 = arith.addi %j, %three : i64
                        %acc:8 = scf.for %kk_ = %i to %c step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f, %a4 = %zero_f, %a5 = %zero_f, %a6 = %zero_f, %a7 = %zero_f) -> (f32, f32, f32, f32, f32, f32, f32, f32) : i64 {
                            %v1037 = arith.muli %kk_, %c : i64
                            %v1038 = arith.addi %v1037, %i : i64
                            %v1039 = llvm.getelementptr %A[%v1038] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1040 = llvm.load %v1039 : !llvm.ptr -> f32
                            %v1041 = arith.muli %kk_, %c : i64
                            %v1042 = arith.addi %v1041, %i1 : i64
                            %v1043 = llvm.getelementptr %A[%v1042] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1044 = llvm.load %v1043 : !llvm.ptr -> f32
                            %v1045 = arith.muli %kk_, %hv : i64
                            %v1046 = arith.addi %v1045, %j : i64
                            %v1047 = arith.addi %v221, %v1046 : i64
                            %v1048 = llvm.getelementptr %do[%v1047] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1049 = llvm.load %v1048 : !llvm.ptr -> f32
                            %v1050 = arith.muli %kk_, %hv : i64
                            %v1051 = arith.addi %v1050, %j1 : i64
                            %v1052 = arith.addi %v221, %v1051 : i64
                            %v1053 = llvm.getelementptr %do[%v1052] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1054 = llvm.load %v1053 : !llvm.ptr -> f32
                            %v1055 = arith.muli %kk_, %hv : i64
                            %v1056 = arith.addi %v1055, %j2 : i64
                            %v1057 = arith.addi %v221, %v1056 : i64
                            %v1058 = llvm.getelementptr %do[%v1057] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1059 = llvm.load %v1058 : !llvm.ptr -> f32
                            %v1060 = arith.muli %kk_, %hv : i64
                            %v1061 = arith.addi %v1060, %j3 : i64
                            %v1062 = arith.addi %v221, %v1061 : i64
                            %v1063 = llvm.getelementptr %do[%v1062] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1064 = llvm.load %v1063 : !llvm.ptr -> f32
                            %v1065 = llvm.intr.fma(%v1040, %v1049, %a0) : (f32, f32, f32) -> f32
                            %v1066 = llvm.intr.fma(%v1040, %v1054, %a1) : (f32, f32, f32) -> f32
                            %v1067 = llvm.intr.fma(%v1040, %v1059, %a2) : (f32, f32, f32) -> f32
                            %v1068 = llvm.intr.fma(%v1040, %v1064, %a3) : (f32, f32, f32) -> f32
                            %v1069 = llvm.intr.fma(%v1044, %v1049, %a4) : (f32, f32, f32) -> f32
                            %v1070 = llvm.intr.fma(%v1044, %v1054, %a5) : (f32, f32, f32) -> f32
                            %v1071 = llvm.intr.fma(%v1044, %v1059, %a6) : (f32, f32, f32) -> f32
                            %v1072 = llvm.intr.fma(%v1044, %v1064, %a7) : (f32, f32, f32) -> f32
                            scf.yield %v1065, %v1066, %v1067, %v1068, %v1069, %v1070, %v1071, %v1072 : f32, f32, f32, f32, f32, f32, f32, f32
                        }
                        %v1073 = arith.muli %i, %hv : i64
                        %v1074 = arith.addi %v1073, %j : i64
                        %v1075 = arith.addi %v221, %v1074 : i64
                        %v1076 = arith.addi %dv_base, %v1075 : i64
                        %v1077 = llvm.getelementptr %out[%v1076] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#0, %v1077 : f32, !llvm.ptr
                        %v1078 = arith.muli %i, %hv : i64
                        %v1079 = arith.addi %v1078, %j1 : i64
                        %v1080 = arith.addi %v221, %v1079 : i64
                        %v1081 = arith.addi %dv_base, %v1080 : i64
                        %v1082 = llvm.getelementptr %out[%v1081] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#1, %v1082 : f32, !llvm.ptr
                        %v1083 = arith.muli %i, %hv : i64
                        %v1084 = arith.addi %v1083, %j2 : i64
                        %v1085 = arith.addi %v221, %v1084 : i64
                        %v1086 = arith.addi %dv_base, %v1085 : i64
                        %v1087 = llvm.getelementptr %out[%v1086] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#2, %v1087 : f32, !llvm.ptr
                        %v1088 = arith.muli %i, %hv : i64
                        %v1089 = arith.addi %v1088, %j3 : i64
                        %v1090 = arith.addi %v221, %v1089 : i64
                        %v1091 = arith.addi %dv_base, %v1090 : i64
                        %v1092 = llvm.getelementptr %out[%v1091] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#3, %v1092 : f32, !llvm.ptr
                        %v1093 = arith.muli %i1, %hv : i64
                        %v1094 = arith.addi %v1093, %j : i64
                        %v1095 = arith.addi %v221, %v1094 : i64
                        %v1096 = arith.addi %dv_base, %v1095 : i64
                        %v1097 = llvm.getelementptr %out[%v1096] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#4, %v1097 : f32, !llvm.ptr
                        %v1098 = arith.muli %i1, %hv : i64
                        %v1099 = arith.addi %v1098, %j1 : i64
                        %v1100 = arith.addi %v221, %v1099 : i64
                        %v1101 = arith.addi %dv_base, %v1100 : i64
                        %v1102 = llvm.getelementptr %out[%v1101] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#5, %v1102 : f32, !llvm.ptr
                        %v1103 = arith.muli %i1, %hv : i64
                        %v1104 = arith.addi %v1103, %j2 : i64
                        %v1105 = arith.addi %v221, %v1104 : i64
                        %v1106 = arith.addi %dv_base, %v1105 : i64
                        %v1107 = llvm.getelementptr %out[%v1106] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#6, %v1107 : f32, !llvm.ptr
                        %v1108 = arith.muli %i1, %hv : i64
                        %v1109 = arith.addi %v1108, %j3 : i64
                        %v1110 = arith.addi %v221, %v1109 : i64
                        %v1111 = arith.addi %dv_base, %v1110 : i64
                        %v1112 = llvm.getelementptr %out[%v1111] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#7, %v1112 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %vv step %four : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %j2 = arith.addi %j, %two : i64
                        %j3 = arith.addi %j, %three : i64
                        %acc:8 = scf.for %kk_ = %zero to %kk step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f, %a4 = %zero_f, %a5 = %zero_f, %a6 = %zero_f, %a7 = %zero_f) -> (f32, f32, f32, f32, f32, f32, f32, f32) : i64 {
                            %v1113 = arith.muli %i, %kk : i64
                            %v1114 = arith.addi %v1113, %kk_ : i64
                            %v1115 = llvm.getelementptr %ku[%v1114] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1116 = llvm.load %v1115 : !llvm.ptr -> f32
                            %v1117 = arith.muli %i1, %kk : i64
                            %v1118 = arith.addi %v1117, %kk_ : i64
                            %v1119 = llvm.getelementptr %ku[%v1118] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1120 = llvm.load %v1119 : !llvm.ptr -> f32
                            %v1121 = arith.muli %kk_, %vv : i64
                            %v1122 = arith.addi %v1121, %j : i64
                            %v1123 = llvm.getelementptr %dhd[%v1122] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1124 = llvm.load %v1123 : !llvm.ptr -> f32
                            %v1125 = arith.muli %kk_, %vv : i64
                            %v1126 = arith.addi %v1125, %j1 : i64
                            %v1127 = llvm.getelementptr %dhd[%v1126] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1128 = llvm.load %v1127 : !llvm.ptr -> f32
                            %v1129 = arith.muli %kk_, %vv : i64
                            %v1130 = arith.addi %v1129, %j2 : i64
                            %v1131 = llvm.getelementptr %dhd[%v1130] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1132 = llvm.load %v1131 : !llvm.ptr -> f32
                            %v1133 = arith.muli %kk_, %vv : i64
                            %v1134 = arith.addi %v1133, %j3 : i64
                            %v1135 = llvm.getelementptr %dhd[%v1134] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1136 = llvm.load %v1135 : !llvm.ptr -> f32
                            %v1137 = llvm.intr.fma(%v1116, %v1124, %a0) : (f32, f32, f32) -> f32
                            %v1138 = llvm.intr.fma(%v1116, %v1128, %a1) : (f32, f32, f32) -> f32
                            %v1139 = llvm.intr.fma(%v1116, %v1132, %a2) : (f32, f32, f32) -> f32
                            %v1140 = llvm.intr.fma(%v1116, %v1136, %a3) : (f32, f32, f32) -> f32
                            %v1141 = llvm.intr.fma(%v1120, %v1124, %a4) : (f32, f32, f32) -> f32
                            %v1142 = llvm.intr.fma(%v1120, %v1128, %a5) : (f32, f32, f32) -> f32
                            %v1143 = llvm.intr.fma(%v1120, %v1132, %a6) : (f32, f32, f32) -> f32
                            %v1144 = llvm.intr.fma(%v1120, %v1136, %a7) : (f32, f32, f32) -> f32
                            scf.yield %v1137, %v1138, %v1139, %v1140, %v1141, %v1142, %v1143, %v1144 : f32, f32, f32, f32, f32, f32, f32, f32
                        }
                        %v1145 = arith.muli %i, %hv : i64
                        %v1146 = arith.addi %v1145, %j : i64
                        %v1147 = arith.addi %v221, %v1146 : i64
                        %v1148 = arith.addi %dv_base, %v1147 : i64
                        %v1149 = llvm.getelementptr %out[%v1148] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1150 = llvm.load %v1149 : !llvm.ptr -> f32
                        %v1151 = arith.addf %acc#0, %v1150 : f32
                        %v1152 = arith.muli %i, %hv : i64
                        %v1153 = arith.addi %v1152, %j : i64
                        %v1154 = arith.addi %v221, %v1153 : i64
                        %v1155 = arith.addi %dv_base, %v1154 : i64
                        %v1156 = llvm.getelementptr %out[%v1155] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1151, %v1156 : f32, !llvm.ptr
                        %v1157 = arith.muli %i, %hv : i64
                        %v1158 = arith.addi %v1157, %j1 : i64
                        %v1159 = arith.addi %v221, %v1158 : i64
                        %v1160 = arith.addi %dv_base, %v1159 : i64
                        %v1161 = llvm.getelementptr %out[%v1160] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1162 = llvm.load %v1161 : !llvm.ptr -> f32
                        %v1163 = arith.addf %acc#1, %v1162 : f32
                        %v1164 = arith.muli %i, %hv : i64
                        %v1165 = arith.addi %v1164, %j1 : i64
                        %v1166 = arith.addi %v221, %v1165 : i64
                        %v1167 = arith.addi %dv_base, %v1166 : i64
                        %v1168 = llvm.getelementptr %out[%v1167] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1163, %v1168 : f32, !llvm.ptr
                        %v1169 = arith.muli %i, %hv : i64
                        %v1170 = arith.addi %v1169, %j2 : i64
                        %v1171 = arith.addi %v221, %v1170 : i64
                        %v1172 = arith.addi %dv_base, %v1171 : i64
                        %v1173 = llvm.getelementptr %out[%v1172] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1174 = llvm.load %v1173 : !llvm.ptr -> f32
                        %v1175 = arith.addf %acc#2, %v1174 : f32
                        %v1176 = arith.muli %i, %hv : i64
                        %v1177 = arith.addi %v1176, %j2 : i64
                        %v1178 = arith.addi %v221, %v1177 : i64
                        %v1179 = arith.addi %dv_base, %v1178 : i64
                        %v1180 = llvm.getelementptr %out[%v1179] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1175, %v1180 : f32, !llvm.ptr
                        %v1181 = arith.muli %i, %hv : i64
                        %v1182 = arith.addi %v1181, %j3 : i64
                        %v1183 = arith.addi %v221, %v1182 : i64
                        %v1184 = arith.addi %dv_base, %v1183 : i64
                        %v1185 = llvm.getelementptr %out[%v1184] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1186 = llvm.load %v1185 : !llvm.ptr -> f32
                        %v1187 = arith.addf %acc#3, %v1186 : f32
                        %v1188 = arith.muli %i, %hv : i64
                        %v1189 = arith.addi %v1188, %j3 : i64
                        %v1190 = arith.addi %v221, %v1189 : i64
                        %v1191 = arith.addi %dv_base, %v1190 : i64
                        %v1192 = llvm.getelementptr %out[%v1191] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1187, %v1192 : f32, !llvm.ptr
                        %v1193 = arith.muli %i1, %hv : i64
                        %v1194 = arith.addi %v1193, %j : i64
                        %v1195 = arith.addi %v221, %v1194 : i64
                        %v1196 = arith.addi %dv_base, %v1195 : i64
                        %v1197 = llvm.getelementptr %out[%v1196] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1198 = llvm.load %v1197 : !llvm.ptr -> f32
                        %v1199 = arith.addf %acc#4, %v1198 : f32
                        %v1200 = arith.muli %i1, %hv : i64
                        %v1201 = arith.addi %v1200, %j : i64
                        %v1202 = arith.addi %v221, %v1201 : i64
                        %v1203 = arith.addi %dv_base, %v1202 : i64
                        %v1204 = llvm.getelementptr %out[%v1203] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1199, %v1204 : f32, !llvm.ptr
                        %v1205 = arith.muli %i1, %hv : i64
                        %v1206 = arith.addi %v1205, %j1 : i64
                        %v1207 = arith.addi %v221, %v1206 : i64
                        %v1208 = arith.addi %dv_base, %v1207 : i64
                        %v1209 = llvm.getelementptr %out[%v1208] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1210 = llvm.load %v1209 : !llvm.ptr -> f32
                        %v1211 = arith.addf %acc#5, %v1210 : f32
                        %v1212 = arith.muli %i1, %hv : i64
                        %v1213 = arith.addi %v1212, %j1 : i64
                        %v1214 = arith.addi %v221, %v1213 : i64
                        %v1215 = arith.addi %dv_base, %v1214 : i64
                        %v1216 = llvm.getelementptr %out[%v1215] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1211, %v1216 : f32, !llvm.ptr
                        %v1217 = arith.muli %i1, %hv : i64
                        %v1218 = arith.addi %v1217, %j2 : i64
                        %v1219 = arith.addi %v221, %v1218 : i64
                        %v1220 = arith.addi %dv_base, %v1219 : i64
                        %v1221 = llvm.getelementptr %out[%v1220] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1222 = llvm.load %v1221 : !llvm.ptr -> f32
                        %v1223 = arith.addf %acc#6, %v1222 : f32
                        %v1224 = arith.muli %i1, %hv : i64
                        %v1225 = arith.addi %v1224, %j2 : i64
                        %v1226 = arith.addi %v221, %v1225 : i64
                        %v1227 = arith.addi %dv_base, %v1226 : i64
                        %v1228 = llvm.getelementptr %out[%v1227] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1223, %v1228 : f32, !llvm.ptr
                        %v1229 = arith.muli %i1, %hv : i64
                        %v1230 = arith.addi %v1229, %j3 : i64
                        %v1231 = arith.addi %v221, %v1230 : i64
                        %v1232 = arith.addi %dv_base, %v1231 : i64
                        %v1233 = llvm.getelementptr %out[%v1232] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1234 = llvm.load %v1233 : !llvm.ptr -> f32
                        %v1235 = arith.addf %acc#7, %v1234 : f32
                        %v1236 = arith.muli %i1, %hv : i64
                        %v1237 = arith.addi %v1236, %j3 : i64
                        %v1238 = arith.addi %v221, %v1237 : i64
                        %v1239 = arith.addi %dv_base, %v1238 : i64
                        %v1240 = llvm.getelementptr %out[%v1239] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1235, %v1240 : f32, !llvm.ptr
                    }
                }
                // dg = reverse cumsum over i of (q*dq - k*dk) + inter corrections at i=C-1
                scf.for %kj = %zero to %kk step %one : i64 {
                    %v1241 = arith.addi %gl_base, %kj : i64
                    %v1242 = llvm.getelementptr %egc[%v1241] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %v1243 = llvm.load %v1242 : !llvm.ptr -> f32
                    %hv_ = scf.for %vj = %zero to %vv step %one iter_args(%a = %zero_f) -> f32 : i64 {
                        %v1244 = arith.muli %kj, %vv : i64
                        %v1245 = arith.addi %v1244, %vj : i64
                        %v1246 = arith.addi %hc_base, %v1245 : i64
                        %v1247 = llvm.getelementptr %h[%v1246] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1248 = llvm.load %v1247 : !llvm.ptr -> f32
                        %v1249 = arith.addi %dhc_base, %v1245 : i64
                        %v1250 = llvm.getelementptr %dhout[%v1249] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1251 = llvm.load %v1250 : !llvm.ptr -> f32
                        %v1252 = arith.mulf %v1248, %v1251 : f32
                        %v1253 = arith.addf %a, %v1252 : f32
                        scf.yield %v1253 : f32
                    }
                    %v1254 = arith.mulf %v1243, %hv_ : f32
                    %c2 = scf.for %i = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
                        %v1255 = arith.muli %i, %hk : i64
                        %v1256 = arith.addi %v1255, %kj : i64
                        %v1257 = arith.addi %v219, %v1256 : i64
                        %v1258 = llvm.getelementptr %k[%v1257] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1259 = llvm.load %v1258 : !llvm.ptr -> f32
                        %v1260 = arith.muli %i, %kk : i64
                        %v1261 = arith.addi %v1260, %kj : i64
                        %v1262 = llvm.getelementptr %dkint[%v1261] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1263 = llvm.load %v1262 : !llvm.ptr -> f32
                        %v1264 = arith.mulf %v1259, %v1263 : f32
                        %v1265 = arith.addf %a, %v1264 : f32
                        scf.yield %v1265 : f32
                    }
                    %v1266 = arith.addf %v1254, %c2 : f32
                    %dgr = scf.for %i = %zero to %c step %one iter_args(%acc = %v1266) -> f32 : i64 {
                        %v1267 = arith.subi %c, %one : i64
                        %v1268 = arith.subi %v1267, %i : i64
                        %v1269 = arith.muli %v1268, %kk : i64
                        %v1270 = arith.muli %v1268, %hk : i64
                        %v1271 = arith.addi %v1270, %kj : i64
                        %v1272 = arith.addi %v219, %v1271 : i64
                        %v1273 = llvm.getelementptr %q[%v1272] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1274 = llvm.load %v1273 : !llvm.ptr -> f32
                        %v1275 = arith.addi %v1270, %kj : i64
                        %v1276 = arith.addi %v219, %v1275 : i64
                        %v1277 = llvm.getelementptr %k[%v1276] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1278 = llvm.load %v1277 : !llvm.ptr -> f32
                        %v1279 = arith.addi %v1269, %kj : i64
                        %v1280 = llvm.getelementptr %dqi[%v1279] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1281 = llvm.load %v1280 : !llvm.ptr -> f32
                        %v1282 = arith.mulf %v1274, %v1281 : f32
                        %v1283 = arith.addi %v1269, %kj : i64
                        %v1284 = llvm.getelementptr %dki[%v1283] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1285 = llvm.load %v1284 : !llvm.ptr -> f32
                        %v1286 = arith.mulf %v1278, %v1285 : f32
                        %v1287 = arith.subf %v1282, %v1286 : f32
                        %v1288 = arith.addf %acc, %v1287 : f32
                        %v1289 = arith.addi %v1270, %kj : i64
                        %v1290 = arith.addi %v219, %v1289 : i64
                        %v1291 = arith.addi %dg_base, %v1290 : i64
                        %v1292 = llvm.getelementptr %out[%v1291] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1288, %v1292 : f32, !llvm.ptr
                        scf.yield %v1288 : f32
                    }
                }
            }
        }
    }
    return %ok : i32
    }
    }
