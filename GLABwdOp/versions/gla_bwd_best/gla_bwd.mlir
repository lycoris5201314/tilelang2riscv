    // v3 (T1/T2 scalar): two output rows/cols share every B/A load, llvm.intr.fma per MAC, tril by
    // loop bounds, no select/scf.if inside GEMM bodies, epilogues folded into the GEMM stores, no
    // staging copies, pass-1 exp() hoisted out of the innermost loop.  Formulas identical to v1_t1.
    // ABI: ame_gla_bwd(q, k, v, g, h, do, dht, out, b, t, hdim, k, v, c) -> i32 (0 = success).
    // Output layout (f32 elements): dq = out[0 .. nqk), dk = out[nqk .. 2nqk), dv = out[2nqk .. 2nqk+nv),
    //   dg = out[2nqk+nv .. 2nqk+nv+nqk).
    module {
      func.func @ame_gla_bwd(%q: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr, %g: !llvm.ptr, %h: !llvm.ptr, %do: !llvm.ptr, %dht: !llvm.ptr, %out: !llvm.ptr, %b: i64, %t: i64, %hdim: i64, %kk: i64, %vv: i64, %c: i64) -> i32 {
    // v4: 2x2 register blocking in every GEMM (4 loads / 4 fma per k) -- the target has no d-cache, so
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
                    scf.for %j = %zero to %vv step %two : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %acc:4 = scf.for %kk_ = %zero to %c step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f) -> (f32, f32, f32, f32) : i64 {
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
                            %v104 = llvm.intr.fma(%v89, %v98, %a0) : (f32, f32, f32) -> f32
                            %v105 = llvm.intr.fma(%v89, %v103, %a1) : (f32, f32, f32) -> f32
                            %v106 = llvm.intr.fma(%v93, %v98, %a2) : (f32, f32, f32) -> f32
                            %v107 = llvm.intr.fma(%v93, %v103, %a3) : (f32, f32, f32) -> f32
                            scf.yield %v104, %v105, %v106, %v107 : f32, f32, f32, f32
                        }
                        %v108 = arith.addi %gl_base, %i : i64
                        %v109 = llvm.getelementptr %egc[%v108] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v110 = llvm.load %v109 : !llvm.ptr -> f32
                        %v111 = arith.muli %i, %vv : i64
                        %v112 = arith.addi %v111, %j : i64
                        %v113 = llvm.getelementptr %dh[%v112] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v114 = llvm.load %v113 : !llvm.ptr -> f32
                        %v115 = arith.mulf %v110, %v114 : f32
                        %v116 = arith.addf %acc#0, %v115 : f32
                        %v117 = arith.muli %i, %vv : i64
                        %v118 = arith.addi %v117, %j : i64
                        %v119 = llvm.getelementptr %dh[%v118] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v116, %v119 : f32, !llvm.ptr
                        %v120 = arith.addi %gl_base, %i : i64
                        %v121 = llvm.getelementptr %egc[%v120] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v122 = llvm.load %v121 : !llvm.ptr -> f32
                        %v123 = arith.muli %i, %vv : i64
                        %v124 = arith.addi %v123, %j1 : i64
                        %v125 = llvm.getelementptr %dh[%v124] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v126 = llvm.load %v125 : !llvm.ptr -> f32
                        %v127 = arith.mulf %v122, %v126 : f32
                        %v128 = arith.addf %acc#1, %v127 : f32
                        %v129 = arith.muli %i, %vv : i64
                        %v130 = arith.addi %v129, %j1 : i64
                        %v131 = llvm.getelementptr %dh[%v130] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v128, %v131 : f32, !llvm.ptr
                        %v132 = arith.addi %gl_base, %i1 : i64
                        %v133 = llvm.getelementptr %egc[%v132] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v134 = llvm.load %v133 : !llvm.ptr -> f32
                        %v135 = arith.muli %i1, %vv : i64
                        %v136 = arith.addi %v135, %j : i64
                        %v137 = llvm.getelementptr %dh[%v136] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v138 = llvm.load %v137 : !llvm.ptr -> f32
                        %v139 = arith.mulf %v134, %v138 : f32
                        %v140 = arith.addf %acc#2, %v139 : f32
                        %v141 = arith.muli %i1, %vv : i64
                        %v142 = arith.addi %v141, %j : i64
                        %v143 = llvm.getelementptr %dh[%v142] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v140, %v143 : f32, !llvm.ptr
                        %v144 = arith.addi %gl_base, %i1 : i64
                        %v145 = llvm.getelementptr %egc[%v144] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v146 = llvm.load %v145 : !llvm.ptr -> f32
                        %v147 = arith.muli %i1, %vv : i64
                        %v148 = arith.addi %v147, %j1 : i64
                        %v149 = llvm.getelementptr %dh[%v148] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v150 = llvm.load %v149 : !llvm.ptr -> f32
                        %v151 = arith.mulf %v146, %v150 : f32
                        %v152 = arith.addf %acc#3, %v151 : f32
                        %v153 = arith.muli %i1, %vv : i64
                        %v154 = arith.addi %v153, %j1 : i64
                        %v155 = llvm.getelementptr %dh[%v154] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v152, %v155 : f32, !llvm.ptr
                    }
                }
            }
            // ============================================================ PASS 2
            scf.for %ci = %zero to %nc step %one : i64 {
                %v156 = arith.muli %ci, %chk : i64
                %v157 = arith.addi %rowk, %v156 : i64
                %v158 = arith.muli %ci, %chv : i64
                %v159 = arith.addi %rowv, %v158 : i64
                %v160 = arith.muli %ci, %ci_hkv : i64
                %hc_base = arith.addi %h_base, %v160 : i64
                %dhc_base = arith.muli %ci, %kv : i64
                scf.for %i = %zero to %c step %one : i64 {
                    %v161 = arith.muli %i, %kk : i64
                    %v162 = arith.muli %i, %hk : i64
                    scf.for %j = %zero to %kk step %one : i64 {
                        %v163 = arith.addi %v162, %j : i64
                        %v164 = arith.addi %v163, %v157 : i64
                        %v165 = llvm.getelementptr %g[%v164] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v166 = llvm.load %v165 : !llvm.ptr -> f32
                        %v167 = arith.subi %i, %one : i64
                        %v168 = arith.muli %v167, %kk : i64
                        %v169 = arith.cmpi sgt, %i, %zero : i64
                        %prev169 = scf.if %v169 -> (f32) {
                            %v170 = arith.addi %v168, %j : i64
                            %v171 = llvm.getelementptr %gcum[%v170] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v172 = llvm.load %v171 : !llvm.ptr -> f32
                            scf.yield %v172 : f32
                        } else {
                            scf.yield %zero_f : f32
                        }
                        %v173 = arith.addf %v166, %prev169 : f32
                        %v174 = arith.addi %v161, %j : i64
                        %v175 = llvm.getelementptr %gcum[%v174] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v173, %v175 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v176 = arith.muli %i, %kk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v177 = arith.addi %v176, %kj : i64
                        %v178 = llvm.getelementptr %gcum[%v177] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v179 = llvm.load %v178 : !llvm.ptr -> f32
                        %v180 = arith.mulf %v179, %log2e : f32
                        %v181 = arith.addf %v180, %magic : f32
                        %v182 = arith.subf %v181, %magic : f32
                        %v183 = arith.fptosi %v182 : f32 to i32
                        %v184 = arith.mulf %v182, %ln2 : f32
                        %v185 = arith.subf %v179, %v184 : f32
                        %v186 = arith.mulf %v185, %c1_5040 : f32
                        %v187 = arith.addf %v186, %c1_720 : f32
                        %v188 = arith.mulf %v187, %v185 : f32
                        %v189 = arith.addf %v188, %c1_120 : f32
                        %v190 = arith.mulf %v189, %v185 : f32
                        %v191 = arith.addf %v190, %c1_24 : f32
                        %v192 = arith.mulf %v191, %v185 : f32
                        %v193 = arith.addf %v192, %c1_6 : f32
                        %v194 = arith.mulf %v193, %v185 : f32
                        %v195 = arith.addf %v194, %half : f32
                        %v196 = arith.mulf %v195, %v185 : f32
                        %v197 = arith.addf %v196, %one_f : f32
                        %v198 = arith.mulf %v197, %v185 : f32
                        %v199 = arith.addf %v198, %one_f : f32
                        %v200 = arith.cmpi slt, %v183, %m126 : i32
                        %v201 = arith.addi %v183, %c127 : i32
                        %v202 = arith.shli %v201, %c23 : i32
                        %v203 = arith.select %v200, %zero_i, %v202 : i32
                        %v204 = arith.bitcast %v203 : i32 to f32
                        %v205 = arith.mulf %v199, %v204 : f32
                        %v206 = arith.addi %v176, %kj : i64
                        %v207 = llvm.getelementptr %egc[%v206] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v205, %v207 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v208 = arith.muli %i, %kk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v209 = arith.addi %v208, %kj : i64
                        %v210 = llvm.getelementptr %gcum[%v209] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v211 = llvm.load %v210 : !llvm.ptr -> f32
                        %v212 = arith.constant -1.0 : f32
                        %v213 = arith.mulf %v211, %v212 : f32
                        %v214 = arith.mulf %v213, %log2e : f32
                        %v215 = arith.addf %v214, %magic : f32
                        %v216 = arith.subf %v215, %magic : f32
                        %v217 = arith.fptosi %v216 : f32 to i32
                        %v218 = arith.mulf %v216, %ln2 : f32
                        %v219 = arith.subf %v213, %v218 : f32
                        %v220 = arith.mulf %v219, %c1_5040 : f32
                        %v221 = arith.addf %v220, %c1_720 : f32
                        %v222 = arith.mulf %v221, %v219 : f32
                        %v223 = arith.addf %v222, %c1_120 : f32
                        %v224 = arith.mulf %v223, %v219 : f32
                        %v225 = arith.addf %v224, %c1_24 : f32
                        %v226 = arith.mulf %v225, %v219 : f32
                        %v227 = arith.addf %v226, %c1_6 : f32
                        %v228 = arith.mulf %v227, %v219 : f32
                        %v229 = arith.addf %v228, %half : f32
                        %v230 = arith.mulf %v229, %v219 : f32
                        %v231 = arith.addf %v230, %one_f : f32
                        %v232 = arith.mulf %v231, %v219 : f32
                        %v233 = arith.addf %v232, %one_f : f32
                        %v234 = arith.cmpi slt, %v217, %m126 : i32
                        %v235 = arith.addi %v217, %c127 : i32
                        %v236 = arith.shli %v235, %c23 : i32
                        %v237 = arith.select %v234, %zero_i, %v236 : i32
                        %v238 = arith.bitcast %v237 : i32 to f32
                        %v239 = arith.mulf %v233, %v238 : f32
                        %v240 = arith.addi %v208, %kj : i64
                        %v241 = llvm.getelementptr %eigc[%v240] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v239, %v241 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v242 = arith.muli %i, %kk : i64
                    %v243 = arith.muli %i, %hk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v244 = arith.addi %v243, %kj : i64
                        %v245 = arith.addi %v157, %v244 : i64
                        %v246 = llvm.getelementptr %q[%v245] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v247 = llvm.load %v246 : !llvm.ptr -> f32
                        %v248 = arith.addi %v242, %kj : i64
                        %v249 = llvm.getelementptr %egc[%v248] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v250 = llvm.load %v249 : !llvm.ptr -> f32
                        %v251 = arith.mulf %v247, %v250 : f32
                        %v252 = arith.addi %v242, %kj : i64
                        %v253 = llvm.getelementptr %qg[%v252] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v251, %v253 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v254 = arith.muli %i, %kk : i64
                    %v255 = arith.muli %i, %hk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v256 = arith.addi %v255, %kj : i64
                        %v257 = arith.addi %v157, %v256 : i64
                        %v258 = llvm.getelementptr %k[%v257] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v259 = llvm.load %v258 : !llvm.ptr -> f32
                        %v260 = arith.addi %v254, %kj : i64
                        %v261 = llvm.getelementptr %eigc[%v260] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v262 = llvm.load %v261 : !llvm.ptr -> f32
                        %v263 = arith.mulf %v259, %v262 : f32
                        %v264 = arith.addi %v254, %kj : i64
                        %v265 = llvm.getelementptr %ku[%v264] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v263, %v265 : f32, !llvm.ptr
                    }
                }
                // dA = tril(scale * do . v^T)  (2x2 blocks, j<=i; (i,i+1) stored 0)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %i step %two : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %acc:4 = scf.for %kk_ = %zero to %vv step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f) -> (f32, f32, f32, f32) : i64 {
                            %v266 = arith.muli %i, %hv : i64
                            %v267 = arith.addi %v266, %kk_ : i64
                            %v268 = arith.addi %v159, %v267 : i64
                            %v269 = llvm.getelementptr %do[%v268] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v270 = llvm.load %v269 : !llvm.ptr -> f32
                            %v271 = arith.muli %i1, %hv : i64
                            %v272 = arith.addi %v271, %kk_ : i64
                            %v273 = arith.addi %v159, %v272 : i64
                            %v274 = llvm.getelementptr %do[%v273] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v275 = llvm.load %v274 : !llvm.ptr -> f32
                            %v276 = arith.muli %j, %hv : i64
                            %v277 = arith.addi %v276, %kk_ : i64
                            %v278 = arith.addi %v159, %v277 : i64
                            %v279 = llvm.getelementptr %v[%v278] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v280 = llvm.load %v279 : !llvm.ptr -> f32
                            %v281 = arith.muli %j1, %hv : i64
                            %v282 = arith.addi %v281, %kk_ : i64
                            %v283 = arith.addi %v159, %v282 : i64
                            %v284 = llvm.getelementptr %v[%v283] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v285 = llvm.load %v284 : !llvm.ptr -> f32
                            %v286 = llvm.intr.fma(%v270, %v280, %a0) : (f32, f32, f32) -> f32
                            %v287 = llvm.intr.fma(%v270, %v285, %a1) : (f32, f32, f32) -> f32
                            %v288 = llvm.intr.fma(%v275, %v280, %a2) : (f32, f32, f32) -> f32
                            %v289 = llvm.intr.fma(%v275, %v285, %a3) : (f32, f32, f32) -> f32
                            scf.yield %v286, %v287, %v288, %v289 : f32, f32, f32, f32
                        }
                        %v290 = arith.mulf %acc#0, %scale : f32
                        %v291 = arith.muli %i, %c : i64
                        %v292 = arith.addi %v291, %j : i64
                        %v293 = llvm.getelementptr %dA[%v292] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v290, %v293 : f32, !llvm.ptr
                        %v294 = arith.mulf %acc#1, %scale : f32
                        %v295 = arith.muli %i, %c : i64
                        %v296 = arith.addi %v295, %j1 : i64
                        %v297 = llvm.getelementptr %dA[%v296] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v294, %v297 : f32, !llvm.ptr
                        %v298 = arith.mulf %acc#2, %scale : f32
                        %v299 = arith.muli %i1, %c : i64
                        %v300 = arith.addi %v299, %j : i64
                        %v301 = llvm.getelementptr %dA[%v300] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v298, %v301 : f32, !llvm.ptr
                        %v302 = arith.mulf %acc#3, %scale : f32
                        %v303 = arith.muli %i1, %c : i64
                        %v304 = arith.addi %v303, %j1 : i64
                        %v305 = llvm.getelementptr %dA[%v304] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v302, %v305 : f32, !llvm.ptr
                    }
                    %accd:3 = scf.for %kk_ = %zero to %vv step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f) -> (f32, f32, f32) : i64 {
                        %v306 = arith.muli %i, %hv : i64
                        %v307 = arith.addi %v306, %kk_ : i64
                        %v308 = arith.addi %v159, %v307 : i64
                        %v309 = llvm.getelementptr %do[%v308] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v310 = llvm.load %v309 : !llvm.ptr -> f32
                        %v311 = arith.muli %i1, %hv : i64
                        %v312 = arith.addi %v311, %kk_ : i64
                        %v313 = arith.addi %v159, %v312 : i64
                        %v314 = llvm.getelementptr %do[%v313] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v315 = llvm.load %v314 : !llvm.ptr -> f32
                        %v316 = arith.muli %i, %hv : i64
                        %v317 = arith.addi %v316, %kk_ : i64
                        %v318 = arith.addi %v159, %v317 : i64
                        %v319 = llvm.getelementptr %v[%v318] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v320 = llvm.load %v319 : !llvm.ptr -> f32
                        %v321 = arith.muli %i1, %hv : i64
                        %v322 = arith.addi %v321, %kk_ : i64
                        %v323 = arith.addi %v159, %v322 : i64
                        %v324 = llvm.getelementptr %v[%v323] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v325 = llvm.load %v324 : !llvm.ptr -> f32
                        %v326 = llvm.intr.fma(%v310, %v320, %a0) : (f32, f32, f32) -> f32
                        %v327 = llvm.intr.fma(%v315, %v320, %a1) : (f32, f32, f32) -> f32
                        %v328 = llvm.intr.fma(%v315, %v325, %a2) : (f32, f32, f32) -> f32
                        scf.yield %v326, %v327, %v328 : f32, f32, f32
                    }
                    %v329 = arith.muli %i, %c : i64
                    %v330 = arith.mulf %accd#0, %scale : f32
                    %v331 = arith.addi %v329, %i : i64
                    %v332 = llvm.getelementptr %dA[%v331] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v330, %v332 : f32, !llvm.ptr
                    %v333 = arith.mulf %accd#1, %scale : f32
                    %v334 = arith.addi %v329, %c : i64
                    %v335 = arith.addi %v334, %i : i64
                    %v336 = llvm.getelementptr %dA[%v335] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v333, %v336 : f32, !llvm.ptr
                    %v337 = arith.mulf %accd#2, %scale : f32
                    %v338 = arith.addi %v329, %c : i64
                    %v339 = arith.addi %v338, %i1 : i64
                    %v340 = llvm.getelementptr %dA[%v339] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v337, %v340 : f32, !llvm.ptr
                    %v341 = arith.addi %v329, %i1 : i64
                    %v342 = llvm.getelementptr %dA[%v341] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %zero_f, %v342 : f32, !llvm.ptr
                }
                // A = tril(scale * qg . ku^T)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %i step %two : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %acc:4 = scf.for %kk_ = %zero to %kk step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f) -> (f32, f32, f32, f32) : i64 {
                            %v343 = arith.muli %i, %kk : i64
                            %v344 = arith.addi %v343, %kk_ : i64
                            %v345 = llvm.getelementptr %qg[%v344] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v346 = llvm.load %v345 : !llvm.ptr -> f32
                            %v347 = arith.muli %i1, %kk : i64
                            %v348 = arith.addi %v347, %kk_ : i64
                            %v349 = llvm.getelementptr %qg[%v348] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v350 = llvm.load %v349 : !llvm.ptr -> f32
                            %v351 = arith.muli %j, %kk : i64
                            %v352 = arith.addi %v351, %kk_ : i64
                            %v353 = llvm.getelementptr %ku[%v352] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v354 = llvm.load %v353 : !llvm.ptr -> f32
                            %v355 = arith.muli %j1, %kk : i64
                            %v356 = arith.addi %v355, %kk_ : i64
                            %v357 = llvm.getelementptr %ku[%v356] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v358 = llvm.load %v357 : !llvm.ptr -> f32
                            %v359 = llvm.intr.fma(%v346, %v354, %a0) : (f32, f32, f32) -> f32
                            %v360 = llvm.intr.fma(%v346, %v358, %a1) : (f32, f32, f32) -> f32
                            %v361 = llvm.intr.fma(%v350, %v354, %a2) : (f32, f32, f32) -> f32
                            %v362 = llvm.intr.fma(%v350, %v358, %a3) : (f32, f32, f32) -> f32
                            scf.yield %v359, %v360, %v361, %v362 : f32, f32, f32, f32
                        }
                        %v363 = arith.mulf %acc#0, %scale : f32
                        %v364 = arith.muli %i, %c : i64
                        %v365 = arith.addi %v364, %j : i64
                        %v366 = llvm.getelementptr %A[%v365] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v363, %v366 : f32, !llvm.ptr
                        %v367 = arith.mulf %acc#1, %scale : f32
                        %v368 = arith.muli %i, %c : i64
                        %v369 = arith.addi %v368, %j1 : i64
                        %v370 = llvm.getelementptr %A[%v369] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v367, %v370 : f32, !llvm.ptr
                        %v371 = arith.mulf %acc#2, %scale : f32
                        %v372 = arith.muli %i1, %c : i64
                        %v373 = arith.addi %v372, %j : i64
                        %v374 = llvm.getelementptr %A[%v373] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v371, %v374 : f32, !llvm.ptr
                        %v375 = arith.mulf %acc#3, %scale : f32
                        %v376 = arith.muli %i1, %c : i64
                        %v377 = arith.addi %v376, %j1 : i64
                        %v378 = llvm.getelementptr %A[%v377] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v375, %v378 : f32, !llvm.ptr
                    }
                    %accd:3 = scf.for %kk_ = %zero to %kk step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f) -> (f32, f32, f32) : i64 {
                        %v379 = arith.muli %i, %kk : i64
                        %v380 = arith.addi %v379, %kk_ : i64
                        %v381 = llvm.getelementptr %qg[%v380] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v382 = llvm.load %v381 : !llvm.ptr -> f32
                        %v383 = arith.muli %i1, %kk : i64
                        %v384 = arith.addi %v383, %kk_ : i64
                        %v385 = llvm.getelementptr %qg[%v384] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v386 = llvm.load %v385 : !llvm.ptr -> f32
                        %v387 = arith.muli %i, %kk : i64
                        %v388 = arith.addi %v387, %kk_ : i64
                        %v389 = llvm.getelementptr %ku[%v388] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v390 = llvm.load %v389 : !llvm.ptr -> f32
                        %v391 = arith.muli %i1, %kk : i64
                        %v392 = arith.addi %v391, %kk_ : i64
                        %v393 = llvm.getelementptr %ku[%v392] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v394 = llvm.load %v393 : !llvm.ptr -> f32
                        %v395 = llvm.intr.fma(%v382, %v390, %a0) : (f32, f32, f32) -> f32
                        %v396 = llvm.intr.fma(%v386, %v390, %a1) : (f32, f32, f32) -> f32
                        %v397 = llvm.intr.fma(%v386, %v394, %a2) : (f32, f32, f32) -> f32
                        scf.yield %v395, %v396, %v397 : f32, f32, f32
                    }
                    %v398 = arith.muli %i, %c : i64
                    %v399 = arith.mulf %accd#0, %scale : f32
                    %v400 = arith.addi %v398, %i : i64
                    %v401 = llvm.getelementptr %A[%v400] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v399, %v401 : f32, !llvm.ptr
                    %v402 = arith.mulf %accd#1, %scale : f32
                    %v403 = arith.addi %v398, %c : i64
                    %v404 = arith.addi %v403, %i : i64
                    %v405 = llvm.getelementptr %A[%v404] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v402, %v405 : f32, !llvm.ptr
                    %v406 = arith.mulf %accd#2, %scale : f32
                    %v407 = arith.addi %v398, %c : i64
                    %v408 = arith.addi %v407, %i1 : i64
                    %v409 = llvm.getelementptr %A[%v408] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v406, %v409 : f32, !llvm.ptr
                    %v410 = arith.addi %v398, %i1 : i64
                    %v411 = llvm.getelementptr %A[%v410] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %zero_f, %v411 : f32, !llvm.ptr
                }
                scf.for %kj = %zero to %kk step %one : i64 {
                    %v412 = arith.addi %gl_base, %kj : i64
                    %v413 = llvm.getelementptr %egc[%v412] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %v414 = llvm.load %v413 : !llvm.ptr -> f32
                    scf.for %vj = %zero to %vv step %one : i64 {
                        %v415 = arith.muli %kj, %vv : i64
                        %v416 = arith.addi %v415, %vj : i64
                        %v417 = arith.addi %dhc_base, %v416 : i64
                        %v418 = llvm.getelementptr %dhout[%v417] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v419 = llvm.load %v418 : !llvm.ptr -> f32
                        %v420 = arith.mulf %v414, %v419 : f32
                        %v421 = llvm.getelementptr %dhd[%v416] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v420, %v421 : f32, !llvm.ptr
                    }
                }
                // dkint = eigc * (v . dhd^T)  2x2
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %kk step %two : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %acc:4 = scf.for %kk_ = %zero to %vv step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f) -> (f32, f32, f32, f32) : i64 {
                            %v422 = arith.muli %i, %hv : i64
                            %v423 = arith.addi %v422, %kk_ : i64
                            %v424 = arith.addi %v159, %v423 : i64
                            %v425 = llvm.getelementptr %v[%v424] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v426 = llvm.load %v425 : !llvm.ptr -> f32
                            %v427 = arith.muli %i1, %hv : i64
                            %v428 = arith.addi %v427, %kk_ : i64
                            %v429 = arith.addi %v159, %v428 : i64
                            %v430 = llvm.getelementptr %v[%v429] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v431 = llvm.load %v430 : !llvm.ptr -> f32
                            %v432 = arith.muli %j, %vv : i64
                            %v433 = arith.addi %v432, %kk_ : i64
                            %v434 = llvm.getelementptr %dhd[%v433] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v435 = llvm.load %v434 : !llvm.ptr -> f32
                            %v436 = arith.muli %j1, %vv : i64
                            %v437 = arith.addi %v436, %kk_ : i64
                            %v438 = llvm.getelementptr %dhd[%v437] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v439 = llvm.load %v438 : !llvm.ptr -> f32
                            %v440 = llvm.intr.fma(%v426, %v435, %a0) : (f32, f32, f32) -> f32
                            %v441 = llvm.intr.fma(%v426, %v439, %a1) : (f32, f32, f32) -> f32
                            %v442 = llvm.intr.fma(%v431, %v435, %a2) : (f32, f32, f32) -> f32
                            %v443 = llvm.intr.fma(%v431, %v439, %a3) : (f32, f32, f32) -> f32
                            scf.yield %v440, %v441, %v442, %v443 : f32, f32, f32, f32
                        }
                        %v444 = arith.muli %i, %kk : i64
                        %v445 = arith.addi %v444, %j : i64
                        %v446 = llvm.getelementptr %eigc[%v445] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v447 = llvm.load %v446 : !llvm.ptr -> f32
                        %v448 = arith.mulf %acc#0, %v447 : f32
                        %v449 = arith.muli %i, %kk : i64
                        %v450 = arith.addi %v449, %j : i64
                        %v451 = llvm.getelementptr %dkint[%v450] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v448, %v451 : f32, !llvm.ptr
                        %v452 = arith.muli %i, %kk : i64
                        %v453 = arith.addi %v452, %j1 : i64
                        %v454 = llvm.getelementptr %eigc[%v453] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v455 = llvm.load %v454 : !llvm.ptr -> f32
                        %v456 = arith.mulf %acc#1, %v455 : f32
                        %v457 = arith.muli %i, %kk : i64
                        %v458 = arith.addi %v457, %j1 : i64
                        %v459 = llvm.getelementptr %dkint[%v458] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v456, %v459 : f32, !llvm.ptr
                        %v460 = arith.muli %i1, %kk : i64
                        %v461 = arith.addi %v460, %j : i64
                        %v462 = llvm.getelementptr %eigc[%v461] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v463 = llvm.load %v462 : !llvm.ptr -> f32
                        %v464 = arith.mulf %acc#2, %v463 : f32
                        %v465 = arith.muli %i1, %kk : i64
                        %v466 = arith.addi %v465, %j : i64
                        %v467 = llvm.getelementptr %dkint[%v466] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v464, %v467 : f32, !llvm.ptr
                        %v468 = arith.muli %i1, %kk : i64
                        %v469 = arith.addi %v468, %j1 : i64
                        %v470 = llvm.getelementptr %eigc[%v469] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v471 = llvm.load %v470 : !llvm.ptr -> f32
                        %v472 = arith.mulf %acc#3, %v471 : f32
                        %v473 = arith.muli %i1, %kk : i64
                        %v474 = arith.addi %v473, %j1 : i64
                        %v475 = llvm.getelementptr %dkint[%v474] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v472, %v475 : f32, !llvm.ptr
                    }
                }
                // dq_inter = scale*egc*(do.h^T)  2x2
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %kk step %two : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %acc:4 = scf.for %kk_ = %zero to %vv step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f) -> (f32, f32, f32, f32) : i64 {
                            %v476 = arith.muli %i, %hv : i64
                            %v477 = arith.addi %v476, %kk_ : i64
                            %v478 = arith.addi %v159, %v477 : i64
                            %v479 = llvm.getelementptr %do[%v478] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v480 = llvm.load %v479 : !llvm.ptr -> f32
                            %v481 = arith.muli %i1, %hv : i64
                            %v482 = arith.addi %v481, %kk_ : i64
                            %v483 = arith.addi %v159, %v482 : i64
                            %v484 = llvm.getelementptr %do[%v483] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v485 = llvm.load %v484 : !llvm.ptr -> f32
                            %v486 = arith.muli %j, %vv : i64
                            %v487 = arith.addi %v486, %kk_ : i64
                            %v488 = arith.addi %hc_base, %v487 : i64
                            %v489 = llvm.getelementptr %h[%v488] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v490 = llvm.load %v489 : !llvm.ptr -> f32
                            %v491 = arith.muli %j1, %vv : i64
                            %v492 = arith.addi %v491, %kk_ : i64
                            %v493 = arith.addi %hc_base, %v492 : i64
                            %v494 = llvm.getelementptr %h[%v493] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v495 = llvm.load %v494 : !llvm.ptr -> f32
                            %v496 = llvm.intr.fma(%v480, %v490, %a0) : (f32, f32, f32) -> f32
                            %v497 = llvm.intr.fma(%v480, %v495, %a1) : (f32, f32, f32) -> f32
                            %v498 = llvm.intr.fma(%v485, %v490, %a2) : (f32, f32, f32) -> f32
                            %v499 = llvm.intr.fma(%v485, %v495, %a3) : (f32, f32, f32) -> f32
                            scf.yield %v496, %v497, %v498, %v499 : f32, f32, f32, f32
                        }
                        %v500 = arith.mulf %acc#0, %scale : f32
                        %v501 = arith.muli %i, %kk : i64
                        %v502 = arith.addi %v501, %j : i64
                        %v503 = llvm.getelementptr %egc[%v502] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v504 = llvm.load %v503 : !llvm.ptr -> f32
                        %v505 = arith.mulf %v500, %v504 : f32
                        %v506 = arith.muli %i, %kk : i64
                        %v507 = arith.addi %v506, %j : i64
                        %v508 = llvm.getelementptr %dqi[%v507] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v505, %v508 : f32, !llvm.ptr
                        %v509 = arith.mulf %acc#1, %scale : f32
                        %v510 = arith.muli %i, %kk : i64
                        %v511 = arith.addi %v510, %j1 : i64
                        %v512 = llvm.getelementptr %egc[%v511] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v513 = llvm.load %v512 : !llvm.ptr -> f32
                        %v514 = arith.mulf %v509, %v513 : f32
                        %v515 = arith.muli %i, %kk : i64
                        %v516 = arith.addi %v515, %j1 : i64
                        %v517 = llvm.getelementptr %dqi[%v516] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v514, %v517 : f32, !llvm.ptr
                        %v518 = arith.mulf %acc#2, %scale : f32
                        %v519 = arith.muli %i1, %kk : i64
                        %v520 = arith.addi %v519, %j : i64
                        %v521 = llvm.getelementptr %egc[%v520] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v522 = llvm.load %v521 : !llvm.ptr -> f32
                        %v523 = arith.mulf %v518, %v522 : f32
                        %v524 = arith.muli %i1, %kk : i64
                        %v525 = arith.addi %v524, %j : i64
                        %v526 = llvm.getelementptr %dqi[%v525] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v523, %v526 : f32, !llvm.ptr
                        %v527 = arith.mulf %acc#3, %scale : f32
                        %v528 = arith.muli %i1, %kk : i64
                        %v529 = arith.addi %v528, %j1 : i64
                        %v530 = llvm.getelementptr %egc[%v529] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v531 = llvm.load %v530 : !llvm.ptr -> f32
                        %v532 = arith.mulf %v527, %v531 : f32
                        %v533 = arith.muli %i1, %kk : i64
                        %v534 = arith.addi %v533, %j1 : i64
                        %v535 = llvm.getelementptr %dqi[%v534] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v532, %v535 : f32, !llvm.ptr
                    }
                }
                // dq = egc*(dA.ku) + dq_inter ; dqi and out (2x2, inner j<=i+1 via block bound)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %kk step %two : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %v536 = arith.addi %i, %two : i64
                        %acc:4 = scf.for %kk_ = %zero to %v536 step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f) -> (f32, f32, f32, f32) : i64 {
                            %v537 = arith.muli %i, %c : i64
                            %v538 = arith.addi %v537, %kk_ : i64
                            %v539 = llvm.getelementptr %dA[%v538] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v540 = llvm.load %v539 : !llvm.ptr -> f32
                            %v541 = arith.muli %i1, %c : i64
                            %v542 = arith.addi %v541, %kk_ : i64
                            %v543 = llvm.getelementptr %dA[%v542] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v544 = llvm.load %v543 : !llvm.ptr -> f32
                            %v545 = arith.muli %kk_, %kk : i64
                            %v546 = arith.addi %v545, %j : i64
                            %v547 = llvm.getelementptr %ku[%v546] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v548 = llvm.load %v547 : !llvm.ptr -> f32
                            %v549 = arith.muli %kk_, %kk : i64
                            %v550 = arith.addi %v549, %j1 : i64
                            %v551 = llvm.getelementptr %ku[%v550] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v552 = llvm.load %v551 : !llvm.ptr -> f32
                            %v553 = llvm.intr.fma(%v540, %v548, %a0) : (f32, f32, f32) -> f32
                            %v554 = llvm.intr.fma(%v540, %v552, %a1) : (f32, f32, f32) -> f32
                            %v555 = llvm.intr.fma(%v544, %v548, %a2) : (f32, f32, f32) -> f32
                            %v556 = llvm.intr.fma(%v544, %v552, %a3) : (f32, f32, f32) -> f32
                            scf.yield %v553, %v554, %v555, %v556 : f32, f32, f32, f32
                        }
                        %v557 = arith.muli %i, %kk : i64
                        %v558 = arith.addi %v557, %j : i64
                        %v559 = llvm.getelementptr %egc[%v558] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v560 = llvm.load %v559 : !llvm.ptr -> f32
                        %v561 = arith.mulf %acc#0, %v560 : f32
                        %v562 = arith.muli %i, %kk : i64
                        %v563 = arith.addi %v562, %j : i64
                        %v564 = llvm.getelementptr %dqi[%v563] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v565 = llvm.load %v564 : !llvm.ptr -> f32
                        %v566 = arith.addf %v561, %v565 : f32
                        %v567 = arith.muli %i, %kk : i64
                        %v568 = arith.addi %v567, %j : i64
                        %v569 = llvm.getelementptr %dqi[%v568] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v566, %v569 : f32, !llvm.ptr
                        %v570 = arith.muli %i, %hk : i64
                        %v571 = arith.addi %v570, %j : i64
                        %v572 = arith.addi %v157, %v571 : i64
                        %v573 = llvm.getelementptr %out[%v572] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v566, %v573 : f32, !llvm.ptr
                        %v574 = arith.muli %i, %kk : i64
                        %v575 = arith.addi %v574, %j1 : i64
                        %v576 = llvm.getelementptr %egc[%v575] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v577 = llvm.load %v576 : !llvm.ptr -> f32
                        %v578 = arith.mulf %acc#1, %v577 : f32
                        %v579 = arith.muli %i, %kk : i64
                        %v580 = arith.addi %v579, %j1 : i64
                        %v581 = llvm.getelementptr %dqi[%v580] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v582 = llvm.load %v581 : !llvm.ptr -> f32
                        %v583 = arith.addf %v578, %v582 : f32
                        %v584 = arith.muli %i, %kk : i64
                        %v585 = arith.addi %v584, %j1 : i64
                        %v586 = llvm.getelementptr %dqi[%v585] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v583, %v586 : f32, !llvm.ptr
                        %v587 = arith.muli %i, %hk : i64
                        %v588 = arith.addi %v587, %j1 : i64
                        %v589 = arith.addi %v157, %v588 : i64
                        %v590 = llvm.getelementptr %out[%v589] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v583, %v590 : f32, !llvm.ptr
                        %v591 = arith.muli %i1, %kk : i64
                        %v592 = arith.addi %v591, %j : i64
                        %v593 = llvm.getelementptr %egc[%v592] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v594 = llvm.load %v593 : !llvm.ptr -> f32
                        %v595 = arith.mulf %acc#2, %v594 : f32
                        %v596 = arith.muli %i1, %kk : i64
                        %v597 = arith.addi %v596, %j : i64
                        %v598 = llvm.getelementptr %dqi[%v597] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v599 = llvm.load %v598 : !llvm.ptr -> f32
                        %v600 = arith.addf %v595, %v599 : f32
                        %v601 = arith.muli %i1, %kk : i64
                        %v602 = arith.addi %v601, %j : i64
                        %v603 = llvm.getelementptr %dqi[%v602] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v600, %v603 : f32, !llvm.ptr
                        %v604 = arith.muli %i1, %hk : i64
                        %v605 = arith.addi %v604, %j : i64
                        %v606 = arith.addi %v157, %v605 : i64
                        %v607 = llvm.getelementptr %out[%v606] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v600, %v607 : f32, !llvm.ptr
                        %v608 = arith.muli %i1, %kk : i64
                        %v609 = arith.addi %v608, %j1 : i64
                        %v610 = llvm.getelementptr %egc[%v609] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v611 = llvm.load %v610 : !llvm.ptr -> f32
                        %v612 = arith.mulf %acc#3, %v611 : f32
                        %v613 = arith.muli %i1, %kk : i64
                        %v614 = arith.addi %v613, %j1 : i64
                        %v615 = llvm.getelementptr %dqi[%v614] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v616 = llvm.load %v615 : !llvm.ptr -> f32
                        %v617 = arith.addf %v612, %v616 : f32
                        %v618 = arith.muli %i1, %kk : i64
                        %v619 = arith.addi %v618, %j1 : i64
                        %v620 = llvm.getelementptr %dqi[%v619] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v617, %v620 : f32, !llvm.ptr
                        %v621 = arith.muli %i1, %hk : i64
                        %v622 = arith.addi %v621, %j1 : i64
                        %v623 = arith.addi %v157, %v622 : i64
                        %v624 = llvm.getelementptr %out[%v623] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v617, %v624 : f32, !llvm.ptr
                    }
                }
                // dk = eigc*(dA^T.qg) + dkint ; dki and out (2x2, inner i>=j)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %kk step %two : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %acc:4 = scf.for %kk_ = %i to %c step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f) -> (f32, f32, f32, f32) : i64 {
                            %v625 = arith.muli %kk_, %c : i64
                            %v626 = arith.addi %v625, %i : i64
                            %v627 = llvm.getelementptr %dA[%v626] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v628 = llvm.load %v627 : !llvm.ptr -> f32
                            %v629 = arith.muli %kk_, %c : i64
                            %v630 = arith.addi %v629, %i1 : i64
                            %v631 = llvm.getelementptr %dA[%v630] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v632 = llvm.load %v631 : !llvm.ptr -> f32
                            %v633 = arith.muli %kk_, %kk : i64
                            %v634 = arith.addi %v633, %j : i64
                            %v635 = llvm.getelementptr %qg[%v634] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v636 = llvm.load %v635 : !llvm.ptr -> f32
                            %v637 = arith.muli %kk_, %kk : i64
                            %v638 = arith.addi %v637, %j1 : i64
                            %v639 = llvm.getelementptr %qg[%v638] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v640 = llvm.load %v639 : !llvm.ptr -> f32
                            %v641 = llvm.intr.fma(%v628, %v636, %a0) : (f32, f32, f32) -> f32
                            %v642 = llvm.intr.fma(%v628, %v640, %a1) : (f32, f32, f32) -> f32
                            %v643 = llvm.intr.fma(%v632, %v636, %a2) : (f32, f32, f32) -> f32
                            %v644 = llvm.intr.fma(%v632, %v640, %a3) : (f32, f32, f32) -> f32
                            scf.yield %v641, %v642, %v643, %v644 : f32, f32, f32, f32
                        }
                        %v645 = arith.muli %i, %kk : i64
                        %v646 = arith.addi %v645, %j : i64
                        %v647 = llvm.getelementptr %eigc[%v646] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v648 = llvm.load %v647 : !llvm.ptr -> f32
                        %v649 = arith.mulf %acc#0, %v648 : f32
                        %v650 = arith.muli %i, %kk : i64
                        %v651 = arith.addi %v650, %j : i64
                        %v652 = llvm.getelementptr %dkint[%v651] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v653 = llvm.load %v652 : !llvm.ptr -> f32
                        %v654 = arith.addf %v649, %v653 : f32
                        %v655 = arith.muli %i, %kk : i64
                        %v656 = arith.addi %v655, %j : i64
                        %v657 = llvm.getelementptr %dki[%v656] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v654, %v657 : f32, !llvm.ptr
                        %v658 = arith.muli %i, %hk : i64
                        %v659 = arith.addi %v658, %j : i64
                        %v660 = arith.addi %v157, %v659 : i64
                        %v661 = arith.addi %dk_base, %v660 : i64
                        %v662 = llvm.getelementptr %out[%v661] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v654, %v662 : f32, !llvm.ptr
                        %v663 = arith.muli %i, %kk : i64
                        %v664 = arith.addi %v663, %j1 : i64
                        %v665 = llvm.getelementptr %eigc[%v664] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v666 = llvm.load %v665 : !llvm.ptr -> f32
                        %v667 = arith.mulf %acc#1, %v666 : f32
                        %v668 = arith.muli %i, %kk : i64
                        %v669 = arith.addi %v668, %j1 : i64
                        %v670 = llvm.getelementptr %dkint[%v669] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v671 = llvm.load %v670 : !llvm.ptr -> f32
                        %v672 = arith.addf %v667, %v671 : f32
                        %v673 = arith.muli %i, %kk : i64
                        %v674 = arith.addi %v673, %j1 : i64
                        %v675 = llvm.getelementptr %dki[%v674] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v672, %v675 : f32, !llvm.ptr
                        %v676 = arith.muli %i, %hk : i64
                        %v677 = arith.addi %v676, %j1 : i64
                        %v678 = arith.addi %v157, %v677 : i64
                        %v679 = arith.addi %dk_base, %v678 : i64
                        %v680 = llvm.getelementptr %out[%v679] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v672, %v680 : f32, !llvm.ptr
                        %v681 = arith.muli %i1, %kk : i64
                        %v682 = arith.addi %v681, %j : i64
                        %v683 = llvm.getelementptr %eigc[%v682] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v684 = llvm.load %v683 : !llvm.ptr -> f32
                        %v685 = arith.mulf %acc#2, %v684 : f32
                        %v686 = arith.muli %i1, %kk : i64
                        %v687 = arith.addi %v686, %j : i64
                        %v688 = llvm.getelementptr %dkint[%v687] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v689 = llvm.load %v688 : !llvm.ptr -> f32
                        %v690 = arith.addf %v685, %v689 : f32
                        %v691 = arith.muli %i1, %kk : i64
                        %v692 = arith.addi %v691, %j : i64
                        %v693 = llvm.getelementptr %dki[%v692] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v690, %v693 : f32, !llvm.ptr
                        %v694 = arith.muli %i1, %hk : i64
                        %v695 = arith.addi %v694, %j : i64
                        %v696 = arith.addi %v157, %v695 : i64
                        %v697 = arith.addi %dk_base, %v696 : i64
                        %v698 = llvm.getelementptr %out[%v697] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v690, %v698 : f32, !llvm.ptr
                        %v699 = arith.muli %i1, %kk : i64
                        %v700 = arith.addi %v699, %j1 : i64
                        %v701 = llvm.getelementptr %eigc[%v700] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v702 = llvm.load %v701 : !llvm.ptr -> f32
                        %v703 = arith.mulf %acc#3, %v702 : f32
                        %v704 = arith.muli %i1, %kk : i64
                        %v705 = arith.addi %v704, %j1 : i64
                        %v706 = llvm.getelementptr %dkint[%v705] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v707 = llvm.load %v706 : !llvm.ptr -> f32
                        %v708 = arith.addf %v703, %v707 : f32
                        %v709 = arith.muli %i1, %kk : i64
                        %v710 = arith.addi %v709, %j1 : i64
                        %v711 = llvm.getelementptr %dki[%v710] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v708, %v711 : f32, !llvm.ptr
                        %v712 = arith.muli %i1, %hk : i64
                        %v713 = arith.addi %v712, %j1 : i64
                        %v714 = arith.addi %v157, %v713 : i64
                        %v715 = arith.addi %dk_base, %v714 : i64
                        %v716 = llvm.getelementptr %out[%v715] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v708, %v716 : f32, !llvm.ptr
                    }
                }
                // dv = A^T.do + ku.dhd ; out (2x2, inner j>=i)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %vv step %two : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %acc:4 = scf.for %kk_ = %i to %c step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f) -> (f32, f32, f32, f32) : i64 {
                            %v717 = arith.muli %kk_, %c : i64
                            %v718 = arith.addi %v717, %i : i64
                            %v719 = llvm.getelementptr %A[%v718] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v720 = llvm.load %v719 : !llvm.ptr -> f32
                            %v721 = arith.muli %kk_, %c : i64
                            %v722 = arith.addi %v721, %i1 : i64
                            %v723 = llvm.getelementptr %A[%v722] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v724 = llvm.load %v723 : !llvm.ptr -> f32
                            %v725 = arith.muli %kk_, %hv : i64
                            %v726 = arith.addi %v725, %j : i64
                            %v727 = arith.addi %v159, %v726 : i64
                            %v728 = llvm.getelementptr %do[%v727] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v729 = llvm.load %v728 : !llvm.ptr -> f32
                            %v730 = arith.muli %kk_, %hv : i64
                            %v731 = arith.addi %v730, %j1 : i64
                            %v732 = arith.addi %v159, %v731 : i64
                            %v733 = llvm.getelementptr %do[%v732] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v734 = llvm.load %v733 : !llvm.ptr -> f32
                            %v735 = llvm.intr.fma(%v720, %v729, %a0) : (f32, f32, f32) -> f32
                            %v736 = llvm.intr.fma(%v720, %v734, %a1) : (f32, f32, f32) -> f32
                            %v737 = llvm.intr.fma(%v724, %v729, %a2) : (f32, f32, f32) -> f32
                            %v738 = llvm.intr.fma(%v724, %v734, %a3) : (f32, f32, f32) -> f32
                            scf.yield %v735, %v736, %v737, %v738 : f32, f32, f32, f32
                        }
                        %v739 = arith.muli %i, %hv : i64
                        %v740 = arith.addi %v739, %j : i64
                        %v741 = arith.addi %v159, %v740 : i64
                        %v742 = arith.addi %dv_base, %v741 : i64
                        %v743 = llvm.getelementptr %out[%v742] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#0, %v743 : f32, !llvm.ptr
                        %v744 = arith.muli %i, %hv : i64
                        %v745 = arith.addi %v744, %j1 : i64
                        %v746 = arith.addi %v159, %v745 : i64
                        %v747 = arith.addi %dv_base, %v746 : i64
                        %v748 = llvm.getelementptr %out[%v747] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#1, %v748 : f32, !llvm.ptr
                        %v749 = arith.muli %i1, %hv : i64
                        %v750 = arith.addi %v749, %j : i64
                        %v751 = arith.addi %v159, %v750 : i64
                        %v752 = arith.addi %dv_base, %v751 : i64
                        %v753 = llvm.getelementptr %out[%v752] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#2, %v753 : f32, !llvm.ptr
                        %v754 = arith.muli %i1, %hv : i64
                        %v755 = arith.addi %v754, %j1 : i64
                        %v756 = arith.addi %v159, %v755 : i64
                        %v757 = arith.addi %dv_base, %v756 : i64
                        %v758 = llvm.getelementptr %out[%v757] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#3, %v758 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %vv step %two : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %acc:4 = scf.for %kk_ = %zero to %kk step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f) -> (f32, f32, f32, f32) : i64 {
                            %v759 = arith.muli %i, %kk : i64
                            %v760 = arith.addi %v759, %kk_ : i64
                            %v761 = llvm.getelementptr %ku[%v760] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v762 = llvm.load %v761 : !llvm.ptr -> f32
                            %v763 = arith.muli %i1, %kk : i64
                            %v764 = arith.addi %v763, %kk_ : i64
                            %v765 = llvm.getelementptr %ku[%v764] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v766 = llvm.load %v765 : !llvm.ptr -> f32
                            %v767 = arith.muli %kk_, %vv : i64
                            %v768 = arith.addi %v767, %j : i64
                            %v769 = llvm.getelementptr %dhd[%v768] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v770 = llvm.load %v769 : !llvm.ptr -> f32
                            %v771 = arith.muli %kk_, %vv : i64
                            %v772 = arith.addi %v771, %j1 : i64
                            %v773 = llvm.getelementptr %dhd[%v772] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v774 = llvm.load %v773 : !llvm.ptr -> f32
                            %v775 = llvm.intr.fma(%v762, %v770, %a0) : (f32, f32, f32) -> f32
                            %v776 = llvm.intr.fma(%v762, %v774, %a1) : (f32, f32, f32) -> f32
                            %v777 = llvm.intr.fma(%v766, %v770, %a2) : (f32, f32, f32) -> f32
                            %v778 = llvm.intr.fma(%v766, %v774, %a3) : (f32, f32, f32) -> f32
                            scf.yield %v775, %v776, %v777, %v778 : f32, f32, f32, f32
                        }
                        %v779 = arith.muli %i, %hv : i64
                        %v780 = arith.addi %v779, %j : i64
                        %v781 = arith.addi %v159, %v780 : i64
                        %v782 = arith.addi %dv_base, %v781 : i64
                        %v783 = llvm.getelementptr %out[%v782] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v784 = llvm.load %v783 : !llvm.ptr -> f32
                        %v785 = arith.addf %acc#0, %v784 : f32
                        %v786 = arith.muli %i, %hv : i64
                        %v787 = arith.addi %v786, %j : i64
                        %v788 = arith.addi %v159, %v787 : i64
                        %v789 = arith.addi %dv_base, %v788 : i64
                        %v790 = llvm.getelementptr %out[%v789] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v785, %v790 : f32, !llvm.ptr
                        %v791 = arith.muli %i, %hv : i64
                        %v792 = arith.addi %v791, %j1 : i64
                        %v793 = arith.addi %v159, %v792 : i64
                        %v794 = arith.addi %dv_base, %v793 : i64
                        %v795 = llvm.getelementptr %out[%v794] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v796 = llvm.load %v795 : !llvm.ptr -> f32
                        %v797 = arith.addf %acc#1, %v796 : f32
                        %v798 = arith.muli %i, %hv : i64
                        %v799 = arith.addi %v798, %j1 : i64
                        %v800 = arith.addi %v159, %v799 : i64
                        %v801 = arith.addi %dv_base, %v800 : i64
                        %v802 = llvm.getelementptr %out[%v801] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v797, %v802 : f32, !llvm.ptr
                        %v803 = arith.muli %i1, %hv : i64
                        %v804 = arith.addi %v803, %j : i64
                        %v805 = arith.addi %v159, %v804 : i64
                        %v806 = arith.addi %dv_base, %v805 : i64
                        %v807 = llvm.getelementptr %out[%v806] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v808 = llvm.load %v807 : !llvm.ptr -> f32
                        %v809 = arith.addf %acc#2, %v808 : f32
                        %v810 = arith.muli %i1, %hv : i64
                        %v811 = arith.addi %v810, %j : i64
                        %v812 = arith.addi %v159, %v811 : i64
                        %v813 = arith.addi %dv_base, %v812 : i64
                        %v814 = llvm.getelementptr %out[%v813] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v809, %v814 : f32, !llvm.ptr
                        %v815 = arith.muli %i1, %hv : i64
                        %v816 = arith.addi %v815, %j1 : i64
                        %v817 = arith.addi %v159, %v816 : i64
                        %v818 = arith.addi %dv_base, %v817 : i64
                        %v819 = llvm.getelementptr %out[%v818] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v820 = llvm.load %v819 : !llvm.ptr -> f32
                        %v821 = arith.addf %acc#3, %v820 : f32
                        %v822 = arith.muli %i1, %hv : i64
                        %v823 = arith.addi %v822, %j1 : i64
                        %v824 = arith.addi %v159, %v823 : i64
                        %v825 = arith.addi %dv_base, %v824 : i64
                        %v826 = llvm.getelementptr %out[%v825] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v821, %v826 : f32, !llvm.ptr
                    }
                }
                // dg = reverse cumsum over i of (q*dq - k*dk) + inter corrections at i=C-1
                scf.for %kj = %zero to %kk step %one : i64 {
                    %v827 = arith.addi %gl_base, %kj : i64
                    %v828 = llvm.getelementptr %egc[%v827] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %v829 = llvm.load %v828 : !llvm.ptr -> f32
                    %hv_ = scf.for %vj = %zero to %vv step %one iter_args(%a = %zero_f) -> f32 : i64 {
                        %v830 = arith.muli %kj, %vv : i64
                        %v831 = arith.addi %v830, %vj : i64
                        %v832 = arith.addi %hc_base, %v831 : i64
                        %v833 = llvm.getelementptr %h[%v832] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v834 = llvm.load %v833 : !llvm.ptr -> f32
                        %v835 = arith.addi %dhc_base, %v831 : i64
                        %v836 = llvm.getelementptr %dhout[%v835] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v837 = llvm.load %v836 : !llvm.ptr -> f32
                        %v838 = arith.mulf %v834, %v837 : f32
                        %v839 = arith.addf %a, %v838 : f32
                        scf.yield %v839 : f32
                    }
                    %v840 = arith.mulf %v829, %hv_ : f32
                    %c2 = scf.for %i = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
                        %v841 = arith.muli %i, %hk : i64
                        %v842 = arith.addi %v841, %kj : i64
                        %v843 = arith.addi %v157, %v842 : i64
                        %v844 = llvm.getelementptr %k[%v843] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v845 = llvm.load %v844 : !llvm.ptr -> f32
                        %v846 = arith.muli %i, %kk : i64
                        %v847 = arith.addi %v846, %kj : i64
                        %v848 = llvm.getelementptr %dkint[%v847] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v849 = llvm.load %v848 : !llvm.ptr -> f32
                        %v850 = arith.mulf %v845, %v849 : f32
                        %v851 = arith.addf %a, %v850 : f32
                        scf.yield %v851 : f32
                    }
                    %v852 = arith.addf %v840, %c2 : f32
                    %dgr = scf.for %i = %zero to %c step %one iter_args(%acc = %v852) -> f32 : i64 {
                        %v853 = arith.subi %c, %one : i64
                        %v854 = arith.subi %v853, %i : i64
                        %v855 = arith.muli %v854, %kk : i64
                        %v856 = arith.muli %v854, %hk : i64
                        %v857 = arith.addi %v856, %kj : i64
                        %v858 = arith.addi %v157, %v857 : i64
                        %v859 = llvm.getelementptr %q[%v858] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v860 = llvm.load %v859 : !llvm.ptr -> f32
                        %v861 = arith.addi %v856, %kj : i64
                        %v862 = arith.addi %v157, %v861 : i64
                        %v863 = llvm.getelementptr %k[%v862] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v864 = llvm.load %v863 : !llvm.ptr -> f32
                        %v865 = arith.addi %v855, %kj : i64
                        %v866 = llvm.getelementptr %dqi[%v865] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v867 = llvm.load %v866 : !llvm.ptr -> f32
                        %v868 = arith.mulf %v860, %v867 : f32
                        %v869 = arith.addi %v855, %kj : i64
                        %v870 = llvm.getelementptr %dki[%v869] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v871 = llvm.load %v870 : !llvm.ptr -> f32
                        %v872 = arith.mulf %v864, %v871 : f32
                        %v873 = arith.subf %v868, %v872 : f32
                        %v874 = arith.addf %acc, %v873 : f32
                        %v875 = arith.addi %v856, %kj : i64
                        %v876 = arith.addi %v157, %v875 : i64
                        %v877 = arith.addi %dg_base, %v876 : i64
                        %v878 = llvm.getelementptr %out[%v877] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v874, %v878 : f32, !llvm.ptr
                        scf.yield %v874 : f32
                    }
                }
            }
        }
    }
    return %ok : i32
    }
    }
