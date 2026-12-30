    // v3 (T1/T2 scalar): two output rows/cols share every B/A load, llvm.intr.fma per MAC, tril by
    // loop bounds, no select/scf.if inside GEMM bodies, epilogues folded into the GEMM stores, no
    // staging copies, pass-1 exp() hoisted out of the innermost loop.  Formulas identical to v1_t1.
    // ABI: ame_gla_bwd(q, k, v, g, h, do, dht, out, b, t, hdim, k, v, c) -> i32 (0 = success).
    // Output layout (f32 elements): dq = out[0 .. nqk), dk = out[nqk .. 2nqk), dv = out[2nqk .. 2nqk+nv),
    //   dg = out[2nqk+nv .. 2nqk+nv+nqk).
    module {
      func.func @ame_gla_bwd(%q: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr, %g: !llvm.ptr, %h: !llvm.ptr, %do: !llvm.ptr, %dht: !llvm.ptr, %out: !llvm.ptr, %b: i64, %t: i64, %hdim: i64, %kk: i64, %vv: i64, %c: i64) -> i32 {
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
                    scf.for %j = %zero to %vv step %one : i64 {
                        %acc0:2 = scf.for %kk_ = %zero to %c step %one iter_args(%a0 = %zero_f, %a1 = %zero_f) -> (f32, f32) : i64 {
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
                            %v99 = llvm.intr.fma(%v89, %v98, %a0) : (f32, f32, f32) -> f32
                            %v100 = llvm.intr.fma(%v93, %v98, %a1) : (f32, f32, f32) -> f32
                            scf.yield %v99, %v100 : f32, f32
                        }
                        %v101 = arith.addi %gl_base, %i : i64
                        %v102 = llvm.getelementptr %egc[%v101] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v103 = llvm.load %v102 : !llvm.ptr -> f32
                        %v104 = arith.muli %i, %vv : i64
                        %v105 = arith.addi %v104, %j : i64
                        %v106 = llvm.getelementptr %dh[%v105] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v107 = llvm.load %v106 : !llvm.ptr -> f32
                        %v108 = arith.mulf %v103, %v107 : f32
                        %v109 = arith.addf %v108, %acc0#0 : f32
                        %v110 = arith.addi %gl_base, %i1 : i64
                        %v111 = llvm.getelementptr %egc[%v110] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v112 = llvm.load %v111 : !llvm.ptr -> f32
                        %v113 = arith.muli %i1, %vv : i64
                        %v114 = arith.addi %v113, %j : i64
                        %v115 = llvm.getelementptr %dh[%v114] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v116 = llvm.load %v115 : !llvm.ptr -> f32
                        %v117 = arith.mulf %v112, %v116 : f32
                        %v118 = arith.addf %v117, %acc0#1 : f32
                        %v119 = arith.muli %i, %vv : i64
                        %v120 = arith.addi %v119, %j : i64
                        %v121 = llvm.getelementptr %dh[%v120] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v109, %v121 : f32, !llvm.ptr
                        %v122 = arith.muli %i1, %vv : i64
                        %v123 = arith.addi %v122, %j : i64
                        %v124 = llvm.getelementptr %dh[%v123] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v118, %v124 : f32, !llvm.ptr
                    }
                }
            }
            // ============================================================ PASS 2
            scf.for %ci = %zero to %nc step %one : i64 {
                %v125 = arith.muli %ci, %chk : i64
                %v126 = arith.addi %rowk, %v125 : i64
                %v127 = arith.muli %ci, %chv : i64
                %v128 = arith.addi %rowv, %v127 : i64
                %v129 = arith.muli %ci, %ci_hkv : i64
                %hc_base = arith.addi %h_base, %v129 : i64
                %dhc_base = arith.muli %ci, %kv : i64
                scf.for %i = %zero to %c step %one : i64 {
                    %v130 = arith.muli %i, %kk : i64
                    %v131 = arith.muli %i, %hk : i64
                    scf.for %j = %zero to %kk step %one : i64 {
                        %v132 = arith.addi %v131, %j : i64
                        %v133 = arith.addi %v132, %v126 : i64
                        %v134 = llvm.getelementptr %g[%v133] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v135 = llvm.load %v134 : !llvm.ptr -> f32
                        %v136 = arith.subi %i, %one : i64
                        %v137 = arith.muli %v136, %kk : i64
                        %v138 = arith.cmpi sgt, %i, %zero : i64
                        %prev138 = scf.if %v138 -> (f32) {
                            %v139 = arith.addi %v137, %j : i64
                            %v140 = llvm.getelementptr %gcum[%v139] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v141 = llvm.load %v140 : !llvm.ptr -> f32
                            scf.yield %v141 : f32
                        } else {
                            scf.yield %zero_f : f32
                        }
                        %v142 = arith.addf %v135, %prev138 : f32
                        %v143 = arith.addi %v130, %j : i64
                        %v144 = llvm.getelementptr %gcum[%v143] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v142, %v144 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v145 = arith.muli %i, %kk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v146 = arith.addi %v145, %kj : i64
                        %v147 = llvm.getelementptr %gcum[%v146] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v148 = llvm.load %v147 : !llvm.ptr -> f32
                        %v149 = arith.mulf %v148, %log2e : f32
                        %v150 = arith.addf %v149, %magic : f32
                        %v151 = arith.subf %v150, %magic : f32
                        %v152 = arith.fptosi %v151 : f32 to i32
                        %v153 = arith.mulf %v151, %ln2 : f32
                        %v154 = arith.subf %v148, %v153 : f32
                        %v155 = arith.mulf %v154, %c1_5040 : f32
                        %v156 = arith.addf %v155, %c1_720 : f32
                        %v157 = arith.mulf %v156, %v154 : f32
                        %v158 = arith.addf %v157, %c1_120 : f32
                        %v159 = arith.mulf %v158, %v154 : f32
                        %v160 = arith.addf %v159, %c1_24 : f32
                        %v161 = arith.mulf %v160, %v154 : f32
                        %v162 = arith.addf %v161, %c1_6 : f32
                        %v163 = arith.mulf %v162, %v154 : f32
                        %v164 = arith.addf %v163, %half : f32
                        %v165 = arith.mulf %v164, %v154 : f32
                        %v166 = arith.addf %v165, %one_f : f32
                        %v167 = arith.mulf %v166, %v154 : f32
                        %v168 = arith.addf %v167, %one_f : f32
                        %v169 = arith.cmpi slt, %v152, %m126 : i32
                        %v170 = arith.addi %v152, %c127 : i32
                        %v171 = arith.shli %v170, %c23 : i32
                        %v172 = arith.select %v169, %zero_i, %v171 : i32
                        %v173 = arith.bitcast %v172 : i32 to f32
                        %v174 = arith.mulf %v168, %v173 : f32
                        %v175 = arith.addi %v145, %kj : i64
                        %v176 = llvm.getelementptr %egc[%v175] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v174, %v176 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v177 = arith.muli %i, %kk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v178 = arith.addi %v177, %kj : i64
                        %v179 = llvm.getelementptr %gcum[%v178] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v180 = llvm.load %v179 : !llvm.ptr -> f32
                        %v181 = arith.constant -1.0 : f32
                        %v182 = arith.mulf %v180, %v181 : f32
                        %v183 = arith.mulf %v182, %log2e : f32
                        %v184 = arith.addf %v183, %magic : f32
                        %v185 = arith.subf %v184, %magic : f32
                        %v186 = arith.fptosi %v185 : f32 to i32
                        %v187 = arith.mulf %v185, %ln2 : f32
                        %v188 = arith.subf %v182, %v187 : f32
                        %v189 = arith.mulf %v188, %c1_5040 : f32
                        %v190 = arith.addf %v189, %c1_720 : f32
                        %v191 = arith.mulf %v190, %v188 : f32
                        %v192 = arith.addf %v191, %c1_120 : f32
                        %v193 = arith.mulf %v192, %v188 : f32
                        %v194 = arith.addf %v193, %c1_24 : f32
                        %v195 = arith.mulf %v194, %v188 : f32
                        %v196 = arith.addf %v195, %c1_6 : f32
                        %v197 = arith.mulf %v196, %v188 : f32
                        %v198 = arith.addf %v197, %half : f32
                        %v199 = arith.mulf %v198, %v188 : f32
                        %v200 = arith.addf %v199, %one_f : f32
                        %v201 = arith.mulf %v200, %v188 : f32
                        %v202 = arith.addf %v201, %one_f : f32
                        %v203 = arith.cmpi slt, %v186, %m126 : i32
                        %v204 = arith.addi %v186, %c127 : i32
                        %v205 = arith.shli %v204, %c23 : i32
                        %v206 = arith.select %v203, %zero_i, %v205 : i32
                        %v207 = arith.bitcast %v206 : i32 to f32
                        %v208 = arith.mulf %v202, %v207 : f32
                        %v209 = arith.addi %v177, %kj : i64
                        %v210 = llvm.getelementptr %eigc[%v209] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v208, %v210 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v211 = arith.muli %i, %kk : i64
                    %v212 = arith.muli %i, %hk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v213 = arith.addi %v212, %kj : i64
                        %v214 = arith.addi %v126, %v213 : i64
                        %v215 = llvm.getelementptr %q[%v214] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v216 = llvm.load %v215 : !llvm.ptr -> f32
                        %v217 = arith.addi %v211, %kj : i64
                        %v218 = llvm.getelementptr %egc[%v217] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v219 = llvm.load %v218 : !llvm.ptr -> f32
                        %v220 = arith.mulf %v216, %v219 : f32
                        %v221 = arith.addi %v211, %kj : i64
                        %v222 = llvm.getelementptr %qg[%v221] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v220, %v222 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v223 = arith.muli %i, %kk : i64
                    %v224 = arith.muli %i, %hk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v225 = arith.addi %v224, %kj : i64
                        %v226 = arith.addi %v126, %v225 : i64
                        %v227 = llvm.getelementptr %k[%v226] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v228 = llvm.load %v227 : !llvm.ptr -> f32
                        %v229 = arith.addi %v223, %kj : i64
                        %v230 = llvm.getelementptr %eigc[%v229] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v231 = llvm.load %v230 : !llvm.ptr -> f32
                        %v232 = arith.mulf %v228, %v231 : f32
                        %v233 = arith.addi %v223, %kj : i64
                        %v234 = llvm.getelementptr %ku[%v233] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v232, %v234 : f32, !llvm.ptr
                    }
                }
                // dA = tril(scale * do . v^T)  (loop bound j<=i; upper triangle left unwritten)
                scf.for %i = %zero to %c step %one : i64 {
                    %jhi = arith.addi %i, %one : i64
                    scf.for %j = %zero to %jhi step %one : i64 {
                        %acc = scf.for %kk_ = %zero to %vv step %one iter_args(%a = %zero_f) -> f32 : i64 {
                            %v235 = arith.muli %i, %hv : i64
                            %v236 = arith.addi %v235, %kk_ : i64
                            %v237 = arith.addi %v128, %v236 : i64
                            %v238 = llvm.getelementptr %do[%v237] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v239 = llvm.load %v238 : !llvm.ptr -> f32
                            %v240 = arith.muli %j, %hv : i64
                            %v241 = arith.addi %v240, %kk_ : i64
                            %v242 = arith.addi %v128, %v241 : i64
                            %v243 = llvm.getelementptr %v[%v242] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v244 = llvm.load %v243 : !llvm.ptr -> f32
                            %v245 = llvm.intr.fma(%v239, %v244, %a) : (f32, f32, f32) -> f32
                            scf.yield %v245 : f32
                        }
                        %v246 = arith.mulf %acc, %scale : f32
                        %v247 = arith.muli %i, %c : i64
                        %v248 = arith.addi %v247, %j : i64
                        %v249 = llvm.getelementptr %dA[%v248] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v246, %v249 : f32, !llvm.ptr
                    }
                }
                // A = tril(scale * qg . ku^T)
                scf.for %i = %zero to %c step %one : i64 {
                    %jhi = arith.addi %i, %one : i64
                    scf.for %j = %zero to %jhi step %one : i64 {
                        %acc = scf.for %kk_ = %zero to %kk step %one iter_args(%a = %zero_f) -> f32 : i64 {
                            %v250 = arith.muli %i, %kk : i64
                            %v251 = arith.addi %v250, %kk_ : i64
                            %v252 = llvm.getelementptr %qg[%v251] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v253 = llvm.load %v252 : !llvm.ptr -> f32
                            %v254 = arith.muli %j, %kk : i64
                            %v255 = arith.addi %v254, %kk_ : i64
                            %v256 = llvm.getelementptr %ku[%v255] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v257 = llvm.load %v256 : !llvm.ptr -> f32
                            %v258 = llvm.intr.fma(%v253, %v257, %a) : (f32, f32, f32) -> f32
                            scf.yield %v258 : f32
                        }
                        %v259 = arith.mulf %acc, %scale : f32
                        %v260 = arith.muli %i, %c : i64
                        %v261 = arith.addi %v260, %j : i64
                        %v262 = llvm.getelementptr %A[%v261] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v259, %v262 : f32, !llvm.ptr
                    }
                }
                scf.for %kj = %zero to %kk step %one : i64 {
                    %v263 = arith.addi %gl_base, %kj : i64
                    %v264 = llvm.getelementptr %egc[%v263] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %v265 = llvm.load %v264 : !llvm.ptr -> f32
                    scf.for %vj = %zero to %vv step %one : i64 {
                        %v266 = arith.muli %kj, %vv : i64
                        %v267 = arith.addi %v266, %vj : i64
                        %v268 = arith.addi %dhc_base, %v267 : i64
                        %v269 = llvm.getelementptr %dhout[%v268] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v270 = llvm.load %v269 : !llvm.ptr -> f32
                        %v271 = arith.mulf %v265, %v270 : f32
                        %v272 = llvm.getelementptr %dhd[%v267] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v271, %v272 : f32, !llvm.ptr
                    }
                }
                // dkint = eigc * (v . dhd^T)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %kk step %one : i64 {
                        %acc0:2 = scf.for %kk_ = %zero to %vv step %one iter_args(%a0 = %zero_f, %a1 = %zero_f) -> (f32, f32) : i64 {
                            %v273 = arith.muli %i, %hv : i64
                            %v274 = arith.addi %v273, %kk_ : i64
                            %v275 = arith.addi %v128, %v274 : i64
                            %v276 = llvm.getelementptr %v[%v275] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v277 = llvm.load %v276 : !llvm.ptr -> f32
                            %v278 = arith.muli %i1, %hv : i64
                            %v279 = arith.addi %v278, %kk_ : i64
                            %v280 = arith.addi %v128, %v279 : i64
                            %v281 = llvm.getelementptr %v[%v280] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v282 = llvm.load %v281 : !llvm.ptr -> f32
                            %v283 = arith.muli %j, %vv : i64
                            %v284 = arith.addi %v283, %kk_ : i64
                            %v285 = llvm.getelementptr %dhd[%v284] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v286 = llvm.load %v285 : !llvm.ptr -> f32
                            %v287 = llvm.intr.fma(%v277, %v286, %a0) : (f32, f32, f32) -> f32
                            %v288 = llvm.intr.fma(%v282, %v286, %a1) : (f32, f32, f32) -> f32
                            scf.yield %v287, %v288 : f32, f32
                        }
                        %v289 = arith.muli %i, %kk : i64
                        %v290 = arith.addi %v289, %j : i64
                        %v291 = llvm.getelementptr %eigc[%v290] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v292 = llvm.load %v291 : !llvm.ptr -> f32
                        %v293 = arith.mulf %acc0#0, %v292 : f32
                        %v294 = arith.muli %i1, %kk : i64
                        %v295 = arith.addi %v294, %j : i64
                        %v296 = llvm.getelementptr %eigc[%v295] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v297 = llvm.load %v296 : !llvm.ptr -> f32
                        %v298 = arith.mulf %acc0#1, %v297 : f32
                        %v299 = arith.muli %i, %kk : i64
                        %v300 = arith.addi %v299, %j : i64
                        %v301 = llvm.getelementptr %dkint[%v300] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v293, %v301 : f32, !llvm.ptr
                        %v302 = arith.muli %i1, %kk : i64
                        %v303 = arith.addi %v302, %j : i64
                        %v304 = llvm.getelementptr %dkint[%v303] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v298, %v304 : f32, !llvm.ptr
                    }
                }
                // dq_inter = scale*egc*(do.h^T)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %kk step %one : i64 {
                        %acc0:2 = scf.for %kk_ = %zero to %vv step %one iter_args(%a0 = %zero_f, %a1 = %zero_f) -> (f32, f32) : i64 {
                            %v305 = arith.muli %i, %hv : i64
                            %v306 = arith.addi %v305, %kk_ : i64
                            %v307 = arith.addi %v128, %v306 : i64
                            %v308 = llvm.getelementptr %do[%v307] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v309 = llvm.load %v308 : !llvm.ptr -> f32
                            %v310 = arith.muli %i1, %hv : i64
                            %v311 = arith.addi %v310, %kk_ : i64
                            %v312 = arith.addi %v128, %v311 : i64
                            %v313 = llvm.getelementptr %do[%v312] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v314 = llvm.load %v313 : !llvm.ptr -> f32
                            %v315 = arith.muli %j, %vv : i64
                            %v316 = arith.addi %v315, %kk_ : i64
                            %v317 = arith.addi %hc_base, %v316 : i64
                            %v318 = llvm.getelementptr %h[%v317] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v319 = llvm.load %v318 : !llvm.ptr -> f32
                            %v320 = llvm.intr.fma(%v309, %v319, %a0) : (f32, f32, f32) -> f32
                            %v321 = llvm.intr.fma(%v314, %v319, %a1) : (f32, f32, f32) -> f32
                            scf.yield %v320, %v321 : f32, f32
                        }
                        %v322 = arith.mulf %acc0#0, %scale : f32
                        %v323 = arith.muli %i, %kk : i64
                        %v324 = arith.addi %v323, %j : i64
                        %v325 = llvm.getelementptr %egc[%v324] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v326 = llvm.load %v325 : !llvm.ptr -> f32
                        %v327 = arith.mulf %v322, %v326 : f32
                        %v328 = arith.mulf %acc0#1, %scale : f32
                        %v329 = arith.muli %i1, %kk : i64
                        %v330 = arith.addi %v329, %j : i64
                        %v331 = llvm.getelementptr %egc[%v330] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v332 = llvm.load %v331 : !llvm.ptr -> f32
                        %v333 = arith.mulf %v328, %v332 : f32
                        %v334 = arith.muli %i, %kk : i64
                        %v335 = arith.addi %v334, %j : i64
                        %v336 = llvm.getelementptr %dqi[%v335] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v327, %v336 : f32, !llvm.ptr
                        %v337 = arith.muli %i1, %kk : i64
                        %v338 = arith.addi %v337, %j : i64
                        %v339 = llvm.getelementptr %dqi[%v338] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v333, %v339 : f32, !llvm.ptr
                    }
                }
                // dq = egc*(dA.ku) + dq_inter ; written to dqi and out (cols k, k+1 share dA[i][j])
                scf.for %i = %zero to %c step %one : i64 {
                    scf.for %j = %zero to %kk step %two : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %v340 = arith.addi %i, %one : i64
                        %acc0:2 = scf.for %kk_ = %zero to %v340 step %one iter_args(%a0 = %zero_f, %a1 = %zero_f) -> (f32, f32) : i64 {
                            %v341 = arith.muli %i, %c : i64
                            %v342 = arith.addi %v341, %kk_ : i64
                            %v343 = llvm.getelementptr %dA[%v342] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v344 = llvm.load %v343 : !llvm.ptr -> f32
                            %v345 = arith.muli %kk_, %kk : i64
                            %v346 = arith.addi %v345, %j : i64
                            %v347 = llvm.getelementptr %ku[%v346] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v348 = llvm.load %v347 : !llvm.ptr -> f32
                            %v349 = arith.muli %kk_, %kk : i64
                            %v350 = arith.addi %v349, %j1 : i64
                            %v351 = llvm.getelementptr %ku[%v350] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v352 = llvm.load %v351 : !llvm.ptr -> f32
                            %v353 = llvm.intr.fma(%v344, %v348, %a0) : (f32, f32, f32) -> f32
                            %v354 = llvm.intr.fma(%v344, %v352, %a1) : (f32, f32, f32) -> f32
                            scf.yield %v353, %v354 : f32, f32
                        }
                        %v355 = arith.muli %i, %kk : i64
                        %v356 = arith.addi %v355, %j : i64
                        %v357 = llvm.getelementptr %egc[%v356] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v358 = llvm.load %v357 : !llvm.ptr -> f32
                        %v359 = arith.mulf %acc0#0, %v358 : f32
                        %v360 = arith.muli %i, %kk : i64
                        %v361 = arith.addi %v360, %j1 : i64
                        %v362 = llvm.getelementptr %egc[%v361] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v363 = llvm.load %v362 : !llvm.ptr -> f32
                        %v364 = arith.mulf %acc0#1, %v363 : f32
                        %v365 = arith.muli %i, %kk : i64
                        %v366 = arith.addi %v365, %j : i64
                        %v367 = llvm.getelementptr %dqi[%v366] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v368 = llvm.load %v367 : !llvm.ptr -> f32
                        %v369 = arith.addf %v359, %v368 : f32
                        %v370 = arith.muli %i, %kk : i64
                        %v371 = arith.addi %v370, %j1 : i64
                        %v372 = llvm.getelementptr %dqi[%v371] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v373 = llvm.load %v372 : !llvm.ptr -> f32
                        %v374 = arith.addf %v364, %v373 : f32
                        %v375 = arith.muli %i, %kk : i64
                        %v376 = arith.addi %v375, %j : i64
                        %v377 = llvm.getelementptr %dqi[%v376] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v369, %v377 : f32, !llvm.ptr
                        %v378 = arith.muli %i, %hk : i64
                        %v379 = arith.addi %v378, %j : i64
                        %v380 = arith.addi %v126, %v379 : i64
                        %v381 = llvm.getelementptr %out[%v380] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v369, %v381 : f32, !llvm.ptr
                        %v382 = arith.muli %i, %kk : i64
                        %v383 = arith.addi %v382, %j1 : i64
                        %v384 = llvm.getelementptr %dqi[%v383] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v374, %v384 : f32, !llvm.ptr
                        %v385 = arith.muli %i, %hk : i64
                        %v386 = arith.addi %v385, %j1 : i64
                        %v387 = arith.addi %v126, %v386 : i64
                        %v388 = llvm.getelementptr %out[%v387] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v374, %v388 : f32, !llvm.ptr
                    }
                }
                // dk = eigc*(dA^T.qg) + dkint ; written to dki and out (cols k, k+1 share dA[i][j])
                scf.for %i = %zero to %c step %one : i64 {
                    scf.for %j = %zero to %kk step %two : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %acc0:2 = scf.for %kk_ = %i to %c step %one iter_args(%a0 = %zero_f, %a1 = %zero_f) -> (f32, f32) : i64 {
                            %v389 = arith.muli %kk_, %c : i64
                            %v390 = arith.addi %v389, %i : i64
                            %v391 = llvm.getelementptr %dA[%v390] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v392 = llvm.load %v391 : !llvm.ptr -> f32
                            %v393 = arith.muli %kk_, %kk : i64
                            %v394 = arith.addi %v393, %j : i64
                            %v395 = llvm.getelementptr %qg[%v394] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v396 = llvm.load %v395 : !llvm.ptr -> f32
                            %v397 = arith.muli %kk_, %kk : i64
                            %v398 = arith.addi %v397, %j1 : i64
                            %v399 = llvm.getelementptr %qg[%v398] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v400 = llvm.load %v399 : !llvm.ptr -> f32
                            %v401 = llvm.intr.fma(%v392, %v396, %a0) : (f32, f32, f32) -> f32
                            %v402 = llvm.intr.fma(%v392, %v400, %a1) : (f32, f32, f32) -> f32
                            scf.yield %v401, %v402 : f32, f32
                        }
                        %v403 = arith.muli %i, %kk : i64
                        %v404 = arith.addi %v403, %j : i64
                        %v405 = llvm.getelementptr %eigc[%v404] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v406 = llvm.load %v405 : !llvm.ptr -> f32
                        %v407 = arith.mulf %acc0#0, %v406 : f32
                        %v408 = arith.muli %i, %kk : i64
                        %v409 = arith.addi %v408, %j1 : i64
                        %v410 = llvm.getelementptr %eigc[%v409] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v411 = llvm.load %v410 : !llvm.ptr -> f32
                        %v412 = arith.mulf %acc0#1, %v411 : f32
                        %v413 = arith.muli %i, %kk : i64
                        %v414 = arith.addi %v413, %j : i64
                        %v415 = llvm.getelementptr %dkint[%v414] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v416 = llvm.load %v415 : !llvm.ptr -> f32
                        %v417 = arith.addf %v407, %v416 : f32
                        %v418 = arith.muli %i, %kk : i64
                        %v419 = arith.addi %v418, %j1 : i64
                        %v420 = llvm.getelementptr %dkint[%v419] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v421 = llvm.load %v420 : !llvm.ptr -> f32
                        %v422 = arith.addf %v412, %v421 : f32
                        %v423 = arith.muli %i, %kk : i64
                        %v424 = arith.addi %v423, %j : i64
                        %v425 = llvm.getelementptr %dki[%v424] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v417, %v425 : f32, !llvm.ptr
                        %v426 = arith.muli %i, %hk : i64
                        %v427 = arith.addi %v426, %j : i64
                        %v428 = arith.addi %v126, %v427 : i64
                        %v429 = arith.addi %dk_base, %v428 : i64
                        %v430 = llvm.getelementptr %out[%v429] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v417, %v430 : f32, !llvm.ptr
                        %v431 = arith.muli %i, %kk : i64
                        %v432 = arith.addi %v431, %j1 : i64
                        %v433 = llvm.getelementptr %dki[%v432] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v422, %v433 : f32, !llvm.ptr
                        %v434 = arith.muli %i, %hk : i64
                        %v435 = arith.addi %v434, %j1 : i64
                        %v436 = arith.addi %v126, %v435 : i64
                        %v437 = arith.addi %dk_base, %v436 : i64
                        %v438 = llvm.getelementptr %out[%v437] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v422, %v438 : f32, !llvm.ptr
                    }
                }
                // dv = A^T.do + ku.dhd ; written to out (cols v, v+1 share A[j][i])
                scf.for %i = %zero to %c step %one : i64 {
                    scf.for %j = %zero to %vv step %two : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %acc0:2 = scf.for %kk_ = %i to %c step %one iter_args(%a0 = %zero_f, %a1 = %zero_f) -> (f32, f32) : i64 {
                            %v439 = arith.muli %kk_, %c : i64
                            %v440 = arith.addi %v439, %i : i64
                            %v441 = llvm.getelementptr %A[%v440] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v442 = llvm.load %v441 : !llvm.ptr -> f32
                            %v443 = arith.muli %kk_, %hv : i64
                            %v444 = arith.addi %v443, %j : i64
                            %v445 = arith.addi %v128, %v444 : i64
                            %v446 = llvm.getelementptr %do[%v445] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v447 = llvm.load %v446 : !llvm.ptr -> f32
                            %v448 = arith.muli %kk_, %hv : i64
                            %v449 = arith.addi %v448, %j1 : i64
                            %v450 = arith.addi %v128, %v449 : i64
                            %v451 = llvm.getelementptr %do[%v450] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v452 = llvm.load %v451 : !llvm.ptr -> f32
                            %v453 = llvm.intr.fma(%v442, %v447, %a0) : (f32, f32, f32) -> f32
                            %v454 = llvm.intr.fma(%v442, %v452, %a1) : (f32, f32, f32) -> f32
                            scf.yield %v453, %v454 : f32, f32
                        }
                        %v455 = arith.muli %i, %hv : i64
                        %v456 = arith.addi %v455, %j : i64
                        %v457 = arith.addi %v128, %v456 : i64
                        %v458 = arith.addi %dv_base, %v457 : i64
                        %v459 = llvm.getelementptr %out[%v458] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc0#0, %v459 : f32, !llvm.ptr
                        %v460 = arith.muli %i, %hv : i64
                        %v461 = arith.addi %v460, %j1 : i64
                        %v462 = arith.addi %v128, %v461 : i64
                        %v463 = arith.addi %dv_base, %v462 : i64
                        %v464 = llvm.getelementptr %out[%v463] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc0#1, %v464 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %vv step %one : i64 {
                        %acc0:2 = scf.for %kk_ = %zero to %kk step %one iter_args(%a0 = %zero_f, %a1 = %zero_f) -> (f32, f32) : i64 {
                            %v465 = arith.muli %i, %kk : i64
                            %v466 = arith.addi %v465, %kk_ : i64
                            %v467 = llvm.getelementptr %ku[%v466] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v468 = llvm.load %v467 : !llvm.ptr -> f32
                            %v469 = arith.muli %i1, %kk : i64
                            %v470 = arith.addi %v469, %kk_ : i64
                            %v471 = llvm.getelementptr %ku[%v470] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v472 = llvm.load %v471 : !llvm.ptr -> f32
                            %v473 = arith.muli %kk_, %vv : i64
                            %v474 = arith.addi %v473, %j : i64
                            %v475 = llvm.getelementptr %dhd[%v474] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v476 = llvm.load %v475 : !llvm.ptr -> f32
                            %v477 = llvm.intr.fma(%v468, %v476, %a0) : (f32, f32, f32) -> f32
                            %v478 = llvm.intr.fma(%v472, %v476, %a1) : (f32, f32, f32) -> f32
                            scf.yield %v477, %v478 : f32, f32
                        }
                        %v479 = arith.muli %i, %hv : i64
                        %v480 = arith.addi %v479, %j : i64
                        %v481 = arith.addi %v128, %v480 : i64
                        %v482 = arith.addi %dv_base, %v481 : i64
                        %v483 = llvm.getelementptr %out[%v482] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v484 = llvm.load %v483 : !llvm.ptr -> f32
                        %v485 = arith.addf %v484, %acc0#0 : f32
                        %v486 = arith.muli %i1, %hv : i64
                        %v487 = arith.addi %v486, %j : i64
                        %v488 = arith.addi %v128, %v487 : i64
                        %v489 = arith.addi %dv_base, %v488 : i64
                        %v490 = llvm.getelementptr %out[%v489] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v491 = llvm.load %v490 : !llvm.ptr -> f32
                        %v492 = arith.addf %v491, %acc0#1 : f32
                        %v493 = arith.muli %i, %hv : i64
                        %v494 = arith.addi %v493, %j : i64
                        %v495 = arith.addi %v128, %v494 : i64
                        %v496 = arith.addi %dv_base, %v495 : i64
                        %v497 = llvm.getelementptr %out[%v496] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v485, %v497 : f32, !llvm.ptr
                        %v498 = arith.muli %i1, %hv : i64
                        %v499 = arith.addi %v498, %j : i64
                        %v500 = arith.addi %v128, %v499 : i64
                        %v501 = arith.addi %dv_base, %v500 : i64
                        %v502 = llvm.getelementptr %out[%v501] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v492, %v502 : f32, !llvm.ptr
                    }
                }
                // dg = reverse cumsum over i of (q*dq - k*dk) + inter corrections at i=C-1
                scf.for %kj = %zero to %kk step %one : i64 {
                    %v503 = arith.addi %gl_base, %kj : i64
                    %v504 = llvm.getelementptr %egc[%v503] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %v505 = llvm.load %v504 : !llvm.ptr -> f32
                    %hv_ = scf.for %vj = %zero to %vv step %one iter_args(%a = %zero_f) -> f32 : i64 {
                        %v506 = arith.muli %kj, %vv : i64
                        %v507 = arith.addi %v506, %vj : i64
                        %v508 = arith.addi %hc_base, %v507 : i64
                        %v509 = llvm.getelementptr %h[%v508] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v510 = llvm.load %v509 : !llvm.ptr -> f32
                        %v511 = arith.addi %dhc_base, %v507 : i64
                        %v512 = llvm.getelementptr %dhout[%v511] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v513 = llvm.load %v512 : !llvm.ptr -> f32
                        %v514 = arith.mulf %v510, %v513 : f32
                        %v515 = arith.addf %a, %v514 : f32
                        scf.yield %v515 : f32
                    }
                    %v516 = arith.mulf %v505, %hv_ : f32
                    %c2 = scf.for %i = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
                        %v517 = arith.muli %i, %hk : i64
                        %v518 = arith.addi %v517, %kj : i64
                        %v519 = arith.addi %v126, %v518 : i64
                        %v520 = llvm.getelementptr %k[%v519] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v521 = llvm.load %v520 : !llvm.ptr -> f32
                        %v522 = arith.muli %i, %kk : i64
                        %v523 = arith.addi %v522, %kj : i64
                        %v524 = llvm.getelementptr %dkint[%v523] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v525 = llvm.load %v524 : !llvm.ptr -> f32
                        %v526 = arith.mulf %v521, %v525 : f32
                        %v527 = arith.addf %a, %v526 : f32
                        scf.yield %v527 : f32
                    }
                    %v528 = arith.addf %v516, %c2 : f32
                    %dgr = scf.for %i = %zero to %c step %one iter_args(%acc = %v528) -> f32 : i64 {
                        %v529 = arith.subi %c, %one : i64
                        %v530 = arith.subi %v529, %i : i64
                        %v531 = arith.muli %v530, %kk : i64
                        %v532 = arith.muli %v530, %hk : i64
                        %v533 = arith.addi %v532, %kj : i64
                        %v534 = arith.addi %v126, %v533 : i64
                        %v535 = llvm.getelementptr %q[%v534] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v536 = llvm.load %v535 : !llvm.ptr -> f32
                        %v537 = arith.addi %v532, %kj : i64
                        %v538 = arith.addi %v126, %v537 : i64
                        %v539 = llvm.getelementptr %k[%v538] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v540 = llvm.load %v539 : !llvm.ptr -> f32
                        %v541 = arith.addi %v531, %kj : i64
                        %v542 = llvm.getelementptr %dqi[%v541] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v543 = llvm.load %v542 : !llvm.ptr -> f32
                        %v544 = arith.mulf %v536, %v543 : f32
                        %v545 = arith.addi %v531, %kj : i64
                        %v546 = llvm.getelementptr %dki[%v545] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v547 = llvm.load %v546 : !llvm.ptr -> f32
                        %v548 = arith.mulf %v540, %v547 : f32
                        %v549 = arith.subf %v544, %v548 : f32
                        %v550 = arith.addf %acc, %v549 : f32
                        %v551 = arith.addi %v532, %kj : i64
                        %v552 = arith.addi %v126, %v551 : i64
                        %v553 = arith.addi %dg_base, %v552 : i64
                        %v554 = llvm.getelementptr %out[%v553] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v550, %v554 : f32, !llvm.ptr
                        scf.yield %v550 : f32
                    }
                }
            }
        }
    }
    return %ok : i32
    }
    }
