    // Baseline (direct translation) of TileOps GLABwdOp on the ame_current target: scalar FP32
    // two-pass backward with one scalar exp per gated multiply (as in the semantics note).
    // TileOps GLABwdOp (ops/gla.py:162; golden benchmarks/ops/bench_gla_chunkwise.py:70-82
    // autograd on gla_fwd_chunked_torch), layout BTHD, has_initial_state=False, scale=K**-0.5.
    // ABI: ame_gla_bwd(q, k, v, g, h, do, dht, out, b, t, hdim, k, v, c) -> i32 (0 = success).
    // Output layout (f32 elements): dq = out[0 .. nqk), dk = out[nqk .. 2nqk),
    //   dv = out[2nqk .. 2nqk+nv), dg = out[2nqk+nv .. 2nqk+nv+nqk).
    // Direct scalar translation, version baseline (two passes, one exp per gated term).
    module {
      func.func @ame_gla_bwd(%q: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr, %g: !llvm.ptr, %h: !llvm.ptr, %do: !llvm.ptr, %dht: !llvm.ptr, %out: !llvm.ptr, %b: i64, %t: i64, %hdim: i64, %kk: i64, %vv: i64, %c: i64) -> i32 {
    // 1.5*2^23 magic: (y + magic) - magic = nearest integer for |y| < 2^22 (the sum lands in
    // [2^23, 2^24) where f32 spacing is 1; 2^23 alone gives half-integers for y < 0).
    // integer constants for the 2^ni bit trick
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %ok = arith.constant 0 : i32
    %zero_f = arith.constant 0.0 : f32
    %one_f = arith.constant 1.0 : f32
    %log2e = arith.constant 1.4426950408889634 : f32
    %sep5 = arith.addi %zero, %one : i64
    %magic = arith.constant 12582912.0 : f32
    %ln2 = arith.constant 0.6931471805599453 : f32
    %c1_5040 = arith.constant 0.0001984126984126984 : f32
    %c1_720 = arith.constant 0.001388888888888889 : f32
    %c1_120 = arith.constant 0.008333333333333333 : f32
    %c1_24 = arith.constant 0.041666666666666664 : f32
    %sep11 = arith.addi %zero, %one : i64
    %c1_6 = arith.constant 0.16666666666666666 : f32
    %half = arith.constant 0.5 : f32
    %zero_i = arith.constant 0 : i32
    %c127 = arith.constant 127 : i32
    %c23 = arith.constant 23 : i32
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
    // output base offsets (f32 elements): dq = out, dk = out+nqk, dv = out+2nqk, dg = out+2nqk+nv
    %dk_base = arith.addi %nqk, %zero : i64
    %dv_base = arith.addi %dk_base, %nqk : i64
    %dg_base = arith.addi %dv_base, %nv : i64
    // scratch buffers (total well under 1 MiB)
    %dhout = llvm.alloca %nc_kv x f32 : (i64) -> !llvm.ptr
    %dh = llvm.alloca %kv x f32 : (i64) -> !llvm.ptr
    %gcum = llvm.alloca %ck x f32 : (i64) -> !llvm.ptr
    %qa = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %da = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %dqi = llvm.alloca %ck x f32 : (i64) -> !llvm.ptr
    %dki = llvm.alloca %ck x f32 : (i64) -> !llvm.ptr
    %dkint = llvm.alloca %ck x f32 : (i64) -> !llvm.ptr
    %hk = arith.muli %hdim, %kk : i64
    %hv = arith.muli %hdim, %vv : i64
    %chk = arith.muli %c, %hk : i64
    %chv = arith.muli %c, %hv : i64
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
            // ============================================================ PASS 1: reverse dh scan
            scf.for %zi = %zero to %kv step %one : i64 {
                %v10 = arith.addi %dht_base, %zi : i64
                %v11 = llvm.getelementptr %dht[%v10] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v12 = llvm.load %v11 : !llvm.ptr -> f32
                %v13 = llvm.getelementptr %dh[%zi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %v12, %v13 : f32, !llvm.ptr
            }
            scf.for %tt = %zero to %nc step %one : i64 {
                %v14 = arith.subi %ncm1, %tt : i64
                %v15 = arith.muli %v14, %c : i64
                %v16 = arith.muli %v15, %hk : i64
                %v17 = arith.addi %rowk, %v16 : i64
                %v18 = arith.muli %v15, %hv : i64
                %v19 = arith.addi %rowv, %v18 : i64
                scf.for %i = %zero to %c step %one : i64 {
                    %v20 = arith.muli %i, %kk : i64
                    %v21 = arith.muli %i, %hk : i64
                    scf.for %j = %zero to %kk step %one : i64 {
                        %v22 = arith.addi %v21, %j : i64
                        %v23 = arith.addi %v22, %v17 : i64
                        %v24 = llvm.getelementptr %g[%v23] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v25 = llvm.load %v24 : !llvm.ptr -> f32
                        %v26 = arith.subi %i, %one : i64
                        %v27 = arith.muli %v26, %kk : i64
                        %v28 = arith.cmpi sgt, %i, %zero : i64
                        %prev28 = scf.if %v28 -> (f32) {
                            %v29 = arith.addi %v27, %j : i64
                            %v30 = llvm.getelementptr %gcum[%v29] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v31 = llvm.load %v30 : !llvm.ptr -> f32
                            scf.yield %v31 : f32
                        } else {
                            scf.yield %zero_f : f32
                        }
                        %v32 = arith.addf %v25, %prev28 : f32
                        %v33 = arith.addi %v20, %j : i64
                        %v34 = llvm.getelementptr %gcum[%v33] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v32, %v34 : f32, !llvm.ptr
                    }
                }
                %v35 = arith.muli %v14, %kv : i64
                scf.for %zi = %zero to %kv step %one : i64 {
                    %v36 = llvm.getelementptr %dh[%zi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %v37 = llvm.load %v36 : !llvm.ptr -> f32
                    %v38 = arith.addi %v35, %zi : i64
                    %v39 = llvm.getelementptr %dhout[%v38] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v37, %v39 : f32, !llvm.ptr
                }
                %v40 = arith.subi %c, %one : i64
                %v41 = arith.muli %v40, %kk : i64
                scf.for %kj = %zero to %kk step %one : i64 {
                    %v42 = arith.addi %v41, %kj : i64
                    %v43 = llvm.getelementptr %gcum[%v42] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %v44 = llvm.load %v43 : !llvm.ptr -> f32
                    %v45 = arith.mulf %v44, %log2e : f32
                    %v46 = arith.addf %v45, %magic : f32
                    %v47 = arith.subf %v46, %magic : f32
                    %v48 = arith.fptosi %v47 : f32 to i32
                    %v49 = arith.mulf %v47, %ln2 : f32
                    %v50 = arith.subf %v44, %v49 : f32
                    %v51 = arith.mulf %v50, %c1_5040 : f32
                    %v52 = arith.addf %v51, %c1_720 : f32
                    %v53 = arith.mulf %v52, %v50 : f32
                    %v54 = arith.addf %v53, %c1_120 : f32
                    %v55 = arith.mulf %v54, %v50 : f32
                    %v56 = arith.addf %v55, %c1_24 : f32
                    %v57 = arith.mulf %v56, %v50 : f32
                    %v58 = arith.addf %v57, %c1_6 : f32
                    %v59 = arith.mulf %v58, %v50 : f32
                    %v60 = arith.addf %v59, %half : f32
                    %v61 = arith.mulf %v60, %v50 : f32
                    %v62 = arith.addf %v61, %one_f : f32
                    %v63 = arith.mulf %v62, %v50 : f32
                    %v64 = arith.addf %v63, %one_f : f32
                    %v65 = arith.cmpi slt, %v48, %m126 : i32
                    %v66 = arith.addi %v48, %c127 : i32
                    %v67 = arith.shli %v66, %c23 : i32
                    %v68 = arith.select %v65, %zero_i, %v67 : i32
                    %v69 = arith.bitcast %v68 : i32 to f32
                    %v70 = arith.mulf %v64, %v69 : f32
                    scf.for %vj = %zero to %vv step %one : i64 {
                        %acc = scf.for %i = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
                            %v71 = arith.muli %i, %kk : i64
                            %v72 = arith.muli %i, %hk : i64
                            %v73 = arith.muli %i, %hv : i64
                            %v74 = arith.addi %v72, %kj : i64
                            %v75 = arith.addi %v17, %v74 : i64
                            %v76 = llvm.getelementptr %q[%v75] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v77 = llvm.load %v76 : !llvm.ptr -> f32
                            %v78 = arith.addi %v71, %kj : i64
                            %v79 = llvm.getelementptr %gcum[%v78] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v80 = llvm.load %v79 : !llvm.ptr -> f32
                            %v81 = arith.mulf %v80, %log2e : f32
                            %v82 = arith.addf %v81, %magic : f32
                            %v83 = arith.subf %v82, %magic : f32
                            %v84 = arith.fptosi %v83 : f32 to i32
                            %v85 = arith.mulf %v83, %ln2 : f32
                            %v86 = arith.subf %v80, %v85 : f32
                            %v87 = arith.mulf %v86, %c1_5040 : f32
                            %v88 = arith.addf %v87, %c1_720 : f32
                            %v89 = arith.mulf %v88, %v86 : f32
                            %v90 = arith.addf %v89, %c1_120 : f32
                            %v91 = arith.mulf %v90, %v86 : f32
                            %v92 = arith.addf %v91, %c1_24 : f32
                            %v93 = arith.mulf %v92, %v86 : f32
                            %v94 = arith.addf %v93, %c1_6 : f32
                            %v95 = arith.mulf %v94, %v86 : f32
                            %v96 = arith.addf %v95, %half : f32
                            %v97 = arith.mulf %v96, %v86 : f32
                            %v98 = arith.addf %v97, %one_f : f32
                            %v99 = arith.mulf %v98, %v86 : f32
                            %v100 = arith.addf %v99, %one_f : f32
                            %v101 = arith.cmpi slt, %v84, %m126 : i32
                            %v102 = arith.addi %v84, %c127 : i32
                            %v103 = arith.shli %v102, %c23 : i32
                            %v104 = arith.select %v101, %zero_i, %v103 : i32
                            %v105 = arith.bitcast %v104 : i32 to f32
                            %v106 = arith.mulf %v100, %v105 : f32
                            %v107 = arith.addi %v73, %vj : i64
                            %v108 = arith.addi %v19, %v107 : i64
                            %v109 = llvm.getelementptr %do[%v108] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v110 = llvm.load %v109 : !llvm.ptr -> f32
                            %v111 = arith.mulf %v77, %v106 : f32
                            %v112 = arith.mulf %v111, %scale : f32
                            %v113 = arith.mulf %v112, %v110 : f32
                            %v114 = arith.addf %a, %v113 : f32
                            scf.yield %v114 : f32
                        }
                        %v115 = arith.muli %kj, %vv : i64
                        %v116 = arith.addi %v115, %vj : i64
                        %v117 = llvm.getelementptr %dh[%v116] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v118 = llvm.load %v117 : !llvm.ptr -> f32
                        %v119 = arith.mulf %v118, %v70 : f32
                        %v120 = arith.addf %v119, %acc : f32
                        %v121 = llvm.getelementptr %dh[%v116] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v120, %v121 : f32, !llvm.ptr
                    }
                }
            }
            // ============================================================ PASS 2: per chunk
            scf.for %ci = %zero to %nc step %one : i64 {
                %v122 = arith.muli %ci, %chk : i64
                %v123 = arith.addi %rowk, %v122 : i64
                %v124 = arith.muli %ci, %chv : i64
                %v125 = arith.addi %rowv, %v124 : i64
                %qk_base_cur = arith.addi %v123, %zero : i64
                %vv_base_cur = arith.addi %v125, %zero : i64
                %v126 = arith.muli %ci, %ci_hkv : i64
                %hc_base = arith.addi %h_base, %v126 : i64
                %dhc_base = arith.muli %ci, %kv : i64
                // recompute chunk-local g_cum
                scf.for %i = %zero to %c step %one : i64 {
                    %v127 = arith.muli %i, %kk : i64
                    %v128 = arith.muli %i, %hk : i64
                    scf.for %j = %zero to %kk step %one : i64 {
                        %v129 = arith.addi %v128, %j : i64
                        %v130 = arith.addi %v129, %qk_base_cur : i64
                        %v131 = llvm.getelementptr %g[%v130] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v132 = llvm.load %v131 : !llvm.ptr -> f32
                        %v133 = arith.subi %i, %one : i64
                        %v134 = arith.muli %v133, %kk : i64
                        %v135 = arith.cmpi sgt, %i, %zero : i64
                        %prev135 = scf.if %v135 -> (f32) {
                            %v136 = arith.addi %v134, %j : i64
                            %v137 = llvm.getelementptr %gcum[%v136] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v138 = llvm.load %v137 : !llvm.ptr -> f32
                            scf.yield %v138 : f32
                        } else {
                            scf.yield %zero_f : f32
                        }
                        %v139 = arith.addf %v132, %prev135 : f32
                        %v140 = arith.addi %v127, %j : i64
                        %v141 = llvm.getelementptr %gcum[%v140] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v139, %v141 : f32, !llvm.ptr
                    }
                }
                // A and dA matrices
                scf.for %i = %zero to %c step %one : i64 {
                    %v142 = arith.muli %i, %kk : i64
                    %v143 = arith.muli %i, %hk : i64
                    %v144 = arith.muli %i, %hv : i64
                    scf.for %j = %zero to %c step %one : i64 {
                        %v145 = arith.muli %j, %kk : i64
                        %v146 = arith.muli %j, %hk : i64
                        %v147 = arith.muli %j, %hv : i64
                        %v148 = arith.muli %i, %c : i64
                        %v149 = arith.addi %v148, %j : i64
                        %v150 = arith.cmpi sle, %j, %i : i64
                        %aij = scf.if %v150 -> (f32) {
                            %ar = scf.for %kj = %zero to %kk step %one iter_args(%a = %zero_f) -> f32 : i64 {
                                %v151 = arith.addi %v143, %kj : i64
                                %v152 = arith.addi %qk_base_cur, %v151 : i64
                                %v153 = llvm.getelementptr %q[%v152] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v154 = llvm.load %v153 : !llvm.ptr -> f32
                                %v155 = arith.addi %v142, %kj : i64
                                %v156 = llvm.getelementptr %gcum[%v155] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v157 = llvm.load %v156 : !llvm.ptr -> f32
                                %v158 = arith.addi %v146, %kj : i64
                                %v159 = arith.addi %qk_base_cur, %v158 : i64
                                %v160 = llvm.getelementptr %k[%v159] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v161 = llvm.load %v160 : !llvm.ptr -> f32
                                %v162 = arith.addi %v145, %kj : i64
                                %v163 = llvm.getelementptr %gcum[%v162] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v164 = llvm.load %v163 : !llvm.ptr -> f32
                                %v165 = arith.mulf %v157, %log2e : f32
                                %v166 = arith.addf %v165, %magic : f32
                                %v167 = arith.subf %v166, %magic : f32
                                %v168 = arith.fptosi %v167 : f32 to i32
                                %v169 = arith.mulf %v167, %ln2 : f32
                                %v170 = arith.subf %v157, %v169 : f32
                                %v171 = arith.mulf %v170, %c1_5040 : f32
                                %v172 = arith.addf %v171, %c1_720 : f32
                                %v173 = arith.mulf %v172, %v170 : f32
                                %v174 = arith.addf %v173, %c1_120 : f32
                                %v175 = arith.mulf %v174, %v170 : f32
                                %v176 = arith.addf %v175, %c1_24 : f32
                                %v177 = arith.mulf %v176, %v170 : f32
                                %v178 = arith.addf %v177, %c1_6 : f32
                                %v179 = arith.mulf %v178, %v170 : f32
                                %v180 = arith.addf %v179, %half : f32
                                %v181 = arith.mulf %v180, %v170 : f32
                                %v182 = arith.addf %v181, %one_f : f32
                                %v183 = arith.mulf %v182, %v170 : f32
                                %v184 = arith.addf %v183, %one_f : f32
                                %v185 = arith.cmpi slt, %v168, %m126 : i32
                                %v186 = arith.addi %v168, %c127 : i32
                                %v187 = arith.shli %v186, %c23 : i32
                                %v188 = arith.select %v185, %zero_i, %v187 : i32
                                %v189 = arith.bitcast %v188 : i32 to f32
                                %v190 = arith.mulf %v184, %v189 : f32
                                %v191 = arith.constant -1.0 : f32
                                %v192 = arith.mulf %v164, %v191 : f32
                                %v193 = arith.mulf %v192, %log2e : f32
                                %v194 = arith.addf %v193, %magic : f32
                                %v195 = arith.subf %v194, %magic : f32
                                %v196 = arith.fptosi %v195 : f32 to i32
                                %v197 = arith.mulf %v195, %ln2 : f32
                                %v198 = arith.subf %v192, %v197 : f32
                                %v199 = arith.mulf %v198, %c1_5040 : f32
                                %v200 = arith.addf %v199, %c1_720 : f32
                                %v201 = arith.mulf %v200, %v198 : f32
                                %v202 = arith.addf %v201, %c1_120 : f32
                                %v203 = arith.mulf %v202, %v198 : f32
                                %v204 = arith.addf %v203, %c1_24 : f32
                                %v205 = arith.mulf %v204, %v198 : f32
                                %v206 = arith.addf %v205, %c1_6 : f32
                                %v207 = arith.mulf %v206, %v198 : f32
                                %v208 = arith.addf %v207, %half : f32
                                %v209 = arith.mulf %v208, %v198 : f32
                                %v210 = arith.addf %v209, %one_f : f32
                                %v211 = arith.mulf %v210, %v198 : f32
                                %v212 = arith.addf %v211, %one_f : f32
                                %v213 = arith.cmpi slt, %v196, %m126 : i32
                                %v214 = arith.addi %v196, %c127 : i32
                                %v215 = arith.shli %v214, %c23 : i32
                                %v216 = arith.select %v213, %zero_i, %v215 : i32
                                %v217 = arith.bitcast %v216 : i32 to f32
                                %v218 = arith.mulf %v212, %v217 : f32
                                %v219 = arith.mulf %v154, %v190 : f32
                                %v220 = arith.mulf %v219, %v161 : f32
                                %v221 = arith.mulf %v220, %v218 : f32
                                %v222 = arith.addf %a, %v221 : f32
                                scf.yield %v222 : f32
                            }
                            %v223 = arith.mulf %ar, %scale : f32
                            scf.yield %v223 : f32
                        } else {
                            scf.yield %zero_f : f32
                        }
                        %v224 = llvm.getelementptr %qa[%v149] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %aij, %v224 : f32, !llvm.ptr
                        %dij = scf.if %v150 -> (f32) {
                            %dr = scf.for %vj = %zero to %vv step %one iter_args(%a = %zero_f) -> f32 : i64 {
                                %v225 = arith.addi %v144, %vj : i64
                                %v226 = arith.addi %vv_base_cur, %v225 : i64
                                %v227 = llvm.getelementptr %do[%v226] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v228 = llvm.load %v227 : !llvm.ptr -> f32
                                %v229 = arith.addi %v147, %vj : i64
                                %v230 = arith.addi %vv_base_cur, %v229 : i64
                                %v231 = llvm.getelementptr %v[%v230] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v232 = llvm.load %v231 : !llvm.ptr -> f32
                                %v233 = arith.mulf %v228, %v232 : f32
                                %v234 = arith.addf %a, %v233 : f32
                                scf.yield %v234 : f32
                            }
                            %v235 = arith.mulf %dr, %scale : f32
                            scf.yield %v235 : f32
                        } else {
                            scf.yield %zero_f : f32
                        }
                        %v236 = llvm.getelementptr %da[%v149] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %dij, %v236 : f32, !llvm.ptr
                    }
                }
                // dq, dk (intra + inter), dk_inter scratch
                %v237 = arith.subi %c, %one : i64
                %v238 = arith.muli %v237, %kk : i64
                scf.for %j = %zero to %c step %one : i64 {
                    %v239 = arith.muli %j, %kk : i64
                    %v240 = arith.muli %j, %hv : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v241 = arith.addi %v239, %kj : i64
                        %v242 = llvm.getelementptr %gcum[%v241] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v243 = llvm.load %v242 : !llvm.ptr -> f32
                        %v244 = arith.addi %v238, %kj : i64
                        %v245 = llvm.getelementptr %gcum[%v244] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v246 = llvm.load %v245 : !llvm.ptr -> f32
                        %v247 = arith.subf %v246, %v243 : f32
                        %v248 = arith.mulf %v247, %log2e : f32
                        %v249 = arith.addf %v248, %magic : f32
                        %v250 = arith.subf %v249, %magic : f32
                        %v251 = arith.fptosi %v250 : f32 to i32
                        %v252 = arith.mulf %v250, %ln2 : f32
                        %v253 = arith.subf %v247, %v252 : f32
                        %v254 = arith.mulf %v253, %c1_5040 : f32
                        %v255 = arith.addf %v254, %c1_720 : f32
                        %v256 = arith.mulf %v255, %v253 : f32
                        %v257 = arith.addf %v256, %c1_120 : f32
                        %v258 = arith.mulf %v257, %v253 : f32
                        %v259 = arith.addf %v258, %c1_24 : f32
                        %v260 = arith.mulf %v259, %v253 : f32
                        %v261 = arith.addf %v260, %c1_6 : f32
                        %v262 = arith.mulf %v261, %v253 : f32
                        %v263 = arith.addf %v262, %half : f32
                        %v264 = arith.mulf %v263, %v253 : f32
                        %v265 = arith.addf %v264, %one_f : f32
                        %v266 = arith.mulf %v265, %v253 : f32
                        %v267 = arith.addf %v266, %one_f : f32
                        %v268 = arith.cmpi slt, %v251, %m126 : i32
                        %v269 = arith.addi %v251, %c127 : i32
                        %v270 = arith.shli %v269, %c23 : i32
                        %v271 = arith.select %v268, %zero_i, %v270 : i32
                        %v272 = arith.bitcast %v271 : i32 to f32
                        %v273 = arith.mulf %v267, %v272 : f32
                        %vs = scf.for %vj = %zero to %vv step %one iter_args(%a = %zero_f) -> f32 : i64 {
                            %v274 = arith.addi %v240, %vj : i64
                            %v275 = arith.addi %vv_base_cur, %v274 : i64
                            %v276 = llvm.getelementptr %v[%v275] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v277 = llvm.load %v276 : !llvm.ptr -> f32
                            %v278 = arith.muli %kj, %vv : i64
                            %v279 = arith.addi %v278, %vj : i64
                            %v280 = arith.addi %dhc_base, %v279 : i64
                            %v281 = llvm.getelementptr %dhout[%v280] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v282 = llvm.load %v281 : !llvm.ptr -> f32
                            %v283 = arith.mulf %v277, %v282 : f32
                            %v284 = arith.addf %a, %v283 : f32
                            scf.yield %v284 : f32
                        }
                        %v285 = arith.mulf %v273, %vs : f32
                        %v286 = arith.addi %v239, %kj : i64
                        %v287 = llvm.getelementptr %dkint[%v286] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v285, %v287 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v288 = arith.muli %i, %kk : i64
                    %v289 = arith.muli %i, %hk : i64
                    %v290 = arith.muli %i, %hv : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v291 = arith.addi %v288, %kj : i64
                        %v292 = llvm.getelementptr %gcum[%v291] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v293 = llvm.load %v292 : !llvm.ptr -> f32
                        %v294 = arith.mulf %v293, %log2e : f32
                        %v295 = arith.addf %v294, %magic : f32
                        %v296 = arith.subf %v295, %magic : f32
                        %v297 = arith.fptosi %v296 : f32 to i32
                        %v298 = arith.mulf %v296, %ln2 : f32
                        %v299 = arith.subf %v293, %v298 : f32
                        %v300 = arith.mulf %v299, %c1_5040 : f32
                        %v301 = arith.addf %v300, %c1_720 : f32
                        %v302 = arith.mulf %v301, %v299 : f32
                        %v303 = arith.addf %v302, %c1_120 : f32
                        %v304 = arith.mulf %v303, %v299 : f32
                        %v305 = arith.addf %v304, %c1_24 : f32
                        %v306 = arith.mulf %v305, %v299 : f32
                        %v307 = arith.addf %v306, %c1_6 : f32
                        %v308 = arith.mulf %v307, %v299 : f32
                        %v309 = arith.addf %v308, %half : f32
                        %v310 = arith.mulf %v309, %v299 : f32
                        %v311 = arith.addf %v310, %one_f : f32
                        %v312 = arith.mulf %v311, %v299 : f32
                        %v313 = arith.addf %v312, %one_f : f32
                        %v314 = arith.cmpi slt, %v297, %m126 : i32
                        %v315 = arith.addi %v297, %c127 : i32
                        %v316 = arith.shli %v315, %c23 : i32
                        %v317 = arith.select %v314, %zero_i, %v316 : i32
                        %v318 = arith.bitcast %v317 : i32 to f32
                        %v319 = arith.mulf %v313, %v318 : f32
                        %vi = scf.for %vj = %zero to %vv step %one iter_args(%a = %zero_f) -> f32 : i64 {
                            %v320 = arith.addi %v290, %vj : i64
                            %v321 = arith.addi %vv_base_cur, %v320 : i64
                            %v322 = llvm.getelementptr %do[%v321] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v323 = llvm.load %v322 : !llvm.ptr -> f32
                            %v324 = arith.muli %kj, %vv : i64
                            %v325 = arith.addi %v324, %vj : i64
                            %v326 = arith.addi %hc_base, %v325 : i64
                            %v327 = llvm.getelementptr %h[%v326] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v328 = llvm.load %v327 : !llvm.ptr -> f32
                            %v329 = arith.mulf %v323, %v328 : f32
                            %v330 = arith.addf %a, %v329 : f32
                            scf.yield %v330 : f32
                        }
                        %v331 = arith.mulf %v319, %vi : f32
                        %v332 = arith.mulf %v331, %scale : f32
                        %dqi_ = scf.for %j = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
                            %v333 = arith.muli %j, %kk : i64
                            %v334 = arith.muli %j, %hk : i64
                            %v335 = arith.cmpi sle, %j, %i : i64
                            %term335 = scf.if %v335 -> (f32) {
                                %v336 = arith.muli %i, %c : i64
                                %v337 = arith.addi %v336, %j : i64
                                %v338 = llvm.getelementptr %da[%v337] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v339 = llvm.load %v338 : !llvm.ptr -> f32
                                %v340 = arith.addi %v334, %kj : i64
                                %v341 = arith.addi %qk_base_cur, %v340 : i64
                                %v342 = llvm.getelementptr %k[%v341] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v343 = llvm.load %v342 : !llvm.ptr -> f32
                                %v344 = arith.addi %v333, %kj : i64
                                %v345 = llvm.getelementptr %gcum[%v344] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v346 = llvm.load %v345 : !llvm.ptr -> f32
                                %v347 = arith.subf %v293, %v346 : f32
                                %v348 = arith.mulf %v347, %log2e : f32
                                %v349 = arith.addf %v348, %magic : f32
                                %v350 = arith.subf %v349, %magic : f32
                                %v351 = arith.fptosi %v350 : f32 to i32
                                %v352 = arith.mulf %v350, %ln2 : f32
                                %v353 = arith.subf %v347, %v352 : f32
                                %v354 = arith.mulf %v353, %c1_5040 : f32
                                %v355 = arith.addf %v354, %c1_720 : f32
                                %v356 = arith.mulf %v355, %v353 : f32
                                %v357 = arith.addf %v356, %c1_120 : f32
                                %v358 = arith.mulf %v357, %v353 : f32
                                %v359 = arith.addf %v358, %c1_24 : f32
                                %v360 = arith.mulf %v359, %v353 : f32
                                %v361 = arith.addf %v360, %c1_6 : f32
                                %v362 = arith.mulf %v361, %v353 : f32
                                %v363 = arith.addf %v362, %half : f32
                                %v364 = arith.mulf %v363, %v353 : f32
                                %v365 = arith.addf %v364, %one_f : f32
                                %v366 = arith.mulf %v365, %v353 : f32
                                %v367 = arith.addf %v366, %one_f : f32
                                %v368 = arith.cmpi slt, %v351, %m126 : i32
                                %v369 = arith.addi %v351, %c127 : i32
                                %v370 = arith.shli %v369, %c23 : i32
                                %v371 = arith.select %v368, %zero_i, %v370 : i32
                                %v372 = arith.bitcast %v371 : i32 to f32
                                %v373 = arith.mulf %v367, %v372 : f32
                                %v374 = arith.mulf %v339, %v343 : f32
                                %v375 = arith.mulf %v374, %v373 : f32
                                scf.yield %v375 : f32
                            } else {
                                scf.yield %zero_f : f32
                            }
                            %v376 = arith.addf %a, %term335 : f32
                            scf.yield %v376 : f32
                        }
                        %v377 = arith.addf %v332, %dqi_ : f32
                        %v378 = arith.addi %v288, %kj : i64
                        %v379 = llvm.getelementptr %dqi[%v378] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v377, %v379 : f32, !llvm.ptr
                        %v380 = arith.addi %v289, %kj : i64
                        %v381 = arith.addi %qk_base_cur, %v380 : i64
                        %v382 = llvm.getelementptr %out[%v381] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v377, %v382 : f32, !llvm.ptr
                    }
                }
                scf.for %j = %zero to %c step %one : i64 {
                    %v383 = arith.muli %j, %kk : i64
                    %v384 = arith.muli %j, %hk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v385 = arith.addi %v383, %kj : i64
                        %v386 = llvm.getelementptr %gcum[%v385] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v387 = llvm.load %v386 : !llvm.ptr -> f32
                        %dki_ = scf.for %i = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
                            %v388 = arith.muli %i, %kk : i64
                            %v389 = arith.muli %i, %hk : i64
                            %v390 = arith.cmpi sge, %i, %j : i64
                            %term390 = scf.if %v390 -> (f32) {
                                %v391 = arith.muli %i, %c : i64
                                %v392 = arith.addi %v391, %j : i64
                                %v393 = llvm.getelementptr %da[%v392] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v394 = llvm.load %v393 : !llvm.ptr -> f32
                                %v395 = arith.addi %v389, %kj : i64
                                %v396 = arith.addi %qk_base_cur, %v395 : i64
                                %v397 = llvm.getelementptr %q[%v396] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v398 = llvm.load %v397 : !llvm.ptr -> f32
                                %v399 = arith.addi %v388, %kj : i64
                                %v400 = llvm.getelementptr %gcum[%v399] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v401 = llvm.load %v400 : !llvm.ptr -> f32
                                %v402 = arith.subf %v401, %v387 : f32
                                %v403 = arith.mulf %v402, %log2e : f32
                                %v404 = arith.addf %v403, %magic : f32
                                %v405 = arith.subf %v404, %magic : f32
                                %v406 = arith.fptosi %v405 : f32 to i32
                                %v407 = arith.mulf %v405, %ln2 : f32
                                %v408 = arith.subf %v402, %v407 : f32
                                %v409 = arith.mulf %v408, %c1_5040 : f32
                                %v410 = arith.addf %v409, %c1_720 : f32
                                %v411 = arith.mulf %v410, %v408 : f32
                                %v412 = arith.addf %v411, %c1_120 : f32
                                %v413 = arith.mulf %v412, %v408 : f32
                                %v414 = arith.addf %v413, %c1_24 : f32
                                %v415 = arith.mulf %v414, %v408 : f32
                                %v416 = arith.addf %v415, %c1_6 : f32
                                %v417 = arith.mulf %v416, %v408 : f32
                                %v418 = arith.addf %v417, %half : f32
                                %v419 = arith.mulf %v418, %v408 : f32
                                %v420 = arith.addf %v419, %one_f : f32
                                %v421 = arith.mulf %v420, %v408 : f32
                                %v422 = arith.addf %v421, %one_f : f32
                                %v423 = arith.cmpi slt, %v406, %m126 : i32
                                %v424 = arith.addi %v406, %c127 : i32
                                %v425 = arith.shli %v424, %c23 : i32
                                %v426 = arith.select %v423, %zero_i, %v425 : i32
                                %v427 = arith.bitcast %v426 : i32 to f32
                                %v428 = arith.mulf %v422, %v427 : f32
                                %v429 = arith.mulf %v394, %v398 : f32
                                %v430 = arith.mulf %v429, %v428 : f32
                                scf.yield %v430 : f32
                            } else {
                                scf.yield %zero_f : f32
                            }
                            %v431 = arith.addf %a, %term390 : f32
                            scf.yield %v431 : f32
                        }
                        %v432 = arith.addi %v383, %kj : i64
                        %v433 = llvm.getelementptr %dkint[%v432] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v434 = llvm.load %v433 : !llvm.ptr -> f32
                        %v435 = arith.addf %dki_, %v434 : f32
                        %v436 = arith.addi %v383, %kj : i64
                        %v437 = llvm.getelementptr %dki[%v436] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v435, %v437 : f32, !llvm.ptr
                        %v438 = arith.addi %v384, %kj : i64
                        %v439 = arith.addi %qk_base_cur, %v438 : i64
                        %v440 = arith.addi %dk_base, %v439 : i64
                        %v441 = llvm.getelementptr %out[%v440] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v435, %v441 : f32, !llvm.ptr
                    }
                }
                // dv
                %v442 = arith.subi %c, %one : i64
                %v443 = arith.muli %v442, %kk : i64
                scf.for %i = %zero to %c step %one : i64 {
                    %v444 = arith.muli %i, %kk : i64
                    %v445 = arith.muli %i, %hk : i64
                    %v446 = arith.muli %i, %hv : i64
                    scf.for %vj = %zero to %vv step %one : i64 {
                        %in = scf.for %j = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
                            %v447 = arith.cmpi sge, %j, %i : i64
                            %term447 = scf.if %v447 -> (f32) {
                                %v448 = arith.muli %j, %hv : i64
                                %v449 = arith.muli %j, %c : i64
                                %v450 = arith.addi %v449, %i : i64
                                %v451 = llvm.getelementptr %qa[%v450] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v452 = llvm.load %v451 : !llvm.ptr -> f32
                                %v453 = arith.addi %v448, %vj : i64
                                %v454 = arith.addi %vv_base_cur, %v453 : i64
                                %v455 = llvm.getelementptr %do[%v454] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v456 = llvm.load %v455 : !llvm.ptr -> f32
                                %v457 = arith.mulf %v452, %v456 : f32
                                scf.yield %v457 : f32
                            } else {
                                scf.yield %zero_f : f32
                            }
                            %v458 = arith.addf %a, %term447 : f32
                            scf.yield %v458 : f32
                        }
                        %ex = scf.for %kj = %zero to %kk step %one iter_args(%a = %zero_f) -> f32 : i64 {
                            %v459 = arith.addi %v445, %kj : i64
                            %v460 = arith.addi %qk_base_cur, %v459 : i64
                            %v461 = llvm.getelementptr %k[%v460] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v462 = llvm.load %v461 : !llvm.ptr -> f32
                            %v463 = arith.addi %v444, %kj : i64
                            %v464 = llvm.getelementptr %gcum[%v463] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v465 = llvm.load %v464 : !llvm.ptr -> f32
                            %v466 = arith.addi %v443, %kj : i64
                            %v467 = llvm.getelementptr %gcum[%v466] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v468 = llvm.load %v467 : !llvm.ptr -> f32
                            %v469 = arith.subf %v468, %v465 : f32
                            %v470 = arith.mulf %v469, %log2e : f32
                            %v471 = arith.addf %v470, %magic : f32
                            %v472 = arith.subf %v471, %magic : f32
                            %v473 = arith.fptosi %v472 : f32 to i32
                            %v474 = arith.mulf %v472, %ln2 : f32
                            %v475 = arith.subf %v469, %v474 : f32
                            %v476 = arith.mulf %v475, %c1_5040 : f32
                            %v477 = arith.addf %v476, %c1_720 : f32
                            %v478 = arith.mulf %v477, %v475 : f32
                            %v479 = arith.addf %v478, %c1_120 : f32
                            %v480 = arith.mulf %v479, %v475 : f32
                            %v481 = arith.addf %v480, %c1_24 : f32
                            %v482 = arith.mulf %v481, %v475 : f32
                            %v483 = arith.addf %v482, %c1_6 : f32
                            %v484 = arith.mulf %v483, %v475 : f32
                            %v485 = arith.addf %v484, %half : f32
                            %v486 = arith.mulf %v485, %v475 : f32
                            %v487 = arith.addf %v486, %one_f : f32
                            %v488 = arith.mulf %v487, %v475 : f32
                            %v489 = arith.addf %v488, %one_f : f32
                            %v490 = arith.cmpi slt, %v473, %m126 : i32
                            %v491 = arith.addi %v473, %c127 : i32
                            %v492 = arith.shli %v491, %c23 : i32
                            %v493 = arith.select %v490, %zero_i, %v492 : i32
                            %v494 = arith.bitcast %v493 : i32 to f32
                            %v495 = arith.mulf %v489, %v494 : f32
                            %v496 = arith.muli %kj, %vv : i64
                            %v497 = arith.addi %v496, %vj : i64
                            %v498 = arith.addi %dhc_base, %v497 : i64
                            %v499 = llvm.getelementptr %dhout[%v498] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v500 = llvm.load %v499 : !llvm.ptr -> f32
                            %v501 = arith.mulf %v462, %v495 : f32
                            %v502 = arith.mulf %v501, %v500 : f32
                            %v503 = arith.addf %a, %v502 : f32
                            scf.yield %v503 : f32
                        }
                        %v504 = arith.addf %in, %ex : f32
                        %v505 = arith.addi %v446, %vj : i64
                        %v506 = arith.addi %vv_base_cur, %v505 : i64
                        %v507 = arith.addi %dv_base, %v506 : i64
                        %v508 = llvm.getelementptr %out[%v507] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v504, %v508 : f32, !llvm.ptr
                    }
                }
                // dg (reverse cumsum + inter corrections)
                %v509 = arith.subi %c, %one : i64
                %v510 = arith.muli %v509, %kk : i64
                scf.for %kj = %zero to %kk step %one : i64 {
                    %v511 = arith.addi %v510, %kj : i64
                    %v512 = llvm.getelementptr %gcum[%v511] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %v513 = llvm.load %v512 : !llvm.ptr -> f32
                    %v514 = arith.mulf %v513, %log2e : f32
                    %v515 = arith.addf %v514, %magic : f32
                    %v516 = arith.subf %v515, %magic : f32
                    %v517 = arith.fptosi %v516 : f32 to i32
                    %v518 = arith.mulf %v516, %ln2 : f32
                    %v519 = arith.subf %v513, %v518 : f32
                    %v520 = arith.mulf %v519, %c1_5040 : f32
                    %v521 = arith.addf %v520, %c1_720 : f32
                    %v522 = arith.mulf %v521, %v519 : f32
                    %v523 = arith.addf %v522, %c1_120 : f32
                    %v524 = arith.mulf %v523, %v519 : f32
                    %v525 = arith.addf %v524, %c1_24 : f32
                    %v526 = arith.mulf %v525, %v519 : f32
                    %v527 = arith.addf %v526, %c1_6 : f32
                    %v528 = arith.mulf %v527, %v519 : f32
                    %v529 = arith.addf %v528, %half : f32
                    %v530 = arith.mulf %v529, %v519 : f32
                    %v531 = arith.addf %v530, %one_f : f32
                    %v532 = arith.mulf %v531, %v519 : f32
                    %v533 = arith.addf %v532, %one_f : f32
                    %v534 = arith.cmpi slt, %v517, %m126 : i32
                    %v535 = arith.addi %v517, %c127 : i32
                    %v536 = arith.shli %v535, %c23 : i32
                    %v537 = arith.select %v534, %zero_i, %v536 : i32
                    %v538 = arith.bitcast %v537 : i32 to f32
                    %v539 = arith.mulf %v533, %v538 : f32
                    %hv_ = scf.for %vj = %zero to %vv step %one iter_args(%a = %zero_f) -> f32 : i64 {
                        %v540 = arith.muli %kj, %vv : i64
                        %v541 = arith.addi %v540, %vj : i64
                        %v542 = arith.addi %hc_base, %v541 : i64
                        %v543 = llvm.getelementptr %h[%v542] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v544 = llvm.load %v543 : !llvm.ptr -> f32
                        %v545 = arith.muli %kj, %vv : i64
                        %v546 = arith.addi %v545, %vj : i64
                        %v547 = arith.addi %dhc_base, %v546 : i64
                        %v548 = llvm.getelementptr %dhout[%v547] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v549 = llvm.load %v548 : !llvm.ptr -> f32
                        %v550 = arith.mulf %v544, %v549 : f32
                        %v551 = arith.addf %a, %v550 : f32
                        scf.yield %v551 : f32
                    }
                    %v552 = arith.mulf %v539, %hv_ : f32
                    %c2 = scf.for %i = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
                        %v553 = arith.muli %i, %kk : i64
                        %v554 = arith.muli %i, %hk : i64
                        %v555 = arith.addi %v554, %kj : i64
                        %v556 = arith.addi %qk_base_cur, %v555 : i64
                        %v557 = llvm.getelementptr %k[%v556] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v558 = llvm.load %v557 : !llvm.ptr -> f32
                        %v559 = arith.addi %v553, %kj : i64
                        %v560 = llvm.getelementptr %dkint[%v559] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v561 = llvm.load %v560 : !llvm.ptr -> f32
                        %v562 = arith.mulf %v558, %v561 : f32
                        %v563 = arith.addf %a, %v562 : f32
                        scf.yield %v563 : f32
                    }
                    %dgfin = scf.for %i = %zero to %c step %one iter_args(%acc = %zero_f) -> f32 : i64 {
                        %v564 = arith.subi %c, %one : i64
                        %v565 = arith.subi %v564, %i : i64
                        %v566 = arith.muli %v565, %kk : i64
                        %v567 = arith.muli %v565, %hk : i64
                        %v568 = arith.addi %v566, %kj : i64
                        %v569 = arith.addi %v567, %kj : i64
                        %v570 = arith.addi %qk_base_cur, %v569 : i64
                        %v571 = llvm.getelementptr %q[%v570] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v572 = llvm.load %v571 : !llvm.ptr -> f32
                        %v573 = arith.addi %qk_base_cur, %v569 : i64
                        %v574 = llvm.getelementptr %k[%v573] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v575 = llvm.load %v574 : !llvm.ptr -> f32
                        %v576 = llvm.getelementptr %dqi[%v568] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v577 = llvm.load %v576 : !llvm.ptr -> f32
                        %v578 = llvm.getelementptr %dki[%v568] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v579 = llvm.load %v578 : !llvm.ptr -> f32
                        %v580 = arith.mulf %v572, %v577 : f32
                        %v581 = arith.mulf %v575, %v579 : f32
                        %v582 = arith.subf %v580, %v581 : f32
                        %v583 = arith.cmpi eq, %i, %zero : i64
                        %v584 = arith.addf %v552, %c2 : f32
                        %v585 = arith.select %v583, %v584, %zero_f : f32
                        %v586 = arith.addf %acc, %v582 : f32
                        %v587 = arith.addf %v586, %v585 : f32
                        %v588 = arith.addi %qk_base_cur, %v569 : i64
                        %v589 = arith.addi %dg_base, %v588 : i64
                        %v590 = llvm.getelementptr %out[%v589] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v587, %v590 : f32, !llvm.ptr
                        scf.yield %v587 : f32
                    }
                }
            }
        }
    }
    return %ok : i32
    }
    }
