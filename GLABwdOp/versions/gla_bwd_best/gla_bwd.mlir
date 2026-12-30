    // Baseline (direct translation) of TileOps GLABwdOp on the ame_current target: scalar FP32
    // two-pass backward with one scalar exp per gated multiply (as in the semantics note).
    // TileOps GLABwdOp (ops/gla.py:162; golden benchmarks/ops/bench_gla_chunkwise.py:70-82
    // autograd on gla_fwd_chunked_torch), layout BTHD, has_initial_state=False, scale=K**-0.5.
    // ABI: ame_gla_bwd(q, k, v, g, h, do, dht, out, b, t, hdim, k, v, c) -> i32 (0 = success).
    // Output layout (f32 elements): dq = out[0 .. nqk), dk = out[nqk .. 2nqk),
    //   dv = out[2nqk .. 2nqk+nv), dg = out[2nqk+nv .. 2nqk+nv+nqk).
    // v1 (T1): per-row exp() hoisted; every term is a plain GEMM + elementwise scale. Scalar f32.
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
    %cv = arith.muli %c, %vv : i64
    %cc = arith.muli %c, %c : i64
    %ncm1 = arith.subi %nc, %one : i64
    %nc_kv = arith.muli %nc, %kv : i64
    %hk = arith.muli %hdim, %kk : i64
    %hv = arith.muli %hdim, %vv : i64
    %chk = arith.muli %c, %hk : i64
    %chv = arith.muli %c, %hv : i64
    %nn = arith.addi %zero, %zero : i64
    %mm = arith.addi %zero, %zero : i64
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
    %qa = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %da = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %dqi = llvm.alloca %ck x f32 : (i64) -> !llvm.ptr
    %dki = llvm.alloca %ck x f32 : (i64) -> !llvm.ptr
    %dkint = llvm.alloca %ck x f32 : (i64) -> !llvm.ptr
    %tmpk = llvm.alloca %ck x f32 : (i64) -> !llvm.ptr
    %tmpv = llvm.alloca %cv x f32 : (i64) -> !llvm.ptr
    %tmpv2 = llvm.alloca %cv x f32 : (i64) -> !llvm.ptr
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
                // egc = exp(gc), eigc = exp(-gc): 2*C*K exp() per chunk
                scf.for %i = %zero to %c step %one : i64 {
                    %v142 = arith.muli %i, %kk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v143 = arith.addi %v142, %kj : i64
                        %v144 = llvm.getelementptr %gcum[%v143] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v145 = llvm.load %v144 : !llvm.ptr -> f32
                        %v146 = arith.mulf %v145, %log2e : f32
                        %v147 = arith.addf %v146, %magic : f32
                        %v148 = arith.subf %v147, %magic : f32
                        %v149 = arith.fptosi %v148 : f32 to i32
                        %v150 = arith.mulf %v148, %ln2 : f32
                        %v151 = arith.subf %v145, %v150 : f32
                        %v152 = arith.mulf %v151, %c1_5040 : f32
                        %v153 = arith.addf %v152, %c1_720 : f32
                        %v154 = arith.mulf %v153, %v151 : f32
                        %v155 = arith.addf %v154, %c1_120 : f32
                        %v156 = arith.mulf %v155, %v151 : f32
                        %v157 = arith.addf %v156, %c1_24 : f32
                        %v158 = arith.mulf %v157, %v151 : f32
                        %v159 = arith.addf %v158, %c1_6 : f32
                        %v160 = arith.mulf %v159, %v151 : f32
                        %v161 = arith.addf %v160, %half : f32
                        %v162 = arith.mulf %v161, %v151 : f32
                        %v163 = arith.addf %v162, %one_f : f32
                        %v164 = arith.mulf %v163, %v151 : f32
                        %v165 = arith.addf %v164, %one_f : f32
                        %v166 = arith.cmpi slt, %v149, %m126 : i32
                        %v167 = arith.addi %v149, %c127 : i32
                        %v168 = arith.shli %v167, %c23 : i32
                        %v169 = arith.select %v166, %zero_i, %v168 : i32
                        %v170 = arith.bitcast %v169 : i32 to f32
                        %v171 = arith.mulf %v165, %v170 : f32
                        %v172 = arith.addi %v142, %kj : i64
                        %v173 = llvm.getelementptr %egc[%v172] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v171, %v173 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v174 = arith.muli %i, %kk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v175 = arith.addi %v174, %kj : i64
                        %v176 = llvm.getelementptr %gcum[%v175] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v177 = llvm.load %v176 : !llvm.ptr -> f32
                        %v178 = arith.constant -1.0 : f32
                        %v179 = arith.mulf %v177, %v178 : f32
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
                        %v206 = arith.addi %v174, %kj : i64
                        %v207 = llvm.getelementptr %eigc[%v206] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v205, %v207 : f32, !llvm.ptr
                    }
                }
                // qg = q*egc*scale, ku = k*eigc
                scf.for %i = %zero to %c step %one : i64 {
                    %v208 = arith.muli %i, %kk : i64
                    %v209 = arith.muli %i, %hk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v210 = arith.addi %v209, %kj : i64
                        %v211 = arith.addi %qk_base_cur, %v210 : i64
                        %v212 = llvm.getelementptr %q[%v211] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v213 = llvm.load %v212 : !llvm.ptr -> f32
                        %v214 = arith.addi %v208, %kj : i64
                        %v215 = llvm.getelementptr %egc[%v214] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v216 = llvm.load %v215 : !llvm.ptr -> f32
                        %v217 = arith.mulf %v213, %v216 : f32
                        %v218 = arith.addi %v208, %kj : i64
                        %v219 = llvm.getelementptr %qg[%v218] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v217, %v219 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v220 = arith.muli %i, %kk : i64
                    %v221 = arith.muli %i, %hk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v222 = arith.addi %v221, %kj : i64
                        %v223 = arith.addi %qk_base_cur, %v222 : i64
                        %v224 = llvm.getelementptr %k[%v223] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v225 = llvm.load %v224 : !llvm.ptr -> f32
                        %v226 = arith.addi %v220, %kj : i64
                        %v227 = llvm.getelementptr %eigc[%v226] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v228 = llvm.load %v227 : !llvm.ptr -> f32
                        %v229 = arith.mulf %v225, %v228 : f32
                        %v230 = arith.addi %v220, %kj : i64
                        %v231 = llvm.getelementptr %ku[%v230] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v229, %v231 : f32, !llvm.ptr
                    }
                }
                // dA = tril(scale * do . v^T)
                scf.for %i = %zero to %c step %one : i64 {
                    %v232 = arith.muli %i, %hv : i64
                    %v233 = arith.muli %i, %c : i64
                    scf.for %j = %zero to %c step %one : i64 {
                        %v234 = arith.muli %j, %hv : i64
                        %v235 = arith.cmpi sle, %j, %i : i64
                        %dij = scf.if %v235 -> (f32) {
                            %dr = scf.for %vj = %zero to %vv step %one iter_args(%a = %zero_f) -> f32 : i64 {
                                %v236 = arith.addi %v232, %vj : i64
                                %v237 = arith.addi %vv_base_cur, %v236 : i64
                                %v238 = llvm.getelementptr %do[%v237] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v239 = llvm.load %v238 : !llvm.ptr -> f32
                                %v240 = arith.addi %v234, %vj : i64
                                %v241 = arith.addi %vv_base_cur, %v240 : i64
                                %v242 = llvm.getelementptr %v[%v241] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v243 = llvm.load %v242 : !llvm.ptr -> f32
                                %v244 = arith.mulf %v239, %v243 : f32
                                %v245 = arith.addf %a, %v244 : f32
                                scf.yield %v245 : f32
                            }
                            %v246 = arith.mulf %dr, %scale : f32
                            scf.yield %v246 : f32
                        } else {
                            scf.yield %zero_f : f32
                        }
                        %v247 = arith.addi %v233, %j : i64
                        %v248 = llvm.getelementptr %da[%v247] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %dij, %v248 : f32, !llvm.ptr
                    }
                }
                // A = tril(qg . ku^T)
                scf.for %i = %zero to %c step %one : i64 {
                    %v249 = arith.muli %i, %kk : i64
                    %v250 = arith.muli %i, %c : i64
                    scf.for %j = %zero to %c step %one : i64 {
                        %v251 = arith.muli %j, %kk : i64
                        %v252 = arith.cmpi sle, %j, %i : i64
                        %dij = scf.if %v252 -> (f32) {
                            %dr = scf.for %kj = %zero to %kk step %one iter_args(%a = %zero_f) -> f32 : i64 {
                                %v253 = arith.addi %v249, %kj : i64
                                %v254 = llvm.getelementptr %qg[%v253] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v255 = llvm.load %v254 : !llvm.ptr -> f32
                                %v256 = arith.addi %v251, %kj : i64
                                %v257 = llvm.getelementptr %ku[%v256] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %v258 = llvm.load %v257 : !llvm.ptr -> f32
                                %v259 = arith.mulf %v255, %v258 : f32
                                %v260 = arith.addf %a, %v259 : f32
                                scf.yield %v260 : f32
                            }
                            %v261 = arith.mulf %dr, %scale : f32
                            scf.yield %v261 : f32
                        } else {
                            scf.yield %zero_f : f32
                        }
                        %v262 = arith.addi %v250, %j : i64
                        %v263 = llvm.getelementptr %qa[%v262] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %dij, %v263 : f32, !llvm.ptr
                    }
                }
                // dhd[k][v] = exp(gl[k]) * dh[k][v];  dkint = eigc * (v . dhd^T)
                %v264 = arith.subi %c, %one : i64
                %v265 = arith.muli %v264, %kk : i64
                scf.for %kj = %zero to %kk step %one : i64 {
                    %v266 = arith.addi %v265, %kj : i64
                    %v267 = llvm.getelementptr %gcum[%v266] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %v268 = llvm.load %v267 : !llvm.ptr -> f32
                    %v269 = arith.mulf %v268, %log2e : f32
                    %v270 = arith.addf %v269, %magic : f32
                    %v271 = arith.subf %v270, %magic : f32
                    %v272 = arith.fptosi %v271 : f32 to i32
                    %v273 = arith.mulf %v271, %ln2 : f32
                    %v274 = arith.subf %v268, %v273 : f32
                    %v275 = arith.mulf %v274, %c1_5040 : f32
                    %v276 = arith.addf %v275, %c1_720 : f32
                    %v277 = arith.mulf %v276, %v274 : f32
                    %v278 = arith.addf %v277, %c1_120 : f32
                    %v279 = arith.mulf %v278, %v274 : f32
                    %v280 = arith.addf %v279, %c1_24 : f32
                    %v281 = arith.mulf %v280, %v274 : f32
                    %v282 = arith.addf %v281, %c1_6 : f32
                    %v283 = arith.mulf %v282, %v274 : f32
                    %v284 = arith.addf %v283, %half : f32
                    %v285 = arith.mulf %v284, %v274 : f32
                    %v286 = arith.addf %v285, %one_f : f32
                    %v287 = arith.mulf %v286, %v274 : f32
                    %v288 = arith.addf %v287, %one_f : f32
                    %v289 = arith.cmpi slt, %v272, %m126 : i32
                    %v290 = arith.addi %v272, %c127 : i32
                    %v291 = arith.shli %v290, %c23 : i32
                    %v292 = arith.select %v289, %zero_i, %v291 : i32
                    %v293 = arith.bitcast %v292 : i32 to f32
                    %v294 = arith.mulf %v288, %v293 : f32
                    %v295 = llvm.getelementptr %tmpk[%kj] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v294, %v295 : f32, !llvm.ptr
                    scf.for %vj = %zero to %vv step %one : i64 {
                        %v296 = arith.muli %kj, %vv : i64
                        %v297 = arith.addi %v296, %vj : i64
                        %v298 = arith.addi %dhc_base, %v297 : i64
                        %v299 = llvm.getelementptr %dhout[%v298] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v300 = llvm.load %v299 : !llvm.ptr -> f32
                        %v301 = arith.mulf %v300, %v294 : f32
                        %v302 = arith.muli %kj, %vv : i64
                        %v303 = arith.addi %v302, %vj : i64
                        %v304 = llvm.getelementptr %dhd[%v303] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v301, %v304 : f32, !llvm.ptr
                    }
                }
                scf.for %j = %zero to %c step %one : i64 {
                    %v305 = arith.muli %j, %hv : i64
                    %v306 = arith.muli %j, %kk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %r = scf.for %vj = %zero to %vv step %one iter_args(%a = %zero_f) -> f32 : i64 {
                            %v307 = arith.addi %v305, %vj : i64
                            %v308 = arith.addi %vv_base_cur, %v307 : i64
                            %v309 = llvm.getelementptr %v[%v308] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v310 = llvm.load %v309 : !llvm.ptr -> f32
                            %v311 = arith.muli %kj, %vv : i64
                            %v312 = arith.addi %v311, %vj : i64
                            %v313 = llvm.getelementptr %dhd[%v312] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v314 = llvm.load %v313 : !llvm.ptr -> f32
                            %v315 = arith.mulf %v310, %v314 : f32
                            %v316 = arith.addf %a, %v315 : f32
                            scf.yield %v316 : f32
                        }
                        %v317 = arith.addi %v306, %kj : i64
                        %v318 = llvm.getelementptr %dkint[%v317] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %r, %v318 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v319 = arith.muli %i, %kk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v320 = arith.addi %v319, %kj : i64
                        %v321 = llvm.getelementptr %dkint[%v320] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v322 = llvm.load %v321 : !llvm.ptr -> f32
                        %v323 = arith.addi %v319, %kj : i64
                        %v324 = llvm.getelementptr %eigc[%v323] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v325 = llvm.load %v324 : !llvm.ptr -> f32
                        %v326 = arith.mulf %v322, %v325 : f32
                        %v327 = arith.addi %v319, %kj : i64
                        %v328 = llvm.getelementptr %dkint[%v327] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v326, %v328 : f32, !llvm.ptr
                    }
                }
                // dq = egc*(tril(dA).ku) + scale*egc*(do.h^T)
                scf.for %i = %zero to %c step %one : i64 {
                    %v329 = arith.muli %i, %hv : i64
                    %v330 = arith.muli %i, %kk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %r = scf.for %vj = %zero to %vv step %one iter_args(%a = %zero_f) -> f32 : i64 {
                            %v331 = arith.addi %v329, %vj : i64
                            %v332 = arith.addi %vv_base_cur, %v331 : i64
                            %v333 = llvm.getelementptr %do[%v332] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v334 = llvm.load %v333 : !llvm.ptr -> f32
                            %v335 = arith.muli %kj, %vv : i64
                            %v336 = arith.addi %v335, %vj : i64
                            %v337 = arith.addi %hc_base, %v336 : i64
                            %v338 = llvm.getelementptr %h[%v337] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v339 = llvm.load %v338 : !llvm.ptr -> f32
                            %v340 = arith.mulf %v334, %v339 : f32
                            %v341 = arith.addf %a, %v340 : f32
                            scf.yield %v341 : f32
                        }
                        %v342 = arith.addi %v330, %kj : i64
                        %v343 = llvm.getelementptr %dqi[%v342] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %r, %v343 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v344 = arith.muli %i, %kk : i64
                    %v345 = arith.muli %i, %c : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %r = scf.for %j = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
                            %v346 = arith.muli %j, %kk : i64
                            %v347 = arith.addi %v345, %j : i64
                            %v348 = llvm.getelementptr %da[%v347] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v349 = llvm.load %v348 : !llvm.ptr -> f32
                            %v350 = arith.addi %v346, %kj : i64
                            %v351 = llvm.getelementptr %ku[%v350] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v352 = llvm.load %v351 : !llvm.ptr -> f32
                            %v353 = arith.mulf %v349, %v352 : f32
                            %v354 = arith.addf %a, %v353 : f32
                            scf.yield %v354 : f32
                        }
                        %v355 = arith.addi %v344, %kj : i64
                        %v356 = llvm.getelementptr %tmpk[%v355] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %r, %v356 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v357 = arith.muli %i, %kk : i64
                    %v358 = arith.muli %i, %hk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v359 = arith.addi %v357, %kj : i64
                        %v360 = llvm.getelementptr %dqi[%v359] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v361 = llvm.load %v360 : !llvm.ptr -> f32
                        %v362 = arith.addi %v357, %kj : i64
                        %v363 = llvm.getelementptr %tmpk[%v362] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v364 = llvm.load %v363 : !llvm.ptr -> f32
                        %v365 = arith.addi %v357, %kj : i64
                        %v366 = llvm.getelementptr %egc[%v365] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v367 = llvm.load %v366 : !llvm.ptr -> f32
                        %v368 = arith.mulf %v364, %v367 : f32
                        %v369 = arith.mulf %v361, %v367 : f32
                        %v370 = arith.mulf %v369, %scale : f32
                        %v371 = arith.addf %v368, %v370 : f32
                        %v372 = arith.addi %v357, %kj : i64
                        %v373 = llvm.getelementptr %dqi[%v372] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v371, %v373 : f32, !llvm.ptr
                        %v374 = arith.addi %v358, %kj : i64
                        %v375 = arith.addi %qk_base_cur, %v374 : i64
                        %v376 = llvm.getelementptr %out[%v375] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v371, %v376 : f32, !llvm.ptr
                    }
                }
                // dk = eigc*(tril(dA)^T.qg) + dkint
                scf.for %j = %zero to %c step %one : i64 {
                    %v377 = arith.muli %j, %kk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %r = scf.for %i = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
                            %v378 = arith.muli %i, %c : i64
                            %v379 = arith.addi %v378, %j : i64
                            %v380 = llvm.getelementptr %da[%v379] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v381 = llvm.load %v380 : !llvm.ptr -> f32
                            %v382 = arith.muli %i, %kk : i64
                            %v383 = arith.addi %v382, %kj : i64
                            %v384 = llvm.getelementptr %qg[%v383] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v385 = llvm.load %v384 : !llvm.ptr -> f32
                            %v386 = arith.mulf %v381, %v385 : f32
                            %v387 = arith.addf %a, %v386 : f32
                            scf.yield %v387 : f32
                        }
                        %v388 = arith.addi %v377, %kj : i64
                        %v389 = llvm.getelementptr %tmpk[%v388] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %r, %v389 : f32, !llvm.ptr
                    }
                }
                scf.for %j = %zero to %c step %one : i64 {
                    %v390 = arith.muli %j, %kk : i64
                    %v391 = arith.muli %j, %hk : i64
                    scf.for %kj = %zero to %kk step %one : i64 {
                        %v392 = arith.addi %v390, %kj : i64
                        %v393 = llvm.getelementptr %tmpk[%v392] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v394 = llvm.load %v393 : !llvm.ptr -> f32
                        %v395 = arith.addi %v390, %kj : i64
                        %v396 = llvm.getelementptr %eigc[%v395] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v397 = llvm.load %v396 : !llvm.ptr -> f32
                        %v398 = arith.addi %v390, %kj : i64
                        %v399 = llvm.getelementptr %dkint[%v398] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v400 = llvm.load %v399 : !llvm.ptr -> f32
                        %v401 = arith.mulf %v394, %v397 : f32
                        %v402 = arith.addf %v401, %v400 : f32
                        %v403 = arith.addi %v390, %kj : i64
                        %v404 = llvm.getelementptr %dki[%v403] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v402, %v404 : f32, !llvm.ptr
                        %v405 = arith.addi %v391, %kj : i64
                        %v406 = arith.addi %qk_base_cur, %v405 : i64
                        %v407 = arith.addi %dk_base, %v406 : i64
                        %v408 = llvm.getelementptr %out[%v407] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v402, %v408 : f32, !llvm.ptr
                    }
                }
                // dv = A^T.do + ku.dhd
                scf.for %i = %zero to %c step %one : i64 {
                    %v409 = arith.muli %i, %vv : i64
                    scf.for %vj = %zero to %vv step %one : i64 {
                        %r = scf.for %j = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
                            %v410 = arith.muli %j, %hv : i64
                            %v411 = arith.muli %j, %c : i64
                            %v412 = arith.addi %v411, %i : i64
                            %v413 = llvm.getelementptr %qa[%v412] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v414 = llvm.load %v413 : !llvm.ptr -> f32
                            %v415 = arith.addi %v410, %vj : i64
                            %v416 = arith.addi %vv_base_cur, %v415 : i64
                            %v417 = llvm.getelementptr %do[%v416] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v418 = llvm.load %v417 : !llvm.ptr -> f32
                            %v419 = arith.mulf %v414, %v418 : f32
                            %v420 = arith.addf %a, %v419 : f32
                            scf.yield %v420 : f32
                        }
                        %v421 = arith.addi %v409, %vj : i64
                        %v422 = llvm.getelementptr %tmpv[%v421] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %r, %v422 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v423 = arith.muli %i, %vv : i64
                    %v424 = arith.muli %i, %kk : i64
                    scf.for %vj = %zero to %vv step %one : i64 {
                        %r = scf.for %kj = %zero to %kk step %one iter_args(%a = %zero_f) -> f32 : i64 {
                            %v425 = arith.addi %v424, %kj : i64
                            %v426 = llvm.getelementptr %ku[%v425] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v427 = llvm.load %v426 : !llvm.ptr -> f32
                            %v428 = arith.muli %kj, %vv : i64
                            %v429 = arith.addi %v428, %vj : i64
                            %v430 = llvm.getelementptr %dhd[%v429] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v431 = llvm.load %v430 : !llvm.ptr -> f32
                            %v432 = arith.mulf %v427, %v431 : f32
                            %v433 = arith.addf %a, %v432 : f32
                            scf.yield %v433 : f32
                        }
                        %v434 = arith.addi %v423, %vj : i64
                        %v435 = llvm.getelementptr %tmpv2[%v434] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %r, %v435 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %one : i64 {
                    %v436 = arith.muli %i, %vv : i64
                    %v437 = arith.muli %i, %hv : i64
                    scf.for %vj = %zero to %vv step %one : i64 {
                        %v438 = arith.addi %v436, %vj : i64
                        %v439 = llvm.getelementptr %tmpv[%v438] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v440 = llvm.load %v439 : !llvm.ptr -> f32
                        %v441 = arith.addi %v436, %vj : i64
                        %v442 = llvm.getelementptr %tmpv2[%v441] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v443 = llvm.load %v442 : !llvm.ptr -> f32
                        %v444 = arith.addf %v440, %v443 : f32
                        %v445 = arith.addi %v437, %vj : i64
                        %v446 = arith.addi %vv_base_cur, %v445 : i64
                        %v447 = arith.addi %dv_base, %v446 : i64
                        %v448 = llvm.getelementptr %out[%v447] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v444, %v448 : f32, !llvm.ptr
                    }
                }
                // dg = revcum_i(q*dq - k*dk) + [i==C-1]*(egl*sum_v h.dh + sum_i k*dkint)
                scf.for %kj = %zero to %kk step %one : i64 {
                    %v449 = llvm.getelementptr %tmpk[%kj] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %v450 = llvm.load %v449 : !llvm.ptr -> f32
                    %hv_ = scf.for %vj = %zero to %vv step %one iter_args(%a = %zero_f) -> f32 : i64 {
                        %v451 = arith.muli %kj, %vv : i64
                        %v452 = arith.addi %v451, %vj : i64
                        %v453 = arith.addi %hc_base, %v452 : i64
                        %v454 = llvm.getelementptr %h[%v453] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v455 = llvm.load %v454 : !llvm.ptr -> f32
                        %v456 = arith.muli %kj, %vv : i64
                        %v457 = arith.addi %v456, %vj : i64
                        %v458 = arith.addi %dhc_base, %v457 : i64
                        %v459 = llvm.getelementptr %dhout[%v458] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v460 = llvm.load %v459 : !llvm.ptr -> f32
                        %v461 = arith.mulf %v455, %v460 : f32
                        %v462 = arith.addf %a, %v461 : f32
                        scf.yield %v462 : f32
                    }
                    %v463 = arith.mulf %v450, %hv_ : f32
                    %c2 = scf.for %i = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
                        %v464 = arith.muli %i, %kk : i64
                        %v465 = arith.muli %i, %hk : i64
                        %v466 = arith.addi %v465, %kj : i64
                        %v467 = arith.addi %qk_base_cur, %v466 : i64
                        %v468 = llvm.getelementptr %k[%v467] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v469 = llvm.load %v468 : !llvm.ptr -> f32
                        %v470 = arith.addi %v464, %kj : i64
                        %v471 = llvm.getelementptr %dkint[%v470] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v472 = llvm.load %v471 : !llvm.ptr -> f32
                        %v473 = arith.mulf %v469, %v472 : f32
                        %v474 = arith.addf %a, %v473 : f32
                        scf.yield %v474 : f32
                    }
                    %dgfin = scf.for %i = %zero to %c step %one iter_args(%acc = %zero_f) -> f32 : i64 {
                        %v475 = arith.subi %c, %one : i64
                        %v476 = arith.subi %v475, %i : i64
                        %v477 = arith.muli %v476, %kk : i64
                        %v478 = arith.muli %v476, %hk : i64
                        %v479 = arith.addi %v478, %kj : i64
                        %v480 = arith.addi %qk_base_cur, %v479 : i64
                        %v481 = llvm.getelementptr %q[%v480] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v482 = llvm.load %v481 : !llvm.ptr -> f32
                        %v483 = arith.addi %v478, %kj : i64
                        %v484 = arith.addi %qk_base_cur, %v483 : i64
                        %v485 = llvm.getelementptr %k[%v484] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v486 = llvm.load %v485 : !llvm.ptr -> f32
                        %v487 = arith.addi %v477, %kj : i64
                        %v488 = llvm.getelementptr %dqi[%v487] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v489 = llvm.load %v488 : !llvm.ptr -> f32
                        %v490 = arith.addi %v477, %kj : i64
                        %v491 = llvm.getelementptr %dki[%v490] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v492 = llvm.load %v491 : !llvm.ptr -> f32
                        %v493 = arith.mulf %v482, %v489 : f32
                        %v494 = arith.mulf %v486, %v492 : f32
                        %v495 = arith.subf %v493, %v494 : f32
                        %v496 = arith.cmpi eq, %i, %zero : i64
                        %v497 = arith.addf %v463, %c2 : f32
                        %v498 = arith.select %v496, %v497, %zero_f : f32
                        %v499 = arith.addf %acc, %v495 : f32
                        %v500 = arith.addf %v499, %v498 : f32
                        %v501 = arith.addi %v478, %kj : i64
                        %v502 = arith.addi %qk_base_cur, %v501 : i64
                        %v503 = arith.addi %dg_base, %v502 : i64
                        %v504 = llvm.getelementptr %out[%v503] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v500, %v504 : f32, !llvm.ptr
                        scf.yield %v500 : f32
                    }
                }
            }
        }
    }
    return %ok : i32
    }
    }
