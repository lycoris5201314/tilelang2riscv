    // v3 (T1/T2 scalar): two output rows/cols share every B/A load, llvm.intr.fma per MAC, tril by
    // loop bounds, no select/scf.if inside GEMM bodies, epilogues folded into the GEMM stores, no
    // staging copies, pass-1 exp() hoisted out of the innermost loop.  Formulas identical to v1_t1.
    // ABI: ame_gla_bwd(q, k, v, g, h, do, dht, out, b, t, hdim, k, v, c) -> i32 (0 = success).
    // Output layout (f32 elements): dq = out[0 .. nqk), dk = out[nqk .. 2nqk), dv = out[2nqk .. 2nqk+nv),
    //   dg = out[2nqk+nv .. 2nqk+nv+nqk).
    module {
      func.func @ame_gla_bwd(%q: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr, %g: !llvm.ptr, %h: !llvm.ptr, %do: !llvm.ptr, %dht: !llvm.ptr, %out: !llvm.ptr, %b: i64, %t: i64, %hdim: i64, %kk: i64, %vv: i64, %c: i64) -> i32 {
    // v7: v5 + k-unroll x2 in the 2x4 GEMMs, fused branch-free gcum+exp+copy (eigc = 1/egc), dg reads out --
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
                scf.for %kj = %zero to %kk step %one : i64 {
                    scf.for %i = %zero to %c step %one iter_args(%prev = %zero_f) -> f32 : i64 {
                        %v21 = arith.muli %i, %kk : i64
                        %v22 = arith.addi %v21, %kj : i64
                        %v23 = arith.muli %i, %hk : i64
                        %v24 = arith.addi %v23, %kj : i64
                        %v25 = arith.addi %v18, %v24 : i64
                        %v26 = llvm.getelementptr %g[%v25] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v27 = llvm.load %v26 : !llvm.ptr -> f32
                        %v28 = arith.addf %v27, %prev : f32
                        %v29 = llvm.getelementptr %gcum[%v22] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v28, %v29 : f32, !llvm.ptr
                        %v30 = arith.mulf %v28, %log2e : f32
                        %v31 = arith.addf %v30, %magic : f32
                        %v32 = arith.subf %v31, %magic : f32
                        %v33 = arith.fptosi %v32 : f32 to i32
                        %v34 = arith.mulf %v32, %ln2 : f32
                        %v35 = arith.subf %v28, %v34 : f32
                        %v36 = arith.mulf %v35, %c1_5040 : f32
                        %v37 = arith.addf %v36, %c1_720 : f32
                        %v38 = arith.mulf %v37, %v35 : f32
                        %v39 = arith.addf %v38, %c1_120 : f32
                        %v40 = arith.mulf %v39, %v35 : f32
                        %v41 = arith.addf %v40, %c1_24 : f32
                        %v42 = arith.mulf %v41, %v35 : f32
                        %v43 = arith.addf %v42, %c1_6 : f32
                        %v44 = arith.mulf %v43, %v35 : f32
                        %v45 = arith.addf %v44, %half : f32
                        %v46 = arith.mulf %v45, %v35 : f32
                        %v47 = arith.addf %v46, %one_f : f32
                        %v48 = arith.mulf %v47, %v35 : f32
                        %v49 = arith.addf %v48, %one_f : f32
                        %v50 = arith.cmpi slt, %v33, %m126 : i32
                        %v51 = arith.addi %v33, %c127 : i32
                        %v52 = arith.shli %v51, %c23 : i32
                        %v53 = arith.select %v50, %zero_i, %v52 : i32
                        %v54 = arith.bitcast %v53 : i32 to f32
                        %v55 = arith.mulf %v49, %v54 : f32
                        %v56 = llvm.getelementptr %egc[%v22] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v55, %v56 : f32, !llvm.ptr
                        %v57 = arith.divf %one_f, %v55 : f32
                        %v58 = llvm.getelementptr %eigc[%v22] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v57, %v58 : f32, !llvm.ptr
                        %v59 = arith.muli %i, %hk : i64
                        %v60 = arith.addi %v59, %kj : i64
                        %v61 = arith.addi %v18, %v60 : i64
                        %v62 = llvm.getelementptr %q[%v61] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v63 = llvm.load %v62 : !llvm.ptr -> f32
                        %v64 = arith.muli %i, %hk : i64
                        %v65 = arith.addi %v64, %kj : i64
                        %v66 = arith.addi %v18, %v65 : i64
                        %v67 = llvm.getelementptr %k[%v66] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v68 = llvm.load %v67 : !llvm.ptr -> f32
                        %v69 = llvm.getelementptr %eigc[%v22] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v70 = llvm.load %v69 : !llvm.ptr -> f32
                        %v71 = arith.mulf %v63, %v55 : f32
                        %v72 = arith.mulf %v71, %scale : f32
                        %v73 = llvm.getelementptr %qg[%v22] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v72, %v73 : f32, !llvm.ptr
                        %v74 = arith.mulf %v68, %v70 : f32
                        %v75 = llvm.getelementptr %ku[%v22] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v74, %v75 : f32, !llvm.ptr
                        scf.yield %v28 : f32
                    }
                }
                %v76 = arith.muli %v15, %kv : i64
                scf.for %zi = %zero to %kv step %one : i64 {
                    %v77 = llvm.getelementptr %dh[%zi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %v78 = llvm.load %v77 : !llvm.ptr -> f32
                    %v79 = arith.addi %v76, %zi : i64
                    %v80 = llvm.getelementptr %dhout[%v79] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v78, %v80 : f32, !llvm.ptr
                }
                scf.for %i = %zero to %kk step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %vv step %four : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %j2 = arith.addi %j, %two : i64
                        %j3 = arith.addi %j, %three : i64
                        %acc:8 = scf.for %kk_ = %zero to %c step %two iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f, %a4 = %zero_f, %a5 = %zero_f, %a6 = %zero_f, %a7 = %zero_f) -> (f32, f32, f32, f32, f32, f32, f32, f32) : i64 {
                            %k1 = arith.addi %kk_, %one : i64
                            %v81 = arith.muli %kk_, %kk : i64
                            %v82 = arith.addi %v81, %i : i64
                            %v83 = llvm.getelementptr %qg[%v82] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v84 = llvm.load %v83 : !llvm.ptr -> f32
                            %v85 = arith.muli %kk_, %kk : i64
                            %v86 = arith.addi %v85, %i1 : i64
                            %v87 = llvm.getelementptr %qg[%v86] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v88 = llvm.load %v87 : !llvm.ptr -> f32
                            %v89 = arith.muli %kk_, %hv : i64
                            %v90 = arith.addi %v89, %j : i64
                            %v91 = arith.addi %v20, %v90 : i64
                            %v92 = llvm.getelementptr %do[%v91] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v93 = llvm.load %v92 : !llvm.ptr -> f32
                            %v94 = arith.muli %kk_, %hv : i64
                            %v95 = arith.addi %v94, %j1 : i64
                            %v96 = arith.addi %v20, %v95 : i64
                            %v97 = llvm.getelementptr %do[%v96] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v98 = llvm.load %v97 : !llvm.ptr -> f32
                            %v99 = arith.muli %kk_, %hv : i64
                            %v100 = arith.addi %v99, %j2 : i64
                            %v101 = arith.addi %v20, %v100 : i64
                            %v102 = llvm.getelementptr %do[%v101] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v103 = llvm.load %v102 : !llvm.ptr -> f32
                            %v104 = arith.muli %kk_, %hv : i64
                            %v105 = arith.addi %v104, %j3 : i64
                            %v106 = arith.addi %v20, %v105 : i64
                            %v107 = llvm.getelementptr %do[%v106] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v108 = llvm.load %v107 : !llvm.ptr -> f32
                            %v109 = llvm.intr.fma(%v84, %v93, %a0) : (f32, f32, f32) -> f32
                            %v110 = llvm.intr.fma(%v84, %v98, %a1) : (f32, f32, f32) -> f32
                            %v111 = llvm.intr.fma(%v84, %v103, %a2) : (f32, f32, f32) -> f32
                            %v112 = llvm.intr.fma(%v84, %v108, %a3) : (f32, f32, f32) -> f32
                            %v113 = llvm.intr.fma(%v88, %v93, %a4) : (f32, f32, f32) -> f32
                            %v114 = llvm.intr.fma(%v88, %v98, %a5) : (f32, f32, f32) -> f32
                            %v115 = llvm.intr.fma(%v88, %v103, %a6) : (f32, f32, f32) -> f32
                            %v116 = llvm.intr.fma(%v88, %v108, %a7) : (f32, f32, f32) -> f32
                            %v117 = arith.muli %k1, %kk : i64
                            %v118 = arith.addi %v117, %i : i64
                            %v119 = llvm.getelementptr %qg[%v118] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v120 = llvm.load %v119 : !llvm.ptr -> f32
                            %v121 = arith.muli %k1, %kk : i64
                            %v122 = arith.addi %v121, %i1 : i64
                            %v123 = llvm.getelementptr %qg[%v122] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v124 = llvm.load %v123 : !llvm.ptr -> f32
                            %v125 = arith.muli %k1, %hv : i64
                            %v126 = arith.addi %v125, %j : i64
                            %v127 = arith.addi %v20, %v126 : i64
                            %v128 = llvm.getelementptr %do[%v127] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v129 = llvm.load %v128 : !llvm.ptr -> f32
                            %v130 = arith.muli %k1, %hv : i64
                            %v131 = arith.addi %v130, %j1 : i64
                            %v132 = arith.addi %v20, %v131 : i64
                            %v133 = llvm.getelementptr %do[%v132] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v134 = llvm.load %v133 : !llvm.ptr -> f32
                            %v135 = arith.muli %k1, %hv : i64
                            %v136 = arith.addi %v135, %j2 : i64
                            %v137 = arith.addi %v20, %v136 : i64
                            %v138 = llvm.getelementptr %do[%v137] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v139 = llvm.load %v138 : !llvm.ptr -> f32
                            %v140 = arith.muli %k1, %hv : i64
                            %v141 = arith.addi %v140, %j3 : i64
                            %v142 = arith.addi %v20, %v141 : i64
                            %v143 = llvm.getelementptr %do[%v142] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v144 = llvm.load %v143 : !llvm.ptr -> f32
                            %v145 = llvm.intr.fma(%v120, %v129, %v109) : (f32, f32, f32) -> f32
                            %v146 = llvm.intr.fma(%v120, %v134, %v110) : (f32, f32, f32) -> f32
                            %v147 = llvm.intr.fma(%v120, %v139, %v111) : (f32, f32, f32) -> f32
                            %v148 = llvm.intr.fma(%v120, %v144, %v112) : (f32, f32, f32) -> f32
                            %v149 = llvm.intr.fma(%v124, %v129, %v113) : (f32, f32, f32) -> f32
                            %v150 = llvm.intr.fma(%v124, %v134, %v114) : (f32, f32, f32) -> f32
                            %v151 = llvm.intr.fma(%v124, %v139, %v115) : (f32, f32, f32) -> f32
                            %v152 = llvm.intr.fma(%v124, %v144, %v116) : (f32, f32, f32) -> f32
                            scf.yield %v145, %v146, %v147, %v148, %v149, %v150, %v151, %v152 : f32, f32, f32, f32, f32, f32, f32, f32
                        }
                        %v153 = arith.addi %gl_base, %i : i64
                        %v154 = llvm.getelementptr %egc[%v153] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v155 = llvm.load %v154 : !llvm.ptr -> f32
                        %v156 = arith.muli %i, %vv : i64
                        %v157 = arith.addi %v156, %j : i64
                        %v158 = llvm.getelementptr %dh[%v157] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v159 = llvm.load %v158 : !llvm.ptr -> f32
                        %v160 = arith.mulf %v155, %v159 : f32
                        %v161 = arith.addf %acc#0, %v160 : f32
                        %v162 = arith.muli %i, %vv : i64
                        %v163 = arith.addi %v162, %j : i64
                        %v164 = llvm.getelementptr %dh[%v163] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v161, %v164 : f32, !llvm.ptr
                        %v165 = arith.addi %gl_base, %i : i64
                        %v166 = llvm.getelementptr %egc[%v165] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v167 = llvm.load %v166 : !llvm.ptr -> f32
                        %v168 = arith.muli %i, %vv : i64
                        %v169 = arith.addi %v168, %j1 : i64
                        %v170 = llvm.getelementptr %dh[%v169] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v171 = llvm.load %v170 : !llvm.ptr -> f32
                        %v172 = arith.mulf %v167, %v171 : f32
                        %v173 = arith.addf %acc#1, %v172 : f32
                        %v174 = arith.muli %i, %vv : i64
                        %v175 = arith.addi %v174, %j1 : i64
                        %v176 = llvm.getelementptr %dh[%v175] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v173, %v176 : f32, !llvm.ptr
                        %v177 = arith.addi %gl_base, %i : i64
                        %v178 = llvm.getelementptr %egc[%v177] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v179 = llvm.load %v178 : !llvm.ptr -> f32
                        %v180 = arith.muli %i, %vv : i64
                        %v181 = arith.addi %v180, %j2 : i64
                        %v182 = llvm.getelementptr %dh[%v181] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v183 = llvm.load %v182 : !llvm.ptr -> f32
                        %v184 = arith.mulf %v179, %v183 : f32
                        %v185 = arith.addf %acc#2, %v184 : f32
                        %v186 = arith.muli %i, %vv : i64
                        %v187 = arith.addi %v186, %j2 : i64
                        %v188 = llvm.getelementptr %dh[%v187] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v185, %v188 : f32, !llvm.ptr
                        %v189 = arith.addi %gl_base, %i : i64
                        %v190 = llvm.getelementptr %egc[%v189] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v191 = llvm.load %v190 : !llvm.ptr -> f32
                        %v192 = arith.muli %i, %vv : i64
                        %v193 = arith.addi %v192, %j3 : i64
                        %v194 = llvm.getelementptr %dh[%v193] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v195 = llvm.load %v194 : !llvm.ptr -> f32
                        %v196 = arith.mulf %v191, %v195 : f32
                        %v197 = arith.addf %acc#3, %v196 : f32
                        %v198 = arith.muli %i, %vv : i64
                        %v199 = arith.addi %v198, %j3 : i64
                        %v200 = llvm.getelementptr %dh[%v199] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v197, %v200 : f32, !llvm.ptr
                        %v201 = arith.addi %gl_base, %i1 : i64
                        %v202 = llvm.getelementptr %egc[%v201] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v203 = llvm.load %v202 : !llvm.ptr -> f32
                        %v204 = arith.muli %i1, %vv : i64
                        %v205 = arith.addi %v204, %j : i64
                        %v206 = llvm.getelementptr %dh[%v205] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v207 = llvm.load %v206 : !llvm.ptr -> f32
                        %v208 = arith.mulf %v203, %v207 : f32
                        %v209 = arith.addf %acc#4, %v208 : f32
                        %v210 = arith.muli %i1, %vv : i64
                        %v211 = arith.addi %v210, %j : i64
                        %v212 = llvm.getelementptr %dh[%v211] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v209, %v212 : f32, !llvm.ptr
                        %v213 = arith.addi %gl_base, %i1 : i64
                        %v214 = llvm.getelementptr %egc[%v213] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v215 = llvm.load %v214 : !llvm.ptr -> f32
                        %v216 = arith.muli %i1, %vv : i64
                        %v217 = arith.addi %v216, %j1 : i64
                        %v218 = llvm.getelementptr %dh[%v217] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v219 = llvm.load %v218 : !llvm.ptr -> f32
                        %v220 = arith.mulf %v215, %v219 : f32
                        %v221 = arith.addf %acc#5, %v220 : f32
                        %v222 = arith.muli %i1, %vv : i64
                        %v223 = arith.addi %v222, %j1 : i64
                        %v224 = llvm.getelementptr %dh[%v223] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v221, %v224 : f32, !llvm.ptr
                        %v225 = arith.addi %gl_base, %i1 : i64
                        %v226 = llvm.getelementptr %egc[%v225] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v227 = llvm.load %v226 : !llvm.ptr -> f32
                        %v228 = arith.muli %i1, %vv : i64
                        %v229 = arith.addi %v228, %j2 : i64
                        %v230 = llvm.getelementptr %dh[%v229] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v231 = llvm.load %v230 : !llvm.ptr -> f32
                        %v232 = arith.mulf %v227, %v231 : f32
                        %v233 = arith.addf %acc#6, %v232 : f32
                        %v234 = arith.muli %i1, %vv : i64
                        %v235 = arith.addi %v234, %j2 : i64
                        %v236 = llvm.getelementptr %dh[%v235] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v233, %v236 : f32, !llvm.ptr
                        %v237 = arith.addi %gl_base, %i1 : i64
                        %v238 = llvm.getelementptr %egc[%v237] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v239 = llvm.load %v238 : !llvm.ptr -> f32
                        %v240 = arith.muli %i1, %vv : i64
                        %v241 = arith.addi %v240, %j3 : i64
                        %v242 = llvm.getelementptr %dh[%v241] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v243 = llvm.load %v242 : !llvm.ptr -> f32
                        %v244 = arith.mulf %v239, %v243 : f32
                        %v245 = arith.addf %acc#7, %v244 : f32
                        %v246 = arith.muli %i1, %vv : i64
                        %v247 = arith.addi %v246, %j3 : i64
                        %v248 = llvm.getelementptr %dh[%v247] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v245, %v248 : f32, !llvm.ptr
                    }
                }
            }
            // ============================================================ PASS 2
            scf.for %ci = %zero to %nc step %one : i64 {
                %v249 = arith.muli %ci, %chk : i64
                %v250 = arith.addi %rowk, %v249 : i64
                %v251 = arith.muli %ci, %chv : i64
                %v252 = arith.addi %rowv, %v251 : i64
                %v253 = arith.muli %ci, %ci_hkv : i64
                %hc_base = arith.addi %h_base, %v253 : i64
                %dhc_base = arith.muli %ci, %kv : i64
                scf.for %kj = %zero to %kk step %one : i64 {
                    scf.for %i = %zero to %c step %one iter_args(%prev = %zero_f) -> f32 : i64 {
                        %v254 = arith.muli %i, %kk : i64
                        %v255 = arith.addi %v254, %kj : i64
                        %v256 = arith.muli %i, %hk : i64
                        %v257 = arith.addi %v256, %kj : i64
                        %v258 = arith.addi %v250, %v257 : i64
                        %v259 = llvm.getelementptr %g[%v258] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v260 = llvm.load %v259 : !llvm.ptr -> f32
                        %v261 = arith.addf %v260, %prev : f32
                        %v262 = llvm.getelementptr %gcum[%v255] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v261, %v262 : f32, !llvm.ptr
                        %v263 = arith.mulf %v261, %log2e : f32
                        %v264 = arith.addf %v263, %magic : f32
                        %v265 = arith.subf %v264, %magic : f32
                        %v266 = arith.fptosi %v265 : f32 to i32
                        %v267 = arith.mulf %v265, %ln2 : f32
                        %v268 = arith.subf %v261, %v267 : f32
                        %v269 = arith.mulf %v268, %c1_5040 : f32
                        %v270 = arith.addf %v269, %c1_720 : f32
                        %v271 = arith.mulf %v270, %v268 : f32
                        %v272 = arith.addf %v271, %c1_120 : f32
                        %v273 = arith.mulf %v272, %v268 : f32
                        %v274 = arith.addf %v273, %c1_24 : f32
                        %v275 = arith.mulf %v274, %v268 : f32
                        %v276 = arith.addf %v275, %c1_6 : f32
                        %v277 = arith.mulf %v276, %v268 : f32
                        %v278 = arith.addf %v277, %half : f32
                        %v279 = arith.mulf %v278, %v268 : f32
                        %v280 = arith.addf %v279, %one_f : f32
                        %v281 = arith.mulf %v280, %v268 : f32
                        %v282 = arith.addf %v281, %one_f : f32
                        %v283 = arith.cmpi slt, %v266, %m126 : i32
                        %v284 = arith.addi %v266, %c127 : i32
                        %v285 = arith.shli %v284, %c23 : i32
                        %v286 = arith.select %v283, %zero_i, %v285 : i32
                        %v287 = arith.bitcast %v286 : i32 to f32
                        %v288 = arith.mulf %v282, %v287 : f32
                        %v289 = llvm.getelementptr %egc[%v255] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v288, %v289 : f32, !llvm.ptr
                        %v290 = arith.divf %one_f, %v288 : f32
                        %v291 = llvm.getelementptr %eigc[%v255] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v290, %v291 : f32, !llvm.ptr
                        %v292 = arith.muli %i, %hk : i64
                        %v293 = arith.addi %v292, %kj : i64
                        %v294 = arith.addi %v250, %v293 : i64
                        %v295 = llvm.getelementptr %q[%v294] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v296 = llvm.load %v295 : !llvm.ptr -> f32
                        %v297 = arith.muli %i, %hk : i64
                        %v298 = arith.addi %v297, %kj : i64
                        %v299 = arith.addi %v250, %v298 : i64
                        %v300 = llvm.getelementptr %k[%v299] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v301 = llvm.load %v300 : !llvm.ptr -> f32
                        %v302 = llvm.getelementptr %eigc[%v255] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v303 = llvm.load %v302 : !llvm.ptr -> f32
                        %v304 = arith.mulf %v296, %v288 : f32
                        %v305 = llvm.getelementptr %qg[%v255] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v304, %v305 : f32, !llvm.ptr
                        %v306 = arith.mulf %v301, %v303 : f32
                        %v307 = llvm.getelementptr %ku[%v255] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v306, %v307 : f32, !llvm.ptr
                        scf.yield %v261 : f32
                    }
                }
                // dA = tril(scale * do . v^T)  (2x2 blocks, j<=i; (i,i+1) stored 0)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %i step %two : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %acc:4 = scf.for %kk_ = %zero to %vv step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f) -> (f32, f32, f32, f32) : i64 {
                            %v308 = arith.muli %i, %hv : i64
                            %v309 = arith.addi %v308, %kk_ : i64
                            %v310 = arith.addi %v252, %v309 : i64
                            %v311 = llvm.getelementptr %do[%v310] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v312 = llvm.load %v311 : !llvm.ptr -> f32
                            %v313 = arith.muli %i1, %hv : i64
                            %v314 = arith.addi %v313, %kk_ : i64
                            %v315 = arith.addi %v252, %v314 : i64
                            %v316 = llvm.getelementptr %do[%v315] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v317 = llvm.load %v316 : !llvm.ptr -> f32
                            %v318 = arith.muli %j, %hv : i64
                            %v319 = arith.addi %v318, %kk_ : i64
                            %v320 = arith.addi %v252, %v319 : i64
                            %v321 = llvm.getelementptr %v[%v320] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v322 = llvm.load %v321 : !llvm.ptr -> f32
                            %v323 = arith.muli %j1, %hv : i64
                            %v324 = arith.addi %v323, %kk_ : i64
                            %v325 = arith.addi %v252, %v324 : i64
                            %v326 = llvm.getelementptr %v[%v325] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v327 = llvm.load %v326 : !llvm.ptr -> f32
                            %v328 = llvm.intr.fma(%v312, %v322, %a0) : (f32, f32, f32) -> f32
                            %v329 = llvm.intr.fma(%v312, %v327, %a1) : (f32, f32, f32) -> f32
                            %v330 = llvm.intr.fma(%v317, %v322, %a2) : (f32, f32, f32) -> f32
                            %v331 = llvm.intr.fma(%v317, %v327, %a3) : (f32, f32, f32) -> f32
                            scf.yield %v328, %v329, %v330, %v331 : f32, f32, f32, f32
                        }
                        %v332 = arith.mulf %acc#0, %scale : f32
                        %v333 = arith.muli %i, %c : i64
                        %v334 = arith.addi %v333, %j : i64
                        %v335 = llvm.getelementptr %dA[%v334] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v332, %v335 : f32, !llvm.ptr
                        %v336 = arith.mulf %acc#1, %scale : f32
                        %v337 = arith.muli %i, %c : i64
                        %v338 = arith.addi %v337, %j1 : i64
                        %v339 = llvm.getelementptr %dA[%v338] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v336, %v339 : f32, !llvm.ptr
                        %v340 = arith.mulf %acc#2, %scale : f32
                        %v341 = arith.muli %i1, %c : i64
                        %v342 = arith.addi %v341, %j : i64
                        %v343 = llvm.getelementptr %dA[%v342] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v340, %v343 : f32, !llvm.ptr
                        %v344 = arith.mulf %acc#3, %scale : f32
                        %v345 = arith.muli %i1, %c : i64
                        %v346 = arith.addi %v345, %j1 : i64
                        %v347 = llvm.getelementptr %dA[%v346] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v344, %v347 : f32, !llvm.ptr
                    }
                    %accd:3 = scf.for %kk_ = %zero to %vv step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f) -> (f32, f32, f32) : i64 {
                        %v348 = arith.muli %i, %hv : i64
                        %v349 = arith.addi %v348, %kk_ : i64
                        %v350 = arith.addi %v252, %v349 : i64
                        %v351 = llvm.getelementptr %do[%v350] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v352 = llvm.load %v351 : !llvm.ptr -> f32
                        %v353 = arith.muli %i1, %hv : i64
                        %v354 = arith.addi %v353, %kk_ : i64
                        %v355 = arith.addi %v252, %v354 : i64
                        %v356 = llvm.getelementptr %do[%v355] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v357 = llvm.load %v356 : !llvm.ptr -> f32
                        %v358 = arith.muli %i, %hv : i64
                        %v359 = arith.addi %v358, %kk_ : i64
                        %v360 = arith.addi %v252, %v359 : i64
                        %v361 = llvm.getelementptr %v[%v360] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v362 = llvm.load %v361 : !llvm.ptr -> f32
                        %v363 = arith.muli %i1, %hv : i64
                        %v364 = arith.addi %v363, %kk_ : i64
                        %v365 = arith.addi %v252, %v364 : i64
                        %v366 = llvm.getelementptr %v[%v365] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v367 = llvm.load %v366 : !llvm.ptr -> f32
                        %v368 = llvm.intr.fma(%v352, %v362, %a0) : (f32, f32, f32) -> f32
                        %v369 = llvm.intr.fma(%v357, %v362, %a1) : (f32, f32, f32) -> f32
                        %v370 = llvm.intr.fma(%v357, %v367, %a2) : (f32, f32, f32) -> f32
                        scf.yield %v368, %v369, %v370 : f32, f32, f32
                    }
                    %v371 = arith.muli %i, %c : i64
                    %v372 = arith.mulf %accd#0, %scale : f32
                    %v373 = arith.addi %v371, %i : i64
                    %v374 = llvm.getelementptr %dA[%v373] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v372, %v374 : f32, !llvm.ptr
                    %v375 = arith.mulf %accd#1, %scale : f32
                    %v376 = arith.addi %v371, %c : i64
                    %v377 = arith.addi %v376, %i : i64
                    %v378 = llvm.getelementptr %dA[%v377] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v375, %v378 : f32, !llvm.ptr
                    %v379 = arith.mulf %accd#2, %scale : f32
                    %v380 = arith.addi %v371, %c : i64
                    %v381 = arith.addi %v380, %i1 : i64
                    %v382 = llvm.getelementptr %dA[%v381] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v379, %v382 : f32, !llvm.ptr
                    %v383 = arith.addi %v371, %i1 : i64
                    %v384 = llvm.getelementptr %dA[%v383] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %zero_f, %v384 : f32, !llvm.ptr
                }
                // A = tril(scale * qg . ku^T)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %i step %two : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %acc:4 = scf.for %kk_ = %zero to %kk step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f) -> (f32, f32, f32, f32) : i64 {
                            %v385 = arith.muli %i, %kk : i64
                            %v386 = arith.addi %v385, %kk_ : i64
                            %v387 = llvm.getelementptr %qg[%v386] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v388 = llvm.load %v387 : !llvm.ptr -> f32
                            %v389 = arith.muli %i1, %kk : i64
                            %v390 = arith.addi %v389, %kk_ : i64
                            %v391 = llvm.getelementptr %qg[%v390] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v392 = llvm.load %v391 : !llvm.ptr -> f32
                            %v393 = arith.muli %j, %kk : i64
                            %v394 = arith.addi %v393, %kk_ : i64
                            %v395 = llvm.getelementptr %ku[%v394] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v396 = llvm.load %v395 : !llvm.ptr -> f32
                            %v397 = arith.muli %j1, %kk : i64
                            %v398 = arith.addi %v397, %kk_ : i64
                            %v399 = llvm.getelementptr %ku[%v398] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v400 = llvm.load %v399 : !llvm.ptr -> f32
                            %v401 = llvm.intr.fma(%v388, %v396, %a0) : (f32, f32, f32) -> f32
                            %v402 = llvm.intr.fma(%v388, %v400, %a1) : (f32, f32, f32) -> f32
                            %v403 = llvm.intr.fma(%v392, %v396, %a2) : (f32, f32, f32) -> f32
                            %v404 = llvm.intr.fma(%v392, %v400, %a3) : (f32, f32, f32) -> f32
                            scf.yield %v401, %v402, %v403, %v404 : f32, f32, f32, f32
                        }
                        %v405 = arith.mulf %acc#0, %scale : f32
                        %v406 = arith.muli %i, %c : i64
                        %v407 = arith.addi %v406, %j : i64
                        %v408 = llvm.getelementptr %A[%v407] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v405, %v408 : f32, !llvm.ptr
                        %v409 = arith.mulf %acc#1, %scale : f32
                        %v410 = arith.muli %i, %c : i64
                        %v411 = arith.addi %v410, %j1 : i64
                        %v412 = llvm.getelementptr %A[%v411] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v409, %v412 : f32, !llvm.ptr
                        %v413 = arith.mulf %acc#2, %scale : f32
                        %v414 = arith.muli %i1, %c : i64
                        %v415 = arith.addi %v414, %j : i64
                        %v416 = llvm.getelementptr %A[%v415] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v413, %v416 : f32, !llvm.ptr
                        %v417 = arith.mulf %acc#3, %scale : f32
                        %v418 = arith.muli %i1, %c : i64
                        %v419 = arith.addi %v418, %j1 : i64
                        %v420 = llvm.getelementptr %A[%v419] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v417, %v420 : f32, !llvm.ptr
                    }
                    %accd:3 = scf.for %kk_ = %zero to %kk step %one iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f) -> (f32, f32, f32) : i64 {
                        %v421 = arith.muli %i, %kk : i64
                        %v422 = arith.addi %v421, %kk_ : i64
                        %v423 = llvm.getelementptr %qg[%v422] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v424 = llvm.load %v423 : !llvm.ptr -> f32
                        %v425 = arith.muli %i1, %kk : i64
                        %v426 = arith.addi %v425, %kk_ : i64
                        %v427 = llvm.getelementptr %qg[%v426] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v428 = llvm.load %v427 : !llvm.ptr -> f32
                        %v429 = arith.muli %i, %kk : i64
                        %v430 = arith.addi %v429, %kk_ : i64
                        %v431 = llvm.getelementptr %ku[%v430] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v432 = llvm.load %v431 : !llvm.ptr -> f32
                        %v433 = arith.muli %i1, %kk : i64
                        %v434 = arith.addi %v433, %kk_ : i64
                        %v435 = llvm.getelementptr %ku[%v434] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v436 = llvm.load %v435 : !llvm.ptr -> f32
                        %v437 = llvm.intr.fma(%v424, %v432, %a0) : (f32, f32, f32) -> f32
                        %v438 = llvm.intr.fma(%v428, %v432, %a1) : (f32, f32, f32) -> f32
                        %v439 = llvm.intr.fma(%v428, %v436, %a2) : (f32, f32, f32) -> f32
                        scf.yield %v437, %v438, %v439 : f32, f32, f32
                    }
                    %v440 = arith.muli %i, %c : i64
                    %v441 = arith.mulf %accd#0, %scale : f32
                    %v442 = arith.addi %v440, %i : i64
                    %v443 = llvm.getelementptr %A[%v442] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v441, %v443 : f32, !llvm.ptr
                    %v444 = arith.mulf %accd#1, %scale : f32
                    %v445 = arith.addi %v440, %c : i64
                    %v446 = arith.addi %v445, %i : i64
                    %v447 = llvm.getelementptr %A[%v446] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v444, %v447 : f32, !llvm.ptr
                    %v448 = arith.mulf %accd#2, %scale : f32
                    %v449 = arith.addi %v440, %c : i64
                    %v450 = arith.addi %v449, %i1 : i64
                    %v451 = llvm.getelementptr %A[%v450] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %v448, %v451 : f32, !llvm.ptr
                    %v452 = arith.addi %v440, %i1 : i64
                    %v453 = llvm.getelementptr %A[%v452] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %zero_f, %v453 : f32, !llvm.ptr
                }
                scf.for %kj = %zero to %kk step %one : i64 {
                    %v454 = arith.addi %gl_base, %kj : i64
                    %v455 = llvm.getelementptr %egc[%v454] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %v456 = llvm.load %v455 : !llvm.ptr -> f32
                    scf.for %vj = %zero to %vv step %one : i64 {
                        %v457 = arith.muli %kj, %vv : i64
                        %v458 = arith.addi %v457, %vj : i64
                        %v459 = arith.addi %dhc_base, %v458 : i64
                        %v460 = llvm.getelementptr %dhout[%v459] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v461 = llvm.load %v460 : !llvm.ptr -> f32
                        %v462 = arith.mulf %v456, %v461 : f32
                        %v463 = llvm.getelementptr %dhd[%v458] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v462, %v463 : f32, !llvm.ptr
                    }
                }
                // dkint = eigc * (v . dhd^T)  2x2
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %kk step %four : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %j2 = arith.addi %j, %two : i64
                        %j3 = arith.addi %j, %three : i64
                        %acc:8 = scf.for %kk_ = %zero to %vv step %two iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f, %a4 = %zero_f, %a5 = %zero_f, %a6 = %zero_f, %a7 = %zero_f) -> (f32, f32, f32, f32, f32, f32, f32, f32) : i64 {
                            %k1 = arith.addi %kk_, %one : i64
                            %v464 = arith.muli %i, %hv : i64
                            %v465 = arith.addi %v464, %kk_ : i64
                            %v466 = arith.addi %v252, %v465 : i64
                            %v467 = llvm.getelementptr %v[%v466] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v468 = llvm.load %v467 : !llvm.ptr -> f32
                            %v469 = arith.muli %i1, %hv : i64
                            %v470 = arith.addi %v469, %kk_ : i64
                            %v471 = arith.addi %v252, %v470 : i64
                            %v472 = llvm.getelementptr %v[%v471] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v473 = llvm.load %v472 : !llvm.ptr -> f32
                            %v474 = arith.muli %j, %vv : i64
                            %v475 = arith.addi %v474, %kk_ : i64
                            %v476 = llvm.getelementptr %dhd[%v475] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v477 = llvm.load %v476 : !llvm.ptr -> f32
                            %v478 = arith.muli %j1, %vv : i64
                            %v479 = arith.addi %v478, %kk_ : i64
                            %v480 = llvm.getelementptr %dhd[%v479] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v481 = llvm.load %v480 : !llvm.ptr -> f32
                            %v482 = arith.muli %j2, %vv : i64
                            %v483 = arith.addi %v482, %kk_ : i64
                            %v484 = llvm.getelementptr %dhd[%v483] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v485 = llvm.load %v484 : !llvm.ptr -> f32
                            %v486 = arith.muli %j3, %vv : i64
                            %v487 = arith.addi %v486, %kk_ : i64
                            %v488 = llvm.getelementptr %dhd[%v487] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v489 = llvm.load %v488 : !llvm.ptr -> f32
                            %v490 = llvm.intr.fma(%v468, %v477, %a0) : (f32, f32, f32) -> f32
                            %v491 = llvm.intr.fma(%v468, %v481, %a1) : (f32, f32, f32) -> f32
                            %v492 = llvm.intr.fma(%v468, %v485, %a2) : (f32, f32, f32) -> f32
                            %v493 = llvm.intr.fma(%v468, %v489, %a3) : (f32, f32, f32) -> f32
                            %v494 = llvm.intr.fma(%v473, %v477, %a4) : (f32, f32, f32) -> f32
                            %v495 = llvm.intr.fma(%v473, %v481, %a5) : (f32, f32, f32) -> f32
                            %v496 = llvm.intr.fma(%v473, %v485, %a6) : (f32, f32, f32) -> f32
                            %v497 = llvm.intr.fma(%v473, %v489, %a7) : (f32, f32, f32) -> f32
                            %v498 = arith.muli %i, %hv : i64
                            %v499 = arith.addi %v498, %k1 : i64
                            %v500 = arith.addi %v252, %v499 : i64
                            %v501 = llvm.getelementptr %v[%v500] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v502 = llvm.load %v501 : !llvm.ptr -> f32
                            %v503 = arith.muli %i1, %hv : i64
                            %v504 = arith.addi %v503, %k1 : i64
                            %v505 = arith.addi %v252, %v504 : i64
                            %v506 = llvm.getelementptr %v[%v505] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v507 = llvm.load %v506 : !llvm.ptr -> f32
                            %v508 = arith.muli %j, %vv : i64
                            %v509 = arith.addi %v508, %k1 : i64
                            %v510 = llvm.getelementptr %dhd[%v509] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v511 = llvm.load %v510 : !llvm.ptr -> f32
                            %v512 = arith.muli %j1, %vv : i64
                            %v513 = arith.addi %v512, %k1 : i64
                            %v514 = llvm.getelementptr %dhd[%v513] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v515 = llvm.load %v514 : !llvm.ptr -> f32
                            %v516 = arith.muli %j2, %vv : i64
                            %v517 = arith.addi %v516, %k1 : i64
                            %v518 = llvm.getelementptr %dhd[%v517] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v519 = llvm.load %v518 : !llvm.ptr -> f32
                            %v520 = arith.muli %j3, %vv : i64
                            %v521 = arith.addi %v520, %k1 : i64
                            %v522 = llvm.getelementptr %dhd[%v521] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v523 = llvm.load %v522 : !llvm.ptr -> f32
                            %v524 = llvm.intr.fma(%v502, %v511, %v490) : (f32, f32, f32) -> f32
                            %v525 = llvm.intr.fma(%v502, %v515, %v491) : (f32, f32, f32) -> f32
                            %v526 = llvm.intr.fma(%v502, %v519, %v492) : (f32, f32, f32) -> f32
                            %v527 = llvm.intr.fma(%v502, %v523, %v493) : (f32, f32, f32) -> f32
                            %v528 = llvm.intr.fma(%v507, %v511, %v494) : (f32, f32, f32) -> f32
                            %v529 = llvm.intr.fma(%v507, %v515, %v495) : (f32, f32, f32) -> f32
                            %v530 = llvm.intr.fma(%v507, %v519, %v496) : (f32, f32, f32) -> f32
                            %v531 = llvm.intr.fma(%v507, %v523, %v497) : (f32, f32, f32) -> f32
                            scf.yield %v524, %v525, %v526, %v527, %v528, %v529, %v530, %v531 : f32, f32, f32, f32, f32, f32, f32, f32
                        }
                        %v532 = arith.muli %i, %kk : i64
                        %v533 = arith.addi %v532, %j : i64
                        %v534 = llvm.getelementptr %eigc[%v533] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v535 = llvm.load %v534 : !llvm.ptr -> f32
                        %v536 = arith.mulf %acc#0, %v535 : f32
                        %v537 = arith.muli %i, %kk : i64
                        %v538 = arith.addi %v537, %j : i64
                        %v539 = llvm.getelementptr %dkint[%v538] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v536, %v539 : f32, !llvm.ptr
                        %v540 = arith.muli %i, %kk : i64
                        %v541 = arith.addi %v540, %j1 : i64
                        %v542 = llvm.getelementptr %eigc[%v541] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v543 = llvm.load %v542 : !llvm.ptr -> f32
                        %v544 = arith.mulf %acc#1, %v543 : f32
                        %v545 = arith.muli %i, %kk : i64
                        %v546 = arith.addi %v545, %j1 : i64
                        %v547 = llvm.getelementptr %dkint[%v546] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v544, %v547 : f32, !llvm.ptr
                        %v548 = arith.muli %i, %kk : i64
                        %v549 = arith.addi %v548, %j2 : i64
                        %v550 = llvm.getelementptr %eigc[%v549] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v551 = llvm.load %v550 : !llvm.ptr -> f32
                        %v552 = arith.mulf %acc#2, %v551 : f32
                        %v553 = arith.muli %i, %kk : i64
                        %v554 = arith.addi %v553, %j2 : i64
                        %v555 = llvm.getelementptr %dkint[%v554] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v552, %v555 : f32, !llvm.ptr
                        %v556 = arith.muli %i, %kk : i64
                        %v557 = arith.addi %v556, %j3 : i64
                        %v558 = llvm.getelementptr %eigc[%v557] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v559 = llvm.load %v558 : !llvm.ptr -> f32
                        %v560 = arith.mulf %acc#3, %v559 : f32
                        %v561 = arith.muli %i, %kk : i64
                        %v562 = arith.addi %v561, %j3 : i64
                        %v563 = llvm.getelementptr %dkint[%v562] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v560, %v563 : f32, !llvm.ptr
                        %v564 = arith.muli %i1, %kk : i64
                        %v565 = arith.addi %v564, %j : i64
                        %v566 = llvm.getelementptr %eigc[%v565] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v567 = llvm.load %v566 : !llvm.ptr -> f32
                        %v568 = arith.mulf %acc#4, %v567 : f32
                        %v569 = arith.muli %i1, %kk : i64
                        %v570 = arith.addi %v569, %j : i64
                        %v571 = llvm.getelementptr %dkint[%v570] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v568, %v571 : f32, !llvm.ptr
                        %v572 = arith.muli %i1, %kk : i64
                        %v573 = arith.addi %v572, %j1 : i64
                        %v574 = llvm.getelementptr %eigc[%v573] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v575 = llvm.load %v574 : !llvm.ptr -> f32
                        %v576 = arith.mulf %acc#5, %v575 : f32
                        %v577 = arith.muli %i1, %kk : i64
                        %v578 = arith.addi %v577, %j1 : i64
                        %v579 = llvm.getelementptr %dkint[%v578] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v576, %v579 : f32, !llvm.ptr
                        %v580 = arith.muli %i1, %kk : i64
                        %v581 = arith.addi %v580, %j2 : i64
                        %v582 = llvm.getelementptr %eigc[%v581] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v583 = llvm.load %v582 : !llvm.ptr -> f32
                        %v584 = arith.mulf %acc#6, %v583 : f32
                        %v585 = arith.muli %i1, %kk : i64
                        %v586 = arith.addi %v585, %j2 : i64
                        %v587 = llvm.getelementptr %dkint[%v586] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v584, %v587 : f32, !llvm.ptr
                        %v588 = arith.muli %i1, %kk : i64
                        %v589 = arith.addi %v588, %j3 : i64
                        %v590 = llvm.getelementptr %eigc[%v589] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v591 = llvm.load %v590 : !llvm.ptr -> f32
                        %v592 = arith.mulf %acc#7, %v591 : f32
                        %v593 = arith.muli %i1, %kk : i64
                        %v594 = arith.addi %v593, %j3 : i64
                        %v595 = llvm.getelementptr %dkint[%v594] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v592, %v595 : f32, !llvm.ptr
                    }
                }
                // dq_inter = scale*egc*(do.h^T)  2x2
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %kk step %four : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %j2 = arith.addi %j, %two : i64
                        %j3 = arith.addi %j, %three : i64
                        %acc:8 = scf.for %kk_ = %zero to %vv step %two iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f, %a4 = %zero_f, %a5 = %zero_f, %a6 = %zero_f, %a7 = %zero_f) -> (f32, f32, f32, f32, f32, f32, f32, f32) : i64 {
                            %k1 = arith.addi %kk_, %one : i64
                            %v596 = arith.muli %i, %hv : i64
                            %v597 = arith.addi %v596, %kk_ : i64
                            %v598 = arith.addi %v252, %v597 : i64
                            %v599 = llvm.getelementptr %do[%v598] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v600 = llvm.load %v599 : !llvm.ptr -> f32
                            %v601 = arith.muli %i1, %hv : i64
                            %v602 = arith.addi %v601, %kk_ : i64
                            %v603 = arith.addi %v252, %v602 : i64
                            %v604 = llvm.getelementptr %do[%v603] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v605 = llvm.load %v604 : !llvm.ptr -> f32
                            %v606 = arith.muli %j, %vv : i64
                            %v607 = arith.addi %v606, %kk_ : i64
                            %v608 = arith.addi %hc_base, %v607 : i64
                            %v609 = llvm.getelementptr %h[%v608] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v610 = llvm.load %v609 : !llvm.ptr -> f32
                            %v611 = arith.muli %j1, %vv : i64
                            %v612 = arith.addi %v611, %kk_ : i64
                            %v613 = arith.addi %hc_base, %v612 : i64
                            %v614 = llvm.getelementptr %h[%v613] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v615 = llvm.load %v614 : !llvm.ptr -> f32
                            %v616 = arith.muli %j2, %vv : i64
                            %v617 = arith.addi %v616, %kk_ : i64
                            %v618 = arith.addi %hc_base, %v617 : i64
                            %v619 = llvm.getelementptr %h[%v618] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v620 = llvm.load %v619 : !llvm.ptr -> f32
                            %v621 = arith.muli %j3, %vv : i64
                            %v622 = arith.addi %v621, %kk_ : i64
                            %v623 = arith.addi %hc_base, %v622 : i64
                            %v624 = llvm.getelementptr %h[%v623] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v625 = llvm.load %v624 : !llvm.ptr -> f32
                            %v626 = llvm.intr.fma(%v600, %v610, %a0) : (f32, f32, f32) -> f32
                            %v627 = llvm.intr.fma(%v600, %v615, %a1) : (f32, f32, f32) -> f32
                            %v628 = llvm.intr.fma(%v600, %v620, %a2) : (f32, f32, f32) -> f32
                            %v629 = llvm.intr.fma(%v600, %v625, %a3) : (f32, f32, f32) -> f32
                            %v630 = llvm.intr.fma(%v605, %v610, %a4) : (f32, f32, f32) -> f32
                            %v631 = llvm.intr.fma(%v605, %v615, %a5) : (f32, f32, f32) -> f32
                            %v632 = llvm.intr.fma(%v605, %v620, %a6) : (f32, f32, f32) -> f32
                            %v633 = llvm.intr.fma(%v605, %v625, %a7) : (f32, f32, f32) -> f32
                            %v634 = arith.muli %i, %hv : i64
                            %v635 = arith.addi %v634, %k1 : i64
                            %v636 = arith.addi %v252, %v635 : i64
                            %v637 = llvm.getelementptr %do[%v636] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v638 = llvm.load %v637 : !llvm.ptr -> f32
                            %v639 = arith.muli %i1, %hv : i64
                            %v640 = arith.addi %v639, %k1 : i64
                            %v641 = arith.addi %v252, %v640 : i64
                            %v642 = llvm.getelementptr %do[%v641] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v643 = llvm.load %v642 : !llvm.ptr -> f32
                            %v644 = arith.muli %j, %vv : i64
                            %v645 = arith.addi %v644, %k1 : i64
                            %v646 = arith.addi %hc_base, %v645 : i64
                            %v647 = llvm.getelementptr %h[%v646] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v648 = llvm.load %v647 : !llvm.ptr -> f32
                            %v649 = arith.muli %j1, %vv : i64
                            %v650 = arith.addi %v649, %k1 : i64
                            %v651 = arith.addi %hc_base, %v650 : i64
                            %v652 = llvm.getelementptr %h[%v651] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v653 = llvm.load %v652 : !llvm.ptr -> f32
                            %v654 = arith.muli %j2, %vv : i64
                            %v655 = arith.addi %v654, %k1 : i64
                            %v656 = arith.addi %hc_base, %v655 : i64
                            %v657 = llvm.getelementptr %h[%v656] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v658 = llvm.load %v657 : !llvm.ptr -> f32
                            %v659 = arith.muli %j3, %vv : i64
                            %v660 = arith.addi %v659, %k1 : i64
                            %v661 = arith.addi %hc_base, %v660 : i64
                            %v662 = llvm.getelementptr %h[%v661] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v663 = llvm.load %v662 : !llvm.ptr -> f32
                            %v664 = llvm.intr.fma(%v638, %v648, %v626) : (f32, f32, f32) -> f32
                            %v665 = llvm.intr.fma(%v638, %v653, %v627) : (f32, f32, f32) -> f32
                            %v666 = llvm.intr.fma(%v638, %v658, %v628) : (f32, f32, f32) -> f32
                            %v667 = llvm.intr.fma(%v638, %v663, %v629) : (f32, f32, f32) -> f32
                            %v668 = llvm.intr.fma(%v643, %v648, %v630) : (f32, f32, f32) -> f32
                            %v669 = llvm.intr.fma(%v643, %v653, %v631) : (f32, f32, f32) -> f32
                            %v670 = llvm.intr.fma(%v643, %v658, %v632) : (f32, f32, f32) -> f32
                            %v671 = llvm.intr.fma(%v643, %v663, %v633) : (f32, f32, f32) -> f32
                            scf.yield %v664, %v665, %v666, %v667, %v668, %v669, %v670, %v671 : f32, f32, f32, f32, f32, f32, f32, f32
                        }
                        %v672 = arith.mulf %acc#0, %scale : f32
                        %v673 = arith.muli %i, %kk : i64
                        %v674 = arith.addi %v673, %j : i64
                        %v675 = llvm.getelementptr %egc[%v674] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v676 = llvm.load %v675 : !llvm.ptr -> f32
                        %v677 = arith.mulf %v672, %v676 : f32
                        %v678 = arith.muli %i, %kk : i64
                        %v679 = arith.addi %v678, %j : i64
                        %v680 = llvm.getelementptr %dqi[%v679] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v677, %v680 : f32, !llvm.ptr
                        %v681 = arith.mulf %acc#1, %scale : f32
                        %v682 = arith.muli %i, %kk : i64
                        %v683 = arith.addi %v682, %j1 : i64
                        %v684 = llvm.getelementptr %egc[%v683] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v685 = llvm.load %v684 : !llvm.ptr -> f32
                        %v686 = arith.mulf %v681, %v685 : f32
                        %v687 = arith.muli %i, %kk : i64
                        %v688 = arith.addi %v687, %j1 : i64
                        %v689 = llvm.getelementptr %dqi[%v688] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v686, %v689 : f32, !llvm.ptr
                        %v690 = arith.mulf %acc#2, %scale : f32
                        %v691 = arith.muli %i, %kk : i64
                        %v692 = arith.addi %v691, %j2 : i64
                        %v693 = llvm.getelementptr %egc[%v692] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v694 = llvm.load %v693 : !llvm.ptr -> f32
                        %v695 = arith.mulf %v690, %v694 : f32
                        %v696 = arith.muli %i, %kk : i64
                        %v697 = arith.addi %v696, %j2 : i64
                        %v698 = llvm.getelementptr %dqi[%v697] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v695, %v698 : f32, !llvm.ptr
                        %v699 = arith.mulf %acc#3, %scale : f32
                        %v700 = arith.muli %i, %kk : i64
                        %v701 = arith.addi %v700, %j3 : i64
                        %v702 = llvm.getelementptr %egc[%v701] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v703 = llvm.load %v702 : !llvm.ptr -> f32
                        %v704 = arith.mulf %v699, %v703 : f32
                        %v705 = arith.muli %i, %kk : i64
                        %v706 = arith.addi %v705, %j3 : i64
                        %v707 = llvm.getelementptr %dqi[%v706] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v704, %v707 : f32, !llvm.ptr
                        %v708 = arith.mulf %acc#4, %scale : f32
                        %v709 = arith.muli %i1, %kk : i64
                        %v710 = arith.addi %v709, %j : i64
                        %v711 = llvm.getelementptr %egc[%v710] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v712 = llvm.load %v711 : !llvm.ptr -> f32
                        %v713 = arith.mulf %v708, %v712 : f32
                        %v714 = arith.muli %i1, %kk : i64
                        %v715 = arith.addi %v714, %j : i64
                        %v716 = llvm.getelementptr %dqi[%v715] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v713, %v716 : f32, !llvm.ptr
                        %v717 = arith.mulf %acc#5, %scale : f32
                        %v718 = arith.muli %i1, %kk : i64
                        %v719 = arith.addi %v718, %j1 : i64
                        %v720 = llvm.getelementptr %egc[%v719] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v721 = llvm.load %v720 : !llvm.ptr -> f32
                        %v722 = arith.mulf %v717, %v721 : f32
                        %v723 = arith.muli %i1, %kk : i64
                        %v724 = arith.addi %v723, %j1 : i64
                        %v725 = llvm.getelementptr %dqi[%v724] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v722, %v725 : f32, !llvm.ptr
                        %v726 = arith.mulf %acc#6, %scale : f32
                        %v727 = arith.muli %i1, %kk : i64
                        %v728 = arith.addi %v727, %j2 : i64
                        %v729 = llvm.getelementptr %egc[%v728] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v730 = llvm.load %v729 : !llvm.ptr -> f32
                        %v731 = arith.mulf %v726, %v730 : f32
                        %v732 = arith.muli %i1, %kk : i64
                        %v733 = arith.addi %v732, %j2 : i64
                        %v734 = llvm.getelementptr %dqi[%v733] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v731, %v734 : f32, !llvm.ptr
                        %v735 = arith.mulf %acc#7, %scale : f32
                        %v736 = arith.muli %i1, %kk : i64
                        %v737 = arith.addi %v736, %j3 : i64
                        %v738 = llvm.getelementptr %egc[%v737] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v739 = llvm.load %v738 : !llvm.ptr -> f32
                        %v740 = arith.mulf %v735, %v739 : f32
                        %v741 = arith.muli %i1, %kk : i64
                        %v742 = arith.addi %v741, %j3 : i64
                        %v743 = llvm.getelementptr %dqi[%v742] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v740, %v743 : f32, !llvm.ptr
                    }
                }
                // dq = egc*(dA.ku) + dq_inter ; dqi and out (2x2, inner j<=i+1 via block bound)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %kk step %four : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %j2 = arith.addi %j, %two : i64
                        %j3 = arith.addi %j, %three : i64
                        %v744 = arith.addi %i, %two : i64
                        %acc:8 = scf.for %kk_ = %zero to %v744 step %two iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f, %a4 = %zero_f, %a5 = %zero_f, %a6 = %zero_f, %a7 = %zero_f) -> (f32, f32, f32, f32, f32, f32, f32, f32) : i64 {
                            %k1 = arith.addi %kk_, %one : i64
                            %v745 = arith.muli %i, %c : i64
                            %v746 = arith.addi %v745, %kk_ : i64
                            %v747 = llvm.getelementptr %dA[%v746] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v748 = llvm.load %v747 : !llvm.ptr -> f32
                            %v749 = arith.muli %i1, %c : i64
                            %v750 = arith.addi %v749, %kk_ : i64
                            %v751 = llvm.getelementptr %dA[%v750] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v752 = llvm.load %v751 : !llvm.ptr -> f32
                            %v753 = arith.muli %kk_, %kk : i64
                            %v754 = arith.addi %v753, %j : i64
                            %v755 = llvm.getelementptr %ku[%v754] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v756 = llvm.load %v755 : !llvm.ptr -> f32
                            %v757 = arith.muli %kk_, %kk : i64
                            %v758 = arith.addi %v757, %j1 : i64
                            %v759 = llvm.getelementptr %ku[%v758] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v760 = llvm.load %v759 : !llvm.ptr -> f32
                            %v761 = arith.muli %kk_, %kk : i64
                            %v762 = arith.addi %v761, %j2 : i64
                            %v763 = llvm.getelementptr %ku[%v762] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v764 = llvm.load %v763 : !llvm.ptr -> f32
                            %v765 = arith.muli %kk_, %kk : i64
                            %v766 = arith.addi %v765, %j3 : i64
                            %v767 = llvm.getelementptr %ku[%v766] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v768 = llvm.load %v767 : !llvm.ptr -> f32
                            %v769 = llvm.intr.fma(%v748, %v756, %a0) : (f32, f32, f32) -> f32
                            %v770 = llvm.intr.fma(%v748, %v760, %a1) : (f32, f32, f32) -> f32
                            %v771 = llvm.intr.fma(%v748, %v764, %a2) : (f32, f32, f32) -> f32
                            %v772 = llvm.intr.fma(%v748, %v768, %a3) : (f32, f32, f32) -> f32
                            %v773 = llvm.intr.fma(%v752, %v756, %a4) : (f32, f32, f32) -> f32
                            %v774 = llvm.intr.fma(%v752, %v760, %a5) : (f32, f32, f32) -> f32
                            %v775 = llvm.intr.fma(%v752, %v764, %a6) : (f32, f32, f32) -> f32
                            %v776 = llvm.intr.fma(%v752, %v768, %a7) : (f32, f32, f32) -> f32
                            %v777 = arith.muli %i, %c : i64
                            %v778 = arith.addi %v777, %k1 : i64
                            %v779 = llvm.getelementptr %dA[%v778] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v780 = llvm.load %v779 : !llvm.ptr -> f32
                            %v781 = arith.muli %i1, %c : i64
                            %v782 = arith.addi %v781, %k1 : i64
                            %v783 = llvm.getelementptr %dA[%v782] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v784 = llvm.load %v783 : !llvm.ptr -> f32
                            %v785 = arith.muli %k1, %kk : i64
                            %v786 = arith.addi %v785, %j : i64
                            %v787 = llvm.getelementptr %ku[%v786] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v788 = llvm.load %v787 : !llvm.ptr -> f32
                            %v789 = arith.muli %k1, %kk : i64
                            %v790 = arith.addi %v789, %j1 : i64
                            %v791 = llvm.getelementptr %ku[%v790] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v792 = llvm.load %v791 : !llvm.ptr -> f32
                            %v793 = arith.muli %k1, %kk : i64
                            %v794 = arith.addi %v793, %j2 : i64
                            %v795 = llvm.getelementptr %ku[%v794] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v796 = llvm.load %v795 : !llvm.ptr -> f32
                            %v797 = arith.muli %k1, %kk : i64
                            %v798 = arith.addi %v797, %j3 : i64
                            %v799 = llvm.getelementptr %ku[%v798] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v800 = llvm.load %v799 : !llvm.ptr -> f32
                            %v801 = llvm.intr.fma(%v780, %v788, %v769) : (f32, f32, f32) -> f32
                            %v802 = llvm.intr.fma(%v780, %v792, %v770) : (f32, f32, f32) -> f32
                            %v803 = llvm.intr.fma(%v780, %v796, %v771) : (f32, f32, f32) -> f32
                            %v804 = llvm.intr.fma(%v780, %v800, %v772) : (f32, f32, f32) -> f32
                            %v805 = llvm.intr.fma(%v784, %v788, %v773) : (f32, f32, f32) -> f32
                            %v806 = llvm.intr.fma(%v784, %v792, %v774) : (f32, f32, f32) -> f32
                            %v807 = llvm.intr.fma(%v784, %v796, %v775) : (f32, f32, f32) -> f32
                            %v808 = llvm.intr.fma(%v784, %v800, %v776) : (f32, f32, f32) -> f32
                            scf.yield %v801, %v802, %v803, %v804, %v805, %v806, %v807, %v808 : f32, f32, f32, f32, f32, f32, f32, f32
                        }
                        %v809 = arith.muli %i, %kk : i64
                        %v810 = arith.addi %v809, %j : i64
                        %v811 = llvm.getelementptr %egc[%v810] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v812 = llvm.load %v811 : !llvm.ptr -> f32
                        %v813 = arith.mulf %acc#0, %v812 : f32
                        %v814 = arith.muli %i, %kk : i64
                        %v815 = arith.addi %v814, %j : i64
                        %v816 = llvm.getelementptr %dqi[%v815] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v817 = llvm.load %v816 : !llvm.ptr -> f32
                        %v818 = arith.addf %v813, %v817 : f32
                        %v819 = arith.muli %i, %hk : i64
                        %v820 = arith.addi %v819, %j : i64
                        %v821 = arith.addi %v250, %v820 : i64
                        %v822 = llvm.getelementptr %out[%v821] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v818, %v822 : f32, !llvm.ptr
                        %v823 = arith.muli %i, %kk : i64
                        %v824 = arith.addi %v823, %j1 : i64
                        %v825 = llvm.getelementptr %egc[%v824] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v826 = llvm.load %v825 : !llvm.ptr -> f32
                        %v827 = arith.mulf %acc#1, %v826 : f32
                        %v828 = arith.muli %i, %kk : i64
                        %v829 = arith.addi %v828, %j1 : i64
                        %v830 = llvm.getelementptr %dqi[%v829] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v831 = llvm.load %v830 : !llvm.ptr -> f32
                        %v832 = arith.addf %v827, %v831 : f32
                        %v833 = arith.muli %i, %hk : i64
                        %v834 = arith.addi %v833, %j1 : i64
                        %v835 = arith.addi %v250, %v834 : i64
                        %v836 = llvm.getelementptr %out[%v835] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v832, %v836 : f32, !llvm.ptr
                        %v837 = arith.muli %i, %kk : i64
                        %v838 = arith.addi %v837, %j2 : i64
                        %v839 = llvm.getelementptr %egc[%v838] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v840 = llvm.load %v839 : !llvm.ptr -> f32
                        %v841 = arith.mulf %acc#2, %v840 : f32
                        %v842 = arith.muli %i, %kk : i64
                        %v843 = arith.addi %v842, %j2 : i64
                        %v844 = llvm.getelementptr %dqi[%v843] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v845 = llvm.load %v844 : !llvm.ptr -> f32
                        %v846 = arith.addf %v841, %v845 : f32
                        %v847 = arith.muli %i, %hk : i64
                        %v848 = arith.addi %v847, %j2 : i64
                        %v849 = arith.addi %v250, %v848 : i64
                        %v850 = llvm.getelementptr %out[%v849] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v846, %v850 : f32, !llvm.ptr
                        %v851 = arith.muli %i, %kk : i64
                        %v852 = arith.addi %v851, %j3 : i64
                        %v853 = llvm.getelementptr %egc[%v852] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v854 = llvm.load %v853 : !llvm.ptr -> f32
                        %v855 = arith.mulf %acc#3, %v854 : f32
                        %v856 = arith.muli %i, %kk : i64
                        %v857 = arith.addi %v856, %j3 : i64
                        %v858 = llvm.getelementptr %dqi[%v857] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v859 = llvm.load %v858 : !llvm.ptr -> f32
                        %v860 = arith.addf %v855, %v859 : f32
                        %v861 = arith.muli %i, %hk : i64
                        %v862 = arith.addi %v861, %j3 : i64
                        %v863 = arith.addi %v250, %v862 : i64
                        %v864 = llvm.getelementptr %out[%v863] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v860, %v864 : f32, !llvm.ptr
                        %v865 = arith.muli %i1, %kk : i64
                        %v866 = arith.addi %v865, %j : i64
                        %v867 = llvm.getelementptr %egc[%v866] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v868 = llvm.load %v867 : !llvm.ptr -> f32
                        %v869 = arith.mulf %acc#4, %v868 : f32
                        %v870 = arith.muli %i1, %kk : i64
                        %v871 = arith.addi %v870, %j : i64
                        %v872 = llvm.getelementptr %dqi[%v871] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v873 = llvm.load %v872 : !llvm.ptr -> f32
                        %v874 = arith.addf %v869, %v873 : f32
                        %v875 = arith.muli %i1, %hk : i64
                        %v876 = arith.addi %v875, %j : i64
                        %v877 = arith.addi %v250, %v876 : i64
                        %v878 = llvm.getelementptr %out[%v877] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v874, %v878 : f32, !llvm.ptr
                        %v879 = arith.muli %i1, %kk : i64
                        %v880 = arith.addi %v879, %j1 : i64
                        %v881 = llvm.getelementptr %egc[%v880] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v882 = llvm.load %v881 : !llvm.ptr -> f32
                        %v883 = arith.mulf %acc#5, %v882 : f32
                        %v884 = arith.muli %i1, %kk : i64
                        %v885 = arith.addi %v884, %j1 : i64
                        %v886 = llvm.getelementptr %dqi[%v885] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v887 = llvm.load %v886 : !llvm.ptr -> f32
                        %v888 = arith.addf %v883, %v887 : f32
                        %v889 = arith.muli %i1, %hk : i64
                        %v890 = arith.addi %v889, %j1 : i64
                        %v891 = arith.addi %v250, %v890 : i64
                        %v892 = llvm.getelementptr %out[%v891] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v888, %v892 : f32, !llvm.ptr
                        %v893 = arith.muli %i1, %kk : i64
                        %v894 = arith.addi %v893, %j2 : i64
                        %v895 = llvm.getelementptr %egc[%v894] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v896 = llvm.load %v895 : !llvm.ptr -> f32
                        %v897 = arith.mulf %acc#6, %v896 : f32
                        %v898 = arith.muli %i1, %kk : i64
                        %v899 = arith.addi %v898, %j2 : i64
                        %v900 = llvm.getelementptr %dqi[%v899] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v901 = llvm.load %v900 : !llvm.ptr -> f32
                        %v902 = arith.addf %v897, %v901 : f32
                        %v903 = arith.muli %i1, %hk : i64
                        %v904 = arith.addi %v903, %j2 : i64
                        %v905 = arith.addi %v250, %v904 : i64
                        %v906 = llvm.getelementptr %out[%v905] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v902, %v906 : f32, !llvm.ptr
                        %v907 = arith.muli %i1, %kk : i64
                        %v908 = arith.addi %v907, %j3 : i64
                        %v909 = llvm.getelementptr %egc[%v908] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v910 = llvm.load %v909 : !llvm.ptr -> f32
                        %v911 = arith.mulf %acc#7, %v910 : f32
                        %v912 = arith.muli %i1, %kk : i64
                        %v913 = arith.addi %v912, %j3 : i64
                        %v914 = llvm.getelementptr %dqi[%v913] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v915 = llvm.load %v914 : !llvm.ptr -> f32
                        %v916 = arith.addf %v911, %v915 : f32
                        %v917 = arith.muli %i1, %hk : i64
                        %v918 = arith.addi %v917, %j3 : i64
                        %v919 = arith.addi %v250, %v918 : i64
                        %v920 = llvm.getelementptr %out[%v919] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v916, %v920 : f32, !llvm.ptr
                    }
                }
                // dk = eigc*(dA^T.qg) + dkint ; dki and out (2x2, inner i>=j)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %kk step %four : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %j2 = arith.addi %j, %two : i64
                        %j3 = arith.addi %j, %three : i64
                        %acc:8 = scf.for %kk_ = %i to %c step %two iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f, %a4 = %zero_f, %a5 = %zero_f, %a6 = %zero_f, %a7 = %zero_f) -> (f32, f32, f32, f32, f32, f32, f32, f32) : i64 {
                            %k1 = arith.addi %kk_, %one : i64
                            %v921 = arith.muli %kk_, %c : i64
                            %v922 = arith.addi %v921, %i : i64
                            %v923 = llvm.getelementptr %dA[%v922] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v924 = llvm.load %v923 : !llvm.ptr -> f32
                            %v925 = arith.muli %kk_, %c : i64
                            %v926 = arith.addi %v925, %i1 : i64
                            %v927 = llvm.getelementptr %dA[%v926] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v928 = llvm.load %v927 : !llvm.ptr -> f32
                            %v929 = arith.muli %kk_, %kk : i64
                            %v930 = arith.addi %v929, %j : i64
                            %v931 = llvm.getelementptr %qg[%v930] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v932 = llvm.load %v931 : !llvm.ptr -> f32
                            %v933 = arith.muli %kk_, %kk : i64
                            %v934 = arith.addi %v933, %j1 : i64
                            %v935 = llvm.getelementptr %qg[%v934] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v936 = llvm.load %v935 : !llvm.ptr -> f32
                            %v937 = arith.muli %kk_, %kk : i64
                            %v938 = arith.addi %v937, %j2 : i64
                            %v939 = llvm.getelementptr %qg[%v938] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v940 = llvm.load %v939 : !llvm.ptr -> f32
                            %v941 = arith.muli %kk_, %kk : i64
                            %v942 = arith.addi %v941, %j3 : i64
                            %v943 = llvm.getelementptr %qg[%v942] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v944 = llvm.load %v943 : !llvm.ptr -> f32
                            %v945 = llvm.intr.fma(%v924, %v932, %a0) : (f32, f32, f32) -> f32
                            %v946 = llvm.intr.fma(%v924, %v936, %a1) : (f32, f32, f32) -> f32
                            %v947 = llvm.intr.fma(%v924, %v940, %a2) : (f32, f32, f32) -> f32
                            %v948 = llvm.intr.fma(%v924, %v944, %a3) : (f32, f32, f32) -> f32
                            %v949 = llvm.intr.fma(%v928, %v932, %a4) : (f32, f32, f32) -> f32
                            %v950 = llvm.intr.fma(%v928, %v936, %a5) : (f32, f32, f32) -> f32
                            %v951 = llvm.intr.fma(%v928, %v940, %a6) : (f32, f32, f32) -> f32
                            %v952 = llvm.intr.fma(%v928, %v944, %a7) : (f32, f32, f32) -> f32
                            %v953 = arith.muli %k1, %c : i64
                            %v954 = arith.addi %v953, %i : i64
                            %v955 = llvm.getelementptr %dA[%v954] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v956 = llvm.load %v955 : !llvm.ptr -> f32
                            %v957 = arith.muli %k1, %c : i64
                            %v958 = arith.addi %v957, %i1 : i64
                            %v959 = llvm.getelementptr %dA[%v958] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v960 = llvm.load %v959 : !llvm.ptr -> f32
                            %v961 = arith.muli %k1, %kk : i64
                            %v962 = arith.addi %v961, %j : i64
                            %v963 = llvm.getelementptr %qg[%v962] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v964 = llvm.load %v963 : !llvm.ptr -> f32
                            %v965 = arith.muli %k1, %kk : i64
                            %v966 = arith.addi %v965, %j1 : i64
                            %v967 = llvm.getelementptr %qg[%v966] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v968 = llvm.load %v967 : !llvm.ptr -> f32
                            %v969 = arith.muli %k1, %kk : i64
                            %v970 = arith.addi %v969, %j2 : i64
                            %v971 = llvm.getelementptr %qg[%v970] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v972 = llvm.load %v971 : !llvm.ptr -> f32
                            %v973 = arith.muli %k1, %kk : i64
                            %v974 = arith.addi %v973, %j3 : i64
                            %v975 = llvm.getelementptr %qg[%v974] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v976 = llvm.load %v975 : !llvm.ptr -> f32
                            %v977 = llvm.intr.fma(%v956, %v964, %v945) : (f32, f32, f32) -> f32
                            %v978 = llvm.intr.fma(%v956, %v968, %v946) : (f32, f32, f32) -> f32
                            %v979 = llvm.intr.fma(%v956, %v972, %v947) : (f32, f32, f32) -> f32
                            %v980 = llvm.intr.fma(%v956, %v976, %v948) : (f32, f32, f32) -> f32
                            %v981 = llvm.intr.fma(%v960, %v964, %v949) : (f32, f32, f32) -> f32
                            %v982 = llvm.intr.fma(%v960, %v968, %v950) : (f32, f32, f32) -> f32
                            %v983 = llvm.intr.fma(%v960, %v972, %v951) : (f32, f32, f32) -> f32
                            %v984 = llvm.intr.fma(%v960, %v976, %v952) : (f32, f32, f32) -> f32
                            scf.yield %v977, %v978, %v979, %v980, %v981, %v982, %v983, %v984 : f32, f32, f32, f32, f32, f32, f32, f32
                        }
                        %v985 = arith.muli %i, %kk : i64
                        %v986 = arith.addi %v985, %j : i64
                        %v987 = llvm.getelementptr %eigc[%v986] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v988 = llvm.load %v987 : !llvm.ptr -> f32
                        %v989 = arith.mulf %acc#0, %v988 : f32
                        %v990 = arith.muli %i, %kk : i64
                        %v991 = arith.addi %v990, %j : i64
                        %v992 = llvm.getelementptr %dkint[%v991] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v993 = llvm.load %v992 : !llvm.ptr -> f32
                        %v994 = arith.addf %v989, %v993 : f32
                        %v995 = arith.muli %i, %hk : i64
                        %v996 = arith.addi %v995, %j : i64
                        %v997 = arith.addi %v250, %v996 : i64
                        %v998 = arith.addi %dk_base, %v997 : i64
                        %v999 = llvm.getelementptr %out[%v998] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v994, %v999 : f32, !llvm.ptr
                        %v1000 = arith.muli %i, %kk : i64
                        %v1001 = arith.addi %v1000, %j1 : i64
                        %v1002 = llvm.getelementptr %eigc[%v1001] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1003 = llvm.load %v1002 : !llvm.ptr -> f32
                        %v1004 = arith.mulf %acc#1, %v1003 : f32
                        %v1005 = arith.muli %i, %kk : i64
                        %v1006 = arith.addi %v1005, %j1 : i64
                        %v1007 = llvm.getelementptr %dkint[%v1006] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1008 = llvm.load %v1007 : !llvm.ptr -> f32
                        %v1009 = arith.addf %v1004, %v1008 : f32
                        %v1010 = arith.muli %i, %hk : i64
                        %v1011 = arith.addi %v1010, %j1 : i64
                        %v1012 = arith.addi %v250, %v1011 : i64
                        %v1013 = arith.addi %dk_base, %v1012 : i64
                        %v1014 = llvm.getelementptr %out[%v1013] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1009, %v1014 : f32, !llvm.ptr
                        %v1015 = arith.muli %i, %kk : i64
                        %v1016 = arith.addi %v1015, %j2 : i64
                        %v1017 = llvm.getelementptr %eigc[%v1016] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1018 = llvm.load %v1017 : !llvm.ptr -> f32
                        %v1019 = arith.mulf %acc#2, %v1018 : f32
                        %v1020 = arith.muli %i, %kk : i64
                        %v1021 = arith.addi %v1020, %j2 : i64
                        %v1022 = llvm.getelementptr %dkint[%v1021] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1023 = llvm.load %v1022 : !llvm.ptr -> f32
                        %v1024 = arith.addf %v1019, %v1023 : f32
                        %v1025 = arith.muli %i, %hk : i64
                        %v1026 = arith.addi %v1025, %j2 : i64
                        %v1027 = arith.addi %v250, %v1026 : i64
                        %v1028 = arith.addi %dk_base, %v1027 : i64
                        %v1029 = llvm.getelementptr %out[%v1028] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1024, %v1029 : f32, !llvm.ptr
                        %v1030 = arith.muli %i, %kk : i64
                        %v1031 = arith.addi %v1030, %j3 : i64
                        %v1032 = llvm.getelementptr %eigc[%v1031] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1033 = llvm.load %v1032 : !llvm.ptr -> f32
                        %v1034 = arith.mulf %acc#3, %v1033 : f32
                        %v1035 = arith.muli %i, %kk : i64
                        %v1036 = arith.addi %v1035, %j3 : i64
                        %v1037 = llvm.getelementptr %dkint[%v1036] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1038 = llvm.load %v1037 : !llvm.ptr -> f32
                        %v1039 = arith.addf %v1034, %v1038 : f32
                        %v1040 = arith.muli %i, %hk : i64
                        %v1041 = arith.addi %v1040, %j3 : i64
                        %v1042 = arith.addi %v250, %v1041 : i64
                        %v1043 = arith.addi %dk_base, %v1042 : i64
                        %v1044 = llvm.getelementptr %out[%v1043] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1039, %v1044 : f32, !llvm.ptr
                        %v1045 = arith.muli %i1, %kk : i64
                        %v1046 = arith.addi %v1045, %j : i64
                        %v1047 = llvm.getelementptr %eigc[%v1046] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1048 = llvm.load %v1047 : !llvm.ptr -> f32
                        %v1049 = arith.mulf %acc#4, %v1048 : f32
                        %v1050 = arith.muli %i1, %kk : i64
                        %v1051 = arith.addi %v1050, %j : i64
                        %v1052 = llvm.getelementptr %dkint[%v1051] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1053 = llvm.load %v1052 : !llvm.ptr -> f32
                        %v1054 = arith.addf %v1049, %v1053 : f32
                        %v1055 = arith.muli %i1, %hk : i64
                        %v1056 = arith.addi %v1055, %j : i64
                        %v1057 = arith.addi %v250, %v1056 : i64
                        %v1058 = arith.addi %dk_base, %v1057 : i64
                        %v1059 = llvm.getelementptr %out[%v1058] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1054, %v1059 : f32, !llvm.ptr
                        %v1060 = arith.muli %i1, %kk : i64
                        %v1061 = arith.addi %v1060, %j1 : i64
                        %v1062 = llvm.getelementptr %eigc[%v1061] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1063 = llvm.load %v1062 : !llvm.ptr -> f32
                        %v1064 = arith.mulf %acc#5, %v1063 : f32
                        %v1065 = arith.muli %i1, %kk : i64
                        %v1066 = arith.addi %v1065, %j1 : i64
                        %v1067 = llvm.getelementptr %dkint[%v1066] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1068 = llvm.load %v1067 : !llvm.ptr -> f32
                        %v1069 = arith.addf %v1064, %v1068 : f32
                        %v1070 = arith.muli %i1, %hk : i64
                        %v1071 = arith.addi %v1070, %j1 : i64
                        %v1072 = arith.addi %v250, %v1071 : i64
                        %v1073 = arith.addi %dk_base, %v1072 : i64
                        %v1074 = llvm.getelementptr %out[%v1073] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1069, %v1074 : f32, !llvm.ptr
                        %v1075 = arith.muli %i1, %kk : i64
                        %v1076 = arith.addi %v1075, %j2 : i64
                        %v1077 = llvm.getelementptr %eigc[%v1076] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1078 = llvm.load %v1077 : !llvm.ptr -> f32
                        %v1079 = arith.mulf %acc#6, %v1078 : f32
                        %v1080 = arith.muli %i1, %kk : i64
                        %v1081 = arith.addi %v1080, %j2 : i64
                        %v1082 = llvm.getelementptr %dkint[%v1081] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1083 = llvm.load %v1082 : !llvm.ptr -> f32
                        %v1084 = arith.addf %v1079, %v1083 : f32
                        %v1085 = arith.muli %i1, %hk : i64
                        %v1086 = arith.addi %v1085, %j2 : i64
                        %v1087 = arith.addi %v250, %v1086 : i64
                        %v1088 = arith.addi %dk_base, %v1087 : i64
                        %v1089 = llvm.getelementptr %out[%v1088] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1084, %v1089 : f32, !llvm.ptr
                        %v1090 = arith.muli %i1, %kk : i64
                        %v1091 = arith.addi %v1090, %j3 : i64
                        %v1092 = llvm.getelementptr %eigc[%v1091] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1093 = llvm.load %v1092 : !llvm.ptr -> f32
                        %v1094 = arith.mulf %acc#7, %v1093 : f32
                        %v1095 = arith.muli %i1, %kk : i64
                        %v1096 = arith.addi %v1095, %j3 : i64
                        %v1097 = llvm.getelementptr %dkint[%v1096] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1098 = llvm.load %v1097 : !llvm.ptr -> f32
                        %v1099 = arith.addf %v1094, %v1098 : f32
                        %v1100 = arith.muli %i1, %hk : i64
                        %v1101 = arith.addi %v1100, %j3 : i64
                        %v1102 = arith.addi %v250, %v1101 : i64
                        %v1103 = arith.addi %dk_base, %v1102 : i64
                        %v1104 = llvm.getelementptr %out[%v1103] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1099, %v1104 : f32, !llvm.ptr
                    }
                }
                // dv = A^T.do + ku.dhd ; out (2x2, inner j>=i)
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %vv step %four : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %j2 = arith.addi %j, %two : i64
                        %j3 = arith.addi %j, %three : i64
                        %acc:8 = scf.for %kk_ = %i to %c step %two iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f, %a4 = %zero_f, %a5 = %zero_f, %a6 = %zero_f, %a7 = %zero_f) -> (f32, f32, f32, f32, f32, f32, f32, f32) : i64 {
                            %k1 = arith.addi %kk_, %one : i64
                            %v1105 = arith.muli %kk_, %c : i64
                            %v1106 = arith.addi %v1105, %i : i64
                            %v1107 = llvm.getelementptr %A[%v1106] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1108 = llvm.load %v1107 : !llvm.ptr -> f32
                            %v1109 = arith.muli %kk_, %c : i64
                            %v1110 = arith.addi %v1109, %i1 : i64
                            %v1111 = llvm.getelementptr %A[%v1110] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1112 = llvm.load %v1111 : !llvm.ptr -> f32
                            %v1113 = arith.muli %kk_, %hv : i64
                            %v1114 = arith.addi %v1113, %j : i64
                            %v1115 = arith.addi %v252, %v1114 : i64
                            %v1116 = llvm.getelementptr %do[%v1115] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1117 = llvm.load %v1116 : !llvm.ptr -> f32
                            %v1118 = arith.muli %kk_, %hv : i64
                            %v1119 = arith.addi %v1118, %j1 : i64
                            %v1120 = arith.addi %v252, %v1119 : i64
                            %v1121 = llvm.getelementptr %do[%v1120] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1122 = llvm.load %v1121 : !llvm.ptr -> f32
                            %v1123 = arith.muli %kk_, %hv : i64
                            %v1124 = arith.addi %v1123, %j2 : i64
                            %v1125 = arith.addi %v252, %v1124 : i64
                            %v1126 = llvm.getelementptr %do[%v1125] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1127 = llvm.load %v1126 : !llvm.ptr -> f32
                            %v1128 = arith.muli %kk_, %hv : i64
                            %v1129 = arith.addi %v1128, %j3 : i64
                            %v1130 = arith.addi %v252, %v1129 : i64
                            %v1131 = llvm.getelementptr %do[%v1130] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1132 = llvm.load %v1131 : !llvm.ptr -> f32
                            %v1133 = llvm.intr.fma(%v1108, %v1117, %a0) : (f32, f32, f32) -> f32
                            %v1134 = llvm.intr.fma(%v1108, %v1122, %a1) : (f32, f32, f32) -> f32
                            %v1135 = llvm.intr.fma(%v1108, %v1127, %a2) : (f32, f32, f32) -> f32
                            %v1136 = llvm.intr.fma(%v1108, %v1132, %a3) : (f32, f32, f32) -> f32
                            %v1137 = llvm.intr.fma(%v1112, %v1117, %a4) : (f32, f32, f32) -> f32
                            %v1138 = llvm.intr.fma(%v1112, %v1122, %a5) : (f32, f32, f32) -> f32
                            %v1139 = llvm.intr.fma(%v1112, %v1127, %a6) : (f32, f32, f32) -> f32
                            %v1140 = llvm.intr.fma(%v1112, %v1132, %a7) : (f32, f32, f32) -> f32
                            %v1141 = arith.muli %k1, %c : i64
                            %v1142 = arith.addi %v1141, %i : i64
                            %v1143 = llvm.getelementptr %A[%v1142] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1144 = llvm.load %v1143 : !llvm.ptr -> f32
                            %v1145 = arith.muli %k1, %c : i64
                            %v1146 = arith.addi %v1145, %i1 : i64
                            %v1147 = llvm.getelementptr %A[%v1146] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1148 = llvm.load %v1147 : !llvm.ptr -> f32
                            %v1149 = arith.muli %k1, %hv : i64
                            %v1150 = arith.addi %v1149, %j : i64
                            %v1151 = arith.addi %v252, %v1150 : i64
                            %v1152 = llvm.getelementptr %do[%v1151] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1153 = llvm.load %v1152 : !llvm.ptr -> f32
                            %v1154 = arith.muli %k1, %hv : i64
                            %v1155 = arith.addi %v1154, %j1 : i64
                            %v1156 = arith.addi %v252, %v1155 : i64
                            %v1157 = llvm.getelementptr %do[%v1156] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1158 = llvm.load %v1157 : !llvm.ptr -> f32
                            %v1159 = arith.muli %k1, %hv : i64
                            %v1160 = arith.addi %v1159, %j2 : i64
                            %v1161 = arith.addi %v252, %v1160 : i64
                            %v1162 = llvm.getelementptr %do[%v1161] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1163 = llvm.load %v1162 : !llvm.ptr -> f32
                            %v1164 = arith.muli %k1, %hv : i64
                            %v1165 = arith.addi %v1164, %j3 : i64
                            %v1166 = arith.addi %v252, %v1165 : i64
                            %v1167 = llvm.getelementptr %do[%v1166] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1168 = llvm.load %v1167 : !llvm.ptr -> f32
                            %v1169 = llvm.intr.fma(%v1144, %v1153, %v1133) : (f32, f32, f32) -> f32
                            %v1170 = llvm.intr.fma(%v1144, %v1158, %v1134) : (f32, f32, f32) -> f32
                            %v1171 = llvm.intr.fma(%v1144, %v1163, %v1135) : (f32, f32, f32) -> f32
                            %v1172 = llvm.intr.fma(%v1144, %v1168, %v1136) : (f32, f32, f32) -> f32
                            %v1173 = llvm.intr.fma(%v1148, %v1153, %v1137) : (f32, f32, f32) -> f32
                            %v1174 = llvm.intr.fma(%v1148, %v1158, %v1138) : (f32, f32, f32) -> f32
                            %v1175 = llvm.intr.fma(%v1148, %v1163, %v1139) : (f32, f32, f32) -> f32
                            %v1176 = llvm.intr.fma(%v1148, %v1168, %v1140) : (f32, f32, f32) -> f32
                            scf.yield %v1169, %v1170, %v1171, %v1172, %v1173, %v1174, %v1175, %v1176 : f32, f32, f32, f32, f32, f32, f32, f32
                        }
                        %v1177 = arith.muli %i, %hv : i64
                        %v1178 = arith.addi %v1177, %j : i64
                        %v1179 = arith.addi %v252, %v1178 : i64
                        %v1180 = arith.addi %dv_base, %v1179 : i64
                        %v1181 = llvm.getelementptr %out[%v1180] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#0, %v1181 : f32, !llvm.ptr
                        %v1182 = arith.muli %i, %hv : i64
                        %v1183 = arith.addi %v1182, %j1 : i64
                        %v1184 = arith.addi %v252, %v1183 : i64
                        %v1185 = arith.addi %dv_base, %v1184 : i64
                        %v1186 = llvm.getelementptr %out[%v1185] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#1, %v1186 : f32, !llvm.ptr
                        %v1187 = arith.muli %i, %hv : i64
                        %v1188 = arith.addi %v1187, %j2 : i64
                        %v1189 = arith.addi %v252, %v1188 : i64
                        %v1190 = arith.addi %dv_base, %v1189 : i64
                        %v1191 = llvm.getelementptr %out[%v1190] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#2, %v1191 : f32, !llvm.ptr
                        %v1192 = arith.muli %i, %hv : i64
                        %v1193 = arith.addi %v1192, %j3 : i64
                        %v1194 = arith.addi %v252, %v1193 : i64
                        %v1195 = arith.addi %dv_base, %v1194 : i64
                        %v1196 = llvm.getelementptr %out[%v1195] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#3, %v1196 : f32, !llvm.ptr
                        %v1197 = arith.muli %i1, %hv : i64
                        %v1198 = arith.addi %v1197, %j : i64
                        %v1199 = arith.addi %v252, %v1198 : i64
                        %v1200 = arith.addi %dv_base, %v1199 : i64
                        %v1201 = llvm.getelementptr %out[%v1200] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#4, %v1201 : f32, !llvm.ptr
                        %v1202 = arith.muli %i1, %hv : i64
                        %v1203 = arith.addi %v1202, %j1 : i64
                        %v1204 = arith.addi %v252, %v1203 : i64
                        %v1205 = arith.addi %dv_base, %v1204 : i64
                        %v1206 = llvm.getelementptr %out[%v1205] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#5, %v1206 : f32, !llvm.ptr
                        %v1207 = arith.muli %i1, %hv : i64
                        %v1208 = arith.addi %v1207, %j2 : i64
                        %v1209 = arith.addi %v252, %v1208 : i64
                        %v1210 = arith.addi %dv_base, %v1209 : i64
                        %v1211 = llvm.getelementptr %out[%v1210] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#6, %v1211 : f32, !llvm.ptr
                        %v1212 = arith.muli %i1, %hv : i64
                        %v1213 = arith.addi %v1212, %j3 : i64
                        %v1214 = arith.addi %v252, %v1213 : i64
                        %v1215 = arith.addi %dv_base, %v1214 : i64
                        %v1216 = llvm.getelementptr %out[%v1215] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %acc#7, %v1216 : f32, !llvm.ptr
                    }
                }
                scf.for %i = %zero to %c step %two : i64 {
                    %i1 = arith.addi %i, %one : i64
                    scf.for %j = %zero to %vv step %four : i64 {
                        %j1 = arith.addi %j, %one : i64
                        %j2 = arith.addi %j, %two : i64
                        %j3 = arith.addi %j, %three : i64
                        %acc:8 = scf.for %kk_ = %zero to %kk step %two iter_args(%a0 = %zero_f, %a1 = %zero_f, %a2 = %zero_f, %a3 = %zero_f, %a4 = %zero_f, %a5 = %zero_f, %a6 = %zero_f, %a7 = %zero_f) -> (f32, f32, f32, f32, f32, f32, f32, f32) : i64 {
                            %k1 = arith.addi %kk_, %one : i64
                            %v1217 = arith.muli %i, %kk : i64
                            %v1218 = arith.addi %v1217, %kk_ : i64
                            %v1219 = llvm.getelementptr %ku[%v1218] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1220 = llvm.load %v1219 : !llvm.ptr -> f32
                            %v1221 = arith.muli %i1, %kk : i64
                            %v1222 = arith.addi %v1221, %kk_ : i64
                            %v1223 = llvm.getelementptr %ku[%v1222] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1224 = llvm.load %v1223 : !llvm.ptr -> f32
                            %v1225 = arith.muli %kk_, %vv : i64
                            %v1226 = arith.addi %v1225, %j : i64
                            %v1227 = llvm.getelementptr %dhd[%v1226] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1228 = llvm.load %v1227 : !llvm.ptr -> f32
                            %v1229 = arith.muli %kk_, %vv : i64
                            %v1230 = arith.addi %v1229, %j1 : i64
                            %v1231 = llvm.getelementptr %dhd[%v1230] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1232 = llvm.load %v1231 : !llvm.ptr -> f32
                            %v1233 = arith.muli %kk_, %vv : i64
                            %v1234 = arith.addi %v1233, %j2 : i64
                            %v1235 = llvm.getelementptr %dhd[%v1234] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1236 = llvm.load %v1235 : !llvm.ptr -> f32
                            %v1237 = arith.muli %kk_, %vv : i64
                            %v1238 = arith.addi %v1237, %j3 : i64
                            %v1239 = llvm.getelementptr %dhd[%v1238] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1240 = llvm.load %v1239 : !llvm.ptr -> f32
                            %v1241 = llvm.intr.fma(%v1220, %v1228, %a0) : (f32, f32, f32) -> f32
                            %v1242 = llvm.intr.fma(%v1220, %v1232, %a1) : (f32, f32, f32) -> f32
                            %v1243 = llvm.intr.fma(%v1220, %v1236, %a2) : (f32, f32, f32) -> f32
                            %v1244 = llvm.intr.fma(%v1220, %v1240, %a3) : (f32, f32, f32) -> f32
                            %v1245 = llvm.intr.fma(%v1224, %v1228, %a4) : (f32, f32, f32) -> f32
                            %v1246 = llvm.intr.fma(%v1224, %v1232, %a5) : (f32, f32, f32) -> f32
                            %v1247 = llvm.intr.fma(%v1224, %v1236, %a6) : (f32, f32, f32) -> f32
                            %v1248 = llvm.intr.fma(%v1224, %v1240, %a7) : (f32, f32, f32) -> f32
                            %v1249 = arith.muli %i, %kk : i64
                            %v1250 = arith.addi %v1249, %k1 : i64
                            %v1251 = llvm.getelementptr %ku[%v1250] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1252 = llvm.load %v1251 : !llvm.ptr -> f32
                            %v1253 = arith.muli %i1, %kk : i64
                            %v1254 = arith.addi %v1253, %k1 : i64
                            %v1255 = llvm.getelementptr %ku[%v1254] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1256 = llvm.load %v1255 : !llvm.ptr -> f32
                            %v1257 = arith.muli %k1, %vv : i64
                            %v1258 = arith.addi %v1257, %j : i64
                            %v1259 = llvm.getelementptr %dhd[%v1258] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1260 = llvm.load %v1259 : !llvm.ptr -> f32
                            %v1261 = arith.muli %k1, %vv : i64
                            %v1262 = arith.addi %v1261, %j1 : i64
                            %v1263 = llvm.getelementptr %dhd[%v1262] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1264 = llvm.load %v1263 : !llvm.ptr -> f32
                            %v1265 = arith.muli %k1, %vv : i64
                            %v1266 = arith.addi %v1265, %j2 : i64
                            %v1267 = llvm.getelementptr %dhd[%v1266] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1268 = llvm.load %v1267 : !llvm.ptr -> f32
                            %v1269 = arith.muli %k1, %vv : i64
                            %v1270 = arith.addi %v1269, %j3 : i64
                            %v1271 = llvm.getelementptr %dhd[%v1270] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %v1272 = llvm.load %v1271 : !llvm.ptr -> f32
                            %v1273 = llvm.intr.fma(%v1252, %v1260, %v1241) : (f32, f32, f32) -> f32
                            %v1274 = llvm.intr.fma(%v1252, %v1264, %v1242) : (f32, f32, f32) -> f32
                            %v1275 = llvm.intr.fma(%v1252, %v1268, %v1243) : (f32, f32, f32) -> f32
                            %v1276 = llvm.intr.fma(%v1252, %v1272, %v1244) : (f32, f32, f32) -> f32
                            %v1277 = llvm.intr.fma(%v1256, %v1260, %v1245) : (f32, f32, f32) -> f32
                            %v1278 = llvm.intr.fma(%v1256, %v1264, %v1246) : (f32, f32, f32) -> f32
                            %v1279 = llvm.intr.fma(%v1256, %v1268, %v1247) : (f32, f32, f32) -> f32
                            %v1280 = llvm.intr.fma(%v1256, %v1272, %v1248) : (f32, f32, f32) -> f32
                            scf.yield %v1273, %v1274, %v1275, %v1276, %v1277, %v1278, %v1279, %v1280 : f32, f32, f32, f32, f32, f32, f32, f32
                        }
                        %v1281 = arith.muli %i, %hv : i64
                        %v1282 = arith.addi %v1281, %j : i64
                        %v1283 = arith.addi %v252, %v1282 : i64
                        %v1284 = arith.addi %dv_base, %v1283 : i64
                        %v1285 = llvm.getelementptr %out[%v1284] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1286 = llvm.load %v1285 : !llvm.ptr -> f32
                        %v1287 = arith.addf %acc#0, %v1286 : f32
                        %v1288 = arith.muli %i, %hv : i64
                        %v1289 = arith.addi %v1288, %j : i64
                        %v1290 = arith.addi %v252, %v1289 : i64
                        %v1291 = arith.addi %dv_base, %v1290 : i64
                        %v1292 = llvm.getelementptr %out[%v1291] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1287, %v1292 : f32, !llvm.ptr
                        %v1293 = arith.muli %i, %hv : i64
                        %v1294 = arith.addi %v1293, %j1 : i64
                        %v1295 = arith.addi %v252, %v1294 : i64
                        %v1296 = arith.addi %dv_base, %v1295 : i64
                        %v1297 = llvm.getelementptr %out[%v1296] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1298 = llvm.load %v1297 : !llvm.ptr -> f32
                        %v1299 = arith.addf %acc#1, %v1298 : f32
                        %v1300 = arith.muli %i, %hv : i64
                        %v1301 = arith.addi %v1300, %j1 : i64
                        %v1302 = arith.addi %v252, %v1301 : i64
                        %v1303 = arith.addi %dv_base, %v1302 : i64
                        %v1304 = llvm.getelementptr %out[%v1303] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1299, %v1304 : f32, !llvm.ptr
                        %v1305 = arith.muli %i, %hv : i64
                        %v1306 = arith.addi %v1305, %j2 : i64
                        %v1307 = arith.addi %v252, %v1306 : i64
                        %v1308 = arith.addi %dv_base, %v1307 : i64
                        %v1309 = llvm.getelementptr %out[%v1308] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1310 = llvm.load %v1309 : !llvm.ptr -> f32
                        %v1311 = arith.addf %acc#2, %v1310 : f32
                        %v1312 = arith.muli %i, %hv : i64
                        %v1313 = arith.addi %v1312, %j2 : i64
                        %v1314 = arith.addi %v252, %v1313 : i64
                        %v1315 = arith.addi %dv_base, %v1314 : i64
                        %v1316 = llvm.getelementptr %out[%v1315] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1311, %v1316 : f32, !llvm.ptr
                        %v1317 = arith.muli %i, %hv : i64
                        %v1318 = arith.addi %v1317, %j3 : i64
                        %v1319 = arith.addi %v252, %v1318 : i64
                        %v1320 = arith.addi %dv_base, %v1319 : i64
                        %v1321 = llvm.getelementptr %out[%v1320] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1322 = llvm.load %v1321 : !llvm.ptr -> f32
                        %v1323 = arith.addf %acc#3, %v1322 : f32
                        %v1324 = arith.muli %i, %hv : i64
                        %v1325 = arith.addi %v1324, %j3 : i64
                        %v1326 = arith.addi %v252, %v1325 : i64
                        %v1327 = arith.addi %dv_base, %v1326 : i64
                        %v1328 = llvm.getelementptr %out[%v1327] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1323, %v1328 : f32, !llvm.ptr
                        %v1329 = arith.muli %i1, %hv : i64
                        %v1330 = arith.addi %v1329, %j : i64
                        %v1331 = arith.addi %v252, %v1330 : i64
                        %v1332 = arith.addi %dv_base, %v1331 : i64
                        %v1333 = llvm.getelementptr %out[%v1332] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1334 = llvm.load %v1333 : !llvm.ptr -> f32
                        %v1335 = arith.addf %acc#4, %v1334 : f32
                        %v1336 = arith.muli %i1, %hv : i64
                        %v1337 = arith.addi %v1336, %j : i64
                        %v1338 = arith.addi %v252, %v1337 : i64
                        %v1339 = arith.addi %dv_base, %v1338 : i64
                        %v1340 = llvm.getelementptr %out[%v1339] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1335, %v1340 : f32, !llvm.ptr
                        %v1341 = arith.muli %i1, %hv : i64
                        %v1342 = arith.addi %v1341, %j1 : i64
                        %v1343 = arith.addi %v252, %v1342 : i64
                        %v1344 = arith.addi %dv_base, %v1343 : i64
                        %v1345 = llvm.getelementptr %out[%v1344] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1346 = llvm.load %v1345 : !llvm.ptr -> f32
                        %v1347 = arith.addf %acc#5, %v1346 : f32
                        %v1348 = arith.muli %i1, %hv : i64
                        %v1349 = arith.addi %v1348, %j1 : i64
                        %v1350 = arith.addi %v252, %v1349 : i64
                        %v1351 = arith.addi %dv_base, %v1350 : i64
                        %v1352 = llvm.getelementptr %out[%v1351] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1347, %v1352 : f32, !llvm.ptr
                        %v1353 = arith.muli %i1, %hv : i64
                        %v1354 = arith.addi %v1353, %j2 : i64
                        %v1355 = arith.addi %v252, %v1354 : i64
                        %v1356 = arith.addi %dv_base, %v1355 : i64
                        %v1357 = llvm.getelementptr %out[%v1356] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1358 = llvm.load %v1357 : !llvm.ptr -> f32
                        %v1359 = arith.addf %acc#6, %v1358 : f32
                        %v1360 = arith.muli %i1, %hv : i64
                        %v1361 = arith.addi %v1360, %j2 : i64
                        %v1362 = arith.addi %v252, %v1361 : i64
                        %v1363 = arith.addi %dv_base, %v1362 : i64
                        %v1364 = llvm.getelementptr %out[%v1363] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1359, %v1364 : f32, !llvm.ptr
                        %v1365 = arith.muli %i1, %hv : i64
                        %v1366 = arith.addi %v1365, %j3 : i64
                        %v1367 = arith.addi %v252, %v1366 : i64
                        %v1368 = arith.addi %dv_base, %v1367 : i64
                        %v1369 = llvm.getelementptr %out[%v1368] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1370 = llvm.load %v1369 : !llvm.ptr -> f32
                        %v1371 = arith.addf %acc#7, %v1370 : f32
                        %v1372 = arith.muli %i1, %hv : i64
                        %v1373 = arith.addi %v1372, %j3 : i64
                        %v1374 = arith.addi %v252, %v1373 : i64
                        %v1375 = arith.addi %dv_base, %v1374 : i64
                        %v1376 = llvm.getelementptr %out[%v1375] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1371, %v1376 : f32, !llvm.ptr
                    }
                }
                // dg = reverse cumsum over i of (q*dq - k*dk) + inter corrections at i=C-1
                scf.for %kj = %zero to %kk step %one : i64 {
                    %v1377 = arith.addi %gl_base, %kj : i64
                    %v1378 = llvm.getelementptr %egc[%v1377] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %v1379 = llvm.load %v1378 : !llvm.ptr -> f32
                    %hv_ = scf.for %vj = %zero to %vv step %one iter_args(%a = %zero_f) -> f32 : i64 {
                        %v1380 = arith.muli %kj, %vv : i64
                        %v1381 = arith.addi %v1380, %vj : i64
                        %v1382 = arith.addi %hc_base, %v1381 : i64
                        %v1383 = llvm.getelementptr %h[%v1382] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1384 = llvm.load %v1383 : !llvm.ptr -> f32
                        %v1385 = arith.addi %dhc_base, %v1381 : i64
                        %v1386 = llvm.getelementptr %dhout[%v1385] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1387 = llvm.load %v1386 : !llvm.ptr -> f32
                        %v1388 = arith.mulf %v1384, %v1387 : f32
                        %v1389 = arith.addf %a, %v1388 : f32
                        scf.yield %v1389 : f32
                    }
                    %v1390 = arith.mulf %v1379, %hv_ : f32
                    %c2 = scf.for %i = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
                        %v1391 = arith.muli %i, %hk : i64
                        %v1392 = arith.addi %v1391, %kj : i64
                        %v1393 = arith.addi %v250, %v1392 : i64
                        %v1394 = llvm.getelementptr %k[%v1393] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1395 = llvm.load %v1394 : !llvm.ptr -> f32
                        %v1396 = arith.muli %i, %kk : i64
                        %v1397 = arith.addi %v1396, %kj : i64
                        %v1398 = llvm.getelementptr %dkint[%v1397] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1399 = llvm.load %v1398 : !llvm.ptr -> f32
                        %v1400 = arith.mulf %v1395, %v1399 : f32
                        %v1401 = arith.addf %a, %v1400 : f32
                        scf.yield %v1401 : f32
                    }
                    %v1402 = arith.addf %v1390, %c2 : f32
                    %dgr = scf.for %i = %zero to %c step %one iter_args(%acc = %v1402) -> f32 : i64 {
                        %v1403 = arith.subi %c, %one : i64
                        %v1404 = arith.subi %v1403, %i : i64
                        %v1405 = arith.muli %v1404, %kk : i64
                        %v1406 = arith.muli %v1404, %hk : i64
                        %v1407 = arith.addi %v1406, %kj : i64
                        %v1408 = arith.addi %v250, %v1407 : i64
                        %v1409 = llvm.getelementptr %q[%v1408] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1410 = llvm.load %v1409 : !llvm.ptr -> f32
                        %v1411 = arith.addi %v1406, %kj : i64
                        %v1412 = arith.addi %v250, %v1411 : i64
                        %v1413 = llvm.getelementptr %k[%v1412] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1414 = llvm.load %v1413 : !llvm.ptr -> f32
                        %v1415 = arith.addi %v1406, %kj : i64
                        %v1416 = arith.addi %v250, %v1415 : i64
                        %v1417 = llvm.getelementptr %out[%v1416] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1418 = llvm.load %v1417 : !llvm.ptr -> f32
                        %v1419 = arith.mulf %v1410, %v1418 : f32
                        %v1420 = arith.addi %v1406, %kj : i64
                        %v1421 = arith.addi %v250, %v1420 : i64
                        %v1422 = arith.addi %dk_base, %v1421 : i64
                        %v1423 = llvm.getelementptr %out[%v1422] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %v1424 = llvm.load %v1423 : !llvm.ptr -> f32
                        %v1425 = arith.mulf %v1414, %v1424 : f32
                        %v1426 = arith.subf %v1419, %v1425 : f32
                        %v1427 = arith.addf %acc, %v1426 : f32
                        %v1428 = arith.addi %v1406, %kj : i64
                        %v1429 = arith.addi %v250, %v1428 : i64
                        %v1430 = arith.addi %dg_base, %v1429 : i64
                        %v1431 = llvm.getelementptr %out[%v1430] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        llvm.store %v1427, %v1431 : f32, !llvm.ptr
                        scf.yield %v1427 : f32
                    }
                }
            }
        }
    }
    return %ok : i32
    }
    }
