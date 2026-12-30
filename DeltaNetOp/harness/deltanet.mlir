  // Baseline (direct translation) of TileOps DeltaNetOp (fwd+bwd) on the ame_current target.
  // Scalar FP32, generic shapes. Forward = bench_deltanet.py::_differentiable_fwd with the
  // Neumann-series inverse (ceil(log2 C) doubling rounds), backward = explicit chunkwise
  // reverse scan of autograd(loss = sum(o*do)) (the DeltaNetBwdOp math, verified vs autograd).
  // Per (b,h): the chunk inputs are first copied into zero-padded C-row buffers (rows >= n
  // are 0, so no load ever reads past S), then every product is a scalar i/j/k loop nest.
  // Stage 1 saves S[NC+1], Ainv, w, v_new, attn; stage 2 walks chunks in reverse. No AME state.
  module {
    func.func @ame_deltanet(%q: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr, %beta: !llvm.ptr, %do: !llvm.ptr, %out: !llvm.ptr, %b: i64, %h: i64, %s: i64, %dk: i64, %dv: i64, %c: i64) -> i32 {
    %v1 = arith.constant 0 : i64
    %v2 = arith.constant 1 : i64
    %v3 = arith.constant 2 : i64
    %v4 = arith.constant 0.0 : f32
    %v5 = arith.constant 1.0 : f32
    %v6 = arith.constant 0 : i32
    %v7 = arith.subi %c, %v2 : i64
    %v8 = arith.addi %s, %v7 : i64
    %v9 = arith.divsi %v8, %c : i64
    %rw:2 = scf.while (%t = %v2, %r = %v1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %t, %c : i64
      scf.condition(%more) %t, %r : i64, i64
    } do {
    ^bb0(%t: i64, %r: i64):
      %t2 = arith.muli %t, %v3 : i64
      %r2 = arith.addi %r, %v2 : i64
      scf.yield %t2, %r2 : i64, i64
    }
    %v10 = arith.muli %b, %h : i64
    %v11 = arith.muli %v10, %s : i64
    %v12 = arith.muli %v11, %dk : i64
    %v13 = arith.muli %v11, %dv : i64
    %v14 = arith.muli %c, %c : i64
    %v15 = arith.muli %c, %dk : i64
    %v16 = arith.muli %c, %dv : i64
    %v17 = arith.muli %dk, %dv : i64
    %v18 = arith.muli %v9, %v14 : i64
    %v19 = arith.muli %v9, %v15 : i64
    %v20 = arith.muli %v9, %v16 : i64
    %v21 = arith.addi %v9, %v2 : i64
    %v22 = arith.muli %v21, %v17 : i64
    %v23 = arith.addi %v13, %v12 : i64
    %v24 = arith.addi %v23, %v12 : i64
    %v25 = arith.addi %v24, %v13 : i64
    %v26 = llvm.alloca %v22 x f32 : (i64) -> !llvm.ptr
    %v27 = llvm.alloca %v18 x f32 : (i64) -> !llvm.ptr
    %v28 = llvm.alloca %v19 x f32 : (i64) -> !llvm.ptr
    %v29 = llvm.alloca %v20 x f32 : (i64) -> !llvm.ptr
    %v30 = llvm.alloca %v18 x f32 : (i64) -> !llvm.ptr
    %v31 = llvm.alloca %v17 x f32 : (i64) -> !llvm.ptr
    %v32 = llvm.alloca %v14 x f32 : (i64) -> !llvm.ptr
    %v33 = llvm.alloca %v14 x f32 : (i64) -> !llvm.ptr
    %v34 = llvm.alloca %v14 x f32 : (i64) -> !llvm.ptr
    %v35 = llvm.alloca %v14 x f32 : (i64) -> !llvm.ptr
    %v36 = llvm.alloca %v15 x f32 : (i64) -> !llvm.ptr
    %v37 = llvm.alloca %v15 x f32 : (i64) -> !llvm.ptr
    %v38 = llvm.alloca %v16 x f32 : (i64) -> !llvm.ptr
    %v39 = llvm.alloca %v16 x f32 : (i64) -> !llvm.ptr
    %v40 = llvm.alloca %c x f32 : (i64) -> !llvm.ptr
    %v41 = llvm.alloca %v15 x f32 : (i64) -> !llvm.ptr
    %v42 = llvm.alloca %v16 x f32 : (i64) -> !llvm.ptr
    %v43 = llvm.alloca %v16 x f32 : (i64) -> !llvm.ptr
    %v44 = llvm.alloca %v16 x f32 : (i64) -> !llvm.ptr
    %v45 = llvm.alloca %v14 x f32 : (i64) -> !llvm.ptr
    %v46 = llvm.alloca %v16 x f32 : (i64) -> !llvm.ptr
    %v47 = llvm.alloca %v15 x f32 : (i64) -> !llvm.ptr
    %v48 = llvm.alloca %v15 x f32 : (i64) -> !llvm.ptr
    %v49 = llvm.alloca %v16 x f32 : (i64) -> !llvm.ptr
    %v50 = llvm.alloca %v15 x f32 : (i64) -> !llvm.ptr
    %v51 = llvm.alloca %v16 x f32 : (i64) -> !llvm.ptr
    %v52 = llvm.alloca %v14 x f32 : (i64) -> !llvm.ptr
    %v53 = llvm.alloca %v16 x f32 : (i64) -> !llvm.ptr
    %v54 = llvm.alloca %v14 x f32 : (i64) -> !llvm.ptr
    %v55 = llvm.alloca %v15 x f32 : (i64) -> !llvm.ptr
    %v56 = llvm.alloca %v14 x f32 : (i64) -> !llvm.ptr
    %v57 = llvm.alloca %v14 x f32 : (i64) -> !llvm.ptr
    scf.for %v58 = %v1 to %v10 step %v2 : i64 {
      %v59 = arith.muli %v58, %s : i64
      %v60 = arith.muli %v59, %dk : i64
      %v61 = arith.muli %v59, %dv : i64
      scf.for %v62 = %v1 to %v17 step %v2 : i64 {
        %v63 = llvm.getelementptr %v31[%v62] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %v4, %v63 : f32, !llvm.ptr
        scf.yield
      }
      scf.for %v64 = %v1 to %v22 step %v2 : i64 {
        %v65 = llvm.getelementptr %v26[%v64] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %v4, %v65 : f32, !llvm.ptr
        scf.yield
      }
      %v68 = scf.for %v66 = %v1 to %v9 step %v2 iter_args(%v67 = %v26) -> (!llvm.ptr) : i64 {
        %v69 = arith.muli %v66, %c : i64
        %v70 = arith.subi %s, %v69 : i64
        %v71 = arith.minsi %c, %v70 : i64
        scf.for %v72 = %v1 to %v15 step %v2 : i64 {
          %v73 = llvm.getelementptr %v36[%v72] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v4, %v73 : f32, !llvm.ptr
          scf.yield
        }
        scf.for %v74 = %v1 to %v15 step %v2 : i64 {
          %v75 = llvm.getelementptr %v37[%v74] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v4, %v75 : f32, !llvm.ptr
          scf.yield
        }
        scf.for %v76 = %v1 to %v16 step %v2 : i64 {
          %v77 = llvm.getelementptr %v38[%v76] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v4, %v77 : f32, !llvm.ptr
          scf.yield
        }
        scf.for %v78 = %v1 to %v16 step %v2 : i64 {
          %v79 = llvm.getelementptr %v39[%v78] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v4, %v79 : f32, !llvm.ptr
          scf.yield
        }
        scf.for %v80 = %v1 to %c step %v2 : i64 {
          %v81 = llvm.getelementptr %v40[%v80] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v4, %v81 : f32, !llvm.ptr
          scf.yield
        }
        scf.for %v82 = %v1 to %v71 step %v2 : i64 {
          scf.for %v83 = %v1 to %dk step %v2 : i64 {
            %v84 = arith.muli %v82, %dk : i64
            %v85 = arith.muli %v69, %dk : i64
            %v86 = arith.addi %v85, %v84 : i64
            %v87 = arith.addi %v60, %v86 : i64
            %v88 = arith.addi %v87, %v83 : i64
            %v89 = llvm.getelementptr %q[%v88] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v90 = llvm.load %v89 : !llvm.ptr -> f32
            %v91 = arith.muli %v82, %dk : i64
            %v92 = arith.addi %v91, %v83 : i64
            %v93 = llvm.getelementptr %v36[%v92] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v90, %v93 : f32, !llvm.ptr
            %v94 = llvm.getelementptr %k[%v88] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v95 = llvm.load %v94 : !llvm.ptr -> f32
            %v96 = arith.muli %v82, %dk : i64
            %v97 = arith.addi %v96, %v83 : i64
            %v98 = llvm.getelementptr %v37[%v97] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v95, %v98 : f32, !llvm.ptr
            scf.yield
          }
          scf.for %v99 = %v1 to %dv step %v2 : i64 {
            %v100 = arith.muli %v82, %dv : i64
            %v101 = arith.muli %v69, %dv : i64
            %v102 = arith.addi %v101, %v100 : i64
            %v103 = arith.addi %v61, %v102 : i64
            %v104 = arith.addi %v103, %v99 : i64
            %v105 = llvm.getelementptr %v[%v104] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v106 = llvm.load %v105 : !llvm.ptr -> f32
            %v107 = arith.muli %v82, %dv : i64
            %v108 = arith.addi %v107, %v99 : i64
            %v109 = llvm.getelementptr %v38[%v108] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v106, %v109 : f32, !llvm.ptr
            %v110 = llvm.getelementptr %do[%v104] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v111 = llvm.load %v110 : !llvm.ptr -> f32
            %v112 = arith.muli %v82, %dv : i64
            %v113 = arith.addi %v112, %v99 : i64
            %v114 = llvm.getelementptr %v39[%v113] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v111, %v114 : f32, !llvm.ptr
            scf.yield
          }
          %v115 = arith.addi %v59, %v69 : i64
          %v116 = arith.addi %v115, %v82 : i64
          %v117 = llvm.getelementptr %beta[%v116] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v118 = llvm.load %v117 : !llvm.ptr -> f32
          %v119 = llvm.getelementptr %v40[%v82] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v118, %v119 : f32, !llvm.ptr
          scf.yield
        }
        scf.for %v120 = %v1 to %c step %v2 : i64 {
          scf.for %v121 = %v1 to %c step %v2 : i64 {
            %v124 = scf.for %v122 = %v1 to %dk step %v2 iter_args(%v123 = %v4) -> (f32) : i64 {
              %v125 = arith.muli %v120, %dk : i64
              %v126 = arith.addi %v125, %v122 : i64
              %v127 = arith.muli %v121, %dk : i64
              %v128 = arith.addi %v127, %v122 : i64
              %v129 = llvm.getelementptr %v37[%v126] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v130 = llvm.load %v129 : !llvm.ptr -> f32
              %v131 = llvm.getelementptr %v37[%v128] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v132 = llvm.load %v131 : !llvm.ptr -> f32
              %v133 = arith.mulf %v130, %v132 : f32
              %v134 = arith.addf %v123, %v133 : f32
              scf.yield %v134 : f32
            }
            %v135 = arith.muli %v120, %c : i64
            %v136 = arith.addi %v135, %v121 : i64
            %v137 = llvm.getelementptr %v32[%v136] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v124, %v137 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        %v138 = arith.muli %v66, %v14 : i64
        %v139 = llvm.getelementptr %v27[%v138] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        scf.for %v140 = %v1 to %c step %v2 : i64 {
          scf.for %v141 = %v1 to %c step %v2 : i64 {
            %v142 = arith.muli %v140, %c : i64
            %v143 = arith.addi %v142, %v141 : i64
            %v144 = llvm.getelementptr %v40[%v140] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v145 = llvm.load %v144 : !llvm.ptr -> f32
            %v146 = arith.subf %v4, %v145 : f32
            %v147 = llvm.getelementptr %v32[%v143] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v148 = llvm.load %v147 : !llvm.ptr -> f32
            %v149 = arith.mulf %v146, %v148 : f32
            %v150 = arith.cmpi sgt, %v140, %v141 : i64
            %v151 = arith.select %v150, %v149, %v4 : f32
            %v152 = llvm.getelementptr %v33[%v143] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v151, %v152 : f32, !llvm.ptr
            %v153 = arith.cmpi eq, %v140, %v141 : i64
            %v154 = arith.select %v153, %v5, %v4 : f32
            %v155 = llvm.getelementptr %v139[%v143] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v154, %v155 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v156 = %v1 to %v14 step %v2 : i64 {
          %v157 = llvm.getelementptr %v33[%v156] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v158 = llvm.load %v157 : !llvm.ptr -> f32
          %v159 = llvm.getelementptr %v34[%v156] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v158, %v159 : f32, !llvm.ptr
          scf.yield
        }
        scf.for %v160 = %v1 to %rw#1 step %v2 : i64 {
          scf.for %v161 = %v1 to %c step %v2 : i64 {
            scf.for %v162 = %v1 to %c step %v2 : i64 {
              %v165 = scf.for %v163 = %v1 to %c step %v2 iter_args(%v164 = %v4) -> (f32) : i64 {
                %v166 = arith.muli %v161, %c : i64
                %v167 = arith.addi %v166, %v163 : i64
                %v168 = arith.muli %v163, %c : i64
                %v169 = arith.addi %v168, %v162 : i64
                %v170 = llvm.getelementptr %v34[%v167] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v171 = llvm.load %v170 : !llvm.ptr -> f32
                %v172 = llvm.getelementptr %v139[%v169] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v173 = llvm.load %v172 : !llvm.ptr -> f32
                %v174 = arith.mulf %v171, %v173 : f32
                %v175 = arith.addf %v164, %v174 : f32
                scf.yield %v175 : f32
              }
              %v176 = arith.muli %v161, %c : i64
              %v177 = arith.addi %v176, %v162 : i64
              %v178 = llvm.getelementptr %v35[%v177] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v165, %v178 : f32, !llvm.ptr
              scf.yield
            }
            scf.yield
          }
          scf.for %v179 = %v1 to %v14 step %v2 : i64 {
            %v180 = llvm.getelementptr %v139[%v179] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v181 = llvm.load %v180 : !llvm.ptr -> f32
            %v182 = llvm.getelementptr %v35[%v179] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v183 = llvm.load %v182 : !llvm.ptr -> f32
            %v184 = arith.addf %v181, %v183 : f32
            llvm.store %v184, %v180 : f32, !llvm.ptr
            scf.yield
          }
          scf.for %v185 = %v1 to %c step %v2 : i64 {
            scf.for %v186 = %v1 to %c step %v2 : i64 {
              %v189 = scf.for %v187 = %v1 to %c step %v2 iter_args(%v188 = %v4) -> (f32) : i64 {
                %v190 = arith.muli %v185, %c : i64
                %v191 = arith.addi %v190, %v187 : i64
                %v192 = arith.muli %v187, %c : i64
                %v193 = arith.addi %v192, %v186 : i64
                %v194 = llvm.getelementptr %v34[%v191] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v195 = llvm.load %v194 : !llvm.ptr -> f32
                %v196 = llvm.getelementptr %v34[%v193] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v197 = llvm.load %v196 : !llvm.ptr -> f32
                %v198 = arith.mulf %v195, %v197 : f32
                %v199 = arith.addf %v188, %v198 : f32
                scf.yield %v199 : f32
              }
              %v200 = arith.muli %v185, %c : i64
              %v201 = arith.addi %v200, %v186 : i64
              %v202 = llvm.getelementptr %v35[%v201] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v189, %v202 : f32, !llvm.ptr
              scf.yield
            }
            scf.yield
          }
          scf.for %v203 = %v1 to %v14 step %v2 : i64 {
            %v204 = llvm.getelementptr %v35[%v203] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v205 = llvm.load %v204 : !llvm.ptr -> f32
            %v206 = llvm.getelementptr %v34[%v203] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v205, %v206 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v207 = %v1 to %c step %v2 : i64 {
          %v208 = llvm.getelementptr %v40[%v207] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v209 = llvm.load %v208 : !llvm.ptr -> f32
          scf.for %v210 = %v1 to %dk step %v2 : i64 {
            %v211 = arith.muli %v207, %dk : i64
            %v212 = arith.addi %v211, %v210 : i64
            %v213 = llvm.getelementptr %v37[%v212] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v214 = llvm.load %v213 : !llvm.ptr -> f32
            %v215 = arith.mulf %v209, %v214 : f32
            %v216 = arith.muli %v207, %dk : i64
            %v217 = arith.addi %v216, %v210 : i64
            %v218 = llvm.getelementptr %v41[%v217] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v215, %v218 : f32, !llvm.ptr
            scf.yield
          }
          scf.for %v219 = %v1 to %dv step %v2 : i64 {
            %v220 = arith.muli %v207, %dv : i64
            %v221 = arith.addi %v220, %v219 : i64
            %v222 = llvm.getelementptr %v38[%v221] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v223 = llvm.load %v222 : !llvm.ptr -> f32
            %v224 = arith.mulf %v209, %v223 : f32
            %v225 = arith.muli %v207, %dv : i64
            %v226 = arith.addi %v225, %v219 : i64
            %v227 = llvm.getelementptr %v42[%v226] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v224, %v227 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        %v228 = arith.muli %v66, %v15 : i64
        %v229 = llvm.getelementptr %v28[%v228] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        scf.for %v230 = %v1 to %c step %v2 : i64 {
          scf.for %v231 = %v1 to %dk step %v2 : i64 {
            %v234 = scf.for %v232 = %v1 to %c step %v2 iter_args(%v233 = %v4) -> (f32) : i64 {
              %v235 = arith.muli %v230, %c : i64
              %v236 = arith.addi %v235, %v232 : i64
              %v237 = arith.muli %v232, %dk : i64
              %v238 = arith.addi %v237, %v231 : i64
              %v239 = llvm.getelementptr %v139[%v236] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v240 = llvm.load %v239 : !llvm.ptr -> f32
              %v241 = llvm.getelementptr %v41[%v238] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v242 = llvm.load %v241 : !llvm.ptr -> f32
              %v243 = arith.mulf %v240, %v242 : f32
              %v244 = arith.addf %v233, %v243 : f32
              scf.yield %v244 : f32
            }
            %v245 = arith.muli %v230, %dk : i64
            %v246 = arith.addi %v245, %v231 : i64
            %v247 = llvm.getelementptr %v229[%v246] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v234, %v247 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v248 = %v1 to %c step %v2 : i64 {
          scf.for %v249 = %v1 to %dv step %v2 : i64 {
            %v252 = scf.for %v250 = %v1 to %c step %v2 iter_args(%v251 = %v4) -> (f32) : i64 {
              %v253 = arith.muli %v248, %c : i64
              %v254 = arith.addi %v253, %v250 : i64
              %v255 = arith.muli %v250, %dv : i64
              %v256 = arith.addi %v255, %v249 : i64
              %v257 = llvm.getelementptr %v139[%v254] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v258 = llvm.load %v257 : !llvm.ptr -> f32
              %v259 = llvm.getelementptr %v42[%v256] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v260 = llvm.load %v259 : !llvm.ptr -> f32
              %v261 = arith.mulf %v258, %v260 : f32
              %v262 = arith.addf %v251, %v261 : f32
              scf.yield %v262 : f32
            }
            %v263 = arith.muli %v248, %dv : i64
            %v264 = arith.addi %v263, %v249 : i64
            %v265 = llvm.getelementptr %v43[%v264] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v252, %v265 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        %v266 = arith.muli %v66, %v16 : i64
        %v267 = llvm.getelementptr %v29[%v266] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        scf.for %v268 = %v1 to %c step %v2 : i64 {
          scf.for %v269 = %v1 to %dv step %v2 : i64 {
            %v272 = scf.for %v270 = %v1 to %dk step %v2 iter_args(%v271 = %v4) -> (f32) : i64 {
              %v273 = arith.muli %v268, %dk : i64
              %v274 = arith.addi %v273, %v270 : i64
              %v275 = llvm.getelementptr %v229[%v274] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v276 = llvm.load %v275 : !llvm.ptr -> f32
              %v277 = arith.muli %v270, %dv : i64
              %v278 = arith.addi %v277, %v269 : i64
              %v279 = llvm.getelementptr %v67[%v278] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v280 = llvm.load %v279 : !llvm.ptr -> f32
              %v281 = arith.mulf %v276, %v280 : f32
              %v282 = arith.addf %v271, %v281 : f32
              scf.yield %v282 : f32
            }
            %v283 = arith.muli %v268, %dv : i64
            %v284 = arith.addi %v283, %v269 : i64
            %v285 = llvm.getelementptr %v43[%v284] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v286 = llvm.load %v285 : !llvm.ptr -> f32
            %v287 = arith.subf %v286, %v272 : f32
            %v288 = arith.muli %v268, %dv : i64
            %v289 = arith.addi %v288, %v269 : i64
            %v290 = llvm.getelementptr %v44[%v289] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v287, %v290 : f32, !llvm.ptr
            %v291 = arith.muli %v268, %dv : i64
            %v292 = arith.addi %v291, %v269 : i64
            %v293 = llvm.getelementptr %v267[%v292] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v287, %v293 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        %v294 = arith.muli %v66, %v14 : i64
        %v295 = llvm.getelementptr %v30[%v294] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        scf.for %v296 = %v1 to %c step %v2 : i64 {
          scf.for %v297 = %v1 to %c step %v2 : i64 {
            %v300 = scf.for %v298 = %v1 to %dk step %v2 iter_args(%v299 = %v4) -> (f32) : i64 {
              %v301 = arith.muli %v296, %dk : i64
              %v302 = arith.addi %v301, %v298 : i64
              %v303 = arith.muli %v297, %dk : i64
              %v304 = arith.addi %v303, %v298 : i64
              %v305 = llvm.getelementptr %v36[%v302] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v306 = llvm.load %v305 : !llvm.ptr -> f32
              %v307 = llvm.getelementptr %v37[%v304] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v308 = llvm.load %v307 : !llvm.ptr -> f32
              %v309 = arith.mulf %v306, %v308 : f32
              %v310 = arith.addf %v299, %v309 : f32
              scf.yield %v310 : f32
            }
            %v311 = arith.cmpi sge, %v296, %v297 : i64
            %v312 = arith.select %v311, %v300, %v4 : f32
            %v313 = arith.muli %v296, %c : i64
            %v314 = arith.addi %v313, %v297 : i64
            %v315 = llvm.getelementptr %v45[%v314] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v312, %v315 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v316 = %v1 to %v14 step %v2 : i64 {
          %v317 = llvm.getelementptr %v45[%v316] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v318 = llvm.load %v317 : !llvm.ptr -> f32
          %v319 = llvm.getelementptr %v295[%v316] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v318, %v319 : f32, !llvm.ptr
          scf.yield
        }
        scf.for %v320 = %v1 to %c step %v2 : i64 {
          scf.for %v321 = %v1 to %dv step %v2 : i64 {
            %v324 = scf.for %v322 = %v1 to %dk step %v2 iter_args(%v323 = %v4) -> (f32) : i64 {
              %v325 = arith.muli %v320, %dk : i64
              %v326 = arith.addi %v325, %v322 : i64
              %v327 = llvm.getelementptr %v36[%v326] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v328 = llvm.load %v327 : !llvm.ptr -> f32
              %v329 = arith.muli %v322, %dv : i64
              %v330 = arith.addi %v329, %v321 : i64
              %v331 = llvm.getelementptr %v67[%v330] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v332 = llvm.load %v331 : !llvm.ptr -> f32
              %v333 = arith.mulf %v328, %v332 : f32
              %v334 = arith.addf %v323, %v333 : f32
              scf.yield %v334 : f32
            }
            %v337 = scf.for %v335 = %v1 to %c step %v2 iter_args(%v336 = %v4) -> (f32) : i64 {
              %v338 = arith.muli %v320, %c : i64
              %v339 = arith.addi %v338, %v335 : i64
              %v340 = llvm.getelementptr %v45[%v339] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v341 = llvm.load %v340 : !llvm.ptr -> f32
              %v342 = arith.muli %v335, %dv : i64
              %v343 = arith.addi %v342, %v321 : i64
              %v344 = llvm.getelementptr %v44[%v343] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v345 = llvm.load %v344 : !llvm.ptr -> f32
              %v346 = arith.mulf %v341, %v345 : f32
              %v347 = arith.addf %v336, %v346 : f32
              scf.yield %v347 : f32
            }
            %v348 = arith.addf %v324, %v337 : f32
            %v349 = arith.muli %v320, %dv : i64
            %v350 = arith.muli %v69, %dv : i64
            %v351 = arith.addi %v350, %v349 : i64
            %v352 = arith.addi %v351, %v321 : i64
            %v353 = arith.addi %v1, %v61 : i64
            %v354 = arith.addi %v353, %v352 : i64
            %v355 = llvm.getelementptr %out[%v354] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v348, %v355 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v356 = %v1 to %dk step %v2 : i64 {
          scf.for %v357 = %v1 to %dv step %v2 : i64 {
            %v360 = scf.for %v358 = %v1 to %c step %v2 iter_args(%v359 = %v4) -> (f32) : i64 {
              %v361 = arith.muli %v358, %dk : i64
              %v362 = arith.addi %v361, %v356 : i64
              %v363 = llvm.getelementptr %v37[%v362] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v364 = llvm.load %v363 : !llvm.ptr -> f32
              %v365 = arith.muli %v358, %dv : i64
              %v366 = arith.addi %v365, %v357 : i64
              %v367 = llvm.getelementptr %v44[%v366] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v368 = llvm.load %v367 : !llvm.ptr -> f32
              %v369 = arith.mulf %v364, %v368 : f32
              %v370 = arith.addf %v359, %v369 : f32
              scf.yield %v370 : f32
            }
            %v371 = arith.muli %v356, %dv : i64
            %v372 = arith.addi %v371, %v357 : i64
            %v373 = llvm.getelementptr %v67[%v372] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v374 = llvm.load %v373 : !llvm.ptr -> f32
            %v375 = arith.addf %v374, %v360 : f32
            %v376 = arith.muli %v356, %dv : i64
            %v377 = arith.addi %v376, %v357 : i64
            %v378 = arith.addi %v17, %v377 : i64
            %v379 = llvm.getelementptr %v67[%v378] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v375, %v379 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        %v380 = llvm.getelementptr %v67[%v17] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        scf.yield %v380 : !llvm.ptr
      }
      %v381 = arith.subi %v9, %v2 : i64
      scf.for %v382 = %v1 to %v9 step %v2 : i64 {
        %v383 = arith.subi %v381, %v382 : i64
        %v384 = arith.muli %v383, %c : i64
        %v385 = arith.subi %s, %v384 : i64
        %v386 = arith.minsi %c, %v385 : i64
        scf.for %v387 = %v1 to %v15 step %v2 : i64 {
          %v388 = llvm.getelementptr %v36[%v387] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v4, %v388 : f32, !llvm.ptr
          scf.yield
        }
        scf.for %v389 = %v1 to %v15 step %v2 : i64 {
          %v390 = llvm.getelementptr %v37[%v389] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v4, %v390 : f32, !llvm.ptr
          scf.yield
        }
        scf.for %v391 = %v1 to %v16 step %v2 : i64 {
          %v392 = llvm.getelementptr %v38[%v391] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v4, %v392 : f32, !llvm.ptr
          scf.yield
        }
        scf.for %v393 = %v1 to %v16 step %v2 : i64 {
          %v394 = llvm.getelementptr %v39[%v393] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v4, %v394 : f32, !llvm.ptr
          scf.yield
        }
        scf.for %v395 = %v1 to %c step %v2 : i64 {
          %v396 = llvm.getelementptr %v40[%v395] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v4, %v396 : f32, !llvm.ptr
          scf.yield
        }
        scf.for %v397 = %v1 to %v386 step %v2 : i64 {
          scf.for %v398 = %v1 to %dk step %v2 : i64 {
            %v399 = arith.muli %v397, %dk : i64
            %v400 = arith.muli %v384, %dk : i64
            %v401 = arith.addi %v400, %v399 : i64
            %v402 = arith.addi %v60, %v401 : i64
            %v403 = arith.addi %v402, %v398 : i64
            %v404 = llvm.getelementptr %q[%v403] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v405 = llvm.load %v404 : !llvm.ptr -> f32
            %v406 = arith.muli %v397, %dk : i64
            %v407 = arith.addi %v406, %v398 : i64
            %v408 = llvm.getelementptr %v36[%v407] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v405, %v408 : f32, !llvm.ptr
            %v409 = llvm.getelementptr %k[%v403] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v410 = llvm.load %v409 : !llvm.ptr -> f32
            %v411 = arith.muli %v397, %dk : i64
            %v412 = arith.addi %v411, %v398 : i64
            %v413 = llvm.getelementptr %v37[%v412] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v410, %v413 : f32, !llvm.ptr
            scf.yield
          }
          scf.for %v414 = %v1 to %dv step %v2 : i64 {
            %v415 = arith.muli %v397, %dv : i64
            %v416 = arith.muli %v384, %dv : i64
            %v417 = arith.addi %v416, %v415 : i64
            %v418 = arith.addi %v61, %v417 : i64
            %v419 = arith.addi %v418, %v414 : i64
            %v420 = llvm.getelementptr %v[%v419] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v421 = llvm.load %v420 : !llvm.ptr -> f32
            %v422 = arith.muli %v397, %dv : i64
            %v423 = arith.addi %v422, %v414 : i64
            %v424 = llvm.getelementptr %v38[%v423] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v421, %v424 : f32, !llvm.ptr
            %v425 = llvm.getelementptr %do[%v419] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v426 = llvm.load %v425 : !llvm.ptr -> f32
            %v427 = arith.muli %v397, %dv : i64
            %v428 = arith.addi %v427, %v414 : i64
            %v429 = llvm.getelementptr %v39[%v428] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v426, %v429 : f32, !llvm.ptr
            scf.yield
          }
          %v430 = arith.addi %v59, %v384 : i64
          %v431 = arith.addi %v430, %v397 : i64
          %v432 = llvm.getelementptr %beta[%v431] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v433 = llvm.load %v432 : !llvm.ptr -> f32
          %v434 = llvm.getelementptr %v40[%v397] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v433, %v434 : f32, !llvm.ptr
          scf.yield
        }
        %v435 = arith.muli %v383, %v14 : i64
        %v436 = llvm.getelementptr %v27[%v435] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %v437 = arith.muli %v383, %v15 : i64
        %v438 = llvm.getelementptr %v28[%v437] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %v439 = arith.muli %v383, %v16 : i64
        %v440 = llvm.getelementptr %v29[%v439] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %v441 = arith.muli %v383, %v14 : i64
        %v442 = llvm.getelementptr %v30[%v441] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %v443 = arith.muli %v383, %v17 : i64
        %v444 = llvm.getelementptr %v26[%v443] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        scf.for %v445 = %v1 to %c step %v2 : i64 {
          %v446 = llvm.getelementptr %v40[%v445] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v447 = llvm.load %v446 : !llvm.ptr -> f32
          scf.for %v448 = %v1 to %dk step %v2 : i64 {
            %v449 = arith.muli %v445, %dk : i64
            %v450 = arith.addi %v449, %v448 : i64
            %v451 = llvm.getelementptr %v37[%v450] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v452 = llvm.load %v451 : !llvm.ptr -> f32
            %v453 = arith.mulf %v447, %v452 : f32
            %v454 = arith.muli %v445, %dk : i64
            %v455 = arith.addi %v454, %v448 : i64
            %v456 = llvm.getelementptr %v41[%v455] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v453, %v456 : f32, !llvm.ptr
            scf.yield
          }
          scf.for %v457 = %v1 to %dv step %v2 : i64 {
            %v458 = arith.muli %v445, %dv : i64
            %v459 = arith.addi %v458, %v457 : i64
            %v460 = llvm.getelementptr %v38[%v459] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v461 = llvm.load %v460 : !llvm.ptr -> f32
            %v462 = arith.mulf %v447, %v461 : f32
            %v463 = arith.muli %v445, %dv : i64
            %v464 = arith.addi %v463, %v457 : i64
            %v465 = llvm.getelementptr %v42[%v464] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v462, %v465 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v466 = %v1 to %c step %v2 : i64 {
          scf.for %v467 = %v1 to %dv step %v2 : i64 {
            %v470 = scf.for %v468 = %v1 to %c step %v2 iter_args(%v469 = %v4) -> (f32) : i64 {
              %v471 = arith.muli %v468, %c : i64
              %v472 = arith.addi %v471, %v466 : i64
              %v473 = arith.muli %v468, %dv : i64
              %v474 = arith.addi %v473, %v467 : i64
              %v475 = llvm.getelementptr %v442[%v472] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v476 = llvm.load %v475 : !llvm.ptr -> f32
              %v477 = llvm.getelementptr %v39[%v474] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v478 = llvm.load %v477 : !llvm.ptr -> f32
              %v479 = arith.mulf %v476, %v478 : f32
              %v480 = arith.addf %v469, %v479 : f32
              scf.yield %v480 : f32
            }
            %v481 = arith.muli %v466, %dv : i64
            %v482 = arith.addi %v481, %v467 : i64
            %v483 = llvm.getelementptr %v53[%v482] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v470, %v483 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v484 = %v1 to %c step %v2 : i64 {
          scf.for %v485 = %v1 to %c step %v2 : i64 {
            %v488 = scf.for %v486 = %v1 to %dv step %v2 iter_args(%v487 = %v4) -> (f32) : i64 {
              %v489 = arith.muli %v484, %dv : i64
              %v490 = arith.addi %v489, %v486 : i64
              %v491 = arith.muli %v485, %dv : i64
              %v492 = arith.addi %v491, %v486 : i64
              %v493 = llvm.getelementptr %v39[%v490] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v494 = llvm.load %v493 : !llvm.ptr -> f32
              %v495 = llvm.getelementptr %v440[%v492] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v496 = llvm.load %v495 : !llvm.ptr -> f32
              %v497 = arith.mulf %v494, %v496 : f32
              %v498 = arith.addf %v487, %v497 : f32
              scf.yield %v498 : f32
            }
            %v499 = arith.cmpi sge, %v484, %v485 : i64
            %v500 = arith.select %v499, %v488, %v4 : f32
            %v501 = arith.muli %v484, %c : i64
            %v502 = arith.addi %v501, %v485 : i64
            %v503 = llvm.getelementptr %v54[%v502] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v500, %v503 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v504 = %v1 to %c step %v2 : i64 {
          scf.for %v505 = %v1 to %dk step %v2 : i64 {
            %v508 = scf.for %v506 = %v1 to %dv step %v2 iter_args(%v507 = %v4) -> (f32) : i64 {
              %v509 = arith.muli %v504, %dv : i64
              %v510 = arith.addi %v509, %v506 : i64
              %v511 = llvm.getelementptr %v39[%v510] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v512 = llvm.load %v511 : !llvm.ptr -> f32
              %v513 = arith.muli %v505, %dv : i64
              %v514 = arith.addi %v513, %v506 : i64
              %v515 = llvm.getelementptr %v444[%v514] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v516 = llvm.load %v515 : !llvm.ptr -> f32
              %v517 = arith.mulf %v512, %v516 : f32
              %v518 = arith.addf %v507, %v517 : f32
              scf.yield %v518 : f32
            }
            %v521 = scf.for %v519 = %v1 to %c step %v2 iter_args(%v520 = %v4) -> (f32) : i64 {
              %v522 = arith.muli %v504, %c : i64
              %v523 = arith.addi %v522, %v519 : i64
              %v524 = llvm.getelementptr %v54[%v523] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v525 = llvm.load %v524 : !llvm.ptr -> f32
              %v526 = arith.muli %v519, %dk : i64
              %v527 = arith.addi %v526, %v505 : i64
              %v528 = llvm.getelementptr %v37[%v527] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v529 = llvm.load %v528 : !llvm.ptr -> f32
              %v530 = arith.mulf %v525, %v529 : f32
              %v531 = arith.addf %v520, %v530 : f32
              scf.yield %v531 : f32
            }
            %v532 = arith.addf %v508, %v521 : f32
            %v533 = arith.muli %v504, %dk : i64
            %v534 = arith.muli %v384, %dk : i64
            %v535 = arith.addi %v534, %v533 : i64
            %v536 = arith.addi %v535, %v505 : i64
            %v537 = arith.addi %v13, %v60 : i64
            %v538 = arith.addi %v537, %v536 : i64
            %v539 = llvm.getelementptr %out[%v538] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v532, %v539 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v540 = %v1 to %c step %v2 : i64 {
          scf.for %v541 = %v1 to %dk step %v2 : i64 {
            %v544 = scf.for %v542 = %v1 to %c step %v2 iter_args(%v543 = %v4) -> (f32) : i64 {
              %v545 = arith.muli %v542, %c : i64
              %v546 = arith.addi %v545, %v540 : i64
              %v547 = arith.muli %v542, %dk : i64
              %v548 = arith.addi %v547, %v541 : i64
              %v549 = llvm.getelementptr %v54[%v546] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v550 = llvm.load %v549 : !llvm.ptr -> f32
              %v551 = llvm.getelementptr %v36[%v548] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v552 = llvm.load %v551 : !llvm.ptr -> f32
              %v553 = arith.mulf %v550, %v552 : f32
              %v554 = arith.addf %v543, %v553 : f32
              scf.yield %v554 : f32
            }
            %v555 = arith.muli %v540, %dk : i64
            %v556 = arith.addi %v555, %v541 : i64
            %v557 = llvm.getelementptr %v55[%v556] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v544, %v557 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v558 = %v1 to %c step %v2 : i64 {
          scf.for %v559 = %v1 to %dv step %v2 : i64 {
            %v562 = scf.for %v560 = %v1 to %dk step %v2 iter_args(%v561 = %v4) -> (f32) : i64 {
              %v563 = arith.muli %v558, %dk : i64
              %v564 = arith.addi %v563, %v560 : i64
              %v565 = arith.muli %v560, %dv : i64
              %v566 = arith.addi %v565, %v559 : i64
              %v567 = llvm.getelementptr %v37[%v564] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v568 = llvm.load %v567 : !llvm.ptr -> f32
              %v569 = llvm.getelementptr %v31[%v566] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v570 = llvm.load %v569 : !llvm.ptr -> f32
              %v571 = arith.mulf %v568, %v570 : f32
              %v572 = arith.addf %v561, %v571 : f32
              scf.yield %v572 : f32
            }
            %v573 = arith.muli %v558, %dv : i64
            %v574 = arith.addi %v573, %v559 : i64
            %v575 = llvm.getelementptr %v46[%v574] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v562, %v575 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v576 = %v1 to %c step %v2 : i64 {
          scf.for %v577 = %v1 to %dk step %v2 : i64 {
            %v580 = scf.for %v578 = %v1 to %dv step %v2 iter_args(%v579 = %v4) -> (f32) : i64 {
              %v581 = arith.muli %v576, %dv : i64
              %v582 = arith.addi %v581, %v578 : i64
              %v583 = arith.muli %v577, %dv : i64
              %v584 = arith.addi %v583, %v578 : i64
              %v585 = llvm.getelementptr %v440[%v582] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v586 = llvm.load %v585 : !llvm.ptr -> f32
              %v587 = llvm.getelementptr %v31[%v584] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v588 = llvm.load %v587 : !llvm.ptr -> f32
              %v589 = arith.mulf %v586, %v588 : f32
              %v590 = arith.addf %v579, %v589 : f32
              scf.yield %v590 : f32
            }
            %v591 = arith.muli %v576, %dk : i64
            %v592 = arith.addi %v591, %v577 : i64
            %v593 = llvm.getelementptr %v47[%v592] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v580, %v593 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v594 = %v1 to %v16 step %v2 : i64 {
          %v595 = llvm.getelementptr %v53[%v594] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v596 = llvm.load %v595 : !llvm.ptr -> f32
          %v597 = llvm.getelementptr %v46[%v594] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v598 = llvm.load %v597 : !llvm.ptr -> f32
          %v599 = arith.addf %v596, %v598 : f32
          %v600 = llvm.getelementptr %v49[%v594] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v599, %v600 : f32, !llvm.ptr
          scf.yield
        }
        scf.for %v601 = %v1 to %c step %v2 : i64 {
          scf.for %v602 = %v1 to %dk step %v2 : i64 {
            %v605 = scf.for %v603 = %v1 to %dv step %v2 iter_args(%v604 = %v4) -> (f32) : i64 {
              %v606 = arith.muli %v601, %dv : i64
              %v607 = arith.addi %v606, %v603 : i64
              %v608 = arith.muli %v602, %dv : i64
              %v609 = arith.addi %v608, %v603 : i64
              %v610 = llvm.getelementptr %v49[%v607] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v611 = llvm.load %v610 : !llvm.ptr -> f32
              %v612 = llvm.getelementptr %v444[%v609] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v613 = llvm.load %v612 : !llvm.ptr -> f32
              %v614 = arith.mulf %v611, %v613 : f32
              %v615 = arith.addf %v604, %v614 : f32
              scf.yield %v615 : f32
            }
            %v616 = arith.subf %v4, %v605 : f32
            %v617 = arith.muli %v601, %dk : i64
            %v618 = arith.addi %v617, %v602 : i64
            %v619 = llvm.getelementptr %v48[%v618] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v616, %v619 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v620 = %v1 to %c step %v2 : i64 {
          scf.for %v621 = %v1 to %dv step %v2 : i64 {
            %v624 = scf.for %v622 = %v1 to %c step %v2 iter_args(%v623 = %v4) -> (f32) : i64 {
              %v625 = arith.muli %v622, %c : i64
              %v626 = arith.addi %v625, %v620 : i64
              %v627 = arith.muli %v622, %dv : i64
              %v628 = arith.addi %v627, %v621 : i64
              %v629 = llvm.getelementptr %v436[%v626] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v630 = llvm.load %v629 : !llvm.ptr -> f32
              %v631 = llvm.getelementptr %v49[%v628] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v632 = llvm.load %v631 : !llvm.ptr -> f32
              %v633 = arith.mulf %v630, %v632 : f32
              %v634 = arith.addf %v623, %v633 : f32
              scf.yield %v634 : f32
            }
            %v635 = arith.muli %v620, %dv : i64
            %v636 = arith.addi %v635, %v621 : i64
            %v637 = llvm.getelementptr %v51[%v636] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v624, %v637 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v638 = %v1 to %c step %v2 : i64 {
          scf.for %v639 = %v1 to %dk step %v2 : i64 {
            %v642 = scf.for %v640 = %v1 to %c step %v2 iter_args(%v641 = %v4) -> (f32) : i64 {
              %v643 = arith.muli %v640, %c : i64
              %v644 = arith.addi %v643, %v638 : i64
              %v645 = arith.muli %v640, %dk : i64
              %v646 = arith.addi %v645, %v639 : i64
              %v647 = llvm.getelementptr %v436[%v644] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v648 = llvm.load %v647 : !llvm.ptr -> f32
              %v649 = llvm.getelementptr %v48[%v646] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v650 = llvm.load %v649 : !llvm.ptr -> f32
              %v651 = arith.mulf %v648, %v650 : f32
              %v652 = arith.addf %v641, %v651 : f32
              scf.yield %v652 : f32
            }
            %v653 = arith.muli %v638, %dk : i64
            %v654 = arith.addi %v653, %v639 : i64
            %v655 = llvm.getelementptr %v50[%v654] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v642, %v655 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v656 = %v1 to %c step %v2 : i64 {
          %v657 = llvm.getelementptr %v40[%v656] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v658 = llvm.load %v657 : !llvm.ptr -> f32
          scf.for %v659 = %v1 to %dv step %v2 : i64 {
            %v660 = arith.muli %v656, %dv : i64
            %v661 = arith.addi %v660, %v659 : i64
            %v662 = llvm.getelementptr %v51[%v661] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v663 = llvm.load %v662 : !llvm.ptr -> f32
            %v664 = arith.mulf %v658, %v663 : f32
            %v665 = arith.muli %v656, %dv : i64
            %v666 = arith.muli %v384, %dv : i64
            %v667 = arith.addi %v666, %v665 : i64
            %v668 = arith.addi %v667, %v659 : i64
            %v669 = arith.addi %v24, %v61 : i64
            %v670 = arith.addi %v669, %v668 : i64
            %v671 = llvm.getelementptr %out[%v670] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v664, %v671 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v672 = %v1 to %c step %v2 : i64 {
          scf.for %v673 = %v1 to %c step %v2 : i64 {
            %v676 = scf.for %v674 = %v1 to %dk step %v2 iter_args(%v675 = %v4) -> (f32) : i64 {
              %v677 = arith.muli %v672, %dk : i64
              %v678 = arith.addi %v677, %v674 : i64
              %v679 = arith.muli %v673, %dk : i64
              %v680 = arith.addi %v679, %v674 : i64
              %v681 = llvm.getelementptr %v48[%v678] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v682 = llvm.load %v681 : !llvm.ptr -> f32
              %v683 = llvm.getelementptr %v41[%v680] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v684 = llvm.load %v683 : !llvm.ptr -> f32
              %v685 = arith.mulf %v682, %v684 : f32
              %v686 = arith.addf %v675, %v685 : f32
              scf.yield %v686 : f32
            }
            %v687 = arith.muli %v672, %c : i64
            %v688 = arith.addi %v687, %v673 : i64
            %v689 = llvm.getelementptr %v56[%v688] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v676, %v689 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v690 = %v1 to %c step %v2 : i64 {
          scf.for %v691 = %v1 to %c step %v2 : i64 {
            %v694 = scf.for %v692 = %v1 to %dv step %v2 iter_args(%v693 = %v4) -> (f32) : i64 {
              %v695 = arith.muli %v690, %dv : i64
              %v696 = arith.addi %v695, %v692 : i64
              %v697 = arith.muli %v691, %dv : i64
              %v698 = arith.addi %v697, %v692 : i64
              %v699 = llvm.getelementptr %v49[%v696] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v700 = llvm.load %v699 : !llvm.ptr -> f32
              %v701 = llvm.getelementptr %v42[%v698] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v702 = llvm.load %v701 : !llvm.ptr -> f32
              %v703 = arith.mulf %v700, %v702 : f32
              %v704 = arith.addf %v693, %v703 : f32
              scf.yield %v704 : f32
            }
            %v705 = arith.muli %v690, %c : i64
            %v706 = arith.addi %v705, %v691 : i64
            %v707 = llvm.getelementptr %v56[%v706] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v708 = llvm.load %v707 : !llvm.ptr -> f32
            %v709 = arith.addf %v708, %v694 : f32
            llvm.store %v709, %v707 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v710 = %v1 to %c step %v2 : i64 {
          scf.for %v711 = %v1 to %c step %v2 : i64 {
            %v714 = scf.for %v712 = %v1 to %c step %v2 iter_args(%v713 = %v4) -> (f32) : i64 {
              %v715 = arith.muli %v712, %c : i64
              %v716 = arith.addi %v715, %v710 : i64
              %v717 = arith.muli %v712, %c : i64
              %v718 = arith.addi %v717, %v711 : i64
              %v719 = llvm.getelementptr %v436[%v716] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v720 = llvm.load %v719 : !llvm.ptr -> f32
              %v721 = llvm.getelementptr %v56[%v718] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v722 = llvm.load %v721 : !llvm.ptr -> f32
              %v723 = arith.mulf %v720, %v722 : f32
              %v724 = arith.addf %v713, %v723 : f32
              scf.yield %v724 : f32
            }
            %v725 = arith.muli %v710, %c : i64
            %v726 = arith.addi %v725, %v711 : i64
            %v727 = llvm.getelementptr %v57[%v726] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v714, %v727 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v728 = %v1 to %c step %v2 : i64 {
          scf.for %v729 = %v1 to %c step %v2 : i64 {
            %v732 = scf.for %v730 = %v1 to %c step %v2 iter_args(%v731 = %v4) -> (f32) : i64 {
              %v733 = arith.muli %v728, %c : i64
              %v734 = arith.addi %v733, %v730 : i64
              %v735 = arith.muli %v729, %c : i64
              %v736 = arith.addi %v735, %v730 : i64
              %v737 = llvm.getelementptr %v57[%v734] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v738 = llvm.load %v737 : !llvm.ptr -> f32
              %v739 = llvm.getelementptr %v436[%v736] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v740 = llvm.load %v739 : !llvm.ptr -> f32
              %v741 = arith.mulf %v738, %v740 : f32
              %v742 = arith.addf %v731, %v741 : f32
              scf.yield %v742 : f32
            }
            %v743 = arith.subf %v4, %v732 : f32
            %v744 = arith.cmpi sgt, %v728, %v729 : i64
            %v745 = arith.select %v744, %v743, %v4 : f32
            %v746 = arith.muli %v728, %c : i64
            %v747 = arith.addi %v746, %v729 : i64
            %v748 = llvm.getelementptr %v52[%v747] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v745, %v748 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v749 = %v1 to %c step %v2 : i64 {
          %v750 = llvm.getelementptr %v40[%v749] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v751 = llvm.load %v750 : !llvm.ptr -> f32
          scf.for %v752 = %v1 to %dk step %v2 : i64 {
            %v755 = scf.for %v753 = %v1 to %c step %v2 iter_args(%v754 = %v4) -> (f32) : i64 {
              %v756 = arith.muli %v749, %c : i64
              %v757 = arith.addi %v756, %v753 : i64
              %v758 = llvm.getelementptr %v52[%v757] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v759 = llvm.load %v758 : !llvm.ptr -> f32
              %v760 = arith.muli %v753, %dk : i64
              %v761 = arith.addi %v760, %v752 : i64
              %v762 = llvm.getelementptr %v37[%v761] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v763 = llvm.load %v762 : !llvm.ptr -> f32
              %v764 = arith.mulf %v759, %v763 : f32
              %v765 = arith.addf %v754, %v764 : f32
              scf.yield %v765 : f32
            }
            %v768 = scf.for %v766 = %v1 to %c step %v2 iter_args(%v767 = %v4) -> (f32) : i64 {
              %v769 = arith.muli %v766, %c : i64
              %v770 = arith.addi %v769, %v749 : i64
              %v771 = llvm.getelementptr %v52[%v770] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v772 = llvm.load %v771 : !llvm.ptr -> f32
              %v773 = arith.muli %v766, %dk : i64
              %v774 = arith.addi %v773, %v752 : i64
              %v775 = llvm.getelementptr %v41[%v774] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v776 = llvm.load %v775 : !llvm.ptr -> f32
              %v777 = arith.mulf %v772, %v776 : f32
              %v778 = arith.addf %v767, %v777 : f32
              scf.yield %v778 : f32
            }
            %v779 = arith.muli %v749, %dk : i64
            %v780 = arith.addi %v779, %v752 : i64
            %v781 = llvm.getelementptr %v55[%v780] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v782 = llvm.load %v781 : !llvm.ptr -> f32
            %v783 = arith.muli %v749, %dk : i64
            %v784 = arith.addi %v783, %v752 : i64
            %v785 = llvm.getelementptr %v47[%v784] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v786 = llvm.load %v785 : !llvm.ptr -> f32
            %v787 = arith.addf %v782, %v786 : f32
            %v788 = arith.muli %v749, %dk : i64
            %v789 = arith.addi %v788, %v752 : i64
            %v790 = llvm.getelementptr %v50[%v789] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v791 = llvm.load %v790 : !llvm.ptr -> f32
            %v792 = arith.mulf %v751, %v791 : f32
            %v793 = arith.addf %v787, %v792 : f32
            %v794 = arith.mulf %v751, %v755 : f32
            %v795 = arith.addf %v793, %v794 : f32
            %v796 = arith.addf %v795, %v768 : f32
            %v797 = arith.muli %v749, %dk : i64
            %v798 = arith.muli %v384, %dk : i64
            %v799 = arith.addi %v798, %v797 : i64
            %v800 = arith.addi %v799, %v752 : i64
            %v801 = arith.addi %v23, %v60 : i64
            %v802 = arith.addi %v801, %v800 : i64
            %v803 = llvm.getelementptr %out[%v802] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v796, %v803 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v804 = %v1 to %c step %v2 : i64 {
          %v807 = scf.for %v805 = %v1 to %dk step %v2 iter_args(%v806 = %v4) -> (f32) : i64 {
            %v808 = arith.muli %v804, %dk : i64
            %v809 = arith.addi %v808, %v805 : i64
            %v810 = llvm.getelementptr %v50[%v809] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v811 = llvm.load %v810 : !llvm.ptr -> f32
            %v812 = arith.muli %v804, %dk : i64
            %v813 = arith.addi %v812, %v805 : i64
            %v814 = llvm.getelementptr %v37[%v813] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v815 = llvm.load %v814 : !llvm.ptr -> f32
            %v816 = arith.mulf %v811, %v815 : f32
            %v817 = arith.addf %v806, %v816 : f32
            scf.yield %v817 : f32
          }
          %v820 = scf.for %v818 = %v1 to %dv step %v2 iter_args(%v819 = %v4) -> (f32) : i64 {
            %v821 = arith.muli %v804, %dv : i64
            %v822 = arith.addi %v821, %v818 : i64
            %v823 = llvm.getelementptr %v51[%v822] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v824 = llvm.load %v823 : !llvm.ptr -> f32
            %v825 = arith.muli %v804, %dv : i64
            %v826 = arith.addi %v825, %v818 : i64
            %v827 = llvm.getelementptr %v38[%v826] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v828 = llvm.load %v827 : !llvm.ptr -> f32
            %v829 = arith.mulf %v824, %v828 : f32
            %v830 = arith.addf %v819, %v829 : f32
            scf.yield %v830 : f32
          }
          %v831 = arith.addf %v807, %v820 : f32
          %v834 = scf.for %v832 = %v1 to %c step %v2 iter_args(%v833 = %v831) -> (f32) : i64 {
            %v837 = scf.for %v835 = %v1 to %dk step %v2 iter_args(%v836 = %v4) -> (f32) : i64 {
              %v838 = arith.muli %v804, %dk : i64
              %v839 = arith.addi %v838, %v835 : i64
              %v840 = llvm.getelementptr %v37[%v839] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v841 = llvm.load %v840 : !llvm.ptr -> f32
              %v842 = arith.muli %v832, %dk : i64
              %v843 = arith.addi %v842, %v835 : i64
              %v844 = llvm.getelementptr %v37[%v843] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v845 = llvm.load %v844 : !llvm.ptr -> f32
              %v846 = arith.mulf %v841, %v845 : f32
              %v847 = arith.addf %v836, %v846 : f32
              scf.yield %v847 : f32
            }
            %v848 = arith.muli %v804, %c : i64
            %v849 = arith.addi %v848, %v832 : i64
            %v850 = llvm.getelementptr %v52[%v849] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v851 = llvm.load %v850 : !llvm.ptr -> f32
            %v852 = arith.mulf %v851, %v837 : f32
            %v853 = arith.addf %v833, %v852 : f32
            scf.yield %v853 : f32
          }
          %v854 = arith.addi %v25, %v59 : i64
          %v855 = arith.addi %v854, %v384 : i64
          %v856 = arith.addi %v855, %v804 : i64
          %v857 = llvm.getelementptr %out[%v856] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v834, %v857 : f32, !llvm.ptr
          scf.yield
        }
        scf.for %v858 = %v1 to %dk step %v2 : i64 {
          scf.for %v859 = %v1 to %dv step %v2 : i64 {
            %v862 = scf.for %v860 = %v1 to %c step %v2 iter_args(%v861 = %v4) -> (f32) : i64 {
              %v863 = arith.muli %v860, %dk : i64
              %v864 = arith.addi %v863, %v858 : i64
              %v865 = llvm.getelementptr %v36[%v864] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v866 = llvm.load %v865 : !llvm.ptr -> f32
              %v867 = arith.muli %v860, %dv : i64
              %v868 = arith.addi %v867, %v859 : i64
              %v869 = llvm.getelementptr %v39[%v868] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v870 = llvm.load %v869 : !llvm.ptr -> f32
              %v871 = arith.mulf %v866, %v870 : f32
              %v872 = arith.addf %v861, %v871 : f32
              scf.yield %v872 : f32
            }
            %v875 = scf.for %v873 = %v1 to %c step %v2 iter_args(%v874 = %v4) -> (f32) : i64 {
              %v876 = arith.muli %v873, %dk : i64
              %v877 = arith.addi %v876, %v858 : i64
              %v878 = llvm.getelementptr %v438[%v877] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v879 = llvm.load %v878 : !llvm.ptr -> f32
              %v880 = arith.muli %v873, %dv : i64
              %v881 = arith.addi %v880, %v859 : i64
              %v882 = llvm.getelementptr %v53[%v881] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v883 = llvm.load %v882 : !llvm.ptr -> f32
              %v884 = arith.mulf %v879, %v883 : f32
              %v885 = arith.addf %v874, %v884 : f32
              scf.yield %v885 : f32
            }
            %v888 = scf.for %v886 = %v1 to %c step %v2 iter_args(%v887 = %v4) -> (f32) : i64 {
              %v889 = arith.muli %v886, %dk : i64
              %v890 = arith.addi %v889, %v858 : i64
              %v891 = llvm.getelementptr %v438[%v890] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v892 = llvm.load %v891 : !llvm.ptr -> f32
              %v893 = arith.muli %v886, %dv : i64
              %v894 = arith.addi %v893, %v859 : i64
              %v895 = llvm.getelementptr %v46[%v894] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v896 = llvm.load %v895 : !llvm.ptr -> f32
              %v897 = arith.mulf %v892, %v896 : f32
              %v898 = arith.addf %v887, %v897 : f32
              scf.yield %v898 : f32
            }
            %v899 = arith.muli %v858, %dv : i64
            %v900 = arith.addi %v899, %v859 : i64
            %v901 = llvm.getelementptr %v31[%v900] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v902 = llvm.load %v901 : !llvm.ptr -> f32
            %v903 = arith.subf %v862, %v875 : f32
            %v904 = arith.addf %v903, %v902 : f32
            %v905 = arith.subf %v904, %v888 : f32
            %v906 = arith.muli %v858, %dv : i64
            %v907 = arith.addi %v906, %v859 : i64
            %v908 = llvm.getelementptr %v31[%v907] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v905, %v908 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.yield
      }
      scf.yield
    }
        return %v6 : i32
  }
}
