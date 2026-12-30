// Candidate t1 for TileOps DeltaNetFwdOp on ame_current (scalar FP32, generic shapes).
// vs baseline: P only on the strict lower triangle from k directly (no separate G), Ainv by forward
// substitution Ainv[i][j] = sum_{m=j..i-1} P[i][m] Ainv[m][j] (identical to the golden's Neumann series),
// accumulators carried in scf.for iter_args with pointer increments, and the two state GEMMs (w*h, q*h)
// skipped while the state is zero (chunk 0).
module {
  func.func @ame_deltanet_fwd(%q: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr, %beta: !llvm.ptr, %out: !llvm.ptr, %b: i64, %h: i64, %s: i64, %dk: i64, %dv: i64, %c: i64) -> i32 {
    %v1 = arith.constant 1 : i64
    %v2 = arith.constant 0 : i64
    %v3 = arith.constant 2 : i64
    %v4 = arith.constant 3 : i64
    %v5 = arith.constant 4 : i64
    %v6 = arith.constant 16 : i64
    %v7 = arith.constant 0.0 : f32
    %v8 = arith.constant 1.0 : f32
    %v9 = arith.constant 0 : i32
    %v10 = arith.subi %c, %v1 : i64
    %v11 = arith.addi %s, %v10 : i64
    %v12 = arith.divsi %v11, %c : i64
    %v13 = arith.muli %b, %h : i64
    %v14 = arith.addi %v12, %v1 : i64
    %v15 = arith.muli %c, %dk : i64
    %v16 = arith.muli %c, %dv : i64
    %v17 = arith.muli %c, %c : i64
    %v18 = arith.muli %dk, %dv : i64
    %v19 = arith.muli %v13, %s : i64
    %v20 = arith.muli %v19, %dv : i64
    %v21 = arith.muli %v19, %dk : i64
    %v22 = arith.muli %v19, %c : i64
    %v23 = arith.muli %v13, %v14 : i64
    %v24 = arith.muli %v23, %v18 : i64
    %v25 = arith.addi %v20, %v24 : i64
    %v26 = arith.addi %v25, %v22 : i64
    %v27 = arith.addi %v26, %v22 : i64
    %v28 = arith.addi %v27, %v21 : i64
    %v29 = llvm.alloca %v15 x f32 : (i64) -> !llvm.ptr
    %v30 = llvm.alloca %v16 x f32 : (i64) -> !llvm.ptr
    %v31 = llvm.alloca %v17 x f32 : (i64) -> !llvm.ptr
    %v32 = llvm.alloca %v17 x f32 : (i64) -> !llvm.ptr
    %v33 = llvm.alloca %v15 x f32 : (i64) -> !llvm.ptr
    %v34 = llvm.alloca %v16 x f32 : (i64) -> !llvm.ptr
    %v35 = llvm.alloca %v16 x f32 : (i64) -> !llvm.ptr
    %v36 = llvm.alloca %v18 x f32 : (i64) -> !llvm.ptr
    scf.for %v37 = %v2 to %v13 step %v1 : i64 {
      %v38 = llvm.getelementptr %v36[%v2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %v41 = scf.for %v39 = %v2 to %v18 step %v1 iter_args(%v40 = %v38) -> (!llvm.ptr) : i64 {
        llvm.store %v7, %v40 : f32, !llvm.ptr
        %v42 = arith.muli %v37, %v14 : i64
        %v43 = arith.muli %v42, %v18 : i64
        %v44 = arith.addi %v20, %v43 : i64
        %v45 = arith.addi %v44, %v39 : i64
        %v46 = llvm.getelementptr %out[%v45] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %v7, %v46 : f32, !llvm.ptr
        %v47 = llvm.getelementptr %v40[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        scf.yield %v47 : !llvm.ptr
      }
      %v48 = arith.muli %v37, %s : i64
      scf.for %v49 = %v2 to %v12 step %v1 : i64 {
        %v50 = arith.muli %v49, %c : i64
        %v51 = arith.subi %s, %v50 : i64
        %v52 = arith.minsi %c, %v51 : i64
        %v53 = arith.addi %v48, %v50 : i64
        %v54 = arith.cmpi ne, %v49, %v2 : i64
        %v55 = arith.cmpi slt, %v52, %c : i64
        scf.if %v55 {
          %v56 = arith.muli %v52, %c : i64
          %v57 = llvm.getelementptr %v31[%v56] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v60 = scf.for %v58 = %v52 to %c step %v1 iter_args(%v59 = %v57) -> (!llvm.ptr) : i64 {
            %v63 = scf.for %v61 = %v2 to %c step %v1 iter_args(%v62 = %v59) -> (!llvm.ptr) : i64 {
              llvm.store %v7, %v62 : f32, !llvm.ptr
              %v64 = llvm.getelementptr %v62[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %v64 : !llvm.ptr
            }
            %v65 = llvm.getelementptr %v59[%c] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.yield %v65 : !llvm.ptr
          }
          scf.yield
        }
        %v66 = llvm.getelementptr %v29[%v2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %v67 = llvm.getelementptr %v30[%v2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %v71, %v72 = scf.for %v68 = %v2 to %v52 step %v1 iter_args(%v69 = %v66, %v70 = %v67) -> (!llvm.ptr, !llvm.ptr) : i64 {
          %v73 = arith.addi %v53, %v68 : i64
          %v74 = llvm.getelementptr %beta[%v73] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v75 = llvm.load %v74 : !llvm.ptr -> f32
          %v76 = arith.addi %v53, %v68 : i64
          %v77 = arith.muli %v76, %dk : i64
          %v78 = arith.addi %v53, %v68 : i64
          %v79 = arith.muli %v78, %dv : i64
          %v80 = llvm.getelementptr %k[%v77] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v84, %v85 = scf.for %v81 = %v2 to %dk step %v1 iter_args(%v82 = %v80, %v83 = %v69) -> (!llvm.ptr, !llvm.ptr) : i64 {
            %v86 = llvm.load %v82 : !llvm.ptr -> f32
            %v87 = arith.mulf %v75, %v86 : f32
            llvm.store %v87, %v83 : f32, !llvm.ptr
            %v88 = llvm.getelementptr %v82[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v89 = llvm.getelementptr %v83[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.yield %v88, %v89 : !llvm.ptr, !llvm.ptr
          }
          %v90 = llvm.getelementptr %v[%v79] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v94, %v95 = scf.for %v91 = %v2 to %dv step %v1 iter_args(%v92 = %v90, %v93 = %v70) -> (!llvm.ptr, !llvm.ptr) : i64 {
            %v96 = llvm.load %v92 : !llvm.ptr -> f32
            %v97 = arith.mulf %v75, %v96 : f32
            llvm.store %v97, %v93 : f32, !llvm.ptr
            %v98 = llvm.getelementptr %v92[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v99 = llvm.getelementptr %v93[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.yield %v98, %v99 : !llvm.ptr, !llvm.ptr
          }
          %v100 = llvm.getelementptr %v69[%dk] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v101 = llvm.getelementptr %v70[%dv] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          scf.yield %v100, %v101 : !llvm.ptr, !llvm.ptr
        }
        scf.for %v102 = %v2 to %v52 step %v1 : i64 {
          %v103 = arith.addi %v53, %v102 : i64
          %v104 = llvm.getelementptr %beta[%v103] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v105 = llvm.load %v104 : !llvm.ptr -> f32
          %v106 = arith.addi %v53, %v102 : i64
          %v107 = arith.muli %v106, %dk : i64
          scf.for %v108 = %v2 to %v102 step %v1 : i64 {
            %v109 = arith.addi %v53, %v108 : i64
            %v110 = arith.muli %v109, %dk : i64
            %v111 = llvm.getelementptr %k[%v107] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v112 = llvm.getelementptr %k[%v110] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v117, %v118, %v119 = scf.for %v113 = %v2 to %dk step %v1 iter_args(%v114 = %v111, %v115 = %v112, %v116 = %v7) -> (!llvm.ptr, !llvm.ptr, f32) : i64 {
              %v120 = llvm.load %v114 : !llvm.ptr -> f32
              %v121 = llvm.load %v115 : !llvm.ptr -> f32
              %v122 = arith.mulf %v120, %v121 : f32
              %v123 = arith.addf %v116, %v122 : f32
              %v124 = llvm.getelementptr %v114[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v125 = llvm.getelementptr %v115[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %v124, %v125, %v123 : !llvm.ptr, !llvm.ptr, f32
            }
            %v126 = arith.mulf %v105, %v119 : f32
            %v127 = arith.subf %v7, %v126 : f32
            %v128 = arith.muli %v102, %c : i64
            %v129 = arith.addi %v128, %v108 : i64
            %v130 = llvm.getelementptr %v31[%v129] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v127, %v130 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v131 = %v2 to %c step %v1 : i64 {
          %v132 = llvm.getelementptr %v32[%v131] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v135 = scf.for %v133 = %v2 to %v131 step %v1 iter_args(%v134 = %v132) -> (!llvm.ptr) : i64 {
            llvm.store %v7, %v134 : f32, !llvm.ptr
            %v136 = llvm.getelementptr %v134[%c] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.yield %v136 : !llvm.ptr
          }
          %v137 = arith.muli %v131, %c : i64
          %v138 = arith.addi %v137, %v131 : i64
          %v139 = llvm.getelementptr %v32[%v138] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v8, %v139 : f32, !llvm.ptr
          %v140 = arith.addi %v131, %v1 : i64
          scf.for %v141 = %v140 to %c step %v1 : i64 {
            %v142 = arith.muli %v141, %c : i64
            %v143 = arith.addi %v142, %v131 : i64
            %v144 = llvm.getelementptr %v31[%v143] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v145 = arith.muli %v131, %c : i64
            %v146 = arith.addi %v145, %v131 : i64
            %v147 = llvm.getelementptr %v32[%v146] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v148 = arith.subi %v141, %v131 : i64
            %v153, %v154, %v155 = scf.for %v149 = %v2 to %v148 step %v1 iter_args(%v150 = %v144, %v151 = %v147, %v152 = %v7) -> (!llvm.ptr, !llvm.ptr, f32) : i64 {
              %v156 = llvm.load %v150 : !llvm.ptr -> f32
              %v157 = llvm.load %v151 : !llvm.ptr -> f32
              %v158 = arith.mulf %v156, %v157 : f32
              %v159 = arith.addf %v152, %v158 : f32
              %v160 = llvm.getelementptr %v150[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v161 = llvm.getelementptr %v151[%c] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %v160, %v161, %v159 : !llvm.ptr, !llvm.ptr, f32
            }
            %v162 = arith.muli %v141, %c : i64
            %v163 = arith.addi %v162, %v131 : i64
            %v164 = llvm.getelementptr %v32[%v163] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v155, %v164 : f32, !llvm.ptr
            scf.yield
          }
          scf.yield
        }
        scf.for %v165 = %v2 to %v52 step %v1 : i64 {
          %v166 = arith.addi %v53, %v165 : i64
          %v167 = arith.muli %v166, %c : i64
          %v168 = arith.addi %v25, %v167 : i64
          %v169 = arith.addi %v53, %v165 : i64
          %v170 = arith.muli %v169, %c : i64
          %v171 = arith.addi %v26, %v170 : i64
          %v172 = arith.muli %v165, %c : i64
          %v173 = llvm.getelementptr %v32[%v172] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v174 = llvm.getelementptr %out[%v168] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v175 = llvm.getelementptr %out[%v171] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v180, %v181, %v182 = scf.for %v176 = %v2 to %c step %v1 iter_args(%v177 = %v173, %v178 = %v174, %v179 = %v175) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
            %v183 = llvm.load %v177 : !llvm.ptr -> f32
            llvm.store %v183, %v178 : f32, !llvm.ptr
            llvm.store %v183, %v179 : f32, !llvm.ptr
            %v184 = llvm.getelementptr %v177[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v185 = llvm.getelementptr %v178[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v186 = llvm.getelementptr %v179[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.yield %v184, %v185, %v186 : !llvm.ptr, !llvm.ptr, !llvm.ptr
          }
          scf.yield
        }
        scf.for %v187 = %v2 to %v52 step %v1 : i64 {
          %v188 = arith.addi %v53, %v187 : i64
          %v189 = llvm.getelementptr %v29[%v2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v190 = arith.muli %v187, %dk : i64
          %v191 = llvm.getelementptr %v33[%v190] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v192 = arith.muli %v188, %dk : i64
          %v193 = arith.addi %v27, %v192 : i64
          %v194 = llvm.getelementptr %out[%v193] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v199, %v200, %v201 = scf.for %v195 = %v2 to %dk step %v1 iter_args(%v196 = %v189, %v197 = %v191, %v198 = %v194) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
            %v202 = arith.muli %v187, %c : i64
            %v203 = llvm.getelementptr %v32[%v202] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v204 = arith.addi %v187, %v1 : i64
            %v209, %v210, %v211 = scf.for %v205 = %v2 to %v204 step %v1 iter_args(%v206 = %v203, %v207 = %v196, %v208 = %v7) -> (!llvm.ptr, !llvm.ptr, f32) : i64 {
              %v212 = llvm.load %v206 : !llvm.ptr -> f32
              %v213 = llvm.load %v207 : !llvm.ptr -> f32
              %v214 = arith.mulf %v212, %v213 : f32
              %v215 = arith.addf %v208, %v214 : f32
              %v216 = llvm.getelementptr %v206[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v217 = llvm.getelementptr %v207[%dk] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %v216, %v217, %v215 : !llvm.ptr, !llvm.ptr, f32
            }
            llvm.store %v211, %v197 : f32, !llvm.ptr
            llvm.store %v211, %v198 : f32, !llvm.ptr
            %v218 = llvm.getelementptr %v196[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v219 = llvm.getelementptr %v197[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v220 = llvm.getelementptr %v198[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.yield %v218, %v219, %v220 : !llvm.ptr, !llvm.ptr, !llvm.ptr
          }
          scf.yield
        }
        scf.for %v221 = %v2 to %v52 step %v1 : i64 {
          %v222 = arith.addi %v53, %v221 : i64
          %v223 = llvm.getelementptr %v30[%v2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v224 = arith.muli %v221, %dv : i64
          %v225 = llvm.getelementptr %v34[%v224] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v226 = arith.muli %v222, %dv : i64
          %v227 = arith.addi %v28, %v226 : i64
          %v228 = llvm.getelementptr %out[%v227] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v233, %v234, %v235 = scf.for %v229 = %v2 to %dv step %v1 iter_args(%v230 = %v223, %v231 = %v225, %v232 = %v228) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
            %v236 = arith.muli %v221, %c : i64
            %v237 = llvm.getelementptr %v32[%v236] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v238 = arith.addi %v221, %v1 : i64
            %v243, %v244, %v245 = scf.for %v239 = %v2 to %v238 step %v1 iter_args(%v240 = %v237, %v241 = %v230, %v242 = %v7) -> (!llvm.ptr, !llvm.ptr, f32) : i64 {
              %v246 = llvm.load %v240 : !llvm.ptr -> f32
              %v247 = llvm.load %v241 : !llvm.ptr -> f32
              %v248 = arith.mulf %v246, %v247 : f32
              %v249 = arith.addf %v242, %v248 : f32
              %v250 = llvm.getelementptr %v240[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v251 = llvm.getelementptr %v241[%dv] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %v250, %v251, %v249 : !llvm.ptr, !llvm.ptr, f32
            }
            llvm.store %v245, %v231 : f32, !llvm.ptr
            llvm.store %v245, %v232 : f32, !llvm.ptr
            %v252 = llvm.getelementptr %v230[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v253 = llvm.getelementptr %v231[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v254 = llvm.getelementptr %v232[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.yield %v252, %v253, %v254 : !llvm.ptr, !llvm.ptr, !llvm.ptr
          }
          scf.yield
        }
        scf.if %v54 {
          scf.for %v255 = %v2 to %v52 step %v1 : i64 {
            %v256 = arith.muli %v255, %dv : i64
            %v257 = llvm.getelementptr %v34[%v256] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v258 = arith.muli %v255, %dv : i64
            %v259 = llvm.getelementptr %v35[%v258] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v263, %v264 = scf.for %v260 = %v2 to %dv step %v1 iter_args(%v261 = %v257, %v262 = %v259) -> (!llvm.ptr, !llvm.ptr) : i64 {
              %v265 = llvm.load %v261 : !llvm.ptr -> f32
              %v266 = arith.muli %v255, %dk : i64
              %v267 = llvm.getelementptr %v33[%v266] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v268 = llvm.getelementptr %v36[%v260] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v273, %v274, %v275 = scf.for %v269 = %v2 to %dk step %v1 iter_args(%v270 = %v267, %v271 = %v268, %v272 = %v7) -> (!llvm.ptr, !llvm.ptr, f32) : i64 {
                %v276 = llvm.load %v270 : !llvm.ptr -> f32
                %v277 = llvm.load %v271 : !llvm.ptr -> f32
                %v278 = arith.mulf %v276, %v277 : f32
                %v279 = arith.addf %v272, %v278 : f32
                %v280 = llvm.getelementptr %v270[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v281 = llvm.getelementptr %v271[%dv] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %v280, %v281, %v279 : !llvm.ptr, !llvm.ptr, f32
              }
              %v282 = arith.subf %v265, %v275 : f32
              llvm.store %v282, %v262 : f32, !llvm.ptr
              %v283 = llvm.getelementptr %v261[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v284 = llvm.getelementptr %v262[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %v283, %v284 : !llvm.ptr, !llvm.ptr
            }
            scf.yield
          }
          scf.yield
        } else {
          scf.for %v285 = %v2 to %v52 step %v1 : i64 {
            %v286 = arith.muli %v285, %dv : i64
            %v287 = llvm.getelementptr %v34[%v286] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v288 = arith.muli %v285, %dv : i64
            %v289 = llvm.getelementptr %v35[%v288] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v293, %v294 = scf.for %v290 = %v2 to %dv step %v1 iter_args(%v291 = %v287, %v292 = %v289) -> (!llvm.ptr, !llvm.ptr) : i64 {
              %v295 = llvm.load %v291 : !llvm.ptr -> f32
              llvm.store %v295, %v292 : f32, !llvm.ptr
              %v296 = llvm.getelementptr %v291[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v297 = llvm.getelementptr %v292[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %v296, %v297 : !llvm.ptr, !llvm.ptr
            }
            scf.yield
          }
          scf.yield
        }
        scf.for %v298 = %v2 to %v52 step %v1 : i64 {
          %v299 = arith.addi %v53, %v298 : i64
          %v300 = arith.muli %v299, %dk : i64
          %v301 = arith.muli %v299, %dv : i64
          %v302 = llvm.getelementptr %q[%v300] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v303 = llvm.getelementptr %out[%v301] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v307, %v308 = scf.for %v304 = %v2 to %dv step %v1 iter_args(%v305 = %v302, %v306 = %v303) -> (!llvm.ptr, !llvm.ptr) : i64 {
            %v309 = scf.if %v54 -> (f32) {
              %v310 = llvm.getelementptr %q[%v300] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v311 = llvm.getelementptr %v36[%v304] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v316, %v317, %v318 = scf.for %v312 = %v2 to %dk step %v1 iter_args(%v313 = %v310, %v314 = %v311, %v315 = %v7) -> (!llvm.ptr, !llvm.ptr, f32) : i64 {
                %v319 = llvm.load %v313 : !llvm.ptr -> f32
                %v320 = llvm.load %v314 : !llvm.ptr -> f32
                %v321 = arith.mulf %v319, %v320 : f32
                %v322 = arith.addf %v315, %v321 : f32
                %v323 = llvm.getelementptr %v313[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v324 = llvm.getelementptr %v314[%dv] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                scf.yield %v323, %v324, %v322 : !llvm.ptr, !llvm.ptr, f32
              }
              scf.yield %v318 : f32
            } else {
              scf.yield %v7 : f32
            }
            llvm.store %v309, %v306 : f32, !llvm.ptr
            %v325 = llvm.getelementptr %v305[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v326 = llvm.getelementptr %v306[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.yield %v325, %v326 : !llvm.ptr, !llvm.ptr
          }
          %v327 = arith.addi %v298, %v1 : i64
          scf.for %v328 = %v2 to %v327 step %v1 : i64 {
            %v329 = llvm.getelementptr %q[%v300] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v330 = arith.addi %v53, %v328 : i64
            %v331 = arith.muli %v330, %dk : i64
            %v332 = llvm.getelementptr %k[%v331] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v337, %v338, %v339 = scf.for %v333 = %v2 to %dk step %v1 iter_args(%v334 = %v329, %v335 = %v332, %v336 = %v7) -> (!llvm.ptr, !llvm.ptr, f32) : i64 {
              %v340 = llvm.load %v334 : !llvm.ptr -> f32
              %v341 = llvm.load %v335 : !llvm.ptr -> f32
              %v342 = arith.mulf %v340, %v341 : f32
              %v343 = arith.addf %v336, %v342 : f32
              %v344 = llvm.getelementptr %v334[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v345 = llvm.getelementptr %v335[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %v344, %v345, %v343 : !llvm.ptr, !llvm.ptr, f32
            }
            %v346 = llvm.getelementptr %out[%v301] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v347 = arith.muli %v328, %dv : i64
            %v348 = llvm.getelementptr %v35[%v347] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v352, %v353 = scf.for %v349 = %v2 to %dv step %v1 iter_args(%v350 = %v346, %v351 = %v348) -> (!llvm.ptr, !llvm.ptr) : i64 {
              %v354 = llvm.load %v350 : !llvm.ptr -> f32
              %v355 = llvm.load %v351 : !llvm.ptr -> f32
              %v356 = arith.mulf %v339, %v355 : f32
              %v357 = arith.addf %v354, %v356 : f32
              llvm.store %v357, %v350 : f32, !llvm.ptr
              %v358 = llvm.getelementptr %v350[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v359 = llvm.getelementptr %v351[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %v358, %v359 : !llvm.ptr, !llvm.ptr
            }
            scf.yield
          }
          scf.yield
        }
        scf.for %v360 = %v2 to %dk step %v1 : i64 {
          %v361 = arith.muli %v360, %dv : i64
          %v362 = llvm.getelementptr %v36[%v361] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v365 = scf.for %v363 = %v2 to %dv step %v1 iter_args(%v364 = %v362) -> (!llvm.ptr) : i64 {
            %v366 = llvm.load %v364 : !llvm.ptr -> f32
            %v367 = arith.muli %v53, %dk : i64
            %v368 = arith.addi %v367, %v360 : i64
            %v369 = llvm.getelementptr %k[%v368] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v370 = llvm.getelementptr %v35[%v363] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v375, %v376, %v377 = scf.for %v371 = %v2 to %v52 step %v1 iter_args(%v372 = %v369, %v373 = %v370, %v374 = %v366) -> (!llvm.ptr, !llvm.ptr, f32) : i64 {
              %v378 = llvm.load %v372 : !llvm.ptr -> f32
              %v379 = llvm.load %v373 : !llvm.ptr -> f32
              %v380 = arith.mulf %v378, %v379 : f32
              %v381 = arith.addf %v374, %v380 : f32
              %v382 = llvm.getelementptr %v372[%dk] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v383 = llvm.getelementptr %v373[%dv] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              scf.yield %v382, %v383, %v381 : !llvm.ptr, !llvm.ptr, f32
            }
            llvm.store %v377, %v364 : f32, !llvm.ptr
            %v384 = llvm.getelementptr %v364[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.yield %v384 : !llvm.ptr
          }
          scf.yield
        }
        %v385 = llvm.getelementptr %v36[%v2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %v388 = scf.for %v386 = %v2 to %v18 step %v1 iter_args(%v387 = %v385) -> (!llvm.ptr) : i64 {
          %v389 = arith.muli %v37, %v14 : i64
          %v390 = arith.addi %v49, %v1 : i64
          %v391 = arith.addi %v389, %v390 : i64
          %v392 = llvm.load %v387 : !llvm.ptr -> f32
          %v393 = arith.muli %v391, %v18 : i64
          %v394 = arith.addi %v20, %v393 : i64
          %v395 = arith.addi %v394, %v386 : i64
          %v396 = llvm.getelementptr %out[%v395] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v392, %v396 : f32, !llvm.ptr
          %v397 = llvm.getelementptr %v387[%v1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          scf.yield %v397 : !llvm.ptr
        }
        scf.yield
      }
      scf.yield
    }
    return %v9 : i32
  }
}
