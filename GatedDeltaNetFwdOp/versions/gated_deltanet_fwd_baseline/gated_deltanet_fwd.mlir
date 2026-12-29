!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>
!acc = !llvm.target<"riscv.ztt.acc", i32, 4, 4>
module {
  func.func @ame_gated_deltanet_fwd(%q: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr, %g: !llvm.ptr, %beta: !llvm.ptr, %out: !llvm.ptr, %b: i64, %h: i64, %s: i64, %dk: i64, %dv: i64, %c: i64) -> i32 {
      %v0 = arith.constant 0 : i64
      %v1 = arith.constant 1 : i64
      %v2 = arith.constant 0.0 : f32
      %v3 = arith.constant 1.0 : f32
      %v4 = arith.constant 1.4426950408889634 : f32
      %v5 = arith.constant 12582912.0 : f32
      %v6 = arith.constant 0.6931471805599453 : f32
      %v7 = arith.constant 0.0001984126984126984 : f32
      %v8 = arith.constant 0.001388888888888889 : f32
      %v9 = arith.constant 0.008333333333333333 : f32
      %v10 = arith.constant 0.041666666666666664 : f32
      %v11 = arith.constant 0.16666666666666666 : f32
      %v12 = arith.constant 0.5 : f32
      %v13 = arith.constant 127 : i32
      %v14 = arith.constant 23 : i32
      %v15 = arith.constant -126 : i32
      %v16 = arith.constant 0 : i32
      // direct-translation baseline: every product is a triple loop over scratch buffers
      %v17 = arith.addi %s, %c : i64
      %v18 = arith.subi %v17, %v1 : i64
      %v19 = arith.divsi %v18, %c : i64
      %v20 = arith.addi %v19, %v1 : i64
      %v21 = arith.muli %b, %h : i64
      %v22 = arith.muli %dk, %dv : i64
      %v23 = arith.muli %c, %c : i64
      %v24 = arith.muli %c, %dk : i64
      %v25 = arith.muli %c, %dv : i64
      %v26 = arith.muli %v21, %s : i64
      %v27 = arith.muli %v26, %dv : i64
      %v28 = arith.muli %v21, %v20 : i64
      %v29 = arith.muli %v28, %v22 : i64
      %v30 = arith.muli %v21, %s : i64
      %v31 = arith.muli %v30, %c : i64
      %v32 = arith.muli %s, %c : i64
      %v33 = arith.addi %v27, %v29 : i64
      %v34 = arith.addi %v33, %v31 : i64
      %v35 = llvm.alloca %s x f32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
      %v36 = llvm.alloca %v23 x f32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
      %v37 = llvm.alloca %v23 x f32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
      %v38 = llvm.alloca %v23 x f32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
      %v39 = llvm.alloca %v23 x f32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
      %v40 = llvm.alloca %v24 x f32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
      %v41 = llvm.alloca %v25 x f32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
      %v42 = llvm.alloca %v24 x f32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
      %v43 = llvm.alloca %v25 x f32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
      %v44 = llvm.alloca %v25 x f32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
      %v45 = llvm.alloca %v23 x f32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
      %v46 = llvm.alloca %v22 x f32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
      scf.for %bh = %v0 to %v21 step %v1 : i64 {
        %v47 = arith.muli %s, %dk : i64
        %v48 = arith.muli %bh, %v47 : i64
        %v49 = arith.muli %s, %dv : i64
        %v50 = arith.muli %bh, %v49 : i64
        %v51 = arith.muli %bh, %s : i64
        %v52 = arith.muli %s, %dv : i64
        %v53 = arith.muli %bh, %v52 : i64
        %v54 = arith.muli %v20, %v22 : i64
        %v55 = arith.muli %bh, %v54 : i64
        %v56 = arith.addi %v27, %v55 : i64
        %v57 = arith.muli %s, %c : i64
        %v58 = arith.muli %bh, %v57 : i64
        %v59 = arith.addi %v33, %v58 : i64
        %v60 = scf.for %ci = %v0 to %s step %v1 iter_args(%cs = %v2) -> (f32) : i64 {
          %v61 = arith.addi %v51, %ci : i64
          %v62 = llvm.getelementptr %g[%v61] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v63 = llvm.load %v62 : !llvm.ptr -> f32
          %v64 = arith.remsi %ci, %c : i64
          %v65 = arith.cmpi eq, %v64, %v0 : i64
          %v66 = arith.addf %cs, %v63 : f32
          %v67 = arith.select %v65, %v63, %v66 : f32
          %v68 = llvm.getelementptr %v35[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v67, %v68 : f32, !llvm.ptr
        scf.yield %v67 : f32
        }
        scf.for %zi = %v0 to %v22 step %v1 : i64 {
          %v69 = llvm.getelementptr %v46[%zi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v2, %v69 : f32, !llvm.ptr
          %v70 = arith.addi %v56, %zi : i64
          %v71 = llvm.getelementptr %out[%v70] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v2, %v71 : f32, !llvm.ptr
        }
        scf.for %ch = %v0 to %v19 step %v1 : i64 {
          %v72 = arith.muli %ch, %c : i64
          scf.for %gi = %v0 to %c step %v1 : i64 {
            %v73 = arith.addi %v72, %gi : i64
            %v74 = arith.cmpi slt, %v73, %s : i64
            %v75 = arith.muli %v73, %dk : i64
            %v76 = arith.addi %v48, %v75 : i64
            scf.for %gj = %v0 to %c step %v1 : i64 {
              %v77 = arith.addi %v72, %gj : i64
              %v78 = arith.cmpi slt, %v77, %s : i64
              %v79 = arith.muli %v77, %dk : i64
              %v80 = arith.addi %v48, %v79 : i64
              %v81 = scf.for %gk = %v0 to %dk step %v1 iter_args(%ga = %v2) -> (f32) : i64 {
                %v82 = arith.addi %v76, %gk : i64
                %v83 = llvm.getelementptr %k[%v82] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v84 = llvm.load %v83 : !llvm.ptr -> f32
                %v85 = arith.select %v74, %v84, %v2 : f32
                %v86 = arith.addi %v80, %gk : i64
                %v87 = llvm.getelementptr %k[%v86] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v88 = llvm.load %v87 : !llvm.ptr -> f32
                %v89 = arith.select %v78, %v88, %v2 : f32
                %v90 = arith.mulf %v85, %v89 : f32
                %v91 = arith.addf %ga, %v90 : f32
              scf.yield %v91 : f32
              }
              %v92 = arith.muli %gi, %c : i64
              %v93 = arith.addi %v92, %gj : i64
              %v94 = llvm.getelementptr %v36[%v93] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v81, %v94 : f32, !llvm.ptr
            }
          }
          scf.for %pi = %v0 to %c step %v1 : i64 {
            scf.for %pj = %v0 to %c step %v1 : i64 {
              %v95 = arith.addi %v72, %pi : i64
              %v96 = arith.cmpi slt, %v95, %s : i64
              %v97 = arith.addi %v72, %pi : i64
              %v98 = llvm.getelementptr %v35[%v97] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v99 = llvm.load %v98 : !llvm.ptr -> f32
              %v100 = arith.select %v96, %v99, %v2 : f32
              %v101 = arith.addi %v72, %pj : i64
              %v102 = arith.cmpi slt, %v101, %s : i64
              %v103 = arith.addi %v72, %pj : i64
              %v104 = llvm.getelementptr %v35[%v103] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v105 = llvm.load %v104 : !llvm.ptr -> f32
              %v106 = arith.select %v102, %v105, %v2 : f32
              %v107 = arith.addi %v72, %pi : i64
              %v108 = arith.cmpi slt, %v107, %s : i64
              %v109 = arith.addi %v72, %pi : i64
              %v110 = arith.addi %v51, %v109 : i64
              %v111 = llvm.getelementptr %beta[%v110] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v112 = llvm.load %v111 : !llvm.ptr -> f32
              %v113 = arith.select %v108, %v112, %v2 : f32
              %v114 = arith.subf %v100, %v106 : f32
              %v115 = arith.mulf %v114, %v4 : f32
              %v116 = arith.addf %v115, %v5 : f32
              %v117 = arith.subf %v116, %v5 : f32
              %v118 = arith.fptosi %v117 : f32 to i32
              %v119 = arith.sitofp %v118 : i32 to f32
              %v120 = arith.mulf %v119, %v6 : f32
              %v121 = arith.subf %v114, %v120 : f32
              %v122 = arith.mulf %v7, %v121 : f32
              %v123 = arith.addf %v122, %v8 : f32
              %v124 = arith.mulf %v123, %v121 : f32
              %v125 = arith.addf %v124, %v9 : f32
              %v126 = arith.mulf %v125, %v121 : f32
              %v127 = arith.addf %v126, %v10 : f32
              %v128 = arith.mulf %v127, %v121 : f32
              %v129 = arith.addf %v128, %v11 : f32
              %v130 = arith.mulf %v129, %v121 : f32
              %v131 = arith.addf %v130, %v12 : f32
              %v132 = arith.mulf %v131, %v121 : f32
              %v133 = arith.addf %v132, %v3 : f32
              %v134 = arith.mulf %v133, %v121 : f32
              %v135 = arith.addf %v134, %v3 : f32
              %v136 = arith.addi %v118, %v13 : i32
              %v137 = arith.shli %v136, %v14 : i32
              %v138 = arith.bitcast %v137 : i32 to f32
              %v139 = arith.mulf %v135, %v138 : f32
              %v140 = arith.cmpi slt, %v118, %v15 : i32
              %v141 = arith.select %v140, %v2, %v139 : f32
              %v142 = arith.subf %v2, %v113 : f32
              %v143 = arith.mulf %v142, %v141 : f32
              %v144 = arith.muli %pi, %c : i64
              %v145 = arith.addi %v144, %pj : i64
              %v146 = llvm.getelementptr %v36[%v145] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v147 = llvm.load %v146 : !llvm.ptr -> f32
              %v148 = arith.mulf %v143, %v147 : f32
              %v149 = arith.cmpi sgt, %pi, %pj : i64
              %v150 = arith.select %v149, %v148, %v2 : f32
              %v151 = arith.muli %pi, %c : i64
              %v152 = arith.addi %v151, %pj : i64
              %v153 = llvm.getelementptr %v37[%v152] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v150, %v153 : f32, !llvm.ptr
            }
          }
          scf.for %ai = %v0 to %v23 step %v1 : i64 {
            %v154 = arith.divsi %ai, %c : i64
            %v155 = arith.remsi %ai, %c : i64
            %v156 = arith.cmpi eq, %v154, %v155 : i64
            %v157 = arith.select %v156, %v3, %v2 : f32
            %v158 = llvm.getelementptr %v38[%ai] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v157, %v158 : f32, !llvm.ptr
          }
          scf.for %n0ai = %v0 to %c step %v1 : i64 {
            scf.for %n0aj = %v0 to %c step %v1 : i64 {
              %v159 = arith.muli %n0ai, %c : i64
              %v160 = scf.for %n0ak = %v0 to %c step %v1 iter_args(%n0aa = %v2) -> (f32) : i64 {
                %v161 = arith.addi %v159, %n0ak : i64
                %v162 = llvm.getelementptr %v37[%v161] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v163 = llvm.load %v162 : !llvm.ptr -> f32
                %v164 = arith.muli %n0ak, %c : i64
                %v165 = arith.addi %v164, %n0aj : i64
                %v166 = llvm.getelementptr %v38[%v165] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v167 = llvm.load %v166 : !llvm.ptr -> f32
                %v168 = arith.mulf %v163, %v167 : f32
                %v169 = arith.addf %n0aa, %v168 : f32
              scf.yield %v169 : f32
              }
              %v170 = arith.muli %n0ai, %c : i64
              %v171 = arith.addi %v170, %n0aj : i64
              %v172 = llvm.getelementptr %v39[%v171] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v160, %v172 : f32, !llvm.ptr
            }
          }
          scf.for %n0bi = %v0 to %v23 step %v1 : i64 {
            %v173 = llvm.getelementptr %v38[%n0bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v174 = llvm.load %v173 : !llvm.ptr -> f32
            %v175 = llvm.getelementptr %v39[%n0bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v176 = llvm.load %v175 : !llvm.ptr -> f32
            %v177 = arith.addf %v174, %v176 : f32
            %v178 = llvm.getelementptr %v38[%n0bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v177, %v178 : f32, !llvm.ptr
          }
          scf.for %n0ci = %v0 to %c step %v1 : i64 {
            scf.for %n0cj = %v0 to %c step %v1 : i64 {
              %v179 = arith.muli %n0ci, %c : i64
              %v180 = scf.for %n0ck = %v0 to %c step %v1 iter_args(%n0ca = %v2) -> (f32) : i64 {
                %v181 = arith.addi %v179, %n0ck : i64
                %v182 = llvm.getelementptr %v37[%v181] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v183 = llvm.load %v182 : !llvm.ptr -> f32
                %v184 = arith.muli %n0ck, %c : i64
                %v185 = arith.addi %v184, %n0cj : i64
                %v186 = llvm.getelementptr %v37[%v185] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v187 = llvm.load %v186 : !llvm.ptr -> f32
                %v188 = arith.mulf %v183, %v187 : f32
                %v189 = arith.addf %n0ca, %v188 : f32
              scf.yield %v189 : f32
              }
              %v190 = arith.muli %n0ci, %c : i64
              %v191 = arith.addi %v190, %n0cj : i64
              %v192 = llvm.getelementptr %v39[%v191] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v180, %v192 : f32, !llvm.ptr
            }
          }
          scf.for %n0di = %v0 to %v23 step %v1 : i64 {
            %v193 = llvm.getelementptr %v39[%n0di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v194 = llvm.load %v193 : !llvm.ptr -> f32
            %v195 = llvm.getelementptr %v37[%n0di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v194, %v195 : f32, !llvm.ptr
          }
          scf.for %n1ai = %v0 to %c step %v1 : i64 {
            scf.for %n1aj = %v0 to %c step %v1 : i64 {
              %v196 = arith.muli %n1ai, %c : i64
              %v197 = scf.for %n1ak = %v0 to %c step %v1 iter_args(%n1aa = %v2) -> (f32) : i64 {
                %v198 = arith.addi %v196, %n1ak : i64
                %v199 = llvm.getelementptr %v37[%v198] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v200 = llvm.load %v199 : !llvm.ptr -> f32
                %v201 = arith.muli %n1ak, %c : i64
                %v202 = arith.addi %v201, %n1aj : i64
                %v203 = llvm.getelementptr %v38[%v202] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v204 = llvm.load %v203 : !llvm.ptr -> f32
                %v205 = arith.mulf %v200, %v204 : f32
                %v206 = arith.addf %n1aa, %v205 : f32
              scf.yield %v206 : f32
              }
              %v207 = arith.muli %n1ai, %c : i64
              %v208 = arith.addi %v207, %n1aj : i64
              %v209 = llvm.getelementptr %v39[%v208] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v197, %v209 : f32, !llvm.ptr
            }
          }
          scf.for %n1bi = %v0 to %v23 step %v1 : i64 {
            %v210 = llvm.getelementptr %v38[%n1bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v211 = llvm.load %v210 : !llvm.ptr -> f32
            %v212 = llvm.getelementptr %v39[%n1bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v213 = llvm.load %v212 : !llvm.ptr -> f32
            %v214 = arith.addf %v211, %v213 : f32
            %v215 = llvm.getelementptr %v38[%n1bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v214, %v215 : f32, !llvm.ptr
          }
          scf.for %n1ci = %v0 to %c step %v1 : i64 {
            scf.for %n1cj = %v0 to %c step %v1 : i64 {
              %v216 = arith.muli %n1ci, %c : i64
              %v217 = scf.for %n1ck = %v0 to %c step %v1 iter_args(%n1ca = %v2) -> (f32) : i64 {
                %v218 = arith.addi %v216, %n1ck : i64
                %v219 = llvm.getelementptr %v37[%v218] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v220 = llvm.load %v219 : !llvm.ptr -> f32
                %v221 = arith.muli %n1ck, %c : i64
                %v222 = arith.addi %v221, %n1cj : i64
                %v223 = llvm.getelementptr %v37[%v222] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v224 = llvm.load %v223 : !llvm.ptr -> f32
                %v225 = arith.mulf %v220, %v224 : f32
                %v226 = arith.addf %n1ca, %v225 : f32
              scf.yield %v226 : f32
              }
              %v227 = arith.muli %n1ci, %c : i64
              %v228 = arith.addi %v227, %n1cj : i64
              %v229 = llvm.getelementptr %v39[%v228] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v217, %v229 : f32, !llvm.ptr
            }
          }
          scf.for %n1di = %v0 to %v23 step %v1 : i64 {
            %v230 = llvm.getelementptr %v39[%n1di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v231 = llvm.load %v230 : !llvm.ptr -> f32
            %v232 = llvm.getelementptr %v37[%n1di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v231, %v232 : f32, !llvm.ptr
          }
          scf.for %n2ai = %v0 to %c step %v1 : i64 {
            scf.for %n2aj = %v0 to %c step %v1 : i64 {
              %v233 = arith.muli %n2ai, %c : i64
              %v234 = scf.for %n2ak = %v0 to %c step %v1 iter_args(%n2aa = %v2) -> (f32) : i64 {
                %v235 = arith.addi %v233, %n2ak : i64
                %v236 = llvm.getelementptr %v37[%v235] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v237 = llvm.load %v236 : !llvm.ptr -> f32
                %v238 = arith.muli %n2ak, %c : i64
                %v239 = arith.addi %v238, %n2aj : i64
                %v240 = llvm.getelementptr %v38[%v239] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v241 = llvm.load %v240 : !llvm.ptr -> f32
                %v242 = arith.mulf %v237, %v241 : f32
                %v243 = arith.addf %n2aa, %v242 : f32
              scf.yield %v243 : f32
              }
              %v244 = arith.muli %n2ai, %c : i64
              %v245 = arith.addi %v244, %n2aj : i64
              %v246 = llvm.getelementptr %v39[%v245] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v234, %v246 : f32, !llvm.ptr
            }
          }
          scf.for %n2bi = %v0 to %v23 step %v1 : i64 {
            %v247 = llvm.getelementptr %v38[%n2bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v248 = llvm.load %v247 : !llvm.ptr -> f32
            %v249 = llvm.getelementptr %v39[%n2bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v250 = llvm.load %v249 : !llvm.ptr -> f32
            %v251 = arith.addf %v248, %v250 : f32
            %v252 = llvm.getelementptr %v38[%n2bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v251, %v252 : f32, !llvm.ptr
          }
          scf.for %n2ci = %v0 to %c step %v1 : i64 {
            scf.for %n2cj = %v0 to %c step %v1 : i64 {
              %v253 = arith.muli %n2ci, %c : i64
              %v254 = scf.for %n2ck = %v0 to %c step %v1 iter_args(%n2ca = %v2) -> (f32) : i64 {
                %v255 = arith.addi %v253, %n2ck : i64
                %v256 = llvm.getelementptr %v37[%v255] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v257 = llvm.load %v256 : !llvm.ptr -> f32
                %v258 = arith.muli %n2ck, %c : i64
                %v259 = arith.addi %v258, %n2cj : i64
                %v260 = llvm.getelementptr %v37[%v259] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v261 = llvm.load %v260 : !llvm.ptr -> f32
                %v262 = arith.mulf %v257, %v261 : f32
                %v263 = arith.addf %n2ca, %v262 : f32
              scf.yield %v263 : f32
              }
              %v264 = arith.muli %n2ci, %c : i64
              %v265 = arith.addi %v264, %n2cj : i64
              %v266 = llvm.getelementptr %v39[%v265] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v254, %v266 : f32, !llvm.ptr
            }
          }
          scf.for %n2di = %v0 to %v23 step %v1 : i64 {
            %v267 = llvm.getelementptr %v39[%n2di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v268 = llvm.load %v267 : !llvm.ptr -> f32
            %v269 = llvm.getelementptr %v37[%n2di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v268, %v269 : f32, !llvm.ptr
          }
          scf.for %n3ai = %v0 to %c step %v1 : i64 {
            scf.for %n3aj = %v0 to %c step %v1 : i64 {
              %v270 = arith.muli %n3ai, %c : i64
              %v271 = scf.for %n3ak = %v0 to %c step %v1 iter_args(%n3aa = %v2) -> (f32) : i64 {
                %v272 = arith.addi %v270, %n3ak : i64
                %v273 = llvm.getelementptr %v37[%v272] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v274 = llvm.load %v273 : !llvm.ptr -> f32
                %v275 = arith.muli %n3ak, %c : i64
                %v276 = arith.addi %v275, %n3aj : i64
                %v277 = llvm.getelementptr %v38[%v276] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v278 = llvm.load %v277 : !llvm.ptr -> f32
                %v279 = arith.mulf %v274, %v278 : f32
                %v280 = arith.addf %n3aa, %v279 : f32
              scf.yield %v280 : f32
              }
              %v281 = arith.muli %n3ai, %c : i64
              %v282 = arith.addi %v281, %n3aj : i64
              %v283 = llvm.getelementptr %v39[%v282] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v271, %v283 : f32, !llvm.ptr
            }
          }
          scf.for %n3bi = %v0 to %v23 step %v1 : i64 {
            %v284 = llvm.getelementptr %v38[%n3bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v285 = llvm.load %v284 : !llvm.ptr -> f32
            %v286 = llvm.getelementptr %v39[%n3bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v287 = llvm.load %v286 : !llvm.ptr -> f32
            %v288 = arith.addf %v285, %v287 : f32
            %v289 = llvm.getelementptr %v38[%n3bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v288, %v289 : f32, !llvm.ptr
          }
          scf.for %n3ci = %v0 to %c step %v1 : i64 {
            scf.for %n3cj = %v0 to %c step %v1 : i64 {
              %v290 = arith.muli %n3ci, %c : i64
              %v291 = scf.for %n3ck = %v0 to %c step %v1 iter_args(%n3ca = %v2) -> (f32) : i64 {
                %v292 = arith.addi %v290, %n3ck : i64
                %v293 = llvm.getelementptr %v37[%v292] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v294 = llvm.load %v293 : !llvm.ptr -> f32
                %v295 = arith.muli %n3ck, %c : i64
                %v296 = arith.addi %v295, %n3cj : i64
                %v297 = llvm.getelementptr %v37[%v296] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v298 = llvm.load %v297 : !llvm.ptr -> f32
                %v299 = arith.mulf %v294, %v298 : f32
                %v300 = arith.addf %n3ca, %v299 : f32
              scf.yield %v300 : f32
              }
              %v301 = arith.muli %n3ci, %c : i64
              %v302 = arith.addi %v301, %n3cj : i64
              %v303 = llvm.getelementptr %v39[%v302] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v291, %v303 : f32, !llvm.ptr
            }
          }
          scf.for %n3di = %v0 to %v23 step %v1 : i64 {
            %v304 = llvm.getelementptr %v39[%n3di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v305 = llvm.load %v304 : !llvm.ptr -> f32
            %v306 = llvm.getelementptr %v37[%n3di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v305, %v306 : f32, !llvm.ptr
          }
          scf.for %n4ai = %v0 to %c step %v1 : i64 {
            scf.for %n4aj = %v0 to %c step %v1 : i64 {
              %v307 = arith.muli %n4ai, %c : i64
              %v308 = scf.for %n4ak = %v0 to %c step %v1 iter_args(%n4aa = %v2) -> (f32) : i64 {
                %v309 = arith.addi %v307, %n4ak : i64
                %v310 = llvm.getelementptr %v37[%v309] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v311 = llvm.load %v310 : !llvm.ptr -> f32
                %v312 = arith.muli %n4ak, %c : i64
                %v313 = arith.addi %v312, %n4aj : i64
                %v314 = llvm.getelementptr %v38[%v313] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v315 = llvm.load %v314 : !llvm.ptr -> f32
                %v316 = arith.mulf %v311, %v315 : f32
                %v317 = arith.addf %n4aa, %v316 : f32
              scf.yield %v317 : f32
              }
              %v318 = arith.muli %n4ai, %c : i64
              %v319 = arith.addi %v318, %n4aj : i64
              %v320 = llvm.getelementptr %v39[%v319] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v308, %v320 : f32, !llvm.ptr
            }
          }
          scf.for %n4bi = %v0 to %v23 step %v1 : i64 {
            %v321 = llvm.getelementptr %v38[%n4bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v322 = llvm.load %v321 : !llvm.ptr -> f32
            %v323 = llvm.getelementptr %v39[%n4bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v324 = llvm.load %v323 : !llvm.ptr -> f32
            %v325 = arith.addf %v322, %v324 : f32
            %v326 = llvm.getelementptr %v38[%n4bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v325, %v326 : f32, !llvm.ptr
          }
          scf.for %n4ci = %v0 to %c step %v1 : i64 {
            scf.for %n4cj = %v0 to %c step %v1 : i64 {
              %v327 = arith.muli %n4ci, %c : i64
              %v328 = scf.for %n4ck = %v0 to %c step %v1 iter_args(%n4ca = %v2) -> (f32) : i64 {
                %v329 = arith.addi %v327, %n4ck : i64
                %v330 = llvm.getelementptr %v37[%v329] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v331 = llvm.load %v330 : !llvm.ptr -> f32
                %v332 = arith.muli %n4ck, %c : i64
                %v333 = arith.addi %v332, %n4cj : i64
                %v334 = llvm.getelementptr %v37[%v333] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v335 = llvm.load %v334 : !llvm.ptr -> f32
                %v336 = arith.mulf %v331, %v335 : f32
                %v337 = arith.addf %n4ca, %v336 : f32
              scf.yield %v337 : f32
              }
              %v338 = arith.muli %n4ci, %c : i64
              %v339 = arith.addi %v338, %n4cj : i64
              %v340 = llvm.getelementptr %v39[%v339] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v328, %v340 : f32, !llvm.ptr
            }
          }
          scf.for %n4di = %v0 to %v23 step %v1 : i64 {
            %v341 = llvm.getelementptr %v39[%n4di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v342 = llvm.load %v341 : !llvm.ptr -> f32
            %v343 = llvm.getelementptr %v37[%n4di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v342, %v343 : f32, !llvm.ptr
          }
          scf.for %n5ai = %v0 to %c step %v1 : i64 {
            scf.for %n5aj = %v0 to %c step %v1 : i64 {
              %v344 = arith.muli %n5ai, %c : i64
              %v345 = scf.for %n5ak = %v0 to %c step %v1 iter_args(%n5aa = %v2) -> (f32) : i64 {
                %v346 = arith.addi %v344, %n5ak : i64
                %v347 = llvm.getelementptr %v37[%v346] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v348 = llvm.load %v347 : !llvm.ptr -> f32
                %v349 = arith.muli %n5ak, %c : i64
                %v350 = arith.addi %v349, %n5aj : i64
                %v351 = llvm.getelementptr %v38[%v350] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v352 = llvm.load %v351 : !llvm.ptr -> f32
                %v353 = arith.mulf %v348, %v352 : f32
                %v354 = arith.addf %n5aa, %v353 : f32
              scf.yield %v354 : f32
              }
              %v355 = arith.muli %n5ai, %c : i64
              %v356 = arith.addi %v355, %n5aj : i64
              %v357 = llvm.getelementptr %v39[%v356] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v345, %v357 : f32, !llvm.ptr
            }
          }
          scf.for %n5bi = %v0 to %v23 step %v1 : i64 {
            %v358 = llvm.getelementptr %v38[%n5bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v359 = llvm.load %v358 : !llvm.ptr -> f32
            %v360 = llvm.getelementptr %v39[%n5bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v361 = llvm.load %v360 : !llvm.ptr -> f32
            %v362 = arith.addf %v359, %v361 : f32
            %v363 = llvm.getelementptr %v38[%n5bi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v362, %v363 : f32, !llvm.ptr
          }
          scf.for %n5ci = %v0 to %c step %v1 : i64 {
            scf.for %n5cj = %v0 to %c step %v1 : i64 {
              %v364 = arith.muli %n5ci, %c : i64
              %v365 = scf.for %n5ck = %v0 to %c step %v1 iter_args(%n5ca = %v2) -> (f32) : i64 {
                %v366 = arith.addi %v364, %n5ck : i64
                %v367 = llvm.getelementptr %v37[%v366] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v368 = llvm.load %v367 : !llvm.ptr -> f32
                %v369 = arith.muli %n5ck, %c : i64
                %v370 = arith.addi %v369, %n5cj : i64
                %v371 = llvm.getelementptr %v37[%v370] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v372 = llvm.load %v371 : !llvm.ptr -> f32
                %v373 = arith.mulf %v368, %v372 : f32
                %v374 = arith.addf %n5ca, %v373 : f32
              scf.yield %v374 : f32
              }
              %v375 = arith.muli %n5ci, %c : i64
              %v376 = arith.addi %v375, %n5cj : i64
              %v377 = llvm.getelementptr %v39[%v376] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v365, %v377 : f32, !llvm.ptr
            }
          }
          scf.for %n5di = %v0 to %v23 step %v1 : i64 {
            %v378 = llvm.getelementptr %v39[%n5di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v379 = llvm.load %v378 : !llvm.ptr -> f32
            %v380 = llvm.getelementptr %v37[%n5di] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v379, %v380 : f32, !llvm.ptr
          }
          scf.for %bi = %v0 to %c step %v1 : i64 {
            %v381 = arith.addi %v72, %bi : i64
            %v382 = arith.cmpi slt, %v381, %s : i64
            %v383 = arith.addi %v51, %v381 : i64
            %v384 = llvm.getelementptr %beta[%v383] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v385 = llvm.load %v384 : !llvm.ptr -> f32
            %v386 = arith.select %v382, %v385, %v2 : f32
            scf.for %bk = %v0 to %dk step %v1 : i64 {
              %v387 = arith.muli %v381, %dk : i64
              %v388 = arith.addi %v48, %v387 : i64
              %v389 = arith.addi %v388, %bk : i64
              %v390 = llvm.getelementptr %k[%v389] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v391 = llvm.load %v390 : !llvm.ptr -> f32
              %v392 = arith.select %v382, %v391, %v2 : f32
              %v393 = arith.muli %bi, %dk : i64
              %v394 = arith.addi %v393, %bk : i64
              %v395 = arith.mulf %v392, %v386 : f32
              %v396 = llvm.getelementptr %v40[%v394] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v395, %v396 : f32, !llvm.ptr
            }
            scf.for %bv = %v0 to %dv step %v1 : i64 {
              %v397 = arith.muli %v381, %dv : i64
              %v398 = arith.addi %v50, %v397 : i64
              %v399 = arith.addi %v398, %bv : i64
              %v400 = llvm.getelementptr %v[%v399] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v401 = llvm.load %v400 : !llvm.ptr -> f32
              %v402 = arith.select %v382, %v401, %v2 : f32
              %v403 = arith.muli %bi, %dv : i64
              %v404 = arith.addi %v403, %bv : i64
              %v405 = arith.mulf %v402, %v386 : f32
              %v406 = llvm.getelementptr %v41[%v404] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v405, %v406 : f32, !llvm.ptr
            }
          }
          scf.for %wgi = %v0 to %c step %v1 : i64 {
            scf.for %wgj = %v0 to %dk step %v1 : i64 {
              %v407 = arith.muli %wgi, %c : i64
              %v408 = scf.for %wgk = %v0 to %c step %v1 iter_args(%wga = %v2) -> (f32) : i64 {
                %v409 = arith.addi %v407, %wgk : i64
                %v410 = llvm.getelementptr %v38[%v409] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v411 = llvm.load %v410 : !llvm.ptr -> f32
                %v412 = arith.muli %wgk, %dk : i64
                %v413 = arith.addi %v412, %wgj : i64
                %v414 = llvm.getelementptr %v40[%v413] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v415 = llvm.load %v414 : !llvm.ptr -> f32
                %v416 = arith.mulf %v411, %v415 : f32
                %v417 = arith.addf %wga, %v416 : f32
              scf.yield %v417 : f32
              }
              %v418 = arith.muli %wgi, %dk : i64
              %v419 = arith.addi %v418, %wgj : i64
              %v420 = llvm.getelementptr %v42[%v419] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v408, %v420 : f32, !llvm.ptr
            }
          }
          scf.for %ugi = %v0 to %c step %v1 : i64 {
            scf.for %ugj = %v0 to %dv step %v1 : i64 {
              %v421 = arith.muli %ugi, %c : i64
              %v422 = scf.for %ugk = %v0 to %c step %v1 iter_args(%uga = %v2) -> (f32) : i64 {
                %v423 = arith.addi %v421, %ugk : i64
                %v424 = llvm.getelementptr %v38[%v423] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v425 = llvm.load %v424 : !llvm.ptr -> f32
                %v426 = arith.muli %ugk, %dv : i64
                %v427 = arith.addi %v426, %ugj : i64
                %v428 = llvm.getelementptr %v41[%v427] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v429 = llvm.load %v428 : !llvm.ptr -> f32
                %v430 = arith.mulf %v425, %v429 : f32
                %v431 = arith.addf %uga, %v430 : f32
              scf.yield %v431 : f32
              }
              %v432 = arith.muli %ugi, %dv : i64
              %v433 = arith.addi %v432, %ugj : i64
              %v434 = llvm.getelementptr %v43[%v433] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v422, %v434 : f32, !llvm.ptr
            }
          }
          %v435 = arith.subi %c, %v1 : i64
          %v436 = arith.addi %v72, %v435 : i64
          %v437 = arith.cmpi slt, %v436, %s : i64
          %v438 = llvm.getelementptr %v35[%v436] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %v439 = llvm.load %v438 : !llvm.ptr -> f32
          %v440 = arith.select %v437, %v439, %v2 : f32
          scf.for %vi = %v0 to %c step %v1 : i64 {
            %v441 = arith.addi %v72, %vi : i64
            %v442 = arith.cmpi slt, %v441, %s : i64
            %v443 = arith.addi %v72, %vi : i64
            %v444 = llvm.getelementptr %v35[%v443] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v445 = llvm.load %v444 : !llvm.ptr -> f32
            %v446 = arith.select %v442, %v445, %v2 : f32
            %v447 = arith.addf %v446, %v440 : f32
            %v448 = arith.mulf %v447, %v4 : f32
            %v449 = arith.addf %v448, %v5 : f32
            %v450 = arith.subf %v449, %v5 : f32
            %v451 = arith.fptosi %v450 : f32 to i32
            %v452 = arith.sitofp %v451 : i32 to f32
            %v453 = arith.mulf %v452, %v6 : f32
            %v454 = arith.subf %v447, %v453 : f32
            %v455 = arith.mulf %v7, %v454 : f32
            %v456 = arith.addf %v455, %v8 : f32
            %v457 = arith.mulf %v456, %v454 : f32
            %v458 = arith.addf %v457, %v9 : f32
            %v459 = arith.mulf %v458, %v454 : f32
            %v460 = arith.addf %v459, %v10 : f32
            %v461 = arith.mulf %v460, %v454 : f32
            %v462 = arith.addf %v461, %v11 : f32
            %v463 = arith.mulf %v462, %v454 : f32
            %v464 = arith.addf %v463, %v12 : f32
            %v465 = arith.mulf %v464, %v454 : f32
            %v466 = arith.addf %v465, %v3 : f32
            %v467 = arith.mulf %v466, %v454 : f32
            %v468 = arith.addf %v467, %v3 : f32
            %v469 = arith.addi %v451, %v13 : i32
            %v470 = arith.shli %v469, %v14 : i32
            %v471 = arith.bitcast %v470 : i32 to f32
            %v472 = arith.mulf %v468, %v471 : f32
            %v473 = arith.cmpi slt, %v451, %v15 : i32
            %v474 = arith.select %v473, %v2, %v472 : f32
            scf.for %vj = %v0 to %dv step %v1 : i64 {
              %v475 = scf.for %vk = %v0 to %dk step %v1 iter_args(%va = %v2) -> (f32) : i64 {
                %v476 = arith.muli %vi, %dk : i64
                %v477 = arith.addi %v476, %vk : i64
                %v478 = llvm.getelementptr %v42[%v477] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v479 = llvm.load %v478 : !llvm.ptr -> f32
                %v480 = arith.muli %vk, %dv : i64
                %v481 = arith.addi %v480, %vj : i64
                %v482 = llvm.getelementptr %v46[%v481] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v483 = llvm.load %v482 : !llvm.ptr -> f32
                %v484 = arith.mulf %v479, %v483 : f32
                %v485 = arith.addf %va, %v484 : f32
              scf.yield %v485 : f32
              }
              %v486 = arith.muli %vi, %dv : i64
              %v487 = arith.addi %v486, %vj : i64
              %v488 = llvm.getelementptr %v43[%v487] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v489 = llvm.load %v488 : !llvm.ptr -> f32
              %v490 = arith.muli %vi, %dv : i64
              %v491 = arith.addi %v490, %vj : i64
              %v492 = arith.mulf %v475, %v474 : f32
              %v493 = arith.subf %v489, %v492 : f32
              %v494 = llvm.getelementptr %v44[%v491] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v493, %v494 : f32, !llvm.ptr
            }
          }
          scf.for %oi = %v0 to %c step %v1 : i64 {
            %v495 = arith.addi %v72, %oi : i64
            %v496 = arith.cmpi slt, %v495, %s : i64
            %v497 = arith.muli %v495, %dk : i64
            %v498 = arith.addi %v48, %v497 : i64
            %v499 = llvm.getelementptr %v35[%v495] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v500 = llvm.load %v499 : !llvm.ptr -> f32
            %v501 = arith.select %v496, %v500, %v2 : f32
            %v502 = arith.mulf %v501, %v4 : f32
            %v503 = arith.addf %v502, %v5 : f32
            %v504 = arith.subf %v503, %v5 : f32
            %v505 = arith.fptosi %v504 : f32 to i32
            %v506 = arith.sitofp %v505 : i32 to f32
            %v507 = arith.mulf %v506, %v6 : f32
            %v508 = arith.subf %v501, %v507 : f32
            %v509 = arith.mulf %v7, %v508 : f32
            %v510 = arith.addf %v509, %v8 : f32
            %v511 = arith.mulf %v510, %v508 : f32
            %v512 = arith.addf %v511, %v9 : f32
            %v513 = arith.mulf %v512, %v508 : f32
            %v514 = arith.addf %v513, %v10 : f32
            %v515 = arith.mulf %v514, %v508 : f32
            %v516 = arith.addf %v515, %v11 : f32
            %v517 = arith.mulf %v516, %v508 : f32
            %v518 = arith.addf %v517, %v12 : f32
            %v519 = arith.mulf %v518, %v508 : f32
            %v520 = arith.addf %v519, %v3 : f32
            %v521 = arith.mulf %v520, %v508 : f32
            %v522 = arith.addf %v521, %v3 : f32
            %v523 = arith.addi %v505, %v13 : i32
            %v524 = arith.shli %v523, %v14 : i32
            %v525 = arith.bitcast %v524 : i32 to f32
            %v526 = arith.mulf %v522, %v525 : f32
            %v527 = arith.cmpi slt, %v505, %v15 : i32
            %v528 = arith.select %v527, %v2, %v526 : f32
            scf.for %oj = %v0 to %dv step %v1 : i64 {
              %v529 = scf.for %ok = %v0 to %dk step %v1 iter_args(%oa = %v2) -> (f32) : i64 {
                %v530 = arith.addi %v498, %ok : i64
                %v531 = llvm.getelementptr %q[%v530] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v532 = llvm.load %v531 : !llvm.ptr -> f32
                %v533 = arith.select %v496, %v532, %v2 : f32
                %v534 = arith.muli %ok, %dv : i64
                %v535 = arith.addi %v534, %oj : i64
                %v536 = llvm.getelementptr %v46[%v535] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v537 = llvm.load %v536 : !llvm.ptr -> f32
                %v538 = arith.mulf %v533, %v537 : f32
                %v539 = arith.addf %oa, %v538 : f32
              scf.yield %v539 : f32
              }
              %v540 = arith.mulf %v529, %v528 : f32
              %v541 = arith.addi %oi, %v1 : i64
              %v542 = scf.for %om = %v0 to %v541 step %v1 iter_args(%oacc = %v540) -> (f32) : i64 {
                %v543 = arith.addi %v72, %om : i64
                %v544 = arith.cmpi slt, %v543, %s : i64
                %v545 = llvm.getelementptr %v35[%v543] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v546 = llvm.load %v545 : !llvm.ptr -> f32
                %v547 = arith.select %v544, %v546, %v2 : f32
                %v548 = arith.subf %v501, %v547 : f32
                %v549 = arith.mulf %v548, %v4 : f32
                %v550 = arith.addf %v549, %v5 : f32
                %v551 = arith.subf %v550, %v5 : f32
                %v552 = arith.fptosi %v551 : f32 to i32
                %v553 = arith.sitofp %v552 : i32 to f32
                %v554 = arith.mulf %v553, %v6 : f32
                %v555 = arith.subf %v548, %v554 : f32
                %v556 = arith.mulf %v7, %v555 : f32
                %v557 = arith.addf %v556, %v8 : f32
                %v558 = arith.mulf %v557, %v555 : f32
                %v559 = arith.addf %v558, %v9 : f32
                %v560 = arith.mulf %v559, %v555 : f32
                %v561 = arith.addf %v560, %v10 : f32
                %v562 = arith.mulf %v561, %v555 : f32
                %v563 = arith.addf %v562, %v11 : f32
                %v564 = arith.mulf %v563, %v555 : f32
                %v565 = arith.addf %v564, %v12 : f32
                %v566 = arith.mulf %v565, %v555 : f32
                %v567 = arith.addf %v566, %v3 : f32
                %v568 = arith.mulf %v567, %v555 : f32
                %v569 = arith.addf %v568, %v3 : f32
                %v570 = arith.addi %v552, %v13 : i32
                %v571 = arith.shli %v570, %v14 : i32
                %v572 = arith.bitcast %v571 : i32 to f32
                %v573 = arith.mulf %v569, %v572 : f32
                %v574 = arith.cmpi slt, %v552, %v15 : i32
                %v575 = arith.select %v574, %v2, %v573 : f32
                %v576 = scf.for %ok2 = %v0 to %dk step %v1 iter_args(%ob = %v2) -> (f32) : i64 {
                  %v577 = arith.addi %v498, %ok2 : i64
                  %v578 = llvm.getelementptr %q[%v577] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %v579 = llvm.load %v578 : !llvm.ptr -> f32
                  %v580 = arith.select %v496, %v579, %v2 : f32
                  %v581 = arith.cmpi slt, %v543, %s : i64
                  %v582 = arith.muli %v543, %dk : i64
                  %v583 = arith.addi %v582, %ok2 : i64
                  %v584 = arith.addi %v48, %v583 : i64
                  %v585 = llvm.getelementptr %k[%v584] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %v586 = llvm.load %v585 : !llvm.ptr -> f32
                  %v587 = arith.select %v581, %v586, %v2 : f32
                  %v588 = arith.mulf %v580, %v587 : f32
                  %v589 = arith.addf %ob, %v588 : f32
                scf.yield %v589 : f32
                }
                %v590 = arith.muli %om, %dv : i64
                %v591 = arith.addi %v590, %oj : i64
                %v592 = llvm.getelementptr %v44[%v591] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v593 = llvm.load %v592 : !llvm.ptr -> f32
                %v594 = arith.mulf %v576, %v575 : f32
                %v595 = arith.mulf %v594, %v593 : f32
                %v596 = arith.addf %oacc, %v595 : f32
              scf.yield %v596 : f32
              }
              scf.if %v496 {
                %v597 = arith.muli %v495, %dv : i64
                %v598 = arith.addi %v597, %oj : i64
                %v599 = arith.addi %v53, %v598 : i64
                %v600 = llvm.getelementptr %out[%v599] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %v542, %v600 : f32, !llvm.ptr
              }
            }
          }
          %v601 = arith.mulf %v440, %v4 : f32
          %v602 = arith.addf %v601, %v5 : f32
          %v603 = arith.subf %v602, %v5 : f32
          %v604 = arith.fptosi %v603 : f32 to i32
          %v605 = arith.sitofp %v604 : i32 to f32
          %v606 = arith.mulf %v605, %v6 : f32
          %v607 = arith.subf %v440, %v606 : f32
          %v608 = arith.mulf %v7, %v607 : f32
          %v609 = arith.addf %v608, %v8 : f32
          %v610 = arith.mulf %v609, %v607 : f32
          %v611 = arith.addf %v610, %v9 : f32
          %v612 = arith.mulf %v611, %v607 : f32
          %v613 = arith.addf %v612, %v10 : f32
          %v614 = arith.mulf %v613, %v607 : f32
          %v615 = arith.addf %v614, %v11 : f32
          %v616 = arith.mulf %v615, %v607 : f32
          %v617 = arith.addf %v616, %v12 : f32
          %v618 = arith.mulf %v617, %v607 : f32
          %v619 = arith.addf %v618, %v3 : f32
          %v620 = arith.mulf %v619, %v607 : f32
          %v621 = arith.addf %v620, %v3 : f32
          %v622 = arith.addi %v604, %v13 : i32
          %v623 = arith.shli %v622, %v14 : i32
          %v624 = arith.bitcast %v623 : i32 to f32
          %v625 = arith.mulf %v621, %v624 : f32
          %v626 = arith.cmpi slt, %v604, %v15 : i32
          %v627 = arith.select %v626, %v2, %v625 : f32
          scf.for %hk = %v0 to %dk step %v1 : i64 {
            scf.for %hj = %v0 to %dv step %v1 : i64 {
              %v628 = scf.for %hi = %v0 to %c step %v1 iter_args(%ha = %v2) -> (f32) : i64 {
                %v629 = arith.addi %v72, %hi : i64
                %v630 = arith.cmpi slt, %v629, %s : i64
                %v631 = arith.muli %v629, %dk : i64
                %v632 = arith.addi %v48, %v631 : i64
                %v633 = arith.addi %v632, %hk : i64
                %v634 = llvm.getelementptr %k[%v633] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v635 = llvm.load %v634 : !llvm.ptr -> f32
                %v636 = arith.select %v630, %v635, %v2 : f32
                %v637 = arith.cmpi slt, %v629, %s : i64
                %v638 = llvm.getelementptr %v35[%v629] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v639 = llvm.load %v638 : !llvm.ptr -> f32
                %v640 = arith.select %v637, %v639, %v2 : f32
                %v641 = arith.subf %v440, %v640 : f32
                %v642 = arith.mulf %v641, %v4 : f32
                %v643 = arith.addf %v642, %v5 : f32
                %v644 = arith.subf %v643, %v5 : f32
                %v645 = arith.fptosi %v644 : f32 to i32
                %v646 = arith.sitofp %v645 : i32 to f32
                %v647 = arith.mulf %v646, %v6 : f32
                %v648 = arith.subf %v641, %v647 : f32
                %v649 = arith.mulf %v7, %v648 : f32
                %v650 = arith.addf %v649, %v8 : f32
                %v651 = arith.mulf %v650, %v648 : f32
                %v652 = arith.addf %v651, %v9 : f32
                %v653 = arith.mulf %v652, %v648 : f32
                %v654 = arith.addf %v653, %v10 : f32
                %v655 = arith.mulf %v654, %v648 : f32
                %v656 = arith.addf %v655, %v11 : f32
                %v657 = arith.mulf %v656, %v648 : f32
                %v658 = arith.addf %v657, %v12 : f32
                %v659 = arith.mulf %v658, %v648 : f32
                %v660 = arith.addf %v659, %v3 : f32
                %v661 = arith.mulf %v660, %v648 : f32
                %v662 = arith.addf %v661, %v3 : f32
                %v663 = arith.addi %v645, %v13 : i32
                %v664 = arith.shli %v663, %v14 : i32
                %v665 = arith.bitcast %v664 : i32 to f32
                %v666 = arith.mulf %v662, %v665 : f32
                %v667 = arith.cmpi slt, %v645, %v15 : i32
                %v668 = arith.select %v667, %v2, %v666 : f32
                %v669 = arith.muli %hi, %dv : i64
                %v670 = arith.addi %v669, %hj : i64
                %v671 = llvm.getelementptr %v44[%v670] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v672 = llvm.load %v671 : !llvm.ptr -> f32
                %v673 = arith.mulf %v636, %v668 : f32
                %v674 = arith.mulf %v673, %v672 : f32
                %v675 = arith.addf %ha, %v674 : f32
              scf.yield %v675 : f32
              }
              %v676 = arith.muli %hk, %dv : i64
              %v677 = arith.addi %v676, %hj : i64
              %v678 = llvm.getelementptr %v46[%v677] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %v679 = llvm.load %v678 : !llvm.ptr -> f32
              %v680 = arith.mulf %v679, %v627 : f32
              %v681 = arith.addf %v680, %v628 : f32
              %v682 = llvm.getelementptr %v46[%v677] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %v681, %v682 : f32, !llvm.ptr
            }
          }
          scf.for %si = %v0 to %v22 step %v1 : i64 {
            %v683 = arith.addi %ch, %v1 : i64
            %v684 = arith.muli %v683, %v22 : i64
            %v685 = arith.addi %v56, %v684 : i64
            %v686 = arith.addi %v685, %si : i64
            %v687 = llvm.getelementptr %v46[%si] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v688 = llvm.load %v687 : !llvm.ptr -> f32
            %v689 = llvm.getelementptr %out[%v686] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %v688, %v689 : f32, !llvm.ptr
          }
          scf.for %awi = %v0 to %c step %v1 : i64 {
            %v690 = arith.addi %v72, %awi : i64
            %v691 = arith.cmpi slt, %v690, %s : i64
            scf.if %v691 {
              scf.for %awj = %v0 to %c step %v1 : i64 {
                %v692 = arith.muli %awi, %c : i64
                %v693 = arith.addi %v692, %awj : i64
                %v694 = llvm.getelementptr %v38[%v693] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %v695 = llvm.load %v694 : !llvm.ptr -> f32
                %v696 = arith.addi %v72, %awi : i64
                %v697 = arith.muli %v696, %c : i64
                %v698 = arith.addi %v697, %awj : i64
                %v699 = arith.addi %v59, %v698 : i64
                %v700 = llvm.getelementptr %out[%v699] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %v695, %v700 : f32, !llvm.ptr
                %v701 = arith.addi %v699, %v31 : i64
                %v702 = llvm.getelementptr %out[%v701] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %v695, %v702 : f32, !llvm.ptr
              }
            }
          }
        }
      }
      return %v16 : i32  }
}
