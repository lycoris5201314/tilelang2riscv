module {
  func.func @ame_gated_deltanet_bwd(%do: !llvm.ptr, %q: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr, %g: !llvm.ptr, %beta: !llvm.ptr, %s_states: !llvm.ptr, %out: !llvm.ptr, %B: i64, %H: i64, %Slen: i64, %DK: i64, %DV: i64, %C: i64) -> i32 {
    %c1 = arith.constant 0 : i64
    %c2 = arith.constant 1 : i64
    %c3 = arith.constant 0.0 : f32
    %c4 = arith.constant 1.0 : f32
    %c5 = arith.constant -1.0 : f32
    %c6 = arith.constant 1.4426950408889634 : f32
    %c7 = arith.constant 12582912.0 : f32
    %c8 = arith.constant 0.6931471805599453 : f32
    %c9 = arith.constant 0.0001984126984126984 : f32
    %c10 = arith.constant 0.001388888888888889 : f32
    %c11 = arith.constant 0.008333333333333333 : f32
    %c12 = arith.constant 0.041666666666666664 : f32
    %c13 = arith.constant 0.16666666666666666 : f32
    %c14 = arith.constant 0.5 : f32
    %c15 = arith.constant 127 : i32
    %c16 = arith.constant 23 : i32
    %c17 = arith.constant -126 : i32
    %c53 = arith.constant 2 : i64
    %c1300 = arith.constant 0 : i32
    %NC44 = arith.divsi %Slen, %C : i64
    %n45 = arith.muli %C, %C : i64
    %n46 = arith.muli %C, %DK : i64
    %n47 = arith.muli %C, %DV : i64
    %n48 = arith.muli %DK, %DV : i64
    %n49 = arith.addi %NC44, %c2 : i64
    %n50 = arith.muli %B, %H : i64
    %n51 = arith.muli %n50, %Slen : i64
    %n52 = arith.muli %n51, %DK : i64
    %n54 = arith.muli %n52, %c53 : i64
    %n55 = arith.muli %n51, %DV : i64
    %n56 = arith.addi %n54, %n55 : i64
    %n57 = arith.addi %n56, %n51 : i64
    %buf_58 = llvm.alloca %C x f32 : (i64) -> !llvm.ptr
    %buf_59 = llvm.alloca %C x f32 : (i64) -> !llvm.ptr
    %buf_60 = llvm.alloca %C x f32 : (i64) -> !llvm.ptr
    %buf_61 = llvm.alloca %C x f32 : (i64) -> !llvm.ptr
    %buf_62 = llvm.alloca %n45 x f32 : (i64) -> !llvm.ptr
    %buf_63 = llvm.alloca %n45 x f32 : (i64) -> !llvm.ptr
    %buf_64 = llvm.alloca %n45 x f32 : (i64) -> !llvm.ptr
    %buf_65 = llvm.alloca %n45 x f32 : (i64) -> !llvm.ptr
    %buf_66 = llvm.alloca %n45 x f32 : (i64) -> !llvm.ptr
    %buf_67 = llvm.alloca %n45 x f32 : (i64) -> !llvm.ptr
    %buf_68 = llvm.alloca %n46 x f32 : (i64) -> !llvm.ptr
    %buf_69 = llvm.alloca %n47 x f32 : (i64) -> !llvm.ptr
    %buf_70 = llvm.alloca %n47 x f32 : (i64) -> !llvm.ptr
    %buf_71 = llvm.alloca %n47 x f32 : (i64) -> !llvm.ptr
    %buf_72 = llvm.alloca %n47 x f32 : (i64) -> !llvm.ptr
    %buf_73 = llvm.alloca %n46 x f32 : (i64) -> !llvm.ptr
    %buf_74 = llvm.alloca %n45 x f32 : (i64) -> !llvm.ptr
    %buf_75 = llvm.alloca %n45 x f32 : (i64) -> !llvm.ptr
    %buf_76 = llvm.alloca %n47 x f32 : (i64) -> !llvm.ptr
    %buf_77 = llvm.alloca %n45 x f32 : (i64) -> !llvm.ptr
    %buf_78 = llvm.alloca %n45 x f32 : (i64) -> !llvm.ptr
    %buf_79 = llvm.alloca %n45 x f32 : (i64) -> !llvm.ptr
    %buf_80 = llvm.alloca %n46 x f32 : (i64) -> !llvm.ptr
    %buf_81 = llvm.alloca %n46 x f32 : (i64) -> !llvm.ptr
    %buf_82 = llvm.alloca %n47 x f32 : (i64) -> !llvm.ptr
    %buf_83 = llvm.alloca %n47 x f32 : (i64) -> !llvm.ptr
    %buf_84 = llvm.alloca %n46 x f32 : (i64) -> !llvm.ptr
    %buf_85 = llvm.alloca %n47 x f32 : (i64) -> !llvm.ptr
    %buf_86 = llvm.alloca %n46 x f32 : (i64) -> !llvm.ptr
    %buf_87 = llvm.alloca %n46 x f32 : (i64) -> !llvm.ptr
    %buf_88 = llvm.alloca %n45 x f32 : (i64) -> !llvm.ptr
    %buf_89 = llvm.alloca %n45 x f32 : (i64) -> !llvm.ptr
    %buf_90 = llvm.alloca %n45 x f32 : (i64) -> !llvm.ptr
    %buf_91 = llvm.alloca %n45 x f32 : (i64) -> !llvm.ptr
    %buf_92 = llvm.alloca %C x f32 : (i64) -> !llvm.ptr
    %buf_93 = llvm.alloca %C x f32 : (i64) -> !llvm.ptr
    %buf_94 = llvm.alloca %C x f32 : (i64) -> !llvm.ptr
    %buf_95 = llvm.alloca %C x f32 : (i64) -> !llvm.ptr
    %buf_96 = llvm.alloca %n46 x f32 : (i64) -> !llvm.ptr
    %buf_97 = llvm.alloca %n47 x f32 : (i64) -> !llvm.ptr
    %buf_98 = llvm.alloca %n48 x f32 : (i64) -> !llvm.ptr
    %buf_99 = llvm.alloca %n48 x f32 : (i64) -> !llvm.ptr
    scf.for %i100 = %c1 to %n48 step %c2 : i64 {
      %p101 = llvm.getelementptr %buf_98[%i100] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %c3, %p101 : f32, !llvm.ptr
    }
    scf.for %i102 = %c1 to %B step %c2 : i64 {
      scf.for %i103 = %c1 to %H step %c2 : i64 {
        %n104 = arith.muli %i102, %H : i64
        %n105 = arith.addi %n104, %i103 : i64
        scf.for %i106 = %c1 to %n48 step %c2 : i64 {
          %p107 = llvm.getelementptr %buf_98[%i106] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %c3, %p107 : f32, !llvm.ptr
        }
        %n108 = arith.muli %n105, %Slen : i64
        %n109 = arith.muli %n108, %DK : i64
        %n110 = arith.muli %n108, %DV : i64
        %n111 = arith.muli %n105, %n49 : i64
        %n112 = arith.muli %n111, %n48 : i64
        scf.for %i113 = %c1 to %NC44 step %c2 : i64 {
          %n114 = arith.subi %NC44, %c2 : i64
          %n115 = arith.subi %n114, %i113 : i64
          %n116 = arith.muli %n115, %C : i64
          scf.for %i117 = %c1 to %n48 step %c2 : i64 {
            %p118 = llvm.getelementptr %buf_98[%i117] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x119 = llvm.load %p118 : !llvm.ptr -> f32
            %p120 = llvm.getelementptr %buf_99[%i117] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %x119, %p120 : f32, !llvm.ptr
          }
          scf.for %i121 = %c1 to %n48 step %c2 : i64 {
            %p122 = llvm.getelementptr %buf_98[%i121] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %c3, %p122 : f32, !llvm.ptr
          }
          %r125 = scf.for %i123 = %c1 to %C step %c2 iter_args(%a124 = %c3) -> (f32) : i64 {
            %n126 = arith.addi %n116, %i123 : i64
            %n127 = arith.addi %n108, %n126 : i64
            %p128 = llvm.getelementptr %g[%n127] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x129 = llvm.load %p128 : !llvm.ptr -> f32
            %f130 = arith.addf %a124, %x129 : f32
            %p131 = llvm.getelementptr %buf_58[%i123] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %f130, %p131 : f32, !llvm.ptr
            scf.yield %f130 : f32
          }
          %n132 = arith.subi %C, %c2 : i64
          %p133 = llvm.getelementptr %buf_58[%n132] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %x134 = llvm.load %p133 : !llvm.ptr -> f32
          %f135 = arith.mulf %x134, %c6 : f32
          %f136 = arith.addf %f135, %c7 : f32
          %f137 = arith.subf %f136, %c7 : f32
          %n138 = arith.fptosi %f137 : f32 to i32
          %f139 = arith.mulf %f137, %c8 : f32
          %f140 = arith.subf %x134, %f139 : f32
          %f141 = arith.mulf %f140, %c9 : f32
          %f142 = arith.addf %f141, %c10 : f32
          %f143 = arith.mulf %f142, %f140 : f32
          %f144 = arith.addf %f143, %c11 : f32
          %f145 = arith.mulf %f144, %f140 : f32
          %f146 = arith.addf %f145, %c12 : f32
          %f147 = arith.mulf %f146, %f140 : f32
          %f148 = arith.addf %f147, %c13 : f32
          %f149 = arith.mulf %f148, %f140 : f32
          %f150 = arith.addf %f149, %c14 : f32
          %f151 = arith.mulf %f150, %f140 : f32
          %f152 = arith.addf %f151, %c4 : f32
          %f153 = arith.mulf %f152, %f140 : f32
          %f154 = arith.addf %f153, %c4 : f32
          %p155 = arith.cmpi slt, %n138, %c17 : i32
          %r156 = scf.if %p155 -> (f32) {
            scf.yield %c3 : f32
          } else {
            %n157 = arith.addi %n138, %c15 : i32
            %n158 = arith.shli %n157, %c16 : i32
            %f159 = arith.bitcast %n158 : i32 to f32
            %f160 = arith.mulf %f154, %f159 : f32
            scf.yield %f160 : f32
          }
          scf.for %i161 = %c1 to %C step %c2 : i64 {
            %p162 = llvm.getelementptr %buf_58[%i161] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x163 = llvm.load %p162 : !llvm.ptr -> f32
            %f164 = arith.mulf %x163, %c6 : f32
            %f165 = arith.addf %f164, %c7 : f32
            %f166 = arith.subf %f165, %c7 : f32
            %n167 = arith.fptosi %f166 : f32 to i32
            %f168 = arith.mulf %f166, %c8 : f32
            %f169 = arith.subf %x163, %f168 : f32
            %f170 = arith.mulf %f169, %c9 : f32
            %f171 = arith.addf %f170, %c10 : f32
            %f172 = arith.mulf %f171, %f169 : f32
            %f173 = arith.addf %f172, %c11 : f32
            %f174 = arith.mulf %f173, %f169 : f32
            %f175 = arith.addf %f174, %c12 : f32
            %f176 = arith.mulf %f175, %f169 : f32
            %f177 = arith.addf %f176, %c13 : f32
            %f178 = arith.mulf %f177, %f169 : f32
            %f179 = arith.addf %f178, %c14 : f32
            %f180 = arith.mulf %f179, %f169 : f32
            %f181 = arith.addf %f180, %c4 : f32
            %f182 = arith.mulf %f181, %f169 : f32
            %f183 = arith.addf %f182, %c4 : f32
            %p184 = arith.cmpi slt, %n167, %c17 : i32
            %r185 = scf.if %p184 -> (f32) {
              scf.yield %c3 : f32
            } else {
              %n186 = arith.addi %n167, %c15 : i32
              %n187 = arith.shli %n186, %c16 : i32
              %f188 = arith.bitcast %n187 : i32 to f32
              %f189 = arith.mulf %f183, %f188 : f32
              scf.yield %f189 : f32
            }
            %p190 = llvm.getelementptr %buf_59[%i161] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %r185, %p190 : f32, !llvm.ptr
            %f191 = arith.addf %x163, %x134 : f32
            %f192 = arith.mulf %f191, %c6 : f32
            %f193 = arith.addf %f192, %c7 : f32
            %f194 = arith.subf %f193, %c7 : f32
            %n195 = arith.fptosi %f194 : f32 to i32
            %f196 = arith.mulf %f194, %c8 : f32
            %f197 = arith.subf %f191, %f196 : f32
            %f198 = arith.mulf %f197, %c9 : f32
            %f199 = arith.addf %f198, %c10 : f32
            %f200 = arith.mulf %f199, %f197 : f32
            %f201 = arith.addf %f200, %c11 : f32
            %f202 = arith.mulf %f201, %f197 : f32
            %f203 = arith.addf %f202, %c12 : f32
            %f204 = arith.mulf %f203, %f197 : f32
            %f205 = arith.addf %f204, %c13 : f32
            %f206 = arith.mulf %f205, %f197 : f32
            %f207 = arith.addf %f206, %c14 : f32
            %f208 = arith.mulf %f207, %f197 : f32
            %f209 = arith.addf %f208, %c4 : f32
            %f210 = arith.mulf %f209, %f197 : f32
            %f211 = arith.addf %f210, %c4 : f32
            %p212 = arith.cmpi slt, %n195, %c17 : i32
            %r213 = scf.if %p212 -> (f32) {
              scf.yield %c3 : f32
            } else {
              %n214 = arith.addi %n195, %c15 : i32
              %n215 = arith.shli %n214, %c16 : i32
              %f216 = arith.bitcast %n215 : i32 to f32
              %f217 = arith.mulf %f211, %f216 : f32
              scf.yield %f217 : f32
            }
            %p218 = llvm.getelementptr %buf_60[%i161] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %r213, %p218 : f32, !llvm.ptr
            %f219 = arith.subf %x134, %x163 : f32
            %f220 = arith.mulf %f219, %c6 : f32
            %f221 = arith.addf %f220, %c7 : f32
            %f222 = arith.subf %f221, %c7 : f32
            %n223 = arith.fptosi %f222 : f32 to i32
            %f224 = arith.mulf %f222, %c8 : f32
            %f225 = arith.subf %f219, %f224 : f32
            %f226 = arith.mulf %f225, %c9 : f32
            %f227 = arith.addf %f226, %c10 : f32
            %f228 = arith.mulf %f227, %f225 : f32
            %f229 = arith.addf %f228, %c11 : f32
            %f230 = arith.mulf %f229, %f225 : f32
            %f231 = arith.addf %f230, %c12 : f32
            %f232 = arith.mulf %f231, %f225 : f32
            %f233 = arith.addf %f232, %c13 : f32
            %f234 = arith.mulf %f233, %f225 : f32
            %f235 = arith.addf %f234, %c14 : f32
            %f236 = arith.mulf %f235, %f225 : f32
            %f237 = arith.addf %f236, %c4 : f32
            %f238 = arith.mulf %f237, %f225 : f32
            %f239 = arith.addf %f238, %c4 : f32
            %p240 = arith.cmpi slt, %n223, %c17 : i32
            %r241 = scf.if %p240 -> (f32) {
              scf.yield %c3 : f32
            } else {
              %n242 = arith.addi %n223, %c15 : i32
              %n243 = arith.shli %n242, %c16 : i32
              %f244 = arith.bitcast %n243 : i32 to f32
              %f245 = arith.mulf %f239, %f244 : f32
              scf.yield %f245 : f32
            }
            %p246 = llvm.getelementptr %buf_61[%i161] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %r241, %p246 : f32, !llvm.ptr
          }
          scf.for %i247 = %c1 to %C step %c2 : i64 {
            scf.for %i248 = %c1 to %C step %c2 : i64 {
              %r251 = scf.for %i249 = %c1 to %DK step %c2 iter_args(%a250 = %c3) -> (f32) : i64 {
                %n252 = arith.addi %n116, %i247 : i64
                %n253 = arith.muli %n252, %DK : i64
                %n254 = arith.addi %n253, %i249 : i64
                %n255 = arith.addi %n109, %n254 : i64
                %p256 = llvm.getelementptr %k[%n255] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x257 = llvm.load %p256 : !llvm.ptr -> f32
                %n258 = arith.addi %n116, %i248 : i64
                %n259 = arith.muli %n258, %DK : i64
                %n260 = arith.addi %n259, %i249 : i64
                %n261 = arith.addi %n109, %n260 : i64
                %p262 = llvm.getelementptr %k[%n261] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x263 = llvm.load %p262 : !llvm.ptr -> f32
                %f264 = arith.mulf %x257, %x263 : f32
                %f265 = arith.addf %a250, %f264 : f32
                scf.yield %f265 : f32
              }
              %n266 = arith.muli %i247, %C : i64
              %n267 = arith.addi %n266, %i248 : i64
              %p268 = llvm.getelementptr %buf_62[%n267] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r251, %p268 : f32, !llvm.ptr
            }
          }
          scf.for %i269 = %c1 to %C step %c2 : i64 {
            scf.for %i270 = %c1 to %C step %c2 : i64 {
              %p271 = llvm.getelementptr %buf_58[%i269] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x272 = llvm.load %p271 : !llvm.ptr -> f32
              %p273 = llvm.getelementptr %buf_58[%i270] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x274 = llvm.load %p273 : !llvm.ptr -> f32
              %f275 = arith.subf %x272, %x274 : f32
              %f276 = arith.mulf %f275, %c6 : f32
              %f277 = arith.addf %f276, %c7 : f32
              %f278 = arith.subf %f277, %c7 : f32
              %n279 = arith.fptosi %f278 : f32 to i32
              %f280 = arith.mulf %f278, %c8 : f32
              %f281 = arith.subf %f275, %f280 : f32
              %f282 = arith.mulf %f281, %c9 : f32
              %f283 = arith.addf %f282, %c10 : f32
              %f284 = arith.mulf %f283, %f281 : f32
              %f285 = arith.addf %f284, %c11 : f32
              %f286 = arith.mulf %f285, %f281 : f32
              %f287 = arith.addf %f286, %c12 : f32
              %f288 = arith.mulf %f287, %f281 : f32
              %f289 = arith.addf %f288, %c13 : f32
              %f290 = arith.mulf %f289, %f281 : f32
              %f291 = arith.addf %f290, %c14 : f32
              %f292 = arith.mulf %f291, %f281 : f32
              %f293 = arith.addf %f292, %c4 : f32
              %f294 = arith.mulf %f293, %f281 : f32
              %f295 = arith.addf %f294, %c4 : f32
              %p296 = arith.cmpi slt, %n279, %c17 : i32
              %r297 = scf.if %p296 -> (f32) {
                scf.yield %c3 : f32
              } else {
                %n298 = arith.addi %n279, %c15 : i32
                %n299 = arith.shli %n298, %c16 : i32
                %f300 = arith.bitcast %n299 : i32 to f32
                %f301 = arith.mulf %f295, %f300 : f32
                scf.yield %f301 : f32
              }
              %n302 = arith.muli %i269, %C : i64
              %n303 = arith.addi %n302, %i270 : i64
              %p304 = llvm.getelementptr %buf_63[%n303] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r297, %p304 : f32, !llvm.ptr
            }
          }
          scf.for %i305 = %c1 to %C step %c2 : i64 {
            scf.for %i306 = %c1 to %C step %c2 : i64 {
              %n307 = arith.muli %i305, %C : i64
              %n308 = arith.addi %n307, %i306 : i64
              %p309 = llvm.getelementptr %buf_62[%n308] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x310 = llvm.load %p309 : !llvm.ptr -> f32
              %n311 = arith.muli %i305, %C : i64
              %n312 = arith.addi %n311, %i306 : i64
              %p313 = llvm.getelementptr %buf_63[%n312] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x314 = llvm.load %p313 : !llvm.ptr -> f32
              %f315 = arith.mulf %x310, %x314 : f32
              %n316 = arith.addi %n116, %i305 : i64
              %n317 = arith.addi %n108, %n316 : i64
              %p318 = llvm.getelementptr %beta[%n317] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x319 = llvm.load %p318 : !llvm.ptr -> f32
              %f320 = arith.mulf %f315, %x319 : f32
              %f321 = arith.mulf %f320, %c5 : f32
              %p322 = arith.cmpi slt, %i306, %i305 : i64
              %r323 = scf.if %p322 -> (f32) {
                scf.yield %f321 : f32
              } else {
                scf.yield %c3 : f32
              }
              %n324 = arith.muli %i305, %C : i64
              %n325 = arith.addi %n324, %i306 : i64
              %p326 = llvm.getelementptr %buf_65[%n325] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r323, %p326 : f32, !llvm.ptr
              %p327 = arith.cmpi eq, %i305, %i306 : i64
              %r328 = scf.if %p327 -> (f32) {
                scf.yield %c4 : f32
              } else {
                scf.yield %c3 : f32
              }
              %n329 = arith.muli %i305, %C : i64
              %n330 = arith.addi %n329, %i306 : i64
              %p331 = llvm.getelementptr %buf_64[%n330] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r328, %p331 : f32, !llvm.ptr
            }
          }
          %r334, %r335 = scf.while (%w332 = %c1, %w333 = %c2) : (i64, i64) -> (i64, i64) {
            %p336 = arith.cmpi slt, %w333, %C : i64
            scf.condition(%p336) %w332, %w333 : i64, i64
          } do {
            ^bb0(%w337: i64, %w338: i64):
            %n339 = arith.addi %w337, %c2 : i64
            %n340 = arith.muli %w338, %c53 : i64
            scf.yield %n339, %n340 : i64, i64
          }
          scf.for %i341 = %c1 to %r334 step %c2 : i64 {
            scf.for %i342 = %c1 to %C step %c2 : i64 {
              scf.for %i343 = %c1 to %C step %c2 : i64 {
                %r346 = scf.for %i344 = %c1 to %C step %c2 iter_args(%a345 = %c3) -> (f32) : i64 {
                  %n347 = arith.muli %i342, %C : i64
                  %n348 = arith.addi %n347, %i344 : i64
                  %p349 = llvm.getelementptr %buf_65[%n348] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %x350 = llvm.load %p349 : !llvm.ptr -> f32
                  %n351 = arith.muli %i344, %C : i64
                  %n352 = arith.addi %n351, %i343 : i64
                  %p353 = llvm.getelementptr %buf_64[%n352] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %x354 = llvm.load %p353 : !llvm.ptr -> f32
                  %f355 = arith.mulf %x350, %x354 : f32
                  %f356 = arith.addf %a345, %f355 : f32
                  scf.yield %f356 : f32
                }
                %n357 = arith.muli %i342, %C : i64
                %n358 = arith.addi %n357, %i343 : i64
                %p359 = llvm.getelementptr %buf_66[%n358] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %r346, %p359 : f32, !llvm.ptr
              }
            }
            scf.for %i360 = %c1 to %n45 step %c2 : i64 {
              %p361 = llvm.getelementptr %buf_64[%i360] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x362 = llvm.load %p361 : !llvm.ptr -> f32
              %p363 = llvm.getelementptr %buf_66[%i360] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x364 = llvm.load %p363 : !llvm.ptr -> f32
              %f365 = arith.addf %x362, %x364 : f32
              %p366 = llvm.getelementptr %buf_64[%i360] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f365, %p366 : f32, !llvm.ptr
            }
            scf.for %i367 = %c1 to %C step %c2 : i64 {
              scf.for %i368 = %c1 to %C step %c2 : i64 {
                %r371 = scf.for %i369 = %c1 to %C step %c2 iter_args(%a370 = %c3) -> (f32) : i64 {
                  %n372 = arith.muli %i367, %C : i64
                  %n373 = arith.addi %n372, %i369 : i64
                  %p374 = llvm.getelementptr %buf_65[%n373] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %x375 = llvm.load %p374 : !llvm.ptr -> f32
                  %n376 = arith.muli %i369, %C : i64
                  %n377 = arith.addi %n376, %i368 : i64
                  %p378 = llvm.getelementptr %buf_65[%n377] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %x379 = llvm.load %p378 : !llvm.ptr -> f32
                  %f380 = arith.mulf %x375, %x379 : f32
                  %f381 = arith.addf %a370, %f380 : f32
                  scf.yield %f381 : f32
                }
                %n382 = arith.muli %i367, %C : i64
                %n383 = arith.addi %n382, %i368 : i64
                %p384 = llvm.getelementptr %buf_90[%n383] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %r371, %p384 : f32, !llvm.ptr
              }
            }
            scf.for %i385 = %c1 to %n45 step %c2 : i64 {
              %p386 = llvm.getelementptr %buf_90[%i385] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x387 = llvm.load %p386 : !llvm.ptr -> f32
              %p388 = llvm.getelementptr %buf_65[%i385] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %x387, %p388 : f32, !llvm.ptr
            }
            scf.yield
          }
          scf.for %i389 = %c1 to %C step %c2 : i64 {
            scf.for %i390 = %c1 to %DK step %c2 : i64 {
              %r393 = scf.for %i391 = %c1 to %C step %c2 iter_args(%a392 = %c3) -> (f32) : i64 {
                %n394 = arith.muli %i389, %C : i64
                %n395 = arith.addi %n394, %i391 : i64
                %p396 = llvm.getelementptr %buf_64[%n395] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x397 = llvm.load %p396 : !llvm.ptr -> f32
                %n398 = arith.addi %n116, %i391 : i64
                %n399 = arith.muli %n398, %DK : i64
                %n400 = arith.addi %n399, %i390 : i64
                %n401 = arith.addi %n109, %n400 : i64
                %p402 = llvm.getelementptr %k[%n401] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x403 = llvm.load %p402 : !llvm.ptr -> f32
                %n404 = arith.addi %n116, %i391 : i64
                %n405 = arith.addi %n108, %n404 : i64
                %p406 = llvm.getelementptr %beta[%n405] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x407 = llvm.load %p406 : !llvm.ptr -> f32
                %f408 = arith.mulf %x403, %x407 : f32
                %f409 = arith.mulf %x397, %f408 : f32
                %f410 = arith.addf %a392, %f409 : f32
                scf.yield %f410 : f32
              }
              %n411 = arith.muli %i389, %DK : i64
              %n412 = arith.addi %n411, %i390 : i64
              %p413 = llvm.getelementptr %buf_68[%n412] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r393, %p413 : f32, !llvm.ptr
            }
          }
          scf.for %i414 = %c1 to %C step %c2 : i64 {
            scf.for %i415 = %c1 to %DV step %c2 : i64 {
              %r418 = scf.for %i416 = %c1 to %C step %c2 iter_args(%a417 = %c3) -> (f32) : i64 {
                %n419 = arith.muli %i414, %C : i64
                %n420 = arith.addi %n419, %i416 : i64
                %p421 = llvm.getelementptr %buf_64[%n420] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x422 = llvm.load %p421 : !llvm.ptr -> f32
                %n423 = arith.addi %n116, %i416 : i64
                %n424 = arith.muli %n423, %DV : i64
                %n425 = arith.addi %n424, %i415 : i64
                %n426 = arith.addi %n110, %n425 : i64
                %p427 = llvm.getelementptr %v[%n426] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x428 = llvm.load %p427 : !llvm.ptr -> f32
                %n429 = arith.addi %n116, %i416 : i64
                %n430 = arith.addi %n108, %n429 : i64
                %p431 = llvm.getelementptr %beta[%n430] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x432 = llvm.load %p431 : !llvm.ptr -> f32
                %f433 = arith.mulf %x428, %x432 : f32
                %f434 = arith.mulf %x422, %f433 : f32
                %f435 = arith.addf %a417, %f434 : f32
                scf.yield %f435 : f32
              }
              %n436 = arith.muli %i414, %DV : i64
              %n437 = arith.addi %n436, %i415 : i64
              %p438 = llvm.getelementptr %buf_69[%n437] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r418, %p438 : f32, !llvm.ptr
            }
          }
          scf.for %i439 = %c1 to %C step %c2 : i64 {
            scf.for %i440 = %c1 to %DV step %c2 : i64 {
              %r443 = scf.for %i441 = %c1 to %DK step %c2 iter_args(%a442 = %c3) -> (f32) : i64 {
                %n444 = arith.muli %i439, %DK : i64
                %n445 = arith.addi %n444, %i441 : i64
                %p446 = llvm.getelementptr %buf_68[%n445] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x447 = llvm.load %p446 : !llvm.ptr -> f32
                %p448 = llvm.getelementptr %buf_60[%i439] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x449 = llvm.load %p448 : !llvm.ptr -> f32
                %f450 = arith.mulf %x447, %x449 : f32
                %n451 = arith.muli %n115, %n48 : i64
                %n452 = arith.addi %n112, %n451 : i64
                %n453 = arith.muli %i441, %DV : i64
                %n454 = arith.addi %n453, %i440 : i64
                %n455 = arith.addi %n452, %n454 : i64
                %p456 = llvm.getelementptr %s_states[%n455] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x457 = llvm.load %p456 : !llvm.ptr -> f32
                %f458 = arith.mulf %f450, %x457 : f32
                %f459 = arith.addf %a442, %f458 : f32
                scf.yield %f459 : f32
              }
              %n460 = arith.muli %i439, %DV : i64
              %n461 = arith.addi %n460, %i440 : i64
              %p462 = llvm.getelementptr %buf_70[%n461] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r443, %p462 : f32, !llvm.ptr
              %n463 = arith.muli %i439, %DV : i64
              %n464 = arith.addi %n463, %i440 : i64
              %p465 = llvm.getelementptr %buf_69[%n464] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x466 = llvm.load %p465 : !llvm.ptr -> f32
              %f467 = arith.subf %x466, %r443 : f32
              %n468 = arith.muli %i439, %DV : i64
              %n469 = arith.addi %n468, %i440 : i64
              %p470 = llvm.getelementptr %buf_71[%n469] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f467, %p470 : f32, !llvm.ptr
            }
          }
          scf.for %i471 = %c1 to %C step %c2 : i64 {
            scf.for %i472 = %c1 to %DV step %c2 : i64 {
              %r475 = scf.for %i473 = %c1 to %DK step %c2 iter_args(%a474 = %c3) -> (f32) : i64 {
                %n476 = arith.addi %n116, %i471 : i64
                %n477 = arith.muli %n476, %DK : i64
                %n478 = arith.addi %n477, %i473 : i64
                %n479 = arith.addi %n109, %n478 : i64
                %p480 = llvm.getelementptr %q[%n479] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x481 = llvm.load %p480 : !llvm.ptr -> f32
                %n482 = arith.muli %n115, %n48 : i64
                %n483 = arith.addi %n112, %n482 : i64
                %n484 = arith.muli %i473, %DV : i64
                %n485 = arith.addi %n484, %i472 : i64
                %n486 = arith.addi %n483, %n485 : i64
                %p487 = llvm.getelementptr %s_states[%n486] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x488 = llvm.load %p487 : !llvm.ptr -> f32
                %f489 = arith.mulf %x481, %x488 : f32
                %f490 = arith.addf %a474, %f489 : f32
                scf.yield %f490 : f32
              }
              %p491 = llvm.getelementptr %buf_59[%i471] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x492 = llvm.load %p491 : !llvm.ptr -> f32
              %f493 = arith.mulf %r475, %x492 : f32
              %n494 = arith.muli %i471, %DV : i64
              %n495 = arith.addi %n494, %i472 : i64
              %p496 = llvm.getelementptr %buf_72[%n495] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f493, %p496 : f32, !llvm.ptr
            }
          }
          scf.for %i497 = %c1 to %C step %c2 : i64 {
            scf.for %i498 = %c1 to %C step %c2 : i64 {
              %r501 = scf.for %i499 = %c1 to %DK step %c2 iter_args(%a500 = %c3) -> (f32) : i64 {
                %n502 = arith.addi %n116, %i497 : i64
                %n503 = arith.muli %n502, %DK : i64
                %n504 = arith.addi %n503, %i499 : i64
                %n505 = arith.addi %n109, %n504 : i64
                %p506 = llvm.getelementptr %q[%n505] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x507 = llvm.load %p506 : !llvm.ptr -> f32
                %n508 = arith.addi %n116, %i498 : i64
                %n509 = arith.muli %n508, %DK : i64
                %n510 = arith.addi %n509, %i499 : i64
                %n511 = arith.addi %n109, %n510 : i64
                %p512 = llvm.getelementptr %k[%n511] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x513 = llvm.load %p512 : !llvm.ptr -> f32
                %f514 = arith.mulf %x507, %x513 : f32
                %f515 = arith.addf %a500, %f514 : f32
                scf.yield %f515 : f32
              }
              %n516 = arith.muli %i497, %C : i64
              %n517 = arith.addi %n516, %i498 : i64
              %p518 = llvm.getelementptr %buf_74[%n517] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r501, %p518 : f32, !llvm.ptr
              %n519 = arith.muli %i497, %C : i64
              %n520 = arith.addi %n519, %i498 : i64
              %p521 = llvm.getelementptr %buf_63[%n520] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x522 = llvm.load %p521 : !llvm.ptr -> f32
              %f523 = arith.mulf %r501, %x522 : f32
              %p524 = arith.cmpi sle, %i498, %i497 : i64
              %r525 = scf.if %p524 -> (f32) {
                scf.yield %f523 : f32
              } else {
                scf.yield %c3 : f32
              }
              %n526 = arith.muli %i497, %C : i64
              %n527 = arith.addi %n526, %i498 : i64
              %p528 = llvm.getelementptr %buf_75[%n527] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r525, %p528 : f32, !llvm.ptr
            }
          }
          scf.for %i529 = %c1 to %C step %c2 : i64 {
            scf.for %i530 = %c1 to %DK step %c2 : i64 {
              %n531 = arith.addi %n116, %i529 : i64
              %n532 = arith.muli %n531, %DK : i64
              %n533 = arith.addi %n532, %i530 : i64
              %n534 = arith.addi %n109, %n533 : i64
              %p535 = llvm.getelementptr %k[%n534] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x536 = llvm.load %p535 : !llvm.ptr -> f32
              %p537 = llvm.getelementptr %buf_61[%i529] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x538 = llvm.load %p537 : !llvm.ptr -> f32
              %f539 = arith.mulf %x536, %x538 : f32
              %n540 = arith.muli %i529, %DK : i64
              %n541 = arith.addi %n540, %i530 : i64
              %p542 = llvm.getelementptr %buf_73[%n541] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f539, %p542 : f32, !llvm.ptr
            }
          }
          scf.for %i543 = %c1 to %C step %c2 : i64 {
            scf.for %i544 = %c1 to %DV step %c2 : i64 {
              %r547 = scf.for %i545 = %c1 to %C step %c2 iter_args(%a546 = %c3) -> (f32) : i64 {
                %n548 = arith.muli %i545, %C : i64
                %n549 = arith.addi %n548, %i543 : i64
                %p550 = llvm.getelementptr %buf_75[%n549] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x551 = llvm.load %p550 : !llvm.ptr -> f32
                %n552 = arith.addi %n116, %i545 : i64
                %n553 = arith.muli %n552, %DV : i64
                %n554 = arith.addi %n553, %i544 : i64
                %n555 = arith.addi %n110, %n554 : i64
                %p556 = llvm.getelementptr %do[%n555] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x557 = llvm.load %p556 : !llvm.ptr -> f32
                %f558 = arith.mulf %x551, %x557 : f32
                %f559 = arith.addf %a546, %f558 : f32
                scf.yield %f559 : f32
              }
              %n560 = arith.muli %i543, %DV : i64
              %n561 = arith.addi %n560, %i544 : i64
              %p562 = llvm.getelementptr %buf_76[%n561] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r547, %p562 : f32, !llvm.ptr
            }
          }
          scf.for %i563 = %c1 to %C step %c2 : i64 {
            scf.for %i564 = %c1 to %C step %c2 : i64 {
              %r567 = scf.for %i565 = %c1 to %DV step %c2 iter_args(%a566 = %c3) -> (f32) : i64 {
                %n568 = arith.addi %n116, %i563 : i64
                %n569 = arith.muli %n568, %DV : i64
                %n570 = arith.addi %n569, %i565 : i64
                %n571 = arith.addi %n110, %n570 : i64
                %p572 = llvm.getelementptr %do[%n571] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x573 = llvm.load %p572 : !llvm.ptr -> f32
                %n574 = arith.muli %i564, %DV : i64
                %n575 = arith.addi %n574, %i565 : i64
                %p576 = llvm.getelementptr %buf_71[%n575] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x577 = llvm.load %p576 : !llvm.ptr -> f32
                %f578 = arith.mulf %x573, %x577 : f32
                %f579 = arith.addf %a566, %f578 : f32
                scf.yield %f579 : f32
              }
              %n580 = arith.muli %i563, %C : i64
              %n581 = arith.addi %n580, %i564 : i64
              %p582 = llvm.getelementptr %buf_77[%n581] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r567, %p582 : f32, !llvm.ptr
            }
          }
          scf.for %i583 = %c1 to %C step %c2 : i64 {
            scf.for %i584 = %c1 to %DK step %c2 : i64 {
              %r587 = scf.for %i585 = %c1 to %DV step %c2 iter_args(%a586 = %c3) -> (f32) : i64 {
                %n588 = arith.addi %n116, %i583 : i64
                %n589 = arith.muli %n588, %DV : i64
                %n590 = arith.addi %n589, %i585 : i64
                %n591 = arith.addi %n110, %n590 : i64
                %p592 = llvm.getelementptr %do[%n591] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x593 = llvm.load %p592 : !llvm.ptr -> f32
                %p594 = llvm.getelementptr %buf_59[%i583] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x595 = llvm.load %p594 : !llvm.ptr -> f32
                %f596 = arith.mulf %x593, %x595 : f32
                %n597 = arith.muli %n115, %n48 : i64
                %n598 = arith.addi %n112, %n597 : i64
                %n599 = arith.muli %i584, %DV : i64
                %n600 = arith.addi %n599, %i585 : i64
                %n601 = arith.addi %n598, %n600 : i64
                %p602 = llvm.getelementptr %s_states[%n601] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x603 = llvm.load %p602 : !llvm.ptr -> f32
                %f604 = arith.mulf %f596, %x603 : f32
                %f605 = arith.addf %a586, %f604 : f32
                scf.yield %f605 : f32
              }
              %n606 = arith.muli %i583, %DK : i64
              %n607 = arith.addi %n606, %i584 : i64
              %p608 = llvm.getelementptr %buf_80[%n607] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r587, %p608 : f32, !llvm.ptr
            }
          }
          scf.for %i609 = %c1 to %DK step %c2 : i64 {
            scf.for %i610 = %c1 to %DV step %c2 : i64 {
              %r613 = scf.for %i611 = %c1 to %C step %c2 iter_args(%a612 = %c3) -> (f32) : i64 {
                %n614 = arith.addi %n116, %i611 : i64
                %n615 = arith.muli %n614, %DK : i64
                %n616 = arith.addi %n615, %i609 : i64
                %n617 = arith.addi %n109, %n616 : i64
                %p618 = llvm.getelementptr %q[%n617] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x619 = llvm.load %p618 : !llvm.ptr -> f32
                %p620 = llvm.getelementptr %buf_59[%i611] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x621 = llvm.load %p620 : !llvm.ptr -> f32
                %f622 = arith.mulf %x619, %x621 : f32
                %n623 = arith.addi %n116, %i611 : i64
                %n624 = arith.muli %n623, %DV : i64
                %n625 = arith.addi %n624, %i610 : i64
                %n626 = arith.addi %n110, %n625 : i64
                %p627 = llvm.getelementptr %do[%n626] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x628 = llvm.load %p627 : !llvm.ptr -> f32
                %f629 = arith.mulf %f622, %x628 : f32
                %f630 = arith.addf %a612, %f629 : f32
                scf.yield %f630 : f32
              }
              %n631 = arith.muli %i609, %DV : i64
              %n632 = arith.addi %n631, %i610 : i64
              %p633 = llvm.getelementptr %buf_98[%n632] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r613, %p633 : f32, !llvm.ptr
            }
          }
          scf.for %i634 = %c1 to %n48 step %c2 : i64 {
            %p635 = llvm.getelementptr %buf_98[%i634] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x636 = llvm.load %p635 : !llvm.ptr -> f32
            %p637 = llvm.getelementptr %buf_99[%i634] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x638 = llvm.load %p637 : !llvm.ptr -> f32
            %f639 = arith.mulf %x638, %r156 : f32
            %f640 = arith.addf %x636, %f639 : f32
            %p641 = llvm.getelementptr %buf_98[%i634] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %f640, %p641 : f32, !llvm.ptr
          }
          scf.for %i642 = %c1 to %C step %c2 : i64 {
            scf.for %i643 = %c1 to %C step %c2 : i64 {
              %n644 = arith.muli %i642, %C : i64
              %n645 = arith.addi %n644, %i643 : i64
              %p646 = llvm.getelementptr %buf_77[%n645] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x647 = llvm.load %p646 : !llvm.ptr -> f32
              %n648 = arith.muli %i642, %C : i64
              %n649 = arith.addi %n648, %i643 : i64
              %p650 = llvm.getelementptr %buf_63[%n649] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x651 = llvm.load %p650 : !llvm.ptr -> f32
              %f652 = arith.mulf %x647, %x651 : f32
              %p653 = arith.cmpi sle, %i643, %i642 : i64
              %r654 = scf.if %p653 -> (f32) {
                scf.yield %f652 : f32
              } else {
                scf.yield %c3 : f32
              }
              %n655 = arith.muli %i642, %C : i64
              %n656 = arith.addi %n655, %i643 : i64
              %p657 = llvm.getelementptr %buf_78[%n656] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r654, %p657 : f32, !llvm.ptr
              %n658 = arith.muli %i642, %C : i64
              %n659 = arith.addi %n658, %i643 : i64
              %p660 = llvm.getelementptr %buf_74[%n659] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x661 = llvm.load %p660 : !llvm.ptr -> f32
              %f662 = arith.mulf %x647, %x661 : f32
              %f663 = arith.mulf %f662, %x651 : f32
              %p664 = arith.cmpi sle, %i643, %i642 : i64
              %r665 = scf.if %p664 -> (f32) {
                scf.yield %f663 : f32
              } else {
                scf.yield %c3 : f32
              }
              %n666 = arith.muli %i642, %C : i64
              %n667 = arith.addi %n666, %i643 : i64
              %p668 = llvm.getelementptr %buf_79[%n667] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r665, %p668 : f32, !llvm.ptr
            }
          }
          scf.for %i669 = %c1 to %C step %c2 : i64 {
            %r672 = scf.for %i670 = %c1 to %C step %c2 iter_args(%a671 = %c3) -> (f32) : i64 {
              %n673 = arith.muli %i669, %C : i64
              %n674 = arith.addi %n673, %i670 : i64
              %p675 = llvm.getelementptr %buf_79[%n674] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x676 = llvm.load %p675 : !llvm.ptr -> f32
              %f677 = arith.addf %a671, %x676 : f32
              scf.yield %f677 : f32
            }
            %r680 = scf.for %i678 = %c1 to %C step %c2 iter_args(%a679 = %c3) -> (f32) : i64 {
              %n681 = arith.muli %i678, %C : i64
              %n682 = arith.addi %n681, %i669 : i64
              %p683 = llvm.getelementptr %buf_79[%n682] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x684 = llvm.load %p683 : !llvm.ptr -> f32
              %f685 = arith.addf %a679, %x684 : f32
              scf.yield %f685 : f32
            }
            %f686 = arith.subf %r672, %r680 : f32
            %p687 = llvm.getelementptr %buf_93[%i669] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %f686, %p687 : f32, !llvm.ptr
          }
          scf.for %i688 = %c1 to %C step %c2 : i64 {
            scf.for %i689 = %c1 to %DK step %c2 : i64 {
              %r692 = scf.for %i690 = %c1 to %C step %c2 iter_args(%a691 = %c3) -> (f32) : i64 {
                %n693 = arith.muli %i688, %C : i64
                %n694 = arith.addi %n693, %i690 : i64
                %p695 = llvm.getelementptr %buf_78[%n694] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x696 = llvm.load %p695 : !llvm.ptr -> f32
                %n697 = arith.addi %n116, %i690 : i64
                %n698 = arith.muli %n697, %DK : i64
                %n699 = arith.addi %n698, %i689 : i64
                %n700 = arith.addi %n109, %n699 : i64
                %p701 = llvm.getelementptr %k[%n700] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x702 = llvm.load %p701 : !llvm.ptr -> f32
                %f703 = arith.mulf %x696, %x702 : f32
                %f704 = arith.addf %a691, %f703 : f32
                scf.yield %f704 : f32
              }
              %n705 = arith.muli %i688, %DK : i64
              %n706 = arith.addi %n705, %i689 : i64
              %p707 = llvm.getelementptr %buf_80[%n706] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x708 = llvm.load %p707 : !llvm.ptr -> f32
              %f709 = arith.addf %x708, %r692 : f32
              %n710 = arith.muli %i688, %DK : i64
              %n711 = arith.addi %n710, %i689 : i64
              %p712 = llvm.getelementptr %buf_80[%n711] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f709, %p712 : f32, !llvm.ptr
            }
          }
          scf.for %i713 = %c1 to %C step %c2 : i64 {
            scf.for %i714 = %c1 to %DK step %c2 : i64 {
              %r717 = scf.for %i715 = %c1 to %C step %c2 iter_args(%a716 = %c3) -> (f32) : i64 {
                %n718 = arith.muli %i715, %C : i64
                %n719 = arith.addi %n718, %i713 : i64
                %p720 = llvm.getelementptr %buf_78[%n719] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x721 = llvm.load %p720 : !llvm.ptr -> f32
                %n722 = arith.addi %n116, %i715 : i64
                %n723 = arith.muli %n722, %DK : i64
                %n724 = arith.addi %n723, %i714 : i64
                %n725 = arith.addi %n109, %n724 : i64
                %p726 = llvm.getelementptr %q[%n725] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x727 = llvm.load %p726 : !llvm.ptr -> f32
                %f728 = arith.mulf %x721, %x727 : f32
                %f729 = arith.addf %a716, %f728 : f32
                scf.yield %f729 : f32
              }
              %n730 = arith.muli %i713, %DK : i64
              %n731 = arith.addi %n730, %i714 : i64
              %p732 = llvm.getelementptr %buf_81[%n731] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r717, %p732 : f32, !llvm.ptr
            }
          }
          scf.for %i733 = %c1 to %C step %c2 : i64 {
            scf.for %i734 = %c1 to %DV step %c2 : i64 {
              %r737 = scf.for %i735 = %c1 to %DK step %c2 iter_args(%a736 = %c3) -> (f32) : i64 {
                %n738 = arith.muli %i733, %DK : i64
                %n739 = arith.addi %n738, %i735 : i64
                %p740 = llvm.getelementptr %buf_73[%n739] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x741 = llvm.load %p740 : !llvm.ptr -> f32
                %n742 = arith.muli %i735, %DV : i64
                %n743 = arith.addi %n742, %i734 : i64
                %p744 = llvm.getelementptr %buf_99[%n743] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x745 = llvm.load %p744 : !llvm.ptr -> f32
                %f746 = arith.mulf %x741, %x745 : f32
                %f747 = arith.addf %a736, %f746 : f32
                scf.yield %f747 : f32
              }
              %n748 = arith.muli %i733, %DV : i64
              %n749 = arith.addi %n748, %i734 : i64
              %p750 = llvm.getelementptr %buf_76[%n749] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x751 = llvm.load %p750 : !llvm.ptr -> f32
              %f752 = arith.addf %x751, %r737 : f32
              %n753 = arith.muli %i733, %DV : i64
              %n754 = arith.addi %n753, %i734 : i64
              %p755 = llvm.getelementptr %buf_83[%n754] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f752, %p755 : f32, !llvm.ptr
            }
          }
          scf.for %i756 = %c1 to %C step %c2 : i64 {
            scf.for %i757 = %c1 to %DK step %c2 : i64 {
              %r760 = scf.for %i758 = %c1 to %DV step %c2 iter_args(%a759 = %c3) -> (f32) : i64 {
                %n761 = arith.muli %i756, %DV : i64
                %n762 = arith.addi %n761, %i758 : i64
                %p763 = llvm.getelementptr %buf_71[%n762] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x764 = llvm.load %p763 : !llvm.ptr -> f32
                %n765 = arith.muli %i757, %DV : i64
                %n766 = arith.addi %n765, %i758 : i64
                %p767 = llvm.getelementptr %buf_99[%n766] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x768 = llvm.load %p767 : !llvm.ptr -> f32
                %f769 = arith.mulf %x764, %x768 : f32
                %f770 = arith.addf %a759, %f769 : f32
                scf.yield %f770 : f32
              }
              %n771 = arith.muli %i756, %DK : i64
              %n772 = arith.addi %n771, %i757 : i64
              %p773 = llvm.getelementptr %buf_84[%n772] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r760, %p773 : f32, !llvm.ptr
              %n774 = arith.muli %i756, %DK : i64
              %n775 = arith.addi %n774, %i757 : i64
              %p776 = llvm.getelementptr %buf_81[%n775] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x777 = llvm.load %p776 : !llvm.ptr -> f32
              %p778 = llvm.getelementptr %buf_61[%i756] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x779 = llvm.load %p778 : !llvm.ptr -> f32
              %f780 = arith.mulf %r760, %x779 : f32
              %f781 = arith.addf %x777, %f780 : f32
              %n782 = arith.muli %i756, %DK : i64
              %n783 = arith.addi %n782, %i757 : i64
              %p784 = llvm.getelementptr %buf_81[%n783] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f781, %p784 : f32, !llvm.ptr
            }
          }
          scf.for %i785 = %c1 to %C step %c2 : i64 {
            %r788 = scf.for %i786 = %c1 to %DK step %c2 iter_args(%a787 = %c3) -> (f32) : i64 {
              %n789 = arith.muli %i785, %DK : i64
              %n790 = arith.addi %n789, %i786 : i64
              %p791 = llvm.getelementptr %buf_84[%n790] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x792 = llvm.load %p791 : !llvm.ptr -> f32
              %n793 = arith.muli %i785, %DK : i64
              %n794 = arith.addi %n793, %i786 : i64
              %p795 = llvm.getelementptr %buf_73[%n794] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x796 = llvm.load %p795 : !llvm.ptr -> f32
              %f797 = arith.mulf %x792, %x796 : f32
              %f798 = arith.addf %a787, %f797 : f32
              scf.yield %f798 : f32
            }
            %p799 = llvm.getelementptr %buf_94[%i785] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %r788, %p799 : f32, !llvm.ptr
          }
          %r802 = scf.for %i800 = %c1 to %n48 step %c2 iter_args(%a801 = %c3) -> (f32) : i64 {
            %p803 = llvm.getelementptr %buf_99[%i800] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x804 = llvm.load %p803 : !llvm.ptr -> f32
            %n805 = arith.muli %n115, %n48 : i64
            %n806 = arith.addi %n112, %n805 : i64
            %n807 = arith.addi %n806, %i800 : i64
            %p808 = llvm.getelementptr %s_states[%n807] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x809 = llvm.load %p808 : !llvm.ptr -> f32
            %f810 = arith.mulf %x804, %x809 : f32
            %f811 = arith.addf %a801, %f810 : f32
            scf.yield %f811 : f32
          }
          %f812 = arith.mulf %r802, %r156 : f32
          scf.for %i813 = %c1 to %n47 step %c2 : i64 {
            %p814 = llvm.getelementptr %buf_83[%i813] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x815 = llvm.load %p814 : !llvm.ptr -> f32
            %p816 = llvm.getelementptr %buf_85[%i813] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %x815, %p816 : f32, !llvm.ptr
          }
          scf.for %i817 = %c1 to %C step %c2 : i64 {
            scf.for %i818 = %c1 to %DK step %c2 : i64 {
              %r821 = scf.for %i819 = %c1 to %DV step %c2 iter_args(%a820 = %c3) -> (f32) : i64 {
                %n822 = arith.muli %i817, %DV : i64
                %n823 = arith.addi %n822, %i819 : i64
                %p824 = llvm.getelementptr %buf_83[%n823] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x825 = llvm.load %p824 : !llvm.ptr -> f32
                %n826 = arith.muli %n115, %n48 : i64
                %n827 = arith.addi %n112, %n826 : i64
                %n828 = arith.muli %i818, %DV : i64
                %n829 = arith.addi %n828, %i819 : i64
                %n830 = arith.addi %n827, %n829 : i64
                %p831 = llvm.getelementptr %s_states[%n830] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x832 = llvm.load %p831 : !llvm.ptr -> f32
                %f833 = arith.mulf %x825, %x832 : f32
                %f834 = arith.addf %a820, %f833 : f32
                scf.yield %f834 : f32
              }
              %f835 = arith.negf %r821 : f32
              %n836 = arith.muli %i817, %DK : i64
              %n837 = arith.addi %n836, %i818 : i64
              %p838 = llvm.getelementptr %buf_86[%n837] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f835, %p838 : f32, !llvm.ptr
            }
          }
          scf.for %i839 = %c1 to %DK step %c2 : i64 {
            scf.for %i840 = %c1 to %DV step %c2 : i64 {
              %r843 = scf.for %i841 = %c1 to %C step %c2 iter_args(%a842 = %c3) -> (f32) : i64 {
                %n844 = arith.muli %i841, %DK : i64
                %n845 = arith.addi %n844, %i839 : i64
                %p846 = llvm.getelementptr %buf_68[%n845] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x847 = llvm.load %p846 : !llvm.ptr -> f32
                %p848 = llvm.getelementptr %buf_60[%i841] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x849 = llvm.load %p848 : !llvm.ptr -> f32
                %f850 = arith.mulf %x847, %x849 : f32
                %n851 = arith.muli %i841, %DV : i64
                %n852 = arith.addi %n851, %i840 : i64
                %p853 = llvm.getelementptr %buf_83[%n852] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x854 = llvm.load %p853 : !llvm.ptr -> f32
                %f855 = arith.mulf %f850, %x854 : f32
                %f856 = arith.addf %a842, %f855 : f32
                scf.yield %f856 : f32
              }
              %n857 = arith.muli %i839, %DV : i64
              %n858 = arith.addi %n857, %i840 : i64
              %p859 = llvm.getelementptr %buf_98[%n858] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x860 = llvm.load %p859 : !llvm.ptr -> f32
              %f861 = arith.subf %x860, %r843 : f32
              %n862 = arith.muli %i839, %DV : i64
              %n863 = arith.addi %n862, %i840 : i64
              %p864 = llvm.getelementptr %buf_98[%n863] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f861, %p864 : f32, !llvm.ptr
            }
          }
          scf.for %i865 = %c1 to %C step %c2 : i64 {
            scf.for %i866 = %c1 to %DK step %c2 : i64 {
              %n867 = arith.muli %i865, %DK : i64
              %n868 = arith.addi %n867, %i866 : i64
              %p869 = llvm.getelementptr %buf_86[%n868] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x870 = llvm.load %p869 : !llvm.ptr -> f32
              %p871 = llvm.getelementptr %buf_60[%i865] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x872 = llvm.load %p871 : !llvm.ptr -> f32
              %f873 = arith.mulf %x870, %x872 : f32
              %n874 = arith.muli %i865, %DK : i64
              %n875 = arith.addi %n874, %i866 : i64
              %p876 = llvm.getelementptr %buf_87[%n875] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f873, %p876 : f32, !llvm.ptr
            }
          }
          scf.for %i877 = %c1 to %C step %c2 : i64 {
            %r880 = scf.for %i878 = %c1 to %DV step %c2 iter_args(%a879 = %c3) -> (f32) : i64 {
              %n881 = arith.muli %i877, %DV : i64
              %n882 = arith.addi %n881, %i878 : i64
              %p883 = llvm.getelementptr %buf_83[%n882] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x884 = llvm.load %p883 : !llvm.ptr -> f32
              %n885 = arith.muli %i877, %DV : i64
              %n886 = arith.addi %n885, %i878 : i64
              %p887 = llvm.getelementptr %buf_70[%n886] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x888 = llvm.load %p887 : !llvm.ptr -> f32
              %f889 = arith.mulf %x884, %x888 : f32
              %f890 = arith.addf %a879, %f889 : f32
              scf.yield %f890 : f32
            }
            %f891 = arith.negf %r880 : f32
            %p892 = llvm.getelementptr %buf_95[%i877] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %f891, %p892 : f32, !llvm.ptr
          }
          scf.for %i893 = %c1 to %C step %c2 : i64 {
            %r896 = scf.for %i894 = %c1 to %DV step %c2 iter_args(%a895 = %c3) -> (f32) : i64 {
              %n897 = arith.addi %n116, %i893 : i64
              %n898 = arith.muli %n897, %DV : i64
              %n899 = arith.addi %n898, %i894 : i64
              %n900 = arith.addi %n110, %n899 : i64
              %p901 = llvm.getelementptr %do[%n900] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x902 = llvm.load %p901 : !llvm.ptr -> f32
              %n903 = arith.muli %i893, %DV : i64
              %n904 = arith.addi %n903, %i894 : i64
              %p905 = llvm.getelementptr %buf_72[%n904] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x906 = llvm.load %p905 : !llvm.ptr -> f32
              %f907 = arith.mulf %x902, %x906 : f32
              %f908 = arith.addf %a895, %f907 : f32
              scf.yield %f908 : f32
            }
            %p909 = llvm.getelementptr %buf_93[%i893] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x910 = llvm.load %p909 : !llvm.ptr -> f32
            %f911 = arith.addf %x910, %r896 : f32
            %p912 = llvm.getelementptr %buf_94[%i893] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x913 = llvm.load %p912 : !llvm.ptr -> f32
            %f914 = arith.subf %f911, %x913 : f32
            %p915 = llvm.getelementptr %buf_95[%i893] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x916 = llvm.load %p915 : !llvm.ptr -> f32
            %f917 = arith.addf %f914, %x916 : f32
            %p918 = llvm.getelementptr %buf_93[%i893] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %f917, %p918 : f32, !llvm.ptr
          }
          scf.for %i919 = %c1 to %C step %c2 : i64 {
            scf.for %i920 = %c1 to %C step %c2 : i64 {
              %r923 = scf.for %i921 = %c1 to %DK step %c2 iter_args(%a922 = %c3) -> (f32) : i64 {
                %n924 = arith.muli %i919, %DK : i64
                %n925 = arith.addi %n924, %i921 : i64
                %p926 = llvm.getelementptr %buf_87[%n925] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x927 = llvm.load %p926 : !llvm.ptr -> f32
                %n928 = arith.addi %n116, %i920 : i64
                %n929 = arith.muli %n928, %DK : i64
                %n930 = arith.addi %n929, %i921 : i64
                %n931 = arith.addi %n109, %n930 : i64
                %p932 = llvm.getelementptr %k[%n931] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x933 = llvm.load %p932 : !llvm.ptr -> f32
                %f934 = arith.mulf %x927, %x933 : f32
                %f935 = arith.addf %a922, %f934 : f32
                scf.yield %f935 : f32
              }
              %r938 = scf.for %i936 = %c1 to %DV step %c2 iter_args(%a937 = %c3) -> (f32) : i64 {
                %n939 = arith.muli %i919, %DV : i64
                %n940 = arith.addi %n939, %i936 : i64
                %p941 = llvm.getelementptr %buf_85[%n940] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x942 = llvm.load %p941 : !llvm.ptr -> f32
                %n943 = arith.addi %n116, %i920 : i64
                %n944 = arith.muli %n943, %DV : i64
                %n945 = arith.addi %n944, %i936 : i64
                %n946 = arith.addi %n110, %n945 : i64
                %p947 = llvm.getelementptr %v[%n946] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x948 = llvm.load %p947 : !llvm.ptr -> f32
                %f949 = arith.mulf %x942, %x948 : f32
                %f950 = arith.addf %a937, %f949 : f32
                scf.yield %f950 : f32
              }
              %f951 = arith.addf %r923, %r938 : f32
              %n952 = arith.addi %n116, %i920 : i64
              %n953 = arith.addi %n108, %n952 : i64
              %p954 = llvm.getelementptr %beta[%n953] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x955 = llvm.load %p954 : !llvm.ptr -> f32
              %f956 = arith.mulf %f951, %x955 : f32
              %n957 = arith.muli %i919, %C : i64
              %n958 = arith.addi %n957, %i920 : i64
              %p959 = llvm.getelementptr %buf_88[%n958] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f956, %p959 : f32, !llvm.ptr
            }
          }
          scf.for %i960 = %c1 to %C step %c2 : i64 {
            scf.for %i961 = %c1 to %C step %c2 : i64 {
              %r964 = scf.for %i962 = %c1 to %C step %c2 iter_args(%a963 = %c3) -> (f32) : i64 {
                %n965 = arith.muli %i962, %C : i64
                %n966 = arith.addi %n965, %i960 : i64
                %p967 = llvm.getelementptr %buf_64[%n966] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x968 = llvm.load %p967 : !llvm.ptr -> f32
                %n969 = arith.muli %i962, %C : i64
                %n970 = arith.addi %n969, %i961 : i64
                %p971 = llvm.getelementptr %buf_88[%n970] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x972 = llvm.load %p971 : !llvm.ptr -> f32
                %f973 = arith.mulf %x968, %x972 : f32
                %f974 = arith.addf %a963, %f973 : f32
                scf.yield %f974 : f32
              }
              %n975 = arith.muli %i960, %C : i64
              %n976 = arith.addi %n975, %i961 : i64
              %p977 = llvm.getelementptr %buf_66[%n976] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r964, %p977 : f32, !llvm.ptr
            }
          }
          scf.for %i978 = %c1 to %C step %c2 : i64 {
            scf.for %i979 = %c1 to %C step %c2 : i64 {
              %r982 = scf.for %i980 = %c1 to %C step %c2 iter_args(%a981 = %c3) -> (f32) : i64 {
                %n983 = arith.muli %i978, %C : i64
                %n984 = arith.addi %n983, %i980 : i64
                %p985 = llvm.getelementptr %buf_66[%n984] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x986 = llvm.load %p985 : !llvm.ptr -> f32
                %n987 = arith.muli %i979, %C : i64
                %n988 = arith.addi %n987, %i980 : i64
                %p989 = llvm.getelementptr %buf_64[%n988] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x990 = llvm.load %p989 : !llvm.ptr -> f32
                %f991 = arith.mulf %x986, %x990 : f32
                %f992 = arith.addf %a981, %f991 : f32
                scf.yield %f992 : f32
              }
              %f993 = arith.negf %r982 : f32
              %n994 = arith.muli %i978, %C : i64
              %n995 = arith.addi %n994, %i979 : i64
              %p996 = llvm.getelementptr %buf_89[%n995] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f993, %p996 : f32, !llvm.ptr
              %p997 = arith.cmpi slt, %i979, %i978 : i64
              %r998 = scf.if %p997 -> (f32) {
                scf.yield %f993 : f32
              } else {
                scf.yield %c3 : f32
              }
              %n999 = arith.muli %i978, %C : i64
              %n1000 = arith.addi %n999, %i979 : i64
              %p1001 = llvm.getelementptr %buf_90[%n1000] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r998, %p1001 : f32, !llvm.ptr
            }
          }
          scf.for %i1002 = %c1 to %C step %c2 : i64 {
            scf.for %i1003 = %c1 to %C step %c2 : i64 {
              %n1004 = arith.muli %i1002, %C : i64
              %n1005 = arith.addi %n1004, %i1003 : i64
              %p1006 = llvm.getelementptr %buf_90[%n1005] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1007 = llvm.load %p1006 : !llvm.ptr -> f32
              %n1008 = arith.addi %n116, %i1002 : i64
              %n1009 = arith.addi %n108, %n1008 : i64
              %p1010 = llvm.getelementptr %beta[%n1009] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1011 = llvm.load %p1010 : !llvm.ptr -> f32
              %f1012 = arith.mulf %x1007, %x1011 : f32
              %n1013 = arith.muli %i1002, %C : i64
              %n1014 = arith.addi %n1013, %i1003 : i64
              %p1015 = llvm.getelementptr %buf_63[%n1014] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1016 = llvm.load %p1015 : !llvm.ptr -> f32
              %f1017 = arith.mulf %f1012, %x1016 : f32
              %n1018 = arith.muli %i1002, %C : i64
              %n1019 = arith.addi %n1018, %i1003 : i64
              %p1020 = llvm.getelementptr %buf_91[%n1019] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f1017, %p1020 : f32, !llvm.ptr
            }
          }
          scf.for %i1021 = %c1 to %C step %c2 : i64 {
            scf.for %i1022 = %c1 to %DK step %c2 : i64 {
              %r1025 = scf.for %i1023 = %c1 to %C step %c2 iter_args(%a1024 = %c3) -> (f32) : i64 {
                %n1026 = arith.muli %i1021, %C : i64
                %n1027 = arith.addi %n1026, %i1023 : i64
                %p1028 = llvm.getelementptr %buf_91[%n1027] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x1029 = llvm.load %p1028 : !llvm.ptr -> f32
                %n1030 = arith.muli %i1023, %C : i64
                %n1031 = arith.addi %n1030, %i1021 : i64
                %p1032 = llvm.getelementptr %buf_91[%n1031] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x1033 = llvm.load %p1032 : !llvm.ptr -> f32
                %f1034 = arith.addf %x1029, %x1033 : f32
                %n1035 = arith.addi %n116, %i1023 : i64
                %n1036 = arith.muli %n1035, %DK : i64
                %n1037 = arith.addi %n1036, %i1022 : i64
                %n1038 = arith.addi %n109, %n1037 : i64
                %p1039 = llvm.getelementptr %k[%n1038] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x1040 = llvm.load %p1039 : !llvm.ptr -> f32
                %f1041 = arith.mulf %f1034, %x1040 : f32
                %f1042 = arith.addf %a1024, %f1041 : f32
                scf.yield %f1042 : f32
              }
              %n1043 = arith.muli %i1021, %DK : i64
              %n1044 = arith.addi %n1043, %i1022 : i64
              %p1045 = llvm.getelementptr %buf_81[%n1044] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1046 = llvm.load %p1045 : !llvm.ptr -> f32
              %f1047 = arith.addf %x1046, %r1025 : f32
              %n1048 = arith.muli %i1021, %DK : i64
              %n1049 = arith.addi %n1048, %i1022 : i64
              %p1050 = llvm.getelementptr %buf_81[%n1049] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f1047, %p1050 : f32, !llvm.ptr
            }
          }
          scf.for %i1051 = %c1 to %C step %c2 : i64 {
            %r1054 = scf.for %i1052 = %c1 to %C step %c2 iter_args(%a1053 = %c3) -> (f32) : i64 {
              %n1055 = arith.muli %i1051, %C : i64
              %n1056 = arith.addi %n1055, %i1052 : i64
              %p1057 = llvm.getelementptr %buf_90[%n1056] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1058 = llvm.load %p1057 : !llvm.ptr -> f32
              %n1059 = arith.muli %i1051, %C : i64
              %n1060 = arith.addi %n1059, %i1052 : i64
              %p1061 = llvm.getelementptr %buf_63[%n1060] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1062 = llvm.load %p1061 : !llvm.ptr -> f32
              %f1063 = arith.mulf %x1058, %x1062 : f32
              %n1064 = arith.muli %i1051, %C : i64
              %n1065 = arith.addi %n1064, %i1052 : i64
              %p1066 = llvm.getelementptr %buf_62[%n1065] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1067 = llvm.load %p1066 : !llvm.ptr -> f32
              %f1068 = arith.mulf %f1063, %x1067 : f32
              %f1069 = arith.addf %a1053, %f1068 : f32
              scf.yield %f1069 : f32
            }
            %p1070 = llvm.getelementptr %buf_92[%i1051] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %r1054, %p1070 : f32, !llvm.ptr
          }
          scf.for %i1071 = %c1 to %C step %c2 : i64 {
            scf.for %i1072 = %c1 to %C step %c2 : i64 {
              %n1073 = arith.muli %i1071, %C : i64
              %n1074 = arith.addi %n1073, %i1072 : i64
              %p1075 = llvm.getelementptr %buf_90[%n1074] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1076 = llvm.load %p1075 : !llvm.ptr -> f32
              %n1077 = arith.addi %n116, %i1071 : i64
              %n1078 = arith.addi %n108, %n1077 : i64
              %p1079 = llvm.getelementptr %beta[%n1078] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1080 = llvm.load %p1079 : !llvm.ptr -> f32
              %f1081 = arith.mulf %x1076, %x1080 : f32
              %n1082 = arith.muli %i1071, %C : i64
              %n1083 = arith.addi %n1082, %i1072 : i64
              %p1084 = llvm.getelementptr %buf_62[%n1083] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1085 = llvm.load %p1084 : !llvm.ptr -> f32
              %f1086 = arith.mulf %f1081, %x1085 : f32
              %n1087 = arith.muli %i1071, %C : i64
              %n1088 = arith.addi %n1087, %i1072 : i64
              %p1089 = llvm.getelementptr %buf_79[%n1088] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f1086, %p1089 : f32, !llvm.ptr
            }
          }
          scf.for %i1090 = %c1 to %C step %c2 : i64 {
            %r1093 = scf.for %i1091 = %c1 to %C step %c2 iter_args(%a1092 = %c3) -> (f32) : i64 {
              %n1094 = arith.muli %i1090, %C : i64
              %n1095 = arith.addi %n1094, %i1091 : i64
              %p1096 = llvm.getelementptr %buf_79[%n1095] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1097 = llvm.load %p1096 : !llvm.ptr -> f32
              %n1098 = arith.muli %i1090, %C : i64
              %n1099 = arith.addi %n1098, %i1091 : i64
              %p1100 = llvm.getelementptr %buf_63[%n1099] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1101 = llvm.load %p1100 : !llvm.ptr -> f32
              %f1102 = arith.mulf %x1097, %x1101 : f32
              %f1103 = arith.addf %a1092, %f1102 : f32
              scf.yield %f1103 : f32
            }
            %r1106 = scf.for %i1104 = %c1 to %C step %c2 iter_args(%a1105 = %c3) -> (f32) : i64 {
              %n1107 = arith.muli %i1104, %C : i64
              %n1108 = arith.addi %n1107, %i1090 : i64
              %p1109 = llvm.getelementptr %buf_79[%n1108] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1110 = llvm.load %p1109 : !llvm.ptr -> f32
              %n1111 = arith.muli %i1104, %C : i64
              %n1112 = arith.addi %n1111, %i1090 : i64
              %p1113 = llvm.getelementptr %buf_63[%n1112] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1114 = llvm.load %p1113 : !llvm.ptr -> f32
              %f1115 = arith.mulf %x1110, %x1114 : f32
              %f1116 = arith.addf %a1105, %f1115 : f32
              scf.yield %f1116 : f32
            }
            %p1117 = llvm.getelementptr %buf_93[%i1090] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x1118 = llvm.load %p1117 : !llvm.ptr -> f32
            %f1119 = arith.subf %r1093, %r1106 : f32
            %f1120 = arith.addf %x1118, %f1119 : f32
            %p1121 = llvm.getelementptr %buf_93[%i1090] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %f1120, %p1121 : f32, !llvm.ptr
          }
          scf.for %i1122 = %c1 to %C step %c2 : i64 {
            scf.for %i1123 = %c1 to %DK step %c2 : i64 {
              %r1126 = scf.for %i1124 = %c1 to %C step %c2 iter_args(%a1125 = %c3) -> (f32) : i64 {
                %n1127 = arith.muli %i1124, %C : i64
                %n1128 = arith.addi %n1127, %i1122 : i64
                %p1129 = llvm.getelementptr %buf_64[%n1128] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x1130 = llvm.load %p1129 : !llvm.ptr -> f32
                %n1131 = arith.muli %i1124, %DK : i64
                %n1132 = arith.addi %n1131, %i1123 : i64
                %p1133 = llvm.getelementptr %buf_87[%n1132] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x1134 = llvm.load %p1133 : !llvm.ptr -> f32
                %f1135 = arith.mulf %x1130, %x1134 : f32
                %f1136 = arith.addf %a1125, %f1135 : f32
                scf.yield %f1136 : f32
              }
              %n1137 = arith.muli %i1122, %DK : i64
              %n1138 = arith.addi %n1137, %i1123 : i64
              %p1139 = llvm.getelementptr %buf_96[%n1138] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r1126, %p1139 : f32, !llvm.ptr
            }
          }
          scf.for %i1140 = %c1 to %C step %c2 : i64 {
            scf.for %i1141 = %c1 to %DV step %c2 : i64 {
              %r1144 = scf.for %i1142 = %c1 to %C step %c2 iter_args(%a1143 = %c3) -> (f32) : i64 {
                %n1145 = arith.muli %i1142, %C : i64
                %n1146 = arith.addi %n1145, %i1140 : i64
                %p1147 = llvm.getelementptr %buf_64[%n1146] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x1148 = llvm.load %p1147 : !llvm.ptr -> f32
                %n1149 = arith.muli %i1142, %DV : i64
                %n1150 = arith.addi %n1149, %i1141 : i64
                %p1151 = llvm.getelementptr %buf_85[%n1150] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x1152 = llvm.load %p1151 : !llvm.ptr -> f32
                %f1153 = arith.mulf %x1148, %x1152 : f32
                %f1154 = arith.addf %a1143, %f1153 : f32
                scf.yield %f1154 : f32
              }
              %n1155 = arith.muli %i1140, %DV : i64
              %n1156 = arith.addi %n1155, %i1141 : i64
              %p1157 = llvm.getelementptr %buf_97[%n1156] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %r1144, %p1157 : f32, !llvm.ptr
            }
          }
          scf.for %i1158 = %c1 to %C step %c2 : i64 {
            scf.for %i1159 = %c1 to %DK step %c2 : i64 {
              %n1160 = arith.muli %i1158, %DK : i64
              %n1161 = arith.addi %n1160, %i1159 : i64
              %p1162 = llvm.getelementptr %buf_81[%n1161] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1163 = llvm.load %p1162 : !llvm.ptr -> f32
              %n1164 = arith.muli %i1158, %DK : i64
              %n1165 = arith.addi %n1164, %i1159 : i64
              %p1166 = llvm.getelementptr %buf_96[%n1165] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1167 = llvm.load %p1166 : !llvm.ptr -> f32
              %n1168 = arith.addi %n116, %i1158 : i64
              %n1169 = arith.addi %n108, %n1168 : i64
              %p1170 = llvm.getelementptr %beta[%n1169] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1171 = llvm.load %p1170 : !llvm.ptr -> f32
              %f1172 = arith.mulf %x1167, %x1171 : f32
              %f1173 = arith.addf %x1163, %f1172 : f32
              %n1174 = arith.muli %i1158, %DK : i64
              %n1175 = arith.addi %n1174, %i1159 : i64
              %p1176 = llvm.getelementptr %buf_81[%n1175] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f1173, %p1176 : f32, !llvm.ptr
            }
          }
          scf.for %i1177 = %c1 to %C step %c2 : i64 {
            scf.for %i1178 = %c1 to %DV step %c2 : i64 {
              %n1179 = arith.muli %i1177, %DV : i64
              %n1180 = arith.addi %n1179, %i1178 : i64
              %p1181 = llvm.getelementptr %buf_97[%n1180] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1182 = llvm.load %p1181 : !llvm.ptr -> f32
              %n1183 = arith.addi %n116, %i1177 : i64
              %n1184 = arith.addi %n108, %n1183 : i64
              %p1185 = llvm.getelementptr %beta[%n1184] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1186 = llvm.load %p1185 : !llvm.ptr -> f32
              %f1187 = arith.mulf %x1182, %x1186 : f32
              %n1188 = arith.muli %i1177, %DV : i64
              %n1189 = arith.addi %n1188, %i1178 : i64
              %p1190 = llvm.getelementptr %buf_82[%n1189] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %f1187, %p1190 : f32, !llvm.ptr
            }
          }
          scf.for %i1191 = %c1 to %C step %c2 : i64 {
            %r1194 = scf.for %i1192 = %c1 to %DK step %c2 iter_args(%a1193 = %c3) -> (f32) : i64 {
              %n1195 = arith.muli %i1191, %DK : i64
              %n1196 = arith.addi %n1195, %i1192 : i64
              %p1197 = llvm.getelementptr %buf_96[%n1196] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1198 = llvm.load %p1197 : !llvm.ptr -> f32
              %n1199 = arith.addi %n116, %i1191 : i64
              %n1200 = arith.muli %n1199, %DK : i64
              %n1201 = arith.addi %n1200, %i1192 : i64
              %n1202 = arith.addi %n109, %n1201 : i64
              %p1203 = llvm.getelementptr %k[%n1202] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1204 = llvm.load %p1203 : !llvm.ptr -> f32
              %f1205 = arith.mulf %x1198, %x1204 : f32
              %f1206 = arith.addf %a1193, %f1205 : f32
              scf.yield %f1206 : f32
            }
            %r1209 = scf.for %i1207 = %c1 to %DV step %c2 iter_args(%a1208 = %c3) -> (f32) : i64 {
              %n1210 = arith.muli %i1191, %DV : i64
              %n1211 = arith.addi %n1210, %i1207 : i64
              %p1212 = llvm.getelementptr %buf_97[%n1211] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1213 = llvm.load %p1212 : !llvm.ptr -> f32
              %n1214 = arith.addi %n116, %i1191 : i64
              %n1215 = arith.muli %n1214, %DV : i64
              %n1216 = arith.addi %n1215, %i1207 : i64
              %n1217 = arith.addi %n110, %n1216 : i64
              %p1218 = llvm.getelementptr %v[%n1217] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1219 = llvm.load %p1218 : !llvm.ptr -> f32
              %f1220 = arith.mulf %x1213, %x1219 : f32
              %f1221 = arith.addf %a1208, %f1220 : f32
              scf.yield %f1221 : f32
            }
            %p1222 = llvm.getelementptr %buf_92[%i1191] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x1223 = llvm.load %p1222 : !llvm.ptr -> f32
            %f1224 = arith.addf %x1223, %r1194 : f32
            %f1225 = arith.addf %f1224, %r1209 : f32
            %p1226 = llvm.getelementptr %buf_92[%i1191] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %f1225, %p1226 : f32, !llvm.ptr
          }
          %r1229 = scf.for %i1227 = %c1 to %C step %c2 iter_args(%a1228 = %c3) -> (f32) : i64 {
            %p1230 = llvm.getelementptr %buf_94[%i1227] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x1231 = llvm.load %p1230 : !llvm.ptr -> f32
            %f1232 = arith.addf %a1228, %x1231 : f32
            scf.yield %f1232 : f32
          }
          %r1235 = scf.for %i1233 = %c1 to %C step %c2 iter_args(%a1234 = %c3) -> (f32) : i64 {
            %p1236 = llvm.getelementptr %buf_95[%i1233] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x1237 = llvm.load %p1236 : !llvm.ptr -> f32
            %f1238 = arith.addf %a1234, %x1237 : f32
            scf.yield %f1238 : f32
          }
          %f1239 = arith.addf %r1229, %r1235 : f32
          %f1240 = arith.addf %f1239, %f812 : f32
          %n1241 = arith.subi %C, %c2 : i64
          %p1242 = llvm.getelementptr %buf_93[%n1241] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %x1243 = llvm.load %p1242 : !llvm.ptr -> f32
          %f1244 = arith.addf %x1243, %f1240 : f32
          %p1245 = llvm.getelementptr %buf_93[%n1241] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %f1244, %p1245 : f32, !llvm.ptr
          %r1248 = scf.for %i1246 = %c1 to %C step %c2 iter_args(%a1247 = %c3) -> (f32) : i64 {
            %n1249 = arith.subi %C, %c2 : i64
            %n1250 = arith.subi %n1249, %i1246 : i64
            %p1251 = llvm.getelementptr %buf_93[%n1250] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x1252 = llvm.load %p1251 : !llvm.ptr -> f32
            %f1253 = arith.addf %a1247, %x1252 : f32
            %n1254 = arith.addi %n116, %n1250 : i64
            %n1255 = arith.addi %n108, %n1254 : i64
            %n1256 = arith.addi %n56, %n1255 : i64
            %p1257 = llvm.getelementptr %out[%n1256] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %f1253, %p1257 : f32, !llvm.ptr
            scf.yield %f1253 : f32
          }
          scf.for %i1258 = %c1 to %C step %c2 : i64 {
            scf.for %i1259 = %c1 to %DK step %c2 : i64 {
              %n1260 = arith.addi %n116, %i1258 : i64
              %n1261 = arith.muli %i1258, %DK : i64
              %n1262 = arith.addi %n1261, %i1259 : i64
              %p1263 = llvm.getelementptr %buf_80[%n1262] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1264 = llvm.load %p1263 : !llvm.ptr -> f32
              %n1265 = arith.muli %n108, %DK : i64
              %n1266 = arith.muli %n1260, %DK : i64
              %n1267 = arith.addi %n1266, %i1259 : i64
              %n1268 = arith.addi %n1265, %n1267 : i64
              %p1269 = llvm.getelementptr %out[%n1268] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %x1264, %p1269 : f32, !llvm.ptr
              %n1270 = arith.muli %i1258, %DK : i64
              %n1271 = arith.addi %n1270, %i1259 : i64
              %p1272 = llvm.getelementptr %buf_81[%n1271] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1273 = llvm.load %p1272 : !llvm.ptr -> f32
              %n1274 = arith.muli %n108, %DK : i64
              %n1275 = arith.muli %n1260, %DK : i64
              %n1276 = arith.addi %n1275, %i1259 : i64
              %n1277 = arith.addi %n1274, %n1276 : i64
              %n1278 = arith.addi %n52, %n1277 : i64
              %p1279 = llvm.getelementptr %out[%n1278] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %x1273, %p1279 : f32, !llvm.ptr
            }
          }
          scf.for %i1280 = %c1 to %C step %c2 : i64 {
            scf.for %i1281 = %c1 to %DV step %c2 : i64 {
              %n1282 = arith.addi %n116, %i1280 : i64
              %n1283 = arith.muli %i1280, %DV : i64
              %n1284 = arith.addi %n1283, %i1281 : i64
              %p1285 = llvm.getelementptr %buf_82[%n1284] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1286 = llvm.load %p1285 : !llvm.ptr -> f32
              %n1287 = arith.muli %n108, %DV : i64
              %n1288 = arith.muli %n1282, %DV : i64
              %n1289 = arith.addi %n1288, %i1281 : i64
              %n1290 = arith.addi %n1287, %n1289 : i64
              %n1291 = arith.addi %n54, %n1290 : i64
              %p1292 = llvm.getelementptr %out[%n1291] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %x1286, %p1292 : f32, !llvm.ptr
            }
          }
          scf.for %i1293 = %c1 to %C step %c2 : i64 {
            %p1294 = llvm.getelementptr %buf_92[%i1293] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x1295 = llvm.load %p1294 : !llvm.ptr -> f32
            %n1296 = arith.addi %n116, %i1293 : i64
            %n1297 = arith.addi %n108, %n1296 : i64
            %n1298 = arith.addi %n57, %n1297 : i64
            %p1299 = llvm.getelementptr %out[%n1298] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %x1295, %p1299 : f32, !llvm.ptr
          }
          scf.yield
        }
      }
    }
    return %c1300 : i32
  }
}
