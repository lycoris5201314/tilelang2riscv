// Baseline (direct translation) of TileOps DeltaNetBwdOp on the ame_current target.
//
// Scalar FP32 reference for the ungated DeltaNet chunkwise backward: given do and the
// forward-saved S, Aw, Au, w, u, compute the autograd gradients of loss = sum(o * do)
// with the hand-written chunkwise formulas of tileops/kernels/deltanet/deltanet_bwd.py and
// compute_w_u_bwd.py (verified against torch autograd, worst error 4e-5 of the tolerance):
//   per chunk (parallel): v_new = u - w h ; attn = tril(q k^T) ; dv_p = attn^T do ;
//     d_attn = tril(do v_new^T) ; dq = do h^T + d_attn k ; dk_p = d_attn^T q ;
//     dh_loc = q^T do - w^T dv_p ; dw = -(dv_p h^T)
//   reverse scan c = NC-1..0: du_corr = k dh ; dk_corr = v_new dh^T ; dh = dh_loc[c] + dh - w^T (k dh)
//     du = dv_p + du_corr ; dw_t = dw - du_corr S[c]^T ; kb = beta k ; vb = beta v ;
//     dv = (Au^T du) beta ; dP = strict_lower(-(Aw^T ((dw_t kb^T) + (du vb^T)) Aw^T)) ;
//     dk = dk_p + dk_corr + (Aw^T dw_t) beta + (dP k) beta + dP^T kb ;
//     dbeta = sum_k (Aw^T dw_t) k + sum_v (Au^T du) v + sum_j (dP * (k k^T))_ij
// Each TileOps T.copy is a staging copy into a fixed-size alloca buffer and each T.gemm a
// plain i/j/k loop nest with flat runtime index arithmetic. No AME matrix state is used.
module {
  func.func @ame_deltanet_bwd(%do: !llvm.ptr, %q: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr, %beta: !llvm.ptr, %s_states: !llvm.ptr, %aw: !llvm.ptr, %au: !llvm.ptr, %w: !llvm.ptr, %u: !llvm.ptr, %out: !llvm.ptr, %b: i64, %h: i64, %s: i64, %dk: i64, %dv: i64, %c: i64) -> i32 {
    %c_1 = arith.constant 0 : i64
    %c_2 = arith.constant 1 : i64
    %minus_one = arith.constant -1 : i64
    %c_3 = arith.constant 0.0 : f32
    %c_4 = arith.constant 0 : i32
    %bh = arith.muli %b, %h : i64
    %nc = arith.divsi %s, %c : i64
    %bhs = arith.muli %bh, %s : i64
    %bhsk = arith.muli %bhs, %dk : i64
    %bhsv = arith.muli %bhs, %dv : i64
    %dkdv = arith.muli %dk, %dv : i64
    %cc = arith.muli %c, %c : i64
    %cdk = arith.muli %c, %dk : i64
    %cdv = arith.muli %c, %dv : i64
    %ncdkdv = arith.muli %nc, %dkdv : i64
    %np1 = arith.addi %nc, %c_2 : i64
    %np1dkdv = arith.muli %np1, %dkdv : i64
    %bhncdkdv = arith.muli %bh, %ncdkdv : i64
    %off_dk = arith.addi %bhsk, %c_1 : i64
    %off_dv = arith.addi %off_dk, %bhsk : i64
    %off_dbeta = arith.addi %off_dv, %bhsv : i64
    %c_5 = arith.constant -1.0 : f32
    %buf_6 = llvm.alloca %cdk x f32 : (i64) -> !llvm.ptr
    %buf_7 = llvm.alloca %cdk x f32 : (i64) -> !llvm.ptr
    %buf_8 = llvm.alloca %cdk x f32 : (i64) -> !llvm.ptr
    %buf_9 = llvm.alloca %cdv x f32 : (i64) -> !llvm.ptr
    %buf_10 = llvm.alloca %cdv x f32 : (i64) -> !llvm.ptr
    %buf_11 = llvm.alloca %c x f32 : (i64) -> !llvm.ptr
    %buf_12 = llvm.alloca %dkdv x f32 : (i64) -> !llvm.ptr
    %buf_13 = llvm.alloca %cdv x f32 : (i64) -> !llvm.ptr
    %buf_14 = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %buf_15 = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %buf_16 = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %buf_17 = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %buf_18 = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %buf_19 = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %buf_20 = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %buf_21 = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %buf_22 = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %buf_23 = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %buf_24 = llvm.alloca %cdv x f32 : (i64) -> !llvm.ptr
    %buf_25 = llvm.alloca %cdv x f32 : (i64) -> !llvm.ptr
    %buf_26 = llvm.alloca %cdv x f32 : (i64) -> !llvm.ptr
    %buf_27 = llvm.alloca %cdv x f32 : (i64) -> !llvm.ptr
    %buf_28 = llvm.alloca %cdv x f32 : (i64) -> !llvm.ptr
    %buf_29 = llvm.alloca %cdv x f32 : (i64) -> !llvm.ptr
    %buf_30 = llvm.alloca %cdv x f32 : (i64) -> !llvm.ptr
    %buf_31 = llvm.alloca %cdk x f32 : (i64) -> !llvm.ptr
    %buf_32 = llvm.alloca %cdk x f32 : (i64) -> !llvm.ptr
    %buf_33 = llvm.alloca %cdk x f32 : (i64) -> !llvm.ptr
    %buf_34 = llvm.alloca %cdk x f32 : (i64) -> !llvm.ptr
    %buf_35 = llvm.alloca %cdk x f32 : (i64) -> !llvm.ptr
    %buf_36 = llvm.alloca %cdk x f32 : (i64) -> !llvm.ptr
    %buf_37 = llvm.alloca %cdk x f32 : (i64) -> !llvm.ptr
    %buf_38 = llvm.alloca %dkdv x f32 : (i64) -> !llvm.ptr
    %buf_39 = llvm.alloca %dkdv x f32 : (i64) -> !llvm.ptr
    %buf_40 = llvm.alloca %dkdv x f32 : (i64) -> !llvm.ptr
    %buf_41 = llvm.alloca %c x f32 : (i64) -> !llvm.ptr
    %buf_42 = llvm.alloca %bhsv x f32 : (i64) -> !llvm.ptr
    %buf_43 = llvm.alloca %bhsk x f32 : (i64) -> !llvm.ptr
    %buf_44 = llvm.alloca %bhsk x f32 : (i64) -> !llvm.ptr
    %buf_45 = llvm.alloca %bhsv x f32 : (i64) -> !llvm.ptr
    %buf_46 = llvm.alloca %bhncdkdv x f32 : (i64) -> !llvm.ptr
    // ---- phase 1: per-chunk parallel gradients ----
    scf.for %bh_ = %c_1 to %bh step %c_2 : i64 {
        %bhS = arith.muli %bh_, %s : i64
        %bhD = arith.muli %bh_, %np1dkdv : i64
        %bhN = arith.muli %bh_, %ncdkdv : i64
        scf.for %ci = %c_1 to %nc step %c_2 : i64 {
            %t0_in = arith.muli %ci, %c : i64
            %t0 = arith.addi %bhS, %t0_in : i64
            %tk0 = arith.muli %t0, %dk : i64
            %tv0 = arith.muli %t0, %dv : i64
            %p_47 = llvm.getelementptr %q[%tk0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_48 = llvm.getelementptr %k[%tk0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_49 = llvm.getelementptr %w[%tk0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_50 = llvm.getelementptr %do[%tv0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_51 = llvm.getelementptr %u[%tv0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_52 = llvm.getelementptr %v[%tv0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_53 = llvm.getelementptr %beta[%t0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v_54 = arith.muli %t0, %c : i64
            %p_55 = llvm.getelementptr %aw[%v_54] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v_56 = arith.muli %t0, %c : i64
            %p_57 = llvm.getelementptr %au[%v_56] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_58 = llvm.getelementptr %buf_42[%tv0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_59 = llvm.getelementptr %buf_43[%tk0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_60 = llvm.getelementptr %buf_44[%tk0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_61 = llvm.getelementptr %buf_45[%tv0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_62 = llvm.getelementptr %out[%tk0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v_63 = arith.addi %off_dk, %tk0 : i64
            %p_64 = llvm.getelementptr %out[%v_63] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v_65 = arith.addi %off_dv, %tv0 : i64
            %p_66 = llvm.getelementptr %out[%v_65] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v_67 = arith.addi %off_dbeta, %t0 : i64
            %p_68 = llvm.getelementptr %out[%v_67] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %Sc_in = arith.muli %ci, %dkdv : i64
            %Sc = arith.addi %bhD, %Sc_in : i64
            %dhl_in = arith.muli %ci, %dkdv : i64
            %dhl = arith.addi %bhN, %dhl_in : i64
            %p_69 = llvm.getelementptr %s_states[%Sc] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_70 = llvm.getelementptr %buf_46[%dhl] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_71 = arith.muli %dk, %i : i64
                    %v_72 = arith.addi %v_71, %j : i64
                    %p_73 = llvm.getelementptr %p_47[%v_72] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_74 = llvm.load %p_73 : !llvm.ptr -> f32
                    %v_75 = arith.muli %dk, %i : i64
                    %v_76 = arith.addi %v_75, %j : i64
                    %p_77 = llvm.getelementptr %buf_6[%v_76] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_74, %p_77 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_78 = arith.muli %dk, %i : i64
                    %v_79 = arith.addi %v_78, %j : i64
                    %p_80 = llvm.getelementptr %p_48[%v_79] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_81 = llvm.load %p_80 : !llvm.ptr -> f32
                    %v_82 = arith.muli %dk, %i : i64
                    %v_83 = arith.addi %v_82, %j : i64
                    %p_84 = llvm.getelementptr %buf_7[%v_83] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_81, %p_84 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_85 = arith.muli %dk, %i : i64
                    %v_86 = arith.addi %v_85, %j : i64
                    %p_87 = llvm.getelementptr %p_49[%v_86] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_88 = llvm.load %p_87 : !llvm.ptr -> f32
                    %v_89 = arith.muli %dk, %i : i64
                    %v_90 = arith.addi %v_89, %j : i64
                    %p_91 = llvm.getelementptr %buf_8[%v_90] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_88, %p_91 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_92 = arith.muli %dv, %i : i64
                    %v_93 = arith.addi %v_92, %j : i64
                    %p_94 = llvm.getelementptr %p_51[%v_93] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_95 = llvm.load %p_94 : !llvm.ptr -> f32
                    %v_96 = arith.muli %dv, %i : i64
                    %v_97 = arith.addi %v_96, %j : i64
                    %p_98 = llvm.getelementptr %buf_9[%v_97] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_95, %p_98 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_99 = arith.muli %dv, %i : i64
                    %v_100 = arith.addi %v_99, %j : i64
                    %p_101 = llvm.getelementptr %p_50[%v_100] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_102 = llvm.load %p_101 : !llvm.ptr -> f32
                    %v_103 = arith.muli %dv, %i : i64
                    %v_104 = arith.addi %v_103, %j : i64
                    %p_105 = llvm.getelementptr %buf_10[%v_104] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_102, %p_105 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_106 = arith.muli %dv, %i : i64
                    %v_107 = arith.addi %v_106, %j : i64
                    %p_108 = llvm.getelementptr %p_52[%v_107] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_109 = llvm.load %p_108 : !llvm.ptr -> f32
                    %v_110 = arith.muli %dv, %i : i64
                    %v_111 = arith.addi %v_110, %j : i64
                    %p_112 = llvm.getelementptr %buf_29[%v_111] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_109, %p_112 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %dk step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_113 = arith.muli %dv, %i : i64
                    %v_114 = arith.addi %v_113, %j : i64
                    %p_115 = llvm.getelementptr %p_69[%v_114] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_116 = llvm.load %p_115 : !llvm.ptr -> f32
                    %v_117 = arith.muli %dv, %i : i64
                    %v_118 = arith.addi %v_117, %j : i64
                    %p_119 = llvm.getelementptr %buf_12[%v_118] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_116, %p_119 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %c step %c_2 : i64 {
                    %v_120 = arith.muli %c, %i : i64
                    %v_121 = arith.addi %v_120, %j : i64
                    %p_122 = llvm.getelementptr %p_55[%v_121] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_123 = llvm.load %p_122 : !llvm.ptr -> f32
                    %v_124 = arith.muli %c, %i : i64
                    %v_125 = arith.addi %v_124, %j : i64
                    %p_126 = llvm.getelementptr %buf_18[%v_125] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_123, %p_126 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %c step %c_2 : i64 {
                    %v_127 = arith.muli %c, %i : i64
                    %v_128 = arith.addi %v_127, %j : i64
                    %p_129 = llvm.getelementptr %p_57[%v_128] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_130 = llvm.load %p_129 : !llvm.ptr -> f32
                    %v_131 = arith.muli %c, %i : i64
                    %v_132 = arith.addi %v_131, %j : i64
                    %p_133 = llvm.getelementptr %buf_19[%v_132] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_130, %p_133 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                %p_134 = llvm.getelementptr %p_53[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_135 = llvm.load %p_134 : !llvm.ptr -> f32
                %p_136 = llvm.getelementptr %buf_11[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %x_135, %p_136 : f32, !llvm.ptr
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_137 = arith.muli %dv, %i : i64
                    %v_138 = arith.addi %v_137, %j : i64
                    %p_139 = llvm.getelementptr %buf_40[%v_138] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %dk step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_140 = arith.muli %dk, %i : i64
                        %v_141 = arith.addi %v_140, %kk : i64
                        %v_142 = arith.muli %dv, %kk : i64
                        %v_143 = arith.addi %v_142, %j : i64
                        %p_144 = llvm.getelementptr %buf_8[%v_141] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_145 = llvm.load %p_144 : !llvm.ptr -> f32
                        %p_146 = llvm.getelementptr %buf_12[%v_143] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_147 = llvm.load %p_146 : !llvm.ptr -> f32
                        %f_148 = arith.mulf %x_145, %x_147 : f32
                        %f_149 = arith.addf %a, %f_148 : f32
                        scf.yield %f_149 : f32
                    }
                    llvm.store %acc, %p_139 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %cdv step %c_2 : i64 {
                %p_150 = llvm.getelementptr %buf_9[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_151 = llvm.load %p_150 : !llvm.ptr -> f32
                %p_152 = llvm.getelementptr %buf_40[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_153 = llvm.load %p_152 : !llvm.ptr -> f32
                %f_154 = arith.subf %x_151, %x_153 : f32
                %p_155 = llvm.getelementptr %buf_13[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %f_154, %p_155 : f32, !llvm.ptr
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_156 = arith.muli %dv, %i : i64
                    %v_157 = arith.addi %v_156, %j : i64
                    %p_158 = llvm.getelementptr %buf_13[%v_157] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_159 = llvm.load %p_158 : !llvm.ptr -> f32
                    %v_160 = arith.muli %dv, %i : i64
                    %v_161 = arith.addi %v_160, %j : i64
                    %p_162 = llvm.getelementptr %p_58[%v_161] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_159, %p_162 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %c step %c_2 : i64 {
                    %v_163 = arith.muli %c, %i : i64
                    %v_164 = arith.addi %v_163, %j : i64
                    %p_165 = llvm.getelementptr %buf_14[%v_164] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %dk step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_166 = arith.muli %dk, %i : i64
                        %v_167 = arith.addi %v_166, %kk : i64
                        %v_168 = arith.muli %dk, %j : i64
                        %v_169 = arith.addi %v_168, %kk : i64
                        %p_170 = llvm.getelementptr %buf_6[%v_167] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_171 = llvm.load %p_170 : !llvm.ptr -> f32
                        %p_172 = llvm.getelementptr %buf_7[%v_169] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_173 = llvm.load %p_172 : !llvm.ptr -> f32
                        %f_174 = arith.mulf %x_171, %x_173 : f32
                        %f_175 = arith.addf %a, %f_174 : f32
                        scf.yield %f_175 : f32
                    }
                    llvm.store %acc, %p_165 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %c step %c_2 : i64 {
                    %v_176 = arith.muli %c, %i : i64
                    %v_177 = arith.addi %v_176, %j : i64
                    %p_178 = llvm.getelementptr %buf_14[%v_177] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_179 = llvm.load %p_178 : !llvm.ptr -> f32
                    %p_180 = arith.cmpi sle, %j, %i : i64
                    %s_181 = arith.select %p_180, %x_179, %c_3 : f32
                    llvm.store %s_181, %p_178 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_182 = arith.muli %dv, %i : i64
                    %v_183 = arith.addi %v_182, %j : i64
                    %p_184 = llvm.getelementptr %buf_24[%v_183] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %c step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_185 = arith.muli %c, %kk : i64
                        %v_186 = arith.addi %v_185, %i : i64
                        %v_187 = arith.muli %dv, %kk : i64
                        %v_188 = arith.addi %v_187, %j : i64
                        %p_189 = llvm.getelementptr %buf_14[%v_186] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_190 = llvm.load %p_189 : !llvm.ptr -> f32
                        %p_191 = llvm.getelementptr %buf_10[%v_188] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_192 = llvm.load %p_191 : !llvm.ptr -> f32
                        %f_193 = arith.mulf %x_190, %x_192 : f32
                        %f_194 = arith.addf %a, %f_193 : f32
                        scf.yield %f_194 : f32
                    }
                    llvm.store %acc, %p_184 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_195 = arith.muli %dv, %i : i64
                    %v_196 = arith.addi %v_195, %j : i64
                    %p_197 = llvm.getelementptr %buf_24[%v_196] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_198 = llvm.load %p_197 : !llvm.ptr -> f32
                    %v_199 = arith.muli %dv, %i : i64
                    %v_200 = arith.addi %v_199, %j : i64
                    %p_201 = llvm.getelementptr %p_61[%v_200] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_198, %p_201 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %c step %c_2 : i64 {
                    %v_202 = arith.muli %c, %i : i64
                    %v_203 = arith.addi %v_202, %j : i64
                    %p_204 = llvm.getelementptr %buf_15[%v_203] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %dv step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_205 = arith.muli %dv, %i : i64
                        %v_206 = arith.addi %v_205, %kk : i64
                        %v_207 = arith.muli %dv, %j : i64
                        %v_208 = arith.addi %v_207, %kk : i64
                        %p_209 = llvm.getelementptr %buf_10[%v_206] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_210 = llvm.load %p_209 : !llvm.ptr -> f32
                        %p_211 = llvm.getelementptr %buf_13[%v_208] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_212 = llvm.load %p_211 : !llvm.ptr -> f32
                        %f_213 = arith.mulf %x_210, %x_212 : f32
                        %f_214 = arith.addf %a, %f_213 : f32
                        scf.yield %f_214 : f32
                    }
                    llvm.store %acc, %p_204 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %c step %c_2 : i64 {
                    %v_215 = arith.muli %c, %i : i64
                    %v_216 = arith.addi %v_215, %j : i64
                    %p_217 = llvm.getelementptr %buf_15[%v_216] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_218 = llvm.load %p_217 : !llvm.ptr -> f32
                    %p_219 = arith.cmpi sle, %j, %i : i64
                    %s_220 = arith.select %p_219, %x_218, %c_3 : f32
                    llvm.store %s_220, %p_217 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_221 = arith.muli %dk, %i : i64
                    %v_222 = arith.addi %v_221, %j : i64
                    %p_223 = llvm.getelementptr %p_62[%v_222] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %dv step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_224 = arith.muli %dv, %i : i64
                        %v_225 = arith.addi %v_224, %kk : i64
                        %v_226 = arith.muli %dv, %j : i64
                        %v_227 = arith.addi %v_226, %kk : i64
                        %p_228 = llvm.getelementptr %buf_10[%v_225] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_229 = llvm.load %p_228 : !llvm.ptr -> f32
                        %p_230 = llvm.getelementptr %buf_12[%v_227] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_231 = llvm.load %p_230 : !llvm.ptr -> f32
                        %f_232 = arith.mulf %x_229, %x_231 : f32
                        %f_233 = arith.addf %a, %f_232 : f32
                        scf.yield %f_233 : f32
                    }
                    llvm.store %acc, %p_223 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_234 = arith.muli %dk, %i : i64
                    %v_235 = arith.addi %v_234, %j : i64
                    %p_236 = llvm.getelementptr %p_62[%v_235] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_237 = llvm.load %p_236 : !llvm.ptr -> f32
                    %acc = scf.for %kk = %c_1 to %c step %c_2 iter_args(%a = %x_237) -> f32 : i64 {
                        %v_238 = arith.muli %c, %i : i64
                        %v_239 = arith.addi %v_238, %kk : i64
                        %v_240 = arith.muli %dk, %kk : i64
                        %v_241 = arith.addi %v_240, %j : i64
                        %p_242 = llvm.getelementptr %buf_15[%v_239] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_243 = llvm.load %p_242 : !llvm.ptr -> f32
                        %p_244 = llvm.getelementptr %buf_7[%v_241] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_245 = llvm.load %p_244 : !llvm.ptr -> f32
                        %f_246 = arith.mulf %x_243, %x_245 : f32
                        %f_247 = arith.addf %a, %f_246 : f32
                        scf.yield %f_247 : f32
                    }
                    llvm.store %acc, %p_236 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_248 = arith.muli %dk, %i : i64
                    %v_249 = arith.addi %v_248, %j : i64
                    %p_250 = llvm.getelementptr %buf_31[%v_249] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %c step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_251 = arith.muli %c, %kk : i64
                        %v_252 = arith.addi %v_251, %i : i64
                        %v_253 = arith.muli %dk, %kk : i64
                        %v_254 = arith.addi %v_253, %j : i64
                        %p_255 = llvm.getelementptr %buf_15[%v_252] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_256 = llvm.load %p_255 : !llvm.ptr -> f32
                        %p_257 = llvm.getelementptr %buf_6[%v_254] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_258 = llvm.load %p_257 : !llvm.ptr -> f32
                        %f_259 = arith.mulf %x_256, %x_258 : f32
                        %f_260 = arith.addf %a, %f_259 : f32
                        scf.yield %f_260 : f32
                    }
                    llvm.store %acc, %p_250 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_261 = arith.muli %dk, %i : i64
                    %v_262 = arith.addi %v_261, %j : i64
                    %p_263 = llvm.getelementptr %buf_31[%v_262] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_264 = llvm.load %p_263 : !llvm.ptr -> f32
                    %v_265 = arith.muli %dk, %i : i64
                    %v_266 = arith.addi %v_265, %j : i64
                    %p_267 = llvm.getelementptr %p_59[%v_266] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_264, %p_267 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %dk step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_268 = arith.muli %dv, %i : i64
                    %v_269 = arith.addi %v_268, %j : i64
                    %p_270 = llvm.getelementptr %buf_39[%v_269] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %c step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_271 = arith.muli %dk, %kk : i64
                        %v_272 = arith.addi %v_271, %i : i64
                        %v_273 = arith.muli %dv, %kk : i64
                        %v_274 = arith.addi %v_273, %j : i64
                        %p_275 = llvm.getelementptr %buf_6[%v_272] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_276 = llvm.load %p_275 : !llvm.ptr -> f32
                        %p_277 = llvm.getelementptr %buf_10[%v_274] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_278 = llvm.load %p_277 : !llvm.ptr -> f32
                        %f_279 = arith.mulf %x_276, %x_278 : f32
                        %f_280 = arith.addf %a, %f_279 : f32
                        scf.yield %f_280 : f32
                    }
                    llvm.store %acc, %p_270 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %dk step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_281 = arith.muli %dv, %i : i64
                    %v_282 = arith.addi %v_281, %j : i64
                    %p_283 = llvm.getelementptr %buf_40[%v_282] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %c step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_284 = arith.muli %dk, %kk : i64
                        %v_285 = arith.addi %v_284, %i : i64
                        %v_286 = arith.muli %dv, %kk : i64
                        %v_287 = arith.addi %v_286, %j : i64
                        %p_288 = llvm.getelementptr %buf_8[%v_285] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_289 = llvm.load %p_288 : !llvm.ptr -> f32
                        %p_290 = llvm.getelementptr %buf_24[%v_287] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_291 = llvm.load %p_290 : !llvm.ptr -> f32
                        %f_292 = arith.mulf %x_289, %x_291 : f32
                        %f_293 = arith.addf %a, %f_292 : f32
                        scf.yield %f_293 : f32
                    }
                    llvm.store %acc, %p_283 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %dk step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_294 = arith.muli %dv, %i : i64
                    %v_295 = arith.addi %v_294, %j : i64
                    %p_296 = llvm.getelementptr %buf_39[%v_295] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_297 = llvm.load %p_296 : !llvm.ptr -> f32
                    %p_298 = llvm.getelementptr %buf_40[%v_295] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_299 = llvm.load %p_298 : !llvm.ptr -> f32
                    %f_300 = arith.mulf %x_299, %c_5 : f32
                    %f_301 = arith.addf %x_297, %f_300 : f32
                    %p_302 = llvm.getelementptr %buf_39[%v_295] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %f_301, %p_302 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %dk step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_303 = arith.muli %dv, %i : i64
                    %v_304 = arith.addi %v_303, %j : i64
                    %p_305 = llvm.getelementptr %buf_39[%v_304] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_306 = llvm.load %p_305 : !llvm.ptr -> f32
                    %v_307 = arith.muli %dv, %i : i64
                    %v_308 = arith.addi %v_307, %j : i64
                    %p_309 = llvm.getelementptr %p_70[%v_308] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_306, %p_309 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_310 = arith.muli %dk, %i : i64
                    %v_311 = arith.addi %v_310, %j : i64
                    %p_312 = llvm.getelementptr %buf_32[%v_311] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %dv step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_313 = arith.muli %dv, %i : i64
                        %v_314 = arith.addi %v_313, %kk : i64
                        %v_315 = arith.muli %dv, %j : i64
                        %v_316 = arith.addi %v_315, %kk : i64
                        %p_317 = llvm.getelementptr %buf_24[%v_314] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_318 = llvm.load %p_317 : !llvm.ptr -> f32
                        %p_319 = llvm.getelementptr %buf_12[%v_316] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_320 = llvm.load %p_319 : !llvm.ptr -> f32
                        %f_321 = arith.mulf %x_318, %x_320 : f32
                        %f_322 = arith.addf %a, %f_321 : f32
                        scf.yield %f_322 : f32
                    }
                    llvm.store %acc, %p_312 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %cdk step %c_2 : i64 {
                %p_323 = llvm.getelementptr %buf_32[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_324 = llvm.load %p_323 : !llvm.ptr -> f32
                %f_325 = arith.negf %x_324 : f32
                llvm.store %f_325, %p_323 : f32, !llvm.ptr
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_326 = arith.muli %dk, %i : i64
                    %v_327 = arith.addi %v_326, %j : i64
                    %p_328 = llvm.getelementptr %buf_32[%v_327] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_329 = llvm.load %p_328 : !llvm.ptr -> f32
                    %v_330 = arith.muli %dk, %i : i64
                    %v_331 = arith.addi %v_330, %j : i64
                    %p_332 = llvm.getelementptr %p_60[%v_331] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_329, %p_332 : f32, !llvm.ptr
                }
            }
        }
    }
    // ---- reverse dh scan + wu / A-inverse backward per chunk ----
    scf.for %bh_ = %c_1 to %bh step %c_2 : i64 {
        %bhS = arith.muli %bh_, %s : i64
        %bhD = arith.muli %bh_, %np1dkdv : i64
        %bhN = arith.muli %bh_, %ncdkdv : i64
        scf.for %i = %c_1 to %dkdv step %c_2 : i64 {
            %p_333 = llvm.getelementptr %buf_38[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %c_3, %p_333 : f32, !llvm.ptr
        }
        %ncm1 = arith.subi %nc, %c_2 : i64
        scf.for %t = %c_1 to %nc step %c_2 : i64 {
            %ci = arith.subi %ncm1, %t : i64
            %t0_in = arith.muli %ci, %c : i64
            %t0 = arith.addi %bhS, %t0_in : i64
            %tk0 = arith.muli %t0, %dk : i64
            %tv0 = arith.muli %t0, %dv : i64
            %p_334 = llvm.getelementptr %q[%tk0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_335 = llvm.getelementptr %k[%tk0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_336 = llvm.getelementptr %w[%tk0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_337 = llvm.getelementptr %do[%tv0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_338 = llvm.getelementptr %u[%tv0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_339 = llvm.getelementptr %v[%tv0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_340 = llvm.getelementptr %beta[%t0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v_341 = arith.muli %t0, %c : i64
            %p_342 = llvm.getelementptr %aw[%v_341] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v_343 = arith.muli %t0, %c : i64
            %p_344 = llvm.getelementptr %au[%v_343] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_345 = llvm.getelementptr %buf_42[%tv0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_346 = llvm.getelementptr %buf_43[%tk0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_347 = llvm.getelementptr %buf_44[%tk0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_348 = llvm.getelementptr %buf_45[%tv0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_349 = llvm.getelementptr %out[%tk0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v_350 = arith.addi %off_dk, %tk0 : i64
            %p_351 = llvm.getelementptr %out[%v_350] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v_352 = arith.addi %off_dv, %tv0 : i64
            %p_353 = llvm.getelementptr %out[%v_352] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %v_354 = arith.addi %off_dbeta, %t0 : i64
            %p_355 = llvm.getelementptr %out[%v_354] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %Sc_in = arith.muli %ci, %dkdv : i64
            %Sc = arith.addi %bhD, %Sc_in : i64
            %dhl_in = arith.muli %ci, %dkdv : i64
            %dhl = arith.addi %bhN, %dhl_in : i64
            %p_356 = llvm.getelementptr %s_states[%Sc] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %p_357 = llvm.getelementptr %buf_46[%dhl] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_358 = arith.muli %dk, %i : i64
                    %v_359 = arith.addi %v_358, %j : i64
                    %p_360 = llvm.getelementptr %p_335[%v_359] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_361 = llvm.load %p_360 : !llvm.ptr -> f32
                    %v_362 = arith.muli %dk, %i : i64
                    %v_363 = arith.addi %v_362, %j : i64
                    %p_364 = llvm.getelementptr %buf_7[%v_363] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_361, %p_364 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_365 = arith.muli %dk, %i : i64
                    %v_366 = arith.addi %v_365, %j : i64
                    %p_367 = llvm.getelementptr %p_336[%v_366] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_368 = llvm.load %p_367 : !llvm.ptr -> f32
                    %v_369 = arith.muli %dk, %i : i64
                    %v_370 = arith.addi %v_369, %j : i64
                    %p_371 = llvm.getelementptr %buf_8[%v_370] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_368, %p_371 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_372 = arith.muli %dv, %i : i64
                    %v_373 = arith.addi %v_372, %j : i64
                    %p_374 = llvm.getelementptr %p_339[%v_373] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_375 = llvm.load %p_374 : !llvm.ptr -> f32
                    %v_376 = arith.muli %dv, %i : i64
                    %v_377 = arith.addi %v_376, %j : i64
                    %p_378 = llvm.getelementptr %buf_29[%v_377] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_375, %p_378 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_379 = arith.muli %dv, %i : i64
                    %v_380 = arith.addi %v_379, %j : i64
                    %p_381 = llvm.getelementptr %p_345[%v_380] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_382 = llvm.load %p_381 : !llvm.ptr -> f32
                    %v_383 = arith.muli %dv, %i : i64
                    %v_384 = arith.addi %v_383, %j : i64
                    %p_385 = llvm.getelementptr %buf_13[%v_384] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_382, %p_385 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %dk step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_386 = arith.muli %dv, %i : i64
                    %v_387 = arith.addi %v_386, %j : i64
                    %p_388 = llvm.getelementptr %p_357[%v_387] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_389 = llvm.load %p_388 : !llvm.ptr -> f32
                    %v_390 = arith.muli %dv, %i : i64
                    %v_391 = arith.addi %v_390, %j : i64
                    %p_392 = llvm.getelementptr %buf_39[%v_391] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_389, %p_392 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %dk step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_393 = arith.muli %dv, %i : i64
                    %v_394 = arith.addi %v_393, %j : i64
                    %p_395 = llvm.getelementptr %p_356[%v_394] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_396 = llvm.load %p_395 : !llvm.ptr -> f32
                    %v_397 = arith.muli %dv, %i : i64
                    %v_398 = arith.addi %v_397, %j : i64
                    %p_399 = llvm.getelementptr %buf_12[%v_398] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_396, %p_399 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %c step %c_2 : i64 {
                    %v_400 = arith.muli %c, %i : i64
                    %v_401 = arith.addi %v_400, %j : i64
                    %p_402 = llvm.getelementptr %p_342[%v_401] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_403 = llvm.load %p_402 : !llvm.ptr -> f32
                    %v_404 = arith.muli %c, %i : i64
                    %v_405 = arith.addi %v_404, %j : i64
                    %p_406 = llvm.getelementptr %buf_18[%v_405] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_403, %p_406 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %c step %c_2 : i64 {
                    %v_407 = arith.muli %c, %i : i64
                    %v_408 = arith.addi %v_407, %j : i64
                    %p_409 = llvm.getelementptr %p_344[%v_408] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_410 = llvm.load %p_409 : !llvm.ptr -> f32
                    %v_411 = arith.muli %c, %i : i64
                    %v_412 = arith.addi %v_411, %j : i64
                    %p_413 = llvm.getelementptr %buf_19[%v_412] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_410, %p_413 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_414 = arith.muli %dk, %i : i64
                    %v_415 = arith.addi %v_414, %j : i64
                    %p_416 = llvm.getelementptr %p_347[%v_415] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_417 = llvm.load %p_416 : !llvm.ptr -> f32
                    %v_418 = arith.muli %dk, %i : i64
                    %v_419 = arith.addi %v_418, %j : i64
                    %p_420 = llvm.getelementptr %buf_32[%v_419] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_417, %p_420 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_421 = arith.muli %dv, %i : i64
                    %v_422 = arith.addi %v_421, %j : i64
                    %p_423 = llvm.getelementptr %p_348[%v_422] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_424 = llvm.load %p_423 : !llvm.ptr -> f32
                    %v_425 = arith.muli %dv, %i : i64
                    %v_426 = arith.addi %v_425, %j : i64
                    %p_427 = llvm.getelementptr %buf_24[%v_426] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_424, %p_427 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_428 = arith.muli %dk, %i : i64
                    %v_429 = arith.addi %v_428, %j : i64
                    %p_430 = llvm.getelementptr %p_346[%v_429] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_431 = llvm.load %p_430 : !llvm.ptr -> f32
                    %v_432 = arith.muli %dk, %i : i64
                    %v_433 = arith.addi %v_432, %j : i64
                    %p_434 = llvm.getelementptr %buf_31[%v_433] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_431, %p_434 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                %p_435 = llvm.getelementptr %p_340[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_436 = llvm.load %p_435 : !llvm.ptr -> f32
                %p_437 = llvm.getelementptr %buf_11[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %x_436, %p_437 : f32, !llvm.ptr
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_438 = arith.muli %dv, %i : i64
                    %v_439 = arith.addi %v_438, %j : i64
                    %p_440 = llvm.getelementptr %buf_25[%v_439] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %dk step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_441 = arith.muli %dk, %i : i64
                        %v_442 = arith.addi %v_441, %kk : i64
                        %v_443 = arith.muli %dv, %kk : i64
                        %v_444 = arith.addi %v_443, %j : i64
                        %p_445 = llvm.getelementptr %buf_7[%v_442] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_446 = llvm.load %p_445 : !llvm.ptr -> f32
                        %p_447 = llvm.getelementptr %buf_38[%v_444] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_448 = llvm.load %p_447 : !llvm.ptr -> f32
                        %f_449 = arith.mulf %x_446, %x_448 : f32
                        %f_450 = arith.addf %a, %f_449 : f32
                        scf.yield %f_450 : f32
                    }
                    llvm.store %acc, %p_440 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_451 = arith.muli %dk, %i : i64
                    %v_452 = arith.addi %v_451, %j : i64
                    %p_453 = llvm.getelementptr %buf_33[%v_452] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %dv step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_454 = arith.muli %dv, %i : i64
                        %v_455 = arith.addi %v_454, %kk : i64
                        %v_456 = arith.muli %dv, %j : i64
                        %v_457 = arith.addi %v_456, %kk : i64
                        %p_458 = llvm.getelementptr %buf_13[%v_455] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_459 = llvm.load %p_458 : !llvm.ptr -> f32
                        %p_460 = llvm.getelementptr %buf_38[%v_457] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_461 = llvm.load %p_460 : !llvm.ptr -> f32
                        %f_462 = arith.mulf %x_459, %x_461 : f32
                        %f_463 = arith.addf %a, %f_462 : f32
                        scf.yield %f_463 : f32
                    }
                    llvm.store %acc, %p_453 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %dk step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_464 = arith.muli %dv, %i : i64
                    %v_465 = arith.addi %v_464, %j : i64
                    %p_466 = llvm.getelementptr %buf_40[%v_465] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %c step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_467 = arith.muli %dk, %kk : i64
                        %v_468 = arith.addi %v_467, %i : i64
                        %v_469 = arith.muli %dv, %kk : i64
                        %v_470 = arith.addi %v_469, %j : i64
                        %p_471 = llvm.getelementptr %buf_8[%v_468] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_472 = llvm.load %p_471 : !llvm.ptr -> f32
                        %p_473 = llvm.getelementptr %buf_25[%v_470] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_474 = llvm.load %p_473 : !llvm.ptr -> f32
                        %f_475 = arith.mulf %x_472, %x_474 : f32
                        %f_476 = arith.addf %a, %f_475 : f32
                        scf.yield %f_476 : f32
                    }
                    llvm.store %acc, %p_466 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %dkdv step %c_2 : i64 {
                %p_477 = llvm.getelementptr %buf_38[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p_478 = llvm.getelementptr %buf_39[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_479 = llvm.load %p_478 : !llvm.ptr -> f32
                %x_480 = llvm.load %p_477 : !llvm.ptr -> f32
                %f_481 = arith.addf %x_479, %x_480 : f32
                %p_482 = llvm.getelementptr %buf_40[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_483 = llvm.load %p_482 : !llvm.ptr -> f32
                %f_484 = arith.subf %f_481, %x_483 : f32
                llvm.store %f_484, %p_477 : f32, !llvm.ptr
            }
            scf.for %i = %c_1 to %cdv step %c_2 : i64 {
                %p_485 = llvm.getelementptr %buf_24[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_486 = llvm.load %p_485 : !llvm.ptr -> f32
                %p_487 = llvm.getelementptr %buf_25[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_488 = llvm.load %p_487 : !llvm.ptr -> f32
                %f_489 = arith.addf %x_486, %x_488 : f32
                %p_490 = llvm.getelementptr %buf_26[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %f_489, %p_490 : f32, !llvm.ptr
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_491 = arith.muli %dk, %i : i64
                    %v_492 = arith.addi %v_491, %j : i64
                    %p_493 = llvm.getelementptr %buf_35[%v_492] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %dv step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_494 = arith.muli %dv, %i : i64
                        %v_495 = arith.addi %v_494, %kk : i64
                        %v_496 = arith.muli %dv, %j : i64
                        %v_497 = arith.addi %v_496, %kk : i64
                        %p_498 = llvm.getelementptr %buf_25[%v_495] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_499 = llvm.load %p_498 : !llvm.ptr -> f32
                        %p_500 = llvm.getelementptr %buf_12[%v_497] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_501 = llvm.load %p_500 : !llvm.ptr -> f32
                        %f_502 = arith.mulf %x_499, %x_501 : f32
                        %f_503 = arith.addf %a, %f_502 : f32
                        scf.yield %f_503 : f32
                    }
                    llvm.store %acc, %p_493 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %cdk step %c_2 : i64 {
                %p_504 = llvm.getelementptr %buf_32[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_505 = llvm.load %p_504 : !llvm.ptr -> f32
                %p_506 = llvm.getelementptr %buf_35[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_507 = llvm.load %p_506 : !llvm.ptr -> f32
                %f_508 = arith.subf %x_505, %x_507 : f32
                %p_509 = llvm.getelementptr %buf_35[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %f_508, %p_509 : f32, !llvm.ptr
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                %p_510 = llvm.getelementptr %buf_11[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_511 = llvm.load %p_510 : !llvm.ptr -> f32
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_512 = arith.muli %dk, %i : i64
                    %v_513 = arith.addi %v_512, %j : i64
                    %p_514 = llvm.getelementptr %buf_7[%v_513] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_515 = llvm.load %p_514 : !llvm.ptr -> f32
                    %f_516 = arith.mulf %x_515, %x_511 : f32
                    %p_517 = llvm.getelementptr %buf_36[%v_513] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %f_516, %p_517 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                %p_518 = llvm.getelementptr %buf_11[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_519 = llvm.load %p_518 : !llvm.ptr -> f32
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_520 = arith.muli %dv, %i : i64
                    %v_521 = arith.addi %v_520, %j : i64
                    %p_522 = llvm.getelementptr %buf_29[%v_521] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_523 = llvm.load %p_522 : !llvm.ptr -> f32
                    %f_524 = arith.mulf %x_523, %x_519 : f32
                    %p_525 = llvm.getelementptr %buf_28[%v_521] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %f_524, %p_525 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %c step %c_2 : i64 {
                    %v_526 = arith.muli %c, %i : i64
                    %v_527 = arith.addi %v_526, %j : i64
                    %p_528 = llvm.getelementptr %buf_20[%v_527] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %dk step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_529 = arith.muli %dk, %i : i64
                        %v_530 = arith.addi %v_529, %kk : i64
                        %v_531 = arith.muli %dk, %j : i64
                        %v_532 = arith.addi %v_531, %kk : i64
                        %p_533 = llvm.getelementptr %buf_35[%v_530] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_534 = llvm.load %p_533 : !llvm.ptr -> f32
                        %p_535 = llvm.getelementptr %buf_36[%v_532] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_536 = llvm.load %p_535 : !llvm.ptr -> f32
                        %f_537 = arith.mulf %x_534, %x_536 : f32
                        %f_538 = arith.addf %a, %f_537 : f32
                        scf.yield %f_538 : f32
                    }
                    llvm.store %acc, %p_528 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %c step %c_2 : i64 {
                    %v_539 = arith.muli %c, %i : i64
                    %v_540 = arith.addi %v_539, %j : i64
                    %p_541 = llvm.getelementptr %buf_21[%v_540] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %dv step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_542 = arith.muli %dv, %i : i64
                        %v_543 = arith.addi %v_542, %kk : i64
                        %v_544 = arith.muli %dv, %j : i64
                        %v_545 = arith.addi %v_544, %kk : i64
                        %p_546 = llvm.getelementptr %buf_26[%v_543] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_547 = llvm.load %p_546 : !llvm.ptr -> f32
                        %p_548 = llvm.getelementptr %buf_28[%v_545] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_549 = llvm.load %p_548 : !llvm.ptr -> f32
                        %f_550 = arith.mulf %x_547, %x_549 : f32
                        %f_551 = arith.addf %a, %f_550 : f32
                        scf.yield %f_551 : f32
                    }
                    llvm.store %acc, %p_541 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %cc step %c_2 : i64 {
                %p_552 = llvm.getelementptr %buf_20[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_553 = llvm.load %p_552 : !llvm.ptr -> f32
                %p_554 = llvm.getelementptr %buf_21[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_555 = llvm.load %p_554 : !llvm.ptr -> f32
                %f_556 = arith.addf %x_553, %x_555 : f32
                %p_557 = llvm.getelementptr %buf_22[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                llvm.store %f_556, %p_557 : f32, !llvm.ptr
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_558 = arith.muli %dk, %i : i64
                    %v_559 = arith.addi %v_558, %j : i64
                    %p_560 = llvm.getelementptr %buf_34[%v_559] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %c step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_561 = arith.muli %c, %kk : i64
                        %v_562 = arith.addi %v_561, %i : i64
                        %v_563 = arith.muli %dk, %kk : i64
                        %v_564 = arith.addi %v_563, %j : i64
                        %p_565 = llvm.getelementptr %buf_18[%v_562] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_566 = llvm.load %p_565 : !llvm.ptr -> f32
                        %p_567 = llvm.getelementptr %buf_35[%v_564] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_568 = llvm.load %p_567 : !llvm.ptr -> f32
                        %f_569 = arith.mulf %x_566, %x_568 : f32
                        %f_570 = arith.addf %a, %f_569 : f32
                        scf.yield %f_570 : f32
                    }
                    llvm.store %acc, %p_560 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_571 = arith.muli %dv, %i : i64
                    %v_572 = arith.addi %v_571, %j : i64
                    %p_573 = llvm.getelementptr %buf_27[%v_572] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %c step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_574 = arith.muli %c, %kk : i64
                        %v_575 = arith.addi %v_574, %i : i64
                        %v_576 = arith.muli %dv, %kk : i64
                        %v_577 = arith.addi %v_576, %j : i64
                        %p_578 = llvm.getelementptr %buf_19[%v_575] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_579 = llvm.load %p_578 : !llvm.ptr -> f32
                        %p_580 = llvm.getelementptr %buf_26[%v_577] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_581 = llvm.load %p_580 : !llvm.ptr -> f32
                        %f_582 = arith.mulf %x_579, %x_581 : f32
                        %f_583 = arith.addf %a, %f_582 : f32
                        scf.yield %f_583 : f32
                    }
                    llvm.store %acc, %p_573 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                %p_584 = llvm.getelementptr %buf_11[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_585 = llvm.load %p_584 : !llvm.ptr -> f32
                scf.for %j = %c_1 to %dv step %c_2 : i64 {
                    %v_586 = arith.muli %dv, %i : i64
                    %v_587 = arith.addi %v_586, %j : i64
                    %p_588 = llvm.getelementptr %buf_27[%v_587] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_589 = llvm.load %p_588 : !llvm.ptr -> f32
                    %f_590 = arith.mulf %x_589, %x_585 : f32
                    %p_591 = llvm.getelementptr %p_353[%v_587] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %f_590, %p_591 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                %p_592 = llvm.getelementptr %buf_41[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %acc = scf.for %j = %c_1 to %dk step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                    %v_593 = arith.muli %dk, %i : i64
                    %v_594 = arith.addi %v_593, %j : i64
                    %p_595 = llvm.getelementptr %buf_34[%v_594] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_596 = llvm.load %p_595 : !llvm.ptr -> f32
                    %p_597 = llvm.getelementptr %buf_7[%v_594] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_598 = llvm.load %p_597 : !llvm.ptr -> f32
                    %f_599 = arith.mulf %x_596, %x_598 : f32
                    %f_600 = arith.addf %a, %f_599 : f32
                    scf.yield %f_600 : f32
                }
                llvm.store %acc, %p_592 : f32, !llvm.ptr
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                %p_601 = llvm.getelementptr %buf_41[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_602 = llvm.load %p_601 : !llvm.ptr -> f32
                %acc = scf.for %j = %c_1 to %dv step %c_2 iter_args(%a = %x_602) -> f32 : i64 {
                    %v_603 = arith.muli %dv, %i : i64
                    %v_604 = arith.addi %v_603, %j : i64
                    %p_605 = llvm.getelementptr %buf_27[%v_604] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_606 = llvm.load %p_605 : !llvm.ptr -> f32
                    %v_607 = arith.muli %dv, %i : i64
                    %v_608 = arith.addi %v_607, %j : i64
                    %p_609 = llvm.getelementptr %buf_29[%v_608] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_610 = llvm.load %p_609 : !llvm.ptr -> f32
                    %f_611 = arith.mulf %x_606, %x_610 : f32
                    %f_612 = arith.addf %a, %f_611 : f32
                    scf.yield %f_612 : f32
                }
                llvm.store %acc, %p_601 : f32, !llvm.ptr
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %c step %c_2 : i64 {
                    %v_613 = arith.muli %c, %i : i64
                    %v_614 = arith.addi %v_613, %j : i64
                    %p_615 = llvm.getelementptr %buf_23[%v_614] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %c step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_616 = arith.muli %c, %i : i64
                        %v_617 = arith.addi %v_616, %kk : i64
                        %v_618 = arith.muli %c, %j : i64
                        %v_619 = arith.addi %v_618, %kk : i64
                        %p_620 = llvm.getelementptr %buf_22[%v_617] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_621 = llvm.load %p_620 : !llvm.ptr -> f32
                        %p_622 = llvm.getelementptr %buf_18[%v_619] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_623 = llvm.load %p_622 : !llvm.ptr -> f32
                        %f_624 = arith.mulf %x_621, %x_623 : f32
                        %f_625 = arith.addf %a, %f_624 : f32
                        scf.yield %f_625 : f32
                    }
                    llvm.store %acc, %p_615 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %c step %c_2 : i64 {
                    %v_626 = arith.muli %c, %i : i64
                    %v_627 = arith.addi %v_626, %j : i64
                    %p_628 = llvm.getelementptr %buf_16[%v_627] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %c step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_629 = arith.muli %c, %kk : i64
                        %v_630 = arith.addi %v_629, %i : i64
                        %v_631 = arith.muli %c, %kk : i64
                        %v_632 = arith.addi %v_631, %j : i64
                        %p_633 = llvm.getelementptr %buf_18[%v_630] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_634 = llvm.load %p_633 : !llvm.ptr -> f32
                        %p_635 = llvm.getelementptr %buf_23[%v_632] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_636 = llvm.load %p_635 : !llvm.ptr -> f32
                        %f_637 = arith.mulf %x_634, %x_636 : f32
                        %f_638 = arith.addf %a, %f_637 : f32
                        scf.yield %f_638 : f32
                    }
                    llvm.store %acc, %p_628 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %c step %c_2 : i64 {
                    %v_639 = arith.muli %c, %i : i64
                    %v_640 = arith.addi %v_639, %j : i64
                    %p_641 = llvm.getelementptr %buf_16[%v_640] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_642 = llvm.load %p_641 : !llvm.ptr -> f32
                    %f_643 = arith.mulf %x_642, %c_5 : f32
                    %v_644 = arith.addi %i, %minus_one : i64
                    %p_645 = arith.cmpi sle, %j, %v_644 : i64
                    %s_646 = arith.select %p_645, %f_643, %c_3 : f32
                    llvm.store %s_646, %p_641 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_647 = arith.muli %dk, %i : i64
                    %v_648 = arith.addi %v_647, %j : i64
                    %p_649 = llvm.getelementptr %buf_37[%v_648] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %c step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_650 = arith.muli %c, %i : i64
                        %v_651 = arith.addi %v_650, %kk : i64
                        %v_652 = arith.muli %dk, %kk : i64
                        %v_653 = arith.addi %v_652, %j : i64
                        %p_654 = llvm.getelementptr %buf_16[%v_651] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_655 = llvm.load %p_654 : !llvm.ptr -> f32
                        %p_656 = llvm.getelementptr %buf_7[%v_653] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_657 = llvm.load %p_656 : !llvm.ptr -> f32
                        %f_658 = arith.mulf %x_655, %x_657 : f32
                        %f_659 = arith.addf %a, %f_658 : f32
                        scf.yield %f_659 : f32
                    }
                    llvm.store %acc, %p_649 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                %p_660 = llvm.getelementptr %buf_11[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_661 = llvm.load %p_660 : !llvm.ptr -> f32
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_662 = arith.muli %dk, %i : i64
                    %v_663 = arith.addi %v_662, %j : i64
                    %p_664 = llvm.getelementptr %buf_37[%v_663] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_665 = llvm.load %p_664 : !llvm.ptr -> f32
                    %f_666 = arith.mulf %x_665, %x_661 : f32
                    llvm.store %f_666, %p_664 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_667 = arith.muli %dk, %i : i64
                    %v_668 = arith.addi %v_667, %j : i64
                    %p_669 = llvm.getelementptr %buf_37[%v_668] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_670 = llvm.load %p_669 : !llvm.ptr -> f32
                    %acc = scf.for %kk = %c_1 to %c step %c_2 iter_args(%a = %x_670) -> f32 : i64 {
                        %v_671 = arith.muli %c, %kk : i64
                        %v_672 = arith.addi %v_671, %i : i64
                        %v_673 = arith.muli %dk, %kk : i64
                        %v_674 = arith.addi %v_673, %j : i64
                        %p_675 = llvm.getelementptr %buf_16[%v_672] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_676 = llvm.load %p_675 : !llvm.ptr -> f32
                        %p_677 = llvm.getelementptr %buf_36[%v_674] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_678 = llvm.load %p_677 : !llvm.ptr -> f32
                        %f_679 = arith.mulf %x_676, %x_678 : f32
                        %f_680 = arith.addf %a, %f_679 : f32
                        scf.yield %f_680 : f32
                    }
                    llvm.store %acc, %p_669 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_681 = arith.muli %dk, %i : i64
                    %v_682 = arith.addi %v_681, %j : i64
                    %p_683 = llvm.getelementptr %buf_31[%v_682] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_684 = llvm.load %p_683 : !llvm.ptr -> f32
                    %v_685 = arith.muli %dk, %i : i64
                    %v_686 = arith.addi %v_685, %j : i64
                    %p_687 = llvm.getelementptr %p_351[%v_686] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %x_684, %p_687 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_688 = arith.muli %dk, %i : i64
                    %v_689 = arith.addi %v_688, %j : i64
                    %p_690 = llvm.getelementptr %p_351[%v_689] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_691 = llvm.load %p_690 : !llvm.ptr -> f32
                    %p_692 = llvm.getelementptr %buf_33[%v_689] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_693 = llvm.load %p_692 : !llvm.ptr -> f32
                    %f_694 = arith.addf %x_691, %x_693 : f32
                    %p_695 = llvm.getelementptr %p_351[%v_689] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %f_694, %p_695 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                %p_696 = llvm.getelementptr %buf_11[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_697 = llvm.load %p_696 : !llvm.ptr -> f32
                scf.for %j = %c_1 to %dk step %c_2 : i64 {
                    %v_698 = arith.muli %dk, %i : i64
                    %v_699 = arith.addi %v_698, %j : i64
                    %p_700 = llvm.getelementptr %p_351[%v_699] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_701 = llvm.load %p_700 : !llvm.ptr -> f32
                    %p_702 = llvm.getelementptr %buf_34[%v_699] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_703 = llvm.load %p_702 : !llvm.ptr -> f32
                    %f_704 = arith.mulf %x_703, %x_697 : f32
                    %f_705 = arith.addf %x_701, %f_704 : f32
                    %p_706 = llvm.getelementptr %buf_37[%v_699] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_707 = llvm.load %p_706 : !llvm.ptr -> f32
                    %f_708 = arith.addf %f_705, %x_707 : f32
                    %p_709 = llvm.getelementptr %p_351[%v_699] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    llvm.store %f_708, %p_709 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                scf.for %j = %c_1 to %c step %c_2 : i64 {
                    %v_710 = arith.muli %c, %i : i64
                    %v_711 = arith.addi %v_710, %j : i64
                    %p_712 = llvm.getelementptr %buf_17[%v_711] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %acc = scf.for %kk = %c_1 to %dk step %c_2 iter_args(%a = %c_3) -> f32 : i64 {
                        %v_713 = arith.muli %dk, %i : i64
                        %v_714 = arith.addi %v_713, %kk : i64
                        %v_715 = arith.muli %dk, %j : i64
                        %v_716 = arith.addi %v_715, %kk : i64
                        %p_717 = llvm.getelementptr %buf_7[%v_714] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_718 = llvm.load %p_717 : !llvm.ptr -> f32
                        %p_719 = llvm.getelementptr %buf_7[%v_716] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %x_720 = llvm.load %p_719 : !llvm.ptr -> f32
                        %f_721 = arith.mulf %x_718, %x_720 : f32
                        %f_722 = arith.addf %a, %f_721 : f32
                        scf.yield %f_722 : f32
                    }
                    llvm.store %acc, %p_712 : f32, !llvm.ptr
                }
            }
            scf.for %i = %c_1 to %c step %c_2 : i64 {
                %p_723 = llvm.getelementptr %p_355[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %p_724 = llvm.getelementptr %buf_41[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x_725 = llvm.load %p_724 : !llvm.ptr -> f32
                %acc = scf.for %j = %c_1 to %c step %c_2 iter_args(%a = %x_725) -> f32 : i64 {
                    %v_726 = arith.muli %c, %i : i64
                    %v_727 = arith.addi %v_726, %j : i64
                    %p_728 = llvm.getelementptr %buf_16[%v_727] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_729 = llvm.load %p_728 : !llvm.ptr -> f32
                    %p_730 = llvm.getelementptr %buf_17[%v_727] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                    %x_731 = llvm.load %p_730 : !llvm.ptr -> f32
                    %f_732 = arith.mulf %x_729, %x_731 : f32
                    %f_733 = arith.addf %a, %f_732 : f32
                    scf.yield %f_733 : f32
                }
                llvm.store %acc, %p_723 : f32, !llvm.ptr
            }
        }
    }
    return %c_4 : i32
  }
}
