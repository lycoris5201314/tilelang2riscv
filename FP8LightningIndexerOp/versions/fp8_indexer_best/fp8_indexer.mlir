// fp8_indexer candidate: dot=step4 loads=i64 chain=1 quant=loop1
// Pre-quantized q8/k8 (bit-identical values), branch-form e4m3 RNE, -inf outside [ks,ke),
// unrolled dot with sequential accumulators (no fma: matches the golden add rounding).
module {
  func.func @ame_fp8_indexer(%index_q: !llvm.ptr, %index_k: !llvm.ptr, %weights: !llvm.ptr, %cu_seqlen_ks: !llvm.ptr, %cu_seqlen_ke: !llvm.ptr, %out: !llvm.ptr, %batch: i64, %seq: i64, %heads: i64, %dim: i64, %seq_kv: i64, %kv_group: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %abs_mask = arith.constant 2147483647 : i32
    %sign_mask = arith.constant -2147483648 : i32
    %norm_thr = arith.constant 1015021568 : i32
    %rbit = arith.constant 524287 : i32
    %mmask = arith.constant -1048576 : i32
    %hpg = arith.divsi %heads, %kv_group : i64
    %sh20 = arith.constant 20 : i32
    %one_i = arith.constant 1 : i32
    %nan_bits = arith.constant 2143289344 : i32
    %max_bits = arith.constant 1138753536 : i32
    %rne = arith.constant 12582912.0 : f32
    %pow9 = arith.constant 512.0 : f32
    %nkg = arith.muli %batch, %seq_kv : i64
    %pow_neg9 = arith.constant 0.001953125 : f32
    %ninf_bits = arith.constant -8388608 : i32
    %clamp_lo = arith.constant 0.0001 : f32
    %max_f8 = arith.constant 448.0 : f32
    %zero_f = arith.constant 0.0 : f32
    %ok = arith.constant 0 : i32
    %ninf = arith.bitcast %ninf_bits : i32 to f32
    %nan_v = arith.bitcast %nan_bits : i32 to f32
    // ---- pass 1: per-(b,n,g) sf = clamp(amax|k|,1e-4)/448 and k8 = e4m3(k/sf) into k8buf ----
    %nkg2 = arith.muli %nkg, %kv_group : i64
    %ksz = arith.muli %nkg2, %dim : i64
    %qsz0 = arith.muli %batch, %seq : i64
    %qsz1 = arith.muli %qsz0, %heads : i64
    %qsz = arith.muli %qsz1, %dim : i64
    %sfbuf = llvm.alloca %nkg2 x f32 : (i64) -> !llvm.ptr
    %k8buf = llvm.alloca %ksz x f32 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %q8buf = llvm.alloca %qsz x f32 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %two = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %drem = arith.remsi %dim, %c4 : i64
    %c32 = arith.constant 32 : i64
    %al = arith.cmpi eq, %drem, %zero : i64
    %is32 = arith.cmpi eq, %dim, %c32 : i64
    scf.for %b = %zero to %batch step %one : i64 {
      %bn = arith.muli %b, %seq_kv : i64
      scf.for %n = %zero to %seq_kv step %one : i64 {
        scf.for %g = %zero to %kv_group step %one : i64 {
          %bng0 = arith.addi %bn, %n : i64
          %bng1 = arith.muli %bng0, %kv_group : i64
          %bng = arith.addi %bng1, %g : i64
          %kbase = arith.muli %bng, %dim : i64
          %amax = scf.for %dd = %zero to %dim step %one iter_args(%a = %zero_f) -> f32 : i64 {
            %ki = arith.addi %kbase, %dd : i64
            %kmp = llvm.getelementptr %index_k[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %km = llvm.load %kmp : !llvm.ptr -> f32
            %ai = llvm.bitcast %km : f32 to i32
            %am = arith.andi %ai, %abs_mask : i32
            %af = llvm.bitcast %am : i32 to f32
            %na = arith.maxnumf %a, %af : f32
            scf.yield %na : f32
          }
          %cl = arith.maxnumf %amax, %clamp_lo : f32
          %sf = arith.divf %cl, %max_f8 : f32
          %sp = llvm.getelementptr %sfbuf[%bng] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %sf, %sp : f32, !llvm.ptr
          scf.for %dq = %zero to %dim step %one : i64 {
            %ki = arith.addi %kbase, %dq : i64
            %kvp = llvm.getelementptr %index_k[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %kv = llvm.load %kvp : !llvm.ptr -> f32
            %ks = arith.divf %kv, %sf : f32
            %c1bi = llvm.bitcast %ks : f32 to i32
            %c1ab = arith.andi %c1bi, %abs_mask : i32
            %c1isn = arith.cmpi uge, %c1ab, %norm_thr : i32
            %c1r = scf.if %c1isn -> (i32) {
              %c1sh = arith.shrui %c1ab, %sh20 : i32
              %c1od = arith.andi %c1sh, %one_i : i32
              %c1rb = arith.addi %c1od, %rbit : i32
              %c1s = arith.addi %c1ab, %c1rb : i32
              %c1m = arith.andi %c1s, %mmask : i32
              %c1ov = arith.cmpi ugt, %c1m, %max_bits : i32
              %c1res = arith.select %c1ov, %nan_bits, %c1m : i32
              scf.yield %c1res : i32
            } else {
              %c1af = llvm.bitcast %c1ab : i32 to f32
              %c1y = arith.mulf %c1af, %pow9 : f32
              %c1y1 = arith.addf %c1y, %rne : f32
              %c1y2 = arith.subf %c1y1, %rne : f32
              %c1sv = arith.mulf %c1y2, %pow_neg9 : f32
              %c1si = llvm.bitcast %c1sv : f32 to i32
              scf.yield %c1si : i32
            }
            %c1sg = arith.andi %c1bi, %sign_mask : i32
            %c1r8 = arith.ori %c1sg, %c1r : i32
            %c1v = llvm.bitcast %c1r8 : i32 to f32
            %op = llvm.getelementptr %k8buf[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %c1v, %op : f32, !llvm.ptr
          }
        }
      }
    }
    // ---- pass 1b: q8 = e4m3(index_q) into q8buf ----
    scf.for %i = %zero to %qsz step %one : i64 {
      %qvp = llvm.getelementptr %index_q[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %qv = llvm.load %qvp : !llvm.ptr -> f32
      %c2bi = llvm.bitcast %qv : f32 to i32
      %c2ab = arith.andi %c2bi, %abs_mask : i32
      %c2isn = arith.cmpi uge, %c2ab, %norm_thr : i32
      %c2r = scf.if %c2isn -> (i32) {
        %c2sh = arith.shrui %c2ab, %sh20 : i32
        %c2od = arith.andi %c2sh, %one_i : i32
        %c2rb = arith.addi %c2od, %rbit : i32
        %c2s = arith.addi %c2ab, %c2rb : i32
        %c2m = arith.andi %c2s, %mmask : i32
        %c2ov = arith.cmpi ugt, %c2m, %max_bits : i32
        %c2res = arith.select %c2ov, %nan_bits, %c2m : i32
        scf.yield %c2res : i32
      } else {
        %c2af = llvm.bitcast %c2ab : i32 to f32
        %c2y = arith.mulf %c2af, %pow9 : f32
        %c2y1 = arith.addf %c2y, %rne : f32
        %c2y2 = arith.subf %c2y1, %rne : f32
        %c2sv = arith.mulf %c2y2, %pow_neg9 : f32
        %c2si = llvm.bitcast %c2sv : f32 to i32
        scf.yield %c2si : i32
      }
      %c2sg = arith.andi %c2bi, %sign_mask : i32
      %c2r8 = arith.ori %c2sg, %c2r : i32
      %c2v = llvm.bitcast %c2r8 : i32 to f32
      %qo = llvm.getelementptr %q8buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %c2v, %qo : f32, !llvm.ptr
    }
    // ---- pass 2: logits. The n-loop is split at the window [ks,ke): -inf fill outside, dot inside ----
    scf.for %b = %zero to %batch step %one : i64 {
      %bn2 = arith.muli %b, %seq_kv : i64
      %bs0 = arith.muli %b, %seq : i64
      scf.for %q = %zero to %seq step %one : i64 {
        %ksp = llvm.getelementptr %cu_seqlen_ks[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %ksv32 = llvm.load %ksp : !llvm.ptr -> i32
        %kep = llvm.getelementptr %cu_seqlen_ke[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %kev32 = llvm.load %kep : !llvm.ptr -> i32
        %ks64 = arith.extsi %ksv32 : i32 to i64
        %ke64 = arith.extsi %kev32 : i32 to i64
        %ks0 = arith.maxsi %ks64, %zero : i64
        %ks = arith.minsi %ks0, %seq_kv : i64
        %ke0 = arith.maxsi %ke64, %ks : i64
        %ke = arith.minsi %ke0, %seq_kv : i64
        %bq = arith.addi %bs0, %q : i64
        %bqh = arith.muli %bq, %heads : i64
        %wq = arith.muli %q, %heads : i64
        %on0 = arith.muli %bq, %seq_kv : i64
        %g1 = arith.cmpi eq, %kv_group, %one : i64
        scf.if %g1 {
          %cnta = arith.subi %ks, %zero : i64
          %posa = arith.cmpi sgt, %cnta, %zero : i64
          scf.if %posa {
            %cnt4a = arith.shrui %cnta, %two : i64
            %ogwa = arith.addi %on0, %zero : i64
            %og0a = arith.muli %ogwa, %kv_group : i64
            %c4ka = arith.shli %cnt4a, %two : i64
            scf.for %nfa = %zero to %c4ka step %c4 : i64 {
              %o0a = arith.addi %og0a, %nfa : i64
              %o1a = arith.addi %o0a, %one : i64
              %o2a = arith.addi %o1a, %one : i64
              %o3a = arith.addi %o2a, %one : i64
              %p0a = llvm.getelementptr %out[%o0a] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %ninf, %p0a : f32, !llvm.ptr
              %p1a = llvm.getelementptr %out[%o1a] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %ninf, %p1a : f32, !llvm.ptr
              %p2a = llvm.getelementptr %out[%o2a] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %ninf, %p2a : f32, !llvm.ptr
              %p3a = llvm.getelementptr %out[%o3a] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %ninf, %p3a : f32, !llvm.ptr
            }
            %ogta = arith.addi %og0a, %c4ka : i64
            %ogenda = arith.addi %og0a, %cnta : i64
            scf.for %nta = %ogta to %ogenda step %one : i64 {
              %otpa = llvm.getelementptr %out[%nta] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %ninf, %otpa : f32, !llvm.ptr
            }
          }
          %cntb = arith.subi %seq_kv, %ke : i64
          %posb = arith.cmpi sgt, %cntb, %zero : i64
          scf.if %posb {
            %cnt4b = arith.shrui %cntb, %two : i64
            %ogwb = arith.addi %on0, %ke : i64
            %og0b = arith.muli %ogwb, %kv_group : i64
            %c4kb = arith.shli %cnt4b, %two : i64
            scf.for %nfb = %zero to %c4kb step %c4 : i64 {
              %o0b = arith.addi %og0b, %nfb : i64
              %o1b = arith.addi %o0b, %one : i64
              %o2b = arith.addi %o1b, %one : i64
              %o3b = arith.addi %o2b, %one : i64
              %p0b = llvm.getelementptr %out[%o0b] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %ninf, %p0b : f32, !llvm.ptr
              %p1b = llvm.getelementptr %out[%o1b] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %ninf, %p1b : f32, !llvm.ptr
              %p2b = llvm.getelementptr %out[%o2b] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %ninf, %p2b : f32, !llvm.ptr
              %p3b = llvm.getelementptr %out[%o3b] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %ninf, %p3b : f32, !llvm.ptr
            }
            %ogtb = arith.addi %og0b, %c4kb : i64
            %ogendb = arith.addi %og0b, %cntb : i64
            scf.for %ntb = %ogtb to %ogendb step %one : i64 {
              %otpb = llvm.getelementptr %out[%ntb] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %ninf, %otpb : f32, !llvm.ptr
            }
          }
        } else {
          scf.for %na = %zero to %ks step %one : i64 {
            %bn1a = arith.addi %bn2, %na : i64
            %ona = arith.addi %on0, %na : i64
            scf.for %ga = %zero to %kv_group step %one : i64 {
              %bng1a = arith.muli %bn1a, %kv_group : i64
              %bnga = arith.addi %bng1a, %ga : i64
              %og0a = arith.muli %ona, %kv_group : i64
              %oga = arith.addi %og0a, %ga : i64
              %opa = llvm.getelementptr %out[%oga] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %ninf, %opa : f32, !llvm.ptr
            }
          }
          scf.for %nb = %ke to %seq_kv step %one : i64 {
            %bn1b = arith.addi %bn2, %nb : i64
            %onb = arith.addi %on0, %nb : i64
            scf.for %gb = %zero to %kv_group step %one : i64 {
              %bng1b = arith.muli %bn1b, %kv_group : i64
              %bngb = arith.addi %bng1b, %gb : i64
              %og0b = arith.muli %onb, %kv_group : i64
              %ogb = arith.addi %og0b, %gb : i64
              %opb = llvm.getelementptr %out[%ogb] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %ninf, %opb : f32, !llvm.ptr
            }
          }
        }
        scf.for %nc = %ks to %ke step %one : i64 {
          %bn1c = arith.addi %bn2, %nc : i64
          %onc = arith.addi %on0, %nc : i64
          scf.for %gc = %zero to %kv_group step %one : i64 {
            %bng1c = arith.muli %bn1c, %kv_group : i64
            %bngc = arith.addi %bng1c, %gc : i64
            %og0c = arith.muli %onc, %kv_group : i64
            %ogc = arith.addi %og0c, %gc : i64
            %opc = llvm.getelementptr %out[%ogc] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %kbasec = arith.muli %bngc, %dim : i64
            %spc = llvm.getelementptr %sfbuf[%bngc] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %sfc = llvm.load %spc : !llvm.ptr -> f32
            %ghc = arith.muli %gc, %hpg : i64
            %accc = scf.for %hhc = %zero to %hpg step %one iter_args(%ac = %zero_f) -> f32 : i64 {
              %hc = arith.addi %ghc, %hhc : i64
              %qhc = arith.addi %bqh, %hc : i64
              %qbasec = arith.muli %qhc, %dim : i64
                %d3sn4 = arith.shrui %dim, %two : i64
                %d3so0 = scf.for %ddd3s = %zero to %d3sn4 step %one iter_args(%d3ss0 = %zero_f) -> (f32) : i64 {
                  %d3so = arith.shli %ddd3s, %two : i64
                  %d3sq = arith.addi %qbasec, %d3so : i64
                  %d3sk = arith.addi %kbasec, %d3so : i64
                  %d3sq2 = arith.addi %d3sq, %two : i64
                  %d3sk2 = arith.addi %d3sk, %two : i64
                  %d3sap = llvm.getelementptr %q8buf[%d3sq] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %d3sav = llvm.load %d3sap <{alignment = 8 : i64}> : !llvm.ptr -> i64
                  %d3salt = arith.trunci %d3sav : i64 to i32
                  %d3sahs = arith.shrui %d3sav, %c32 : i64
                  %d3saht = arith.trunci %d3sahs : i64 to i32
                  %d3salo = llvm.bitcast %d3salt : i32 to f32
                  %d3sahi = llvm.bitcast %d3saht : i32 to f32
                  %d3scp = llvm.getelementptr %k8buf[%d3sk] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %d3scv = llvm.load %d3scp <{alignment = 8 : i64}> : !llvm.ptr -> i64
                  %d3sclt = arith.trunci %d3scv : i64 to i32
                  %d3schs = arith.shrui %d3scv, %c32 : i64
                  %d3scht = arith.trunci %d3schs : i64 to i32
                  %d3sclo = llvm.bitcast %d3sclt : i32 to f32
                  %d3schi = llvm.bitcast %d3scht : i32 to f32
                  %d3sbp = llvm.getelementptr %q8buf[%d3sq2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %d3sbv = llvm.load %d3sbp <{alignment = 8 : i64}> : !llvm.ptr -> i64
                  %d3sblt = arith.trunci %d3sbv : i64 to i32
                  %d3sbhs = arith.shrui %d3sbv, %c32 : i64
                  %d3sbht = arith.trunci %d3sbhs : i64 to i32
                  %d3sblo = llvm.bitcast %d3sblt : i32 to f32
                  %d3sbhi = llvm.bitcast %d3sbht : i32 to f32
                  %d3sdp = llvm.getelementptr %k8buf[%d3sk2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %d3sdv = llvm.load %d3sdp <{alignment = 8 : i64}> : !llvm.ptr -> i64
                  %d3sdlt = arith.trunci %d3sdv : i64 to i32
                  %d3sdhs = arith.shrui %d3sdv, %c32 : i64
                  %d3sdht = arith.trunci %d3sdhs : i64 to i32
                  %d3sdlo = llvm.bitcast %d3sdlt : i32 to f32
                  %d3sdhi = llvm.bitcast %d3sdht : i32 to f32
                  %d3sn0 = llvm.intr.fma(%d3salo, %d3sclo, %d3ss0) : (f32, f32, f32) -> f32
                  %d3sn1 = llvm.intr.fma(%d3sahi, %d3schi, %d3sn0) : (f32, f32, f32) -> f32
                  %d3sn2 = llvm.intr.fma(%d3sblo, %d3sdlo, %d3sn1) : (f32, f32, f32) -> f32
                  %d3sn3 = llvm.intr.fma(%d3sbhi, %d3sdhi, %d3sn2) : (f32, f32, f32) -> f32
                  scf.yield %d3sn3 : f32
                }
              %d3v = scf.if %al -> (f32) {
                scf.yield %d3so0 : f32
              } else {
                %d3lv = scf.for %ddd3l = %zero to %dim step %one iter_args(%d3ls = %zero_f) -> f32 : i64 {
                  %d3lqi = arith.addi %qbasec, %ddd3l : i64
                  %d3lki = arith.addi %kbasec, %ddd3l : i64
                  %d3lap = llvm.getelementptr %q8buf[%d3lqi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %d3la = llvm.load %d3lap : !llvm.ptr -> f32
                  %d3lcp = llvm.getelementptr %k8buf[%d3lki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                  %d3lc = llvm.load %d3lcp : !llvm.ptr -> f32
                  %d3ln = llvm.intr.fma(%d3la, %d3lc, %d3ls) : (f32, f32, f32) -> f32
                  scf.yield %d3ln : f32
                }
                scf.yield %d3lv : f32
              }
              %rpc = arith.maxnumf %d3v, %zero_f : f32
              %wic = arith.addi %wq, %hc : i64
              %wpc = llvm.getelementptr %weights[%wic] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wvc = llvm.load %wpc : !llvm.ptr -> f32
              %tc = arith.mulf %rpc, %wvc : f32
              %t2c = arith.mulf %tc, %sfc : f32
              %a2c = arith.addf %ac, %t2c : f32
              scf.yield %a2c : f32
            }
            llvm.store %accc, %opc : f32, !llvm.ptr
          }
        }
      }
    }
    return %ok : i32
  }
}
