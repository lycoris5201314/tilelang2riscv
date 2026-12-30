// Candidate v1: optimized FP8LightningIndexerOp for ame_current.
// Same math as golden, bit for bit: q8 = e4m3(index_q) computed ONCE per element (baseline
// recomputed it for every (q,k) pair); k8 = e4m3(k/sf) computed once per element; the dot product
// reads the pre-quantized values. Out-of-window logits are written -inf directly (golden
// masked_fill gives exactly -inf there, so the dot is skipped). e4m3 rounding = pure integer RNE on
// the f32 bit pattern of |x| (normal) or rne(|x|*512)/512 (subnormal, rare branch).
module {
  func.func @ame_fp8_indexer(%index_q: !llvm.ptr, %index_k: !llvm.ptr, %weights: !llvm.ptr, %cu_seqlen_ks: !llvm.ptr, %cu_seqlen_ke: !llvm.ptr, %out: !llvm.ptr, %batch: i64, %seq: i64, %heads: i64, %dim: i64, %seq_kv: i64, %kv_group: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %ok = arith.constant 0 : i32
    %abs_mask = arith.constant 2147483647 : i32
    %sgn_mask = arith.constant -2147483648 : i32
    %ninf_bits = arith.constant -8388608 : i32
    %ninf = arith.bitcast %ninf_bits : i32 to f32
    %rbit = arith.constant 524287 : i32
    %mmask = arith.constant -1048576 : i32
    %sh20 = arith.constant 20 : i32
    %one_i = arith.constant 1 : i32
    %thr_norm = arith.constant 1015021568 : i32
    %nan_bits = arith.constant 2143289344 : i32
    %nan_v = arith.bitcast %nan_bits : i32 to f32
    %max_f8_bits = arith.constant 1138753536 : i32
    %zero_f = arith.constant 0.0 : f32
    %rne = arith.constant 12582912.0 : f32
    %pow9 = arith.constant 512.0 : f32
    %pow_neg9 = arith.constant 0.001953125 : f32
    %clamp_lo = arith.constant 0.0001 : f32
    %hpg = arith.divsi %heads, %kv_group : i64
    %max_f8 = arith.constant 448.0 : f32
    // ---- pass 1: per (b,n,g) sf and pre-quantized k8 ----
    %nkg = arith.muli %batch, %seq_kv : i64
    %nkg2 = arith.muli %nkg, %kv_group : i64
    %nkge = arith.muli %nkg2, %dim : i64
    %sfbuf = llvm.alloca %nkg2 x f32 : (i64) -> !llvm.ptr
    %k8buf = llvm.alloca %nkge x f32 : (i64) -> !llvm.ptr
    scf.for %b = %zero to %batch step %one : i64 {
      scf.for %n = %zero to %seq_kv step %one : i64 {
        scf.for %g = %zero to %kv_group step %one : i64 {
          %bn = arith.muli %b, %seq_kv : i64
          %bng0 = arith.addi %bn, %n : i64
          %bng1 = arith.muli %bng0, %kv_group : i64
          %bng = arith.addi %bng1, %g : i64
          %kbase = arith.muli %bng, %dim : i64
          %amax = scf.for %dd = %zero to %dim step %one iter_args(%a = %zero_f) -> f32 : i64 {
            %ki = arith.addi %kbase, %dd : i64
            %kp = llvm.getelementptr %index_k[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %kv = llvm.load %kp : !llvm.ptr -> f32
            %kb = llvm.bitcast %kv : f32 to i32
            %ka = arith.andi %kb, %abs_mask : i32
            %kaf = llvm.bitcast %ka : i32 to f32
            %na = arith.maxnumf %a, %kaf : f32
            scf.yield %na : f32
          }
          %cl = arith.maxnumf %amax, %clamp_lo : f32
          %sf = arith.divf %cl, %max_f8 : f32
          %sp = llvm.getelementptr %sfbuf[%bng] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %sf, %sp : f32, !llvm.ptr
          scf.for %dd = %zero to %dim step %one : i64 {
            %ki = arith.addi %kbase, %dd : i64
            %kp = llvm.getelementptr %index_k[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %kv = llvm.load %kp : !llvm.ptr -> f32
            %ks = arith.divf %kv, %sf : f32
            %b_k = llvm.bitcast %ks : f32 to i32
            %sg_k = arith.andi %b_k, %sgn_mask : i32
            %ab_k = arith.andi %b_k, %abs_mask : i32
            %isn_k = arith.cmpi uge, %ab_k, %thr_norm : i32
            %r_k = scf.if %isn_k -> (f32) {
              %l_k = arith.shrui %ab_k, %sh20 : i32
              %o_k = arith.andi %l_k, %one_i : i32
              %rr_k = arith.addi %o_k, %rbit : i32
              %s_k = arith.addi %ab_k, %rr_k : i32
              %m_k = arith.andi %s_k, %mmask : i32
              %ov_k = arith.cmpi ugt, %m_k, %max_f8_bits : i32
              %nb_k = arith.ori %m_k, %sg_k : i32
              %nf_k = llvm.bitcast %nb_k : i32 to f32
              %v_k = arith.select %ov_k, %nan_v, %nf_k : f32
              scf.yield %v_k : f32
            } else {
              %af_k = llvm.bitcast %ab_k : i32 to f32
              %y_k = arith.mulf %af_k, %pow9 : f32
              %y1_k = arith.addf %y_k, %rne : f32
              %y2_k = arith.subf %y1_k, %rne : f32
              %sv_k = arith.mulf %y2_k, %pow_neg9 : f32
              %sb_k = llvm.bitcast %sv_k : f32 to i32
              %sbs_k = arith.ori %sb_k, %sg_k : i32
              %ss_k = llvm.bitcast %sbs_k : i32 to f32
              scf.yield %ss_k : f32
            }
            %k8i = arith.muli %bng, %dim : i64
            %k8i2 = arith.addi %k8i, %dd : i64
            %k8p = llvm.getelementptr %k8buf[%k8i2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %r_k, %k8p : f32, !llvm.ptr
          }
        }
      }
    }
    // ---- pass 1b: pre-quantized q8 ----
    %qhe = arith.muli %batch, %seq : i64
    %qhe2 = arith.muli %qhe, %heads : i64
    %qhe3 = arith.muli %qhe2, %dim : i64
    %q8buf = llvm.alloca %qhe3 x f32 : (i64) -> !llvm.ptr
    scf.for %i = %zero to %qhe3 step %one : i64 {
      %qp = llvm.getelementptr %index_q[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %qv = llvm.load %qp : !llvm.ptr -> f32
      %b_q = llvm.bitcast %qv : f32 to i32
      %sg_q = arith.andi %b_q, %sgn_mask : i32
      %ab_q = arith.andi %b_q, %abs_mask : i32
      %isn_q = arith.cmpi uge, %ab_q, %thr_norm : i32
      %r_q = scf.if %isn_q -> (f32) {
        %l_q = arith.shrui %ab_q, %sh20 : i32
        %o_q = arith.andi %l_q, %one_i : i32
        %rr_q = arith.addi %o_q, %rbit : i32
        %s_q = arith.addi %ab_q, %rr_q : i32
        %m_q = arith.andi %s_q, %mmask : i32
        %ov_q = arith.cmpi ugt, %m_q, %max_f8_bits : i32
        %nb_q = arith.ori %m_q, %sg_q : i32
        %nf_q = llvm.bitcast %nb_q : i32 to f32
        %v_q = arith.select %ov_q, %nan_v, %nf_q : f32
        scf.yield %v_q : f32
      } else {
        %af_q = llvm.bitcast %ab_q : i32 to f32
        %y_q = arith.mulf %af_q, %pow9 : f32
        %y1_q = arith.addf %y_q, %rne : f32
        %y2_q = arith.subf %y1_q, %rne : f32
        %sv_q = arith.mulf %y2_q, %pow_neg9 : f32
        %sb_q = llvm.bitcast %sv_q : f32 to i32
        %sbs_q = arith.ori %sb_q, %sg_q : i32
        %ss_q = llvm.bitcast %sbs_q : i32 to f32
        scf.yield %ss_q : f32
      }
      %q8p = llvm.getelementptr %q8buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %r_q, %q8p : f32, !llvm.ptr
    }
    // ---- pass 2: logits ----
    scf.for %b = %zero to %batch step %one : i64 {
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
        %qb = arith.muli %b, %seq : i64
        %bq = arith.addi %qb, %q : i64
        %bqg = arith.muli %bq, %kv_group : i64
        scf.for %n = %zero to %ks step %one : i64 {
          scf.for %g = %zero to %kv_group step %one : i64 {
            %on0 = arith.muli %bq, %seq_kv : i64
            %on = arith.addi %on0, %n : i64
            %og = arith.muli %on, %kv_group : i64
            %oi = arith.addi %og, %g : i64
            %op = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %ninf, %op : f32, !llvm.ptr
          }
        }
        scf.for %n = %ke to %seq_kv step %one : i64 {
          scf.for %g = %zero to %kv_group step %one : i64 {
            %on0 = arith.muli %bq, %seq_kv : i64
            %on = arith.addi %on0, %n : i64
            %og = arith.muli %on, %kv_group : i64
            %oi = arith.addi %og, %g : i64
            %op = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %ninf, %op : f32, !llvm.ptr
          }
        }
        %qrow = arith.muli %q, %heads : i64
        scf.for %n = %ks to %ke step %one : i64 {
          scf.for %g = %zero to %kv_group step %one : i64 {
            %bn = arith.muli %b, %seq_kv : i64
            %bng0 = arith.addi %bn, %n : i64
            %bng1 = arith.muli %bng0, %kv_group : i64
            %bng = arith.addi %bng1, %g : i64
            %sp = llvm.getelementptr %sfbuf[%bng] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %sf = llvm.load %sp : !llvm.ptr -> f32
            %kbase = arith.muli %bng, %dim : i64
            %acc = scf.for %hh = %zero to %hpg step %one iter_args(%a = %zero_f) -> f32 : i64 {
              %h2 = arith.muli %g, %hpg : i64
              %h = arith.addi %h2, %hh : i64
              %bqh1 = arith.muli %bq, %heads : i64
              %bqh = arith.addi %bqh1, %h : i64
              %qbase = arith.muli %bqh, %dim : i64
              %dot = scf.for %dd = %zero to %dim step %one iter_args(%s = %zero_f) -> f32 : i64 {
                %qi = arith.addi %qbase, %dd : i64
                %qp = llvm.getelementptr %q8buf[%qi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %q8v = llvm.load %qp : !llvm.ptr -> f32
                %ki = arith.addi %kbase, %dd : i64
                %kp = llvm.getelementptr %k8buf[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %k8v = llvm.load %kp : !llvm.ptr -> f32
                %s2 = llvm.intr.fma(%q8v, %k8v, %s) : (f32, f32, f32) -> f32
                scf.yield %s2 : f32
              }
              %rp = arith.maxnumf %dot, %zero_f : f32
              %wi = arith.addi %qrow, %h : i64
              %wp = llvm.getelementptr %weights[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wv = llvm.load %wp : !llvm.ptr -> f32
              %t = arith.mulf %rp, %wv : f32
              %t2 = arith.mulf %t, %sf : f32
              %a2 = arith.addf %a, %t2 : f32
              scf.yield %a2 : f32
            }
            %on0 = arith.muli %bq, %seq_kv : i64
            %on = arith.addi %on0, %n : i64
            %og = arith.muli %on, %kv_group : i64
            %oi = arith.addi %og, %g : i64
            %op = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %acc, %op : f32, !llvm.ptr
          }
        }
      }
    }
    return %ok : i32
  }
}
