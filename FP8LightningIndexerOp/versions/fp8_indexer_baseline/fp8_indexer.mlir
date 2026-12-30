// Baseline (direct translation) of TileOps FP8LightningIndexerOp on the ame_current target.
// Scalar FP32 reference loop following the op's quantization path
// (ops/fp8_lightning_indexer.py torch_quant_forward / per_custom_dims_cast_to_fp8 and
// kernels/fp8_lightning_indexer.py):
//   q8 = e4m3(index_q)                                  (no scale)
//   per (b, n, g): absmax = clamp(amax_d |k|, 1e-4); sf = absmax/448; k8 = e4m3(k / sf)
//   logits[b,q,n,g] = (sum_{h in g} relu(q8[b,q,h,:].k8[b,n,g,:]) * weights[q,h]) * sf
//   clean_logits: ks = clamp(cu_ks[q],0,S_kv); ke = clamp(cu_ke[q],ks,S_kv);
//                 logits[b,q,:ks,:] = logits[b,q,ke:,:] = -inf
// The float8_e4m3fn conversion (round-to-nearest-even on a 3-bit mantissa, subnormal step
// 2^-9, overflow to NaN above 464) is emulated in software with FP32/INT32 bit operations
// on |x| (sign restored afterwards); this matches torch's conversion bit for bit.
// Every conversion is re-evaluated at each use (no pre-quantized copies): direct translation.
// No AME matrix state is used in the baseline.
module {
  func.func @ame_fp8_indexer(%index_q: !llvm.ptr, %index_k: !llvm.ptr, %weights: !llvm.ptr, %cu_seqlen_ks: !llvm.ptr, %cu_seqlen_ke: !llvm.ptr, %out: !llvm.ptr, %batch: i64, %seq: i64, %heads: i64, %dim: i64, %seq_kv: i64, %kv_group: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %abs_mask = arith.constant 2147483647 : i32
    %one = arith.constant 1 : i64
    %one_i = arith.constant 1 : i32
    %sh20 = arith.constant 20 : i32
    %rbit = arith.constant 524287 : i32
    %mmask = arith.constant -1048576 : i32
    %zero_f = arith.constant 0.0 : f32
    %min_norm = arith.constant 0.015625 : f32
    %pow9 = arith.constant 512.0 : f32
    %pow_neg9 = arith.constant 0.001953125 : f32
    %rne = arith.constant 12582912.0 : f32
    %max_f8 = arith.constant 448.0 : f32
    %nan_bits = arith.constant 2143289344 : i32
    %ninf_bits = arith.constant -8388608 : i32
    %clamp_lo = arith.constant 0.0001 : f32
    %ok = arith.constant 0 : i32
    %nan_v = arith.bitcast %nan_bits : i32 to f32
    %ninf = arith.bitcast %ninf_bits : i32 to f32
    %hpg = arith.divsi %heads, %kv_group : i64
    // ---- pass 1: per-(b,n,g) scale sf = clamp(amax|k|, 1e-4)/448 stored as f32 [B*S_kv*G] ----
    %nkg = arith.muli %batch, %seq_kv : i64
    %nkg2 = arith.muli %nkg, %kv_group : i64
    %sfbuf = llvm.alloca %nkg2 x f32 : (i64) -> !llvm.ptr
    scf.for %b = %zero to %batch step %one : i64 {
      scf.for %n = %zero to %seq_kv step %one : i64 {
        scf.for %g = %zero to %kv_group step %one : i64 {
          %bn = arith.muli %b, %seq_kv : i64
          %bng0 = arith.addi %bn, %n : i64
          %bng1 = arith.muli %bng0, %kv_group : i64
          %bng = arith.addi %bng1, %g : i64
          %kbase0 = arith.muli %bng, %dim : i64
          %amax = scf.for %dd = %zero to %dim step %one iter_args(%a = %zero_f) -> f32 : i64 {
            %ki = arith.addi %kbase0, %dd : i64
            %kp = llvm.getelementptr %index_k[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %kv = llvm.load %kp : !llvm.ptr -> f32
            %abs1_i = llvm.bitcast %kv : f32 to i32
            %abs1_m = arith.andi %abs1_i, %abs_mask : i32
            %av = llvm.bitcast %abs1_m : i32 to f32
            %na = arith.maxnumf %a, %av : f32
            scf.yield %na : f32
          }
          %cl = arith.maxnumf %amax, %clamp_lo : f32
          %sf = arith.divf %cl, %max_f8 : f32
          %sp = llvm.getelementptr %sfbuf[%bng] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %sf, %sp : f32, !llvm.ptr
        }
      }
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
        scf.for %n = %zero to %seq_kv step %one : i64 {
          scf.for %g = %zero to %kv_group step %one : i64 {
            %bn = arith.muli %b, %seq_kv : i64
            %bng0 = arith.addi %bn, %n : i64
            %bng1 = arith.muli %bng0, %kv_group : i64
            %bng = arith.addi %bng1, %g : i64
            %kbase0 = arith.muli %bng, %dim : i64
            %sp = llvm.getelementptr %sfbuf[%bng] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %sf = llvm.load %sp : !llvm.ptr -> f32
            %one_f = arith.constant 1.0 : f32
            %inv = arith.divf %one_f, %sf : f32
            %acc0 = arith.constant 0.0 : f32
            %acc = scf.for %hh = %zero to %hpg step %one iter_args(%a = %acc0) -> f32 : i64 {
              %h0 = arith.muli %g, %hpg : i64
              %h2 = arith.addi %h0, %hh : i64
              // index_q[b,q,h,:] base = ((b*S + q)*H + h)*D
              %bqh0 = arith.muli %b, %seq : i64
              %bqh1 = arith.addi %bqh0, %q : i64
              %bqh2 = arith.muli %bqh1, %heads : i64
              %bqh = arith.addi %bqh2, %h2 : i64
              %qbase0 = arith.muli %bqh, %dim : i64
              %dot0 = arith.constant 0.0 : f32
              %dot = scf.for %dd = %zero to %dim step %one iter_args(%s = %dot0) -> f32 : i64 {
                %qi = arith.addi %qbase0, %dd : i64
                %qp = llvm.getelementptr %index_q[%qi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %qv = llvm.load %qp : !llvm.ptr -> f32
                %ki = arith.addi %kbase0, %dd : i64
                %kp = llvm.getelementptr %index_k[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %kv = llvm.load %kp : !llvm.ptr -> f32
                %ksv = arith.divf %kv, %sf : f32
                // e4m3(q): normal path on |q| bits, subnormal path via rne_int, sign restored
                %abs2_i = llvm.bitcast %qv : f32 to i32
            %abs2_m = arith.andi %abs2_i, %abs_mask : i32
            %aq = llvm.bitcast %abs2_m : i32 to f32
                %abq = arith.bitcast %aq : f32 to i32
                %tq = arith.shrui %abq, %sh20 : i32
                %odq = arith.andi %tq, %one_i : i32
                %rq = arith.addi %odq, %rbit : i32
                %sq = arith.addi %abq, %rq : i32
                %mq = arith.andi %sq, %mmask : i32
                %nq = arith.bitcast %mq : i32 to f32
                %subq = arith.cmpf olt, %aq, %min_norm : f32
                %yq = arith.mulf %aq, %pow9 : f32
                %yq1 = arith.addf %yq, %rne : f32
                %yq2 = arith.subf %yq1, %rne : f32
                %subvq = arith.mulf %yq2, %pow_neg9 : f32
                %aq8 = arith.select %subq, %subvq, %nq : f32
                %ovq = arith.cmpf ogt, %aq8, %max_f8 : f32
                %aq9 = arith.select %ovq, %nan_v, %aq8 : f32
                %sgq = arith.cmpf olt, %qv, %zero_f : f32
                %naq8 = arith.negf %aq9 : f32
                %q8 = arith.select %sgq, %naq8, %aq9 : f32
                // e4m3(k * inv)
                %abs3_i = llvm.bitcast %ksv : f32 to i32
            %abs3_m = arith.andi %abs3_i, %abs_mask : i32
            %ak = llvm.bitcast %abs3_m : i32 to f32
                %abk = arith.bitcast %ak : f32 to i32
                %tk = arith.shrui %abk, %sh20 : i32
                %odk = arith.andi %tk, %one_i : i32
                %rk = arith.addi %odk, %rbit : i32
                %sk = arith.addi %abk, %rk : i32
                %mk = arith.andi %sk, %mmask : i32
                %nk = arith.bitcast %mk : i32 to f32
                %subk = arith.cmpf olt, %ak, %min_norm : f32
                %yk = arith.mulf %ak, %pow9 : f32
                %yk1 = arith.addf %yk, %rne : f32
                %yk2 = arith.subf %yk1, %rne : f32
                %subvk = arith.mulf %yk2, %pow_neg9 : f32
                %ak8 = arith.select %subk, %subvk, %nk : f32
                %ovk = arith.cmpf ogt, %ak8, %max_f8 : f32
                %ak9 = arith.select %ovk, %nan_v, %ak8 : f32
                %sgk = arith.cmpf olt, %ksv, %zero_f : f32
                %nak8 = arith.negf %ak9 : f32
                %k8 = arith.select %sgk, %nak8, %ak9 : f32
                %p = arith.mulf %q8, %k8 : f32
                %s2 = arith.addf %s, %p : f32
                scf.yield %s2 : f32
              }
              %rp = arith.maxnumf %dot, %zero_f : f32
              // weights[q, h] at q*H + h
              %wq = arith.muli %q, %heads : i64
              %wi = arith.addi %wq, %h2 : i64
              %wp = llvm.getelementptr %weights[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %wv = llvm.load %wp : !llvm.ptr -> f32
              %t = arith.mulf %rp, %wv : f32
              %a2 = arith.addf %a, %t : f32
              scf.yield %a2 : f32
            }
            %lg = arith.mulf %acc, %sf : f32
            %lo_bad = arith.cmpi slt, %n, %ks : i64
            %hi_bad = arith.cmpi sge, %n, %ke : i64
            %bad = arith.ori %lo_bad, %hi_bad : i1
            %val = arith.select %bad, %ninf, %lg : f32
            %ob0 = arith.muli %b, %seq : i64
            %oq0 = arith.addi %ob0, %q : i64
            %on0 = arith.muli %oq0, %seq_kv : i64
            %on = arith.addi %on0, %n : i64
            %og = arith.muli %on, %kv_group : i64
            %oi = arith.addi %og, %g : i64
            %op = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %val, %op : f32, !llvm.ptr
          }
        }
      }
    }
    return %ok : i32
  }
}
