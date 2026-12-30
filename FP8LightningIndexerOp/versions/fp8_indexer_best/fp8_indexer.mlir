// fp8_indexer v5: pre-quantized q8/k8 (bit-identical values), integer-mask branch-free e4m3 (bit-exact vs torch),
// window-restricted k quantization, paired i64/f64 loads+stores, -inf fill outside [ks,ke).
module {
  func.func @ame_fp8_indexer(%index_q: !llvm.ptr, %index_k: !llvm.ptr, %weights: !llvm.ptr, %cu_seqlen_ks: !llvm.ptr, %cu_seqlen_ke: !llvm.ptr, %out: !llvm.ptr, %batch: i64, %seq: i64, %heads: i64, %dim: i64, %seq_kv: i64, %kv_group: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %ok = arith.constant 0 : i32
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %hpg = arith.divsi %heads, %kv_group : i64
    %abs_mask = arith.constant 2147483647 : i32
    %sign_mask = arith.constant -2147483648 : i32
    %norm_thr = arith.constant 1015021568 : i32
    %rbit = arith.constant 524287 : i32
    %nkg = arith.muli %batch, %seq_kv : i64
    %mmask = arith.constant -1048576 : i32
    %nan_bits = arith.constant 2143289344 : i32
    %ninf_bits = arith.constant -8388608 : i32
    %ninf = arith.bitcast %ninf_bits : i32 to f32
    %sh20 = arith.constant 20 : i32
    %qsz0 = arith.muli %batch, %seq : i64
    %one_i = arith.constant 1 : i32
    %max_f8 = arith.constant 448.0 : f32
    %rne = arith.constant 12582912.0 : f32
    %pow9 = arith.constant 512.0 : f32
    %qsz1 = arith.muli %qsz0, %heads : i64
    %zero_f = arith.constant 0.0 : f32
    %pow_neg9 = arith.constant 0.001953125 : f32
    %clamp_lo = arith.constant 0.0001 : f32
    %neg1 = arith.constant -1 : i32
    %nkg2 = arith.muli %nkg, %kv_group : i64
    %zero_i = arith.constant 0 : i32
    %ovf_bits = arith.constant 1139277824 : i32
    %nan_v = arith.bitcast %nan_bits : i32 to f32
    %ksz = arith.muli %nkg2, %dim : i64
    %qsz = arith.muli %qsz1, %dim : i64
    %two = arith.constant 2 : i64
    %drem = arith.remsi %dim, %c4 : i64
    %al = arith.cmpi eq, %drem, %zero : i64
    %c32 = arith.constant 32 : i64
    %is32 = arith.cmpi eq, %dim, %c32 : i64
    %max_bits = arith.constant 1138753536 : i32
    // ---- sizes / buffers ----
    %sfbuf = llvm.alloca %nkg2 x f32 : (i64) -> !llvm.ptr
    %k8buf = llvm.alloca %ksz x f32 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %q8buf = llvm.alloca %qsz x f32 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // ---- pass 0: n-range [nlo, nhi) touched by any query window ----
    %nlo0:2 = scf.for %q = %zero to %seq step %one iter_args(%m = %seq_kv, %i = %zero) -> (i64, i64) : i64 {
      %ksp = llvm.getelementptr %cu_seqlen_ks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %ksv32 = llvm.load %ksp : !llvm.ptr -> i32
      %ks64 = arith.extsi %ksv32 : i32 to i64
      %v0 = arith.maxsi %ks64, %zero : i64
      %v1 = arith.minsi %v0, %seq_kv : i64
      %m2 = arith.minsi %m, %v1 : i64
      %i2 = arith.addi %i, %one : i64
      scf.yield %m2, %i2 : i64, i64
    }
    %nhi0:2 = scf.for %q = %zero to %seq step %one iter_args(%m = %zero, %i = %zero) -> (i64, i64) : i64 {
      %kep = llvm.getelementptr %cu_seqlen_ke[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %kev32 = llvm.load %kep : !llvm.ptr -> i32
      %ke64 = arith.extsi %kev32 : i32 to i64
      %v0 = arith.maxsi %ke64, %zero : i64
      %v1 = arith.minsi %v0, %seq_kv : i64
      %m2 = arith.maxsi %m, %v1 : i64
      %i2 = arith.addi %i, %one : i64
      scf.yield %m2, %i2 : i64, i64
    }
    %nlo = arith.minsi %nlo0#0, %nhi0#0 : i64
    // ---- pass 1: per-(b,n,g) sf = clamp(amax|k|,1e-4)/448 and k8 = e4m3(k/sf) into k8buf (n in [nlo,nhi)) ----
    scf.for %b = %zero to %batch step %one : i64 {
      %bn = arith.muli %b, %seq_kv : i64
      scf.for %n = %nlo to %nhi0#0 step %one : i64 {
        scf.for %g = %zero to %kv_group step %one : i64 {
          %bng0 = arith.addi %bn, %n : i64
          %bng1 = arith.muli %bng0, %kv_group : i64
          %bng = arith.addi %bng1, %g : i64
          %kbase = arith.muli %bng, %dim : i64
          scf.if %al {
            %dh = arith.shrui %dim, %one : i64
            %kb2 = arith.shrui %kbase, %one : i64
            %amax:2 = scf.for %dd = %zero to %dh step %one iter_args(%a = %zero_f, %kp = %kb2) -> (f32, i64) : i64 {
              %kmp = llvm.getelementptr %index_k[%kp] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %kv2 = llvm.load %kmp <{alignment = 8 : i64}> : !llvm.ptr -> i64
              %lo = arith.trunci %kv2 : i64 to i32
              %his = arith.shrui %kv2, %c32 : i64
              %hi = arith.trunci %his : i64 to i32
              %aml = arith.andi %lo, %abs_mask : i32
              %amh = arith.andi %hi, %abs_mask : i32
              %afl = llvm.bitcast %aml : i32 to f32
              %afh = llvm.bitcast %amh : i32 to f32
              %n1 = arith.maxnumf %a, %afl : f32
              %n2 = arith.maxnumf %n1, %afh : f32
              %kp2 = arith.addi %kp, %one : i64
              scf.yield %n2, %kp2 : f32, i64
            }
            %clp = arith.maxnumf %amax#0, %clamp_lo : f32
            %sfp = arith.divf %clp, %max_f8 : f32
            %spp = llvm.getelementptr %sfbuf[%bng] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %sfp, %spp : f32, !llvm.ptr
            scf.for %dd = %zero to %dh step %one iter_args(%kp = %kb2) -> (i64) : i64 {
              %kvp = llvm.getelementptr %index_k[%kp] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %kv2 = llvm.load %kvp <{alignment = 8 : i64}> : !llvm.ptr -> i64
              %lts = arith.trunci %kv2 : i64 to i32
              %hss = arith.shrui %kv2, %c32 : i64
              %klo = llvm.bitcast %lts : i32 to f32
              %kht = arith.trunci %hss : i64 to i32
              %khi = llvm.bitcast %kht : i32 to f32
              %ksl = arith.divf %klo, %sfp : f32
              %ksh = arith.divf %khi, %sfp : f32
    %pl_bi = llvm.bitcast %ksl : f32 to i32
    %pl_ab = arith.andi %pl_bi, %abs_mask : i32
    %pl_l0 = arith.shrui %pl_bi, %sh20 : i32
    %pl_lsb = arith.andi %pl_l0, %one_i : i32
    %pl_rb = arith.addi %pl_lsb, %rbit : i32
    %pl_s0 = arith.addi %pl_bi, %pl_rb : i32
    %pl_s = arith.andi %pl_s0, %mmask : i32
    %pl_ov = arith.cmpi ugt, %pl_ab, %ovf_bits : i32
    %pl_ovi = arith.extui %pl_ov : i1 to i32
    %pl_mo = arith.subi %zero_i, %pl_ovi : i32
    %pl_nmo = arith.xori %pl_mo, %neg1 : i32
    %pl_sn0 = arith.andi %pl_s, %pl_nmo : i32
    %pl_nanm = arith.andi %nan_bits, %pl_mo : i32
    %pl_s2 = arith.ori %pl_sn0, %pl_nanm : i32
    %pl_af = llvm.bitcast %pl_ab : i32 to f32
    %pl_y = arith.mulf %pl_af, %pow9 : f32
    %pl_y1 = arith.addf %pl_y, %rne : f32
    %pl_y2 = arith.subf %pl_y1, %rne : f32
    %pl_sv = arith.mulf %pl_y2, %pow_neg9 : f32
    %pl_si = llvm.bitcast %pl_sv : f32 to i32
    %pl_sg = arith.andi %pl_bi, %sign_mask : i32
    %pl_sb = arith.ori %pl_si, %pl_sg : i32
    %pl_sn = arith.cmpi ult, %pl_ab, %norm_thr : i32
    %pl_sni = arith.extui %pl_sn : i1 to i32
    %pl_ms = arith.subi %zero_i, %pl_sni : i32
    %pl_nms = arith.xori %pl_ms, %neg1 : i32
    %pl_a = arith.andi %pl_s2, %pl_nms : i32
    %pl_bm = arith.andi %pl_sb, %pl_ms : i32
    %pl_r8 = arith.ori %pl_a, %pl_bm : i32
    %pl_v = llvm.bitcast %pl_r8 : i32 to f32
    %ph_bi = llvm.bitcast %ksh : f32 to i32
    %ph_ab = arith.andi %ph_bi, %abs_mask : i32
    %ph_l0 = arith.shrui %ph_bi, %sh20 : i32
    %ph_lsb = arith.andi %ph_l0, %one_i : i32
    %ph_rb = arith.addi %ph_lsb, %rbit : i32
    %ph_s0 = arith.addi %ph_bi, %ph_rb : i32
    %ph_s = arith.andi %ph_s0, %mmask : i32
    %ph_ov = arith.cmpi ugt, %ph_ab, %ovf_bits : i32
    %ph_ovi = arith.extui %ph_ov : i1 to i32
    %ph_mo = arith.subi %zero_i, %ph_ovi : i32
    %ph_nmo = arith.xori %ph_mo, %neg1 : i32
    %ph_sn0 = arith.andi %ph_s, %ph_nmo : i32
    %ph_nanm = arith.andi %nan_bits, %ph_mo : i32
    %ph_s2 = arith.ori %ph_sn0, %ph_nanm : i32
    %ph_af = llvm.bitcast %ph_ab : i32 to f32
    %ph_y = arith.mulf %ph_af, %pow9 : f32
    %ph_y1 = arith.addf %ph_y, %rne : f32
    %ph_y2 = arith.subf %ph_y1, %rne : f32
    %ph_sv = arith.mulf %ph_y2, %pow_neg9 : f32
    %ph_si = llvm.bitcast %ph_sv : f32 to i32
    %ph_sg = arith.andi %ph_bi, %sign_mask : i32
    %ph_sb = arith.ori %ph_si, %ph_sg : i32
    %ph_sn = arith.cmpi ult, %ph_ab, %norm_thr : i32
    %ph_sni = arith.extui %ph_sn : i1 to i32
    %ph_ms = arith.subi %zero_i, %ph_sni : i32
    %ph_nms = arith.xori %ph_ms, %neg1 : i32
    %ph_a = arith.andi %ph_s2, %ph_nms : i32
    %ph_bm = arith.andi %ph_sb, %ph_ms : i32
    %ph_r8 = arith.ori %ph_a, %ph_bm : i32
    %ph_v = llvm.bitcast %ph_r8 : i32 to f32
            %rl = arith.bitcast %pl_v : f32 to i32
            %rh = arith.bitcast %ph_v : f32 to i32
            %rl64 = arith.extui %rl : i32 to i64
            %rh64 = arith.extui %rh : i32 to i64
            %rhs = arith.shli %rh64, %c32 : i64
            %pair = arith.ori %rl64, %rhs : i64
            %op = llvm.getelementptr %k8buf[%kp] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %pair, %op <{alignment = 8 : i64}> : i64, !llvm.ptr
            %kp2 = arith.addi %kp, %one : i64
            scf.yield %kp2 : i64
          }
          } else {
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
    %ps_bi = llvm.bitcast %ks : f32 to i32
    %ps_ab = arith.andi %ps_bi, %abs_mask : i32
    %ps_l0 = arith.shrui %ps_bi, %sh20 : i32
    %ps_lsb = arith.andi %ps_l0, %one_i : i32
    %ps_rb = arith.addi %ps_lsb, %rbit : i32
    %ps_s0 = arith.addi %ps_bi, %ps_rb : i32
    %ps_s = arith.andi %ps_s0, %mmask : i32
    %ps_ov = arith.cmpi ugt, %ps_ab, %ovf_bits : i32
    %ps_ovi = arith.extui %ps_ov : i1 to i32
    %ps_mo = arith.subi %zero_i, %ps_ovi : i32
    %ps_nmo = arith.xori %ps_mo, %neg1 : i32
    %ps_sn0 = arith.andi %ps_s, %ps_nmo : i32
    %ps_nanm = arith.andi %nan_bits, %ps_mo : i32
    %ps_s2 = arith.ori %ps_sn0, %ps_nanm : i32
    %ps_af = llvm.bitcast %ps_ab : i32 to f32
    %ps_y = arith.mulf %ps_af, %pow9 : f32
    %ps_y1 = arith.addf %ps_y, %rne : f32
    %ps_y2 = arith.subf %ps_y1, %rne : f32
    %ps_sv = arith.mulf %ps_y2, %pow_neg9 : f32
    %ps_si = llvm.bitcast %ps_sv : f32 to i32
    %ps_sg = arith.andi %ps_bi, %sign_mask : i32
    %ps_sb = arith.ori %ps_si, %ps_sg : i32
    %ps_sn = arith.cmpi ult, %ps_ab, %norm_thr : i32
    %ps_sni = arith.extui %ps_sn : i1 to i32
    %ps_ms = arith.subi %zero_i, %ps_sni : i32
    %ps_nms = arith.xori %ps_ms, %neg1 : i32
    %ps_a = arith.andi %ps_s2, %ps_nms : i32
    %ps_bm = arith.andi %ps_sb, %ps_ms : i32
    %ps_r8 = arith.ori %ps_a, %ps_bm : i32
    %ps_v = llvm.bitcast %ps_r8 : i32 to f32
              %op = llvm.getelementptr %k8buf[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %ps_v, %op : f32, !llvm.ptr
            }
          }
        }
      }
    }
    // ---- pass 1b: q8 = e4m3(index_q) into q8buf ----
    scf.if %al {
      %qh = arith.shrui %qsz, %one : i64
      scf.for %i2 = %zero to %qh step %one iter_args(%i = %zero) -> (i64) : i64 {
        %qvp = llvm.getelementptr %index_q[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %qv2 = llvm.load %qvp <{alignment = 8 : i64}> : !llvm.ptr -> i64
        %qls = arith.trunci %qv2 : i64 to i32
        %qhs = arith.shrui %qv2, %c32 : i64
        %qlo = llvm.bitcast %qls : i32 to f32
        %qht = arith.trunci %qhs : i64 to i32
        %qhi = llvm.bitcast %qht : i32 to f32
    %pql_bi = llvm.bitcast %qlo : f32 to i32
    %pql_ab = arith.andi %pql_bi, %abs_mask : i32
    %pql_l0 = arith.shrui %pql_bi, %sh20 : i32
    %pql_lsb = arith.andi %pql_l0, %one_i : i32
    %pql_rb = arith.addi %pql_lsb, %rbit : i32
    %pql_s0 = arith.addi %pql_bi, %pql_rb : i32
    %pql_s = arith.andi %pql_s0, %mmask : i32
    %pql_ov = arith.cmpi ugt, %pql_ab, %ovf_bits : i32
    %pql_ovi = arith.extui %pql_ov : i1 to i32
    %pql_mo = arith.subi %zero_i, %pql_ovi : i32
    %pql_nmo = arith.xori %pql_mo, %neg1 : i32
    %pql_sn0 = arith.andi %pql_s, %pql_nmo : i32
    %pql_nanm = arith.andi %nan_bits, %pql_mo : i32
    %pql_s2 = arith.ori %pql_sn0, %pql_nanm : i32
    %pql_af = llvm.bitcast %pql_ab : i32 to f32
    %pql_y = arith.mulf %pql_af, %pow9 : f32
    %pql_y1 = arith.addf %pql_y, %rne : f32
    %pql_y2 = arith.subf %pql_y1, %rne : f32
    %pql_sv = arith.mulf %pql_y2, %pow_neg9 : f32
    %pql_si = llvm.bitcast %pql_sv : f32 to i32
    %pql_sg = arith.andi %pql_bi, %sign_mask : i32
    %pql_sb = arith.ori %pql_si, %pql_sg : i32
    %pql_sn = arith.cmpi ult, %pql_ab, %norm_thr : i32
    %pql_sni = arith.extui %pql_sn : i1 to i32
    %pql_ms = arith.subi %zero_i, %pql_sni : i32
    %pql_nms = arith.xori %pql_ms, %neg1 : i32
    %pql_a = arith.andi %pql_s2, %pql_nms : i32
    %pql_bm = arith.andi %pql_sb, %pql_ms : i32
    %pql_r8 = arith.ori %pql_a, %pql_bm : i32
    %pql_v = llvm.bitcast %pql_r8 : i32 to f32
    %pqh_bi = llvm.bitcast %qhi : f32 to i32
    %pqh_ab = arith.andi %pqh_bi, %abs_mask : i32
    %pqh_l0 = arith.shrui %pqh_bi, %sh20 : i32
    %pqh_lsb = arith.andi %pqh_l0, %one_i : i32
    %pqh_rb = arith.addi %pqh_lsb, %rbit : i32
    %pqh_s0 = arith.addi %pqh_bi, %pqh_rb : i32
    %pqh_s = arith.andi %pqh_s0, %mmask : i32
    %pqh_ov = arith.cmpi ugt, %pqh_ab, %ovf_bits : i32
    %pqh_ovi = arith.extui %pqh_ov : i1 to i32
    %pqh_mo = arith.subi %zero_i, %pqh_ovi : i32
    %pqh_nmo = arith.xori %pqh_mo, %neg1 : i32
    %pqh_sn0 = arith.andi %pqh_s, %pqh_nmo : i32
    %pqh_nanm = arith.andi %nan_bits, %pqh_mo : i32
    %pqh_s2 = arith.ori %pqh_sn0, %pqh_nanm : i32
    %pqh_af = llvm.bitcast %pqh_ab : i32 to f32
    %pqh_y = arith.mulf %pqh_af, %pow9 : f32
    %pqh_y1 = arith.addf %pqh_y, %rne : f32
    %pqh_y2 = arith.subf %pqh_y1, %rne : f32
    %pqh_sv = arith.mulf %pqh_y2, %pow_neg9 : f32
    %pqh_si = llvm.bitcast %pqh_sv : f32 to i32
    %pqh_sg = arith.andi %pqh_bi, %sign_mask : i32
    %pqh_sb = arith.ori %pqh_si, %pqh_sg : i32
    %pqh_sn = arith.cmpi ult, %pqh_ab, %norm_thr : i32
    %pqh_sni = arith.extui %pqh_sn : i1 to i32
    %pqh_ms = arith.subi %zero_i, %pqh_sni : i32
    %pqh_nms = arith.xori %pqh_ms, %neg1 : i32
    %pqh_a = arith.andi %pqh_s2, %pqh_nms : i32
    %pqh_bm = arith.andi %pqh_sb, %pqh_ms : i32
    %pqh_r8 = arith.ori %pqh_a, %pqh_bm : i32
    %pqh_v = llvm.bitcast %pqh_r8 : i32 to f32
        %pql_vb = llvm.bitcast %pql_v : f32 to i32
        %pqh_vb = llvm.bitcast %pqh_v : f32 to i32
        %pql_v64 = arith.extui %pql_vb : i32 to i64
        %pqh_v64 = arith.extui %pqh_vb : i32 to i64
        %pqh_vs = arith.shli %pqh_v64, %c32 : i64
        %qpair = arith.ori %pql_v64, %pqh_vs : i64
        %qo = llvm.getelementptr %q8buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %qpair, %qo <{alignment = 8 : i64}> : i64, !llvm.ptr
        %i3 = arith.addi %i, %one : i64
        scf.yield %i3 : i64
      }
    } else {
    scf.for %i = %zero to %qsz step %one : i64 {
      %qvp = llvm.getelementptr %index_q[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %qv = llvm.load %qvp : !llvm.ptr -> f32
    %c2_bi = llvm.bitcast %qv : f32 to i32
    %c2_ab = arith.andi %c2_bi, %abs_mask : i32
    %c2_l0 = arith.shrui %c2_bi, %sh20 : i32
    %c2_lsb = arith.andi %c2_l0, %one_i : i32
    %c2_rb = arith.addi %c2_lsb, %rbit : i32
    %c2_s0 = arith.addi %c2_bi, %c2_rb : i32
    %c2_s = arith.andi %c2_s0, %mmask : i32
    %c2_ov = arith.cmpi ugt, %c2_ab, %ovf_bits : i32
    %c2_ovi = arith.extui %c2_ov : i1 to i32
    %c2_mo = arith.subi %zero_i, %c2_ovi : i32
    %c2_nmo = arith.xori %c2_mo, %neg1 : i32
    %c2_sn0 = arith.andi %c2_s, %c2_nmo : i32
    %c2_nanm = arith.andi %nan_bits, %c2_mo : i32
    %c2_s2 = arith.ori %c2_sn0, %c2_nanm : i32
    %c2_af = llvm.bitcast %c2_ab : i32 to f32
    %c2_y = arith.mulf %c2_af, %pow9 : f32
    %c2_y1 = arith.addf %c2_y, %rne : f32
    %c2_y2 = arith.subf %c2_y1, %rne : f32
    %c2_sv = arith.mulf %c2_y2, %pow_neg9 : f32
    %c2_si = llvm.bitcast %c2_sv : f32 to i32
    %c2_sg = arith.andi %c2_bi, %sign_mask : i32
    %c2_sb = arith.ori %c2_si, %c2_sg : i32
    %c2_sn = arith.cmpi ult, %c2_ab, %norm_thr : i32
    %c2_sni = arith.extui %c2_sn : i1 to i32
    %c2_ms = arith.subi %zero_i, %c2_sni : i32
    %c2_nms = arith.xori %c2_ms, %neg1 : i32
    %c2_a = arith.andi %c2_s2, %c2_nms : i32
    %c2_bm = arith.andi %c2_sb, %c2_ms : i32
    %c2_r8 = arith.ori %c2_a, %c2_bm : i32
    %c2_v = llvm.bitcast %c2_r8 : i32 to f32
      %qo = llvm.getelementptr %q8buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %c2_v, %qo : f32, !llvm.ptr
    }
    }
    // ---- pass 2: logits. kv_group==1 fast path: row-contiguous out, paired -inf fill, in-window dot ----
    %g1 = arith.cmpi eq, %kv_group, %one : i64
    %rowb = arith.muli %seq_kv, %c4 : i64
    %kb = arith.muli %dim, %c4 : i64
    %cc0 = arith.constant 0 : i64
    %cc1 = arith.constant 1 : i64
    %cc2 = arith.constant 2 : i64
    %cc3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %kb2 = arith.addi %kb, %zero : i64
    %c12 = arith.constant 12 : i64
    scf.if %g1 {
        scf.for %b = %zero to %batch step %one : i64 {
            %bn = arith.muli %b, %seq_kv : i64
            %bq0 = arith.muli %b, %seq : i64
            %orow0 = arith.muli %bq0, %seq_kv : i64
            %orow1 = arith.muli %orow0, %c4 : i64
            %op0 = llvm.getelementptr %out[%orow1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            scf.for %q = %zero to %seq step %one iter_args(%ksp = %cu_seqlen_ks, %kep = %cu_seqlen_ke, %op = %op0) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
                %ksv32 = llvm.load %ksp : !llvm.ptr -> i32
                %kev32 = llvm.load %kep : !llvm.ptr -> i32
                %ks64 = arith.extsi %ksv32 : i32 to i64
                %ke64 = arith.extsi %kev32 : i32 to i64
                %ks0 = arith.maxsi %ks64, %zero : i64
                %ks = arith.minsi %ks0, %seq_kv : i64
                %ke0 = arith.maxsi %ke64, %ks : i64
                %ke = arith.minsi %ke0, %seq_kv : i64
                %ksp2 = llvm.getelementptr %ksp[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %kep2 = llvm.getelementptr %kep[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %row = arith.addi %orow0, %q : i64
                %flc = arith.subi %ks, %zero : i64
                %flm4 = arith.shrui %flc, %two : i64
                %flsk = arith.shli %flm4, %two : i64
                %flrs = arith.subi %flc, %flsk : i64
                %flp4 = scf.for %j = %zero to %flm4 step %one iter_args(%flo = %op) -> (!llvm.ptr) : i64 {
                  llvm.store %ninf, %flo : f32, !llvm.ptr
                  %flo4 = llvm.getelementptr %flo[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  llvm.store %ninf, %flo4 : f32, !llvm.ptr
                  %flo8 = llvm.getelementptr %flo[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  llvm.store %ninf, %flo8 : f32, !llvm.ptr
                  %flo12 = llvm.getelementptr %flo[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  llvm.store %ninf, %flo12 : f32, !llvm.ptr
                  %flo16 = llvm.getelementptr %flo[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  scf.yield %flo16 : !llvm.ptr
                }
                %flpt = scf.for %j = %zero to %flrs step %one iter_args(%flo = %flp4) -> (!llvm.ptr) : i64 {
                  llvm.store %ninf, %flo : f32, !llvm.ptr
                  %flo2 = llvm.getelementptr %flo[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  scf.yield %flo2 : !llvm.ptr
                }
                // ---- in-window n in [ks, ke): out row contiguous (kv_group==1) ----
                %bng0 = arith.addi %bn, %ks : i64
                %k8l0 = arith.muli %bng0, %dim : i64
                %k8l1 = arith.muli %k8l0, %c4 : i64
                %k8_lo = llvm.getelementptr %k8buf[%k8l1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %sf_lo = llvm.getelementptr %sfbuf[%bng0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %wq0 = arith.muli %q, %heads : i64
                %w_lo = llvm.getelementptr %weights[%wq0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %qh = arith.addi %bq0, %q : i64
                %qh1 = arith.muli %qh, %heads : i64
                %q8b0 = arith.muli %qh1, %dim : i64
                %q8r2 = arith.muli %q8b0, %c4 : i64
                %q8row = llvm.getelementptr %q8buf[%q8r2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %nr:3 = scf.for %n = %ks to %ke step %one iter_args(%o = %flpt, %k8p = %k8_lo, %sfp = %sf_lo) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr) : i64 {
                    %sf = llvm.load %sfp : !llvm.ptr -> f32
                    %nw:3 = scf.if %al -> (!llvm.ptr, !llvm.ptr, !llvm.ptr) {
                        %d4 = arith.shrui %dim, %two : i64
                        %h2 = arith.cmpi eq, %hpg, %two : i64
                        %accv = scf.if %h2 -> (f32) {
                            %q8r1 = llvm.getelementptr %q8row[%kb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                            %d0:3 = scf.for %dj0 = %zero to %d4 step %one iter_args(%s0 = %zero_f, %qp0 = %q8row, %kp0 = %k8p) -> (f32, !llvm.ptr, !llvm.ptr) : i64 {
                              %qa0v0 = llvm.load %qp0 <{alignment = 8 : i64}> : !llvm.ptr -> i64
                              %qa0lt0 = arith.trunci %qa0v0 : i64 to i32
                              %qa0hs0 = arith.shrui %qa0v0, %c32 : i64
                              %qa0ht0 = arith.trunci %qa0hs0 : i64 to i32
                              %qa0lo0 = llvm.bitcast %qa0lt0 : i32 to f32
                              %qa0hi0 = llvm.bitcast %qa0ht0 : i32 to f32
                              %kb0v0 = llvm.load %kp0 <{alignment = 8 : i64}> : !llvm.ptr -> i64
                              %kb0lt0 = arith.trunci %kb0v0 : i64 to i32
                              %kb0hs0 = arith.shrui %kb0v0, %c32 : i64
                              %kb0ht0 = arith.trunci %kb0hs0 : i64 to i32
                              %kb0lo0 = llvm.bitcast %kb0lt0 : i32 to f32
                              %kb0hi0 = llvm.bitcast %kb0ht0 : i32 to f32
                              %f00 = llvm.intr.fma(%qa0lo0, %kb0lo0, %s0) : (f32, f32, f32) -> f32
                              %f10 = llvm.intr.fma(%qa0hi0, %kb0hi0, %f00) : (f32, f32, f32) -> f32
                              %qp0_1 = llvm.getelementptr %qp0[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                              %kp0_1 = llvm.getelementptr %kp0[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                              %qa1v0 = llvm.load %qp0_1 <{alignment = 8 : i64}> : !llvm.ptr -> i64
                              %qa1lt0 = arith.trunci %qa1v0 : i64 to i32
                              %qa1hs0 = arith.shrui %qa1v0, %c32 : i64
                              %qa1ht0 = arith.trunci %qa1hs0 : i64 to i32
                              %qa1lo0 = llvm.bitcast %qa1lt0 : i32 to f32
                              %qa1hi0 = llvm.bitcast %qa1ht0 : i32 to f32
                              %kb1v0 = llvm.load %kp0_1 <{alignment = 8 : i64}> : !llvm.ptr -> i64
                              %kb1lt0 = arith.trunci %kb1v0 : i64 to i32
                              %kb1hs0 = arith.shrui %kb1v0, %c32 : i64
                              %kb1ht0 = arith.trunci %kb1hs0 : i64 to i32
                              %kb1lo0 = llvm.bitcast %kb1lt0 : i32 to f32
                              %kb1hi0 = llvm.bitcast %kb1ht0 : i32 to f32
                              %f20 = llvm.intr.fma(%qa1lo0, %kb1lo0, %f10) : (f32, f32, f32) -> f32
                              %f30 = llvm.intr.fma(%qa1hi0, %kb1hi0, %f20) : (f32, f32, f32) -> f32
                              %qp0_2 = llvm.getelementptr %qp0_1[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                              %kp0_2 = llvm.getelementptr %kp0_1[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                              scf.yield %f30, %qp0_2, %kp0_2 : f32, !llvm.ptr, !llvm.ptr
                            }
                            %d1:3 = scf.for %dj1 = %zero to %d4 step %one iter_args(%s1 = %zero_f, %qp1 = %q8r1, %kp1 = %k8p) -> (f32, !llvm.ptr, !llvm.ptr) : i64 {
                              %qa0v1 = llvm.load %qp1 <{alignment = 8 : i64}> : !llvm.ptr -> i64
                              %qa0lt1 = arith.trunci %qa0v1 : i64 to i32
                              %qa0hs1 = arith.shrui %qa0v1, %c32 : i64
                              %qa0ht1 = arith.trunci %qa0hs1 : i64 to i32
                              %qa0lo1 = llvm.bitcast %qa0lt1 : i32 to f32
                              %qa0hi1 = llvm.bitcast %qa0ht1 : i32 to f32
                              %kb0v1 = llvm.load %kp1 <{alignment = 8 : i64}> : !llvm.ptr -> i64
                              %kb0lt1 = arith.trunci %kb0v1 : i64 to i32
                              %kb0hs1 = arith.shrui %kb0v1, %c32 : i64
                              %kb0ht1 = arith.trunci %kb0hs1 : i64 to i32
                              %kb0lo1 = llvm.bitcast %kb0lt1 : i32 to f32
                              %kb0hi1 = llvm.bitcast %kb0ht1 : i32 to f32
                              %f01 = llvm.intr.fma(%qa0lo1, %kb0lo1, %s1) : (f32, f32, f32) -> f32
                              %f11 = llvm.intr.fma(%qa0hi1, %kb0hi1, %f01) : (f32, f32, f32) -> f32
                              %qp1_1 = llvm.getelementptr %qp1[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                              %kp1_1 = llvm.getelementptr %kp1[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                              %qa1v1 = llvm.load %qp1_1 <{alignment = 8 : i64}> : !llvm.ptr -> i64
                              %qa1lt1 = arith.trunci %qa1v1 : i64 to i32
                              %qa1hs1 = arith.shrui %qa1v1, %c32 : i64
                              %qa1ht1 = arith.trunci %qa1hs1 : i64 to i32
                              %qa1lo1 = llvm.bitcast %qa1lt1 : i32 to f32
                              %qa1hi1 = llvm.bitcast %qa1ht1 : i32 to f32
                              %kb1v1 = llvm.load %kp1_1 <{alignment = 8 : i64}> : !llvm.ptr -> i64
                              %kb1lt1 = arith.trunci %kb1v1 : i64 to i32
                              %kb1hs1 = arith.shrui %kb1v1, %c32 : i64
                              %kb1ht1 = arith.trunci %kb1hs1 : i64 to i32
                              %kb1lo1 = llvm.bitcast %kb1lt1 : i32 to f32
                              %kb1hi1 = llvm.bitcast %kb1ht1 : i32 to f32
                              %f21 = llvm.intr.fma(%qa1lo1, %kb1lo1, %f11) : (f32, f32, f32) -> f32
                              %f31 = llvm.intr.fma(%qa1hi1, %kb1hi1, %f21) : (f32, f32, f32) -> f32
                              %qp1_2 = llvm.getelementptr %qp1_1[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                              %kp1_2 = llvm.getelementptr %kp1_1[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                              scf.yield %f31, %qp1_2, %kp1_2 : f32, !llvm.ptr, !llvm.ptr
                            }
                            %r0 = arith.maxnumf %d0#0, %zero_f : f32
                            %w0v = llvm.load %w_lo : !llvm.ptr -> f32
                            %t0 = arith.mulf %r0, %w0v : f32
                            %t0s = arith.mulf %t0, %sf : f32
                            %a0 = arith.addf %zero_f, %t0s : f32
                            %r1 = arith.maxnumf %d1#0, %zero_f : f32
                            %w1p = llvm.getelementptr %w_lo[%cc1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %w1v = llvm.load %w1p : !llvm.ptr -> f32
                            %t1 = arith.mulf %r1, %w1v : f32
                            %t1s = arith.mulf %t1, %sf : f32
                            %a1 = arith.addf %a0, %t1s : f32
                            scf.yield %a1 : f32
                        } else {
                            %hh:3 = scf.for %h = %zero to %hpg step %one iter_args(%ac = %zero_f, %wp = %w_lo, %q8p = %q8row) -> (f32, !llvm.ptr, !llvm.ptr) : i64 {
                                %d3:3 = scf.for %dj = %zero to %d4 step %one iter_args(%s = %zero_f, %qp = %q8p, %kp = %k8p) -> (f32, !llvm.ptr, !llvm.ptr) : i64 {
                                    %qa0v = llvm.load %qp <{alignment = 8 : i64}> : !llvm.ptr -> i64
                                    %qa0lt = arith.trunci %qa0v : i64 to i32
                                    %qa0hs = arith.shrui %qa0v, %c32 : i64
                                    %qa0ht = arith.trunci %qa0hs : i64 to i32
                                    %qa0lo = llvm.bitcast %qa0lt : i32 to f32
                                    %qa0hi = llvm.bitcast %qa0ht : i32 to f32
                                    %kb0v = llvm.load %kp <{alignment = 8 : i64}> : !llvm.ptr -> i64
                                    %kb0lt = arith.trunci %kb0v : i64 to i32
                                    %kb0hs = arith.shrui %kb0v, %c32 : i64
                                    %kb0ht = arith.trunci %kb0hs : i64 to i32
                                    %kb0lo = llvm.bitcast %kb0lt : i32 to f32
                                    %kb0hi = llvm.bitcast %kb0ht : i32 to f32
                                    %f0 = llvm.intr.fma(%qa0lo, %kb0lo, %s) : (f32, f32, f32) -> f32
                                    %f1 = llvm.intr.fma(%qa0hi, %kb0hi, %f0) : (f32, f32, f32) -> f32
                                    %qp1 = llvm.getelementptr %qp[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                                    %kp1 = llvm.getelementptr %kp[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                                    %qa1v = llvm.load %qp1 <{alignment = 8 : i64}> : !llvm.ptr -> i64
                                    %qa1lt = arith.trunci %qa1v : i64 to i32
                                    %qa1hs = arith.shrui %qa1v, %c32 : i64
                                    %qa1ht = arith.trunci %qa1hs : i64 to i32
                                    %qa1lo = llvm.bitcast %qa1lt : i32 to f32
                                    %qa1hi = llvm.bitcast %qa1ht : i32 to f32
                                    %kb1v = llvm.load %kp1 <{alignment = 8 : i64}> : !llvm.ptr -> i64
                                    %kb1lt = arith.trunci %kb1v : i64 to i32
                                    %kb1hs = arith.shrui %kb1v, %c32 : i64
                                    %kb1ht = arith.trunci %kb1hs : i64 to i32
                                    %kb1lo = llvm.bitcast %kb1lt : i32 to f32
                                    %kb1hi = llvm.bitcast %kb1ht : i32 to f32
                                    %f2 = llvm.intr.fma(%qa1lo, %kb1lo, %f1) : (f32, f32, f32) -> f32
                                    %f3 = llvm.intr.fma(%qa1hi, %kb1hi, %f2) : (f32, f32, f32) -> f32
                                    %qp2 = llvm.getelementptr %qp1[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                                    %kp2 = llvm.getelementptr %kp1[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                                    scf.yield %f3, %qp2, %kp2 : f32, !llvm.ptr, !llvm.ptr
                                }
                                %rp = arith.maxnumf %d3#0, %zero_f : f32
                                %wv = llvm.load %wp : !llvm.ptr -> f32
                                %tc = arith.mulf %rp, %wv : f32
                                %t2 = arith.mulf %tc, %sf : f32
                                %a2 = arith.addf %ac, %t2 : f32
                                %wp2 = llvm.getelementptr %wp[%cc1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %q8n = llvm.getelementptr %q8p[%kb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                                scf.yield %a2, %wp2, %q8n : f32, !llvm.ptr, !llvm.ptr
                            }
                        scf.yield %hh#0 : f32
                        }
                        llvm.store %accv, %o : f32, !llvm.ptr
                        %o3 = llvm.getelementptr %o[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                        %k8g = llvm.getelementptr %k8p[%kb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                        %sfg2 = llvm.getelementptr %sfp[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                        scf.yield %o3, %k8g, %sfg2 : !llvm.ptr, !llvm.ptr, !llvm.ptr
                    } else {
                        %accl = scf.for %hh = %zero to %hpg step %one iter_args(%ac = %zero_f) -> f32 : i64 {
                            %qhc = arith.addi %qh1, %hh : i64
                            %qbase = arith.muli %qhc, %dim : i64
                            %kn0 = arith.addi %bn, %n : i64
                            %kidx0 = arith.muli %kn0, %dim : i64
                            %dl = scf.for %dd = %zero to %dim step %one iter_args(%s = %zero_f) -> f32 : i64 {
                                %lqi = arith.addi %qbase, %dd : i64
                                %lki = arith.addi %kidx0, %dd : i64
                                %lap = llvm.getelementptr %q8buf[%lqi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %la = llvm.load %lap : !llvm.ptr -> f32
                                %lcp = llvm.getelementptr %k8buf[%lki] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                                %lc = llvm.load %lcp : !llvm.ptr -> f32
                                %ln = llvm.intr.fma(%la, %lc, %s) : (f32, f32, f32) -> f32
                                scf.yield %ln : f32
                            }
                            %rp = arith.maxnumf %dl, %zero_f : f32
                            %wic = arith.addi %wq0, %hh : i64
                            %wpc = llvm.getelementptr %weights[%wic] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                            %wvc = llvm.load %wpc : !llvm.ptr -> f32
                            %tc = arith.mulf %rp, %wvc : f32
                            %t2c = arith.mulf %tc, %sf : f32
                            %a2c = arith.addf %ac, %t2c : f32
                            scf.yield %a2c : f32
                        }
                        llvm.store %accl, %o : f32, !llvm.ptr
                        %o3l = llvm.getelementptr %o[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                        %k8gl = llvm.getelementptr %k8p[%kb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                        %sfgl = llvm.getelementptr %sfp[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                        scf.yield %o3l, %k8gl, %sfgl : !llvm.ptr, !llvm.ptr, !llvm.ptr
                    }
                    scf.yield %nw#0, %nw#1, %nw#2 : !llvm.ptr, !llvm.ptr, !llvm.ptr
                    }
                // ---- fill [ke, S_kv) with -inf ----
                %hi_cnt = arith.subi %seq_kv, %ke : i64
                %fhc = arith.subi %seq_kv, %ke : i64
                %fhm4 = arith.shrui %fhc, %two : i64
                %fhsk = arith.shli %fhm4, %two : i64
                %fhrs = arith.subi %fhc, %fhsk : i64
                %fhp4 = scf.for %j = %zero to %fhm4 step %one iter_args(%fho = %nr#0) -> (!llvm.ptr) : i64 {
                  llvm.store %ninf, %fho : f32, !llvm.ptr
                  %fho4 = llvm.getelementptr %fho[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  llvm.store %ninf, %fho4 : f32, !llvm.ptr
                  %fho8 = llvm.getelementptr %fho[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  llvm.store %ninf, %fho8 : f32, !llvm.ptr
                  %fho12 = llvm.getelementptr %fho[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  llvm.store %ninf, %fho12 : f32, !llvm.ptr
                  %fho16 = llvm.getelementptr %fho[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  scf.yield %fho16 : !llvm.ptr
                }
                %fhpt = scf.for %j = %zero to %fhrs step %one iter_args(%fho = %fhp4) -> (!llvm.ptr) : i64 {
                  llvm.store %ninf, %fho : f32, !llvm.ptr
                  %fho2 = llvm.getelementptr %fho[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  scf.yield %fho2 : !llvm.ptr
                }
                %op_next = llvm.getelementptr %op[%rowb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                scf.yield %ksp2, %kep2, %op_next : !llvm.ptr, !llvm.ptr, !llvm.ptr
            }
        }
    } else {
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
          %g1x = arith.cmpi eq, %kv_group, %one : i64
          scf.if %g1x {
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
    }
    return %ok : i32
  }
}
