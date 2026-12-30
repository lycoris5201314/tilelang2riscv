// Baseline (direct translation) of TileOps DeltaNetFwdOp on the ame_current target.
// Scalar FP32 reference: per (b,h) with state h = 0, per chunk c (rows K_c,V_c,q_c,beta_c,
// zero padded past S): G = K_c K_c^T; P = strict_lower(-beta_i G_ij); Ainv = sum P^r via
// ceil(log2 C) doubling rounds (S += P S; P = P P); w = Ainv (beta K_c); u = Ainv (beta V_c);
// v_new = u - w h; o = q h + tril(q K_c^T) v_new; h' = h + K_c^T v_new. Every intermediate
// is FP32, every product is a scalar fmul/fadd. No AME matrix state is used.
module {
  func.func @ame_deltanet_fwd(%q: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr, %beta: !llvm.ptr, %out: !llvm.ptr, %b: i64, %h: i64, %s: i64, %dk: i64, %dv: i64, %c: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %four = arith.constant 4 : i64
    %zero_f = arith.constant 0.0 : f32
    %one_f = arith.constant 1.0 : f32
    %neg_one_f = arith.constant -1.0 : f32
    %ok = arith.constant 0 : i32
    %cm1 = arith.subi %c, %one : i64
    %nc0 = arith.addi %s, %cm1 : i64
    %nc = arith.divsi %nc0, %c : i64
    // rounds = ceil(log2(c))
    %rw:2 = scf.while (%t = %one, %r = %zero) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %t, %c : i64
      scf.condition(%more) %t, %r : i64, i64
    } do {
    ^bb0(%t: i64, %r: i64):
      %t2 = arith.muli %t, %two : i64
      %r2 = arith.addi %r, %one : i64
      scf.yield %t2, %r2 : i64, i64
    }
    %rounds = arith.addi %rw#1, %zero : i64
    %bh = arith.muli %b, %h : i64
    %bhs = arith.muli %bh, %s : i64
    %cc = arith.muli %c, %c : i64
    %nc1 = arith.addi %nc, %one : i64
    %dkdv = arith.muli %dk, %dv : i64
    %s_dv = arith.muli %bhs, %dv : i64
    %s_dk = arith.muli %bhs, %dk : i64
    %s_c = arith.muli %bhs, %c : i64
    %st_all = arith.muli %bh, %nc1 : i64
    %st_all2 = arith.muli %st_all, %dkdv : i64
    %aw_off = arith.addi %s_dv, %st_all2 : i64
    %au_off = arith.addi %aw_off, %s_c : i64
    %w_off = arith.addi %au_off, %s_c : i64
    %u_off = arith.addi %w_off, %s_dk : i64
    %G = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %P = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %Sinv = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %T = llvm.alloca %cc x f32 : (i64) -> !llvm.ptr
    %cdk = arith.muli %c, %dk : i64
    %cdv = arith.muli %c, %dv : i64
    %kb = llvm.alloca %cdk x f32 : (i64) -> !llvm.ptr
    %vb = llvm.alloca %cdv x f32 : (i64) -> !llvm.ptr
    %wb = llvm.alloca %cdk x f32 : (i64) -> !llvm.ptr
    %ub = llvm.alloca %cdv x f32 : (i64) -> !llvm.ptr
    %vnew = llvm.alloca %cdv x f32 : (i64) -> !llvm.ptr
    %hst = llvm.alloca %dkdv x f32 : (i64) -> !llvm.ptr
    %hn = llvm.alloca %dkdv x f32 : (i64) -> !llvm.ptr
    scf.for %bi = %zero to %bh step %one : i64 {
      // state = 0, and S[bi][0] = 0
      scf.for %e = %zero to %dkdv step %one : i64 {
        %hp = llvm.getelementptr %hst[%e] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %zero_f, %hp : f32, !llvm.ptr
        %sb = arith.muli %bi, %nc1 : i64
        %sb2 = arith.muli %sb, %dkdv : i64
        %se = arith.addi %sb2, %e : i64
        %so = arith.addi %s_dv, %se : i64
        %op = llvm.getelementptr %out[%so] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %zero_f, %op : f32, !llvm.ptr
      }
      %bi_s = arith.muli %bi, %s : i64
      scf.for %ci = %zero to %nc step %one : i64 {
        %base = arith.muli %ci, %c : i64
        %rem = arith.subi %s, %base : i64
        %r = arith.minsi %c, %rem : i64
        %brow = arith.addi %bi_s, %base : i64
        // ---- clamp row for chunk-tail loads (i >= r): brow + min(i, r-1), 0 when r == 0 ----
        %rm1 = arith.subi %r, %one : i64
        %rc0 = arith.maxsi %rm1, %zero : i64
        // ---- G = K_c K_c^T (zero for padded rows) ----
        scf.for %i = %zero to %c step %one : i64 {
          %iv = arith.cmpi slt, %i, %r : i64
          %kic = arith.minsi %i, %rc0 : i64
          %ki = arith.addi %brow, %kic : i64
          %ki_dk = arith.muli %ki, %dk : i64
          %icj = arith.muli %i, %c : i64
          scf.for %j = %zero to %c step %one : i64 {
            %jv = arith.cmpi slt, %j, %r : i64
            %ijv = arith.andi %iv, %jv : i1
            %kjc = arith.minsi %j, %rc0 : i64
            %kj = arith.addi %brow, %kjc : i64
            %kj_dk = arith.muli %kj, %dk : i64
            %acc = scf.for %kk = %zero to %dk step %one iter_args(%a = %zero_f) -> f32 : i64 {
              %a1 = arith.addi %ki_dk, %kk : i64
              %p1 = llvm.getelementptr %k[%a1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1 = llvm.load %p1 : !llvm.ptr -> f32
              %a2 = arith.addi %kj_dk, %kk : i64
              %p2 = llvm.getelementptr %k[%a2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x2 = llvm.load %p2 : !llvm.ptr -> f32
              %pr = arith.mulf %x1, %x2 : f32
              %an = arith.addf %a, %pr : f32
              scf.yield %an : f32
            }
            %val = arith.select %ijv, %acc, %zero_f : f32
            %gi = arith.addi %icj, %j : i64
            %gp = llvm.getelementptr %G[%gi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %val, %gp : f32, !llvm.ptr
          }
        }
        // ---- P = strict_lower(-beta_i G), Sinv = I ----
        scf.for %i = %zero to %c step %one : i64 {
          %iv = arith.cmpi slt, %i, %r : i64
          %ic = arith.minsi %i, %rc0 : i64
          %bi_r = arith.addi %brow, %ic : i64
          %bp = llvm.getelementptr %beta[%bi_r] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %bv = llvm.load %bp : !llvm.ptr -> f32
          %icj = arith.muli %i, %c : i64
          scf.for %j = %zero to %c step %one : i64 {
            %gt = arith.cmpi sgt, %i, %j : i64
            %nz = arith.andi %gt, %iv : i1
            %gi = arith.addi %icj, %j : i64
            %gp = llvm.getelementptr %G[%gi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %gv = llvm.load %gp : !llvm.ptr -> f32
            %bg = arith.mulf %bv, %gv : f32
            %ng = arith.subf %zero_f, %bg : f32
            %pv = arith.select %nz, %ng, %zero_f : f32
            %pp = llvm.getelementptr %P[%gi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %pv, %pp : f32, !llvm.ptr
            %eq = arith.cmpi eq, %i, %j : i64
            %sv = arith.select %eq, %one_f, %zero_f : f32
            %sp = llvm.getelementptr %Sinv[%gi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %sv, %sp : f32, !llvm.ptr
          }
        }
        // ---- doubling rounds ----
        scf.for %rr = %zero to %rounds step %one : i64 {
          // T = P Sinv
          scf.for %i = %zero to %c step %one : i64 {
            %icj = arith.muli %i, %c : i64
            scf.for %j = %zero to %c step %one : i64 {
              %ij = arith.addi %icj, %j : i64
              %acc = scf.for %m = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
                %im = arith.addi %icj, %m : i64
                %p1 = llvm.getelementptr %P[%im] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x1 = llvm.load %p1 : !llvm.ptr -> f32
                %mc = arith.muli %m, %c : i64
                %mj = arith.addi %mc, %j : i64
                %p2 = llvm.getelementptr %Sinv[%mj] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x2 = llvm.load %p2 : !llvm.ptr -> f32
                %pr = arith.mulf %x1, %x2 : f32
                %an = arith.addf %a, %pr : f32
                scf.yield %an : f32
              }
              %tp = llvm.getelementptr %T[%ij] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %acc, %tp : f32, !llvm.ptr
            }
          }
          // Sinv += T
          scf.for %e = %zero to %cc step %one : i64 {
            %p1 = llvm.getelementptr %Sinv[%e] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x1 = llvm.load %p1 : !llvm.ptr -> f32
            %p2 = llvm.getelementptr %T[%e] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x2 = llvm.load %p2 : !llvm.ptr -> f32
            %an = arith.addf %x1, %x2 : f32
            llvm.store %an, %p1 : f32, !llvm.ptr
          }
          // T = P P
          scf.for %i = %zero to %c step %one : i64 {
            %icj = arith.muli %i, %c : i64
            scf.for %j = %zero to %c step %one : i64 {
              %ij = arith.addi %icj, %j : i64
              %acc = scf.for %m = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
                %im = arith.addi %icj, %m : i64
                %p1 = llvm.getelementptr %P[%im] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x1 = llvm.load %p1 : !llvm.ptr -> f32
                %mc = arith.muli %m, %c : i64
                %mj = arith.addi %mc, %j : i64
                %p2 = llvm.getelementptr %P[%mj] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %x2 = llvm.load %p2 : !llvm.ptr -> f32
                %pr = arith.mulf %x1, %x2 : f32
                %an = arith.addf %a, %pr : f32
                scf.yield %an : f32
              }
              %tp = llvm.getelementptr %T[%ij] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %acc, %tp : f32, !llvm.ptr
            }
          }
          // P = T
          scf.for %e = %zero to %cc step %one : i64 {
            %p1 = llvm.getelementptr %T[%e] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x1 = llvm.load %p1 : !llvm.ptr -> f32
            %p2 = llvm.getelementptr %P[%e] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %x1, %p2 : f32, !llvm.ptr
          }
        }
        // ---- Aw, Au (rows < r) ----
        scf.for %i = %zero to %r step %one : i64 {
          %icj = arith.muli %i, %c : i64
          %row = arith.addi %bi_s, %base : i64
          %rowi = arith.addi %row, %i : i64
          %rowc = arith.muli %rowi, %c : i64
          %awb = arith.addi %aw_off, %rowc : i64
          %aub = arith.addi %au_off, %rowc : i64
          scf.for %j = %zero to %c step %one : i64 {
            %ij = arith.addi %icj, %j : i64
            %sp = llvm.getelementptr %Sinv[%ij] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %sv = llvm.load %sp : !llvm.ptr -> f32
            %o1 = arith.addi %awb, %j : i64
            %p1 = llvm.getelementptr %out[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %sv, %p1 : f32, !llvm.ptr
            %o2 = arith.addi %aub, %j : i64
            %p2 = llvm.getelementptr %out[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %sv, %p2 : f32, !llvm.ptr
          }
        }
        // ---- kb = beta K_c, vb = beta V_c (zero padded) ----
        scf.for %i = %zero to %c step %one : i64 {
          %iv = arith.cmpi slt, %i, %r : i64
          %ic = arith.minsi %i, %rc0 : i64
          %bi_r = arith.addi %brow, %ic : i64
          %bp = llvm.getelementptr %beta[%bi_r] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %bv = llvm.load %bp : !llvm.ptr -> f32
          %rowi = arith.addi %brow, %ic : i64
          %row_dk = arith.muli %rowi, %dk : i64
          %row_dv = arith.muli %rowi, %dv : i64
          %i_dk = arith.muli %i, %dk : i64
          %i_dv = arith.muli %i, %dv : i64
          scf.for %kk = %zero to %dk step %one : i64 {
            %a1 = arith.addi %row_dk, %kk : i64
            %p1 = llvm.getelementptr %k[%a1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x1 = llvm.load %p1 : !llvm.ptr -> f32
            %pr = arith.mulf %bv, %x1 : f32
            %vv = arith.select %iv, %pr, %zero_f : f32
            %a2 = arith.addi %i_dk, %kk : i64
            %p2 = llvm.getelementptr %kb[%a2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %vv, %p2 : f32, !llvm.ptr
          }
          scf.for %jj = %zero to %dv step %one : i64 {
            %a1 = arith.addi %row_dv, %jj : i64
            %p1 = llvm.getelementptr %v[%a1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %x1 = llvm.load %p1 : !llvm.ptr -> f32
            %pr = arith.mulf %bv, %x1 : f32
            %vv = arith.select %iv, %pr, %zero_f : f32
            %a2 = arith.addi %i_dv, %jj : i64
            %p2 = llvm.getelementptr %vb[%a2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %vv, %p2 : f32, !llvm.ptr
          }
        }
        // ---- w = Ainv kb, u = Ainv vb (rows < r); store w, u ----
        scf.for %i = %zero to %r step %one : i64 {
          %icj = arith.muli %i, %c : i64
          %i_dk = arith.muli %i, %dk : i64
          %i_dv = arith.muli %i, %dv : i64
          %rowi = arith.addi %brow, %i : i64
          %row_dk = arith.muli %rowi, %dk : i64
          %row_dv = arith.muli %rowi, %dv : i64
          %wb_off = arith.addi %w_off, %row_dk : i64
          %ub_off = arith.addi %u_off, %row_dv : i64
          scf.for %kk = %zero to %dk step %one : i64 {
            %acc = scf.for %j = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
              %ij = arith.addi %icj, %j : i64
              %p1 = llvm.getelementptr %Sinv[%ij] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1 = llvm.load %p1 : !llvm.ptr -> f32
              %jc = arith.muli %j, %dk : i64
              %jk = arith.addi %jc, %kk : i64
              %p2 = llvm.getelementptr %kb[%jk] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x2 = llvm.load %p2 : !llvm.ptr -> f32
              %pr = arith.mulf %x1, %x2 : f32
              %an = arith.addf %a, %pr : f32
              scf.yield %an : f32
            }
            %a1 = arith.addi %i_dk, %kk : i64
            %p1 = llvm.getelementptr %wb[%a1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %acc, %p1 : f32, !llvm.ptr
            %a2 = arith.addi %wb_off, %kk : i64
            %p2 = llvm.getelementptr %out[%a2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %acc, %p2 : f32, !llvm.ptr
          }
          scf.for %jj = %zero to %dv step %one : i64 {
            %acc = scf.for %j = %zero to %c step %one iter_args(%a = %zero_f) -> f32 : i64 {
              %ij = arith.addi %icj, %j : i64
              %p1 = llvm.getelementptr %Sinv[%ij] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1 = llvm.load %p1 : !llvm.ptr -> f32
              %jc = arith.muli %j, %dv : i64
              %jl = arith.addi %jc, %jj : i64
              %p2 = llvm.getelementptr %vb[%jl] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x2 = llvm.load %p2 : !llvm.ptr -> f32
              %pr = arith.mulf %x1, %x2 : f32
              %an = arith.addf %a, %pr : f32
              scf.yield %an : f32
            }
            %a1 = arith.addi %i_dv, %jj : i64
            %p1 = llvm.getelementptr %ub[%a1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %acc, %p1 : f32, !llvm.ptr
            %a2 = arith.addi %ub_off, %jj : i64
            %p2 = llvm.getelementptr %out[%a2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %acc, %p2 : f32, !llvm.ptr
          }
        }
        // ---- v_new = u - w h (rows < r) ----
        scf.for %i = %zero to %r step %one : i64 {
          %i_dk = arith.muli %i, %dk : i64
          %i_dv = arith.muli %i, %dv : i64
          scf.for %jj = %zero to %dv step %one : i64 {
            %up = arith.addi %i_dv, %jj : i64
            %pu = llvm.getelementptr %ub[%up] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %u0 = llvm.load %pu : !llvm.ptr -> f32
            %acc = scf.for %kk = %zero to %dk step %one iter_args(%a = %u0) -> f32 : i64 {
              %wk = arith.addi %i_dk, %kk : i64
              %p1 = llvm.getelementptr %wb[%wk] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1 = llvm.load %p1 : !llvm.ptr -> f32
              %hc = arith.muli %kk, %dv : i64
              %hj = arith.addi %hc, %jj : i64
              %p2 = llvm.getelementptr %hst[%hj] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x2 = llvm.load %p2 : !llvm.ptr -> f32
              %pr = arith.mulf %x1, %x2 : f32
              %an = arith.subf %a, %pr : f32
              scf.yield %an : f32
            }
            %vp = llvm.getelementptr %vnew[%up] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %acc, %vp : f32, !llvm.ptr
          }
        }
        // ---- o = q h + tril(q K_c^T) v_new (rows < r) ----
        scf.for %i = %zero to %r step %one : i64 {
          %rowi = arith.addi %brow, %i : i64
          %row_dk = arith.muli %rowi, %dk : i64
          %row_dv = arith.muli %rowi, %dv : i64
          %o_off_i = arith.addi %row_dv, %zero : i64
          scf.for %jj = %zero to %dv step %one : i64 {
            %acc = scf.for %kk = %zero to %dk step %one iter_args(%a = %zero_f) -> f32 : i64 {
              %qk = arith.addi %row_dk, %kk : i64
              %p1 = llvm.getelementptr %q[%qk] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1 = llvm.load %p1 : !llvm.ptr -> f32
              %hc = arith.muli %kk, %dv : i64
              %hj = arith.addi %hc, %jj : i64
              %p2 = llvm.getelementptr %hst[%hj] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x2 = llvm.load %p2 : !llvm.ptr -> f32
              %pr = arith.mulf %x1, %x2 : f32
              %an = arith.addf %a, %pr : f32
              scf.yield %an : f32
            }
            %oi = arith.addi %o_off_i, %jj : i64
            %op = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %acc, %op : f32, !llvm.ptr
          }
          %i1 = arith.addi %i, %one : i64
          scf.for %j = %zero to %i1 step %one : i64 {
            %rowj = arith.addi %brow, %j : i64
            %rowj_dk = arith.muli %rowj, %dk : i64
            %attn = scf.for %kk = %zero to %dk step %one iter_args(%a = %zero_f) -> f32 : i64 {
              %qk = arith.addi %row_dk, %kk : i64
              %p1 = llvm.getelementptr %q[%qk] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1 = llvm.load %p1 : !llvm.ptr -> f32
              %kk2 = arith.addi %rowj_dk, %kk : i64
              %p2 = llvm.getelementptr %k[%kk2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x2 = llvm.load %p2 : !llvm.ptr -> f32
              %pr = arith.mulf %x1, %x2 : f32
              %an = arith.addf %a, %pr : f32
              scf.yield %an : f32
            }
            %jc = arith.muli %j, %dv : i64
            scf.for %jj = %zero to %dv step %one : i64 {
              %vj = arith.addi %jc, %jj : i64
              %p1 = llvm.getelementptr %vnew[%vj] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1 = llvm.load %p1 : !llvm.ptr -> f32
              %pr = arith.mulf %attn, %x1 : f32
              %oi = arith.addi %o_off_i, %jj : i64
              %p2 = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x2 = llvm.load %p2 : !llvm.ptr -> f32
              %an = arith.addf %x2, %pr : f32
              llvm.store %an, %p2 : f32, !llvm.ptr
            }
          }
        }
        // ---- h' = h + K_c^T v_new; store S[ci+1] ----
        scf.for %kk = %zero to %dk step %one : i64 {
          %kc = arith.muli %kk, %dv : i64
          scf.for %jj = %zero to %dv step %one : i64 {
            %hj = arith.addi %kc, %jj : i64
            %hp = llvm.getelementptr %hst[%hj] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %h0 = llvm.load %hp : !llvm.ptr -> f32
            %acc = scf.for %i = %zero to %r step %one iter_args(%a = %h0) -> f32 : i64 {
              %rowi = arith.addi %brow, %i : i64
              %row_dk = arith.muli %rowi, %dk : i64
              %a1 = arith.addi %row_dk, %kk : i64
              %p1 = llvm.getelementptr %k[%a1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x1 = llvm.load %p1 : !llvm.ptr -> f32
              %ic = arith.muli %i, %dv : i64
              %ij = arith.addi %ic, %jj : i64
              %p2 = llvm.getelementptr %vnew[%ij] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %x2 = llvm.load %p2 : !llvm.ptr -> f32
              %pr = arith.mulf %x1, %x2 : f32
              %an = arith.addf %a, %pr : f32
              scf.yield %an : f32
            }
            %np = llvm.getelementptr %hn[%hj] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %acc, %np : f32, !llvm.ptr
            %ci1 = arith.addi %ci, %one : i64
            %sb = arith.muli %bi, %nc1 : i64
            %sc = arith.addi %sb, %ci1 : i64
            %sc2 = arith.muli %sc, %dkdv : i64
            %se = arith.addi %sc2, %hj : i64
            %so = arith.addi %s_dv, %se : i64
            %op = llvm.getelementptr %out[%so] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %acc, %op : f32, !llvm.ptr
          }
        }
        // h = h'
        scf.for %e = %zero to %dkdv step %one : i64 {
          %p1 = llvm.getelementptr %hn[%e] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %x1 = llvm.load %p1 : !llvm.ptr -> f32
          %p2 = llvm.getelementptr %hst[%e] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %x1, %p2 : f32, !llvm.ptr
        }
      }
    }
    return %ok : i32
  }
}
