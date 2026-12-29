// Baseline (direct translation) of TileOps Conv3dBiasFwdOp on the ame_current target.
// Scalar FP32 reference loop over (batch, output channel, output depth, output row,
// output column): acc = bias[co]; for each (input channel of the group, kernel depth,
// kernel row, kernel column) accumulate
// x[n, g*Cin_g+ci, od*stride+kd*dil-pad, oh*stride+kh*dil-pad, ow*stride+kw*dil-pad]
// * w[co,ci,kd,kh,kw] in fp32, skipping taps that fall outside the input volume.
// NCDHW layout. No AME matrix state is used in the baseline; the ABI is fixed by the driver.
module {
  func.func @ame_conv3d_bias(%x: !llvm.ptr, %w: !llvm.ptr, %b: !llvm.ptr, %out: !llvm.ptr, %n: i64, %c_in: i64, %d: i64, %h: i64, %wd: i64, %c_out: i64, %kd: i64, %kh: i64, %kw: i64, %stride: i64, %pad: i64, %dil: i64, %groups: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %zero_f = arith.constant 0.0 : f32
    %ok = arith.constant 0 : i32
    %c_in_g = arith.divsi %c_in, %groups : i64
    %cpg = arith.divsi %c_out, %groups : i64
    %kdm1 = arith.subi %kd, %one : i64
    %khm1 = arith.subi %kh, %one : i64
    %kwm1 = arith.subi %kw, %one : i64
    %dspan = arith.muli %dil, %kdm1 : i64
    %hspan = arith.muli %dil, %khm1 : i64
    %wspan = arith.muli %dil, %kwm1 : i64
    %p2 = arith.muli %pad, %two : i64
    %dn = arith.subi %d, %dspan : i64
    %dn1 = arith.addi %dn, %p2 : i64
    %dn2 = arith.subi %dn1, %one : i64
    %do0 = arith.divsi %dn2, %stride : i64
    %d_out = arith.addi %do0, %one : i64
    %hn = arith.subi %h, %hspan : i64
    %hn1 = arith.addi %hn, %p2 : i64
    %hn2 = arith.subi %hn1, %one : i64
    %ho0 = arith.divsi %hn2, %stride : i64
    %h_out = arith.addi %ho0, %one : i64
    %wn = arith.subi %wd, %wspan : i64
    %wn1 = arith.addi %wn, %p2 : i64
    %wn2 = arith.subi %wn1, %one : i64
    %wo0 = arith.divsi %wn2, %stride : i64
    %w_out = arith.addi %wo0, %one : i64
    %hw_in = arith.muli %h, %wd : i64
    %hw_out = arith.muli %h_out, %w_out : i64
    %dhw_out = arith.muli %d_out, %hw_out : i64
    %khwk = arith.muli %kh, %kw : i64
    scf.for %nb = %zero to %n step %one : i64 {
      %xrow0 = arith.muli %nb, %c_in : i64
      %orow0 = arith.muli %nb, %c_out : i64
      scf.for %co = %zero to %c_out step %one : i64 {
        %g = arith.divsi %co, %cpg : i64
        %g_base = arith.muli %g, %c_in_g : i64
        %xrow = arith.addi %xrow0, %g_base : i64
        %wrow = arith.muli %co, %c_in_g : i64
        %orow = arith.addi %orow0, %co : i64
        %obase = arith.muli %orow, %dhw_out : i64
        %bp = llvm.getelementptr %b[%co] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %bv = llvm.load %bp : !llvm.ptr -> f32
        scf.for %od = %zero to %d_out step %one : i64 {
          %ods = arith.muli %od, %stride : i64
          %odhw = arith.muli %od, %hw_out : i64
          scf.for %oh = %zero to %h_out step %one : i64 {
            %ohs = arith.muli %oh, %stride : i64
            %ohw = arith.muli %oh, %w_out : i64
            scf.for %ow = %zero to %w_out step %one : i64 {
              %ows = arith.muli %ow, %stride : i64
              %acc1 = scf.for %ci = %zero to %c_in_g step %one iter_args(%s = %bv) -> f32 : i64 {
                %xr = arith.addi %xrow, %ci : i64
                %xbase0 = arith.muli %xr, %d : i64
                %xbase = arith.muli %xbase0, %hw_in : i64
                %wr = arith.addi %wrow, %ci : i64
                %wbase = arith.muli %wr, %kd : i64
                %wbase2 = arith.muli %wbase, %khwk : i64
                %acc2 = scf.for %kdr = %zero to %kd step %one iter_args(%s2 = %s) -> f32 : i64 {
                  %idd = arith.muli %kdr, %dil : i64
                  %id1 = arith.addi %ods, %idd : i64
                  %id = arith.subi %id1, %pad : i64
                  %in_d_lo = arith.cmpi sge, %id, %zero : i64
                  %in_d_hi = arith.cmpi slt, %id, %d : i64
                  %in_d = arith.andi %in_d_lo, %in_d_hi : i1
                  %kdrkh = arith.muli %kdr, %kh : i64
                  %acc3 = scf.for %khr = %zero to %kh step %one iter_args(%s3 = %s2) -> f32 : i64 {
                    %ihd = arith.muli %khr, %dil : i64
                    %ih1 = arith.addi %ohs, %ihd : i64
                    %ih = arith.subi %ih1, %pad : i64
                    %in_h_lo = arith.cmpi sge, %ih, %zero : i64
                    %in_h_hi = arith.cmpi slt, %ih, %h : i64
                    %in_h = arith.andi %in_h_lo, %in_h_hi : i1
                    %in_dh = arith.andi %in_d, %in_h : i1
                    %kdrkhkw = arith.muli %kdrkh, %kw : i64
                    %acc4 = scf.for %kwr = %zero to %kw step %one iter_args(%a = %s3) -> f32 : i64 {
                      %iwd = arith.muli %kwr, %dil : i64
                      %iw1 = arith.addi %ows, %iwd : i64
                      %iw = arith.subi %iw1, %pad : i64
                      %in_w_lo = arith.cmpi sge, %iw, %zero : i64
                      %in_w_hi = arith.cmpi slt, %iw, %wd : i64
                      %in_w = arith.andi %in_w_lo, %in_w_hi : i1
                      %valid = arith.andi %in_dh, %in_w : i1
                      %next = scf.if %valid -> (f32) {
                        %ids = arith.muli %id, %hw_in : i64
                        %ihs = arith.muli %ih, %wd : i64
                        %xi0 = arith.addi %xbase, %ids : i64
                        %xi1 = arith.addi %xi0, %ihs : i64
                        %xi = arith.addi %xi1, %iw : i64
                        %xp = llvm.getelementptr %x[%xi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %xv = llvm.load %xp : !llvm.ptr -> f32
                        %khrkw = arith.muli %khr, %kw : i64
                        %wi0 = arith.addi %wbase2, %kdrkhkw : i64
                        %wi1 = arith.addi %wi0, %khrkw : i64
                        %wi = arith.addi %wi1, %kwr : i64
                        %wp = llvm.getelementptr %w[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                        %wv = llvm.load %wp : !llvm.ptr -> f32
                        %prod = arith.mulf %xv, %wv : f32
                        %sum = arith.addf %a, %prod : f32
                        scf.yield %sum : f32
                      } else {
                        scf.yield %a : f32
                      }
                      scf.yield %next : f32
                    }
                    scf.yield %acc4 : f32
                  }
                  scf.yield %acc3 : f32
                }
                scf.yield %acc2 : f32
              }
              %oi0 = arith.addi %obase, %odhw : i64
              %oi1 = arith.addi %oi0, %ohw : i64
              %oi = arith.addi %oi1, %ow : i64
              %op = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              llvm.store %acc1, %op : f32, !llvm.ptr
            }
          }
        }
      }
    }
    return %ok : i32
  }
}
