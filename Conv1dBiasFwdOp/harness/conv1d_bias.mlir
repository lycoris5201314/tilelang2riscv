// Baseline (direct translation) of TileOps Conv1dBiasFwdOp on the ame_current target.
// Scalar FP32 reference loop: for each (batch, output channel, output position)
// accumulate x[n, cin, l_in*stride + k*dil - pad] * w[co, ci, k] over the input
// channel group and the kernel tap, skipping taps that fall outside the input row,
// then add bias[co] before the single store of the row.
// No AME matrix state is used in the baseline; the ABI is fixed by the driver.
module {
  func.func @ame_conv1d_bias(%x: !llvm.ptr, %w: !llvm.ptr, %b: !llvm.ptr, %out: !llvm.ptr, %n: i64, %c_in: i64, %l_in: i64, %c_out: i64, %kw: i64, %stride: i64, %pad: i64, %dil: i64, %groups: i64) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %zero_f = arith.constant 0.0 : f32
    %ok = arith.constant 0 : i32
    %c_in_g = arith.divsi %c_in, %groups : i64
    %cpg = arith.divsi %c_out, %groups : i64
    %km1 = arith.subi %kw, %one : i64
    %span = arith.muli %dil, %km1 : i64
    %p2 = arith.muli %pad, %two : i64
    %num = arith.subi %l_in, %span : i64
    %num2 = arith.addi %num, %p2 : i64
    %num3 = arith.subi %num2, %one : i64
    %l_out0 = arith.divsi %num3, %stride : i64
    %l_out = arith.addi %l_out0, %one : i64
    scf.for %bch = %zero to %n step %one : i64 {
      %xrow0 = arith.muli %bch, %c_in : i64
      %orow0 = arith.muli %bch, %c_out : i64
      scf.for %co = %zero to %c_out step %one : i64 {
        %g = arith.divsi %co, %cpg : i64
        %g_base = arith.muli %g, %c_in_g : i64
        %xrow = arith.addi %xrow0, %g_base : i64
        %wrow = arith.muli %co, %c_in_g : i64
        %orow = arith.addi %orow0, %co : i64
        %obase = arith.muli %orow, %l_out : i64
        %bp = llvm.getelementptr %b[%co] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %bv = llvm.load %bp : !llvm.ptr -> f32
        scf.for %lo = %zero to %l_out step %one : i64 {
          %acc = scf.for %ci = %zero to %c_in_g step %one iter_args(%s = %zero_f) -> f32 : i64 {
            %xr = arith.addi %xrow, %ci : i64
            %xbase = arith.muli %xr, %l_in : i64
            %wr = arith.addi %wrow, %ci : i64
            %wbase = arith.muli %wr, %kw : i64
            %part = scf.for %k = %zero to %kw step %one iter_args(%a = %s) -> f32 : i64 {
              %ii0 = arith.muli %lo, %stride : i64
              %kd = arith.muli %k, %dil : i64
              %ii1 = arith.addi %ii0, %kd : i64
              %ii = arith.subi %ii1, %pad : i64
              %in_lo = arith.cmpi sge, %ii, %zero : i64
              %in_hi = arith.cmpi slt, %ii, %l_in : i64
              %valid = arith.andi %in_lo, %in_hi : i1
              %next = scf.if %valid -> (f32) {
                %xi = arith.addi %xbase, %ii : i64
                %xp = llvm.getelementptr %x[%xi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                %xv = llvm.load %xp : !llvm.ptr -> f32
                %wi = arith.addi %wbase, %k : i64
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
            scf.yield %part : f32
          }
          %res = arith.addf %acc, %bv : f32
          %oi = arith.addi %obase, %lo : i64
          %op = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %res, %op : f32, !llvm.ptr
        }
      }
    }
    return %ok : i32
  }
}
