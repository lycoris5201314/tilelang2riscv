// Ztt v0.6, 4x4 matrix per token. Public ABI accepts the original contiguous FP32 buffer.
!m = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>
module {
 llvm.func internal @compute(%x: !llvm.ptr, %out: !llvm.ptr, %n: i64, %k: i64, %e: i64, %den: i64, %rounds: i64, %tmp: !llvm.ptr) -> i64 {
  %z = llvm.mlir.constant(0 : i64) : i64
  %one = llvm.mlir.constant(1 : i64) : i64
  %sz = llvm.mlir.constant(16 : i64) : i64
  %dtype = llvm.mlir.constant(540016928 : i64) : i64
  %epsbits = llvm.mlir.constant(897988541 : i64) : i64
  %l2bits = llvm.mlir.constant(1069066811 : i64) : i64
  %owner = ame.acquire %z : (i64) -> i64
  %ob = llvm.and %owner, %one : i64
  %yes = llvm.icmp "ne" %ob, %z : i64
  llvm.cond_br %yes, ^owned, ^fail
 ^fail:
  llvm.return %one : i64
 ^owned:
  llvm.inline_asm has_side_effects "csrw 0x800, zero", "~{memory}" : () -> ()
  llvm.inline_asm has_side_effects "csrw 0xcc2, $0", "r,~{memory}" %dtype : (i64) -> ()
  %seed = llvm.mlir.undef : !m
  %mat_initial = ame.msettyp %seed,%dtype : (!m,i64) -> !m
  %acc_initial = ame.msettyp %seed,%dtype : (!m,i64) -> !m
  llvm.br ^token(%z,%mat_initial,%acc_initial : i64,!m,!m)
 ^token(%t: i64,%oldmat: !m,%oldacc: !m):
  %idx = llvm.mul %t, %sz : i64
  %xp = llvm.getelementptr %x[%idx] : (!llvm.ptr,i64) -> !llvm.ptr, f32
  %yp = llvm.getelementptr %out[%idx] : (!llvm.ptr,i64) -> !llvm.ptr, f32
  %mat = ame.mls.rm %oldmat, %xp : (!m,!llvm.ptr) -> !m
  %mx = ame.mreducemax.row %oldacc, %mat : (!m,!m) -> !m
  %shift = ame.msub.ew %mat, %mx, %mat : (!m,!m,!m) -> !m
  %arg = ame.mmul.ew.x %shift,%l2bits,%shift : (!m,i64,!m) -> !m
  %exp = ame.mexp2.ew %arg, %arg : (!m,!m) -> !m
  %sum = ame.mreduceadd.row %mx, %exp : (!m,!m) -> !m
  %inv = ame.mrec.ew %sum, %sum : (!m,!m) -> !m
  %stable = ame.mmuladd.ew.x %exp,%epsbits,%inv : (!m,i64,!m) -> !m
  ame.mss.rm %stable,%yp : (!m,!llvm.ptr) -> ()
  %nextt = llvm.add %t,%one : i64
  %moret = llvm.icmp "slt" %nextt,%n : i64
  llvm.cond_br %moret,^token(%nextt,%stable,%inv : i64,!m,!m),^done
 ^done:
  %status = llvm.inline_asm has_side_effects "csrr $0, 0x800", "=r,~{memory}" : () -> i64
  %bad = llvm.and %status,%one : i64
  ame.release : () -> ()
  llvm.return %bad : i64
 }
 llvm.func @sink_rvv_normalize(!llvm.ptr,i64,i64)
 llvm.func @kernel(%x: !llvm.ptr, %out: !llvm.ptr, %n: i64, %k: i64, %e: i64, %den: i64, %rounds: i64, %tmp: !llvm.ptr) -> i64 {
  %zero = llvm.mlir.constant(0 : i64) : i64
  %empty = llvm.icmp "eq" %n,%zero : i64
  llvm.cond_br %empty,^done,^run
 ^run:
  %status = llvm.call @compute(%x,%out,%n,%k,%e,%den,%rounds,%tmp) : (!llvm.ptr,!llvm.ptr,i64,i64,i64,i64,i64,!llvm.ptr) -> i64
  %good = llvm.icmp "eq" %status,%zero : i64
  llvm.cond_br %good,^normalize,^error
 ^normalize:
  llvm.call @sink_rvv_normalize(%out,%n,%rounds) : (!llvm.ptr,i64,i64) -> ()
  llvm.br ^done
 ^error:
  llvm.return %status : i64
 ^done:
  llvm.return %zero : i64
 }
}
