// RVV preparation -> AME exp2 -> RVV softmax and Sinkhorn normalization.
!m = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>
module {
 llvm.func internal @compute(%x: !llvm.ptr, %out: !llvm.ptr, %n: i64, %k: i64, %e: i64, %den: i64, %rounds: i64, %tmp: !llvm.ptr) -> i64 {
  %z = llvm.mlir.constant(0 : i64) : i64
  %one = llvm.mlir.constant(1 : i64) : i64
  %sz = llvm.mlir.constant(16 : i64) : i64
  %dtype = llvm.mlir.constant(540016928 : i64) : i64
  %owner = ame.acquire %z : (i64) -> i64
  %ob = llvm.and %owner,%one : i64
  %yes = llvm.icmp "ne" %ob,%z : i64
  llvm.cond_br %yes,^owned,^fail
 ^fail:
  llvm.return %one : i64
 ^owned:
  llvm.inline_asm has_side_effects "csrw 0x800, zero", "~{memory}" : () -> ()
  llvm.inline_asm has_side_effects "csrw 0xcc2, $0", "r,~{memory}" %dtype : (i64) -> ()
  %seed = llvm.mlir.undef : !m
  %initial = ame.msettyp %seed,%dtype : (!m,i64) -> !m
  llvm.br ^token(%z,%initial : i64,!m)
 ^token(%t: i64,%old: !m):
  %offset = llvm.mul %t,%sz : i64
  %xp = llvm.getelementptr %x[%offset] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %yp = llvm.getelementptr %out[%offset] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %value = ame.mls.rm %old,%xp : (!m,!llvm.ptr) -> !m
  %ex = ame.mexp2.ew %value,%value : (!m,!m) -> !m
  ame.mss.rm %ex,%yp : (!m,!llvm.ptr) -> ()
  %next = llvm.add %t,%one : i64
  %more = llvm.icmp "slt" %next,%n : i64
  llvm.cond_br %more,^token(%next,%ex : i64,!m),^done
 ^done:
  %status = llvm.inline_asm has_side_effects "csrr $0, 0x800", "=r,~{memory}" : () -> i64
  %bad = llvm.and %status,%one : i64
  ame.release : () -> ()
  llvm.return %bad : i64
 }
 llvm.func @sink_rvv_prepare(!llvm.ptr,!llvm.ptr,i64)
 llvm.func @sink_rvv_finish(!llvm.ptr,i64,i64)
 llvm.func @kernel(%x: !llvm.ptr, %out: !llvm.ptr, %n: i64, %k: i64, %e: i64, %den: i64, %rounds: i64, %tmp: !llvm.ptr) -> i64 {
  %zero = llvm.mlir.constant(0 : i64) : i64
  %empty = llvm.icmp "eq" %n,%zero : i64
  llvm.cond_br %empty,^done,^run
 ^run:
  llvm.call @sink_rvv_prepare(%x,%out,%n) : (!llvm.ptr,!llvm.ptr,i64) -> ()
  %status = llvm.call @compute(%out,%out,%n,%k,%e,%den,%rounds,%tmp) : (!llvm.ptr,!llvm.ptr,i64,i64,i64,i64,i64,!llvm.ptr) -> i64
  %good = llvm.icmp "eq" %status,%zero : i64
  llvm.cond_br %good,^finish,^error
 ^finish:
  llvm.call @sink_rvv_finish(%out,%n,%rounds) : (!llvm.ptr,i64,i64) -> ()
  llvm.br ^done
 ^error:
  llvm.return %status : i64
 ^done:
  llvm.return %zero : i64
 }
}
