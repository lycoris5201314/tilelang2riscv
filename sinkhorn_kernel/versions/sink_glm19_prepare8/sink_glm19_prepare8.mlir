// RVV preparation -> AME exp2 -> RVV softmax and Sinkhorn normalization.
// In-place specialization: x == out, group-of-8 loop with loop-carried pointer induction.
!m = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>
module {
 llvm.func internal @compute(%p: !llvm.ptr, %n: i64) -> i64 {
  %z = llvm.mlir.constant(0 : i64) : i64
  %one = llvm.mlir.constant(1 : i64) : i64
  %c8 = llvm.mlir.constant(8 : i64) : i64
  %m8 = llvm.mlir.constant(-8 : i64) : i64
  %e16 = llvm.mlir.constant(16 : i64) : i64
  %e32 = llvm.mlir.constant(32 : i64) : i64
  %e48 = llvm.mlir.constant(48 : i64) : i64
  %e64 = llvm.mlir.constant(64 : i64) : i64
  %e80 = llvm.mlir.constant(80 : i64) : i64
  %e96 = llvm.mlir.constant(96 : i64) : i64
  %e112 = llvm.mlir.constant(112 : i64) : i64
  %e128 = llvm.mlir.constant(128 : i64) : i64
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
  %limit = llvm.and %n,%m8 : i64
  %hasgroup = llvm.icmp "ne" %limit,%z : i64
  llvm.cond_br %hasgroup,^group(%p,%z,%initial : !llvm.ptr,i64,!m),^tailentry(%p,%z,%initial : !llvm.ptr,i64,!m)
 ^group(%gp: !llvm.ptr,%gt: i64,%gold: !m):
  %gv0 = ame.mls.rm %gold,%gp : (!m,!llvm.ptr) -> !m
  %ge0 = ame.mexp2.ew %gv0,%gv0 : (!m,!m) -> !m
  ame.mss.rm %ge0,%gp : (!m,!llvm.ptr) -> ()
  %p1 = llvm.getelementptr %gp[%e16] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv1 = ame.mls.rm %ge0,%p1 : (!m,!llvm.ptr) -> !m
  %ge1 = ame.mexp2.ew %gv1,%gv1 : (!m,!m) -> !m
  ame.mss.rm %ge1,%p1 : (!m,!llvm.ptr) -> ()
  %p2 = llvm.getelementptr %gp[%e32] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv2 = ame.mls.rm %ge1,%p2 : (!m,!llvm.ptr) -> !m
  %ge2 = ame.mexp2.ew %gv2,%gv2 : (!m,!m) -> !m
  ame.mss.rm %ge2,%p2 : (!m,!llvm.ptr) -> ()
  %p3 = llvm.getelementptr %gp[%e48] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv3 = ame.mls.rm %ge2,%p3 : (!m,!llvm.ptr) -> !m
  %ge3 = ame.mexp2.ew %gv3,%gv3 : (!m,!m) -> !m
  ame.mss.rm %ge3,%p3 : (!m,!llvm.ptr) -> ()
  %p4 = llvm.getelementptr %gp[%e64] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv4 = ame.mls.rm %ge3,%p4 : (!m,!llvm.ptr) -> !m
  %ge4 = ame.mexp2.ew %gv4,%gv4 : (!m,!m) -> !m
  ame.mss.rm %ge4,%p4 : (!m,!llvm.ptr) -> ()
  %p5 = llvm.getelementptr %gp[%e80] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv5 = ame.mls.rm %ge4,%p5 : (!m,!llvm.ptr) -> !m
  %ge5 = ame.mexp2.ew %gv5,%gv5 : (!m,!m) -> !m
  ame.mss.rm %ge5,%p5 : (!m,!llvm.ptr) -> ()
  %p6 = llvm.getelementptr %gp[%e96] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv6 = ame.mls.rm %ge5,%p6 : (!m,!llvm.ptr) -> !m
  %ge6 = ame.mexp2.ew %gv6,%gv6 : (!m,!m) -> !m
  ame.mss.rm %ge6,%p6 : (!m,!llvm.ptr) -> ()
  %p7 = llvm.getelementptr %gp[%e112] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv7 = ame.mls.rm %ge6,%p7 : (!m,!llvm.ptr) -> !m
  %ge7 = ame.mexp2.ew %gv7,%gv7 : (!m,!m) -> !m
  ame.mss.rm %ge7,%p7 : (!m,!llvm.ptr) -> ()
  %gnextp = llvm.getelementptr %gp[%e128] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gnext = llvm.add %gt,%c8 : i64
  %gmore = llvm.icmp "slt" %gnext,%limit : i64
  llvm.cond_br %gmore,^group(%gnextp,%gnext,%ge7 : !llvm.ptr,i64,!m),^tailentry(%gnextp,%gnext,%ge7 : !llvm.ptr,i64,!m)
 ^tailentry(%tp: !llvm.ptr,%tstart: i64,%told: !m):
  %hastail = llvm.icmp "slt" %tstart,%n : i64
  llvm.cond_br %hastail,^token(%tp,%tstart,%told : !llvm.ptr,i64,!m),^done
 ^token(%tk: !llvm.ptr,%t: i64,%old: !m):
  %value = ame.mls.rm %old,%tk : (!m,!llvm.ptr) -> !m
  %ex = ame.mexp2.ew %value,%value : (!m,!m) -> !m
  ame.mss.rm %ex,%tk : (!m,!llvm.ptr) -> ()
  %tnextp = llvm.getelementptr %tk[%e16] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %next = llvm.add %t,%one : i64
  %more = llvm.icmp "slt" %next,%n : i64
  llvm.cond_br %more,^token(%tnextp,%next,%ex : !llvm.ptr,i64,!m),^done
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
  %status = llvm.call @compute(%out,%n) : (!llvm.ptr,i64) -> i64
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
