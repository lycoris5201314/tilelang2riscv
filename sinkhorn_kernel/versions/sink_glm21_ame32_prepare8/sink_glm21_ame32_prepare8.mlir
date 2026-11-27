// RVV preparation -> AME exp2 -> RVV softmax and Sinkhorn normalization.
// In-place specialization: x == out, group-of-32 loop with loop-carried pointer induction.
!m = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>
module {
 llvm.func internal @compute(%p: !llvm.ptr, %n: i64) -> i64 {
  %z = llvm.mlir.constant(0 : i64) : i64
  %one = llvm.mlir.constant(1 : i64) : i64
  %c32 = llvm.mlir.constant(32 : i64) : i64
  %m32 = llvm.mlir.constant(-32 : i64) : i64
  %e16 = llvm.mlir.constant(16 : i64) : i64
  %e32 = llvm.mlir.constant(32 : i64) : i64
  %e48 = llvm.mlir.constant(48 : i64) : i64
  %e64 = llvm.mlir.constant(64 : i64) : i64
  %e80 = llvm.mlir.constant(80 : i64) : i64
  %e96 = llvm.mlir.constant(96 : i64) : i64
  %e112 = llvm.mlir.constant(112 : i64) : i64
  %e128 = llvm.mlir.constant(128 : i64) : i64
  %e144 = llvm.mlir.constant(144 : i64) : i64
  %e160 = llvm.mlir.constant(160 : i64) : i64
  %e176 = llvm.mlir.constant(176 : i64) : i64
  %e192 = llvm.mlir.constant(192 : i64) : i64
  %e208 = llvm.mlir.constant(208 : i64) : i64
  %e224 = llvm.mlir.constant(224 : i64) : i64
  %e240 = llvm.mlir.constant(240 : i64) : i64
  %e256 = llvm.mlir.constant(256 : i64) : i64
  %e272 = llvm.mlir.constant(272 : i64) : i64
  %e288 = llvm.mlir.constant(288 : i64) : i64
  %e304 = llvm.mlir.constant(304 : i64) : i64
  %e320 = llvm.mlir.constant(320 : i64) : i64
  %e336 = llvm.mlir.constant(336 : i64) : i64
  %e352 = llvm.mlir.constant(352 : i64) : i64
  %e368 = llvm.mlir.constant(368 : i64) : i64
  %e384 = llvm.mlir.constant(384 : i64) : i64
  %e400 = llvm.mlir.constant(400 : i64) : i64
  %e416 = llvm.mlir.constant(416 : i64) : i64
  %e432 = llvm.mlir.constant(432 : i64) : i64
  %e448 = llvm.mlir.constant(448 : i64) : i64
  %e464 = llvm.mlir.constant(464 : i64) : i64
  %e480 = llvm.mlir.constant(480 : i64) : i64
  %e496 = llvm.mlir.constant(496 : i64) : i64
  %e512 = llvm.mlir.constant(512 : i64) : i64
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
  %limit = llvm.and %n,%m32 : i64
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
  %p8 = llvm.getelementptr %gp[%e128] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv8 = ame.mls.rm %ge7,%p8 : (!m,!llvm.ptr) -> !m
  %ge8 = ame.mexp2.ew %gv8,%gv8 : (!m,!m) -> !m
  ame.mss.rm %ge8,%p8 : (!m,!llvm.ptr) -> ()
  %p9 = llvm.getelementptr %gp[%e144] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv9 = ame.mls.rm %ge8,%p9 : (!m,!llvm.ptr) -> !m
  %ge9 = ame.mexp2.ew %gv9,%gv9 : (!m,!m) -> !m
  ame.mss.rm %ge9,%p9 : (!m,!llvm.ptr) -> ()
  %p10 = llvm.getelementptr %gp[%e160] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv10 = ame.mls.rm %ge9,%p10 : (!m,!llvm.ptr) -> !m
  %ge10 = ame.mexp2.ew %gv10,%gv10 : (!m,!m) -> !m
  ame.mss.rm %ge10,%p10 : (!m,!llvm.ptr) -> ()
  %p11 = llvm.getelementptr %gp[%e176] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv11 = ame.mls.rm %ge10,%p11 : (!m,!llvm.ptr) -> !m
  %ge11 = ame.mexp2.ew %gv11,%gv11 : (!m,!m) -> !m
  ame.mss.rm %ge11,%p11 : (!m,!llvm.ptr) -> ()
  %p12 = llvm.getelementptr %gp[%e192] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv12 = ame.mls.rm %ge11,%p12 : (!m,!llvm.ptr) -> !m
  %ge12 = ame.mexp2.ew %gv12,%gv12 : (!m,!m) -> !m
  ame.mss.rm %ge12,%p12 : (!m,!llvm.ptr) -> ()
  %p13 = llvm.getelementptr %gp[%e208] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv13 = ame.mls.rm %ge12,%p13 : (!m,!llvm.ptr) -> !m
  %ge13 = ame.mexp2.ew %gv13,%gv13 : (!m,!m) -> !m
  ame.mss.rm %ge13,%p13 : (!m,!llvm.ptr) -> ()
  %p14 = llvm.getelementptr %gp[%e224] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv14 = ame.mls.rm %ge13,%p14 : (!m,!llvm.ptr) -> !m
  %ge14 = ame.mexp2.ew %gv14,%gv14 : (!m,!m) -> !m
  ame.mss.rm %ge14,%p14 : (!m,!llvm.ptr) -> ()
  %p15 = llvm.getelementptr %gp[%e240] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv15 = ame.mls.rm %ge14,%p15 : (!m,!llvm.ptr) -> !m
  %ge15 = ame.mexp2.ew %gv15,%gv15 : (!m,!m) -> !m
  ame.mss.rm %ge15,%p15 : (!m,!llvm.ptr) -> ()
  %p16 = llvm.getelementptr %gp[%e256] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv16 = ame.mls.rm %ge15,%p16 : (!m,!llvm.ptr) -> !m
  %ge16 = ame.mexp2.ew %gv16,%gv16 : (!m,!m) -> !m
  ame.mss.rm %ge16,%p16 : (!m,!llvm.ptr) -> ()
  %p17 = llvm.getelementptr %gp[%e272] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv17 = ame.mls.rm %ge16,%p17 : (!m,!llvm.ptr) -> !m
  %ge17 = ame.mexp2.ew %gv17,%gv17 : (!m,!m) -> !m
  ame.mss.rm %ge17,%p17 : (!m,!llvm.ptr) -> ()
  %p18 = llvm.getelementptr %gp[%e288] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv18 = ame.mls.rm %ge17,%p18 : (!m,!llvm.ptr) -> !m
  %ge18 = ame.mexp2.ew %gv18,%gv18 : (!m,!m) -> !m
  ame.mss.rm %ge18,%p18 : (!m,!llvm.ptr) -> ()
  %p19 = llvm.getelementptr %gp[%e304] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv19 = ame.mls.rm %ge18,%p19 : (!m,!llvm.ptr) -> !m
  %ge19 = ame.mexp2.ew %gv19,%gv19 : (!m,!m) -> !m
  ame.mss.rm %ge19,%p19 : (!m,!llvm.ptr) -> ()
  %p20 = llvm.getelementptr %gp[%e320] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv20 = ame.mls.rm %ge19,%p20 : (!m,!llvm.ptr) -> !m
  %ge20 = ame.mexp2.ew %gv20,%gv20 : (!m,!m) -> !m
  ame.mss.rm %ge20,%p20 : (!m,!llvm.ptr) -> ()
  %p21 = llvm.getelementptr %gp[%e336] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv21 = ame.mls.rm %ge20,%p21 : (!m,!llvm.ptr) -> !m
  %ge21 = ame.mexp2.ew %gv21,%gv21 : (!m,!m) -> !m
  ame.mss.rm %ge21,%p21 : (!m,!llvm.ptr) -> ()
  %p22 = llvm.getelementptr %gp[%e352] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv22 = ame.mls.rm %ge21,%p22 : (!m,!llvm.ptr) -> !m
  %ge22 = ame.mexp2.ew %gv22,%gv22 : (!m,!m) -> !m
  ame.mss.rm %ge22,%p22 : (!m,!llvm.ptr) -> ()
  %p23 = llvm.getelementptr %gp[%e368] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv23 = ame.mls.rm %ge22,%p23 : (!m,!llvm.ptr) -> !m
  %ge23 = ame.mexp2.ew %gv23,%gv23 : (!m,!m) -> !m
  ame.mss.rm %ge23,%p23 : (!m,!llvm.ptr) -> ()
  %p24 = llvm.getelementptr %gp[%e384] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv24 = ame.mls.rm %ge23,%p24 : (!m,!llvm.ptr) -> !m
  %ge24 = ame.mexp2.ew %gv24,%gv24 : (!m,!m) -> !m
  ame.mss.rm %ge24,%p24 : (!m,!llvm.ptr) -> ()
  %p25 = llvm.getelementptr %gp[%e400] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv25 = ame.mls.rm %ge24,%p25 : (!m,!llvm.ptr) -> !m
  %ge25 = ame.mexp2.ew %gv25,%gv25 : (!m,!m) -> !m
  ame.mss.rm %ge25,%p25 : (!m,!llvm.ptr) -> ()
  %p26 = llvm.getelementptr %gp[%e416] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv26 = ame.mls.rm %ge25,%p26 : (!m,!llvm.ptr) -> !m
  %ge26 = ame.mexp2.ew %gv26,%gv26 : (!m,!m) -> !m
  ame.mss.rm %ge26,%p26 : (!m,!llvm.ptr) -> ()
  %p27 = llvm.getelementptr %gp[%e432] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv27 = ame.mls.rm %ge26,%p27 : (!m,!llvm.ptr) -> !m
  %ge27 = ame.mexp2.ew %gv27,%gv27 : (!m,!m) -> !m
  ame.mss.rm %ge27,%p27 : (!m,!llvm.ptr) -> ()
  %p28 = llvm.getelementptr %gp[%e448] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv28 = ame.mls.rm %ge27,%p28 : (!m,!llvm.ptr) -> !m
  %ge28 = ame.mexp2.ew %gv28,%gv28 : (!m,!m) -> !m
  ame.mss.rm %ge28,%p28 : (!m,!llvm.ptr) -> ()
  %p29 = llvm.getelementptr %gp[%e464] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv29 = ame.mls.rm %ge28,%p29 : (!m,!llvm.ptr) -> !m
  %ge29 = ame.mexp2.ew %gv29,%gv29 : (!m,!m) -> !m
  ame.mss.rm %ge29,%p29 : (!m,!llvm.ptr) -> ()
  %p30 = llvm.getelementptr %gp[%e480] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv30 = ame.mls.rm %ge29,%p30 : (!m,!llvm.ptr) -> !m
  %ge30 = ame.mexp2.ew %gv30,%gv30 : (!m,!m) -> !m
  ame.mss.rm %ge30,%p30 : (!m,!llvm.ptr) -> ()
  %p31 = llvm.getelementptr %gp[%e496] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gv31 = ame.mls.rm %ge30,%p31 : (!m,!llvm.ptr) -> !m
  %ge31 = ame.mexp2.ew %gv31,%gv31 : (!m,!m) -> !m
  ame.mss.rm %ge31,%p31 : (!m,!llvm.ptr) -> ()
  %gnextp = llvm.getelementptr %gp[%e512] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %gnext = llvm.add %gt,%c32 : i64
  %gmore = llvm.icmp "slt" %gnext,%limit : i64
  llvm.cond_br %gmore,^group(%gnextp,%gnext,%ge31 : !llvm.ptr,i64,!m),^tailentry(%gnextp,%gnext,%ge31 : !llvm.ptr,i64,!m)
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
