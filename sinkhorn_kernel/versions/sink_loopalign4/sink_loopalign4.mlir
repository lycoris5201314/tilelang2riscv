// Ztt v0.6, 4x4 matrix per token. Public ABI accepts the original contiguous FP32 buffer.
!m = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>
module {
 llvm.func internal @special3(%x: !llvm.ptr, %out: !llvm.ptr, %n: i64, %k: i64, %e: i64, %den: i64, %rounds: i64, %tmp: !llvm.ptr) -> i64 {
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
  %cs = ame.mreduceadd.col %inv, %stable : (!m,!m) -> !m
  %cd = ame.madd.ew.x %cs,%epsbits,%cs : (!m,i64,!m) -> !m
  %ci = ame.mrec.ew %cd, %cd : (!m,!m) -> !m
  %cv = ame.mmul.ew %stable, %stable, %ci : (!m,!m,!m) -> !m
  %r0sum = ame.mreduceadd.row %ci,%cv : (!m,!m) -> !m
  %r0den = ame.madd.ew.x %r0sum,%epsbits,%r0sum : (!m,i64,!m) -> !m
  %r0inv = ame.mrec.ew %r0den,%r0den : (!m,!m) -> !m
  %r0val = ame.mmul.ew %cv,%cv,%r0inv : (!m,!m,!m) -> !m
  %c0sum = ame.mreduceadd.col %r0inv,%r0val : (!m,!m) -> !m
  %c0den = ame.madd.ew.x %c0sum,%epsbits,%c0sum : (!m,i64,!m) -> !m
  %c0inv = ame.mrec.ew %c0den,%c0den : (!m,!m) -> !m
  %c0val = ame.mmul.ew %r0val,%r0val,%c0inv : (!m,!m,!m) -> !m
  %r1sum = ame.mreduceadd.row %c0inv,%c0val : (!m,!m) -> !m
  %r1den = ame.madd.ew.x %r1sum,%epsbits,%r1sum : (!m,i64,!m) -> !m
  %r1inv = ame.mrec.ew %r1den,%r1den : (!m,!m) -> !m
  %r1val = ame.mmul.ew %c0val,%c0val,%r1inv : (!m,!m,!m) -> !m
  %c1sum = ame.mreduceadd.col %r1inv,%r1val : (!m,!m) -> !m
  %c1den = ame.madd.ew.x %c1sum,%epsbits,%c1sum : (!m,i64,!m) -> !m
  %c1inv = ame.mrec.ew %c1den,%c1den : (!m,!m) -> !m
  %c1val = ame.mmul.ew %r1val,%r1val,%c1inv : (!m,!m,!m) -> !m
  ame.mss.rm %c1val, %yp : (!m,!llvm.ptr) -> ()
  %nextt = llvm.add %t, %one : i64
  %moret = llvm.icmp "slt" %nextt, %n : i64
  llvm.cond_br %moret, ^token(%nextt,%c1val,%c1inv : i64,!m,!m), ^done
 ^done:
  %status = llvm.inline_asm has_side_effects "csrr $0, 0x800", "=r,~{memory}" : () -> i64
  %bad = llvm.and %status, %one : i64
  ame.release : () -> ()
  llvm.return %bad : i64
 }
 llvm.func internal @special20(%x: !llvm.ptr, %out: !llvm.ptr, %n: i64, %k: i64, %e: i64, %den: i64, %rounds: i64, %tmp: !llvm.ptr) -> i64 {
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
  %cs = ame.mreduceadd.col %inv, %stable : (!m,!m) -> !m
  %cd = ame.madd.ew.x %cs,%epsbits,%cs : (!m,i64,!m) -> !m
  %ci = ame.mrec.ew %cd, %cd : (!m,!m) -> !m
  %cv = ame.mmul.ew %stable, %stable, %ci : (!m,!m,!m) -> !m
  %r0sum = ame.mreduceadd.row %ci,%cv : (!m,!m) -> !m
  %r0den = ame.madd.ew.x %r0sum,%epsbits,%r0sum : (!m,i64,!m) -> !m
  %r0inv = ame.mrec.ew %r0den,%r0den : (!m,!m) -> !m
  %r0val = ame.mmul.ew %cv,%cv,%r0inv : (!m,!m,!m) -> !m
  %c0sum = ame.mreduceadd.col %r0inv,%r0val : (!m,!m) -> !m
  %c0den = ame.madd.ew.x %c0sum,%epsbits,%c0sum : (!m,i64,!m) -> !m
  %c0inv = ame.mrec.ew %c0den,%c0den : (!m,!m) -> !m
  %c0val = ame.mmul.ew %r0val,%r0val,%c0inv : (!m,!m,!m) -> !m
  %r1sum = ame.mreduceadd.row %c0inv,%c0val : (!m,!m) -> !m
  %r1den = ame.madd.ew.x %r1sum,%epsbits,%r1sum : (!m,i64,!m) -> !m
  %r1inv = ame.mrec.ew %r1den,%r1den : (!m,!m) -> !m
  %r1val = ame.mmul.ew %c0val,%c0val,%r1inv : (!m,!m,!m) -> !m
  %c1sum = ame.mreduceadd.col %r1inv,%r1val : (!m,!m) -> !m
  %c1den = ame.madd.ew.x %c1sum,%epsbits,%c1sum : (!m,i64,!m) -> !m
  %c1inv = ame.mrec.ew %c1den,%c1den : (!m,!m) -> !m
  %c1val = ame.mmul.ew %r1val,%r1val,%c1inv : (!m,!m,!m) -> !m
  %r2sum = ame.mreduceadd.row %c1inv,%c1val : (!m,!m) -> !m
  %r2den = ame.madd.ew.x %r2sum,%epsbits,%r2sum : (!m,i64,!m) -> !m
  %r2inv = ame.mrec.ew %r2den,%r2den : (!m,!m) -> !m
  %r2val = ame.mmul.ew %c1val,%c1val,%r2inv : (!m,!m,!m) -> !m
  %c2sum = ame.mreduceadd.col %r2inv,%r2val : (!m,!m) -> !m
  %c2den = ame.madd.ew.x %c2sum,%epsbits,%c2sum : (!m,i64,!m) -> !m
  %c2inv = ame.mrec.ew %c2den,%c2den : (!m,!m) -> !m
  %c2val = ame.mmul.ew %r2val,%r2val,%c2inv : (!m,!m,!m) -> !m
  %r3sum = ame.mreduceadd.row %c2inv,%c2val : (!m,!m) -> !m
  %r3den = ame.madd.ew.x %r3sum,%epsbits,%r3sum : (!m,i64,!m) -> !m
  %r3inv = ame.mrec.ew %r3den,%r3den : (!m,!m) -> !m
  %r3val = ame.mmul.ew %c2val,%c2val,%r3inv : (!m,!m,!m) -> !m
  %c3sum = ame.mreduceadd.col %r3inv,%r3val : (!m,!m) -> !m
  %c3den = ame.madd.ew.x %c3sum,%epsbits,%c3sum : (!m,i64,!m) -> !m
  %c3inv = ame.mrec.ew %c3den,%c3den : (!m,!m) -> !m
  %c3val = ame.mmul.ew %r3val,%r3val,%c3inv : (!m,!m,!m) -> !m
  %r4sum = ame.mreduceadd.row %c3inv,%c3val : (!m,!m) -> !m
  %r4den = ame.madd.ew.x %r4sum,%epsbits,%r4sum : (!m,i64,!m) -> !m
  %r4inv = ame.mrec.ew %r4den,%r4den : (!m,!m) -> !m
  %r4val = ame.mmul.ew %c3val,%c3val,%r4inv : (!m,!m,!m) -> !m
  %c4sum = ame.mreduceadd.col %r4inv,%r4val : (!m,!m) -> !m
  %c4den = ame.madd.ew.x %c4sum,%epsbits,%c4sum : (!m,i64,!m) -> !m
  %c4inv = ame.mrec.ew %c4den,%c4den : (!m,!m) -> !m
  %c4val = ame.mmul.ew %r4val,%r4val,%c4inv : (!m,!m,!m) -> !m
  %r5sum = ame.mreduceadd.row %c4inv,%c4val : (!m,!m) -> !m
  %r5den = ame.madd.ew.x %r5sum,%epsbits,%r5sum : (!m,i64,!m) -> !m
  %r5inv = ame.mrec.ew %r5den,%r5den : (!m,!m) -> !m
  %r5val = ame.mmul.ew %c4val,%c4val,%r5inv : (!m,!m,!m) -> !m
  %c5sum = ame.mreduceadd.col %r5inv,%r5val : (!m,!m) -> !m
  %c5den = ame.madd.ew.x %c5sum,%epsbits,%c5sum : (!m,i64,!m) -> !m
  %c5inv = ame.mrec.ew %c5den,%c5den : (!m,!m) -> !m
  %c5val = ame.mmul.ew %r5val,%r5val,%c5inv : (!m,!m,!m) -> !m
  %r6sum = ame.mreduceadd.row %c5inv,%c5val : (!m,!m) -> !m
  %r6den = ame.madd.ew.x %r6sum,%epsbits,%r6sum : (!m,i64,!m) -> !m
  %r6inv = ame.mrec.ew %r6den,%r6den : (!m,!m) -> !m
  %r6val = ame.mmul.ew %c5val,%c5val,%r6inv : (!m,!m,!m) -> !m
  %c6sum = ame.mreduceadd.col %r6inv,%r6val : (!m,!m) -> !m
  %c6den = ame.madd.ew.x %c6sum,%epsbits,%c6sum : (!m,i64,!m) -> !m
  %c6inv = ame.mrec.ew %c6den,%c6den : (!m,!m) -> !m
  %c6val = ame.mmul.ew %r6val,%r6val,%c6inv : (!m,!m,!m) -> !m
  %r7sum = ame.mreduceadd.row %c6inv,%c6val : (!m,!m) -> !m
  %r7den = ame.madd.ew.x %r7sum,%epsbits,%r7sum : (!m,i64,!m) -> !m
  %r7inv = ame.mrec.ew %r7den,%r7den : (!m,!m) -> !m
  %r7val = ame.mmul.ew %c6val,%c6val,%r7inv : (!m,!m,!m) -> !m
  %c7sum = ame.mreduceadd.col %r7inv,%r7val : (!m,!m) -> !m
  %c7den = ame.madd.ew.x %c7sum,%epsbits,%c7sum : (!m,i64,!m) -> !m
  %c7inv = ame.mrec.ew %c7den,%c7den : (!m,!m) -> !m
  %c7val = ame.mmul.ew %r7val,%r7val,%c7inv : (!m,!m,!m) -> !m
  %r8sum = ame.mreduceadd.row %c7inv,%c7val : (!m,!m) -> !m
  %r8den = ame.madd.ew.x %r8sum,%epsbits,%r8sum : (!m,i64,!m) -> !m
  %r8inv = ame.mrec.ew %r8den,%r8den : (!m,!m) -> !m
  %r8val = ame.mmul.ew %c7val,%c7val,%r8inv : (!m,!m,!m) -> !m
  %c8sum = ame.mreduceadd.col %r8inv,%r8val : (!m,!m) -> !m
  %c8den = ame.madd.ew.x %c8sum,%epsbits,%c8sum : (!m,i64,!m) -> !m
  %c8inv = ame.mrec.ew %c8den,%c8den : (!m,!m) -> !m
  %c8val = ame.mmul.ew %r8val,%r8val,%c8inv : (!m,!m,!m) -> !m
  %r9sum = ame.mreduceadd.row %c8inv,%c8val : (!m,!m) -> !m
  %r9den = ame.madd.ew.x %r9sum,%epsbits,%r9sum : (!m,i64,!m) -> !m
  %r9inv = ame.mrec.ew %r9den,%r9den : (!m,!m) -> !m
  %r9val = ame.mmul.ew %c8val,%c8val,%r9inv : (!m,!m,!m) -> !m
  %c9sum = ame.mreduceadd.col %r9inv,%r9val : (!m,!m) -> !m
  %c9den = ame.madd.ew.x %c9sum,%epsbits,%c9sum : (!m,i64,!m) -> !m
  %c9inv = ame.mrec.ew %c9den,%c9den : (!m,!m) -> !m
  %c9val = ame.mmul.ew %r9val,%r9val,%c9inv : (!m,!m,!m) -> !m
  %r10sum = ame.mreduceadd.row %c9inv,%c9val : (!m,!m) -> !m
  %r10den = ame.madd.ew.x %r10sum,%epsbits,%r10sum : (!m,i64,!m) -> !m
  %r10inv = ame.mrec.ew %r10den,%r10den : (!m,!m) -> !m
  %r10val = ame.mmul.ew %c9val,%c9val,%r10inv : (!m,!m,!m) -> !m
  %c10sum = ame.mreduceadd.col %r10inv,%r10val : (!m,!m) -> !m
  %c10den = ame.madd.ew.x %c10sum,%epsbits,%c10sum : (!m,i64,!m) -> !m
  %c10inv = ame.mrec.ew %c10den,%c10den : (!m,!m) -> !m
  %c10val = ame.mmul.ew %r10val,%r10val,%c10inv : (!m,!m,!m) -> !m
  %r11sum = ame.mreduceadd.row %c10inv,%c10val : (!m,!m) -> !m
  %r11den = ame.madd.ew.x %r11sum,%epsbits,%r11sum : (!m,i64,!m) -> !m
  %r11inv = ame.mrec.ew %r11den,%r11den : (!m,!m) -> !m
  %r11val = ame.mmul.ew %c10val,%c10val,%r11inv : (!m,!m,!m) -> !m
  %c11sum = ame.mreduceadd.col %r11inv,%r11val : (!m,!m) -> !m
  %c11den = ame.madd.ew.x %c11sum,%epsbits,%c11sum : (!m,i64,!m) -> !m
  %c11inv = ame.mrec.ew %c11den,%c11den : (!m,!m) -> !m
  %c11val = ame.mmul.ew %r11val,%r11val,%c11inv : (!m,!m,!m) -> !m
  %r12sum = ame.mreduceadd.row %c11inv,%c11val : (!m,!m) -> !m
  %r12den = ame.madd.ew.x %r12sum,%epsbits,%r12sum : (!m,i64,!m) -> !m
  %r12inv = ame.mrec.ew %r12den,%r12den : (!m,!m) -> !m
  %r12val = ame.mmul.ew %c11val,%c11val,%r12inv : (!m,!m,!m) -> !m
  %c12sum = ame.mreduceadd.col %r12inv,%r12val : (!m,!m) -> !m
  %c12den = ame.madd.ew.x %c12sum,%epsbits,%c12sum : (!m,i64,!m) -> !m
  %c12inv = ame.mrec.ew %c12den,%c12den : (!m,!m) -> !m
  %c12val = ame.mmul.ew %r12val,%r12val,%c12inv : (!m,!m,!m) -> !m
  %r13sum = ame.mreduceadd.row %c12inv,%c12val : (!m,!m) -> !m
  %r13den = ame.madd.ew.x %r13sum,%epsbits,%r13sum : (!m,i64,!m) -> !m
  %r13inv = ame.mrec.ew %r13den,%r13den : (!m,!m) -> !m
  %r13val = ame.mmul.ew %c12val,%c12val,%r13inv : (!m,!m,!m) -> !m
  %c13sum = ame.mreduceadd.col %r13inv,%r13val : (!m,!m) -> !m
  %c13den = ame.madd.ew.x %c13sum,%epsbits,%c13sum : (!m,i64,!m) -> !m
  %c13inv = ame.mrec.ew %c13den,%c13den : (!m,!m) -> !m
  %c13val = ame.mmul.ew %r13val,%r13val,%c13inv : (!m,!m,!m) -> !m
  %r14sum = ame.mreduceadd.row %c13inv,%c13val : (!m,!m) -> !m
  %r14den = ame.madd.ew.x %r14sum,%epsbits,%r14sum : (!m,i64,!m) -> !m
  %r14inv = ame.mrec.ew %r14den,%r14den : (!m,!m) -> !m
  %r14val = ame.mmul.ew %c13val,%c13val,%r14inv : (!m,!m,!m) -> !m
  %c14sum = ame.mreduceadd.col %r14inv,%r14val : (!m,!m) -> !m
  %c14den = ame.madd.ew.x %c14sum,%epsbits,%c14sum : (!m,i64,!m) -> !m
  %c14inv = ame.mrec.ew %c14den,%c14den : (!m,!m) -> !m
  %c14val = ame.mmul.ew %r14val,%r14val,%c14inv : (!m,!m,!m) -> !m
  %r15sum = ame.mreduceadd.row %c14inv,%c14val : (!m,!m) -> !m
  %r15den = ame.madd.ew.x %r15sum,%epsbits,%r15sum : (!m,i64,!m) -> !m
  %r15inv = ame.mrec.ew %r15den,%r15den : (!m,!m) -> !m
  %r15val = ame.mmul.ew %c14val,%c14val,%r15inv : (!m,!m,!m) -> !m
  %c15sum = ame.mreduceadd.col %r15inv,%r15val : (!m,!m) -> !m
  %c15den = ame.madd.ew.x %c15sum,%epsbits,%c15sum : (!m,i64,!m) -> !m
  %c15inv = ame.mrec.ew %c15den,%c15den : (!m,!m) -> !m
  %c15val = ame.mmul.ew %r15val,%r15val,%c15inv : (!m,!m,!m) -> !m
  %r16sum = ame.mreduceadd.row %c15inv,%c15val : (!m,!m) -> !m
  %r16den = ame.madd.ew.x %r16sum,%epsbits,%r16sum : (!m,i64,!m) -> !m
  %r16inv = ame.mrec.ew %r16den,%r16den : (!m,!m) -> !m
  %r16val = ame.mmul.ew %c15val,%c15val,%r16inv : (!m,!m,!m) -> !m
  %c16sum = ame.mreduceadd.col %r16inv,%r16val : (!m,!m) -> !m
  %c16den = ame.madd.ew.x %c16sum,%epsbits,%c16sum : (!m,i64,!m) -> !m
  %c16inv = ame.mrec.ew %c16den,%c16den : (!m,!m) -> !m
  %c16val = ame.mmul.ew %r16val,%r16val,%c16inv : (!m,!m,!m) -> !m
  %r17sum = ame.mreduceadd.row %c16inv,%c16val : (!m,!m) -> !m
  %r17den = ame.madd.ew.x %r17sum,%epsbits,%r17sum : (!m,i64,!m) -> !m
  %r17inv = ame.mrec.ew %r17den,%r17den : (!m,!m) -> !m
  %r17val = ame.mmul.ew %c16val,%c16val,%r17inv : (!m,!m,!m) -> !m
  %c17sum = ame.mreduceadd.col %r17inv,%r17val : (!m,!m) -> !m
  %c17den = ame.madd.ew.x %c17sum,%epsbits,%c17sum : (!m,i64,!m) -> !m
  %c17inv = ame.mrec.ew %c17den,%c17den : (!m,!m) -> !m
  %c17val = ame.mmul.ew %r17val,%r17val,%c17inv : (!m,!m,!m) -> !m
  %r18sum = ame.mreduceadd.row %c17inv,%c17val : (!m,!m) -> !m
  %r18den = ame.madd.ew.x %r18sum,%epsbits,%r18sum : (!m,i64,!m) -> !m
  %r18inv = ame.mrec.ew %r18den,%r18den : (!m,!m) -> !m
  %r18val = ame.mmul.ew %c17val,%c17val,%r18inv : (!m,!m,!m) -> !m
  %c18sum = ame.mreduceadd.col %r18inv,%r18val : (!m,!m) -> !m
  %c18den = ame.madd.ew.x %c18sum,%epsbits,%c18sum : (!m,i64,!m) -> !m
  %c18inv = ame.mrec.ew %c18den,%c18den : (!m,!m) -> !m
  %c18val = ame.mmul.ew %r18val,%r18val,%c18inv : (!m,!m,!m) -> !m
  ame.mss.rm %c18val, %yp : (!m,!llvm.ptr) -> ()
  %nextt = llvm.add %t, %one : i64
  %moret = llvm.icmp "slt" %nextt, %n : i64
  llvm.cond_br %moret, ^token(%nextt,%c18val,%c18inv : i64,!m,!m), ^done
 ^done:
  %status = llvm.inline_asm has_side_effects "csrr $0, 0x800", "=r,~{memory}" : () -> i64
  %bad = llvm.and %status, %one : i64
  ame.release : () -> ()
  llvm.return %bad : i64
 }
 llvm.func internal @special10(%x: !llvm.ptr, %out: !llvm.ptr, %n: i64, %k: i64, %e: i64, %den: i64, %rounds: i64, %tmp: !llvm.ptr) -> i64 {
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
  %cs = ame.mreduceadd.col %inv, %stable : (!m,!m) -> !m
  %cd = ame.madd.ew.x %cs,%epsbits,%cs : (!m,i64,!m) -> !m
  %ci = ame.mrec.ew %cd, %cd : (!m,!m) -> !m
  %cv = ame.mmul.ew %stable, %stable, %ci : (!m,!m,!m) -> !m
  %r0sum = ame.mreduceadd.row %ci,%cv : (!m,!m) -> !m
  %r0den = ame.madd.ew.x %r0sum,%epsbits,%r0sum : (!m,i64,!m) -> !m
  %r0inv = ame.mrec.ew %r0den,%r0den : (!m,!m) -> !m
  %r0val = ame.mmul.ew %cv,%cv,%r0inv : (!m,!m,!m) -> !m
  %c0sum = ame.mreduceadd.col %r0inv,%r0val : (!m,!m) -> !m
  %c0den = ame.madd.ew.x %c0sum,%epsbits,%c0sum : (!m,i64,!m) -> !m
  %c0inv = ame.mrec.ew %c0den,%c0den : (!m,!m) -> !m
  %c0val = ame.mmul.ew %r0val,%r0val,%c0inv : (!m,!m,!m) -> !m
  %r1sum = ame.mreduceadd.row %c0inv,%c0val : (!m,!m) -> !m
  %r1den = ame.madd.ew.x %r1sum,%epsbits,%r1sum : (!m,i64,!m) -> !m
  %r1inv = ame.mrec.ew %r1den,%r1den : (!m,!m) -> !m
  %r1val = ame.mmul.ew %c0val,%c0val,%r1inv : (!m,!m,!m) -> !m
  %c1sum = ame.mreduceadd.col %r1inv,%r1val : (!m,!m) -> !m
  %c1den = ame.madd.ew.x %c1sum,%epsbits,%c1sum : (!m,i64,!m) -> !m
  %c1inv = ame.mrec.ew %c1den,%c1den : (!m,!m) -> !m
  %c1val = ame.mmul.ew %r1val,%r1val,%c1inv : (!m,!m,!m) -> !m
  %r2sum = ame.mreduceadd.row %c1inv,%c1val : (!m,!m) -> !m
  %r2den = ame.madd.ew.x %r2sum,%epsbits,%r2sum : (!m,i64,!m) -> !m
  %r2inv = ame.mrec.ew %r2den,%r2den : (!m,!m) -> !m
  %r2val = ame.mmul.ew %c1val,%c1val,%r2inv : (!m,!m,!m) -> !m
  %c2sum = ame.mreduceadd.col %r2inv,%r2val : (!m,!m) -> !m
  %c2den = ame.madd.ew.x %c2sum,%epsbits,%c2sum : (!m,i64,!m) -> !m
  %c2inv = ame.mrec.ew %c2den,%c2den : (!m,!m) -> !m
  %c2val = ame.mmul.ew %r2val,%r2val,%c2inv : (!m,!m,!m) -> !m
  %r3sum = ame.mreduceadd.row %c2inv,%c2val : (!m,!m) -> !m
  %r3den = ame.madd.ew.x %r3sum,%epsbits,%r3sum : (!m,i64,!m) -> !m
  %r3inv = ame.mrec.ew %r3den,%r3den : (!m,!m) -> !m
  %r3val = ame.mmul.ew %c2val,%c2val,%r3inv : (!m,!m,!m) -> !m
  %c3sum = ame.mreduceadd.col %r3inv,%r3val : (!m,!m) -> !m
  %c3den = ame.madd.ew.x %c3sum,%epsbits,%c3sum : (!m,i64,!m) -> !m
  %c3inv = ame.mrec.ew %c3den,%c3den : (!m,!m) -> !m
  %c3val = ame.mmul.ew %r3val,%r3val,%c3inv : (!m,!m,!m) -> !m
  %r4sum = ame.mreduceadd.row %c3inv,%c3val : (!m,!m) -> !m
  %r4den = ame.madd.ew.x %r4sum,%epsbits,%r4sum : (!m,i64,!m) -> !m
  %r4inv = ame.mrec.ew %r4den,%r4den : (!m,!m) -> !m
  %r4val = ame.mmul.ew %c3val,%c3val,%r4inv : (!m,!m,!m) -> !m
  %c4sum = ame.mreduceadd.col %r4inv,%r4val : (!m,!m) -> !m
  %c4den = ame.madd.ew.x %c4sum,%epsbits,%c4sum : (!m,i64,!m) -> !m
  %c4inv = ame.mrec.ew %c4den,%c4den : (!m,!m) -> !m
  %c4val = ame.mmul.ew %r4val,%r4val,%c4inv : (!m,!m,!m) -> !m
  %r5sum = ame.mreduceadd.row %c4inv,%c4val : (!m,!m) -> !m
  %r5den = ame.madd.ew.x %r5sum,%epsbits,%r5sum : (!m,i64,!m) -> !m
  %r5inv = ame.mrec.ew %r5den,%r5den : (!m,!m) -> !m
  %r5val = ame.mmul.ew %c4val,%c4val,%r5inv : (!m,!m,!m) -> !m
  %c5sum = ame.mreduceadd.col %r5inv,%r5val : (!m,!m) -> !m
  %c5den = ame.madd.ew.x %c5sum,%epsbits,%c5sum : (!m,i64,!m) -> !m
  %c5inv = ame.mrec.ew %c5den,%c5den : (!m,!m) -> !m
  %c5val = ame.mmul.ew %r5val,%r5val,%c5inv : (!m,!m,!m) -> !m
  %r6sum = ame.mreduceadd.row %c5inv,%c5val : (!m,!m) -> !m
  %r6den = ame.madd.ew.x %r6sum,%epsbits,%r6sum : (!m,i64,!m) -> !m
  %r6inv = ame.mrec.ew %r6den,%r6den : (!m,!m) -> !m
  %r6val = ame.mmul.ew %c5val,%c5val,%r6inv : (!m,!m,!m) -> !m
  %c6sum = ame.mreduceadd.col %r6inv,%r6val : (!m,!m) -> !m
  %c6den = ame.madd.ew.x %c6sum,%epsbits,%c6sum : (!m,i64,!m) -> !m
  %c6inv = ame.mrec.ew %c6den,%c6den : (!m,!m) -> !m
  %c6val = ame.mmul.ew %r6val,%r6val,%c6inv : (!m,!m,!m) -> !m
  %r7sum = ame.mreduceadd.row %c6inv,%c6val : (!m,!m) -> !m
  %r7den = ame.madd.ew.x %r7sum,%epsbits,%r7sum : (!m,i64,!m) -> !m
  %r7inv = ame.mrec.ew %r7den,%r7den : (!m,!m) -> !m
  %r7val = ame.mmul.ew %c6val,%c6val,%r7inv : (!m,!m,!m) -> !m
  %c7sum = ame.mreduceadd.col %r7inv,%r7val : (!m,!m) -> !m
  %c7den = ame.madd.ew.x %c7sum,%epsbits,%c7sum : (!m,i64,!m) -> !m
  %c7inv = ame.mrec.ew %c7den,%c7den : (!m,!m) -> !m
  %c7val = ame.mmul.ew %r7val,%r7val,%c7inv : (!m,!m,!m) -> !m
  %r8sum = ame.mreduceadd.row %c7inv,%c7val : (!m,!m) -> !m
  %r8den = ame.madd.ew.x %r8sum,%epsbits,%r8sum : (!m,i64,!m) -> !m
  %r8inv = ame.mrec.ew %r8den,%r8den : (!m,!m) -> !m
  %r8val = ame.mmul.ew %c7val,%c7val,%r8inv : (!m,!m,!m) -> !m
  %c8sum = ame.mreduceadd.col %r8inv,%r8val : (!m,!m) -> !m
  %c8den = ame.madd.ew.x %c8sum,%epsbits,%c8sum : (!m,i64,!m) -> !m
  %c8inv = ame.mrec.ew %c8den,%c8den : (!m,!m) -> !m
  %c8val = ame.mmul.ew %r8val,%r8val,%c8inv : (!m,!m,!m) -> !m
  ame.mss.rm %c8val, %yp : (!m,!llvm.ptr) -> ()
  %nextt = llvm.add %t, %one : i64
  %moret = llvm.icmp "slt" %nextt, %n : i64
  llvm.cond_br %moret, ^token(%nextt,%c8val,%c8inv : i64,!m,!m), ^done
 ^done:
  %status = llvm.inline_asm has_side_effects "csrr $0, 0x800", "=r,~{memory}" : () -> i64
  %bad = llvm.and %status, %one : i64
  ame.release : () -> ()
  llvm.return %bad : i64
 }
 llvm.func internal @fallback(%x: !llvm.ptr, %out: !llvm.ptr, %n: i64, %k: i64, %e: i64, %den: i64, %rounds: i64, %tmp: !llvm.ptr) -> i64 {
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
  %cs = ame.mreduceadd.col %inv, %stable : (!m,!m) -> !m
  %cd = ame.madd.ew.x %cs,%epsbits,%cs : (!m,i64,!m) -> !m
  %ci = ame.mrec.ew %cd, %cd : (!m,!m) -> !m
  %cv = ame.mmul.ew %stable, %stable, %ci : (!m,!m,!m) -> !m
  %left = llvm.sub %rounds,%one : i64
  llvm.br ^group(%cv,%ci,%left : !m,!m,i64)
 ^group(%value: !m,%scratch: !m,%remain: i64):
  %width = llvm.mlir.constant(8 : i64) : i64
  %full = llvm.icmp "sge" %remain,%width : i64
  llvm.cond_br %full,^bulk,^tail
 ^bulk:
  %g0rs = ame.mreduceadd.row %scratch, %value : (!m,!m) -> !m
  %g0rd = ame.madd.ew.x %g0rs,%epsbits,%g0rs : (!m,i64,!m) -> !m
  %g0ri = ame.mrec.ew %g0rd, %g0rd : (!m,!m) -> !m
  %g0rv = ame.mmul.ew %value, %value, %g0ri : (!m,!m,!m) -> !m
  %g0cs = ame.mreduceadd.col %g0ri, %g0rv : (!m,!m) -> !m
  %g0cd = ame.madd.ew.x %g0cs,%epsbits,%g0cs : (!m,i64,!m) -> !m
  %g0ci = ame.mrec.ew %g0cd, %g0cd : (!m,!m) -> !m
  %g0cv = ame.mmul.ew %g0rv, %g0rv, %g0ci : (!m,!m,!m) -> !m
  %g1rs = ame.mreduceadd.row %g0ci, %g0cv : (!m,!m) -> !m
  %g1rd = ame.madd.ew.x %g1rs,%epsbits,%g1rs : (!m,i64,!m) -> !m
  %g1ri = ame.mrec.ew %g1rd, %g1rd : (!m,!m) -> !m
  %g1rv = ame.mmul.ew %g0cv, %g0cv, %g1ri : (!m,!m,!m) -> !m
  %g1cs = ame.mreduceadd.col %g1ri, %g1rv : (!m,!m) -> !m
  %g1cd = ame.madd.ew.x %g1cs,%epsbits,%g1cs : (!m,i64,!m) -> !m
  %g1ci = ame.mrec.ew %g1cd, %g1cd : (!m,!m) -> !m
  %g1cv = ame.mmul.ew %g1rv, %g1rv, %g1ci : (!m,!m,!m) -> !m
  %g2rs = ame.mreduceadd.row %g1ci, %g1cv : (!m,!m) -> !m
  %g2rd = ame.madd.ew.x %g2rs,%epsbits,%g2rs : (!m,i64,!m) -> !m
  %g2ri = ame.mrec.ew %g2rd, %g2rd : (!m,!m) -> !m
  %g2rv = ame.mmul.ew %g1cv, %g1cv, %g2ri : (!m,!m,!m) -> !m
  %g2cs = ame.mreduceadd.col %g2ri, %g2rv : (!m,!m) -> !m
  %g2cd = ame.madd.ew.x %g2cs,%epsbits,%g2cs : (!m,i64,!m) -> !m
  %g2ci = ame.mrec.ew %g2cd, %g2cd : (!m,!m) -> !m
  %g2cv = ame.mmul.ew %g2rv, %g2rv, %g2ci : (!m,!m,!m) -> !m
  %g3rs = ame.mreduceadd.row %g2ci, %g2cv : (!m,!m) -> !m
  %g3rd = ame.madd.ew.x %g3rs,%epsbits,%g3rs : (!m,i64,!m) -> !m
  %g3ri = ame.mrec.ew %g3rd, %g3rd : (!m,!m) -> !m
  %g3rv = ame.mmul.ew %g2cv, %g2cv, %g3ri : (!m,!m,!m) -> !m
  %g3cs = ame.mreduceadd.col %g3ri, %g3rv : (!m,!m) -> !m
  %g3cd = ame.madd.ew.x %g3cs,%epsbits,%g3cs : (!m,i64,!m) -> !m
  %g3ci = ame.mrec.ew %g3cd, %g3cd : (!m,!m) -> !m
  %g3cv = ame.mmul.ew %g3rv, %g3rv, %g3ci : (!m,!m,!m) -> !m
  %g4rs = ame.mreduceadd.row %g3ci, %g3cv : (!m,!m) -> !m
  %g4rd = ame.madd.ew.x %g4rs,%epsbits,%g4rs : (!m,i64,!m) -> !m
  %g4ri = ame.mrec.ew %g4rd, %g4rd : (!m,!m) -> !m
  %g4rv = ame.mmul.ew %g3cv, %g3cv, %g4ri : (!m,!m,!m) -> !m
  %g4cs = ame.mreduceadd.col %g4ri, %g4rv : (!m,!m) -> !m
  %g4cd = ame.madd.ew.x %g4cs,%epsbits,%g4cs : (!m,i64,!m) -> !m
  %g4ci = ame.mrec.ew %g4cd, %g4cd : (!m,!m) -> !m
  %g4cv = ame.mmul.ew %g4rv, %g4rv, %g4ci : (!m,!m,!m) -> !m
  %g5rs = ame.mreduceadd.row %g4ci, %g4cv : (!m,!m) -> !m
  %g5rd = ame.madd.ew.x %g5rs,%epsbits,%g5rs : (!m,i64,!m) -> !m
  %g5ri = ame.mrec.ew %g5rd, %g5rd : (!m,!m) -> !m
  %g5rv = ame.mmul.ew %g4cv, %g4cv, %g5ri : (!m,!m,!m) -> !m
  %g5cs = ame.mreduceadd.col %g5ri, %g5rv : (!m,!m) -> !m
  %g5cd = ame.madd.ew.x %g5cs,%epsbits,%g5cs : (!m,i64,!m) -> !m
  %g5ci = ame.mrec.ew %g5cd, %g5cd : (!m,!m) -> !m
  %g5cv = ame.mmul.ew %g5rv, %g5rv, %g5ci : (!m,!m,!m) -> !m
  %g6rs = ame.mreduceadd.row %g5ci, %g5cv : (!m,!m) -> !m
  %g6rd = ame.madd.ew.x %g6rs,%epsbits,%g6rs : (!m,i64,!m) -> !m
  %g6ri = ame.mrec.ew %g6rd, %g6rd : (!m,!m) -> !m
  %g6rv = ame.mmul.ew %g5cv, %g5cv, %g6ri : (!m,!m,!m) -> !m
  %g6cs = ame.mreduceadd.col %g6ri, %g6rv : (!m,!m) -> !m
  %g6cd = ame.madd.ew.x %g6cs,%epsbits,%g6cs : (!m,i64,!m) -> !m
  %g6ci = ame.mrec.ew %g6cd, %g6cd : (!m,!m) -> !m
  %g6cv = ame.mmul.ew %g6rv, %g6rv, %g6ci : (!m,!m,!m) -> !m
  %g7rs = ame.mreduceadd.row %g6ci, %g6cv : (!m,!m) -> !m
  %g7rd = ame.madd.ew.x %g7rs,%epsbits,%g7rs : (!m,i64,!m) -> !m
  %g7ri = ame.mrec.ew %g7rd, %g7rd : (!m,!m) -> !m
  %g7rv = ame.mmul.ew %g6cv, %g6cv, %g7ri : (!m,!m,!m) -> !m
  %g7cs = ame.mreduceadd.col %g7ri, %g7rv : (!m,!m) -> !m
  %g7cd = ame.madd.ew.x %g7cs,%epsbits,%g7cs : (!m,i64,!m) -> !m
  %g7ci = ame.mrec.ew %g7cd, %g7cd : (!m,!m) -> !m
  %g7cv = ame.mmul.ew %g7rv, %g7rv, %g7ci : (!m,!m,!m) -> !m
  %remaining = llvm.sub %remain,%width : i64
  llvm.br ^group(%g7cv,%g7ci,%remaining : !m,!m,i64)
 ^tail:
  %positive = llvm.icmp "sgt" %remain,%z : i64
  llvm.cond_br %positive,^last,^store
 ^last:
  %trs = ame.mreduceadd.row %scratch, %value : (!m,!m) -> !m
  %trd = ame.madd.ew.x %trs,%epsbits,%trs : (!m,i64,!m) -> !m
  %tri = ame.mrec.ew %trd, %trd : (!m,!m) -> !m
  %trv = ame.mmul.ew %value, %value, %tri : (!m,!m,!m) -> !m
  %tcs = ame.mreduceadd.col %tri, %trv : (!m,!m) -> !m
  %tcd = ame.madd.ew.x %tcs,%epsbits,%tcs : (!m,i64,!m) -> !m
  %tci = ame.mrec.ew %tcd, %tcd : (!m,!m) -> !m
  %tcv = ame.mmul.ew %trv, %trv, %tci : (!m,!m,!m) -> !m
  %next = llvm.sub %remain,%one : i64
  llvm.br ^group(%tcv,%tci,%next : !m,!m,i64)
 ^store:
  ame.mss.rm %value, %yp : (!m,!llvm.ptr) -> ()
  %nextt = llvm.add %t, %one : i64
  %moret = llvm.icmp "slt" %nextt, %n : i64
  llvm.cond_br %moret, ^token(%nextt,%value,%scratch : i64,!m,!m), ^done
 ^done:
  %status = llvm.inline_asm has_side_effects "csrr $0, 0x800", "=r,~{memory}" : () -> i64
  %bad = llvm.and %status, %one : i64
  ame.release : () -> ()
  llvm.return %bad : i64
 }
llvm.func @kernel(%x: !llvm.ptr, %out: !llvm.ptr, %n: i64, %k: i64, %e: i64, %den: i64, %rounds: i64, %tmp: !llvm.ptr) -> i64 {
  %zero = llvm.mlir.constant(0 : i64) : i64
  %empty = llvm.icmp "eq" %n,%zero : i64
  llvm.cond_br %empty,^done,^test3
 ^test3:
  %r3 = llvm.mlir.constant(3 : i64) : i64
  %eq3 = llvm.icmp "eq" %rounds,%r3 : i64
  llvm.cond_br %eq3,^case3,^test20
 ^case3:
  %out3 = llvm.call @special3(%x,%out,%n,%k,%e,%den,%rounds,%tmp) : (!llvm.ptr,!llvm.ptr,i64,i64,i64,i64,i64,!llvm.ptr) -> i64
  llvm.return %out3 : i64
 ^test20:
  %r20 = llvm.mlir.constant(20 : i64) : i64
  %eq20 = llvm.icmp "eq" %rounds,%r20 : i64
  llvm.cond_br %eq20,^case20,^test10
 ^case20:
  %out20 = llvm.call @special20(%x,%out,%n,%k,%e,%den,%rounds,%tmp) : (!llvm.ptr,!llvm.ptr,i64,i64,i64,i64,i64,!llvm.ptr) -> i64
  llvm.return %out20 : i64
 ^test10:
  %r10 = llvm.mlir.constant(10 : i64) : i64
  %eq10 = llvm.icmp "eq" %rounds,%r10 : i64
  llvm.cond_br %eq10,^case10,^fallback
 ^case10:
  %out10 = llvm.call @special10(%x,%out,%n,%k,%e,%den,%rounds,%tmp) : (!llvm.ptr,!llvm.ptr,i64,i64,i64,i64,i64,!llvm.ptr) -> i64
  llvm.return %out10 : i64
 ^fallback:
  %other = llvm.call @fallback(%x,%out,%n,%k,%e,%den,%rounds,%tmp) : (!llvm.ptr,!llvm.ptr,i64,i64,i64,i64,i64,!llvm.ptr) -> i64
  llvm.return %other : i64
 ^done:
  llvm.return %zero : i64
 }
}
