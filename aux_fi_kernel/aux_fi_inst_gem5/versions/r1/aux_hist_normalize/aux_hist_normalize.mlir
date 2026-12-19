// Original [N,K] int64 route table; -1 is ignored. Output: E FP32 expert frequencies.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>
!wide = !llvm.target<"riscv.ztt.matrix", i64, 4, 4>
!mf = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>
module {
 llvm.func @kernel(%x: !llvm.ptr, %out: !llvm.ptr, %n: i64, %k: i64, %e: i64, %den: i64, %rounds: i64, %tmp: !llvm.ptr) -> i64 {
  %z = llvm.mlir.constant(0 : i64) : i64
  %one = llvm.mlir.constant(1 : i64) : i64
  %four = llvm.mlir.constant(4 : i64) : i64
  %sixteen = llvm.mlir.constant(16 : i64) : i64
  %zi = llvm.mlir.constant(0 : i32) : i32
  %oi = llvm.mlir.constant(1 : i32) : i32
  %dtype = llvm.mlir.constant(1073741856 : i64) : i64
  %count = llvm.mul %n, %k : i64
  %ei = llvm.trunc %e : i64 to i32
  %d = llvm.mul %n, %den : i64
  %df = llvm.sitofp %d : i64 to f32
  %owner = ame.acquire %z : (i64) -> i64
  %ob = llvm.and %owner, %one : i64
  %yes = llvm.icmp "ne" %ob, %z : i64
  llvm.cond_br %yes, ^owned, ^fail
 ^fail:
  llvm.return %one : i64
 ^owned:
  llvm.inline_asm has_side_effects "csrw 0x800, zero", "~{memory}" : () -> ()
  %seed = llvm.mlir.undef : !m
  %cfg = ame.msettyp %seed, %dtype : (!m,i64) -> !m
  %fdesc = llvm.mlir.constant(540016928 : i64) : i64
  %fseed = llvm.mlir.undef : !mf
  %fcfg = ame.msettyp %fseed,%fdesc : (!mf,i64) -> !mf
  %fc1 = llvm.mlir.constant(1.0 : f32) : f32
  %inv = llvm.fdiv %fc1,%df : f32
  %bf = llvm.bitcast %inv : f32 to i32
  %bi = llvm.zext %bf : i32 to i64
  %coeff = ame.mbcast.m.x %fcfg,%bi,%fdesc : (!mf,i64,i64) -> !mf
  %scale = ame.mbcast.m.x %cfg,%e,%dtype : (!m,i64,i64) -> !m
  llvm.br ^zero(%z : i64)
 ^zero(%j: i64):
  %hp = llvm.getelementptr %tmp[%j] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  llvm.store %zi,%hp : i32,!llvm.ptr
  %jn = llvm.add %j,%one : i64
  %jmore = llvm.icmp "ult" %jn,%e : i64
  llvm.cond_br %jmore, ^zero(%jn : i64), ^scan(%z : i64)
 ^scan(%p: i64):
  %xp = llvm.getelementptr %x[%p] : (!llvm.ptr,i64) -> !llvm.ptr,i64
  %id = llvm.load %xp : !llvm.ptr -> i64
  %valid = llvm.icmp "sge" %id,%z : i64
  llvm.cond_br %valid, ^update, ^next
 ^update:
  %bp = llvm.getelementptr %tmp[%id] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %hv = llvm.load %bp : !llvm.ptr -> i32
  %hv1 = llvm.add %hv,%oi : i32
  llvm.store %hv1,%bp : i32,!llvm.ptr
  llvm.br ^next
 ^next:
  %pn = llvm.add %p,%one : i64
  %continues = llvm.icmp "ult" %pn,%count : i64
  llvm.cond_br %continues, ^scan(%pn : i64), ^normal(%z : i64)
 ^normal(%ex: i64):
  %end = llvm.add %ex,%sixteen : i64
  %fits = llvm.icmp "ule" %end,%e : i64
  llvm.cond_br %fits, ^vector, ^remaining
 ^vector:
  %part = llvm.getelementptr %tmp[%ex] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %op = llvm.getelementptr %out[%ex] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %h = ame.mls.rm %cfg,%part : (!m,!llvm.ptr) -> !m
  %num = ame.mmul.ew %cfg,%h,%scale : (!m,!m,!m) -> !m
  %fnum = ame.mconv.ew %fcfg,%num : (!mf,!m) -> !mf
  %fi = ame.mmul.ew %fcfg,%fnum,%coeff : (!mf,!mf,!mf) -> !mf
  ame.mss.rm %fi,%op : (!mf,!llvm.ptr) -> ()
  llvm.br ^normal(%end : i64)
 ^remaining:
  %tailmore = llvm.icmp "ult" %ex,%e : i64
  llvm.cond_br %tailmore, ^scalar, ^done
 ^scalar:
  %ht = llvm.getelementptr %tmp[%ex] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %val = llvm.load %ht : !llvm.ptr -> i32
  %v = llvm.mul %val,%ei : i32
  %vf = llvm.sitofp %v : i32 to f32
  %outf = llvm.fdiv %vf,%df : f32
  %ot = llvm.getelementptr %out[%ex] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  llvm.store %outf,%ot : f32,!llvm.ptr
  %exnext = llvm.add %ex,%one : i64
  llvm.br ^normal(%exnext : i64)
 ^done:
  %status = llvm.inline_asm has_side_effects "csrr $0, 0x800", "=r,~{memory}" : () -> i64
  %bad = llvm.and %status, %one : i64
  ame.release : () -> ()
  llvm.return %bad : i64
 }
}
