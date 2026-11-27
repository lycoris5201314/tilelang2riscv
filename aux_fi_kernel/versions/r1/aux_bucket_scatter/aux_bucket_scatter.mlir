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
  %fifteen = llvm.mlir.constant(15 : i64) : i64
  %three = llvm.mlir.constant(3 : i64) : i64
  %two = llvm.mlir.constant(2 : i64) : i64
  %ep = llvm.add %e,%three : i64
  %groups = llvm.lshr %ep,%two : i64
  %tilewords = llvm.mul %groups,%sixteen : i64
  %buf = llvm.getelementptr %tmp[%tilewords] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %fills = llvm.getelementptr %buf[%tilewords] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %ones = ame.mbcast.m.x %cfg,%one,%dtype : (!m,i64,i64) -> !m
  %empty = ame.mzero.2d.m %cfg : (!m) -> !m
  llvm.br ^clear(%z : i64)
 ^clear(%g: i64):
  %off = llvm.mul %g,%sixteen : i64
  %hp = llvm.getelementptr %tmp[%off] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  ame.mss.rm %empty,%hp : (!m,!llvm.ptr) -> ()
  %fp = llvm.getelementptr %fills[%g] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  llvm.store %zi,%fp : i32,!llvm.ptr
  %gn = llvm.add %g,%one : i64
  %cmore = llvm.icmp "ult" %gn,%groups : i64
  llvm.cond_br %cmore, ^clear(%gn : i64), ^scan(%z : i64)
 ^scan(%pos: i64):
  %xp = llvm.getelementptr %x[%pos] : (!llvm.ptr,i64) -> !llvm.ptr,i64
  %id = llvm.load %xp : !llvm.ptr -> i64
  %hit = llvm.icmp "ult" %id,%e : i64
  llvm.cond_br %hit, ^stage, ^advance
 ^stage:
  // Group high bits choose the expert bank. Scatter uses the two low bits.
  %bank = llvm.lshr %id,%two : i64
  %base = llvm.mul %bank,%sixteen : i64
  %fillp = llvm.getelementptr %fills[%bank] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %fill = llvm.load %fillp : !llvm.ptr -> i32
  %fill64 = llvm.zext %fill : i32 to i64
  %index = llvm.add %base,%fill64 : i64
  %slot = llvm.getelementptr %buf[%index] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %rid = llvm.trunc %id : i64 to i32
  llvm.store %rid,%slot : i32,!llvm.ptr
  %full = llvm.icmp "eq" %fill64,%fifteen : i64
  llvm.cond_br %full, ^flush, ^partial
 ^flush:
  %cp = llvm.getelementptr %tmp[%base] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %bp = llvm.getelementptr %buf[%base] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %tile = ame.mls.rm %cfg,%cp : (!m,!llvm.ptr) -> !m
  %idx = ame.mls.rm %cfg,%bp : (!m,!llvm.ptr) -> !m
  %acc = ame.mcolscatadd.ew %tile,%ones,%idx : (!m,!m,!m) -> !m
  ame.mss.rm %acc,%cp : (!m,!llvm.ptr) -> ()
  llvm.store %zi,%fillp : i32,!llvm.ptr
  llvm.br ^advance
 ^partial:
  %fn = llvm.add %fill,%oi : i32
  llvm.store %fn,%fillp : i32,!llvm.ptr
  llvm.br ^advance
 ^advance:
  %pn = llvm.add %pos,%one : i64
  %next = llvm.icmp "ult" %pn,%count : i64
  llvm.cond_br %next, ^scan(%pn : i64), ^finish(%z : i64)
 ^finish(%b: i64):
  %hb = llvm.mul %b,%sixteen : i64
  %rowp = llvm.getelementptr %tmp[%hb] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %hist = ame.mls.rm %cfg,%rowp : (!m,!llvm.ptr) -> !m
  %reduced = ame.mreduceadd.col %cfg,%hist : (!m,!m) -> !m
  ame.mss.rm %reduced,%rowp : (!m,!llvm.ptr) -> ()
  %fillptr = llvm.getelementptr %fills[%b] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %rest32 = llvm.load %fillptr : !llvm.ptr -> i32
  %rest = llvm.zext %rest32 : i32 to i64
  %elo = llvm.mul %b,%four : i64
  llvm.br ^tail(%z : i64)
 ^tail(%i: i64):
  %tm = llvm.icmp "ult" %i,%rest : i64
  llvm.cond_br %tm, ^increment, ^emit(%z : i64)
 ^increment:
  %ii = llvm.add %hb,%i : i64
  %bi = llvm.getelementptr %buf[%ii] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %iv = llvm.load %bi : !llvm.ptr -> i32
  %iv64 = llvm.zext %iv : i32 to i64
  %within = llvm.and %iv64,%three : i64
  %cell = llvm.getelementptr %rowp[%within] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %old = llvm.load %cell : !llvm.ptr -> i32
  %new = llvm.add %old,%oi : i32
  llvm.store %new,%cell : i32,!llvm.ptr
  %inext = llvm.add %i,%one : i64
  llvm.br ^tail(%inext : i64)
 ^emit(%col: i64):
  %ei64 = llvm.add %elo,%col : i64
  %cpout = llvm.getelementptr %rowp[%col] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %cnt = llvm.load %cpout : !llvm.ptr -> i32
  %v = llvm.mul %cnt,%ei : i32
  %f = llvm.sitofp %v : i32 to f32
  %fi = llvm.fdiv %f,%df : f32
  %optr = llvm.getelementptr %out[%ei64] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  llvm.store %fi,%optr : f32,!llvm.ptr
  %en = llvm.add %ei64,%one : i64
  %done = llvm.icmp "eq" %en,%e : i64
  llvm.cond_br %done, ^done, ^nextcol
 ^nextcol:
  %cn = llvm.add %col,%one : i64
  %inner = llvm.icmp "ult" %cn,%four : i64
  %bn = llvm.add %b,%one : i64
  llvm.cond_br %inner, ^emit(%cn : i64), ^finish(%bn : i64)
 ^done:
  %status = llvm.inline_asm has_side_effects "csrr $0, 0x800", "=r,~{memory}" : () -> i64
  %bad = llvm.and %status, %one : i64
  ame.release : () -> ()
  llvm.return %bad : i64
 }
}
