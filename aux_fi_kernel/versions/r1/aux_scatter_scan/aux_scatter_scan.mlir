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
  %widebits = llvm.mlir.constant(1073741888 : i64) : i64
  %wseed = llvm.mlir.undef : !wide
  %wcfg = ame.msettyp %wseed, %widebits : (!wide,i64) -> !wide
  %ones = ame.mbcast.m.x %cfg, %one, %dtype : (!m,i64,i64) -> !m
  %nb = llvm.udiv %count, %sixteen : i64
  %limit = llvm.mul %nb, %sixteen : i64
  llvm.br ^group(%z : i64)
 ^group(%lo: i64):
  %hi = llvm.add %lo, %four : i64
  %low = ame.mbcast.m.x %cfg, %lo, %dtype : (!m,i64,i64) -> !m
  %high = ame.mbcast.m.x %cfg, %hi, %dtype : (!m,i64,i64) -> !m
  %empty = ame.mzero.2d.m %cfg : (!m) -> !m
  llvm.br ^check(%z,%empty : i64,!m)
 ^check(%pos: i64,%hist: !m):
  %more = llvm.icmp "ult" %pos,%limit : i64
  llvm.cond_br %more, ^block, ^reduce
 ^block:
  %ptr = llvm.getelementptr %x[%pos] : (!llvm.ptr,i64) -> !llvm.ptr, i64
  %wideids = ame.mls.rm %wcfg,%ptr : (!wide,!llvm.ptr) -> !wide
  %ids = ame.mconv.ew %cfg,%wideids : (!m,!wide) -> !m
  %ge = ame.mcmpge.ew %cfg,%ids,%low : (!m,!m,!m) -> !m
  %lt = ame.mcmplt.ew %cfg,%ids,%high : (!m,!m,!m) -> !m
  %mask = ame.mand.ew %cfg,%ge,%lt : (!m,!m,!m) -> !m
  %inc = ame.mand.ew %cfg,%mask,%ones : (!m,!m,!m) -> !m
  %updated = ame.mcolscatadd.ew %hist,%inc,%ids : (!m,!m,!m) -> !m
  %next = llvm.add %pos,%sixteen : i64
  llvm.br ^check(%next,%updated : i64,!m)
 ^reduce:
  %counts = ame.mreduceadd.col %cfg,%hist : (!m,!m) -> !m
  ame.mss.rm %counts,%tmp : (!m,!llvm.ptr) -> ()
  llvm.br ^tail(%limit : i64)
 ^tail(%j: i64):
  %tailmore = llvm.icmp "ult" %j,%count : i64
  llvm.cond_br %tailmore, ^read, ^emit(%lo : i64)
 ^read:
  %tp = llvm.getelementptr %x[%j] : (!llvm.ptr,i64) -> !llvm.ptr, i64
  %id = llvm.load %tp : !llvm.ptr -> i64
  %rel = llvm.sub %id,%lo : i64
  %hit = llvm.icmp "ult" %rel,%four : i64
  llvm.cond_br %hit, ^add, ^advance
 ^add:
  %bucket = llvm.getelementptr %tmp[%rel] : (!llvm.ptr,i64) -> !llvm.ptr, i32
  %v = llvm.load %bucket : !llvm.ptr -> i32
  %w = llvm.add %v,%oi : i32
  llvm.store %w,%bucket : i32,!llvm.ptr
  llvm.br ^advance
 ^advance:
  %jnext = llvm.add %j,%one : i64
  llvm.br ^tail(%jnext : i64)
 ^emit(%expid: i64):
  %slot = llvm.sub %expid,%lo : i64
  %hp = llvm.getelementptr %tmp[%slot] : (!llvm.ptr,i64) -> !llvm.ptr, i32
  %h = llvm.load %hp : !llvm.ptr -> i32
  %numer = llvm.mul %h,%ei : i32
  %numf = llvm.sitofp %numer : i32 to f32
  %fi = llvm.fdiv %numf,%df : f32
  %optr = llvm.getelementptr %out[%expid] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  llvm.store %fi,%optr : f32,!llvm.ptr
  %enext = llvm.add %expid,%one : i64
  %last = llvm.icmp "eq" %enext,%e : i64
  llvm.cond_br %last, ^done, ^groupcheck
 ^groupcheck:
  %boundary = llvm.icmp "eq" %enext,%hi : i64
  llvm.cond_br %boundary, ^group(%hi : i64), ^emit(%enext : i64)
 ^done:
  %status = llvm.inline_asm has_side_effects "csrr $0, 0x800", "=r,~{memory}" : () -> i64
  %bad = llvm.and %status, %one : i64
  ame.release : () -> ()
  llvm.return %bad : i64
 }
}
