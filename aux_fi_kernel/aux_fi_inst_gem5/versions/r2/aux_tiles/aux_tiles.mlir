// Reserve histogram[-1] for masked routes; discard it on output. Unroll 4.
// Original [N,K] int64 route table; -1 is ignored. Output: E FP32 expert frequencies.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>
!wide = !llvm.target<"riscv.ztt.matrix", i64, 4, 4>
!mf = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>
module {
 llvm.func internal @compute(%x: !llvm.ptr, %out: !llvm.ptr, %n: i64, %k: i64, %e: i64, %den: i64, %rounds: i64, %tmp: !llvm.ptr) -> i64 {
  %z = llvm.mlir.constant(0 : i64) : i64
  %one = llvm.mlir.constant(1 : i64) : i64
  %four = llvm.mlir.constant(4 : i64) : i64
  %sixteen = llvm.mlir.constant(16 : i64) : i64
  %zi = llvm.mlir.constant(0 : i32) : i32
  %oi = llvm.mlir.constant(1 : i32) : i32
  %dtype = llvm.mlir.constant(1073741856 : i64) : i64
  %count = llvm.mul %n, %k : i64
  %d = llvm.mul %n, %den : i64
  %df = llvm.sitofp %d : i64 to f32
  %histbase = llvm.getelementptr %tmp[%sixteen] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %sentidx = llvm.mlir.constant(15 : i64) : i64
  %sent = llvm.getelementptr %tmp[%sentidx] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  llvm.store %zi,%sent : i32,!llvm.ptr
  %padded0 = llvm.add %e,%sentidx : i64
  %tiles = llvm.udiv %padded0,%sixteen : i64
  %padded = llvm.mul %tiles,%sixteen : i64
  llvm.br ^zero(%z : i64)
 ^zero(%j: i64):
  %hp = llvm.getelementptr %histbase[%j] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  llvm.store %zi,%hp : i32,!llvm.ptr
  %jn = llvm.add %j,%one : i64
  %jmore = llvm.icmp "ult" %jn,%padded : i64
  llvm.cond_br %jmore, ^zero(%jn : i64), ^scan(%z : i64)
 ^scan(%p: i64):
  %width = llvm.mlir.constant(4 : i64) : i64
  %pend = llvm.add %p,%width : i64
  %fitsgroup = llvm.icmp "ule" %pend,%count : i64
  llvm.cond_br %fitsgroup,^bulk,^remain
 ^bulk:
  %row = llvm.getelementptr %x[%p] : (!llvm.ptr,i64) -> !llvm.ptr,i64
  %xp0 = llvm.getelementptr %row[0] : (!llvm.ptr) -> !llvm.ptr,i64
  %id0 = llvm.load %xp0 <alignment = 8> : !llvm.ptr -> i64
  %xp1 = llvm.getelementptr %row[1] : (!llvm.ptr) -> !llvm.ptr,i64
  %id1 = llvm.load %xp1 <alignment = 8> : !llvm.ptr -> i64
  %xp2 = llvm.getelementptr %row[2] : (!llvm.ptr) -> !llvm.ptr,i64
  %id2 = llvm.load %xp2 <alignment = 8> : !llvm.ptr -> i64
  %xp3 = llvm.getelementptr %row[3] : (!llvm.ptr) -> !llvm.ptr,i64
  %id3 = llvm.load %xp3 <alignment = 8> : !llvm.ptr -> i64
  %bp0 = llvm.getelementptr %histbase[%id0] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h0 = llvm.load %bp0 : !llvm.ptr -> i32
  %inc0 = llvm.add %h0,%oi : i32
  llvm.store %inc0,%bp0 : i32,!llvm.ptr
  %bp1 = llvm.getelementptr %histbase[%id1] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h1 = llvm.load %bp1 : !llvm.ptr -> i32
  %inc1 = llvm.add %h1,%oi : i32
  llvm.store %inc1,%bp1 : i32,!llvm.ptr
  %bp2 = llvm.getelementptr %histbase[%id2] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h2 = llvm.load %bp2 : !llvm.ptr -> i32
  %inc2 = llvm.add %h2,%oi : i32
  llvm.store %inc2,%bp2 : i32,!llvm.ptr
  %bp3 = llvm.getelementptr %histbase[%id3] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h3 = llvm.load %bp3 : !llvm.ptr -> i32
  %inc3 = llvm.add %h3,%oi : i32
  llvm.store %inc3,%bp3 : i32,!llvm.ptr
  llvm.br ^scan(%pend : i64)
 ^remain:
  %single = llvm.icmp "ult" %p,%count : i64
  llvm.cond_br %single,^single,^acquire
 ^single:
  %tx = llvm.getelementptr %x[%p] : (!llvm.ptr,i64) -> !llvm.ptr,i64
  %rid = llvm.load %tx <alignment = 8> : !llvm.ptr -> i64
  %th = llvm.getelementptr %histbase[%rid] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %oldh = llvm.load %th : !llvm.ptr -> i32
  %inc = llvm.add %oldh,%oi : i32
  llvm.store %inc,%th : i32,!llvm.ptr
  %pnext = llvm.add %p,%one : i64
  llvm.br ^scan(%pnext : i64)
 ^acquire:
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
  %ef = llvm.sitofp %e : i64 to f32
  %eb = llvm.bitcast %ef : f32 to i32
  %eu = llvm.zext %eb : i32 to i64
  %scale = ame.mbcast.m.x %fcfg,%eu,%fdesc : (!mf,i64,i64) -> !mf
  llvm.br ^normal(%z : i64)

 ^normal(%ex: i64):
  %end = llvm.add %ex,%sixteen : i64
  %fits = llvm.icmp "ule" %end,%e : i64
  %have = llvm.icmp "ult" %ex,%e : i64
  llvm.cond_br %have, ^vector, ^done
 ^vector:
  %part = llvm.getelementptr %histbase[%ex] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %direct = llvm.getelementptr %out[%ex] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %extra = llvm.getelementptr %histbase[%padded] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %op = llvm.select %fits,%direct,%extra : i1,!llvm.ptr
  %hcfg = ame.msettyp %seed,%dtype : (!m,i64) -> !m
  %h = ame.mls.rm %hcfg,%part : (!m,!llvm.ptr) -> !m
  %fnumcfg = ame.msettyp %fseed,%fdesc : (!mf,i64) -> !mf
  %fh = ame.mconv.ew %fnumcfg,%h : (!mf,!m) -> !mf
  %fnum = ame.mmul.ew %fh,%fh,%scale : (!mf,!mf,!mf) -> !mf
  %fi = ame.mmul.ew %fnum,%fnum,%coeff : (!mf,!mf,!mf) -> !mf
  ame.mss.rm %fi,%op : (!mf,!llvm.ptr) -> ()
  %st = llvm.inline_asm has_side_effects "csrr $0, 0x800", "=r,~{memory}" : () -> i64
  %vbit = llvm.and %st,%one : i64
  %good = llvm.icmp "eq" %vbit,%z : i64
  llvm.cond_br %good,^advance,^done
 ^advance:
  llvm.cond_br %fits,^normal(%end : i64),^copy(%ex : i64)
 ^copy(%jout: i64):
  %local = llvm.sub %jout,%ex : i64
  %slot = llvm.getelementptr %extra[%local] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %value = llvm.load %slot : !llvm.ptr -> f32
  %dest = llvm.getelementptr %out[%jout] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  llvm.store %value,%dest : f32,!llvm.ptr
  %after = llvm.add %jout,%one : i64
  %moreout = llvm.icmp "ult" %after,%e : i64
  llvm.cond_br %moreout,^copy(%after : i64),^done
 ^done:
  %status = llvm.inline_asm has_side_effects "csrr $0, 0x800", "=r,~{memory}" : () -> i64
  %bad = llvm.and %status, %one : i64
  ame.release : () -> ()
  llvm.return %bad : i64
 }
llvm.func @kernel(%x: !llvm.ptr, %out: !llvm.ptr, %n: i64, %k: i64, %e: i64, %den: i64, %rounds: i64, %tmp: !llvm.ptr) -> i64 {
  %zero = llvm.mlir.constant(0 : i64) : i64
  %empty = llvm.icmp "eq" %n,%zero : i64
  %noexperts = llvm.icmp "eq" %e,%zero : i64
  llvm.cond_br %noexperts,^done,^tokens
 ^tokens:
  llvm.cond_br %empty,^zeros(%zero : i64),^run
 ^zeros(%j: i64):
  %one = llvm.mlir.constant(1 : i64) : i64
  %fzero = llvm.mlir.constant(0.0 : f32) : f32
  %ptr = llvm.getelementptr %out[%j] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  llvm.store %fzero,%ptr : f32,!llvm.ptr
  %next = llvm.add %j,%one : i64
  %more = llvm.icmp "ult" %next,%e : i64
  llvm.cond_br %more,^zeros(%next : i64),^done
 ^run:
  %ret = llvm.call @compute(%x,%out,%n,%k,%e,%den,%rounds,%tmp) : (!llvm.ptr,!llvm.ptr,i64,i64,i64,i64,i64,!llvm.ptr) -> i64
  llvm.return %ret : i64
 ^done:
  llvm.return %zero : i64
 }
}
