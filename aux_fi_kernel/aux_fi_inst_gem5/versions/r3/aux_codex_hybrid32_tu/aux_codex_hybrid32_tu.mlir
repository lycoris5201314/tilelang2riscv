// Codex unified experimental entry: existing size-only dispatch, TU RVV32+AME long body.
// Reserve histogram[-1] for masked routes; discard it on output. Unroll 16.
// Original [N,K] int64 route table; -1 is ignored. Output: E FP32 expert frequencies.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>
!wide = !llvm.target<"riscv.ztt.matrix", i64, 4, 4>
!mf = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>
module {
 llvm.func @aux_rvv_zero(!llvm.ptr,i64)
 llvm.func @aux_rvv_count(!llvm.ptr,i64,!llvm.ptr)
 llvm.func internal @large(%x: !llvm.ptr, %out: !llvm.ptr, %n: i64, %k: i64, %e: i64, %den: i64, %rounds: i64, %tmp: !llvm.ptr) -> i64 {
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
  llvm.cond_br %jmore, ^zero(%jn : i64), ^scan(%x,%count : !llvm.ptr,i64)
 ^scan(%row: !llvm.ptr, %left: i64):
  %width = llvm.mlir.constant(16 : i64) : i64
  %fitsgroup = llvm.icmp "uge" %left,%width : i64
  llvm.cond_br %fitsgroup,^bulk,^remain
 ^bulk:
  %xp0 = llvm.getelementptr %row[0] : (!llvm.ptr) -> !llvm.ptr,i64
  %id0 = llvm.load %xp0 <alignment = 8> : !llvm.ptr -> i64
  %xp1 = llvm.getelementptr %row[1] : (!llvm.ptr) -> !llvm.ptr,i64
  %id1 = llvm.load %xp1 <alignment = 8> : !llvm.ptr -> i64
  %xp2 = llvm.getelementptr %row[2] : (!llvm.ptr) -> !llvm.ptr,i64
  %id2 = llvm.load %xp2 <alignment = 8> : !llvm.ptr -> i64
  %xp3 = llvm.getelementptr %row[3] : (!llvm.ptr) -> !llvm.ptr,i64
  %id3 = llvm.load %xp3 <alignment = 8> : !llvm.ptr -> i64
  %xp4 = llvm.getelementptr %row[4] : (!llvm.ptr) -> !llvm.ptr,i64
  %id4 = llvm.load %xp4 <alignment = 8> : !llvm.ptr -> i64
  %xp5 = llvm.getelementptr %row[5] : (!llvm.ptr) -> !llvm.ptr,i64
  %id5 = llvm.load %xp5 <alignment = 8> : !llvm.ptr -> i64
  %xp6 = llvm.getelementptr %row[6] : (!llvm.ptr) -> !llvm.ptr,i64
  %id6 = llvm.load %xp6 <alignment = 8> : !llvm.ptr -> i64
  %xp7 = llvm.getelementptr %row[7] : (!llvm.ptr) -> !llvm.ptr,i64
  %id7 = llvm.load %xp7 <alignment = 8> : !llvm.ptr -> i64
  %xp8 = llvm.getelementptr %row[8] : (!llvm.ptr) -> !llvm.ptr,i64
  %id8 = llvm.load %xp8 <alignment = 8> : !llvm.ptr -> i64
  %xp9 = llvm.getelementptr %row[9] : (!llvm.ptr) -> !llvm.ptr,i64
  %id9 = llvm.load %xp9 <alignment = 8> : !llvm.ptr -> i64
  %xp10 = llvm.getelementptr %row[10] : (!llvm.ptr) -> !llvm.ptr,i64
  %id10 = llvm.load %xp10 <alignment = 8> : !llvm.ptr -> i64
  %xp11 = llvm.getelementptr %row[11] : (!llvm.ptr) -> !llvm.ptr,i64
  %id11 = llvm.load %xp11 <alignment = 8> : !llvm.ptr -> i64
  %xp12 = llvm.getelementptr %row[12] : (!llvm.ptr) -> !llvm.ptr,i64
  %id12 = llvm.load %xp12 <alignment = 8> : !llvm.ptr -> i64
  %xp13 = llvm.getelementptr %row[13] : (!llvm.ptr) -> !llvm.ptr,i64
  %id13 = llvm.load %xp13 <alignment = 8> : !llvm.ptr -> i64
  %xp14 = llvm.getelementptr %row[14] : (!llvm.ptr) -> !llvm.ptr,i64
  %id14 = llvm.load %xp14 <alignment = 8> : !llvm.ptr -> i64
  %xp15 = llvm.getelementptr %row[15] : (!llvm.ptr) -> !llvm.ptr,i64
  %id15 = llvm.load %xp15 <alignment = 8> : !llvm.ptr -> i64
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
  %bp4 = llvm.getelementptr %histbase[%id4] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h4 = llvm.load %bp4 : !llvm.ptr -> i32
  %inc4 = llvm.add %h4,%oi : i32
  llvm.store %inc4,%bp4 : i32,!llvm.ptr
  %bp5 = llvm.getelementptr %histbase[%id5] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h5 = llvm.load %bp5 : !llvm.ptr -> i32
  %inc5 = llvm.add %h5,%oi : i32
  llvm.store %inc5,%bp5 : i32,!llvm.ptr
  %bp6 = llvm.getelementptr %histbase[%id6] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h6 = llvm.load %bp6 : !llvm.ptr -> i32
  %inc6 = llvm.add %h6,%oi : i32
  llvm.store %inc6,%bp6 : i32,!llvm.ptr
  %bp7 = llvm.getelementptr %histbase[%id7] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h7 = llvm.load %bp7 : !llvm.ptr -> i32
  %inc7 = llvm.add %h7,%oi : i32
  llvm.store %inc7,%bp7 : i32,!llvm.ptr
  %bp8 = llvm.getelementptr %histbase[%id8] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h8 = llvm.load %bp8 : !llvm.ptr -> i32
  %inc8 = llvm.add %h8,%oi : i32
  llvm.store %inc8,%bp8 : i32,!llvm.ptr
  %bp9 = llvm.getelementptr %histbase[%id9] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h9 = llvm.load %bp9 : !llvm.ptr -> i32
  %inc9 = llvm.add %h9,%oi : i32
  llvm.store %inc9,%bp9 : i32,!llvm.ptr
  %bp10 = llvm.getelementptr %histbase[%id10] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h10 = llvm.load %bp10 : !llvm.ptr -> i32
  %inc10 = llvm.add %h10,%oi : i32
  llvm.store %inc10,%bp10 : i32,!llvm.ptr
  %bp11 = llvm.getelementptr %histbase[%id11] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h11 = llvm.load %bp11 : !llvm.ptr -> i32
  %inc11 = llvm.add %h11,%oi : i32
  llvm.store %inc11,%bp11 : i32,!llvm.ptr
  %bp12 = llvm.getelementptr %histbase[%id12] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h12 = llvm.load %bp12 : !llvm.ptr -> i32
  %inc12 = llvm.add %h12,%oi : i32
  llvm.store %inc12,%bp12 : i32,!llvm.ptr
  %bp13 = llvm.getelementptr %histbase[%id13] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h13 = llvm.load %bp13 : !llvm.ptr -> i32
  %inc13 = llvm.add %h13,%oi : i32
  llvm.store %inc13,%bp13 : i32,!llvm.ptr
  %bp14 = llvm.getelementptr %histbase[%id14] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h14 = llvm.load %bp14 : !llvm.ptr -> i32
  %inc14 = llvm.add %h14,%oi : i32
  llvm.store %inc14,%bp14 : i32,!llvm.ptr
  %bp15 = llvm.getelementptr %histbase[%id15] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h15 = llvm.load %bp15 : !llvm.ptr -> i32
  %inc15 = llvm.add %h15,%oi : i32
  llvm.store %inc15,%bp15 : i32,!llvm.ptr
  %nextrow = llvm.getelementptr %row[16] : (!llvm.ptr) -> !llvm.ptr,i64
  %rest = llvm.sub %left,%width : i64
  llvm.br ^scan(%nextrow,%rest : !llvm.ptr,i64)
 ^remain:
  %single = llvm.icmp "ne" %left,%z : i64
  llvm.cond_br %single,^single,^acquire
 ^single:
  %rid = llvm.load %row <alignment = 8> : !llvm.ptr -> i64
  %th = llvm.getelementptr %histbase[%rid] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %oldh = llvm.load %th : !llvm.ptr -> i32
  %inc = llvm.add %oldh,%oi : i32
  llvm.store %inc,%th : i32,!llvm.ptr
  %pnext = llvm.getelementptr %row[1] : (!llvm.ptr) -> !llvm.ptr,i64
  %leftnext = llvm.sub %left,%one : i64
  llvm.br ^scan(%pnext,%leftnext : !llvm.ptr,i64)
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
  %fdesc = llvm.mlir.constant(540016928 : i64) : i64
  %fseed = llvm.mlir.undef : !mf
  %ef = llvm.sitofp %e : i64 to f32
  %factor = llvm.fdiv %ef,%df : f32
  %fbits = llvm.bitcast %factor : f32 to i32
  %fscalar = llvm.zext %fbits : i32 to i64
  llvm.inline_asm has_side_effects "csrw 0xcc2, $0", "r,~{memory}" %fdesc : (i64) -> ()
  %hcfg = ame.msettyp %seed,%dtype : (!m,i64) -> !m
  %fnumcfg = ame.msettyp %fseed,%fdesc : (!mf,i64) -> !mf
  llvm.br ^normal(%z,%hcfg,%fnumcfg : i64,!m,!mf)

 ^normal(%ex: i64,%hprev: !m,%fprev: !mf):
  %end = llvm.add %ex,%sixteen : i64
  %fits = llvm.icmp "ule" %end,%e : i64
  %have = llvm.icmp "ult" %ex,%e : i64
  llvm.cond_br %have, ^vector, ^done
 ^vector:
  %part = llvm.getelementptr %histbase[%ex] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %direct = llvm.getelementptr %out[%ex] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %extra = llvm.getelementptr %histbase[%padded] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %op = llvm.select %fits,%direct,%extra : i1,!llvm.ptr
  %h = ame.mls.rm %hprev,%part : (!m,!llvm.ptr) -> !m
  %fh = ame.mconv.ew %fprev,%h : (!mf,!m) -> !mf
  %fi = ame.mmul.ew.x %fh,%fscalar,%fh : (!mf,i64,!mf) -> !mf
  ame.mss.rm %fi,%op : (!mf,!llvm.ptr) -> ()
  llvm.cond_br %fits,^normal(%end,%h,%fi : i64,!m,!mf),^copy(%ex : i64)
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
 llvm.func internal @fast_small(%x: !llvm.ptr, %out: !llvm.ptr, %n: i64, %k: i64, %e: i64, %den: i64, %rounds: i64, %tmp: !llvm.ptr) -> i64 {
  %z = llvm.mlir.constant(0 : i64) : i64
  %one = llvm.mlir.constant(1 : i64) : i64
  %sixteen = llvm.mlir.constant(16 : i64) : i64
  %zi = llvm.mlir.constant(0 : i32) : i32
  %oi = llvm.mlir.constant(1 : i32) : i32
  %dtype = llvm.mlir.constant(1073741856 : i64) : i64
  %wtype = llvm.mlir.constant(1073741888 : i64) : i64
  %count = llvm.mul %n,%k : i64
  %d = llvm.mul %n,%den : i64
  %df = llvm.sitofp %d : i64 to f32
  %ef = llvm.sitofp %e : i64 to f32
  %scale = llvm.fdiv %ef,%df : f32
  %owner = ame.acquire %z : (i64) -> i64
  %ob = llvm.and %owner,%one : i64
  %yes = llvm.icmp "ne" %ob,%z : i64
  llvm.cond_br %yes,^owned,^fail
 ^fail:
  llvm.return %one : i64
 ^owned:
  llvm.inline_asm has_side_effects "csrw 0x800, zero", "~{memory}" : () -> ()
  %seed = llvm.mlir.undef : !m
  %wseed = llvm.mlir.undef : !wide
  %ones_cfg = ame.msettyp %seed,%dtype : (!m,i64) -> !m
  %ones = ame.mbcast.m.x %ones_cfg,%one,%dtype : (!m,i64,i64) -> !m
  %hist_cfg = ame.msettyp %seed,%dtype : (!m,i64) -> !m
  %empty = ame.mzero.2d.m %hist_cfg : (!m) -> !m
  %wide_cfg = ame.msettyp %wseed,%wtype : (!wide,i64) -> !wide
  %mask_cfg = ame.msettyp %seed,%dtype : (!m,i64) -> !m
  %block = llvm.mlir.constant(64 : i64) : i64
  llvm.br ^wide_scan(%z,%empty,%wide_cfg,%mask_cfg : i64,!m,!wide,!m)
 ^wide_scan(%base: i64,%carried: !m,%wprev: !wide,%mprev: !m):
  %blockend = llvm.add %base,%block : i64
  %hasblock = llvm.icmp "ule" %blockend,%count : i64
  llvm.cond_br %hasblock,^wide_batch,^scan(%base,%carried,%wprev,%mprev : i64,!m,!wide,!m)
 ^wide_batch:
  %p0 = llvm.getelementptr %x[%base] : (!llvm.ptr,i64) -> !llvm.ptr,i64
  %w0 = ame.mls.rm %wprev,%p0 : (!wide,!llvm.ptr) -> !wide
  %inc0 = ame.mselge.ew %mprev,%w0,%ones : (!m,!wide,!m) -> !m
  %h0 = ame.mcolscatadd.ew %carried,%inc0,%w0 : (!m,!m,!wide) -> !m
  %pos0 = llvm.add %base,%sixteen : i64
  %p1 = llvm.getelementptr %x[%pos0] : (!llvm.ptr,i64) -> !llvm.ptr,i64
  %w1 = ame.mls.rm %w0,%p1 : (!wide,!llvm.ptr) -> !wide
  %inc1 = ame.mselge.ew %inc0,%w1,%ones : (!m,!wide,!m) -> !m
  %h1 = ame.mcolscatadd.ew %h0,%inc1,%w1 : (!m,!m,!wide) -> !m
  %pos1 = llvm.add %pos0,%sixteen : i64
  %p2 = llvm.getelementptr %x[%pos1] : (!llvm.ptr,i64) -> !llvm.ptr,i64
  %w2 = ame.mls.rm %w1,%p2 : (!wide,!llvm.ptr) -> !wide
  %inc2 = ame.mselge.ew %inc1,%w2,%ones : (!m,!wide,!m) -> !m
  %h2 = ame.mcolscatadd.ew %h1,%inc2,%w2 : (!m,!m,!wide) -> !m
  %pos2 = llvm.add %pos1,%sixteen : i64
  %p3 = llvm.getelementptr %x[%pos2] : (!llvm.ptr,i64) -> !llvm.ptr,i64
  %w3 = ame.mls.rm %w2,%p3 : (!wide,!llvm.ptr) -> !wide
  %inc3 = ame.mselge.ew %inc2,%w3,%ones : (!m,!wide,!m) -> !m
  %h3 = ame.mcolscatadd.ew %h2,%inc3,%w3 : (!m,!m,!wide) -> !m
  %pos3 = llvm.add %pos2,%sixteen : i64
  llvm.br ^wide_scan(%blockend,%h3,%w3,%inc3 : i64,!m,!wide,!m)
 ^scan(%pos: i64,%hist: !m,%oldwide: !wide,%oldmask: !m):
  %end = llvm.add %pos,%sixteen : i64
  %more = llvm.icmp "ule" %end,%count : i64
  llvm.cond_br %more,^batch,^reduce
 ^batch:
  %ptr = llvm.getelementptr %x[%pos] : (!llvm.ptr,i64) -> !llvm.ptr,i64
  %wide = ame.mls.rm %oldwide,%ptr : (!wide,!llvm.ptr) -> !wide
  %inc = ame.mselge.ew %oldmask,%wide,%ones : (!m,!wide,!m) -> !m
  %updated = ame.mcolscatadd.ew %hist,%inc,%wide : (!m,!m,!wide) -> !m
  llvm.br ^scan(%end,%updated,%wide,%inc : i64,!m,!wide,!m)
 ^reduce:
  %sums = ame.mreduceadd.col %hist,%hist : (!m,!m) -> !m
  ame.mss.rm %sums,%tmp : (!m,!llvm.ptr) -> ()
  %status = llvm.inline_asm has_side_effects "csrr $0, 0x800", "=r,~{memory}" : () -> i64
  %bad = llvm.and %status,%one : i64
  ame.release : () -> ()
  %good = llvm.icmp "eq" %bad,%z : i64
  llvm.cond_br %good,^tail(%pos : i64),^error
 ^error:
  llvm.return %bad : i64
 ^tail(%i: i64):
  %has = llvm.icmp "ult" %i,%count : i64
  llvm.cond_br %has,^read,^emit(%z : i64)
 ^read:
  %p = llvm.getelementptr %x[%i] : (!llvm.ptr,i64) -> !llvm.ptr,i64
  %id = llvm.load %p <alignment = 8> : !llvm.ptr -> i64
  %valid = llvm.icmp "sge" %id,%z : i64
  llvm.cond_br %valid,^add,^next
 ^add:
  %hp = llvm.getelementptr %tmp[%id] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %old = llvm.load %hp : !llvm.ptr -> i32
  %new = llvm.add %old,%oi : i32
  llvm.store %new,%hp : i32,!llvm.ptr
  llvm.br ^next
 ^next:
  %after = llvm.add %i,%one : i64
  llvm.br ^tail(%after : i64)
 ^emit(%ex: i64):
  %hpout = llvm.getelementptr %tmp[%ex] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %h = llvm.load %hpout : !llvm.ptr -> i32
  %hf = llvm.sitofp %h : i32 to f32
  %value = llvm.fmul %hf,%scale : f32
  %op = llvm.getelementptr %out[%ex] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  llvm.store %value,%op : f32,!llvm.ptr
  %nex = llvm.add %ex,%one : i64
  %hasexpert = llvm.icmp "ult" %nex,%e : i64
  llvm.cond_br %hasexpert,^emit(%nex : i64),^done
 ^done:
  llvm.return %z : i64
 }
 llvm.func internal @rvv_large(%x: !llvm.ptr, %out: !llvm.ptr, %n: i64, %k: i64, %e: i64, %den: i64, %rounds: i64, %tmp: !llvm.ptr) -> i64 {
  %z = llvm.mlir.constant(0 : i64) : i64
  %one = llvm.mlir.constant(1 : i64) : i64
  %four = llvm.mlir.constant(4 : i64) : i64
  %lanes = llvm.mlir.constant(32 : i64) : i64
  %rowstride = llvm.mlir.constant(128 : i64) : i64
  %sixteen = llvm.mlir.constant(16 : i64) : i64
  %zi = llvm.mlir.constant(0 : i32) : i32
  %oi = llvm.mlir.constant(1 : i32) : i32
  %dtype = llvm.mlir.constant(1073741856 : i64) : i64
  %count = llvm.mul %n, %k : i64
  %d = llvm.mul %n, %den : i64
  %df = llvm.sitofp %d : i64 to f32
  %sentidx = llvm.mlir.constant(15 : i64) : i64
  %padded0 = llvm.add %e,%sentidx : i64
  %tiles = llvm.udiv %padded0,%sixteen : i64
  %padded = llvm.mul %tiles,%sixteen : i64
  %storage = llvm.mul %padded,%lanes : i64
  %slack = llvm.mlir.constant(48 : i64) : i64
  %allocation = llvm.add %storage,%slack : i64
  %localmem = llvm.alloca %allocation x i32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
  %head = llvm.mlir.constant(32 : i64) : i64
  %histbase = llvm.getelementptr %localmem[%head] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %sent0 = llvm.getelementptr %localmem[0] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent0 : i32,!llvm.ptr
  %sent1 = llvm.getelementptr %localmem[1] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent1 : i32,!llvm.ptr
  %sent2 = llvm.getelementptr %localmem[2] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent2 : i32,!llvm.ptr
  %sent3 = llvm.getelementptr %localmem[3] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent3 : i32,!llvm.ptr
  %sent4 = llvm.getelementptr %localmem[4] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent4 : i32,!llvm.ptr
  %sent5 = llvm.getelementptr %localmem[5] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent5 : i32,!llvm.ptr
  %sent6 = llvm.getelementptr %localmem[6] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent6 : i32,!llvm.ptr
  %sent7 = llvm.getelementptr %localmem[7] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent7 : i32,!llvm.ptr
  %sent8 = llvm.getelementptr %localmem[8] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent8 : i32,!llvm.ptr
  %sent9 = llvm.getelementptr %localmem[9] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent9 : i32,!llvm.ptr
  %sent10 = llvm.getelementptr %localmem[10] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent10 : i32,!llvm.ptr
  %sent11 = llvm.getelementptr %localmem[11] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent11 : i32,!llvm.ptr
  %sent12 = llvm.getelementptr %localmem[12] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent12 : i32,!llvm.ptr
  %sent13 = llvm.getelementptr %localmem[13] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent13 : i32,!llvm.ptr
  %sent14 = llvm.getelementptr %localmem[14] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent14 : i32,!llvm.ptr
  %sent15 = llvm.getelementptr %localmem[15] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent15 : i32,!llvm.ptr
  %sent16 = llvm.getelementptr %localmem[16] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent16 : i32,!llvm.ptr
  %sent17 = llvm.getelementptr %localmem[17] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent17 : i32,!llvm.ptr
  %sent18 = llvm.getelementptr %localmem[18] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent18 : i32,!llvm.ptr
  %sent19 = llvm.getelementptr %localmem[19] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent19 : i32,!llvm.ptr
  %sent20 = llvm.getelementptr %localmem[20] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent20 : i32,!llvm.ptr
  %sent21 = llvm.getelementptr %localmem[21] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent21 : i32,!llvm.ptr
  %sent22 = llvm.getelementptr %localmem[22] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent22 : i32,!llvm.ptr
  %sent23 = llvm.getelementptr %localmem[23] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent23 : i32,!llvm.ptr
  %sent24 = llvm.getelementptr %localmem[24] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent24 : i32,!llvm.ptr
  %sent25 = llvm.getelementptr %localmem[25] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent25 : i32,!llvm.ptr
  %sent26 = llvm.getelementptr %localmem[26] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent26 : i32,!llvm.ptr
  %sent27 = llvm.getelementptr %localmem[27] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent27 : i32,!llvm.ptr
  %sent28 = llvm.getelementptr %localmem[28] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent28 : i32,!llvm.ptr
  %sent29 = llvm.getelementptr %localmem[29] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent29 : i32,!llvm.ptr
  %sent30 = llvm.getelementptr %localmem[30] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent30 : i32,!llvm.ptr
  %sent31 = llvm.getelementptr %localmem[31] : (!llvm.ptr) -> !llvm.ptr,i32
  llvm.store %zi,%sent31 : i32,!llvm.ptr
  llvm.call @aux_rvv_zero(%histbase,%storage) : (!llvm.ptr,i64) -> ()
  llvm.br ^scan
 ^scan:
  llvm.call @aux_rvv_count(%x,%count,%histbase) : (!llvm.ptr,i64,!llvm.ptr) -> ()
  llvm.br ^acquire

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
  %scale_cfg = ame.msettyp %fseed,%fdesc : (!mf,i64) -> !mf
  %scale = ame.mbcast.m.x %scale_cfg,%eu,%fdesc : (!mf,i64,i64) -> !mf
  llvm.br ^normal(%z : i64)

 ^normal(%ex: i64):
  %end = llvm.add %ex,%four : i64
  %fits = llvm.icmp "ule" %end,%e : i64
  %have = llvm.icmp "ult" %ex,%e : i64
  llvm.cond_br %have, ^vector, ^done
 ^vector:
  %tileoffset = llvm.mul %ex,%lanes : i64
  %part = llvm.getelementptr %histbase[%tileoffset] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %direct = llvm.getelementptr %out[%ex] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %extra = llvm.getelementptr %histbase[%storage] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  %hcfg = ame.msettyp %seed,%dtype : (!m,i64) -> !m
  %lo = ame.mls.st %hcfg,%part,%rowstride : (!m,!llvm.ptr,i64) -> !m
  %other_seed = llvm.mlir.undef : !m
  %other_cfg = ame.msettyp %other_seed,%dtype : (!m,i64) -> !m
  %part1 = llvm.getelementptr %part[4] : (!llvm.ptr) -> !llvm.ptr,i32
  %block1 = ame.mls.st %other_cfg,%part1,%rowstride : (!m,!llvm.ptr,i64) -> !m
  %sumblock1 = ame.madd.ew %lo,%lo,%block1 : (!m,!m,!m) -> !m
  %part2 = llvm.getelementptr %part[8] : (!llvm.ptr) -> !llvm.ptr,i32
  %block2 = ame.mls.st %block1,%part2,%rowstride : (!m,!llvm.ptr,i64) -> !m
  %sumblock2 = ame.madd.ew %sumblock1,%sumblock1,%block2 : (!m,!m,!m) -> !m
  %part3 = llvm.getelementptr %part[12] : (!llvm.ptr) -> !llvm.ptr,i32
  %block3 = ame.mls.st %block2,%part3,%rowstride : (!m,!llvm.ptr,i64) -> !m
  %sumblock3 = ame.madd.ew %sumblock2,%sumblock2,%block3 : (!m,!m,!m) -> !m
  %part4 = llvm.getelementptr %part[16] : (!llvm.ptr) -> !llvm.ptr,i32
  %block4 = ame.mls.st %block3,%part4,%rowstride : (!m,!llvm.ptr,i64) -> !m
  %sumblock4 = ame.madd.ew %sumblock3,%sumblock3,%block4 : (!m,!m,!m) -> !m
  %part5 = llvm.getelementptr %part[20] : (!llvm.ptr) -> !llvm.ptr,i32
  %block5 = ame.mls.st %block4,%part5,%rowstride : (!m,!llvm.ptr,i64) -> !m
  %sumblock5 = ame.madd.ew %sumblock4,%sumblock4,%block5 : (!m,!m,!m) -> !m
  %part6 = llvm.getelementptr %part[24] : (!llvm.ptr) -> !llvm.ptr,i32
  %block6 = ame.mls.st %block5,%part6,%rowstride : (!m,!llvm.ptr,i64) -> !m
  %sumblock6 = ame.madd.ew %sumblock5,%sumblock5,%block6 : (!m,!m,!m) -> !m
  %part7 = llvm.getelementptr %part[28] : (!llvm.ptr) -> !llvm.ptr,i32
  %block7 = ame.mls.st %block6,%part7,%rowstride : (!m,!llvm.ptr,i64) -> !m
  %h = ame.madd.ew %sumblock6,%sumblock6,%block7 : (!m,!m,!m) -> !m
  %sums = ame.mreduceadd.row %h,%h : (!m,!m) -> !m
  %fnumcfg = ame.msettyp %fseed,%fdesc : (!mf,i64) -> !mf
  %fh = ame.mconv.ew %fnumcfg,%sums : (!mf,!m) -> !mf
  %fnum = ame.mmul.ew %fh,%fh,%scale : (!mf,!mf,!mf) -> !mf
  %fi = ame.mmul.ew %fnum,%fnum,%coeff : (!mf,!mf,!mf) -> !mf
  ame.mss.rm %fi,%extra : (!mf,!llvm.ptr) -> ()
  %st = llvm.inline_asm has_side_effects "csrr $0, 0x800", "=r,~{memory}" : () -> i64
  %vbit = llvm.and %st,%one : i64
  %good = llvm.icmp "eq" %vbit,%z : i64
  llvm.cond_br %good,^advance,^done
 ^advance:
  llvm.br ^copy(%ex : i64)
 ^copy(%jout: i64):
  %local = llvm.sub %jout,%ex : i64
  %srcrow = llvm.mul %local,%four : i64
  %slot = llvm.getelementptr %extra[%srcrow] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  %value = llvm.load %slot : !llvm.ptr -> f32
  %dest = llvm.getelementptr %out[%jout] : (!llvm.ptr,i64) -> !llvm.ptr,f32
  llvm.store %value,%dest : f32,!llvm.ptr
  %after = llvm.add %jout,%one : i64
  %moreout = llvm.icmp "ult" %after,%e : i64
  %intile = llvm.icmp "ult" %after,%end : i64
  %again = llvm.and %moreout,%intile : i1
  llvm.cond_br %again,^copy(%after : i64),^normal(%end : i64)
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
  %four = llvm.mlir.constant(4 : i64) : i64
  %small = llvm.icmp "ule" %e,%four : i64
  llvm.cond_br %small,^smallcase,^choose
 ^choose:
  %routes = llvm.mul %n,%k : i64
  %fixed_min = llvm.mlir.constant(8192 : i64) : i64
  %per_expert = llvm.mlir.constant(128 : i64) : i64
  %expert_min = llvm.mul %e,%per_expert : i64
  %larger_min = llvm.icmp "ugt" %expert_min,%fixed_min : i64
  %limit = llvm.select %larger_min,%expert_min,%fixed_min : i1,i64
  %long_enough = llvm.icmp "uge" %routes,%limit : i64
  llvm.cond_br %long_enough,^vectorcase,^largecase
 ^vectorcase:
  %vret = llvm.call @rvv_large(%x,%out,%n,%k,%e,%den,%rounds,%tmp) : (!llvm.ptr,!llvm.ptr,i64,i64,i64,i64,i64,!llvm.ptr) -> i64
  llvm.return %vret : i64

 ^largecase:
  %ret = llvm.call @large(%x,%out,%n,%k,%e,%den,%rounds,%tmp) : (!llvm.ptr,!llvm.ptr,i64,i64,i64,i64,i64,!llvm.ptr) -> i64
  llvm.return %ret : i64
 ^smallcase:
  %smallret = llvm.call @fast_small(%x,%out,%n,%k,%e,%den,%rounds,%tmp) : (!llvm.ptr,!llvm.ptr,i64,i64,i64,i64,i64,!llvm.ptr) -> i64
  llvm.return %smallret : i64
 ^done:
  llvm.return %zero : i64
 }
}
