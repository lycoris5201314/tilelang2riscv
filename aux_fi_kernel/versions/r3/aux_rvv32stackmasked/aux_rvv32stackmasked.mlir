// Timed stack allocation, 32 private counters/expert; experimental.
// Mixed RVV+AME experiment: RVV private histogram, AME reduction and normalization.
// Reserve histogram[-1] for masked routes; discard it on output. Unroll 16.
// Original [N,K] int64 route table; -1 is ignored. Output: E FP32 expert frequencies.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>
!wide = !llvm.target<"riscv.ztt.matrix", i64, 4, 4>
!mf = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>
module {
 llvm.func @aux_rvv_count(!llvm.ptr,i64,!llvm.ptr)
 llvm.func internal @compute(%x: !llvm.ptr, %out: !llvm.ptr, %n: i64, %k: i64, %e: i64, %den: i64, %rounds: i64, %tmp: !llvm.ptr) -> i64 {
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
  llvm.br ^zero(%z : i64)
 ^zero(%j: i64):
  %hp = llvm.getelementptr %histbase[%j] : (!llvm.ptr,i64) -> !llvm.ptr,i32
  llvm.store %zi,%hp : i32,!llvm.ptr
  %jn = llvm.add %j,%one : i64
  %jmore = llvm.icmp "ult" %jn,%storage : i64
  llvm.cond_br %jmore, ^zero(%jn : i64), ^scan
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
  %ret = llvm.call @compute(%x,%out,%n,%k,%e,%den,%rounds,%tmp) : (!llvm.ptr,!llvm.ptr,i64,i64,i64,i64,i64,!llvm.ptr) -> i64
  llvm.return %ret : i64
 ^done:
  llvm.return %zero : i64
 }
}
