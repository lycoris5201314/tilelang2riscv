	.attribute	4, 16
	.attribute	5, "rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0_zicsr2p0_zmmul1p0_zaamo1p0_zalrsc1p0_zca1p0_zcd1p0_xame0p6"
	.file	"LLVMDialectModule"
	.text
	.p2align	1                               # -- Begin function compute
	.type	compute,@function
compute:                                # @compute
	.cfi_startproc
# %bb.0:
	ame.acquire	a2, zero
	andi	a2, a2, 1
	beqz	a2, .LBB0_6
# %bb.1:
	lui	a2, 131840
	#APP
	csrw	amestatus, zero
	#NO_APP
	addi	a2, a2, 288
	#APP
	csrw	amestype, a2
	#NO_APP
	andi	a3, a1, -32
	msettyp	m0, a2
	li	a2, 0
	beqz	a3, .LBB0_3
	.p2align	2
.LBB0_2:                                # =>This Inner Loop Header: Depth=1
	mls.rm	m0, a0
	mexp2.ew	m0, m0
	addi	a4, a0, 64
	mss.rm	m0, a0
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 128
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 192
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 256
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 320
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 384
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 448
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 512
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 576
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 640
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 704
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 768
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 832
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 896
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 960
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 1024
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 1088
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 1152
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 1216
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 1280
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 1344
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 1408
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 1472
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 1536
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 1600
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 1664
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 1728
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 1792
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 1856
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 1920
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	mss.rm	m0, a4
	addi	a4, a0, 1984
	mls.rm	m0, a4
	mexp2.ew	m0, m0
	addi	a0, a0, 2047
	addi	a2, a2, 32
	mss.rm	m0, a4
	addi	a0, a0, 1
	blt	a2, a3, .LBB0_2
.LBB0_3:
	bge	a2, a1, .LBB0_5
	.p2align	2
.LBB0_4:                                # =>This Inner Loop Header: Depth=1
	mls.rm	m0, a0
	mexp2.ew	m0, m0
	addi	a2, a2, 1
	mss.rm	m0, a0
	addi	a0, a0, 64
	blt	a2, a1, .LBB0_4
.LBB0_5:
	#APP
	csrr	a0, amestatus
	#NO_APP
	ame.release
	andi	a0, a0, 1
	ret
.LBB0_6:
	li	a0, 1
	ret
.Lfunc_end0:
	.size	compute, .Lfunc_end0-compute
	.cfi_endproc
                                        # -- End function
	.globl	kernel                          # -- Begin function kernel
	.p2align	1
	.type	kernel,@function
kernel:                                 # @kernel
	.cfi_startproc
# %bb.0:
	addi	sp, sp, -32
	.cfi_def_cfa_offset 32
	sd	ra, 24(sp)                      # 8-byte Folded Spill
	sd	s0, 16(sp)                      # 8-byte Folded Spill
	sd	s1, 8(sp)                       # 8-byte Folded Spill
	sd	s2, 0(sp)                       # 8-byte Folded Spill
	.cfi_offset ra, -8
	.cfi_offset s0, -16
	.cfi_offset s1, -24
	.cfi_offset s2, -32
	beqz	a2, .LBB1_3
# %bb.1:
	mv	s0, a6
	mv	s1, a2
	mv	s2, a1
	call	sink_rvv_prepare
	mv	a0, s2
	mv	a1, s1
	call	compute
	bnez	a0, .LBB1_4
# %bb.2:
	mv	a0, s2
	mv	a1, s1
	mv	a2, s0
	call	sink_rvv_finish
.LBB1_3:
	li	a0, 0
.LBB1_4:
	ld	ra, 24(sp)                      # 8-byte Folded Reload
	ld	s0, 16(sp)                      # 8-byte Folded Reload
	ld	s1, 8(sp)                       # 8-byte Folded Reload
	ld	s2, 0(sp)                       # 8-byte Folded Reload
	.cfi_restore ra
	.cfi_restore s0
	.cfi_restore s1
	.cfi_restore s2
	addi	sp, sp, 32
	.cfi_def_cfa_offset 0
	ret
.Lfunc_end1:
	.size	kernel, .Lfunc_end1-kernel
	.cfi_endproc
                                        # -- End function
	.section	".note.GNU-stack","",@progbits
