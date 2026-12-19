	.attribute	4, 16
	.attribute	5, "rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0_zicsr2p0_zmmul1p0_zaamo1p0_zalrsc1p0_zca1p0_zcd1p0_xame0p6"
	.file	"LLVMDialectModule"
	.text
	.globl	aux_fi_kernel                   # -- Begin function aux_fi_kernel
	.p2align	1
	.type	aux_fi_kernel,@function
aux_fi_kernel:                          # @aux_fi_kernel
	.cfi_startproc
# %bb.0:
	addi	sp, sp, -576
	.cfi_def_cfa_offset 576
	sd	s0, 568(sp)                     # 8-byte Folded Spill
	sd	s1, 560(sp)                     # 8-byte Folded Spill
	sd	s2, 552(sp)                     # 8-byte Folded Spill
	sd	s3, 544(sp)                     # 8-byte Folded Spill
	sd	s4, 536(sp)                     # 8-byte Folded Spill
	sd	s5, 528(sp)                     # 8-byte Folded Spill
	.cfi_offset s0, -8
	.cfi_offset s1, -16
	.cfi_offset s2, -24
	.cfi_offset s3, -32
	.cfi_offset s4, -40
	.cfi_offset s5, -48
	li	a0, 0
	li	a2, 0
	ld	a5, 608(sp)
	mul	a6, a3, a5
	ld	a5, 576(sp)
	fcvt.s.w	fa5, a6
	li	a6, 1
	addi	a7, sp, 16
	sd	a3, 0(sp)
	sd	a4, 8(sp)
	li	a4, 127
	li	t3, 136
	j	.LBB0_2
.LBB0_1:                                #   in Loop: Header=BB0_2 Depth=1
	addi	a2, a2, 1
	addiw	a0, a0, 128
.LBB0_2:                                # =>This Loop Header: Depth=1
                                        #     Child Loop BB0_4 Depth 2
                                        #     Child Loop BB0_7 Depth 2
                                        #       Child Loop BB0_9 Depth 3
                                        #     Child Loop BB0_12 Depth 2
                                        #       Child Loop BB0_15 Depth 3
                                        #         Child Loop BB0_18 Depth 4
                                        #     Child Loop BB0_23 Depth 2
                                        #       Child Loop BB0_26 Depth 3
	blt	a6, a2, .LBB0_29
# %bb.3:                                #   in Loop: Header=BB0_2 Depth=1
	li	t4, 0
	li	t5, 0
	bltz	a4, .LBB0_5
.LBB0_4:                                #   Parent Loop BB0_2 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	add	t6, a7, t4
	sw	zero, 0(t6)
	addi	t5, t5, 1
	addi	t4, t4, 4
	bge	a4, t5, .LBB0_4
.LBB0_5:                                #   in Loop: Header=BB0_2 Depth=1
	li	t4, 0
	j	.LBB0_7
.LBB0_6:                                #   in Loop: Header=BB0_7 Depth=2
	addi	t4, t4, 1
.LBB0_7:                                #   Parent Loop BB0_2 Depth=1
                                        # =>  This Loop Header: Depth=2
                                        #       Child Loop BB0_9 Depth 3
	blt	a4, t4, .LBB0_10
# %bb.8:                                #   in Loop: Header=BB0_7 Depth=2
	li	t5, 0
	li	t6, 0
	bltz	a4, .LBB0_6
.LBB0_9:                                #   Parent Loop BB0_2 Depth=1
                                        #     Parent Loop BB0_7 Depth=2
                                        # =>    This Inner Loop Header: Depth=3
	add	s0, a7, t5
	sw	zero, 0(s0)
	addi	t6, t6, 1
	addi	t5, t5, 4
	bge	a4, t6, .LBB0_9
	j	.LBB0_6
.LBB0_10:                               #   in Loop: Header=BB0_2 Depth=1
	li	t4, 0
	mv	t5, a0
	j	.LBB0_12
.LBB0_11:                               #   in Loop: Header=BB0_12 Depth=2
	addi	t4, t4, 1
	addiw	t5, t5, 1
.LBB0_12:                               #   Parent Loop BB0_2 Depth=1
                                        # =>  This Loop Header: Depth=2
                                        #       Child Loop BB0_15 Depth 3
                                        #         Child Loop BB0_18 Depth 4
	blt	a4, t4, .LBB0_21
# %bb.13:                               #   in Loop: Header=BB0_12 Depth=2
	li	t6, 0
	sub	s0, a3, t4
	slli	s1, a2, 7
	sub	s0, s0, s1
	addiw	s0, s0, 255
	sraiw	s1, s0, 31
	srliw	s1, s1, 24
	addw	s1, s1, s0
	andi	s2, s1, -256
	xor	s2, s0, s2
	snez	s2, s2
	srliw	s0, s0, 31
	and	s0, s2, s0
	sraiw	s1, s1, 8
	sub	s0, s1, s0
	mv	s1, t5
	j	.LBB0_15
.LBB0_14:                               #   in Loop: Header=BB0_15 Depth=3
	addi	t6, t6, 1
	addiw	s1, s1, 256
.LBB0_15:                               #   Parent Loop BB0_2 Depth=1
                                        #     Parent Loop BB0_12 Depth=2
                                        # =>    This Loop Header: Depth=3
                                        #         Child Loop BB0_18 Depth 4
	bge	t6, s0, .LBB0_11
# %bb.16:                               #   in Loop: Header=BB0_15 Depth=3
	li	s2, 0
	slli	s3, s1, 4
	j	.LBB0_18
.LBB0_17:                               #   in Loop: Header=BB0_18 Depth=4
	addi	s2, s2, 1
	addi	s3, s3, 8
.LBB0_18:                               #   Parent Loop BB0_2 Depth=1
                                        #     Parent Loop BB0_12 Depth=2
                                        #       Parent Loop BB0_15 Depth=3
                                        # =>      This Inner Loop Header: Depth=4
	blt	a6, s2, .LBB0_14
# %bb.19:                               #   in Loop: Header=BB0_18 Depth=4
	add	s4, a1, s3
	lw	s5, 4(s4)
	lw	s4, 0(s4)
	slli	s5, s5, 32
	or	s4, s5, s4
	sext.w	s4, s4
	bltz	s4, .LBB0_17
# %bb.20:                               #   in Loop: Header=BB0_18 Depth=4
	slli	s4, s4, 2
	add	s4, s4, a7
	lw	s5, 0(s4)
	addi	s5, s5, 1
	sw	s5, 0(s4)
	j	.LBB0_17
.LBB0_21:                               #   in Loop: Header=BB0_2 Depth=1
	li	t4, 0
	li	t5, 0
	j	.LBB0_23
.LBB0_22:                               #   in Loop: Header=BB0_23 Depth=2
	addi	t5, t5, 1
	addiw	t4, t4, 1
.LBB0_23:                               #   Parent Loop BB0_2 Depth=1
                                        # =>  This Loop Header: Depth=2
                                        #       Child Loop BB0_26 Depth 3
	blt	a4, t5, .LBB0_1
# %bb.24:                               #   in Loop: Header=BB0_23 Depth=2
	li	t6, 0
	subw	s0, t3, t5
	sraiw	s1, s0, 31
	srliw	s1, s1, 25
	addw	s1, s1, s0
	andi	s2, s1, -128
	xor	s2, s0, s2
	snez	s2, s2
	srliw	s0, s0, 31
	and	s0, s2, s0
	sraiw	s1, s1, 7
	sub	s0, s1, s0
	mv	s1, t4
	j	.LBB0_26
.LBB0_25:                               #   in Loop: Header=BB0_26 Depth=3
	addi	t6, t6, 1
	addiw	s1, s1, 128
.LBB0_26:                               #   Parent Loop BB0_2 Depth=1
                                        #     Parent Loop BB0_23 Depth=2
                                        # =>    This Inner Loop Header: Depth=3
	bge	t6, s0, .LBB0_22
# %bb.27:                               #   in Loop: Header=BB0_26 Depth=3
	slli	s2, s1, 2
	add	s3, a7, s2
	lw	s4, 0(s3)
	blez	s4, .LBB0_25
# %bb.28:                               #   in Loop: Header=BB0_26 Depth=3
	lw	s3, 0(s3)
	slli	s4, s3, 3
	add	s3, s3, s4
	fcvt.s.w	fa4, s3
	fdiv.s	fa4, fa4, fa5
	add	s2, s2, a5
	flw	fa3, 0(s2)
	fadd.s	fa4, fa3, fa4
	fsw	fa4, 0(s2)
	j	.LBB0_25
.LBB0_29:
	ld	s0, 568(sp)                     # 8-byte Folded Reload
	ld	s1, 560(sp)                     # 8-byte Folded Reload
	ld	s2, 552(sp)                     # 8-byte Folded Reload
	ld	s3, 544(sp)                     # 8-byte Folded Reload
	ld	s4, 536(sp)                     # 8-byte Folded Reload
	ld	s5, 528(sp)                     # 8-byte Folded Reload
	.cfi_restore s0
	.cfi_restore s1
	.cfi_restore s2
	.cfi_restore s3
	.cfi_restore s4
	.cfi_restore s5
	addi	sp, sp, 576
	.cfi_def_cfa_offset 0
	ret
.Lfunc_end0:
	.size	aux_fi_kernel, .Lfunc_end0-aux_fi_kernel
	.cfi_endproc
                                        # -- End function
	.globl	_mlir_ciface_aux_fi_kernel      # -- Begin function _mlir_ciface_aux_fi_kernel
	.p2align	1
	.type	_mlir_ciface_aux_fi_kernel,@function
_mlir_ciface_aux_fi_kernel:             # @_mlir_ciface_aux_fi_kernel
	.cfi_startproc
# %bb.0:
	addi	sp, sp, -64
	.cfi_def_cfa_offset 64
	sd	ra, 56(sp)                      # 8-byte Folded Spill
	sd	s0, 48(sp)                      # 8-byte Folded Spill
	sd	s1, 40(sp)                      # 8-byte Folded Spill
	.cfi_offset ra, -8
	.cfi_offset s0, -16
	.cfi_offset s1, -24
	ld	a4, 32(a0)
	ld	a5, 40(a0)
	ld	a6, 48(a0)
	ld	t4, 0(a0)
	ld	t5, 8(a0)
	ld	t3, 16(a0)
	ld	a3, 24(a0)
	ld	a7, 0(a1)
	ld	a0, 8(a1)
	ld	t6, 16(a1)
	ld	s0, 24(a1)
	ld	s1, 32(a1)
	sd	a2, 32(sp)
	sd	a0, 0(sp)
	sd	t6, 8(sp)
	mv	a0, t4
	mv	a1, t5
	mv	a2, t3
	sd	s0, 16(sp)
	sd	s1, 24(sp)
	call	aux_fi_kernel
	ld	ra, 56(sp)                      # 8-byte Folded Reload
	ld	s0, 48(sp)                      # 8-byte Folded Reload
	ld	s1, 40(sp)                      # 8-byte Folded Reload
	.cfi_restore ra
	.cfi_restore s0
	.cfi_restore s1
	addi	sp, sp, 64
	.cfi_def_cfa_offset 0
	ret
.Lfunc_end1:
	.size	_mlir_ciface_aux_fi_kernel, .Lfunc_end1-_mlir_ciface_aux_fi_kernel
	.cfi_endproc
                                        # -- End function
	.section	".note.GNU-stack","",@progbits
