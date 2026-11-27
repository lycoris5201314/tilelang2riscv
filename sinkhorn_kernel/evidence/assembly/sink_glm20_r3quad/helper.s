	.attribute	4, 16
	.attribute	5, "rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0_v1p0_zicsr2p0_zifencei2p0_zmmul1p0_zaamo1p0_zalrsc1p0_zca1p0_zcd1p0_zve32f1p0_zve32x1p0_zve64d1p0_zve64f1p0_zve64x1p0_zvl128b1p0_zvl32b1p0_zvl64b1p0_xxiangshanztt0p6"
	.file	"sink_glm20_r3quad.helper.c"
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function sink_rvv_r3_pair
.LCPI0_0:
	.word	0x358637bd                      # float 9.99999997E-7
	.section	.sink3,"ax",@progbits
	.globl	sink_rvv_r3_pair
	.p2align	6
	.type	sink_rvv_r3_pair,@function
sink_rvv_r3_pair:                       # @sink_rvv_r3_pair
# %bb.0:                                # %entry
	vsetivli	zero, 16, e32, m2, ta, ma
	vid.v	v14
	slli	a7, a1, 4
	li	a1, 64
	vxor.vi	v8, v14, 1
	vxor.vi	v10, v14, 2
	vxor.vi	v12, v14, 4
	vxor.vi	v14, v14, 8
.Lpcrel_hi0:
	auipc	a6, %pcrel_hi(.LCPI0_0)
	bgeu	a7, a1, .LBB0_2
# %bb.1:
	li	a1, 0
	j	.LBB0_4
.LBB0_2:                                # %for.body.preheader
	li	a4, 0
	flw	fa5, %pcrel_lo(.Lpcrel_hi0)(a6)
	mv	a3, a0
.LBB0_3:                                # %for.body
                                        # =>This Inner Loop Header: Depth=1
	vle32.v	v16, (a3)
	addi	a1, a3, 64
	addi	t0, a3, 128
	addi	a2, a3, 192
	vle32.v	v18, (a1)
	vle32.v	v20, (t0)
	vle32.v	v22, (a2)
	vrgather.vv	v24, v16, v8
	vfadd.vv	v24, v16, v24
	vrgather.vv	v26, v18, v8
	vrgather.vv	v28, v20, v8
	vrgather.vv	v30, v22, v8
	vrgather.vv	v6, v24, v10
	vfadd.vv	v26, v18, v26
	vfadd.vv	v28, v20, v28
	vfadd.vv	v30, v22, v30
	vfadd.vv	v24, v24, v6
	vrgather.vv	v6, v26, v10
	vfdiv.vv	v16, v16, v24
	vrgather.vv	v24, v28, v10
	vfadd.vv	v26, v26, v6
	vrgather.vv	v6, v30, v10
	vfadd.vv	v24, v28, v24
	vfadd.vv	v28, v30, v6
	vfdiv.vv	v18, v18, v26
	vfdiv.vv	v20, v20, v24
	vfdiv.vv	v24, v22, v28
	vfadd.vf	v22, v16, fa5
	vfadd.vf	v16, v18, fa5
	vfadd.vf	v18, v20, fa5
	vfadd.vf	v20, v24, fa5
	vrgather.vv	v24, v22, v12
	vfadd.vv	v24, v22, v24
	vrgather.vv	v26, v16, v12
	vrgather.vv	v28, v18, v12
	vrgather.vv	v30, v20, v12
	vrgather.vv	v6, v24, v14
	vfadd.vv	v26, v16, v26
	vfadd.vv	v28, v18, v28
	vfadd.vv	v30, v20, v30
	vfadd.vv	v24, v24, v6
	vrgather.vv	v6, v26, v14
	vfadd.vv	v26, v26, v6
	vrgather.vv	v6, v28, v14
	vfadd.vv	v28, v28, v6
	vrgather.vv	v6, v30, v14
	vfadd.vf	v24, v24, fa5
	vfadd.vv	v30, v30, v6
	vfdiv.vv	v22, v22, v24
	vfadd.vf	v24, v26, fa5
	vfadd.vf	v26, v28, fa5
	vfadd.vf	v28, v30, fa5
	vfdiv.vv	v16, v16, v24
	vfdiv.vv	v18, v18, v26
	vfdiv.vv	v20, v20, v28
	vrgather.vv	v24, v22, v8
	vfadd.vv	v24, v22, v24
	vrgather.vv	v26, v16, v8
	vrgather.vv	v28, v18, v8
	vrgather.vv	v30, v20, v8
	vrgather.vv	v6, v24, v10
	vfadd.vv	v26, v16, v26
	vfadd.vv	v28, v18, v28
	vfadd.vv	v30, v20, v30
	vfadd.vv	v24, v24, v6
	vrgather.vv	v6, v26, v10
	vfadd.vv	v26, v26, v6
	vrgather.vv	v6, v28, v10
	vfadd.vv	v28, v28, v6
	vrgather.vv	v6, v30, v10
	vfadd.vf	v24, v24, fa5
	vfadd.vv	v30, v30, v6
	vfdiv.vv	v22, v22, v24
	vfadd.vf	v24, v26, fa5
	vfadd.vf	v26, v28, fa5
	vfadd.vf	v28, v30, fa5
	vfdiv.vv	v16, v16, v24
	vfdiv.vv	v18, v18, v26
	vfdiv.vv	v20, v20, v28
	vrgather.vv	v24, v22, v12
	vfadd.vv	v24, v22, v24
	vrgather.vv	v26, v16, v12
	vrgather.vv	v28, v18, v12
	vrgather.vv	v30, v20, v12
	vrgather.vv	v6, v24, v14
	vfadd.vv	v26, v16, v26
	vfadd.vv	v28, v18, v28
	vfadd.vv	v30, v20, v30
	vfadd.vv	v24, v24, v6
	vrgather.vv	v6, v26, v14
	vfadd.vv	v26, v26, v6
	vrgather.vv	v6, v28, v14
	vfadd.vv	v28, v28, v6
	vrgather.vv	v6, v30, v14
	vfadd.vf	v24, v24, fa5
	vfadd.vv	v30, v30, v6
	vfdiv.vv	v22, v22, v24
	vfadd.vf	v24, v26, fa5
	vfadd.vf	v26, v28, fa5
	vfadd.vf	v28, v30, fa5
	vfdiv.vv	v16, v16, v24
	vfdiv.vv	v18, v18, v26
	vfdiv.vv	v20, v20, v28
	vrgather.vv	v24, v22, v8
	vfadd.vv	v24, v22, v24
	vrgather.vv	v26, v16, v8
	vrgather.vv	v28, v18, v8
	vrgather.vv	v30, v20, v8
	vrgather.vv	v6, v24, v10
	vfadd.vv	v26, v16, v26
	vfadd.vv	v28, v18, v28
	vfadd.vv	v30, v20, v30
	vfadd.vv	v24, v24, v6
	vrgather.vv	v6, v26, v10
	vfadd.vv	v26, v26, v6
	vrgather.vv	v6, v28, v10
	vfadd.vv	v28, v28, v6
	vrgather.vv	v6, v30, v10
	vfadd.vf	v24, v24, fa5
	vfadd.vv	v30, v30, v6
	vfdiv.vv	v22, v22, v24
	vfadd.vf	v24, v26, fa5
	vfadd.vf	v26, v28, fa5
	vfadd.vf	v28, v30, fa5
	vfdiv.vv	v24, v16, v24
	vfdiv.vv	v16, v18, v26
	vfdiv.vv	v18, v20, v28
	vrgather.vv	v20, v22, v12
	vfadd.vv	v20, v22, v20
	vrgather.vv	v26, v24, v12
	vrgather.vv	v28, v16, v12
	vrgather.vv	v30, v18, v12
	vrgather.vv	v6, v20, v14
	vfadd.vv	v26, v24, v26
	vfadd.vv	v28, v16, v28
	vfadd.vv	v30, v18, v30
	vfadd.vv	v20, v20, v6
	vrgather.vv	v6, v26, v14
	vfadd.vv	v26, v26, v6
	vrgather.vv	v6, v28, v14
	vfadd.vv	v28, v28, v6
	vrgather.vv	v6, v30, v14
	vfadd.vv	v30, v30, v6
	vfadd.vf	v20, v20, fa5
	vfdiv.vv	v20, v22, v20
	vfadd.vf	v22, v26, fa5
	vfdiv.vv	v22, v24, v22
	vfadd.vf	v24, v28, fa5
	vfadd.vf	v26, v30, fa5
	vfdiv.vv	v16, v16, v24
	vfdiv.vv	v18, v18, v26
	vse32.v	v20, (a3)
	vse32.v	v22, (a1)
	addi	a1, a4, 64
	addi	a5, a4, 128
	vse32.v	v16, (t0)
	vse32.v	v18, (a2)
	addi	a3, a3, 256
	mv	a4, a1
	bgeu	a7, a5, .LBB0_3
.LBB0_4:                                # %for.cond20.preheader
	addi	a2, a1, 32
	bgeu	a7, a2, .LBB0_6
# %bb.5:
	mv	a4, a1
	j	.LBB0_8
.LBB0_6:                                # %for.body23.preheader
	flw	fa5, %pcrel_lo(.Lpcrel_hi0)(a6)
	slli	a2, a1, 2
	add	a2, a2, a0
.LBB0_7:                                # %for.body23
                                        # =>This Inner Loop Header: Depth=1
	vle32.v	v16, (a2)
	addi	a3, a2, 64
	vle32.v	v18, (a3)
	vrgather.vv	v20, v16, v8
	vrgather.vv	v22, v18, v8
	vfadd.vv	v20, v16, v20
	vfadd.vv	v22, v18, v22
	vrgather.vv	v24, v20, v10
	vrgather.vv	v26, v22, v10
	vfadd.vv	v20, v20, v24
	vfadd.vv	v22, v22, v26
	vfdiv.vv	v16, v16, v20
	vfdiv.vv	v18, v18, v22
	vfadd.vf	v16, v16, fa5
	vfadd.vf	v18, v18, fa5
	vrgather.vv	v20, v16, v12
	vrgather.vv	v22, v18, v12
	vfadd.vv	v20, v16, v20
	vfadd.vv	v22, v18, v22
	vrgather.vv	v24, v20, v14
	vrgather.vv	v26, v22, v14
	vfadd.vv	v20, v20, v24
	vfadd.vv	v22, v22, v26
	vfadd.vf	v20, v20, fa5
	vfadd.vf	v22, v22, fa5
	vfdiv.vv	v16, v16, v20
	vfdiv.vv	v18, v18, v22
	vrgather.vv	v20, v16, v8
	vrgather.vv	v22, v18, v8
	vfadd.vv	v20, v16, v20
	vfadd.vv	v22, v18, v22
	vrgather.vv	v24, v20, v10
	vrgather.vv	v26, v22, v10
	vfadd.vv	v20, v20, v24
	vfadd.vv	v22, v22, v26
	vfadd.vf	v20, v20, fa5
	vfadd.vf	v22, v22, fa5
	vfdiv.vv	v16, v16, v20
	vfdiv.vv	v18, v18, v22
	vrgather.vv	v20, v16, v12
	vrgather.vv	v22, v18, v12
	vfadd.vv	v20, v16, v20
	vfadd.vv	v22, v18, v22
	vrgather.vv	v24, v20, v14
	vrgather.vv	v26, v22, v14
	vfadd.vv	v20, v20, v24
	vfadd.vv	v22, v22, v26
	vfadd.vf	v20, v20, fa5
	vfadd.vf	v22, v22, fa5
	vfdiv.vv	v16, v16, v20
	vfdiv.vv	v18, v18, v22
	vrgather.vv	v20, v16, v8
	vrgather.vv	v22, v18, v8
	vfadd.vv	v20, v16, v20
	vfadd.vv	v22, v18, v22
	vrgather.vv	v24, v20, v10
	vrgather.vv	v26, v22, v10
	vfadd.vv	v20, v20, v24
	vfadd.vv	v22, v22, v26
	vfadd.vf	v20, v20, fa5
	vfadd.vf	v22, v22, fa5
	vfdiv.vv	v16, v16, v20
	vfdiv.vv	v18, v18, v22
	vrgather.vv	v20, v16, v12
	vrgather.vv	v22, v18, v12
	vfadd.vv	v20, v16, v20
	vfadd.vv	v22, v18, v22
	vrgather.vv	v24, v20, v14
	vrgather.vv	v26, v22, v14
	vfadd.vv	v20, v20, v24
	vfadd.vv	v22, v22, v26
	vfadd.vf	v20, v20, fa5
	vfadd.vf	v22, v22, fa5
	vfdiv.vv	v16, v16, v20
	vfdiv.vv	v18, v18, v22
	addi	a4, a1, 32
	addi	a5, a1, 64
	vse32.v	v16, (a2)
	vse32.v	v18, (a3)
	addi	a2, a2, 128
	mv	a1, a4
	bgeu	a7, a5, .LBB0_7
.LBB0_8:                                # %for.end43
	bgeu	a4, a7, .LBB0_10
# %bb.9:                                # %if.then
	slli	a4, a4, 2
	add	a0, a0, a4
	li	a1, 3
	tail	sink_rvv_tail
.LBB0_10:                               # %if.end
	ret
.Lfunc_end0:
	.size	sink_rvv_r3_pair, .Lfunc_end0-sink_rvv_r3_pair
                                        # -- End function
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function sink_rvv_tail
.LCPI1_0:
	.word	0x358637bd                      # float 9.99999997E-7
	.text
	.p2align	6
	.type	sink_rvv_tail,@function
sink_rvv_tail:                          # @sink_rvv_tail
# %bb.0:                                # %entry
	vsetivli	zero, 16, e32, m2, ta, ma
	vle32.v	v12, (a0)
	vid.v	v14
	vxor.vi	v8, v14, 1
	vxor.vi	v10, v14, 2
	vrgather.vv	v16, v12, v8
	vfadd.vv	v16, v12, v16
	vrgather.vv	v18, v16, v10
	vfadd.vv	v16, v16, v18
	vfdiv.vv	v16, v12, v16
.Lpcrel_hi1:
	auipc	a2, %pcrel_hi(.LCPI1_0)
	flw	fa5, %pcrel_lo(.Lpcrel_hi1)(a2)
	vxor.vi	v12, v14, 4
	vxor.vi	v14, v14, 8
	vfadd.vf	v16, v16, fa5
	vrgather.vv	v18, v16, v12
	vfadd.vv	v18, v16, v18
	vrgather.vv	v20, v18, v14
	vfadd.vv	v18, v18, v20
	vfadd.vf	v18, v18, fa5
	vfdiv.vv	v16, v16, v18
	li	a2, 2
	blt	a1, a2, .LBB1_3
# %bb.1:                                # %for.body4.preheader
	addi	a1, a1, -1
.LBB1_2:                                # %for.body4
                                        # =>This Inner Loop Header: Depth=1
	vrgather.vv	v18, v16, v8
	vfadd.vv	v18, v16, v18
	vrgather.vv	v20, v18, v10
	vfadd.vv	v18, v18, v20
	vfadd.vf	v18, v18, fa5
	vfdiv.vv	v16, v16, v18
	vrgather.vv	v18, v16, v12
	vfadd.vv	v18, v16, v18
	vrgather.vv	v20, v18, v14
	vfadd.vv	v18, v18, v20
	vfadd.vf	v18, v18, fa5
	vfdiv.vv	v16, v16, v18
	addi	a1, a1, -1
	bnez	a1, .LBB1_2
.LBB1_3:                                # %for.cond.cleanup
	vse32.v	v16, (a0)
	ret
.Lfunc_end1:
	.size	sink_rvv_tail, .Lfunc_end1-sink_rvv_tail
                                        # -- End function
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function sink_rvv_soa8
.LCPI2_0:
	.word	0x358637bd                      # float 9.99999997E-7
	.section	.sink20,"ax",@progbits
	.globl	sink_rvv_soa8
	.p2align	6
	.type	sink_rvv_soa8,@function
sink_rvv_soa8:                          # @sink_rvv_soa8
# %bb.0:                                # %entry
	addi	sp, sp, -64
	sd	s0, 56(sp)                      # 8-byte Folded Spill
	sd	s1, 48(sp)                      # 8-byte Folded Spill
	sd	s2, 40(sp)                      # 8-byte Folded Spill
	sd	s3, 32(sp)                      # 8-byte Folded Spill
	sd	s4, 24(sp)                      # 8-byte Folded Spill
	sd	s5, 16(sp)                      # 8-byte Folded Spill
	sd	s6, 8(sp)                       # 8-byte Folded Spill
	li	a5, 0
	li	s0, 8
	bgeu	a1, s0, .LBB2_3
.LBB2_1:                                # %for.end127
	bgeu	a5, a1, .LBB2_8
# %bb.2:                                # %if.then
	slli	a3, a5, 6
	add	a0, a0, a3
	sub	a1, a1, a5
	ld	s0, 56(sp)                      # 8-byte Folded Reload
	ld	s1, 48(sp)                      # 8-byte Folded Reload
	ld	s2, 40(sp)                      # 8-byte Folded Reload
	ld	s3, 32(sp)                      # 8-byte Folded Reload
	ld	s4, 24(sp)                      # 8-byte Folded Reload
	ld	s5, 16(sp)                      # 8-byte Folded Reload
	ld	s6, 8(sp)                       # 8-byte Folded Reload
	addi	sp, sp, 64
	tail	sink_rvv_tail32
.LBB2_3:                                # %for.body.preheader
.Lpcrel_hi2:
	auipc	a3, %pcrel_hi(.LCPI2_0)
	flw	fa5, %pcrel_lo(.Lpcrel_hi2)(a3)
	li	a3, 64
	vsetivli	zero, 8, e32, m1, ta, ma
	j	.LBB2_5
.LBB2_4:                                # %for.cond.cleanup
                                        #   in Loop: Header=BB2_5 Depth=1
	vsse32.v	v20, (a4), a3
	vsse32.v	v21, (a6), a3
	vsse32.v	v22, (a7), a3
	vsse32.v	v23, (t0), a3
	vsse32.v	v16, (t1), a3
	vsse32.v	v17, (t2), a3
	vsse32.v	v18, (t3), a3
	vsse32.v	v19, (t4), a3
	vsse32.v	v11, (t5), a3
	vsse32.v	v13, (t6), a3
	vsse32.v	v14, (s2), a3
	vsse32.v	v15, (s3), a3
	vsse32.v	v8, (s4), a3
	vsse32.v	v9, (s5), a3
	vsse32.v	v12, (s1), a3
	addi	s0, a5, 8
	vsse32.v	v10, (s6), a3
	bltu	a1, s0, .LBB2_1
.LBB2_5:                                # %for.body
                                        # =>This Loop Header: Depth=1
                                        #     Child Loop BB2_6 Depth 2
	slli	a4, a5, 6
	add	a4, a4, a0
	vlse32.v	v8, (a4), a3
	addi	a6, a4, 4
	addi	a7, a4, 8
	addi	t0, a4, 12
	addi	t1, a4, 16
	addi	t2, a4, 20
	addi	t3, a4, 24
	addi	t4, a4, 28
	addi	t5, a4, 32
	addi	t6, a4, 36
	addi	s2, a4, 40
	addi	s3, a4, 44
	addi	s4, a4, 48
	addi	s5, a4, 52
	addi	s1, a4, 56
	addi	s6, a4, 60
	vlse32.v	v9, (a6), a3
	vlse32.v	v10, (a7), a3
	vlse32.v	v11, (t0), a3
	vlse32.v	v12, (t1), a3
	vlse32.v	v13, (t2), a3
	vlse32.v	v14, (t3), a3
	vlse32.v	v15, (t4), a3
	vlse32.v	v16, (t5), a3
	vlse32.v	v17, (t6), a3
	vlse32.v	v18, (s2), a3
	vlse32.v	v19, (s3), a3
	vlse32.v	v20, (s4), a3
	vlse32.v	v21, (s5), a3
	vlse32.v	v22, (s1), a3
	vlse32.v	v23, (s6), a3
	vfadd.vv	v24, v8, v9
	vfadd.vv	v25, v10, v11
	vfadd.vv	v26, v12, v13
	vfadd.vv	v27, v14, v15
	vfadd.vv	v28, v16, v17
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v18, v19
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v20, v21
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v22, v23
	vfadd.vv	v27, v27, v28
	vfdiv.vv	v8, v8, v24
	vfdiv.vv	v9, v9, v24
	vfdiv.vv	v10, v10, v24
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v12, v12, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v14, v14, v26
	vfdiv.vv	v15, v15, v26
	vfdiv.vv	v16, v16, v25
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v18, v18, v25
	vfdiv.vv	v19, v19, v25
	vfdiv.vv	v20, v20, v27
	vfdiv.vv	v21, v21, v27
	vfdiv.vv	v22, v22, v27
	vfdiv.vv	v23, v23, v27
	vfadd.vf	v8, v8, fa5
	vfadd.vf	v24, v9, fa5
	vfadd.vf	v25, v10, fa5
	vfadd.vf	v26, v11, fa5
	vfadd.vf	v9, v12, fa5
	vfadd.vf	v12, v13, fa5
	vfadd.vf	v27, v14, fa5
	vfadd.vf	v28, v15, fa5
	vfadd.vf	v10, v16, fa5
	vfadd.vf	v14, v17, fa5
	vfadd.vf	v17, v18, fa5
	vfadd.vf	v29, v19, fa5
	vfadd.vf	v13, v20, fa5
	vfadd.vf	v16, v21, fa5
	vfadd.vf	v18, v22, fa5
	vfadd.vf	v22, v23, fa5
	vfadd.vv	v11, v8, v9
	vfadd.vv	v15, v10, v13
	vfadd.vv	v19, v24, v12
	vfadd.vv	v20, v14, v16
	vfadd.vv	v21, v25, v27
	vfadd.vv	v11, v11, v15
	vfadd.vv	v15, v17, v18
	vfadd.vv	v19, v19, v20
	vfadd.vv	v20, v26, v28
	vfadd.vv	v21, v21, v15
	vfadd.vv	v15, v29, v22
	vfadd.vv	v20, v20, v15
	vfadd.vf	v15, v11, fa5
	vfdiv.vv	v11, v8, v15
	vfdiv.vv	v8, v9, v15
	vfdiv.vv	v9, v10, v15
	vfdiv.vv	v10, v13, v15
	vfadd.vf	v19, v19, fa5
	vfdiv.vv	v15, v24, v19
	vfdiv.vv	v13, v12, v19
	vfdiv.vv	v12, v14, v19
	vfdiv.vv	v14, v16, v19
	vfadd.vf	v19, v21, fa5
	vfadd.vf	v24, v20, fa5
	vfdiv.vv	v20, v25, v19
	vfdiv.vv	v16, v27, v19
	vfdiv.vv	v17, v17, v19
	vfdiv.vv	v18, v18, v19
	vfdiv.vv	v23, v26, v24
	vfdiv.vv	v19, v28, v24
	vfdiv.vv	v21, v29, v24
	vfdiv.vv	v22, v22, v24
	mv	a5, s0
	li	s0, 10
.LBB2_6:                                # %do.body61
                                        #   Parent Loop BB2_5 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vfadd.vv	v24, v11, v15
	vfadd.vv	v25, v20, v23
	vfadd.vv	v26, v8, v13
	vfadd.vv	v27, v16, v19
	vfadd.vv	v28, v9, v12
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v21
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v10, v14
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v18, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v15, v15, v24
	vfdiv.vv	v20, v20, v24
	vfdiv.vv	v23, v23, v24
	vfdiv.vv	v8, v8, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v9, v9, v25
	vfdiv.vv	v10, v10, v27
	vfdiv.vv	v12, v12, v25
	vfdiv.vv	v14, v14, v27
	vfdiv.vv	v16, v16, v26
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v18, v18, v27
	vfdiv.vv	v19, v19, v26
	vfdiv.vv	v21, v21, v25
	vfdiv.vv	v22, v22, v27
	vfadd.vv	v24, v11, v8
	vfadd.vv	v25, v9, v10
	vfadd.vv	v26, v15, v13
	vfadd.vv	v27, v12, v14
	vfadd.vv	v28, v20, v16
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v18
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v23, v19
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v21, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v8, v8, v24
	vfdiv.vv	v9, v9, v24
	vfdiv.vv	v10, v10, v24
	vfdiv.vv	v15, v15, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v20, v20, v25
	vfdiv.vv	v23, v23, v27
	vfdiv.vv	v16, v16, v25
	vfdiv.vv	v19, v19, v27
	vfdiv.vv	v12, v12, v26
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v21, v21, v27
	vfdiv.vv	v14, v14, v26
	vfdiv.vv	v18, v18, v25
	vfdiv.vv	v22, v22, v27
	vfadd.vv	v24, v11, v15
	vfadd.vv	v25, v20, v23
	vfadd.vv	v26, v8, v13
	vfadd.vv	v27, v16, v19
	vfadd.vv	v28, v9, v12
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v21
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v10, v14
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v18, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v15, v15, v24
	vfdiv.vv	v20, v20, v24
	vfdiv.vv	v23, v23, v24
	vfdiv.vv	v8, v8, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v9, v9, v25
	vfdiv.vv	v10, v10, v27
	vfdiv.vv	v12, v12, v25
	vfdiv.vv	v14, v14, v27
	vfdiv.vv	v16, v16, v26
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v18, v18, v27
	vfdiv.vv	v19, v19, v26
	vfdiv.vv	v21, v21, v25
	vfdiv.vv	v22, v22, v27
	vfadd.vv	v24, v11, v8
	vfadd.vv	v25, v9, v10
	vfadd.vv	v26, v15, v13
	vfadd.vv	v27, v12, v14
	vfadd.vv	v28, v20, v16
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v18
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v23, v19
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v21, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v8, v8, v24
	vfdiv.vv	v9, v9, v24
	vfdiv.vv	v10, v10, v24
	vfdiv.vv	v15, v15, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v20, v20, v25
	vfdiv.vv	v23, v23, v27
	vfdiv.vv	v16, v16, v25
	vfdiv.vv	v19, v19, v27
	vfdiv.vv	v12, v12, v26
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v21, v21, v27
	vfdiv.vv	v14, v14, v26
	vfdiv.vv	v18, v18, v25
	vfdiv.vv	v22, v22, v27
	vfadd.vv	v24, v11, v15
	vfadd.vv	v25, v20, v23
	vfadd.vv	v26, v8, v13
	vfadd.vv	v27, v16, v19
	vfadd.vv	v28, v9, v12
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v21
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v10, v14
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v18, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v15, v15, v24
	vfdiv.vv	v20, v20, v24
	vfdiv.vv	v23, v23, v24
	vfdiv.vv	v8, v8, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v9, v9, v25
	vfdiv.vv	v10, v10, v27
	vfdiv.vv	v12, v12, v25
	vfdiv.vv	v14, v14, v27
	vfdiv.vv	v16, v16, v26
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v18, v18, v27
	vfdiv.vv	v19, v19, v26
	vfdiv.vv	v21, v21, v25
	vfdiv.vv	v22, v22, v27
	vfadd.vv	v24, v11, v8
	vfadd.vv	v25, v9, v10
	vfadd.vv	v26, v15, v13
	vfadd.vv	v27, v12, v14
	vfadd.vv	v28, v20, v16
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v18
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v23, v19
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v21, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v8, v8, v24
	vfdiv.vv	v9, v9, v24
	vfdiv.vv	v10, v10, v24
	vfdiv.vv	v15, v15, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v20, v20, v25
	vfdiv.vv	v23, v23, v27
	vfdiv.vv	v16, v16, v25
	vfdiv.vv	v19, v19, v27
	vfdiv.vv	v12, v12, v26
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v21, v21, v27
	vfdiv.vv	v14, v14, v26
	vfdiv.vv	v18, v18, v25
	vfdiv.vv	v22, v22, v27
	vfadd.vv	v24, v11, v15
	vfadd.vv	v25, v20, v23
	vfadd.vv	v26, v8, v13
	vfadd.vv	v27, v16, v19
	vfadd.vv	v28, v9, v12
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v21
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v10, v14
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v18, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v15, v15, v24
	vfdiv.vv	v20, v20, v24
	vfdiv.vv	v23, v23, v24
	vfdiv.vv	v8, v8, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v9, v9, v25
	vfdiv.vv	v10, v10, v27
	vfdiv.vv	v12, v12, v25
	vfdiv.vv	v14, v14, v27
	vfdiv.vv	v16, v16, v26
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v18, v18, v27
	vfdiv.vv	v19, v19, v26
	vfdiv.vv	v21, v21, v25
	vfdiv.vv	v22, v22, v27
	vfadd.vv	v24, v11, v8
	vfadd.vv	v25, v9, v10
	vfadd.vv	v26, v15, v13
	vfadd.vv	v27, v12, v14
	vfadd.vv	v28, v20, v16
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v18
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v23, v19
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v21, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v8, v8, v24
	vfdiv.vv	v9, v9, v24
	vfdiv.vv	v10, v10, v24
	vfdiv.vv	v15, v15, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v20, v20, v25
	vfdiv.vv	v23, v23, v27
	vfdiv.vv	v16, v16, v25
	vfdiv.vv	v19, v19, v27
	vfdiv.vv	v12, v12, v26
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v21, v21, v27
	vfdiv.vv	v14, v14, v26
	vfdiv.vv	v18, v18, v25
	vfdiv.vv	v22, v22, v27
	vfadd.vv	v24, v11, v15
	vfadd.vv	v25, v20, v23
	vfadd.vv	v26, v8, v13
	vfadd.vv	v27, v16, v19
	vfadd.vv	v28, v9, v12
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v21
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v10, v14
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v18, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v15, v15, v24
	vfdiv.vv	v20, v20, v24
	vfdiv.vv	v23, v23, v24
	vfdiv.vv	v8, v8, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v9, v9, v25
	vfdiv.vv	v10, v10, v27
	vfdiv.vv	v12, v12, v25
	vfdiv.vv	v14, v14, v27
	vfdiv.vv	v16, v16, v26
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v18, v18, v27
	vfdiv.vv	v19, v19, v26
	vfdiv.vv	v21, v21, v25
	vfdiv.vv	v22, v22, v27
	vfadd.vv	v24, v11, v8
	vfadd.vv	v25, v9, v10
	vfadd.vv	v26, v15, v13
	vfadd.vv	v27, v12, v14
	vfadd.vv	v28, v20, v16
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v18
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v23, v19
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v21, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v8, v8, v24
	vfdiv.vv	v9, v9, v24
	vfdiv.vv	v10, v10, v24
	vfdiv.vv	v15, v15, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v20, v20, v25
	vfdiv.vv	v23, v23, v27
	vfdiv.vv	v16, v16, v25
	vfdiv.vv	v19, v19, v27
	vfdiv.vv	v12, v12, v26
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v21, v21, v27
	vfdiv.vv	v14, v14, v26
	vfdiv.vv	v18, v18, v25
	vfdiv.vv	v22, v22, v27
	vfadd.vv	v24, v11, v15
	vfadd.vv	v25, v20, v23
	vfadd.vv	v26, v8, v13
	vfadd.vv	v27, v16, v19
	vfadd.vv	v28, v9, v12
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v21
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v10, v14
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v18, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v15, v15, v24
	vfdiv.vv	v20, v20, v24
	vfdiv.vv	v23, v23, v24
	vfdiv.vv	v8, v8, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v9, v9, v25
	vfdiv.vv	v10, v10, v27
	vfdiv.vv	v12, v12, v25
	vfdiv.vv	v14, v14, v27
	vfdiv.vv	v16, v16, v26
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v18, v18, v27
	vfdiv.vv	v19, v19, v26
	vfdiv.vv	v21, v21, v25
	vfdiv.vv	v22, v22, v27
	vfadd.vv	v24, v11, v8
	vfadd.vv	v25, v9, v10
	vfadd.vv	v26, v15, v13
	vfadd.vv	v27, v12, v14
	vfadd.vv	v28, v20, v16
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v18
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v23, v19
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v21, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v8, v8, v24
	vfdiv.vv	v9, v9, v24
	vfdiv.vv	v10, v10, v24
	vfdiv.vv	v15, v15, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v20, v20, v25
	vfdiv.vv	v23, v23, v27
	vfdiv.vv	v16, v16, v25
	vfdiv.vv	v19, v19, v27
	vfdiv.vv	v12, v12, v26
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v21, v21, v27
	vfdiv.vv	v14, v14, v26
	vfdiv.vv	v18, v18, v25
	vfdiv.vv	v22, v22, v27
	vfadd.vv	v24, v11, v15
	vfadd.vv	v25, v20, v23
	vfadd.vv	v26, v8, v13
	vfadd.vv	v27, v16, v19
	vfadd.vv	v28, v9, v12
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v21
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v10, v14
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v18, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v15, v15, v24
	vfdiv.vv	v20, v20, v24
	vfdiv.vv	v23, v23, v24
	vfdiv.vv	v8, v8, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v9, v9, v25
	vfdiv.vv	v10, v10, v27
	vfdiv.vv	v12, v12, v25
	vfdiv.vv	v14, v14, v27
	vfdiv.vv	v16, v16, v26
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v18, v18, v27
	vfdiv.vv	v19, v19, v26
	vfdiv.vv	v21, v21, v25
	vfdiv.vv	v22, v22, v27
	vfadd.vv	v24, v11, v8
	vfadd.vv	v25, v9, v10
	vfadd.vv	v26, v15, v13
	vfadd.vv	v27, v12, v14
	vfadd.vv	v28, v20, v16
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v18
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v23, v19
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v21, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v8, v8, v24
	vfdiv.vv	v9, v9, v24
	vfdiv.vv	v10, v10, v24
	vfdiv.vv	v15, v15, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v20, v20, v25
	vfdiv.vv	v23, v23, v27
	vfdiv.vv	v16, v16, v25
	vfdiv.vv	v19, v19, v27
	vfdiv.vv	v12, v12, v26
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v21, v21, v27
	vfdiv.vv	v14, v14, v26
	vfdiv.vv	v18, v18, v25
	vfdiv.vv	v22, v22, v27
	vfadd.vv	v24, v11, v15
	vfadd.vv	v25, v20, v23
	vfadd.vv	v26, v8, v13
	vfadd.vv	v27, v16, v19
	vfadd.vv	v28, v9, v12
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v21
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v10, v14
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v18, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v15, v15, v24
	vfdiv.vv	v20, v20, v24
	vfdiv.vv	v23, v23, v24
	vfdiv.vv	v8, v8, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v9, v9, v25
	vfdiv.vv	v10, v10, v27
	vfdiv.vv	v12, v12, v25
	vfdiv.vv	v14, v14, v27
	vfdiv.vv	v16, v16, v26
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v18, v18, v27
	vfdiv.vv	v19, v19, v26
	vfdiv.vv	v21, v21, v25
	vfdiv.vv	v22, v22, v27
	vfadd.vv	v24, v11, v8
	vfadd.vv	v25, v9, v10
	vfadd.vv	v26, v15, v13
	vfadd.vv	v27, v12, v14
	vfadd.vv	v28, v20, v16
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v18
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v23, v19
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v21, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v8, v8, v24
	vfdiv.vv	v9, v9, v24
	vfdiv.vv	v10, v10, v24
	vfdiv.vv	v15, v15, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v20, v20, v25
	vfdiv.vv	v23, v23, v27
	vfdiv.vv	v16, v16, v25
	vfdiv.vv	v19, v19, v27
	vfdiv.vv	v12, v12, v26
	vfdiv.vv	v17, v17, v25
	vfdiv.vv	v21, v21, v27
	vfdiv.vv	v14, v14, v26
	vfdiv.vv	v18, v18, v25
	vfdiv.vv	v22, v22, v27
	vfadd.vv	v24, v11, v15
	vfadd.vv	v25, v20, v23
	vfadd.vv	v26, v8, v13
	vfadd.vv	v27, v16, v19
	vfadd.vv	v28, v9, v12
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v17, v21
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v10, v14
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v18, v22
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v11, v11, v24
	vfdiv.vv	v15, v15, v24
	vfdiv.vv	v28, v20, v24
	vfdiv.vv	v23, v23, v24
	vfdiv.vv	v8, v8, v26
	vfdiv.vv	v13, v13, v26
	vfdiv.vv	v9, v9, v25
	vfdiv.vv	v10, v10, v27
	vfdiv.vv	v12, v12, v25
	vfdiv.vv	v14, v14, v27
	vfdiv.vv	v24, v16, v26
	vfdiv.vv	v29, v17, v25
	vfdiv.vv	v30, v18, v27
	vfdiv.vv	v19, v19, v26
	vfdiv.vv	v25, v21, v25
	vfdiv.vv	v26, v22, v27
	vfadd.vv	v16, v11, v8
	vfadd.vv	v17, v9, v10
	vfadd.vv	v18, v15, v13
	vfadd.vv	v20, v12, v14
	vfadd.vv	v21, v28, v24
	vfadd.vv	v16, v16, v17
	vfadd.vv	v17, v29, v30
	vfadd.vv	v18, v18, v20
	vfadd.vv	v20, v23, v19
	vfadd.vv	v22, v21, v17
	vfadd.vv	v17, v25, v26
	vfadd.vv	v27, v20, v17
	vfadd.vf	v17, v16, fa5
	vfdiv.vv	v20, v11, v17
	vfdiv.vv	v16, v8, v17
	vfdiv.vv	v11, v9, v17
	vfdiv.vv	v8, v10, v17
	vfadd.vf	v9, v18, fa5
	vfdiv.vv	v21, v15, v9
	vfdiv.vv	v17, v13, v9
	vfdiv.vv	v13, v12, v9
	vfdiv.vv	v9, v14, v9
	vfadd.vf	v10, v22, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v22, v28, v10
	vfdiv.vv	v18, v24, v10
	vfdiv.vv	v14, v29, v10
	vfdiv.vv	v12, v30, v10
	vfdiv.vv	v23, v23, v27
	vfdiv.vv	v19, v19, v27
	vfdiv.vv	v15, v25, v27
	vfdiv.vv	v10, v26, v27
	beqz	s0, .LBB2_4
# %bb.7:                                # %do.body61.9
                                        #   in Loop: Header=BB2_6 Depth=2
	vfadd.vv	v24, v20, v21
	vfadd.vv	v25, v22, v23
	vfadd.vv	v26, v16, v17
	vfadd.vv	v27, v18, v19
	vfadd.vv	v28, v11, v13
	vfadd.vv	v24, v24, v25
	vfadd.vv	v25, v14, v15
	vfadd.vv	v26, v26, v27
	vfadd.vv	v27, v8, v9
	vfadd.vv	v25, v28, v25
	vfadd.vv	v28, v12, v10
	vfadd.vv	v27, v27, v28
	vfadd.vf	v24, v24, fa5
	vfadd.vf	v26, v26, fa5
	vfadd.vf	v25, v25, fa5
	vfadd.vf	v27, v27, fa5
	vfdiv.vv	v20, v20, v24
	vfdiv.vv	v21, v21, v24
	vfdiv.vv	v22, v22, v24
	vfdiv.vv	v23, v23, v24
	vfdiv.vv	v16, v16, v26
	vfdiv.vv	v17, v17, v26
	vfdiv.vv	v24, v11, v25
	vfdiv.vv	v28, v8, v27
	vfdiv.vv	v29, v13, v25
	vfdiv.vv	v30, v9, v27
	vfdiv.vv	v18, v18, v26
	vfdiv.vv	v31, v14, v25
	vfdiv.vv	v7, v12, v27
	vfdiv.vv	v19, v19, v26
	vfdiv.vv	v25, v15, v25
	vfdiv.vv	v26, v10, v27
	vfadd.vv	v8, v20, v16
	vfadd.vv	v9, v24, v28
	vfadd.vv	v10, v21, v17
	vfadd.vv	v11, v29, v30
	vfadd.vv	v12, v22, v18
	vfadd.vv	v8, v8, v9
	vfadd.vv	v9, v31, v7
	vfadd.vv	v13, v10, v11
	vfadd.vv	v10, v23, v19
	vfadd.vv	v27, v12, v9
	vfadd.vv	v9, v25, v26
	vfadd.vv	v6, v10, v9
	vfadd.vf	v10, v8, fa5
	vfdiv.vv	v11, v20, v10
	vfdiv.vv	v8, v16, v10
	vfdiv.vv	v9, v24, v10
	vfdiv.vv	v10, v28, v10
	vfadd.vf	v14, v13, fa5
	vfdiv.vv	v15, v21, v14
	vfdiv.vv	v13, v17, v14
	vfdiv.vv	v12, v29, v14
	vfdiv.vv	v14, v30, v14
	vfadd.vf	v21, v27, fa5
	vfadd.vf	v24, v6, fa5
	vfdiv.vv	v20, v22, v21
	vfdiv.vv	v16, v18, v21
	vfdiv.vv	v17, v31, v21
	vfdiv.vv	v18, v7, v21
	vfdiv.vv	v23, v23, v24
	vfdiv.vv	v19, v19, v24
	vfdiv.vv	v21, v25, v24
	vfdiv.vv	v22, v26, v24
	addi	s0, s0, -10
	j	.LBB2_6
.LBB2_8:                                # %if.end
	ld	s0, 56(sp)                      # 8-byte Folded Reload
	ld	s1, 48(sp)                      # 8-byte Folded Reload
	ld	s2, 40(sp)                      # 8-byte Folded Reload
	ld	s3, 32(sp)                      # 8-byte Folded Reload
	ld	s4, 24(sp)                      # 8-byte Folded Reload
	ld	s5, 16(sp)                      # 8-byte Folded Reload
	ld	s6, 8(sp)                       # 8-byte Folded Reload
	addi	sp, sp, 64
	ret
.Lfunc_end2:
	.size	sink_rvv_soa8, .Lfunc_end2-sink_rvv_soa8
                                        # -- End function
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function sink_rvv_tail32
.LCPI3_0:
	.word	0x358637bd                      # float 9.99999997E-7
	.text
	.p2align	6
	.type	sink_rvv_tail32,@function
sink_rvv_tail32:                        # @sink_rvv_tail32
# %bb.0:                                # %entry
	slli	a7, a1, 4
	li	a3, 0
	li	a5, 32
	bgeu	a7, a5, .LBB3_3
.LBB3_1:                                # %for.end11
	bgeu	a3, a7, .LBB3_7
# %bb.2:                                # %if.then
	slli	a3, a3, 2
	add	a0, a0, a3
	mv	a1, a2
	tail	sink_rvv_tail
.LBB3_3:                                # %for.body.lr.ph
	vsetivli	zero, 16, e32, m2, ta, ma
	vid.v	v14
.Lpcrel_hi3:
	auipc	a1, %pcrel_hi(.LCPI3_0)
	vxor.vi	v8, v14, 1
	vxor.vi	v10, v14, 2
	vxor.vi	v12, v14, 4
	flw	fa5, %pcrel_lo(.Lpcrel_hi3)(a1)
	vxor.vi	v14, v14, 8
	addi	t0, a2, -1
	li	a6, 2
	j	.LBB3_5
.LBB3_4:                                # %for.cond.cleanup
                                        #   in Loop: Header=BB3_5 Depth=1
	vse32.v	v18, (a1)
	addi	a5, a3, 32
	vse32.v	v16, (a4)
	bltu	a7, a5, .LBB3_1
.LBB3_5:                                # %for.body
                                        # =>This Loop Header: Depth=1
                                        #     Child Loop BB3_6 Depth 2
	slli	a1, a3, 2
	add	a1, a1, a0
	vle32.v	v16, (a1)
	addi	a4, a1, 64
	vle32.v	v18, (a4)
	vrgather.vv	v20, v16, v8
	vrgather.vv	v22, v18, v8
	vfadd.vv	v20, v16, v20
	vfadd.vv	v22, v18, v22
	vrgather.vv	v24, v20, v10
	vrgather.vv	v26, v22, v10
	vfadd.vv	v20, v20, v24
	vfadd.vv	v22, v22, v26
	vfdiv.vv	v16, v16, v20
	vfdiv.vv	v18, v18, v22
	vfadd.vf	v16, v16, fa5
	vfadd.vf	v20, v18, fa5
	vrgather.vv	v18, v16, v12
	vrgather.vv	v22, v20, v12
	vfadd.vv	v18, v16, v18
	vfadd.vv	v22, v20, v22
	vrgather.vv	v24, v18, v14
	vrgather.vv	v26, v22, v14
	vfadd.vv	v18, v18, v24
	vfadd.vv	v22, v22, v26
	vfadd.vf	v18, v18, fa5
	vfadd.vf	v22, v22, fa5
	vfdiv.vv	v18, v16, v18
	vfdiv.vv	v16, v20, v22
	mv	a3, a5
	mv	a5, t0
	blt	a2, a6, .LBB3_4
.LBB3_6:                                # %for.body5
                                        #   Parent Loop BB3_5 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vrgather.vv	v20, v18, v8
	vrgather.vv	v22, v16, v8
	vfadd.vv	v20, v18, v20
	vfadd.vv	v22, v16, v22
	vrgather.vv	v24, v20, v10
	vrgather.vv	v26, v22, v10
	vfadd.vv	v20, v20, v24
	vfadd.vv	v22, v22, v26
	vfadd.vf	v20, v20, fa5
	vfadd.vf	v22, v22, fa5
	vfdiv.vv	v18, v18, v20
	vfdiv.vv	v16, v16, v22
	vrgather.vv	v20, v18, v12
	vrgather.vv	v22, v16, v12
	vfadd.vv	v20, v18, v20
	vfadd.vv	v22, v16, v22
	vrgather.vv	v24, v20, v14
	vrgather.vv	v26, v22, v14
	vfadd.vv	v20, v20, v24
	vfadd.vv	v22, v22, v26
	vfadd.vf	v20, v20, fa5
	vfadd.vf	v22, v22, fa5
	vfdiv.vv	v18, v18, v20
	vfdiv.vv	v16, v16, v22
	addi	a5, a5, -1
	bnez	a5, .LBB3_6
	j	.LBB3_4
.LBB3_7:                                # %if.end
	ret
.Lfunc_end3:
	.size	sink_rvv_tail32, .Lfunc_end3-sink_rvv_tail32
                                        # -- End function
	.globl	sink_rvv_finish                 # -- Begin function sink_rvv_finish
	.p2align	6
	.type	sink_rvv_finish,@function
sink_rvv_finish:                        # @sink_rvv_finish
# %bb.0:                                # %entry
	li	a3, 8
	bltu	a1, a3, .LBB4_3
# %bb.1:                                # %entry
	li	a3, 20
	bne	a2, a3, .LBB4_3
# %bb.2:                                # %if.then
	li	a2, 20
	tail	sink_rvv_soa8
.LBB4_3:                                # %if.else
	li	a3, 2
	bltu	a1, a3, .LBB4_6
# %bb.4:                                # %if.else
	li	a3, 3
	bne	a2, a3, .LBB4_6
# %bb.5:                                # %if.then5
	tail	sink_rvv_r3_pair
.LBB4_6:                                # %if.else6
	tail	sink_rvv_tail32
.Lfunc_end4:
	.size	sink_rvv_finish, .Lfunc_end4-sink_rvv_finish
                                        # -- End function
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function sink_rvv_prepare
.LCPI5_0:
	.word	0x3fb8aa3b                      # float 1.44269502
	.text
	.globl	sink_rvv_prepare
	.p2align	6
	.type	sink_rvv_prepare,@function
sink_rvv_prepare:                       # @sink_rvv_prepare
# %bb.0:                                # %entry
	vsetivli	zero, 16, e32, m2, ta, ma
	vid.v	v10
	slli	a7, a2, 4
	li	a2, 64
	vxor.vi	v8, v10, 1
	vxor.vi	v10, v10, 2
.Lpcrel_hi4:
	auipc	a6, %pcrel_hi(.LCPI5_0)
	bgeu	a7, a2, .LBB5_2
# %bb.1:
	li	a5, 0
	j	.LBB5_4
.LBB5_2:                                # %for.body.preheader
	li	a3, 0
	flw	fa5, %pcrel_lo(.Lpcrel_hi4)(a6)
	li	t0, 0
.LBB5_3:                                # %for.body
                                        # =>This Inner Loop Header: Depth=1
	add	a2, a0, a3
	addi	a5, a2, 64
	vle32.v	v14, (a5)
	addi	a5, a2, 128
	vle32.v	v12, (a5)
	add	a4, a1, a3
	vle32.v	v18, (a2)
	addi	a2, a2, 192
	vle32.v	v16, (a2)
	addi	a2, a4, 64
	vrgather.vv	v20, v18, v8
	vfmax.vv	v20, v18, v20
	vrgather.vv	v22, v20, v10
	vfmax.vv	v20, v20, v22
	vrgather.vv	v22, v14, v8
	vfmax.vv	v22, v14, v22
	vfsub.vv	v18, v18, v20
	vrgather.vv	v20, v22, v10
	vfmax.vv	v20, v22, v20
	vfmul.vf	v18, v18, fa5
	vfsub.vv	v14, v14, v20
	vfmul.vf	v14, v14, fa5
	vse32.v	v18, (a4)
	vse32.v	v14, (a2)
	addi	a2, a4, 128
	vrgather.vv	v14, v12, v8
	vfmax.vv	v14, v12, v14
	vrgather.vv	v18, v14, v10
	vfmax.vv	v14, v14, v18
	vfsub.vv	v12, v12, v14
	vfmul.vf	v12, v12, fa5
	vse32.v	v12, (a2)
	addi	a5, t0, 64
	addi	a2, t0, 128
	addi	a4, a4, 192
	vrgather.vv	v12, v16, v8
	vfmax.vv	v12, v16, v12
	vrgather.vv	v14, v12, v10
	vfmax.vv	v12, v12, v14
	vfsub.vv	v12, v16, v12
	vfmul.vf	v12, v12, fa5
	vse32.v	v12, (a4)
	addi	a3, a3, 256
	mv	t0, a5
	bgeu	a7, a2, .LBB5_3
.LBB5_4:                                # %for.cond18.preheader
	addi	a2, a5, 32
	bgeu	a7, a2, .LBB5_6
# %bb.5:
	mv	a2, a5
	j	.LBB5_8
.LBB5_6:                                # %for.body21.preheader
	flw	fa5, %pcrel_lo(.Lpcrel_hi4)(a6)
	slli	a4, a5, 2
	add	a3, a0, a4
	add	a4, a4, a1
.LBB5_7:                                # %for.body21
                                        # =>This Inner Loop Header: Depth=1
	vle32.v	v12, (a3)
	addi	a2, a3, 64
	addi	a6, a4, 64
	vle32.v	v14, (a2)
	addi	a2, a5, 32
	addi	a3, a3, 128
	addi	t0, a5, 64
	vrgather.vv	v16, v12, v8
	vfmax.vv	v16, v12, v16
	vrgather.vv	v18, v16, v10
	vfmax.vv	v16, v16, v18
	vrgather.vv	v18, v14, v8
	vfmax.vv	v18, v14, v18
	vfsub.vv	v12, v12, v16
	vrgather.vv	v16, v18, v10
	vfmax.vv	v16, v18, v16
	vfmul.vf	v12, v12, fa5
	vfsub.vv	v14, v14, v16
	vfmul.vf	v14, v14, fa5
	vse32.v	v12, (a4)
	vse32.v	v14, (a6)
	addi	a4, a4, 128
	mv	a5, a2
	bgeu	a7, t0, .LBB5_7
.LBB5_8:                                # %for.end34
	bgeu	a2, a7, .LBB5_10
# %bb.9:                                # %if.then
	slli	a2, a2, 2
	add	a0, a0, a2
	add	a1, a1, a2
	tail	prepare_tail16
.LBB5_10:                               # %if.end
	ret
.Lfunc_end5:
	.size	sink_rvv_prepare, .Lfunc_end5-sink_rvv_prepare
                                        # -- End function
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function prepare_tail16
.LCPI6_0:
	.word	0x3fb8aa3b                      # float 1.44269502
	.text
	.p2align	6
	.type	prepare_tail16,@function
prepare_tail16:                         # @prepare_tail16
# %bb.0:                                # %entry
	vsetivli	zero, 16, e32, m2, ta, ma
	vid.v	v8
	vle32.v	v10, (a0)
.Lpcrel_hi5:
	auipc	a0, %pcrel_hi(.LCPI6_0)
	vxor.vi	v12, v8, 1
	vxor.vi	v8, v8, 2
	vrgather.vv	v14, v10, v12
	vfmax.vv	v12, v10, v14
	flw	fa5, %pcrel_lo(.Lpcrel_hi5)(a0)
	vrgather.vv	v14, v12, v8
	vfmax.vv	v8, v12, v14
	vfsub.vv	v8, v10, v8
	vfmul.vf	v8, v8, fa5
	vse32.v	v8, (a1)
	ret
.Lfunc_end6:
	.size	prepare_tail16, .Lfunc_end6-prepare_tail16
                                        # -- End function
	.ident	"clang version 21.0.0git"
	.section	".note.GNU-stack","",@progbits
	.addrsig
