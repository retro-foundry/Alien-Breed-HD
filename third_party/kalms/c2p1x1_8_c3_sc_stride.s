; Adapted from Mikael Kalms' public-domain c2p1x1_8_c3_sc_gen (26 Nov 1998).
; Upstream: normal/c2p1x1_8_c3_sc_gen.s in Kalmalyzer/kalms-c2p
; Revision: d8ecf79a3325615305dd800ae7704b518e0d9dda
; The three bit-transpose stages are Kalms'. The port supplies the length and
; plane stride per call so gameplay and briefing pages can share this code.
;
; Each 32-pen group is ordered 0,8,16,24,1,9,17,25,...,7,15,23,31.
; GCC stack arguments: chunky, plane zero, pixel count, byte stride per plane.
; The caller supplies a nonempty whole number of groups.
        section code,code
        xdef    _amiga_kalms_c2p
_amiga_kalms_c2p:
        movem.l d2-d7/a2-a6,-(sp)
        move.l  48(sp),a0
        move.l  52(sp),a1
        move.l  56(sp),d0
        move.l  60(sp),d1
        lea     (a1,d1.l),a1           ; plane 1
        lea     (a1,d1.l*4),a2         ; plane 5
        move.l  d1,a3
        neg.l   d1
        move.l  d1,a4
        add.l   a0,d0
        move.l  d0,-(sp)

; Exchange four-bit fields between corresponding columns of the first group.
	move.l	(a0)+,d0
	move.l	(a0)+,d1
	move.l	(a0)+,d2
	move.l	(a0)+,d3
	move.l	(a0)+,d4
	move.l	(a0)+,d5

	move.l	#$0f0f0f0f,d6

	move.l	d4,d7
	lsr.l	#4,d7
	eor.l	d0,d7
	and.l	d6,d7
	eor.l	d7,d0
	lsl.l	#4,d7
	eor.l	d7,d4
	move.l	d5,d7
	lsr.l	#4,d7
	eor.l	d1,d7
	and.l	d6,d7
	eor.l	d7,d1
	lsl.l	#4,d7
	eor.l	d7,d5

	move.l	a6,d7
	move.l	d4,a5
	move.l	d5,a6

	move.l	(a0)+,d4
	move.l	(a0)+,d5

	move.l	d4,d7
	lsr.l	#4,d7
	eor.l	d2,d7
	and.l	d6,d7
	eor.l	d7,d2
	lsl.l	#4,d7
	eor.l	d7,d4
	move.l	d5,d7
	lsr.l	#4,d7
	eor.l	d3,d7
	and.l	d6,d7
	eor.l	d7,d3
	lsl.l	#4,d7
	eor.l	d7,d5

	bra.s	.finish_group
; Interleave pending plane stores with the next group's nibble exchange.
.next_group
	move.l	(a0)+,d0
	move.l	(a0)+,d1
	move.l	(a0)+,d2
	move.l	(a0)+,d3
	move.l	(a0)+,d4
	move.l	(a0)+,d5
	move.l	d7,(a1,a4.l)

	move.l	#$0f0f0f0f,d6

	move.l	d4,d7
	lsr.l	#4,d7
	eor.l	d0,d7
	and.l	d6,d7
	eor.l	d7,d0
	lsl.l	#4,d7
	eor.l	d7,d4
	move.l	a5,(a1,a3.l)
	move.l	d5,d7
	lsr.l	#4,d7
	eor.l	d1,d7
	and.l	d6,d7
	eor.l	d7,d1
	lsl.l	#4,d7
	eor.l	d7,d5

	move.l	a6,d7
	move.l	d4,a5
	move.l	d5,a6

	move.l	(a0)+,d4
	move.l	(a0)+,d5
	move.l	d7,(a1)+

	move.l	d4,d7
	lsr.l	#4,d7
	eor.l	d2,d7
	and.l	d6,d7
	eor.l	d7,d2
	lsl.l	#4,d7
	eor.l	d7,d4
	move.l	d5,d7
	lsr.l	#4,d7
	eor.l	d3,d7
	and.l	d6,d7
	eor.l	d7,d3
	lsl.l	#4,d7
	eor.l	d7,d5

.finish_group
; Exchange two-bit fields, then single bits to produce the plane words.
	move.l	#$33333333,d6

	move.l	d2,d7
	lsr.l	#2,d7
	eor.l	d0,d7
	and.l	d6,d7
	eor.l	d7,d0
	lsl.l	#2,d7
	eor.l	d7,d2
	move.l	d3,d7
	lsr.l	#2,d7
	eor.l	d1,d7
	and.l	d6,d7
	eor.l	d7,d1
	lsl.l	#2,d7
	eor.l	d7,d3

	move.l	#$55555555,d6

	move.l	d1,d7
	lsr.l	#1,d7
	eor.l	d0,d7
	and.l	d6,d7
	eor.l	d7,d0
	move.l	d0,(a2,a3.l*2)
	add.l	d7,d7
	eor.l	d7,d1
	move.l	d3,d7
	lsr.l	#1,d7
	eor.l	d2,d7
	and.l	d6,d7
	eor.l	d7,d2
	add.l	d7,d7
	eor.l	d7,d3

	move.l	a5,d0
	exg	d1,a6

	move.l	#$33333333,d6

	move.l	a6,(a2,a3.l)

	move.l	d4,d7
	lsr.l	#2,d7
	eor.l	d0,d7
	and.l	d6,d7
	eor.l	d7,d0
	lsl.l	#2,d7
	eor.l	d7,d4
	move.l	d5,d7
	lsr.l	#2,d7
	eor.l	d1,d7
	and.l	d6,d7
	move.l	d2,(a2)+
	eor.l	d7,d1
	lsl.l	#2,d7
	eor.l	d7,d5

	move.l	#$55555555,d6

	move.l	d1,d7
	lsr.l	#1,d7
	eor.l	d0,d7
	and.l	d6,d7
	eor.l	d7,d0
	add.l	d7,d7
	eor.l	d7,d1
	move.l	d5,d7
	move.l	d3,-4(a2,a4.l)
	lsr.l	#1,d7
	eor.l	d4,d7
	and.l	d6,d7
	eor.l	d7,d4
	add.l	d7,d7
	eor.l	d5,d7

	move.l	d0,(a1,a3.l*2)	; plane 3 of this group
	move.l	d1,a5
	move.l	d4,a6

	cmp.l	(sp),a0
	bne	.next_group
	move.l	d7,(a1,a4.l)
	move.l	a5,(a1,a3.l)
	move.l	a6,(a1)+

	addq.l	#4,sp

	movem.l	(sp)+,d2-d7/a2-a6
	rts
