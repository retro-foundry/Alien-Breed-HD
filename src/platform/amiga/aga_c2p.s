; Map RGB565PC to Kalms' four byte lanes in the same lookup.
; A longword holds the pens at columns n, n+8, n+16 and n+24.
        section code,code
        xdef    _amiga_map_pixels
_amiga_map_pixels:
        movem.l d2-d4/a2,-(sp)
        move.l  20(sp),a0
        move.l  24(sp),a1
        move.l  28(sp),a2
        move.l  32(sp),d4
        lsr.l   #5,d4
        subq.l  #1,d4
        moveq   #0,d0
        moveq   #0,d1
        moveq   #0,d2
        moveq   #0,d3
.map:
        rept 8
        move.w  (a0)+,d0
        move.w  14(a0),d1
        move.w  30(a0),d2
        move.w  46(a0),d3
        move.b  (a2,d0.l),(a1)+
        move.b  (a2,d1.l),(a1)+
        move.b  (a2,d2.l),(a1)+
        move.b  (a2,d3.l),(a1)+
        endr
        lea     48(a0),a0
        dbra    d4,.map
        movem.l (sp)+,d2-d4/a2
        rts

; Test aligned RGB565 pixels in groups of sixteen, stopping on the first
; mismatch. Only the equality result is needed by the display page cache.
        xdef    _amiga_equal_pixels
_amiga_equal_pixels:
        move.l  4(sp),a0
        move.l  8(sp),a1
        move.l  12(sp),d1
        lsr.l   #4,d1
        subq.l  #1,d1
.compare:
        rept 8
        move.l  (a0)+,d0
        cmp.l   (a1)+,d0
        bne.s   .different
        endr
        dbra    d1,.compare
        moveq   #1,d0
        rts
.different:
        moveq   #0,d0
        rts

        include "c2p1x1_8_c3_sc_stride.s"
