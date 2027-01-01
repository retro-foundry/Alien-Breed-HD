/* On-target oracle for the Kalms bit order, RGB565PC lookup, full plane
 * stride and short strips at band boundaries. Run AGA-Pixels from Shell. */
#include "aga_palette.h"
#include "renderer_pixel.h"
#include <stdio.h>
#include <string.h>

unsigned int __stack_size = 64 * 1024;
static AgaPalette palette;
static uint16_t frame[640*256];
static AgaConverter converter;
static uint8_t guarded_planes[8+640*256+8];
static AgaConverter cached;
static uint16_t saved_pixels[640*256];
static uint8_t pages[2][8+640*256+8];

static unsigned read_pen(const uint8_t *planes, unsigned size, unsigned pixel)
{
    unsigned pen = 0;
    for (unsigned plane=0; plane<8; ++plane)
        if (planes[plane*(size/8)+pixel/8] & (0x80 >> (pixel%8))) pen |= 1u<<plane;
    return pen;
}

static int check_shared_pens(const uint16_t *base)
{
    uint8_t nearest[4096];
    for (unsigned c=0; c<4096; ++c) {
        unsigned best=~0u;
        for (unsigned p=0; p<AGA_BASE_PENS; ++p) {
            int r=(int)(c>>8)-(int)(base[p]>>8);
            int g=(int)((c>>4)&15)-(int)((base[p]>>4)&15);
            int b=(int)(c&15)-(int)(base[p]&15);
            unsigned distance=r*r+g*g+b*b;
            if (distance<best) {best=distance; nearest[c]=p;}
        }
    }
    unsigned size=320*256;
    uint8_t *planes=guarded_planes+8;
    for (unsigned i=0; i<size; ++i) frame[i]=(uint16_t)i;
    aga_convert_frame(&converter,NULL,frame,320,256,planes,0);
    for (unsigned i=0; i<65536; ++i) {
        if (read_pen(planes,size,i)!=nearest[renderer_pixel_to_c12(frame[i])]) {
            printf("Shared pen mismatch for RGB565PC word %04x\n",i);
            return 1;
        }
    }
    return 0;
}

static int check_page_reuse(unsigned width, unsigned height)
{
    unsigned size = width * height;
    cached.saved_pixels = saved_pixels;
    for (unsigned page = 0; page < 2; ++page)
        memset(pages[page], 0xa5, size+16);
    for (unsigned step = 0; step < 14; ++step) {
        unsigned page = step & 1;
        bool banded = step != 8 && step != 9;
        if (step == 4) { /* Change pixels outside the two span probes. */
            frame[width+1] ^= 0xffff;
            frame[size-1] ^= 0xffff;
        }
        if (step == 6) frame[AGA_SPAN_PIXELS/4] ^= 0xffff;
        if (step == 12) { /* Same RGB frame and new Copper palette. */
            uint16_t black[AGA_BANDS] = {0};
            aga_palette_sample(&palette, black, 1, AGA_BANDS);
        }
        uint8_t *actual = pages[page]+8;
        const AgaPalette *active = banded ? &palette : NULL;
        /* The black sample should restore every old override to its shared pen. */
        const AgaPalette *reference = step >= 12 ? NULL : active;
        aga_convert_frame(&converter, reference, frame, width, height, guarded_planes+8, page);
        aga_convert_frame(&cached, active, frame, width, height, actual, page);
        if (memcmp(actual, guarded_planes+8, size) != 0) {
            printf("Page %u differs from full conversion at step %u in %ux%u\n", page, step, width, height);
            return 1;
        }
        for (unsigned i=0; i<8; ++i)
            if (pages[page][i]!=0xa5 || actual[size+i]!=0xa5) return 1;
    }
    return 0;
}

static int check(unsigned width, unsigned height, unsigned seed, const uint16_t *base)
{
    bool used[4096] = {false};
    uint16_t extra[AGA_BANDS][AGA_BAND_PENS];
    unsigned size = width*height;
    for (unsigned i=0; i<AGA_BASE_PENS; ++i) used[base[i]]=true;
    for (unsigned n=0; n<AGA_BANDS*AGA_BAND_PENS; ++n) {
        do { seed=(seed+1579) & 4095; } while (used[seed]);
        used[seed]=true;
        extra[n/AGA_BAND_PENS][n%AGA_BAND_PENS]=seed;
    }
    for (unsigned y=0; y<height; ++y) {
        unsigned band=((y+1)*AGA_BANDS-1)/height;
        for (unsigned x=0; x<width; ++x) {
            unsigned slot=(x+y) % (AGA_BASE_PENS+AGA_BAND_PENS);
            uint16_t c=slot<AGA_BASE_PENS ? base[slot] : extra[band][slot-AGA_BASE_PENS];
            frame[y*width+x]=renderer_pixel_from_c12(c);
        }
    }
    memset(guarded_planes,0xa5,size+16);
    uint8_t *planes=guarded_planes+8;
    aga_palette_sample(&palette,frame,width,height);
    aga_convert_frame(&converter,&palette,frame,width,height,planes,0);
    for (unsigned i=0; i<size; ++i) {
        unsigned band=((i/width+1)*AGA_BANDS-1)/height;
        unsigned pen=read_pen(planes,size,i);
        unsigned first=aga_first_pen(band);
        unsigned colour=4096;
        if (pen<AGA_BASE_PENS)
            colour=base[pen];
        else if (pen>=first && pen<first+AGA_BAND_PENS)
            colour=palette.colours[band][pen-first];
        if (colour!=renderer_pixel_to_c12(frame[i])) {
            printf("Mismatch at %u,%u in %ux%u, pen %u colour %03x\n",i%width,i/width,width,height,pen,colour);
            return 1;
        }
    }
    for (unsigned i=0; i<8; ++i)
        if (guarded_planes[i]!=0xa5 || planes[size+i]!=0xa5) return 1;
    return check_page_reuse(width,height);
}

int main(void)
{
    const uint16_t *base=aga_base_colours();
    if (check_shared_pens(base) ||
        check(320,200,1,base) || check(320,240,2,base) || check(320,256,3,base) ||
        check(640,200,4,base) || check(640,240,5,base) || check(640,256,6,base)) return 20;
    puts("All 65536 RGB565PC words, six screen sizes, page reuse, palette changes and plane guards passed.");
    return 0;
}
