#ifndef AB3D_RENDERER_PIXEL_H
#define AB3D_RENDERER_PIXEL_H
#include <stdint.h>
#include <stddef.h>
#ifdef AB3D_DOS_INDEXED
#include "palette_dos.h"
typedef uint8_t RendererPixel;
#else
typedef uint16_t RendererPixel;
#endif
#ifdef AB3D_DOS
#ifndef AB3D_DOS_INDEXED
#define DOS_PIXEL_FORMAT SDL_PIXELFORMAT_RGB565
#define DOS_PIXEL_BYTES 2
#define DOS_PIXEL_KEY 1
#endif
#endif
#ifdef AB3D_AMIGA
/* R5G6B5PC is the common Picasso96 RTG layout. Store its byte order
 * directly in Fast RAM. Conversion to component order is only needed
 * when blending, extracting channels, or presenting to another format. */
static inline uint16_t amiga_rgb565_order(uint16_t color)
{
    return (uint16_t)((color>>8)|(color<<8));
}
#endif
/* Source palettes use Amiga 0RGB. DOS caches use the display's native RGB565
 * words, so a completed framebuffer needs no color conversion or transpose. */
static inline uint16_t renderer_pixel_from_c12(uint16_t c)
{
#ifdef AB3D_DOS_INDEXED
    return dos_c12_to_index[c&4095];
#elif defined(AB3D_NATIVE_RGB565)
    unsigned r=(c>>8)&15,g=(c>>4)&15,b=c&15;
    uint16_t pixel=(uint16_t)((((r<<1)|(r>>3))<<11)|(((g<<2)|(g>>2))<<5)|((b<<1)|(b>>3)));
#ifdef AB3D_AMIGA
    return amiga_rgb565_order(pixel);
#else
    return pixel;
#endif
#else
    return c;
#endif
}
static inline uint16_t renderer_pixel_to_c12(uint16_t p)
{
#ifdef AB3D_DOS_INDEXED
    return dos_index_to_c12[p&255];
#elif defined(AB3D_NATIVE_RGB565)
#ifdef AB3D_AMIGA
    p=amiga_rgb565_order(p);
#endif
    return (uint16_t)((((p>>12)&15)<<8)|(((p>>7)&15)<<4)|((p>>1)&15));
#else
    return p;
#endif
}
static inline uint16_t renderer_pixel_from_be(const uint8_t *p)
{ return renderer_pixel_from_c12((uint16_t)((p[0]<<8)|p[1])); }

/* Wall/floor palettes have fixed colors in RGB565 DOS. Prepare their owned
 * RAM once at load time, preserving every source 0RGB color and shade. */
static inline void renderer_pixel_prepare_palette(uint8_t *p, size_t bytes)
{
#if (defined(AB3D_DOS) || defined(AB3D_AMIGA)) && defined(AB3D_NATIVE_RGB565)
    for (size_t i = 0; i + 1 < bytes; i += 2) {
        uint16_t pixel = renderer_pixel_from_be(p + i);
#ifdef AB3D_AMIGA
        p[i] = (uint8_t)(pixel >> 8);
        p[i + 1] = (uint8_t)pixel;
#else
        p[i] = (uint8_t)pixel;
        p[i + 1] = (uint8_t)(pixel >> 8);
#endif
    }
#else
    (void)p; (void)bytes;
#endif
}

static inline uint16_t renderer_pixel_from_palette(const uint8_t *p)
{
#if (defined(AB3D_DOS) || defined(AB3D_AMIGA)) && defined(AB3D_NATIVE_RGB565)
    return *(const uint16_t *)(const void *)p;
#else
    return renderer_pixel_from_be(p);
#endif
}
static inline unsigned renderer_pixel_gb_index(uint16_t p)
{
#ifdef AB3D_DOS_INDEXED
    return dos_index_to_c12[p&255]&255;
#elif defined(AB3D_NATIVE_RGB565)
#ifdef AB3D_AMIGA
    p=amiga_rgb565_order(p);
#endif
    return (((p>>7)&15)<<4)|((p>>1)&15);
#else
    return p&255;
#endif
}
static inline uint16_t renderer_pixel_without_red(uint16_t p)
{
#ifdef AB3D_DOS_INDEXED
    return dos_c12_to_index[dos_index_to_c12[p&255]&255];
#elif defined(AB3D_NATIVE_RGB565)
#ifdef AB3D_AMIGA
    return p&0xff07;
#else
    return p&0x07ff;
#endif
#else
    return p&0x00ff;
#endif
}
#endif
