#include "aga_palette.h"
#include "aga_base_palette.h"
#include "renderer_pixel.h"
#include <string.h>

_Static_assert(sizeof base_colours / sizeof *base_colours == AGA_BASE_PENS, "AGA base palette size");
_Static_assert(sizeof base_pen == 4096, "0RGB lookup size");
_Static_assert(sizeof base_rgb565pc == 65536, "RGB565PC lookup size");
_Static_assert(320 % AGA_SPAN_PIXELS == 0 && AGA_SPAN_PIXELS % 32 == 0 &&
               AGA_STRIP_PIXELS % AGA_SPAN_PIXELS == 0, "whole spans and Kalms groups");

extern void amiga_map_pixels(const uint16_t *src, uint8_t *dst, const uint8_t *map, unsigned count);
extern void amiga_kalms_c2p(const uint8_t *chunky, uint8_t *planes,
                            unsigned pixels, unsigned plane_bytes);
extern int amiga_equal_pixels(const uint16_t *a, const uint16_t *b, unsigned pixels);

const uint16_t *aga_base_colours(void)
{
    return base_colours;
}

/* A moving span usually fails two cheap sample reads. Only record it once
 * the samples settle. Skipping a write always requires a full comparison
 * and a record that this particular Chip RAM page received the same pixels. */
static bool span_on_page(AgaConverter *converter, const uint16_t *pixels,
                         unsigned span, unsigned page_bit)
{
    const uint16_t *src = pixels + span*AGA_SPAN_PIXELS;
    uint32_t probe = ((uint32_t)src[AGA_SPAN_PIXELS/4] << 16) | src[3*AGA_SPAN_PIXELS/4];
    if (converter->probe[span] != probe) {
        converter->probe[span] = probe;
        converter->pages[span] = 0;
        return false;
    }
    uint16_t *saved = converter->saved_pixels + span*AGA_SPAN_PIXELS;
    if (converter->pages[span] && amiga_equal_pixels(saved, src, AGA_SPAN_PIXELS)) {
        bool present = (converter->pages[span] & page_bit) != 0;
        converter->pages[span] |= page_bit;
        return present;
    }
    memcpy(saved, src, AGA_SPAN_PIXELS * sizeof *src);
    converter->pages[span] = page_bit;
    return false;
}

void aga_convert_frame(AgaConverter *converter, const AgaPalette *palette,
                       const uint16_t *pixels, unsigned width, unsigned height,
                       uint8_t *planes, unsigned page)
{
    unsigned spans_per_row = width / AGA_SPAN_PIXELS;
    unsigned plane_bytes = width*height/8;
    unsigned revision = palette ? palette->revision : 0;
    if (converter->palette_revision != revision) {
        memset(converter->pages, 0, sizeof converter->pages);
        converter->palette_revision = revision;
    }
    unsigned page_bit = 1u << page;
    for (unsigned band = 0; band < AGA_BANDS; ++band) {
        const uint8_t *map = palette ? palette->band[band] : base_rgb565pc;
        unsigned first = (height * band / AGA_BANDS) * spans_per_row;
        unsigned end = (height * (band+1) / AGA_BANDS) * spans_per_row;
        unsigned count = 0;
        for (unsigned span = first; span <= end; ++span) {
            bool dirty = span < end && (!converter->saved_pixels ||
                !span_on_page(converter, pixels, span, page_bit));
            if (count && (!dirty || count == AGA_STRIP_PIXELS)) {
                unsigned offset = span*AGA_SPAN_PIXELS - count;
                amiga_map_pixels(pixels + offset, converter->chunky, map, count);
                amiga_kalms_c2p(converter->chunky, planes + offset/8, count, plane_bytes);
                count = 0;
            }
            if (dirty) count += AGA_SPAN_PIXELS;
        }
    }
}

static unsigned colour_error(unsigned a, unsigned b)
{
    int r = (int)(a >> 8) - (int)(b >> 8);
    int g = (int)((a >> 4) & 15) - (int)((b >> 4) & 15);
    int blue = (int)(a & 15) - (int)(b & 15);
    return r*r + g*g + blue*blue;
}

static void set_pen(uint8_t *map, unsigned colour, uint8_t pen)
{
    unsigned rgb = ((colour & 0xf00) << 4) | ((colour & 0xf0) << 3) | ((colour & 15) << 1);
    /* Sixteen RGB565 words share the same top four bits per channel. */
    for (unsigned low = 0; low < 16; ++low) {
        uint16_t p = rgb | ((low & 8) << 8) | ((low & 6) << 4) | (low & 1);
        map[amiga_rgb565_order(p)] = pen;
    }
}

/* A scene change is the only time we examine colour frequencies. Rank by
 * the total error eliminated by giving a source colour its own register. */
void aga_palette_sample(AgaPalette *palette, const uint16_t *frame, unsigned width, unsigned height)
{
    bool first_scene = palette->revision == 0;
    if (++palette->revision == 0) palette->revision = 1;
    for (unsigned band = 0; band < AGA_BANDS; ++band) {
        uint16_t counts[4096] = {0};
        unsigned scores[AGA_BAND_PENS] = {0};
        uint16_t *colours = palette->colours[band];
        uint8_t *map = palette->band[band];
        if (first_scene)
            memcpy(map, base_rgb565pc, sizeof base_rgb565pc);
        else
            for (unsigned i = 0; i < palette->overrides[band]; ++i)
                set_pen(map, colours[i], base_pen[colours[i]]);
        memset(colours, 0, AGA_BAND_PENS * sizeof *colours);
        unsigned first = (height * band / AGA_BANDS) * width;
        unsigned end = (height * (band+1) / AGA_BANDS) * width;
        for (unsigned i = first; i < end; ++i)
            ++counts[renderer_pixel_to_c12(frame[i])];
        for (unsigned c = 0; c < 4096; ++c) {
            if (!counts[c]) continue;
            unsigned score = counts[c] * colour_error(c, base_colours[base_pen[c]]);
            if (score <= scores[AGA_BAND_PENS-1]) continue;
            unsigned slot = AGA_BAND_PENS-1;
            while (slot && score > scores[slot-1]) {
                scores[slot] = scores[slot-1];
                colours[slot] = colours[slot-1];
                --slot;
            }
            scores[slot] = score;
            colours[slot] = c;
        }
        unsigned used = 0;
        while (used < AGA_BAND_PENS && scores[used]) {
            set_pen(map, colours[used], aga_first_pen(band) + used);
            ++used;
        }
        palette->overrides[band] = used;
    }
}
