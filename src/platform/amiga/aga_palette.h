#ifndef AB3D_AGA_PALETTE_H
#define AB3D_AGA_PALETTE_H
#include <stdbool.h>
#include <stdint.h>

enum { AGA_BASE_PENS = 192, AGA_BAND_PENS = 32, AGA_BANDS = 8 };
enum { AGA_STRIP_PIXELS = 320*8, AGA_SPAN_PIXELS = 160 };
enum { AGA_MAX_SPANS = 640*256 / AGA_SPAN_PIXELS };
typedef struct {
    uint8_t band[AGA_BANDS][65536];
    uint16_t colours[AGA_BANDS][AGA_BAND_PENS];
    uint8_t overrides[AGA_BANDS];
    unsigned revision; /* Zero before the first sample. */
} AgaPalette;

typedef struct {
    uint8_t chunky[AGA_STRIP_PIXELS];
    uint16_t *saved_pixels; /* Optional Fast RAM snapshot, width * height words. */
    uint32_t probe[AGA_MAX_SPANS];
    uint8_t pages[AGA_MAX_SPANS]; /* Bit n means page n holds the saved span. */
    unsigned palette_revision;
} AgaConverter;

static inline unsigned aga_first_pen(unsigned band)
{
    return AGA_BASE_PENS + (band & 1) * AGA_BAND_PENS;
}

const uint16_t *aga_base_colours(void);
void aga_palette_sample(AgaPalette *palette, const uint16_t *frame, unsigned width, unsigned height);
/* A null palette selects the shared pens on every scanline. */
void aga_convert_frame(AgaConverter *converter, const AgaPalette *palette,
                       const uint16_t *pixels, unsigned width, unsigned height,
                       uint8_t *planes, unsigned page);
#endif
