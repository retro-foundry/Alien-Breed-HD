#include "amiga_internal.h"
#include "aga_palette.h"
#include "logging.h"
#include "renderer_alloc.h"
#include <graphics/gfxbase.h>
#include <graphics/gfxmacros.h>
#include <graphics/modeid.h>
#include <graphics/videocontrol.h>
#include <proto/graphics.h>
#include <proto/intuition.h>
#include <stdio.h>

typedef struct AgaDisplay {
    AgaConverter converter;
    struct BitMap bitmap[2];
    UBYTE *planes;
    ULONG frame_bytes;
    /* These point into the intermediate user list. Intuition owns the
     * merged hardware lists and updates the bitplane pointers on flips. */
    struct CopIns *colour_moves[AGA_BANDS][AGA_BAND_PENS];
    AgaPalette *palette;
} AgaDisplay;

int amiga_aga_mode(int width, int height, int depth, SDL_DisplayMode *mode)
{
    bool pal = (GfxBase->DisplayFlags & PAL) != 0;
    if (!height) height = pal ? 256 : 200;
    if ((width && width != 320) || (height != 200 && !(pal && (height == 240 || height == 256))) ||
        (depth && depth != 8))
        return SDL_SetError("AGA requires 320 pixels, depth 8, and a height of %s", pal ? "200, 240 or 256" : "200");
    *mode = (SDL_DisplayMode){SDL_PIXELFORMAT_INDEX8, 320, height, pal ? 50 : 60, NULL};
    printf("[AGA] Selected %dx%d %s, 8 indexed bitplanes, Kalms C2P and raster palettes\n",
           mode->w, mode->h, pal ? "PAL" : "NTSC");
    return 1;
}

static void load_colours(struct ViewPort *vp, unsigned first, unsigned count, const uint16_t *colours)
{
    ULONG packet[2 + 3 * AGA_BASE_PENS];
    packet[0] = (count << 16) | first;
    for (unsigned i = 0; i < count; ++i) {
        unsigned c = colours[i];
        packet[1+3*i] = (c >> 8) * 0x11111111UL;
        packet[2+3*i] = ((c >> 4) & 15) * 0x11111111UL;
        packet[3+3*i] = (c & 15) * 0x11111111UL;
    }
    packet[1+3*count] = 0;
    LoadRGB32(vp, packet);
}

static bool install_copper(SDL_Window *w)
{
    struct UCopList *list = AllocMem(sizeof *list, MEMF_PUBLIC | MEMF_CLEAR);
    /* Four waits, four bank selects, 32 colours and a bank restore per band. */
    if (!list || !UCopperListInit(list, AGA_BANDS * (4+4+AGA_BAND_PENS+1) + 2)) {
        if (list) FreeMem(list, sizeof *list);
        SDL_SetError("Cannot allocate the AGA user Copper list");
        return false;
    }
    struct Custom *regs = (struct Custom *)0xdff000;
    for (unsigned band = 0; band < AGA_BANDS; ++band) {
        unsigned next = (band + 1) % AGA_BANDS;
        unsigned end_y = (band + 1) * w->height / AGA_BANDS;
        /* Write eight unused pens per line. Even the first visible pixel
         * of the next band sees the complete bank, including after PAL line 255. */
        for (unsigned row = 0; row < 4; ++row) {
            CWAIT(list, end_y - 4 + row, 0);
            CMOVE(list, regs->bplcon3, 0x0c00 | ((aga_first_pen(next) / 32) << 13));
            for (unsigned n = row*8; n < (row+1)*8; ++n) {
                w->aga->colour_moves[next][n] = list->CopList->CopPtr;
                CMOVE(list, regs->color[n], 0);
            }
        }
        CMOVE(list, regs->bplcon3, 0x0c00);
    }
    CEND(list);
    Forbid();
    w->screen->ViewPort.UCopIns = list;
    Permit();
    /* CloseScreen releases the attached UCopList, including on failure. */
    if (RethinkDisplay()) {
        SDL_SetError("Cannot merge the AGA raster palette into the display Copper list");
        return false;
    }
    return true;
}

bool amiga_aga_open(SDL_Window *w, const char *title)
{
    AgaDisplay *a = ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, 1, sizeof *a);
    if (!a) { amiga_report_fast_memory_failure("AGA display", sizeof *a); return false; }
    w->aga = a;
    a->frame_bytes = (ULONG)w->width * w->height;
    a->planes = AllocMem(2*a->frame_bytes, MEMF_CHIP | MEMF_CLEAR);
    if (!a->planes) {
        SDL_SetError("AGA bitplanes require %lu contiguous Chip bytes (%lu available in largest block)",
                     2*a->frame_bytes, AvailMem(MEMF_CHIP | MEMF_LARGEST));
        return false;
    }
    /* Pixel history is an optional accelerator. The converter also handles
     * a full upload when Fast RAM is tight. */
    a->converter.saved_pixels = ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE, 2*a->frame_bytes);
    for (unsigned page = 0; page < 2; ++page) {
        InitBitMap(&a->bitmap[page], 8, w->width, w->height);
        for (unsigned p = 0; p < 8; ++p)
            a->bitmap[page].Planes[p] = a->planes + page*a->frame_bytes + p*(a->frame_bytes/8);
    }
    ULONG error = 0;
    ULONG mode = (GfxBase->DisplayFlags & PAL) ? PAL_MONITOR_ID : NTSC_MONITOR_ID;
    if (w->width == 640) mode |= HIRES_KEY;
    struct TagItem video[] = {{VTAG_USERCLIP_SET, TRUE}, {TAG_DONE, 0}};
    w->screen = OpenScreenTags(NULL, SA_DisplayID, mode, SA_Width, w->width, SA_Height, w->height,
        SA_Depth, 8, SA_BitMap, (ULONG)&a->bitmap[0], SA_Type, CUSTOMSCREEN, SA_Exclusive, TRUE,
        SA_Quiet, TRUE, SA_ShowTitle, FALSE, SA_Draggable, FALSE, SA_AutoScroll, FALSE,
        SA_FullPalette, TRUE, SA_VideoControl, (ULONG)video, SA_Title, (ULONG)title,
        SA_ErrorCode, (ULONG)&error, TAG_DONE);
    if (!w->screen || GetVPModeID(&w->screen->ViewPort) != mode ||
        w->screen->Width != w->width || w->screen->Height != w->height) {
        SDL_SetError("Cannot open the native %dx%dx8 AGA screen (Intuition error %lu)", w->width, w->height, error);
        return false;
    }
    load_colours(&w->screen->ViewPort, 0, AGA_BASE_PENS, aga_base_colours());
    return install_copper(w);
}

struct BitMap *amiga_aga_bitmaps(SDL_Window *w) { return w->aga->bitmap; }

void amiga_aga_free(SDL_Window *w)
{
    AgaDisplay *a = w->aga;
    if (!a) return;
    if (a->planes) FreeMem(a->planes, 2*a->frame_bytes);
    ab3d_aligned_free(a->converter.saved_pixels);
    ab3d_aligned_free(a->palette);
    ab3d_aligned_free(a);
}

void amiga_aga_set_scene(SDL_Window *w, int scene)
{
    if (w) w->aga_next_scene = scene;
}

void amiga_aga_palette(SDL_Window *w, const uint16_t *pixels)
{
    AgaDisplay *a = w->aga;
    if (!a->palette) {
        /* Briefings use the shared pens for their entire lifetime. Reserve
         * the eight band maps only when a screen first needs a scene palette. */
        a->palette = ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE, sizeof *a->palette);
        if (!a->palette && a->converter.saved_pixels) {
            ab3d_aligned_free(a->converter.saved_pixels);
            a->converter.saved_pixels = NULL;
            a->palette = ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE, sizeof *a->palette);
        }
        if (!a->palette) {
            amiga_report_fast_memory_failure("AGA band palettes", sizeof *a->palette);
            ab3d_fatal("%s", SDL_GetError());
            return;
        }
        a->palette->revision = 0;
    }
    aga_palette_sample(a->palette, pixels, w->width, w->height);
    Forbid();
    for (unsigned b = 0; b < AGA_BANDS; ++b)
        for (unsigned i = 0; i < AGA_BAND_PENS; ++i)
            a->colour_moves[b][i]->DESTDATA = a->palette->colours[b][i];
    Permit();
    load_colours(&w->screen->ViewPort, aga_first_pen(0), AGA_BAND_PENS, a->palette->colours[0]);
    if (RethinkDisplay()) ab3d_fatal("Cannot install the AGA scene palette");
    w->aga_scene = w->aga_next_scene;
}

void amiga_aga_convert(SDL_Window *w, const uint16_t *pixels, bool banded)
{
    AgaDisplay *a = w->aga;
    unsigned page = w->front ^ 1;
    aga_convert_frame(&a->converter, banded ? a->palette : NULL, pixels, w->width, w->height,
                      a->bitmap[page].Planes[0], page);
}
