#ifndef AB3D_AMIGA_INTERNAL_H
#define AB3D_AMIGA_INTERNAL_H
#include "amiga_platform.h"
#include <intuition/intuition.h>
#include <graphics/gfx.h>
#include <exec/ports.h>

struct SDL_Window {
    struct Screen *screen;
    struct Window *window;
    struct ScreenBuffer *pages[2];
    struct MsgPort *flip_port;
    unsigned front, pending;
    APTR render_lock;
    uint16_t *render_pixels;
    bool render_history, retain_render_history;
    uint16_t *pointer;
    uint32_t *upload;
    size_t upload_capacity; /* 32-bit pixels */
    int width, height;
};

extern SDL_Window *amiga_window;
void amiga_show_pixels(SDL_Window *window, const uint16_t *pixels);
#endif
