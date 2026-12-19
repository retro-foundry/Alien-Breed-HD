#ifndef AB3D_NATIVE_AUTOMAP_H
#define AB3D_NATIVE_AUTOMAP_H

#include "renderer.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

/* The native maps use one display pixel per line at every resolution.
 * Pens are ordered by priority so intersections keep the important edges. */
enum {
    MAP_TRANSPARENT, MAP_SHADOW, MAP_INTERNAL, MAP_WALL, MAP_SWITCH,
    MAP_DOOR, MAP_LOCKED, MAP_PLAYER, MAP_PEN_COUNT
};

static const uint16_t native_map_colors[MAP_PEN_COUNT] = {
    0x000, 0x222, 0x777, 0xfff, 0x555, 0xaaa, 0xf0f, 0xfd6
};

static inline unsigned native_map_pen(uint16_t color)
{
    if (color & RENDERER_AUTOMAP_SEGFLAG_PLAYER) return MAP_PLAYER;
    switch (color & 0xfff) {
    case 0xf0f: return MAP_LOCKED;
    case 0x888: return MAP_DOOR;
    case 0x444: return MAP_SWITCH;
    default: return color & RENDERER_AUTOMAP_SEGFLAG_INTERNAL ? MAP_INTERNAL : MAP_WALL;
    }
}

static inline bool native_map_has_shadow(unsigned pen)
{
    return pen > MAP_INTERNAL;
}

/* A one-pixel shadow on the minor axis stays adjacent even on diagonals. */
static inline void native_map_shadow(int *x0,int *y0,int *x1,int *y1)
{
    if (abs(*x1-*x0) >= abs(*y1-*y0)) {
        ++*y0;
        ++*y1;
    } else {
        ++*x0;
        ++*x1;
    }
}

typedef struct {
    int left,top,right,bottom;
} NativeMapClip;

static inline unsigned native_map_outcode(int x,int y,NativeMapClip clip)
{
    return (x < clip.left ? 1u : x > clip.right ? 2u : 0u) |
           (y < clip.top ? 4u : y > clip.bottom ? 8u : 0u);
}

/* Clip before rasterizing. The wide multiply is only needed on segments
 * crossing a viewport edge, including long lines from zoomed-out maps. */
static inline bool native_map_clip_line(int *x0,int *y0,int *x1,int *y1,NativeMapClip clip)
{
    if (clip.left > clip.right || clip.top > clip.bottom) return false;
    for (;;) {
        unsigned a = native_map_outcode(*x0,*y0,clip);
        unsigned b = native_map_outcode(*x1,*y1,clip);
        if (!(a|b)) return true;
        if (a&b) return false;
        unsigned code = a ? a : b;
        int x,y;
        if (code & 12u) {
            y = code & 4u ? clip.top : clip.bottom;
            x = *x0 + (int)(((int64_t)(*x1-*x0)*(y-*y0))/(*y1-*y0));
        } else {
            x = code & 1u ? clip.left : clip.right;
            y = *y0 + (int)(((int64_t)(*y1-*y0)*(x-*x0))/(*x1-*x0));
        }
        if (a) { *x0=x; *y0=y; }
        else { *x1=x; *y1=y; }
    }
}

typedef struct {
    int x,y,end_x,end_y,dx,dy,sx,sy,error,offset,row_step;
} NativeMapLine;

static inline bool native_map_line_begin(NativeMapLine *line,int x0,int y0,int x1,int y1,
                                         NativeMapClip clip,int pitch)
{
    if (!native_map_clip_line(&x0,&y0,&x1,&y1,clip)) return false;
    int dx = abs(x1-x0), dy = -abs(y1-y0);
    int sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
    *line = (NativeMapLine){x0,y0,x1,y1,dx,dy,sx,sy,dx+dy,y0*pitch+x0,sy*pitch};
    return true;
}

static inline bool native_map_line_next(NativeMapLine *line)
{
    if (line->x == line->end_x && line->y == line->end_y) return false;
    int twice = line->error * 2;
    if (twice >= line->dy) {
        line->error += line->dy;
        line->x += line->sx;
        line->offset += line->sx;
    }
    if (twice <= line->dx) {
        line->error += line->dx;
        line->y += line->sy;
        line->offset += line->row_step;
    }
    return true;
}

#endif
