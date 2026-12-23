/*
 * Alien Breed 3D I - PC Port
 * renderer_3dobj.c - 3D vector/polygon object rendering
 *
 * Translated from ObjDraw3.ChipRam.s PolygonObj / doapoly.
 *
 * Pipeline:
 *   1. Read objVectFacing (obj[30]) and viewer angle → compute relative angle.
 *   2. For each vertex in the active frame: rotate around Y axis using the
 *      relative angle (matching the Amiga rotobj loop).
 *   3. Translate+project each rotated vertex to screen (matching convtoscr).
 *   4. Depth-sort polygon parts by their sort-point's Z distance from camera
 *      (matching PutinParts / insertion-sort into 32-slot buffer).
 *   5. For each part, iterate its polygon list (matching polyloo).
 *      For each polygon: decode edge-stream perimeter, back-face cull, then
 *      flat-shade filled scan-line fill.
 */

#include "renderer_3dobj.h"
#include "renderer.h"
#include "renderer_fixed.h"
#ifdef AB3D_AMIGA
#include "amiga_platform.h"
#endif
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
#include "renderer_triangle.h"
#endif
#include "renderer_alloc.h"
#include "math_tables.h"
#include "game_types.h"
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <limits.h>
#include <SDL.h>
#include "logging.h"
#define printf ab3d_log_printf

/* -----------------------------------------------------------------------
 * Global POLYOBJECTS table
 * ----------------------------------------------------------------------- */
VecObject g_poly_objects[POLY_OBJECTS_COUNT];

/* Shared polygon texture assets (provided by io.c). */
static const uint8_t *g_poly_tex_maps = NULL;
static size_t         g_poly_tex_maps_size = 0;
static const uint8_t *g_poly_tex_pal = NULL;
static size_t         g_poly_tex_pal_size = 0;
#if defined(AB3D_NATIVE_RGB565) && !defined(AB3D_DOS) && !defined(AB3D_AMIGA)
static uint16_t *g_poly_native_palette;
#endif
/* Default in PC port: animated object frame enabled (can be forced static via CLI). */
static int            g_poly_use_object_frame = 1;
#ifdef AB3D_AMIGA
unsigned amiga_native_poly_fast,amiga_native_poly_verified;
static RendererPixel *amiga_poly_verify_buffer;
static size_t amiga_poly_verify_capacity;
#endif


void poly_obj_set_texture_assets(const uint8_t *texture_maps, size_t texture_maps_size,
                                 const uint8_t *texture_pal, size_t texture_pal_size)
{
    g_poly_tex_maps = texture_maps;
    g_poly_tex_maps_size = texture_maps_size;
    g_poly_tex_pal = texture_pal;
    g_poly_tex_pal_size = texture_pal_size;
#ifdef AB3D_AMIGA
    if(!texture_maps) {
        ab3d_aligned_free(amiga_poly_verify_buffer);
        amiga_poly_verify_buffer=NULL;amiga_poly_verify_capacity=0;
    }
#endif
#if defined(AB3D_NATIVE_RGB565) && !defined(AB3D_DOS) && !defined(AB3D_AMIGA)
    free(g_poly_native_palette);g_poly_native_palette=NULL;
    if(texture_pal && texture_pal_size) {
        g_poly_native_palette=malloc(texture_pal_size);
        if(!g_poly_native_palette){fprintf(stderr,"DOS polygon palette allocation failed\n");exit(1);}
        for(size_t i=0;i+1<texture_pal_size;i+=2)
            g_poly_native_palette[i/2]=renderer_pixel_from_be(texture_pal+i);
    }
#endif
}

void poly_obj_set_use_object_frame(int enabled)
{
    g_poly_use_object_frame = enabled ? 1 : 0;
}

/* -----------------------------------------------------------------------
 * Big-endian read helper
 * ----------------------------------------------------------------------- */
static inline int16_t vec_rd16(const uint8_t *p)
{
    return (int16_t)(((uint16_t)p[0] << 8) | p[1]);
}

/* -----------------------------------------------------------------------
 * poly_obj_load: parse a .vec binary into a slot
 * ----------------------------------------------------------------------- */
int poly_obj_load(int slot, const uint8_t *data, size_t size)
{
    if (slot < 0 || slot >= POLY_OBJECTS_COUNT) return 0;
    VecObject *vo = &g_poly_objects[slot];
    memset(vo, 0, sizeof(*vo));

    if (!data || size < 6) return 0;

    vo->data = data;
    vo->size = size;
    vo->num_points = (int)((uint16_t)((data[0] << 8) | data[1]));
    vo->num_frames = (int)((uint16_t)((data[2] << 8) | data[3]));

    if (vo->num_points <= 0 || vo->num_frames <= 0) return 0;
    if (vo->num_points > MAX_POLY_POINTS) vo->num_points = MAX_POLY_POINTS;
    int nf = vo->num_frames;
    if (nf > MAX_POLY_FRAMES) nf = MAX_POLY_FRAMES;
    vo->num_frames = nf;

    /* Frame pointer table at offset 4 */
    for (int f = 0; f < nf; f++) {
        int off = 4 + f * 2;
        if (off + 2 > (int)size) { vo->num_frames = f; break; }
        vo->frame_off[f] = (uint16_t)(((uint16_t)data[off] << 8) | data[off + 1]);
    }

    /* Part list starts at offset 4 + num_frames*2 */
    int part_off = 4 + nf * 2;
    int num_parts = 0;
    while (part_off + 4 <= (int)size && num_parts < MAX_POLY_PARTS) {
        uint16_t poly_data_off = (uint16_t)(((uint16_t)data[part_off] << 8) | data[part_off + 1]);
        if (poly_data_off == 0xFFFFu) break;
        uint16_t sort_off = (uint16_t)(((uint16_t)data[part_off + 2] << 8) | data[part_off + 3]);
        vo->part_poly_off[num_parts] = poly_data_off;
        vo->part_sort_off[num_parts] = sort_off;
        num_parts++;
        part_off += 4;
    }
    vo->num_parts = num_parts;

    printf("[3DOBJ] Slot %d: %d pts, %d frames, %d parts (size=%zu)\n",
           slot, vo->num_points, vo->num_frames, vo->num_parts, size);
    return 1;
}

/* -----------------------------------------------------------------------
 * Per-object base colours (approximated from Amiga visuals).
 * Index matches POLYOBJECTS slot: 0=robot, 1=medipac, 2=exitsign, 3=crate,
 * 4=terminal, 5=blueind, 6=greenind, 7=redind, 8=yellowind, 9=gaspipe.
 * ----------------------------------------------------------------------- */
static const uint32_t obj_base_rgb[POLY_OBJECTS_COUNT] = {
    0xBBBBBBu,   /* 0 robot     - metallic grey */
    0xEEEEEEu,   /* 1 medipac   - white         */
    0xFFCC22u,   /* 2 exitsign  - amber          */
    0xBB7733u,   /* 3 crate     - warm brown     */
    0x88AA88u,   /* 4 terminal  - grey-green     */
    0x3366FFu,   /* 5 blueind   - blue           */
    0x33CC44u,   /* 6 greenind  - green          */
    0xFF3333u,   /* 7 redind    - red            */
    0xFFEE22u,   /* 8 yellowind - yellow         */
    0x999999u,   /* 9 gaspipe   - pipe grey      */
};

/*
 * texture_map_index tint table.
 * The Amiga stores a texture_map_index word in each polygon's extra data.
 * We use it to pick a face tint (multiplied with the base colour so objects
 * have recognisable multi-colour detail – e.g. the yellow indicator's light-cap
 * appears brighter than its base).
 * Values are 0..255 per channel stored as 0xRRGGBB.
 */
static uint32_t tex_tint_from_word(uint16_t tex_map_word)
{
    switch (tex_map_word) {
        case 0x0000: return 0xB8B8B8u; /* neutral metal/pipe */
        case 0x0001: return 0xD8D8D8u;
        case 0x0002: return 0xFFD080u;
        case 0x0003: return 0x9A9A9Au;
        case 0x0101: return 0xF0F0F0u;
        case 0x0102: return 0xFFFFFFu; /* indicator face/body */
        case 0x0202: return 0xBBDDBBu;
        case 0x0203: return 0xB6B6B6u; /* indicator cap/rim */
        case 0x0300: return 0xB0B8C8u;
        case 0x0301: return 0xE0D0A0u;
        case 0x0302: return 0xC18A56u;
        case 0x0303: return 0xDFDFDFu;
        default: {
            /* Stable fallback for unknown map words. */
            static const uint32_t fallback[8] = {
                0xFFFFFFu, 0xD0D0D0u, 0xC0A080u, 0xA0C0E0u,
                0xE0A0A0u, 0xA0D0A0u, 0xE0C080u, 0xB0B0B0u
            };
            unsigned idx = (unsigned)(((tex_map_word >> 8) ^ tex_map_word) & 7u);
            return fallback[idx];
        }
    }
}

static int obj_bright_to_level(int raw_brightness)
{
    if (raw_brightness <= 1) return 0;
    if (raw_brightness < 0) return 0;

    /* ObjDraw3 objscalecols shape: 0..1 -> level0, then 4 indices per level. */
    int level = 1 + (raw_brightness - 2) / 4;
    if (level > 14) level = 14;
    return level;
}

static inline int poly_clamp_base_width(int w)
{
    if (w < 96) w = 96;
    if (w > RENDER_INTERNAL_MAX_DIM) w = RENDER_INTERNAL_MAX_DIM;
    return w;
}

/* Match renderer.c horizontal projection behavior: preserve the Amiga 96x80
 * large-screen shape and add side view on wider render targets. */
static inline int poly_effective_base_width(const GameState *state)
{
    int w = RENDER_DEFAULT_WIDTH;
    int h = RENDER_DEFAULT_HEIGHT;
    if (state) {
        w = (int)state->cfg_render_width;
        h = (int)state->cfg_render_height;
    }
    if (w < 1) w = 1;
    if (h < 1) h = 1;
    {
        int64_t scaled = ((int64_t)w * (int64_t)RENDER_DEFAULT_HEIGHT + (int64_t)h / 2) / (int64_t)h;
        if (scaled < 1) scaled = 1;
        if (scaled > INT_MAX) scaled = INT_MAX;
        w = (int)scaled;
    }
    return poly_clamp_base_width(w);
}

static inline int poly_proj_x_scale_px(const RendererState *r, const GameState *state)
{
    int base_w = RENDER_DEFAULT_WIDTH;
    if (state) base_w = poly_effective_base_width(state);
    else base_w = poly_clamp_base_width(base_w);

    int cur_w = (r && r->width > 0) ? r->width : base_w;
    int64_t s = ((int64_t)RENDER_SCALE * (int64_t)cur_w + (int64_t)base_w / 2) / (int64_t)base_w;
    if (s < 1) s = 1;
    if (s > INT_MAX) s = INT_MAX;
    return (int)s;
}

static inline size_t poly_cw_index_xy(int x, int y, int width, int height)
{
#if AB3D_CW_COL_MAJOR
    (void)width;
    return (size_t)x * (size_t)height + (size_t)y;
#else
    (void)height;
    return (size_t)y * (size_t)width + (size_t)x;
#endif
}

static inline void poly_cw_store_xy(RendererPixel *cw, int x, int y, int width, int height, uint16_t v)
{
    cw[poly_cw_index_xy(x, y, width, height)] = v;
}

/* -----------------------------------------------------------------------
 * Per-vertex screen coordinate cache (shared across all polygons in one
 * draw call, reset for each object).
 * ----------------------------------------------------------------------- */
typedef struct { int32_t x, y; int16_t z; } BoxRot;
typedef struct { int32_t x, y, z; int16_t vb; } ObjVertex;
typedef struct { int32_t x, y, z; int32_t u, v; int16_t vb; } PolyVertex;

typedef struct {
    BoxRot boxrot[MAX_POLY_POINTS];
    int16_t boxbrights[MAX_POLY_POINTS];
    ObjVertex world[MAX_POLY_POINTS];
} PolyThreadContext;

static SDL_TLSID g_poly_thread_tls_id = 0;
static int g_poly_thread_tls_ready = 0;
static SDL_SpinLock g_poly_thread_tls_lock = 0;

/* -----------------------------------------------------------------------
 * Polygon scanline rasteriser
 *
 * Draws a convex (or near-convex) polygon into
 * g_renderer.rgb_buffer.  Uses a simple span-table (min_x/max_x per row).
 * ----------------------------------------------------------------------- */
#define POLY_MAX_HEIGHT   (RENDER_HEIGHT)
#define MAX_POLY_VERTS    16
#define MAX_CLIP_VERTS    (MAX_POLY_VERTS + 2)
#define OBJ_NEAR_Z        4

static PolyVertex intersect_near_plane(const PolyVertex *a, const PolyVertex *b,
                                       int32_t near_z);
static int clip_polygon_to_near(const PolyVertex *in, int in_count,
                                PolyVertex *out, int max_out, int32_t near_z);
static int poly_textures_ready(void);
static uint8_t sample_poly_texel_index(uint16_t tex_map_word,
                                       int32_t u_fixed, int32_t v_fixed);
static void draw_textured_polygon(const int *sx, const int *sy,
                                  const int32_t *sz,
                                  const int32_t *u, const int32_t *v,
                                  int n, uint16_t tex_map_word, int shade_level,
                                  const int16_t *shade_values,
                                  int use_gouraud, int use_holes,
                                  int clip_left, int clip_right,
                                  int clip_top, int clip_bot, uint32_t pick_value);
static PolyThreadContext *poly_thread_context_get(void);
static void poly_thread_context_destroy(void *userdata);

static void poly_thread_context_destroy(void *userdata)
{
    PolyThreadContext *ctx = (PolyThreadContext*)userdata;
    if (!ctx) return;
    ab3d_aligned_free(ctx);
}

static PolyThreadContext *poly_thread_context_get(void)
{
    if (!g_poly_thread_tls_ready) {
        SDL_AtomicLock(&g_poly_thread_tls_lock);
        if (!g_poly_thread_tls_ready) {
            g_poly_thread_tls_id = SDL_TLSCreate();
            g_poly_thread_tls_ready = 1;
        }
        SDL_AtomicUnlock(&g_poly_thread_tls_lock);
    }

    if (g_poly_thread_tls_id == 0) return NULL;

    PolyThreadContext *ctx = (PolyThreadContext*)SDL_TLSGet(g_poly_thread_tls_id);
    if (!ctx) {
        ctx = (PolyThreadContext *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, 1, sizeof(*ctx));
        if (!ctx) return NULL;
        if (SDL_TLSSet(g_poly_thread_tls_id, ctx, poly_thread_context_destroy) != 0) {
            ab3d_aligned_free(ctx);
            return NULL;
        }
    }
    return ctx;
}

static void trace_edge(int x0, int y0, int x1, int y1,
                       int y_base, int y_limit,
                       int *span_min, int *span_max)
{
    if (y0 == y1) {
        /* Horizontal edge – update span at that row */
        if (y0 < y_base || y0 > y_limit) return;
        int idx = y0 - y_base;
        if (x0 < span_min[idx]) span_min[idx] = x0;
        if (x0 > span_max[idx]) span_max[idx] = x0;
        if (x1 < span_min[idx]) span_min[idx] = x1;
        if (x1 > span_max[idx]) span_max[idx] = x1;
        return;
    }
    if (y0 > y1) {
        int t = x0; x0 = x1; x1 = t;
        t = y0; y0 = y1; y1 = t;
    }
    int dy = y1 - y0;
    int dx = x1 - x0;
    int sy = y0 > y_base ? y0 : y_base;
    int ey = y1 < y_limit ? y1 : y_limit;
    for (int y = sy; y <= ey; y++) {
        int x = x0 + (dy > 0 ? ((y - y0) * dx) / dy : 0);
        int idx = y - y_base;
        if (x < span_min[idx]) span_min[idx] = x;
        if (x > span_max[idx]) span_max[idx] = x;
    }
}

static void draw_filled_polygon(const int *sx, const int *sy, int n,
                                uint32_t color,
                                int clip_left, int clip_right,
                                int clip_top, int clip_bot, uint32_t pick_value)
{
    uint32_t *rgb = renderer_get_active_rgb_target();
    RendererPixel *cw = renderer_get_active_cw_target();
    if (n < 3 || !cw || (renderer_get_rgb_raster_expand() && !rgb)) return;

    int min_y = sy[0], max_y = sy[0];
    for (int i = 1; i < n; i++) {
        if (sy[i] < min_y) min_y = sy[i];
        if (sy[i] > max_y) max_y = sy[i];
    }
    if (min_y < clip_top)  min_y = clip_top;
    if (max_y > clip_bot)  max_y = clip_bot;
    if (min_y > max_y) return;

    int range = max_y - min_y + 1;
    if (range > POLY_MAX_HEIGHT) range = POLY_MAX_HEIGHT;
    max_y = min_y + range - 1;

    int span_min[POLY_MAX_HEIGHT];
    int span_max[POLY_MAX_HEIGHT];
    for (int i = 0; i < range; i++) {
        span_min[i] = clip_right + 1;
        span_max[i] = clip_left  - 1;
    }
    for (int i = 0; i < n; i++) {
        trace_edge(sx[i], sy[i], sx[(i + 1) % n], sy[(i + 1) % n],
                   min_y, max_y, span_min, span_max);
    }

    int W = g_renderer.width;
    int H = g_renderer.height;
    uint16_t cw_fill = renderer_argb_to_amiga12(color);
    uint32_t *pick_graphic = renderer_get_graphic_pick_target();
    for (int y = min_y; y <= max_y; y++) {
        int x0 = span_min[y - min_y];
        int x1 = span_max[y - min_y];
        if (x0 < clip_left)  x0 = clip_left;
        if (x1 > clip_right) x1 = clip_right;
        if (x0 > x1) continue;
        uint32_t *row = rgb ? rgb + (size_t)y * W : NULL;
        for (int x = x0; x <= x1; x++) {
            if (renderer_get_rgb_raster_expand())
                row[x] = color;
            poly_cw_store_xy(cw, x, y, W, H, cw_fill);
            if (pick_graphic) pick_graphic[(size_t)y * W + x] = pick_value;
        }
    }
}

/* -----------------------------------------------------------------------
 * Blend a base colour with a tint colour and apply brightness shading.
 * brightness : 0 = closest/brightest, 14 = farthest/darkest.
 * ----------------------------------------------------------------------- */
static uint32_t make_poly_color(int slot, uint16_t tex_map_word, int shade_level)
{
    if (slot < 0 || slot >= POLY_OBJECTS_COUNT) slot = 0;
    uint32_t base = obj_base_rgb[slot];
    uint32_t tint = tex_tint_from_word(tex_map_word);

    /* Blend base × tint / 255 (component-wise) */
    unsigned br = ((base >> 16) & 0xFF) * ((tint >> 16) & 0xFF) / 255;
    unsigned bg = ((base >>  8) & 0xFF) * ((tint >>  8) & 0xFF) / 255;
    unsigned bb = ( base        & 0xFF) * ( tint        & 0xFF) / 255;

    /* Shade: 0 = full bright, 14 = darkest. */
    if (shade_level < 0)  shade_level = 0;
    if (shade_level > 14) shade_level = 14;
    unsigned shade = (unsigned)(255 - shade_level * 17);

    br = br * shade / 255;
    bg = bg * shade / 255;
    bb = bb * shade / 255;

    return RENDER_RGB_RASTER_PIXEL((br << 16) | (bg << 8) | bb);
}

/* -----------------------------------------------------------------------
 * draw_3d_vector_object
 *
 * Main entry point – implements the PolygonObj pipeline from
 * ObjDraw3.ChipRam.s.
 * ----------------------------------------------------------------------- */
void draw_3d_vector_object(const uint8_t *obj, const ObjRotatedPoint *orp, GameState *state,
                           int clip_left, int clip_right, int clip_top, int clip_bot, uint32_t pick_value)
{
    RendererState *r = &g_renderer;

    /* ---- 0. Object identification ------------------------------------ */
    /* After the Amiga's `move.w (a0)+,d0` at the start of PolygonObj,
     * a0 is advanced by 2.  Subsequent `6(a0)` accesses byte 8 of the
     * original object → that is objVectNumber (the POLYOBJECTS index). */
    int16_t vect_num = vec_rd16(obj + 8);
    if (vect_num < 0 || vect_num >= POLY_OBJECTS_COUNT) return;

    VecObject *vo = &g_poly_objects[vect_num];
    if (!vo->data || vo->num_points == 0 || vo->num_parts == 0) return;

    /* ---- 1. Brightness (objBright) ----------------------------------- */
    /* Amiga: d3 = zpos>>7; d2 = objVectBright + d3. */
    int16_t obj_bright = vec_rd16(obj + 2);    /* objVectBright */
    int32_t z_mid      = orp->z;              /* 24.8 fixed-point */
    int obj_bright_base = (int)(ROT_Z_INT(z_mid) >> 7) + (int)obj_bright;

    /* ---- 2. Relative rotation angle ---------------------------------- */
    /* Amiga: angpos = (objAng - 2048 - viewer_angpos) & 8191
     * where angpos uses byte-indexed sine table (even entries only).
     * We read objVectFacing from offset 30 (a2-field before a0 advanced). */
    int16_t facing  = vec_rd16(obj + 30);  /* objVectFacing */
    int viewer_ang  = (int)(r->view_angpos & ANGLE_MASK); /* 0..8191 */
    /* Amiga subtracts 2048 (= ANGLE_90 bytes = 90 degrees) before viewer angle */
    int rel_ang = (int)facing - ANGLE_90 - viewer_ang;
    rel_ang &= ANGLE_MASK;   /* wrap to 0..8191 */

    int16_t sin_v = sin_lookup(rel_ang);
    int16_t cos_v = cos_lookup(rel_ang);

    /* ---- 3. Y-axis offset for object --------------------------------- */
    /* ObjDraw3 PolygonObj @ convtoscr: move.w 2(a0),d2 / ext.l d2 / asl.l #7,d2 / sub.l yoff,d2
     * (a0 points at object+2 after move.w (a0)+,d0 at PolygonObj entry). */
    int16_t obj_y4 = vec_rd16(obj + 4);
    int32_t y_adjust = ((int32_t)obj_y4 << 7) - r->yoff;

    /* ---- 4. Select animation frame ----------------------------------- */
    /* ObjDraw3 PolygonObj currently forces frame 0:
     *   moveq #0,d5
     *   move.w (a4,d5.w*2),d5
     * The objVectFrameNumber path exists only in commented-out code. */
    int frame_num = 0;
    if (g_poly_use_object_frame) {
        frame_num = (int)vec_rd16(obj + 10);
        if (frame_num < 0 || frame_num >= vo->num_frames) frame_num = 0;
    }
    int frame_byte_off = (int)vo->frame_off[frame_num];
    if (frame_byte_off + vo->num_points * 6 > (int)vo->size) return;
    const uint8_t *pts = vo->data + frame_byte_off;
#ifdef AB3D_DOS
    /* DOS draws synchronously on an already reserved stack. rotobj and
     * convtoscr initialize every used vertex below; no heap/TLS allocation
     * may silently drop PolygonObj or be retried for each visible model. */
    PolyThreadContext scratch;
    PolyThreadContext *thread_ctx = &scratch;
#else
    PolyThreadContext *thread_ctx = poly_thread_context_get();
    if (!thread_ctx) return;
#endif
    BoxRot *boxrot = thread_ctx->boxrot;
    int16_t *boxbrights = thread_ctx->boxbrights;
    ObjVertex *world = thread_ctx->world;

    /* ---- 5. rotobj: rotate all vertices ------------------------------ */
    /* Amiga doubles each raw coordinate before muls (add.w d,d), then:
     *   boxrot[i].x = (x*2*sin - z*2*cos) >> 8 = (x*sin - z*cos) >> 7  (int32)
     *   boxrot[i].y = y*2 << 7                  = y << 8               (int32)
     *   boxrot[i].z = ((x*cos + z*sin)*4) >> 16 = (x*cos+z*sin) >> 14  (int16)
     */
    int np = vo->num_points;
    for (int i = 0; i < np; i++) {
        int16_t lx = vec_rd16(pts + i * 6 + 0);
        int16_t ly = vec_rd16(pts + i * 6 + 2);
        int16_t lz = vec_rd16(pts + i * 6 + 4);

        int32_t rx = ((int32_t)lx * sin_v - (int32_t)lz * cos_v) >> 7;
        int32_t ry = (int32_t)ly << 8;
        int16_t rz = (int16_t)(((int32_t)lx * cos_v + (int32_t)lz * sin_v) >> 14);

        boxrot[i].x = rx;
        boxrot[i].y = ry;
        boxrot[i].z = rz;

        /* Per-vertex brightness: (rz + 20) / 4, clamped 0..13 (Amiga add.w #20 / asr.w #2) */
        int vb = ((int)rz + 20) >> 2;
        if (vb < 0)  vb = 0;
        if (vb > 13) vb = 13;
        boxbrights[i] = (int16_t)vb;
    }

    /* ---- 6. convtoscr prep: translate vertices to world/view --------- */
    /* Keep world-space X/Y/Z per vertex, then clip each polygon against
     * a near plane before projection. This avoids dropping whole faces when
     * only part of a polygon crosses behind the camera. */
    int32_t xpos_mid = orp->x_fine;     /* 32-bit view X of object centre */
    int32_t zpos_mid = orp->z;          /* view Z of object centre  */
    int W = r->width, H = r->height;
    /* Match the active world projection centre. Fixed view is the Amiga 47/96
     * centre; fixed-crosshair mouse look uses the true screen centre. */
    int center_x = r->view_center_x;
    if (center_x < 0 || center_x > W) center_x = (W * 47) / 96;
    int center_y = r->view_center_y;
    if (center_y < 0 || center_y > H) center_y = H / 2;
    int proj_xs = poly_proj_x_scale_px(r, state);
    int32_t proj_ys = r->proj_y_scale;

    for (int i = 0; i < np; i++) {
        int32_t worldX = boxrot[i].x + xpos_mid;
        int32_t worldY = boxrot[i].y + y_adjust;
        int32_t worldZ = ((int32_t)boxrot[i].z << ROT_Z_FRAC_BITS) + zpos_mid;
        world[i].x = worldX;
        world[i].y = worldY;
        world[i].z = worldZ;
        world[i].vb = boxbrights[i];
    }

    /* ---- 7. PutinParts: depth-sort polygon parts --------------------- */
    /* Amiga PutinParts key uses translated boxrot values (after convtoscr adds
     * object/view offsets), not pure local-object coordinates:
     *   key = (x>>7)^2 + (y>>7)^2 + z^2
     * with muls word semantics.
     */
    int nparts = vo->num_parts;
    if (nparts > MAX_POLY_PARTS) nparts = MAX_POLY_PARTS;

    typedef struct { int32_t sort_key; int part_idx; } PartEntry;
    PartEntry sorted[MAX_POLY_PARTS];
    int sorted_count = 0;

    for (int p = 0; p < nparts; p++) {
        /* sort_off is a byte offset into boxrot[] where each entry is 10 bytes
         * (4 + 4 + 2).  Recover the point index as sort_off / 10. */
        int sort_pt = (int)vo->part_sort_off[p] / 10;
        if (sort_pt < 0 || sort_pt >= np) sort_pt = 0;

        /* Match Amiga data source: translated coords (our world[]).
         * world[].z is 24.8 fixed-point; convert to integer for the key. */
        int16_t sx = (int16_t)(world[sort_pt].x >> 7);
        int16_t sy = (int16_t)(world[sort_pt].y >> 7);
        int16_t sz = (int16_t)ROT_Z_INT(world[sort_pt].z);
        int32_t key = (int32_t)sx * (int32_t)sx +
                      (int32_t)sy * (int32_t)sy +
                      (int32_t)sz * (int32_t)sz;

        /* Insertion sort: farthest first (painter's).
         * Use <= so equal keys are inserted ahead of existing entries,
         * matching PutinParts (cmp.l (a0),d0 / blt stillfront). */
        int ins = sorted_count;
        while (ins > 0 && sorted[ins - 1].sort_key <= key) ins--;
        for (int k = sorted_count; k > ins; k--) sorted[k] = sorted[k - 1];
        sorted[ins].sort_key = key;
        sorted[ins].part_idx = p;
        if (sorted_count < MAX_POLY_PARTS) sorted_count++;
    }

    /* ---- 8. Partloop / polyloo: draw each polygon -------------------- */
    int clip_l = clip_left;
    int clip_r = clip_right;
    int clip_t = clip_top;
    int clip_b = clip_bot;
    if (clip_l < 0) clip_l = 0;
    if (clip_r >= W) clip_r = W - 1;
    if (clip_t < 0) clip_t = 0;
    if (clip_b >= H) clip_b = H - 1;

    for (int si = 0; si < sorted_count; si++) {   /* farthest first (painter's) */
        int pi = sorted[si].part_idx;
        int poly_off = (int)vo->part_poly_off[pi];
        if (poly_off + 2 > (int)vo->size) continue;
        const uint8_t *poly_ptr = vo->data + poly_off;

        /* Iterate polygon list for this part */
        int bytes_left = (int)vo->size - poly_off;
        while (bytes_left >= 2) {
            const uint8_t *poly_start = poly_ptr;
            int16_t lines_to_draw = vec_rd16(poly_start);
            if (lines_to_draw < 0) break;  /* end-of-list marker */

            int poly_size = 18 + lines_to_draw * 4;
            if (poly_size <= 0 || poly_size > bytes_left) break;

            poly_ptr   += poly_size;
            bytes_left -= poly_size;

            /* ObjDraw3 encodes polygons as a sliding edge stream.
             * Unique perimeter vertices = lines_to_draw + 1.
             * The next record repeats the first point for closure. */
            int num_verts = lines_to_draw + 1;
            if (num_verts < 3 || num_verts > MAX_POLY_VERTS) continue;

            int vi[MAX_POLY_VERTS];
            int bad_index = 0;
            for (int v = 0; v < num_verts; v++) {
                const uint8_t *vrec = poly_start + 4 + v * 4;
                vi[v] = (int)(uint16_t)vec_rd16(vrec);
                if (vi[v] < 0 || vi[v] >= np) bad_index = 1;
            }
            if (bad_index) continue;

            /* texture_map_index, brightness divisor, pregour live at:
             *   poly + 12 + d0*4, +14 + d0*4, +16 + d0*4 */
            uint16_t preholes_word = (uint16_t)vec_rd16(poly_start + 2);
            const uint8_t *extra = poly_start + 12 + lines_to_draw * 4;
            uint16_t tex_map = 0;
            int shade_div = 1;
            uint16_t pregour_word = 0;
            if (extra + 6 <= vo->data + vo->size) {
                tex_map = (uint16_t)vec_rd16(extra);
                shade_div = (int)vec_rd16(extra + 2);
                pregour_word = (uint16_t)vec_rd16(extra + 4);
            }
            if (shade_div < 0) shade_div = -shade_div;
            if (shade_div == 0) shade_div = 1;
            /* On Amiga the word write lands on adjacent bytes:
             * low byte of preholes -> Holes, low byte of pregour -> Gouraud. */
            int use_holes = ((int)preholes_word & 0x00FF) != 0;
            int use_gouraud = ((int)pregour_word & 0x00FF) != 0;

            PolyVertex in_poly[MAX_CLIP_VERTS];
            for (int v = 0; v < num_verts; v++) {
                const uint8_t *vrec = poly_start + 4 + v * 4;
                const ObjVertex *sv = &world[vi[v]];
                in_poly[v].x = sv->x;
                in_poly[v].y = sv->y;
                in_poly[v].z = sv->z;
                in_poly[v].u = (int32_t)vrec[2] << 16;
                in_poly[v].v = (int32_t)vrec[3] << 16;
                in_poly[v].vb = sv->vb;
            }

            PolyVertex clipped_poly[MAX_CLIP_VERTS];
            int clipped_n = clip_polygon_to_near(in_poly, num_verts, clipped_poly,
                                                 MAX_CLIP_VERTS, ROT_Z_FROM_INT(OBJ_NEAR_Z));
            if (clipped_n < 3) continue;

            int sx[MAX_CLIP_VERTS], sy[MAX_CLIP_VERTS];
            int32_t sz[MAX_CLIP_VERTS];
            int32_t su[MAX_CLIP_VERTS], svt[MAX_CLIP_VERTS];
            int16_t shade_values[MAX_CLIP_VERTS];
            for (int v = 0; v < clipped_n; v++) {
                int32_t wz = clipped_poly[v].z;
                if (wz <= 0) wz = 1;
                sx[v] = (int)renderer_divide_i64_i32((int64_t)clipped_poly[v].x * proj_xs << ROT_Z_FRAC_BITS,wz) + center_x;
                /* AB3D I ObjDraw3.ChipRam.s convtoscr adds fixed #40.
                 * With AB3D2-style look, use the shifted SMIDDLEY-equivalent
                 * center already computed by renderer_draw_display. */
                sy[v] = (int)renderer_divide_i64_i32((int64_t)(clipped_poly[v].y >> WORLD_Y_FRAC_BITS) * proj_ys * RENDER_SCALE
                              << ROT_Z_FRAC_BITS,wz) + center_y;
                sz[v] = ROT_Z_INT(wz);
                su[v] = clipped_poly[v].u;
                svt[v] = clipped_poly[v].v;
                int vb = (int)clipped_poly[v].vb;
                if (vb < 0) vb = 0;
                if (vb > 14) vb = 14;
                shade_values[v] = (int16_t)vb;
            }

            /* Back-face culling – matches Amiga doapoly cross product:
             *   muls (x2-x1),(y0-y1)  →  sub  muls (x0-x1),(y2-y1)  → ble skip
             * i.e. (x2-x1)*(y0-y1) - (x0-x1)*(y2-y1) > 0 is front-facing. */
            int64_t cross = (int64_t)(sx[2] - sx[1]) * (int64_t)(sy[0] - sy[1]) -
                            (int64_t)(sx[0] - sx[1]) * (int64_t)(sy[2] - sy[1]);
            if (cross <= 0) continue;  /* back-facing or degenerate */

            /* ObjDraw3 face brightness:
             *   d1 = (polybright * 8) / shade_div
             *   shade_raw = objBright + 14 - d1
             * polybright is measured in Amiga screen pixels, so normalize for
             * higher render scales to keep similar contrast. */
            /* polybright in ObjDraw3 is measured from projected Amiga-space pixel area.
             * Our projection can use a non-8x horizontal scale (wider FOV/aspect),
             * so normalize with the runtime X scale and fixed Y up-scale. */
            int64_t area_norm = (int64_t)proj_xs * (int64_t)RENDER_SCALE;
            if (area_norm < 1) area_norm = 1;
            int64_t face_den = (int64_t)shade_div * area_norm;
            if (face_den < 1) face_den = 1;
            int face_term = (int)((cross * 8) / face_den);
            int shade_raw = obj_bright_base + 14 - face_term;

            int shade_level = obj_bright_to_level(shade_raw);
            if (poly_textures_ready()) {
                draw_textured_polygon(sx, sy, sz, su, svt, clipped_n,
                                      tex_map, shade_level,
                                      shade_values, use_gouraud, use_holes,
                                      clip_l, clip_r, clip_t, clip_b, pick_value);
            } else {
                uint32_t color = make_poly_color(vect_num, tex_map, shade_level);
                draw_filled_polygon(sx, sy, clipped_n, color,
                                    clip_l, clip_r, clip_t, clip_b, pick_value);
            }
        }
    }
}

static inline uint32_t amiga12_to_argb_local(uint16_t w)
{
    w=renderer_pixel_to_c12(w);
    uint32_t r4 = (uint32_t)((w >> 8) & 0xF);
    uint32_t g4 = (uint32_t)((w >> 4) & 0xF);
    uint32_t b4 = (uint32_t)(w & 0xF);
    return RENDER_RGB_RASTER_PIXEL((r4 * 0x11u << 16) | (g4 * 0x11u << 8) | (b4 * 0x11u));
}

static int poly_textures_ready(void)
{
    return g_poly_tex_maps && g_poly_tex_pal &&
           g_poly_tex_maps_size >= 65536 &&
           g_poly_tex_pal_size >= (15u * 512u);
}

static inline uint8_t poly_texel_at(const uint8_t *texture,size_t bytes,
                                    uint16_t tex_map_word,int u,int v)
{
    size_t uv = ((size_t)(v & 63) << 8) | (size_t)(u & 63);  /* v:high byte, u:low byte */
    size_t tex_off = (uv << 2) + (size_t)tex_map_word;
    if (tex_off >= bytes) tex_off %= bytes;
    return texture[tex_off];
}

static uint8_t sample_poly_texel_index(uint16_t tex_map_word,
                                       int32_t u_fixed, int32_t v_fixed)
{
    if (!poly_textures_ready()) return 0;
    return poly_texel_at(g_poly_tex_maps,g_poly_tex_maps_size,tex_map_word,u_fixed>>16,v_fixed>>16);
}

static uint16_t sample_poly_palette_cw(uint8_t pal_idx, int shade_level)
{
    if (!poly_textures_ready()) return 0;
    if (shade_level < 0) shade_level = 0;
    if (shade_level > 14) shade_level = 14;

    size_t pal_off = (size_t)shade_level * 512u + (size_t)pal_idx * 2u;
    if (pal_off + 1u >= g_poly_tex_pal_size) return 0;
#if (defined(AB3D_DOS) || defined(AB3D_AMIGA)) && defined(AB3D_NATIVE_RGB565)
    return renderer_pixel_from_palette(g_poly_tex_pal+pal_off);
#elif defined(AB3D_NATIVE_RGB565)
    return g_poly_native_palette[pal_off/2];
#endif
    return renderer_pixel_from_be(g_poly_tex_pal+pal_off);
}

static inline int poly_pixel_behind_wall(int x, int y, int32_t z_view)
{
    if (x < 0 || x >= g_renderer.width || y < 0 || y >= g_renderer.height) return 1;
    /* Reuse the exact same wall-span depth query used by billboard sprites. */
    int32_t wall_z = renderer_column_clip_nearest_z_at(x, y);
    if (wall_z > 0 && z_view >= wall_z) return 1;
    return 0;
}


#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
/* At pixel centres the two-dimensional edge equations are integer
 * numerators over twice the triangle area. Step each affine attribute
 * as a quotient plus a positive remainder, avoiding per-pixel divides
 * and soft-float barycentric products. The independent wide rational
 * sampler handles triangles whose coefficients exceed the narrow range. */
typedef struct {
    int32_t value;
    uint32_t remainder;
} PolyRationalValue;

typedef struct {
    int64_t row,dx,dy;
    PolyRationalValue step;
} PolyRationalAxis;

static inline PolyRationalValue poly_floor_quotient(int64_t numerator,int32_t denominator)
{
    int64_t quotient=renderer_divide_i64_i32(numerator,denominator);
    int32_t remainder=(int32_t)(numerator-quotient*denominator);
    if(remainder<0){--quotient;remainder+=denominator;}
    return (PolyRationalValue){(int32_t)quotient,(uint32_t)remainder};
}

static inline int32_t poly_truncate_value(PolyRationalValue value)
{
    return value.value+(value.value<0 && value.remainder!=0);
}

static inline void poly_advance_value(PolyRationalValue *value,PolyRationalValue step,uint32_t denominator)
{
    value->value+=step.value;
    value->remainder+=step.remainder;
    if(value->remainder>=denominator){value->remainder-=denominator;++value->value;}
}

/* For magnified affine attributes, count the pixels before the integer value
 * changes. Positive and negative gradients both use exact rational carries.
 * The resulting run never crosses more than one coordinate boundary. */
static inline unsigned poly_run_length(PolyRationalValue value,PolyRationalValue step,
                                       uint32_t denominator,unsigned remaining)
{
    unsigned run=remaining;
    if(step.value==0) {
        if(step.remainder)run=(denominator-value.remainder-1)/step.remainder+1;
    } else {
        run=value.remainder/(denominator-step.remainder)+1;
    }
    return run<remaining?run:remaining;
}

static inline void poly_advance_run(PolyRationalValue *value,PolyRationalValue step,
                                    uint32_t denominator,unsigned count)
{
    if(step.value==0) {
        value->remainder+=step.remainder*count;
        if(value->remainder>=denominator){value->remainder-=denominator;++value->value;}
    } else {
        uint32_t distance=(denominator-step.remainder)*count;
        if(distance>value->remainder){value->remainder+=denominator;--value->value;}
        value->remainder-=distance;
    }
}

static inline int32_t poly_wall_depth(const ColumnClip *clip,int x,int y)
{
    int32_t wall=0,z=clip->z[x],z2=clip->z2[x];
    if(z>0 && y>=clip->top[x] && y<=clip->bot[x])wall=z;
    if(z2>0 && y>=clip->top2[x] && y<=clip->bot2[x] && (!wall || z2<wall))wall=z2;
    return wall;
}

/* A wall farther away than every vertex cannot hide a pixel of this triangle.
 * Check its clipped rectangle once, so magnified models in front of walls do
 * not need a depth interpolator or two wall-span queries for every pixel. */
static bool poly_wall_may_occlude(const ColumnClip *clip,const int32_t *sz,
                                  int min_x,int max_x,int min_y,int max_y)
{
    if(!clip->top || !clip->bot || !clip->z || !clip->top2 || !clip->bot2 || !clip->z2)return false;
    int32_t farthest=sz[0];
    for(unsigned i=1;i<3;++i)if(sz[i]>farthest)farthest=sz[i];
    for(int x=min_x;x<=max_x;++x) {
        int32_t z=clip->z[x],z2=clip->z2[x];
        if((z>0 && z<=farthest && clip->top[x]<=max_y && clip->bot[x]>=min_y) ||
           (z2>0 && z2<=farthest && clip->top2[x]<=max_y && clip->bot2[x]>=min_y))return true;
    }
    return false;
}

static bool draw_textured_triangle_fixed(RendererPixel *cw,const int *sx,const int *sy,
    const int32_t *sz,const int32_t *u,const int32_t *v,const int16_t *shades,
    int gouraud,int holes,uint16_t tex_map,int shade_level,
    int min_x,int max_x,int min_y,int max_y)
{
    for(unsigned i=0;i<3;++i)
        if(sx[i]<-32768 || sx[i]>32767 || sy[i]<-32768 || sy[i]>32767 ||
           u[i]<-0x1000000 || u[i]>0x1000000 || v[i]<-0x1000000 || v[i]>0x1000000 ||
           sz[i]<0 || sz[i]>32767)return false;
    int32_t dx0=sx[2]-sx[1],dy0=sy[2]-sy[1];
    int32_t dx1=sx[0]-sx[2],dy1=sy[0]-sy[2];
    int64_t area=(int64_t)(sx[1]-sx[0])*(sy[2]-sy[0])-(int64_t)(sx[2]-sx[0])*(sy[1]-sy[0]);
    if(!area)return true;
    int direction=area<0?-1:1;
    int64_t wide_denominator=(area<0?-area:area)*2;
    /* Keep the exact edge tolerance used by the wide integer reference.
     * Both quotient remainders fit in a 32-bit unsigned addition. */
    if(wide_denominator>INT32_MAX)return false;
    int32_t denominator=(int32_t)wide_denominator;
    int32_t minimum=-(denominator/1000000);
    int32_t step_x[3]={-2*dy0*direction,-2*dy1*direction,0};
    int32_t step_y[3]={2*dx0*direction,2*dx1*direction,0};
    step_x[2]=-step_x[0]-step_x[1];step_y[2]=-step_y[0]-step_y[1];
    int64_t initial[3];
    int px=min_x*2+1,py=min_y*2+1;
    initial[0]=((int64_t)(sx[1]*2-px)*dy0-(int64_t)(sy[1]*2-py)*dx0)*direction;
    initial[1]=((int64_t)(sx[2]*2-px)*dy1-(int64_t)(sy[2]*2-py)*dx1)*direction;
    initial[2]=denominator-initial[0]-initial[1];
    int32_t weights[3];
    unsigned width=(unsigned)(max_x-min_x),height=(unsigned)(max_y-min_y);
    for(unsigned i=0;i<3;++i) {
        for(unsigned corner=0;corner<4;++corner) {
            int64_t at=initial[i]+(corner&1?(int64_t)step_x[i]*width:0)+
                (corner&2?(int64_t)step_y[i]*height:0);
            if(at<INT32_MIN/2 || at>INT32_MAX/2)return false;
        }
        weights[i]=(int32_t)initial[i];
    }
    const ColumnClip *clip=&g_renderer.clip;
    const bool has_wall_clip=poly_wall_may_occlude(clip,sz,min_x,max_x,min_y,max_y);
    const unsigned first_axis=has_wall_clip?0:1;
    /* Unclipped model vertices carry whole texel coordinates. For triangles
     * with nonnegative UVs and exact interior coverage, interpolate those
     * texel indices directly instead of stepping a 16.16 coordinate. */
    bool integer_uv=minimum==0;
    int32_t tex_u[3],tex_v[3];
    for(unsigned i=0;i<3;++i) {
        if(u[i]<0 || v[i]<0 || ((u[i]|v[i])&65535))integer_uv=false;
        tex_u[i]=u[i]>>16;tex_v[i]=v[i]>>16;
    }
    int32_t shade_values[3]={0,0,0};
    if(gouraud && shades)for(unsigned i=0;i<3;++i)shade_values[i]=shades[i];
    const int32_t *attributes[4]={sz,integer_uv?tex_u:u,integer_uv?tex_v:v,shade_values};
    PolyRationalAxis axes[4]={0};
    unsigned axis_count=gouraud && shades?4:3;
    if(axis_count==4 && shades[0]==shades[1] && shades[1]==shades[2]) {
        shade_level=shades[0];axis_count=3;
    }
    for(unsigned a=first_axis;a<axis_count;++a) {
        PolyRationalAxis *axis=&axes[a];
        for(unsigned i=0;i<3;++i) {
            axis->row+=(int64_t)weights[i]*attributes[a][i];
            axis->dx+=(int64_t)step_x[i]*attributes[a][i];
            axis->dy+=(int64_t)step_y[i]*attributes[a][i];
        }
        if(a==3)axis->row+=denominator/2;
        int64_t step=renderer_divide_i64_i32(axis->dx,denominator);
        if(step<INT32_MIN/2 || step>INT32_MAX/2)return false;
        axis->step=poly_floor_quotient(axis->dx,denominator);
    }
    /* At four or more pixels per texel/brightness step, division once per
     * run replaces several per-pixel affine and palette operations. */
    bool magnified=integer_uv && width>=8;
    for(unsigned a=1;a<axis_count;++a)
        if(axes[a].dx>denominator/4 || axes[a].dx<-(denominator/4))magnified=false;
    if(shade_level<0)shade_level=0;
    if(shade_level>14)shade_level=14;
    int W=g_renderer.width;
#ifdef AB3D_NATIVE_RGB565
    const uint16_t *palette=(const uint16_t *)(const void *)g_poly_tex_pal;
#endif
    const uint8_t *texture=g_poly_tex_maps;
    size_t tex_bytes=g_poly_tex_maps_size;
    for(int y=min_y;y<=max_y;++y) {
        int first=0,last=(int)width;
        /* Intersect just three half-planes to find the exact horizontal
         * span. No edge tests or attribute setup are needed outside it. */
        for(unsigned i=0;i<3;++i) {
            int32_t w=weights[i]-minimum,step=step_x[i];
            if(step>0 && w<0) {
                int left=(-w+step-1)/step;
                if(left>first)first=left;
            } else if(step<0) {
                if(w<0){last=-1;break;}
                int right=w/-step;
                if(right<last)last=right;
            } else if(!step && w<0){last=-1;break;}
        }
        if(first<=last) {
            PolyRationalValue values[4];
            for(unsigned a=first_axis;a<axis_count;++a)
                values[a]=poly_floor_quotient(axes[a].row+axes[a].dx*first,denominator);
            RendererPixel *out=cw+(size_t)y*W+min_x+first;
            if(magnified) {
                int x=min_x+first;
                unsigned remaining=(unsigned)(last-first+1);
                while(remaining) {
                    unsigned run=poly_run_length(values[1],axes[1].step,(unsigned)denominator,remaining);
                    run=poly_run_length(values[2],axes[2].step,(unsigned)denominator,run);
                    if(axis_count==4)run=poly_run_length(values[3],axes[3].step,(unsigned)denominator,run);
                    unsigned texel=poly_texel_at(texture,tex_bytes,tex_map,values[1].value,values[2].value);
                    int shading=axis_count==4?values[3].value:shade_level;
                    if(shading<0)shading=0;
                    if(shading>14)shading=14;
#ifdef AB3D_NATIVE_RGB565
                    RendererPixel color=palette[shading*256+texel];
#else
                    RendererPixel color=(RendererPixel)sample_poly_palette_cw((uint8_t)texel,shading);
#endif
                    if(has_wall_clip) {
                        /* Occlusion still uses the exact depth at each pixel. */
                        for(unsigned i=0;i<run;++i) {
                            if(!holes || texel) {
                                int32_t wall=poly_wall_depth(clip,x+(int)i,y);
                                if(wall<=0 || values[0].value<wall)out[i]=color;
                            }
                            poly_advance_value(&values[0],axes[0].step,(unsigned)denominator);
                        }
                    } else if(!holes || texel) {
                        for(unsigned i=0;i<run;++i)out[i]=color;
                    }
                    poly_advance_run(&values[1],axes[1].step,(unsigned)denominator,run);
                    poly_advance_run(&values[2],axes[2].step,(unsigned)denominator,run);
                    if(axis_count==4)poly_advance_run(&values[3],axes[3].step,(unsigned)denominator,run);
                    x+=(int)run;out+=run;remaining-=run;
                }
            } else {
                for(int x=min_x+first;x<=min_x+last;++x,++out) {
                    int32_t depth=has_wall_clip?poly_truncate_value(values[0]):0;
                    int ui=integer_uv?values[1].value:poly_truncate_value(values[1])>>16;
                    int vi=integer_uv?values[2].value:poly_truncate_value(values[2])>>16;
                    int shading=axis_count==4?poly_truncate_value(values[3]):shade_level;
                    int32_t wall=has_wall_clip?poly_wall_depth(clip,x,y):0;
                    if(wall<=0 || depth<wall) {
                        unsigned texel=poly_texel_at(texture,tex_bytes,tex_map,ui,vi);
                        if(!holes || texel) {
                            if(shading<0)shading=0;
                            if(shading>14)shading=14;
#ifdef AB3D_NATIVE_RGB565
                            *out=palette[shading*256+texel];
#else
                            *out=(RendererPixel)sample_poly_palette_cw((uint8_t)texel,shading);
#endif
                        }
                    }
                    if(has_wall_clip)poly_advance_value(&values[0],axes[0].step,(unsigned)denominator);
                    poly_advance_value(&values[1],axes[1].step,(unsigned)denominator);
                    poly_advance_value(&values[2],axes[2].step,(unsigned)denominator);
                    if(axis_count==4)poly_advance_value(&values[3],axes[3].step,(unsigned)denominator);
                }
            }
        }
        for(unsigned i=0;i<3;++i)weights[i]+=step_y[i];
        for(unsigned a=first_axis;a<axis_count;++a)axes[a].row+=axes[a].dy;
    }
    return true;
}
#endif

static void draw_textured_triangle(const int *sx, const int *sy,
                                   const int32_t *sz, const int32_t *u, const int32_t *v,
                                   const int16_t *shade_values,
                                   int use_gouraud, int use_holes,
                                   uint16_t tex_map_word, int shade_level,
                                   int clip_left, int clip_right,
                                   int clip_top, int clip_bot, uint32_t pick_value)
{
    uint32_t *rgb = renderer_get_active_rgb_target();
    RendererPixel *cw = renderer_get_active_cw_target();
    uint32_t *pick_graphic = renderer_get_graphic_pick_target();
    if (!cw || (renderer_get_rgb_raster_expand() && !rgb)) return;

    int min_x = sx[0], max_x = sx[0];
    int min_y = sy[0], max_y = sy[0];
    for (int i = 1; i < 3; i++) {
        if (sx[i] < min_x) min_x = sx[i];
        if (sx[i] > max_x) max_x = sx[i];
        if (sy[i] < min_y) min_y = sy[i];
        if (sy[i] > max_y) max_y = sy[i];
    }
    if (min_x < clip_left) min_x = clip_left;
    if (max_x > clip_right) max_x = clip_right;
    if (min_y < clip_top) min_y = clip_top;
    if (max_y > clip_bot) max_y = clip_bot;
    if (min_x > max_x || min_y > max_y) return;

#ifdef AB3D_AMIGA
    RendererPixel *amiga_reference=NULL,*amiga_target=cw;
    if(!renderer_get_rgb_raster_expand() && !pick_graphic && !AB3D_CW_COL_MAJOR &&
       min_x>=0 && min_y>=0 && max_x<g_renderer.width && max_y<g_renderer.height) {
        if(amiga_verify_native_polygons) {
            size_t bytes=(size_t)g_renderer.width*g_renderer.height*sizeof *cw;
            if(bytes>amiga_poly_verify_capacity) {
                ab3d_aligned_free(amiga_poly_verify_buffer);
                amiga_poly_verify_buffer=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,bytes);
                if(!amiga_poly_verify_buffer){fprintf(stderr,"Native polygon verification allocation failed\n");exit(1);}
                amiga_poly_verify_capacity=bytes;
            }
            for(int y=min_y;y<=max_y;++y)
                memcpy(amiga_poly_verify_buffer+(size_t)y*g_renderer.width+min_x,
                       cw+(size_t)y*g_renderer.width+min_x,(max_x-min_x+1)*sizeof *cw);
            amiga_reference=amiga_poly_verify_buffer;
        }
        if(draw_textured_triangle_fixed(cw,sx,sy,sz,u,v,shade_values,use_gouraud,use_holes,
                                      tex_map_word,shade_level,min_x,max_x,min_y,max_y)) {
            ++amiga_native_poly_fast;
            if(!amiga_reference)return;
            cw=amiga_reference;
        } else amiga_reference=NULL;
    }
#elif defined(AB3D_DOS)
    if(!renderer_get_rgb_raster_expand() && !pick_graphic && !AB3D_CW_COL_MAJOR &&
       min_x>=0 && min_y>=0 && max_x<g_renderer.width && max_y<g_renderer.height &&
       draw_textured_triangle_fixed(cw,sx,sy,sz,u,v,shade_values,use_gouraud,use_holes,
                                  tex_map_word,shade_level,min_x,max_x,min_y,max_y))return;
#endif

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    RendererTriangle triangle;
    if(!renderer_triangle_init(&triangle,sx,sy))return;
    int32_t vertex_shades[3]={0,0,0};
    if(shade_values)for(int i=0;i<3;i++)vertex_shades[i]=shade_values[i];
#else
    double x0 = (double)sx[0], y0 = (double)sy[0];
    double x1 = (double)sx[1], y1 = (double)sy[1];
    double x2 = (double)sx[2], y2 = (double)sy[2];
    double area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    if (area == 0.0) return;

    double inv_area = 1.0 / area;
#endif
    int W = g_renderer.width;
    int H = g_renderer.height;

    for (int y = min_y; y <= max_y; y++) {
        uint32_t *row = rgb ? rgb + (size_t)y * W : NULL;
#if !defined(AB3D_DOS) && !defined(AB3D_AMIGA)
        double py = (double)y + 0.5;
#endif
        for (int x = min_x; x <= max_x; x++) {
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
            int64_t weights[3];
            if(!renderer_triangle_weights(&triangle,x,y,weights))continue;
            int32_t zf=renderer_triangle_attribute(&triangle,weights,sz,0);
#else
            double px = (double)x + 0.5;
            double w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv_area;
            double w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv_area;
            double w2 = 1.0 - w0 - w1;
            if (w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6) continue;

            int32_t zf = (int32_t)(w0 * (double)sz[0] + w1 * (double)sz[1] + w2 * (double)sz[2]);
#endif
            if (poly_pixel_behind_wall(x, y, zf)) continue;
            /* Amiga doapoly is painter/stream ordered only: no per-pixel object z-buffer. */
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
            int32_t uf=renderer_triangle_attribute(&triangle,weights,u,0);
            int32_t vf=renderer_triangle_attribute(&triangle,weights,v,0);
#else
            int32_t uf = (int32_t)(w0 * (double)u[0] + w1 * (double)u[1] + w2 * (double)u[2]);
            int32_t vf = (int32_t)(w0 * (double)v[0] + w1 * (double)v[1] + w2 * (double)v[2]);
#endif
            uint8_t pal_idx = sample_poly_texel_index(tex_map_word, uf, vf);
            if (use_holes && pal_idx == 0) continue;
            int pixel_shade = shade_level;
            if (use_gouraud && shade_values) {
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
                pixel_shade=renderer_triangle_attribute(&triangle,weights,vertex_shades,1);
#else
                double shade_f = w0 * (double)shade_values[0] +
                                 w1 * (double)shade_values[1] +
                                 w2 * (double)shade_values[2];
                pixel_shade = (int)(shade_f + 0.5);
#endif
                if (pixel_shade < 0) pixel_shade = 0;
                if (pixel_shade > 14) pixel_shade = 14;
            }
            uint16_t pal_cw = sample_poly_palette_cw(pal_idx, pixel_shade);
            if (renderer_get_rgb_raster_expand())
                row[x] = amiga12_to_argb_local(pal_cw);
            poly_cw_store_xy(cw, x, y, W, H, pal_cw);
            if (pick_graphic) pick_graphic[(size_t)y * W + x] = pick_value;
        }
    }
#ifdef AB3D_AMIGA
    if(amiga_reference) {
        for(int y=min_y;y<=max_y;++y)
            if(memcmp(amiga_reference+(size_t)y*W+min_x,
                      amiga_target+(size_t)y*W+min_x,(max_x-min_x+1)*sizeof *cw)) {
                fprintf(stderr,"Native polygon pixel mismatch at row %d, columns %d-%d\n",y,min_x,max_x);
                exit(1);
            }
        ++amiga_native_poly_verified;
    }
#endif
}

static void draw_textured_polygon(const int *sx, const int *sy,
                                  const int32_t *sz,
                                  const int32_t *u, const int32_t *v,
                                  int n, uint16_t tex_map_word, int shade_level,
                                  const int16_t *shade_values,
                                  int use_gouraud, int use_holes,
                                  int clip_left, int clip_right,
                                  int clip_top, int clip_bot, uint32_t pick_value)
{
    if (n < 3) return;

    int tsx[3], tsy[3];
    int32_t tz[3];
    int32_t tu[3], tv[3];
    int16_t tshade[3];
    for (int i = 1; i < n - 1; i++) {
        tsx[0] = sx[0];  tsy[0] = sy[0];
        tsx[1] = sx[i];  tsy[1] = sy[i];
        tsx[2] = sx[i + 1]; tsy[2] = sy[i + 1];

        tz[0] = sz[0];
        tz[1] = sz[i];
        tz[2] = sz[i + 1];
        tu[0] = u[0];  tv[0] = v[0];
        tu[1] = u[i];  tv[1] = v[i];
        tu[2] = u[i + 1]; tv[2] = v[i + 1];
        if (shade_values) {
            tshade[0] = shade_values[0];
            tshade[1] = shade_values[i];
            tshade[2] = shade_values[i + 1];
        } else {
            tshade[0] = tshade[1] = tshade[2] = (int16_t)shade_level;
        }

        draw_textured_triangle(tsx, tsy, tz, tu, tv,
                               tshade, use_gouraud, use_holes,
                               tex_map_word, shade_level,
                               clip_left, clip_right, clip_top, clip_bot, pick_value);
    }
}

static PolyVertex intersect_near_plane(const PolyVertex *a, const PolyVertex *b,
                                       int32_t near_z)
{
    PolyVertex out = *a;
    int64_t dz = (int64_t)b->z - (int64_t)a->z;
    if (dz == 0) {
        out.z = near_z;
        return out;
    }

    int64_t num = (int64_t)near_z - (int64_t)a->z;
    out.x = a->x + (int32_t)(((int64_t)(b->x - a->x) * num) / dz);
    out.y = a->y + (int32_t)(((int64_t)(b->y - a->y) * num) / dz);
    out.z = near_z;
    out.u = a->u + (int32_t)(((int64_t)(b->u - a->u) * num) / dz);
    out.v = a->v + (int32_t)(((int64_t)(b->v - a->v) * num) / dz);
    out.vb = (int16_t)(a->vb + (int32_t)(((int64_t)(b->vb - a->vb) * num) / dz));
    return out;
}

static int clip_polygon_to_near(const PolyVertex *in, int in_count,
                                PolyVertex *out, int max_out, int32_t near_z)
{
    if (!in || !out || in_count < 3 || max_out < 3) return 0;

    int out_count = 0;
    for (int i = 0; i < in_count; i++) {
        const PolyVertex *s = &in[i];
        const PolyVertex *e = &in[(i + 1) % in_count];
        int s_in = (s->z >= near_z);
        int e_in = (e->z >= near_z);

        if (s_in && e_in) {
            if (out_count >= max_out) return 0;
            out[out_count++] = *e;
        } else if (s_in && !e_in) {
            if (out_count >= max_out) return 0;
            out[out_count++] = intersect_near_plane(s, e, near_z);
        } else if (!s_in && e_in) {
            if (out_count + 1 >= max_out) return 0;
            out[out_count++] = intersect_near_plane(s, e, near_z);
            out[out_count++] = *e;
        }
    }

    return out_count;
}
