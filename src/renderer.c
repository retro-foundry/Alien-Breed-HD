/*
 * Alien Breed 3D I - PC Port
 * renderer.c - Software 3D renderer (chunky buffer)
 *
 * Translated from: AB3DI.s DrawDisplay (lines 3395-3693),
 *                  WallRoutine3.ChipMem.s, ObjDraw3.ChipRam.s
 *
 * The renderer draws color words (native RGB565 on DOS) and optional ARGB.
 * Desktop builds also write byte-sized diagnostic tags; DOS omits those.
 *
 * The rendering pipeline:
 *   1. Clear framebuffer
 *   2. Compute view transform (sin/cos from angpos)
 *   3. Sky on open ceilings is drawn during zone rendering
 *      (backdrop zones + synthesized hole fill), not as a full-screen pre-pass
 *   4. RotateLevelPts: transform level vertices to view space
 *   5. RotateObjectPts: transform object positions to view space
 *   6. For each zone (back-to-front from OrderZones):
 *      a. Set left/right clip from LEVELCLIPSZ
 *      b. Determine split (upper/lower room)
 *      c. DoThisRoom: iterate zone graph data, dispatch:
 *         - Walls  -> column-by-column textured drawing
 *         - Floors -> span-based textured drawing
 *         - Objects -> scaled sprite drawing
 *   7. Draw gun overlay
 *   8. Resolve underwater tint over the completed view
 *   9. Swap buffers
 */

#include "renderer.h"
#include "logging.h"
#include "renderer_limits.h"
#include "renderer_fixed.h"
#include "sprite_format.h"
#include "water_format.h"
#include "renderer_objects.h"
#ifdef AB3D_DOS
#include "platform_dos.h"
#include "raster_dos.h"
#define raster_floor_edges_init dos_raster_floor_edges_init
#define raster_floor_edge dos_raster_floor_edge
#elif defined(AB3D_AMIGA)
#include "amiga_platform.h"
#include "amiga_raster.h"
#define raster_floor_edges_init amiga_raster_floor_edges_init
#define raster_floor_edge amiga_raster_floor_edge
#endif
#include "renderer_alloc.h"
#include "renderer_3dobj.h"
#include "level.h"
#include "math_tables.h"
#include "game_data.h"
#include "game_types.h"
#include "visibility.h"
#include "audio.h"
#include <SDL.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <limits.h>
#include <math.h>

#if defined(__SSE2__) || (defined(_MSC_VER) && (defined(_M_AMD64) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)))
#include <emmintrin.h>
#define AB3D_HAVE_SSE2 1
#else
#define AB3D_HAVE_SSE2 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define AB3D_PREFETCH_READ(p)  __builtin_prefetch((p), 0, 0)
#define AB3D_PREFETCH_WRITE(p) __builtin_prefetch((p), 1, 0)
#elif AB3D_HAVE_SSE2
#include <xmmintrin.h>
#define AB3D_PREFETCH_READ(p)  _mm_prefetch((const char *)(p), _MM_HINT_T0)
#define AB3D_PREFETCH_WRITE(p) _mm_prefetch((const char *)(p), _MM_HINT_T1)
#else
#define AB3D_PREFETCH_READ(p)  ((void)0)
#define AB3D_PREFETCH_WRITE(p) ((void)0)
#endif

/* Non-temporal uint16_t store: bypasses L1/L2 cache on write to avoid polluting
 * the cache hierarchy with strided column-major cw_buffer writes (960KB, exceeds L2).
 * Caller must issue _mm_sfence() before the buffer is read back.
 * Clang: __builtin_nontemporal_store generates per-target optimal code.
 * GCC/MSVC: use plain assignment for 16-bit stores
 * (removing the cw prefetch hints still reduces fetch pressure). */
#if defined(__clang__)
#define AB3D_NT_STORE_PIXEL(ptr, val) __builtin_nontemporal_store((RendererPixel)(val), (RendererPixel *)(ptr))
#else
#define AB3D_NT_STORE_PIXEL(ptr, val) (*(ptr) = (RendererPixel)(val))
#endif

#if AB3D_HAVE_SSE2
#define AB3D_NT_STORE_FENCE() _mm_sfence()
#else
#define AB3D_NT_STORE_FENCE() ((void)0)
#endif

#if defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER)
#define AB3D_RESTRICT __restrict
#else
#define AB3D_RESTRICT
#endif

#ifndef AB3D_CW_COL_MAJOR
#define AB3D_CW_COL_MAJOR 0
#endif

#ifndef AB3D_ENABLE_FLOOR_COL_FAST
#define AB3D_ENABLE_FLOOR_COL_FAST 0
#endif

/* Experimental edge-derived column bounds can under-cover some floor polys.
 * Keep this off by default until bounds generation is fully robust. */
#ifndef AB3D_FLOOR_FAST_USE_EDGE_BOUNDS
#define AB3D_FLOOR_FAST_USE_EDGE_BOUNDS 0
#endif

/* Ceiling in floor-column fast path is currently experimental; keep disabled by
 * default because broad scenes regress despite higher fast coverage. */
#ifndef AB3D_FLOOR_COL_FAST_INCLUDE_CEILING
#define AB3D_FLOOR_COL_FAST_INCLUDE_CEILING 0
#endif

static inline size_t renderer_cw_index_xy(int x, int y, int width, int height)
{
#if AB3D_CW_COL_MAJOR
    (void)width;
    return (size_t)x * (size_t)height + (size_t)y;
#else
    (void)height;
    return (size_t)y * (size_t)width + (size_t)x;
#endif
}

static inline size_t renderer_cw_step_y(int width)
{
#if AB3D_CW_COL_MAJOR
    (void)width;
    return 1u;
#else
    return (size_t)width;
#endif
}

static inline size_t renderer_cw_step_x(int height)
{
#if AB3D_CW_COL_MAJOR
    return (size_t)height;
#else
    (void)height;
    return 1u;
#endif
}

static inline uint16_t renderer_cw_load_xy(const RendererPixel *cw, int x, int y, int width, int height)
{
    return cw[renderer_cw_index_xy(x, y, width, height)];
}

static inline void renderer_cw_store_xy(RendererPixel *cw, int x, int y, int width, int height, uint16_t v)
{
    cw[renderer_cw_index_xy(x, y, width, height)] = v;
}

#if defined(__clang__) || defined(__GNUC__)
#define AB3D_ATTR_UNUSED __attribute__((unused))
#else
#define AB3D_ATTR_UNUSED
#endif

#if defined(_MSC_VER)
#define AB3D_CACHELINE_ALIGN __declspec(align(64))
#elif defined(__GNUC__) || defined(__clang__)
#define AB3D_CACHELINE_ALIGN __attribute__((aligned(64)))
#else
#define AB3D_CACHELINE_ALIGN
#endif

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
/* One DOS render/game thread: no TLS templates or emulated TLS heap blocks. */
#define AB3D_THREAD_LOCAL
#elif defined(_MSC_VER)
#define AB3D_THREAD_LOCAL __declspec(thread)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define AB3D_THREAD_LOCAL _Thread_local
#elif defined(__GNUC__) || defined(__clang__)
#define AB3D_THREAD_LOCAL __thread
#else
#define AB3D_THREAD_LOCAL
#endif

/* Only desktop tracing consumes pixel tags. DOS draws directly to RGB565;
 * compile out tag stores and pointer arithmetic, including post-increments. */
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
#define RENDER_TAGS_ENABLED 0
#define RENDER_TAG_STORE(dst, value) ((void)0)
#define RENDER_TAG_FILL(dst, value, count) ((void)0)
#define RENDER_TAG_OFFSET(base, offset) ((uint8_t *)NULL)
#define RENDER_TAG_ADVANCE(ptr, count) ((void)0)
#define RENDER_TAG_PREFETCH(ptr) ((void)0)
#else
/* Direct diagnostic raster calls retain tags; ordinary display frames enable
 * them only when a tracing/debug consumer needs this separate byte buffer. */
static int g_render_tags_active = 1;
#define RENDER_TAGS_ENABLED 1
#define RENDER_TAG_STORE(dst, value) \
    do { if (g_render_tags_active) (dst) = (value); } while (0)
#define RENDER_TAG_FILL(dst, value, count) \
    do { if (g_render_tags_active) memset((dst), (value), (count)); } while (0)
#define RENDER_TAG_OFFSET(base, offset) ((base) + (offset))
#define RENDER_TAG_ADVANCE(ptr, count) \
    do { if (g_render_tags_active) (ptr) += (count); } while (0)
#define RENDER_TAG_PREFETCH(ptr) \
    do { if (g_render_tags_active) AB3D_PREFETCH_WRITE(ptr); } while (0)
#endif

/* Sprite row caches for renderer_draw_sprite_ctx hot path (per-thread). */
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
static int *g_sprite_src_row_lut;
static uint32_t *g_dos_sky_offsets;
static uint8_t *g_dos_gun_columns;
static int g_dos_sky_offsets_valid;
#else
static AB3D_THREAD_LOCAL int g_sprite_src_row_lut[RENDER_INTERNAL_MAX_DIM];
#endif
static AB3D_THREAD_LOCAL uint8_t g_sprite_col_texel_lut[256];

/* Floor/ceiling UV step per pixel: d1>>FLOOR_STEP_SHIFT (same at any width so texture scale is correct). */
#define FLOOR_STEP_SHIFT  (6 + RENDER_SCALE_LOG2)  /* d1>>9 at RENDER_SCALE=8 */
/* Camera UV scale in fixed-point, matching Amiga sxoff/szoff setup in pastsides:
 * xoff/zoff words are promoted to 16.16 before entering pastfloorbright. */
#define FLOOR_CAM_UV_SCALE  65536  /* 1<<16 */
/* Floor distance uses one reciprocal lookup per screen-row distance instead of
 * redoing the same divide in every floor span setup. */
#define FLOOR_ROW_RECIP_SHIFT 24
/* Strict Amiga parity: no extra edge expansion beyond geometry rasterization. */
#define FLOOR_EDGE_EXTRA  0
#define CEILING_EDGE_EXTRA 0
#define PORTAL_EDGE_EXTRA 0
/* AB3DI itsachunkyfloor does `sub.w #12,topclip` before itsafloordraw.
 * Scale to current render resolution. */
#define CHUNKY_TOPCLIP_BIAS  (12 * RENDER_SCALE)
/* Minimum z in view space; vertices behind this are clipped. Used for walls and floor polygons. */
#define RENDERER_NEAR_PLANE 3
/* Amiga BitMapObj path uses cmp.w #50,d1 ; ble objbehind.
 * Keep this near cutoff for billboards so close sprites don't over-scale. */
#define SPRITE_NEAR_CLIP_Z 50
/* Reference Z used to project two-level zone split height to screen Y. */
#define TWO_LEVEL_SPLIT_REF_Z 400

/* -----------------------------------------------------------------------
 * Global renderer state
 * ----------------------------------------------------------------------- */
RendererState g_renderer;
#ifdef AB3D_DOS_INDEXED
static RendererPixel *indexed_wall_palettes[MAX_WALL_TILES];
#endif
#ifdef AB3D_DOS
/* DOS draws synchronously; scratch follows the framebuffer width. */
static DosWallColumn *g_dos_wall_columns;
static int g_dos_buffer_width, g_dos_buffer_height;
#endif
/* When zero (default), raster skips redundant ARGB writes; display unpacks from cw_buffer. */
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
static const int g_renderer_rgb_raster_expand = 0;
#else
static int g_renderer_rgb_raster_expand = 0;
#endif
/* Set by display.c when the GL weapon/tint post-pass will handle gun+tint this frame. */
static int s_weapon_post_gl_active = 0;
#ifdef AB3D_AMIGA
static uint16_t *amiga_gun_pixels;
typedef struct { uint16_t x, y, count; } AmigaGunRun;
typedef struct {
    AmigaGunRun *runs;
    unsigned count;
} AmigaGunFrame;
static AmigaGunFrame amiga_gun_frames[32];
static AmigaGunRun *amiga_gun_runs;
static unsigned amiga_gun_run_count;
static int amiga_gun_width, amiga_gun_height, amiga_gun_slot = -1;
static const uint8_t *amiga_gun_wad;
static void renderer_amiga_release_gun_frames(void);
#endif
#if defined(AB3D_DOS) && (defined(AB3D_NATIVE_RGB565) || defined(AB3D_DOS_INDEXED))
#ifdef AB3D_NATIVE_RGB565
static RendererPixel g_dos_gun_palette[32];
#define DOS_GUN_CACHE_KEY 0
#else
#define DOS_GUN_CACHE_KEY DOS_PIXEL_KEY
#endif
static SDL_Rect g_dos_gun_crops[32];
static uint8_t *g_dos_gun_pixels;
static size_t g_dos_gun_capacity;
static unsigned char g_dos_gun_empty[32];
static int g_dos_gun_width,g_dos_gun_height,g_dos_gun_cached_slot=-1;
static void renderer_dos_invalidate_gun_cache(void)
{
    g_dos_gun_cached_slot=-1;
}
void renderer_dos_release_gun_frames(void)
{
    renderer_dos_invalidate_gun_cache();
    free(g_dos_gun_pixels);g_dos_gun_pixels=NULL;
    g_dos_gun_capacity=0;
    g_dos_gun_width=g_dos_gun_height=0;
    memset(g_dos_gun_empty,0,sizeof(g_dos_gun_empty));
}
#endif
static int s_gl_water_tint_post_active = 0;
/* Offscreen picking buffers (front/back swap with render buffers each frame). */
#define RENDERER_PICK_ZONE_NONE 0xFFFFu
static uint16_t *g_pick_zone_buffer = NULL;
static uint16_t *g_pick_zone_back_buffer = NULL;
static uint8_t *g_pick_player_buffer = NULL;
static uint8_t *g_pick_player_back_buffer = NULL;
static uint32_t *g_pick_graphic_buffer = NULL;
static uint32_t *g_pick_graphic_back_buffer = NULL;
static int g_pick_graphic_enabled = 0;
#define RENDERER_PICK_OBJECT_TAG 0x80000000u
/* Picking is one-shot on demand (F2): armed -> captured on next frame only. */
static int g_pick_capture_armed = 0;
static int g_pick_capture_active = 0;
static int g_pick_last_frame_valid = 0;
/* Set per-frame in renderer_draw_display; hot paths read it via RenderSliceContext. */
static int g_renderer_profile_collect_stats = 0;

typedef struct {
    int16_t left;
    int16_t top;
    int16_t right;
    int16_t bot;
    int16_t center_x;
    uint8_t is_spill;
} RendererDebugSpillSpriteRect;

#define RENDERER_DEBUG_SPILL_SPRITE_RECTS_MAX 8192
static RendererDebugSpillSpriteRect *g_debug_spill_sprite_rects;
static int g_debug_spill_sprite_rect_count = 0;
static uint64_t g_debug_spill_zone_log_sig = 0;
static int g_debug_spill_zone_log_valid = 0;

void renderer_set_weapon_post_gl_active(int active) { s_weapon_post_gl_active = active; }
void renderer_set_gl_water_tint_post_active(int active) { s_gl_water_tint_post_active = active; }
int8_t renderer_get_last_fill_screen_water(void) { return g_renderer.last_fill_screen_water; }

#define RASTER_PUT_PP(pp, val) do { \
    if (*(pp)) { \
        if (g_renderer_rgb_raster_expand) *(*(pp)) = (val); \
        (*(pp))++; \
    } \
} while (0)

/* Horizontal projection reference width (effective logical width used for X projection). */
static int g_proj_base_width = RENDER_DEFAULT_WIDTH;
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
static uint32_t *g_floor_row_abs_recip_fp;
#else
static uint32_t g_floor_row_abs_recip_fp[RENDER_INTERNAL_MAX_DIM + 1];
#endif
static int g_floor_row_abs_recip_limit = 0;

static inline int renderer_clamp_base_width(int w)
{
    if (w < 96) w = 96;
    if (w > RENDER_INTERNAL_MAX_DIM) w = RENDER_INTERNAL_MAX_DIM;
    return w;
}

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
typedef uint32_t RendererInterpAlpha;
#else
typedef float RendererInterpAlpha;
#endif

static inline RendererInterpAlpha renderer_clamp_interp_alpha(RendererInterpAlpha alpha)
{
#if !defined(AB3D_DOS) && !defined(AB3D_AMIGA)
    if (alpha < 0.0f) return 0.0f;
    if (alpha > 1.0f) return 1.0f;
#endif
    return alpha;
}

static inline int32_t renderer_interp_i32(int32_t from, int32_t to, RendererInterpAlpha alpha)
{
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    return renderer_interp_fixed_i32(from,to,alpha);
#else
    double value = (double)from + ((double)to - (double)from) * (double)alpha;
    if (value > (double)INT_MAX) return INT_MAX;
    if (value < (double)INT_MIN) return INT_MIN;
    return (int32_t)value;
#endif
}

static inline int16_t renderer_interp_angle(int16_t from, int16_t to, RendererInterpAlpha alpha)
{
    int32_t a0 = (int32_t)from & ANGLE_MASK;
    int32_t a1 = (int32_t)to & ANGLE_MASK;
    int32_t delta = a1 - a0;
    if (delta > ANGLE_180) delta -= ANGLE_FULL;
    else if (delta < -ANGLE_180) delta += ANGLE_FULL;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    return (int16_t)((a0+renderer_interp_fixed_delta_i32(delta,alpha))&ANGLE_MASK);
#else
    return (int16_t)((a0 + (int32_t)((double)delta * (double)alpha)) & ANGLE_MASK);
#endif
}

/* Preserve the Amiga large-screen source shape. ScreenSetup.s builds 80 logical
 * rows three scanlines apart, and AB3DI.s scrnTab maps 96 logical columns with
 * the same 3x expansion. Wider render targets therefore add side view instead
 * of stretching the original 96x80 projection. */
static inline int renderer_proj_effective_base_width_from_dims(int w, int h)
{
    if (w < 1) w = 1;
    if (h < 1) h = 1;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    static int cached_w = -1, cached_h = -1, cached_base;
    if (w == cached_w && h == cached_h) return cached_base;
    cached_w = w; cached_h = h;
#endif
    {
        int64_t scaled = renderer_divide_i64_i32((int64_t)w * RENDER_DEFAULT_HEIGHT + h / 2, h);
        if (scaled < 1) scaled = 1;
        if (scaled > INT_MAX) scaled = INT_MAX;
        w = (int)scaled;
    }
    w = renderer_clamp_base_width(w);
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    cached_base = w;
#endif
    return w;
}

static inline int renderer_proj_effective_base_width_from_state(const GameState *state)
{
    int w = RENDER_DEFAULT_WIDTH;
    int h = RENDER_DEFAULT_HEIGHT;
    if (state) {
        w = (int)state->cfg_render_width;
        h = (int)state->cfg_render_height;
    }
    return renderer_proj_effective_base_width_from_dims(w, h);
}

static inline int renderer_proj_x_scale_px_for_state(const RendererState *r, const GameState *state)
{
    int base_w = RENDER_DEFAULT_WIDTH;
    if (state) base_w = renderer_proj_effective_base_width_from_state(state);
    else base_w = renderer_clamp_base_width(g_proj_base_width);
    int cur_w = (r && r->width > 0) ? r->width : base_w;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    static int cached_w = -1, cached_base = -1, cached_scale;
    if (cur_w == cached_w && base_w == cached_base) return cached_scale;
#endif
    int64_t s = renderer_divide_i64_i32((int64_t)RENDER_SCALE * cur_w + base_w / 2, base_w);
    if (s < 1) s = 1;
    if (s > INT_MAX) s = INT_MAX;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    cached_w = cur_w; cached_base = base_w; cached_scale = (int)s;
#endif
    return (int)s;
}

static inline int64_t renderer_proj_x_scale_fp16_for_state(const RendererState *r, const GameState *state)
{
    int base_w = RENDER_DEFAULT_WIDTH;
    if (state) base_w = renderer_proj_effective_base_width_from_state(state);
    else base_w = renderer_clamp_base_width(g_proj_base_width);
    int cur_w = (r && r->width > 0) ? r->width : base_w;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    static int cached_w = -1, cached_base = -1;
    static int64_t cached_scale;
    if (cur_w == cached_w && base_w == cached_base) return cached_scale;
#endif
    int64_t s = renderer_divide_i64_i32((int64_t)RENDER_SCALE * cur_w * 65536, base_w);
    if (s < (1LL << 16)) s = (1LL << 16);
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    cached_w = cur_w; cached_base = base_w; cached_scale = s;
#endif
    return s;
}

/* Horizontal focal scale in internal-render pixels.
 * Keeps output FOV stable when supersampling changes internal width. */
static inline int renderer_proj_x_scale_px(void)
{
    return renderer_proj_x_scale_px_for_state(&g_renderer, NULL);
}

static inline int64_t renderer_sprite_scale_x_fp16_for_state(const RendererState *r, const GameState *state)
{
    return 128 * renderer_proj_x_scale_fp16_for_state(r, state);
}

#define RENDERER_MAX_ZONE_ORDER 256

typedef struct {
    int16_t top_clip;
    int16_t bot_clip;
    int16_t wall_top_clip;
    int16_t wall_bot_clip;
    uint8_t valid;
} RendererZoneSectionClip;

typedef struct {
    int count;
    int16_t index_by_zone_id[RENDERER_MAX_ZONE_ORDER];
    int16_t zone_ids[RENDERER_MAX_ZONE_ORDER];
    int16_t left_px[RENDERER_MAX_ZONE_ORDER];
    int16_t right_px[RENDERER_MAX_ZONE_ORDER];
    uint8_t valid[RENDERER_MAX_ZONE_ORDER];
    uint8_t draw_upper_first[RENDERER_MAX_ZONE_ORDER];
    RendererZoneSectionClip lower_clip[RENDERER_MAX_ZONE_ORDER];
    RendererZoneSectionClip upper_clip[RENDERER_MAX_ZONE_ORDER];
} RendererWorldZonePrepass;

typedef struct {
    uint64_t wall_segments;
    uint64_t wall_columns;
    uint64_t wall_pixels_core;
    uint64_t wall_pixels_side_ext;
    uint64_t wall_pixels_cap_ext;
    uint64_t ticks_wall;
    uint64_t floor_spans;
    uint64_t floor_pixels;
    uint64_t floor_fast_spans;
    uint64_t floor_fast_pixels;
    uint64_t water_pixels;
    uint64_t ticks_floor;
    uint64_t ticks_water;
    uint64_t sprite_calls;
    uint64_t sprite_columns;
    uint64_t sprite_pixels_visible;
    uint64_t sprite_pixels_wall_occluded;
    uint64_t sprite_pixels_spill_occluded;
    uint64_t sprite_pixels_tested;
    uint64_t sprite_pixels_drawn;
    uint64_t ticks_sprite;
    uint64_t ticks_objects;
    uint64_t ticks_backdrop;
    uint64_t ticks_floor_geometry;
    uint64_t ticks_object_select;
    uint64_t ticks_occluder;
    uint64_t ticks_wall_kernel;
    uint64_t ticks_wall_rows;
} RendererWorkloadStats;

#define RENDERER_F2_MAX_SPRITE_LOG_ENTRIES 768
#define RENDERER_F2_MAX_ZONE_LIST          64

enum {
    RENDERER_F2_SPRITE_SOURCE_OBJECT = 0,
    RENDERER_F2_SPRITE_SOURCE_SHOT = 1,
    RENDERER_F2_SPRITE_SOURCE_EXPLOSION = 2
};

typedef struct {
    uint8_t source_type;
    int16_t source_slot;
    int16_t zone_id;
    uint16_t draw_count;
    uint16_t spill_draw_count;
    uint16_t local_suppressed_count;
    uint8_t adjacent_count;
    uint8_t spill_zone_count;
    int16_t adjacent_zones[RENDERER_F2_MAX_ZONE_LIST];
    int16_t spill_zones[RENDERER_F2_MAX_ZONE_LIST];
} RendererF2SpriteSpillEntry;

typedef struct {
    int valid;
    uint32_t frame_idx;
    int width;
    int height;
    double frame_ms;
    int prepass_total_zones;
    int prepass_valid_zones;
    int zones_drawn;
    int zones_drawn_lower;
    int zones_drawn_upper;
    int zone_draw_order_count;
    int16_t zone_draw_order[RENDERER_MAX_ZONE_ORDER];
    int sprite_spill_count;
    uint8_t sprite_spill_overflow;
    RendererF2SpriteSpillEntry sprite_spill_entries[RENDERER_F2_MAX_SPRITE_LOG_ENTRIES];
    RendererWorkloadStats workload;
} RendererF2PickSnapshot;

static RendererF2PickSnapshot *g_renderer_f2_pick_snapshot;

typedef struct {
    int active;
    int zone_id;
    int entry_index;
    int entry_type;
    int is_water;
    int row_min;
    int row_max;
    int col_min;
    int col_max;
    uint64_t submitted_pixels;
    uint64_t first_claim_pixels;
    uint64_t prefilled_pixels;
    uint64_t wall_clip_cover_pixels;
    uint64_t same_output_pixels;
    uint64_t changed_output_pixels;
    uint64_t water_fast_path_pixels;
    uint64_t water_fallback_pixels;
    uint64_t water_blend_pixels;
    uint64_t water_single_pixels;
    uint64_t water_backbuf0_pixels;
    uint64_t water_backbuf1_pixels;
    uint8_t *before_tags;
    RendererPixel *before_cw;
    size_t before_count;
    int before_ready;
} RendererZoneTraceFloorStats;

static AB3D_THREAD_LOCAL uint8_t *g_zone_trace_floor_before_tags_scratch = NULL;
static AB3D_THREAD_LOCAL RendererPixel *g_zone_trace_floor_before_cw_scratch = NULL;
static AB3D_THREAD_LOCAL size_t g_zone_trace_floor_before_scratch_cap = 0;

static int renderer_zone_trace_floor_stats_ensure_scratch(size_t need_count)
{
    size_t new_cap;
    uint8_t *new_tags;
    RendererPixel *new_cw;

    if (need_count == 0) return 1;
    if (g_zone_trace_floor_before_tags_scratch &&
        g_zone_trace_floor_before_cw_scratch &&
        need_count <= g_zone_trace_floor_before_scratch_cap) {
        return 1;
    }

    new_cap = (g_zone_trace_floor_before_scratch_cap > 0)
        ? g_zone_trace_floor_before_scratch_cap : 1024u;
    while (new_cap < need_count) {
        if (new_cap > SIZE_MAX / 2u) {
            new_cap = need_count;
            break;
        }
        new_cap *= 2u;
    }

    new_tags = (uint8_t *)realloc(g_zone_trace_floor_before_tags_scratch,
                                  new_cap * sizeof(*new_tags));
    if (!new_tags) return 0;
    g_zone_trace_floor_before_tags_scratch = new_tags;

    new_cw = (RendererPixel *)realloc(g_zone_trace_floor_before_cw_scratch,
                                 new_cap * sizeof(*new_cw));
    if (!new_cw) return 0;
    g_zone_trace_floor_before_cw_scratch = new_cw;

    g_zone_trace_floor_before_scratch_cap = new_cap;
    return 1;
}

static void renderer_zone_trace_floor_stats_release_scratch(void)
{
    free(g_zone_trace_floor_before_tags_scratch);
    g_zone_trace_floor_before_tags_scratch = NULL;
    free(g_zone_trace_floor_before_cw_scratch);
    g_zone_trace_floor_before_cw_scratch = NULL;
    g_zone_trace_floor_before_scratch_cap = 0;
}

static void renderer_workload_stats_reset(RendererWorkloadStats *stats);
static void renderer_workload_stats_add(RendererWorkloadStats *dst, const RendererWorkloadStats *src);
static uint64_t renderer_workload_estimated_writes(const RendererWorkloadStats *stats);

static void renderer_draw_world_slice(GameState *state,
                                      const RendererWorldZonePrepass *zone_prepass,
                                      int16_t col_start, int16_t col_end,
                                      uint32_t frame_idx, int trace_clip,
                                      int automap_stage_slot,
                                      int8_t *out_fill_screen_water,
                                      RendererWorkloadStats *out_workload_stats);
static void renderer_prefill_color_columns(int col_start, int col_end);
static void renderer_build_zone_section_clips(GameState *state, int16_t zone_id,
                                              RendererZoneSectionClip *out_lower,
                                              RendererZoneSectionClip *out_upper,
                                              uint8_t *out_draw_upper_first);
static void renderer_draw_gun_columns(GameState *state, int col_start, int col_end);
static int renderer_compute_zone_clip_span(GameState *state, int16_t zone_id,
                                           uint32_t frame_idx, int trace_clip,
                                           int16_t *out_left_px, int16_t *out_right_px);
static int renderer_compute_zone_clip_span_from_lgr_entry(GameState *state, int16_t zone_id,
                                                          const uint8_t *lgr_entry,
                                                          uint32_t frame_idx, int trace_clip,
                                                          int16_t *out_left_px, int16_t *out_right_px);
static void renderer_build_lgr_first_entry_lookup(const GameState *state,
                                                  const uint8_t **out_entries);
static void renderer_apply_underwater_tint_slice(int8_t fill_screen_water,
                                                  int16_t row_start, int16_t row_end,
                                                  int16_t col_start, int16_t col_end,
                                                  const uint32_t *src_rgb, const RendererPixel *src_cw,
                                                  uint32_t *dst_rgb, RendererPixel *dst_cw);
static void renderer_build_world_zone_prepass(GameState *state, uint32_t frame_idx,
                                              int trace_clip, RendererWorldZonePrepass *out);

#ifndef AB3D_NO_THREADS
#define RENDERER_MAX_THREADS 64
/* Keep column strips wide enough to reduce overlap/synchronization overhead. */
#define RENDERER_MIN_COLS_PER_WORKER 32

typedef enum {
    RENDERER_THREAD_JOB_WORLD = 0,
    RENDERER_THREAD_JOB_WATER_TINT = 1
} RendererThreadJobType;

struct RendererThreadWorker {
    SDL_Thread *thread;
    int index;
    int16_t col_start;
    int16_t col_end;
    int8_t fill_screen_water;
#if UINTPTR_MAX > 0xFFFFFFFFu
    char _pad[104];
#else
    char _pad[112];
#endif
};
typedef struct RendererThreadWorker RendererThreadWorker;

_Static_assert(sizeof(RendererThreadWorker) == 128, "RendererThreadWorker must be 128 bytes for cache-line isolation");

typedef struct {
    int initialized;
    int cpu_count;
    int worker_count;
    SDL_atomic_t stop;
    SDL_atomic_t job_generation;
    SDL_atomic_t pending_workers;
    int active_workers;
    RendererThreadJobType job_type;
    GameState *job_state;
    const RendererWorldZonePrepass *world_zone_prepass;
    uint32_t frame_idx;
    int trace_clip;
    int8_t tint_fill_screen_water;
    const uint32_t *post_src_rgb;
    const RendererPixel *post_src_cw;
    uint32_t *post_dst_rgb;
    RendererPixel *post_dst_cw;
    SDL_sem *done_sem;
    SDL_sem *worker_sems[RENDERER_MAX_THREADS];
    RendererThreadWorker workers[RENDERER_MAX_THREADS];
    RendererWorkloadStats worker_world_stats[RENDERER_MAX_THREADS];
    int last_logged_strip_width;
    int last_logged_workers;
} RendererThreadPool;

static RendererThreadPool g_renderer_thread_pool;
static int g_prof_last_world_workers = 0;
static int g_prof_last_tint_workers = 0;
static int g_renderer_thread_max_workers = 0; /* 0 = use max available workers */
#endif

#if defined(__EMSCRIPTEN__) && !defined(AB3D_NO_THREADS)
#include <emscripten.h>
/* SDL_GetCPUCount() is often 1 in browsers; use hardwareConcurrency for worker pool sizing. */
EM_JS(int, renderer_emscripten_hw_concurrency, (void), {
    if (typeof navigator === 'undefined' || !navigator.hardwareConcurrency)
        return 4;
    var n = navigator.hardwareConcurrency | 0;
    if (n < 2) n = 2;
    if (n > 64) n = 64;
    return n;
});
#endif

/* -----------------------------------------------------------------------
 * Big-endian read helpers (level data is Amiga big-endian)
 * ----------------------------------------------------------------------- */
static inline int16_t rd16(const uint8_t *p) {
    return (int16_t)((p[0] << 8) | p[1]);
}
static inline int32_t rd32(const uint8_t *p) {
    return (int32_t)((p[0] << 24) | (p[1] << 16) | (p[2] << 8) | p[3]);
}

/* Resolve ListOfGraphRooms entry to a concrete zone id.
 * Amiga level data stores a graph index when zone_graph_adds/graphics are present. */
static int renderer_resolve_lgr_entry_zone_id(const LevelState *level, int16_t entry_word, int16_t *out_zone_id)
{
    if (!out_zone_id || entry_word < 0) return 0;
    if (level && level->zone_graph_adds && level->graphics) {
        if (level->num_zone_graph_entries > 0 && entry_word >= level->num_zone_graph_entries)
            return 0;
        {
            uint32_t gfx_off = (uint32_t)rd32(level->zone_graph_adds + (unsigned)entry_word * 8u);
            if (level->graphics_byte_count > 0 &&
                ((size_t)gfx_off + 2u > level->graphics_byte_count))
                return 0;
            *out_zone_id = rd16(level->graphics + gfx_off);
            return 1;
        }
    }
    *out_zone_id = entry_word;
    return 1;
}

/* Forward decls used by early helpers (defined later). */
static uint32_t amiga12_to_argb(uint16_t c12);
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
static int renderer_zone_contains_point(const LevelState *level,int16_t zone_id,int32_t x,int32_t z);
#else
static int renderer_zone_contains_point(const LevelState *level, int16_t zone_id, double x, double z);
#endif
static int renderer_zone_clip_segment_to_dx_ranges(const LevelState *level,
                                                   int16_t zone_id,
                                                   int32_t seg_x0,
                                                   int32_t seg_z0,
                                                   int32_t seg_x1,
                                                   int32_t seg_z1,
                                                   int width,
                                                   int clip_dx_start,
                                                   int clip_dx_end,
                                                   int *out_dx_start,
                                                   int *out_dx_end,
                                                   double *out_t_start,
                                                   double *out_t_end,
                                                   int max_ranges);

#define RENDERER_GEOM_CLIP_MAX_T_VALUES 1024
#define RENDERER_GEOM_CLIP_MAX_SPANS    256
#define RENDERER_SPILL_SEARCH_MAX_NEIGHBORS 32

/* -----------------------------------------------------------------------
 * Automap (seen wall list + raster)
 * ----------------------------------------------------------------------- */
#define AUTOMAP_HASH_EMPTY 0u

/* Automap zoom scalar: world units per pixel (bigger = zoom out). */
/* World units per pixel at the renderer's reference height, not per native
 * framebuffer pixel: map coverage must survive resolution/view-size changes. */
static int32_t g_automap_units_per_px = 8;
#define AUTOMAP_UNITS_PER_PX_MIN 2
#define AUTOMAP_UNITS_PER_PX_MAX 128

/* Cached key-bit -> automap color mapping (derived from key sprites). */
static uintptr_t g_automap_key_cache_tag = 0;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
static const uint8_t *g_automap_key_objects;
static bool g_automap_key_mapping_valid;
#endif
static uint16_t g_automap_key_bit_to_c12[8]; /* bits 0..7 -> color; 0 = unknown */
static uint8_t  g_automap_key_bit_frame_idx[8]; /* bits 0..7 -> key sprite frame 0..3 */
static uint8_t  g_automap_key_bit_valid_mask = 0;
/* Canonical key colors (match HUD fallback palette): yellow, red, green, blue. */
static const uint16_t k_automap_key_frame_default_c12[4] = {
    0x0FC2u, 0x0F44u, 0x04D6u, 0x048Fu
};

/* Overlay used to refresh door colors every frame; expensive door lookups are cached. */
static uint32_t g_automap_last_door_refresh_ms = 0;

/* Workers run renderer_draw_world_slice in parallel; automap updates must be serialized. */
static SDL_mutex *g_automap_mutex;

/* Door metadata lookup caches:
 *  - (zone_id + wall gfx_off) -> raw door flags
 *  - (wall gfx_off) -> raw door flags (zone-agnostic fallback for adjacent-zone faces) */
static uint64_t *g_automap_door_lookup_keys;
static uint16_t *g_automap_door_lookup_flags;
static uint32_t g_automap_door_lookup_cap;
static uint32_t *g_automap_door_lookup_gfx_keys;
static uint16_t *g_automap_door_lookup_gfx_flags;
static uint32_t g_automap_door_lookup_gfx_cap;
static const LevelState *g_automap_door_lookup_level;
static const uint8_t *g_automap_door_lookup_list_ptr;
static const uint32_t *g_automap_door_lookup_offsets_ptr;
static const uint8_t *g_automap_door_lookup_data_ptr;
static int g_automap_door_lookup_num_doors;

/* Key-mask cache: refreshed once per rendered frame, read in hot wall paths. */
static const LevelState *g_automap_key_mask_level;
static uint8_t g_automap_key_mask_cached;
static uint32_t g_automap_key_mask_frame_idx = UINT32_MAX;

#define RENDERER_AUTOMAP_STAGE_SLOT_COUNT 65
#define RENDERER_AUTOMAP_STAGE_MAIN_SLOT 64

typedef struct {
    uint32_t gfx_off;
    int16_t zone_id;
    int16_t x1;
    int16_t z1;
    int16_t x2;
    int16_t z2;
} AutomapStagedWall;

static AutomapStagedWall *g_automap_stage_walls[RENDERER_AUTOMAP_STAGE_SLOT_COUNT];
static uint32_t g_automap_stage_counts[RENDERER_AUTOMAP_STAGE_SLOT_COUNT];
static uint32_t g_automap_stage_caps[RENDERER_AUTOMAP_STAGE_SLOT_COUNT];

/* Synthesized backdrop ceiling polygons, built once per level load. */
typedef struct {
    int16_t sides;
    int16_t pt_indices[100];
    int32_t plane_y;
    uint8_t roofed;
} RendererSkyCachePoly;

typedef struct {
    uint32_t start;
    uint32_t count;
} RendererSkyCacheBucket;

typedef struct {
    int floor_polys_seen;
    int floor_polys_sky_added;
    int sky_added_missing_matching_roof;
    int floor_polys_with_matching_roof;
    int sky_push_failed;
} RendererSkyBuildDebug;

static RendererSkyCachePoly *g_level_sky_cache_polys;
static uint32_t g_level_sky_cache_poly_count;
static uint32_t g_level_sky_cache_poly_cap;
static RendererSkyCacheBucket *g_level_sky_cache_buckets;
static int g_level_sky_cache_zone_slots;

static void renderer_reset_level_sky_cache_internal(void);
#ifdef AB3D_AMIGA
static void renderer_amiga_scene_reset(void);
#endif
static void renderer_floor_fast_release_scratch(void);
static int renderer_poly_edge_ensure_h(int h);
static int renderer_poly_col_ensure_w(int w);
static int16_t *renderer_viewer_floor_occlude_get_scratch(int width);
static int renderer_floor_fast_ensure_rows_capacity(int row_count);
static int renderer_floor_fast_ensure_cols_capacity(int col_count);
static uint8_t automap_level_key_mask(const LevelState *level);
static void automap_stage_release(void);
static void automap_stage_reset_frame(void);
static void automap_stage_seen_wall(int stage_slot,
                                    uint32_t gfx_off,
                                    int16_t zone_id,
                                    int16_t x1, int16_t z1,
                                    int16_t x2, int16_t z2);
#ifdef AB3D_AMIGA
/* The same wall with the same geometry and door-key mask normally produces
 * the exact same automap record. Check the current record before reusing it. */
typedef struct {
    AutomapStagedWall input;
    AutomapSeenWall result;
    uint32_t index_plus_one;
    uint8_t key_mask;
} AmigaAutomapCommit;
static AmigaAutomapCommit amiga_automap_commits[1024];
#endif

static void automap_commit_staged_walls(LevelState *level);

static void automap_lock(void)
{
    if (g_automap_mutex) SDL_LockMutex(g_automap_mutex);
}

static int automap_try_lock(void)
{
    if (!g_automap_mutex) return 1;
    return (SDL_TryLockMutex(g_automap_mutex) == 0) ? 1 : 0;
}

static void automap_unlock(void)
{
    if (g_automap_mutex) SDL_UnlockMutex(g_automap_mutex);
}

static uint32_t automap_hash_u32(uint32_t x)
{
    /* Simple 32-bit mix (good enough for gfx offsets). */
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

static uint32_t automap_hash_u64(uint64_t x)
{
    /* 64-bit mix, then fold to 32 bits for open-addressing table indexing. */
    x ^= x >> 33;
    x *= 0xFF51AFD7ED558CCDULL;
    x ^= x >> 33;
    x *= 0xC4CEB9FE1A85EC53ULL;
    x ^= x >> 33;
    return (uint32_t)x ^ (uint32_t)(x >> 32);
}

static void automap_stage_release(void)
{
    for (int i = 0; i < RENDERER_AUTOMAP_STAGE_SLOT_COUNT; i++) {
        free(g_automap_stage_walls[i]);
        g_automap_stage_walls[i] = NULL;
        g_automap_stage_counts[i] = 0;
        g_automap_stage_caps[i] = 0;
    }
}

static void automap_stage_reset_frame(void)
{
    memset(g_automap_stage_counts, 0, sizeof(g_automap_stage_counts));
}

static int automap_stage_ensure_slot_capacity(int stage_slot, uint32_t need_count)
{
    uint32_t cap;
    AutomapStagedWall *nw;

    if (stage_slot < 0 || stage_slot >= RENDERER_AUTOMAP_STAGE_SLOT_COUNT) return 0;
    if (need_count == 0u) return 1;
    if (g_automap_stage_walls[stage_slot] && g_automap_stage_caps[stage_slot] >= need_count) return 1;

    #ifdef AB3D_DOS
    cap = g_automap_stage_caps[stage_slot]?g_automap_stage_caps[stage_slot]:64u;
#else
    cap = (g_automap_stage_caps[stage_slot] > 0u) ? g_automap_stage_caps[stage_slot] : 1024u;
#endif
    while (cap < need_count) {
        if (cap > UINT32_MAX / 2u) {
            cap = need_count;
            break;
        }
        cap <<= 1u;
    }

    nw = (AutomapStagedWall *)realloc(g_automap_stage_walls[stage_slot],
                                      (size_t)cap * sizeof(*nw));
#ifdef AB3D_DOS
    if (!nw && dos_ui_release_hud_blits())
        nw = (AutomapStagedWall *)realloc(g_automap_stage_walls[stage_slot],(size_t)cap * sizeof(*nw));
#endif
    if (!nw) return 0;

    g_automap_stage_walls[stage_slot] = nw;
    g_automap_stage_caps[stage_slot] = cap;
    return 1;
}

static void automap_stage_seen_wall(int stage_slot,
                                    uint32_t gfx_off,
                                    int16_t zone_id,
                                    int16_t x1, int16_t z1,
                                    int16_t x2, int16_t z2)
{
    uint32_t idx;
    AutomapStagedWall *w;

    if (stage_slot < 0 || stage_slot >= RENDERER_AUTOMAP_STAGE_SLOT_COUNT) return;

    idx = g_automap_stage_counts[stage_slot];
    if (!automap_stage_ensure_slot_capacity(stage_slot, idx + 1u)) return;

    w = &g_automap_stage_walls[stage_slot][idx];
    w->gfx_off = gfx_off;
    w->zone_id = zone_id;
    w->x1 = x1;
    w->z1 = z1;
    w->x2 = x2;
    w->z2 = z2;
    g_automap_stage_counts[stage_slot] = idx + 1u;
}

static uint64_t automap_door_lookup_key_plus1(int16_t zone_id, uint32_t gfx_off)
{
    uint64_t key = ((uint64_t)(uint16_t)zone_id << 32) | (uint64_t)gfx_off;
    key += 1u; /* 0 means empty slot */
    if (key == 0u) key = 1u;
    return key;
}

static uint32_t automap_door_lookup_gfx_key_plus1(uint32_t gfx_off)
{
    uint32_t key = gfx_off + 1u; /* 0 means empty slot */
    if (key == 0u) key = 1u;
    return key;
}

static void automap_door_lookup_release(void)
{
    free(g_automap_door_lookup_keys);
    g_automap_door_lookup_keys = NULL;
    free(g_automap_door_lookup_flags);
    g_automap_door_lookup_flags = NULL;
    g_automap_door_lookup_cap = 0;
    free(g_automap_door_lookup_gfx_keys);
    g_automap_door_lookup_gfx_keys = NULL;
    free(g_automap_door_lookup_gfx_flags);
    g_automap_door_lookup_gfx_flags = NULL;
    g_automap_door_lookup_gfx_cap = 0;
    g_automap_door_lookup_level = NULL;
    g_automap_door_lookup_list_ptr = NULL;
    g_automap_door_lookup_offsets_ptr = NULL;
    g_automap_door_lookup_data_ptr = NULL;
    g_automap_door_lookup_num_doors = 0;
}

static int automap_door_lookup_matches_level(const LevelState *level)
{
    if (!level) return 0;
    return level == g_automap_door_lookup_level &&
           level->door_wall_list == g_automap_door_lookup_list_ptr &&
           level->door_wall_list_offsets == g_automap_door_lookup_offsets_ptr &&
           level->door_data == g_automap_door_lookup_data_ptr &&
           level->num_doors == g_automap_door_lookup_num_doors;
}

static int automap_door_lookup_rebuild_locked(const LevelState *level)
{
    uint32_t total_entries;
    uint32_t cap;
    uint32_t cap_gfx;
    uint64_t *keys;
    uint16_t *flags;
    uint32_t *gfx_keys;
    uint16_t *gfx_flags;
    uint32_t mask;
    uint32_t mask_gfx;

    automap_door_lookup_release();

    if (!level || !level->door_wall_list || !level->door_wall_list_offsets || !level->door_data || level->num_doors <= 0) {
        g_automap_door_lookup_level = level;
        if (level) {
            g_automap_door_lookup_list_ptr = level->door_wall_list;
            g_automap_door_lookup_offsets_ptr = level->door_wall_list_offsets;
            g_automap_door_lookup_data_ptr = level->door_data;
            g_automap_door_lookup_num_doors = level->num_doors;
        }
        return 1;
    }

    total_entries = level->door_wall_list_offsets[level->num_doors];
    if (total_entries == 0u) {
        g_automap_door_lookup_level = level;
        g_automap_door_lookup_list_ptr = level->door_wall_list;
        g_automap_door_lookup_offsets_ptr = level->door_wall_list_offsets;
        g_automap_door_lookup_data_ptr = level->door_data;
        g_automap_door_lookup_num_doors = level->num_doors;
        return 1;
    }

#ifdef AB3D_DOS
    cap = 8u;
#else
    cap = 1024u;
#endif
    while (cap < total_entries || ((uint64_t)cap * 6u) < ((uint64_t)total_entries * 10u)) {
        if (cap > UINT32_MAX / 2u) {
            cap = 1u << 31;
            break;
        }
        cap <<= 1u;
    }
#ifdef AB3D_DOS
    cap_gfx = 8u;
#else
    cap_gfx = 1024u;
#endif
    while (cap_gfx < total_entries || ((uint64_t)cap_gfx * 6u) < ((uint64_t)total_entries * 10u)) {
        if (cap_gfx > UINT32_MAX / 2u) {
            cap_gfx = 1u << 31;
            break;
        }
        cap_gfx <<= 1u;
    }

    keys = (uint64_t *)calloc((size_t)cap, sizeof(uint64_t));
    if (!keys) return 0;
    flags = (uint16_t *)calloc((size_t)cap, sizeof(uint16_t));
    if (!flags) {
        free(keys);
        return 0;
    }
    gfx_keys = (uint32_t *)calloc((size_t)cap_gfx, sizeof(uint32_t));
    if (!gfx_keys) {
        free(flags);
        free(keys);
        return 0;
    }
    gfx_flags = (uint16_t *)calloc((size_t)cap_gfx, sizeof(uint16_t));
    if (!gfx_flags) {
        free(gfx_keys);
        free(flags);
        free(keys);
        return 0;
    }
    mask = cap - 1u;
    mask_gfx = cap_gfx - 1u;

    for (int di = 0; di < level->num_doors; di++) {
        int16_t door_zone = rd16(level->door_data + (size_t)di * 22u + 0u);
        uint16_t door_flags = (uint16_t)rd16(level->door_data + (size_t)di * 22u + 20u);
        uint32_t start = level->door_wall_list_offsets[di];
        uint32_t end = level->door_wall_list_offsets[di + 1];
        for (uint32_t j = start; j < end; j++) {
            const uint8_t *ent = level->door_wall_list + (size_t)j * 10u;
            uint32_t gfx_off = (uint32_t)rd32(ent + 2);
            uint64_t key_plus1 = automap_door_lookup_key_plus1(door_zone, gfx_off);
            uint32_t gfx_key_plus1 = automap_door_lookup_gfx_key_plus1(gfx_off);
            uint32_t h = automap_hash_u64(key_plus1) & mask;
            uint32_t hg = automap_hash_u32(gfx_key_plus1) & mask_gfx;
            while (keys[h] != 0u && keys[h] != key_plus1)
                h = (h + 1u) & mask;
            if (keys[h] == 0u) {
                keys[h] = key_plus1;
                flags[h] = door_flags;
            } else {
                /* Multiple entries can map to the same wall gfx in a zone; merge condition bits. */
                flags[h] = (uint16_t)(flags[h] | door_flags);
            }

            while (gfx_keys[hg] != 0u && gfx_keys[hg] != gfx_key_plus1)
                hg = (hg + 1u) & mask_gfx;
            if (gfx_keys[hg] == 0u) {
                gfx_keys[hg] = gfx_key_plus1;
                gfx_flags[hg] = door_flags;
            } else {
                /* Same gfx wall can be referenced by multiple door entries; merge bits. */
                gfx_flags[hg] = (uint16_t)(gfx_flags[hg] | door_flags);
            }
        }
    }

    g_automap_door_lookup_keys = keys;
    g_automap_door_lookup_flags = flags;
    g_automap_door_lookup_cap = cap;
    g_automap_door_lookup_gfx_keys = gfx_keys;
    g_automap_door_lookup_gfx_flags = gfx_flags;
    g_automap_door_lookup_gfx_cap = cap_gfx;
    g_automap_door_lookup_level = level;
    g_automap_door_lookup_list_ptr = level->door_wall_list;
    g_automap_door_lookup_offsets_ptr = level->door_wall_list_offsets;
    g_automap_door_lookup_data_ptr = level->door_data;
    g_automap_door_lookup_num_doors = level->num_doors;
    return 1;
}

static int automap_door_lookup_get_flags_fast(const LevelState *level,
                                              int16_t zone_id,
                                              uint32_t gfx_off,
                                              uint16_t *out_flags)
{
    uint64_t key_plus1;
    uint32_t cap;
    uint32_t mask;
    uint32_t h;

    if (!out_flags || zone_id < 0) return 0;
    if (!automap_door_lookup_matches_level(level)) return 0;

    cap = g_automap_door_lookup_cap;
    if (!g_automap_door_lookup_keys || !g_automap_door_lookup_flags || cap == 0u) return 0;

    key_plus1 = automap_door_lookup_key_plus1(zone_id, gfx_off);
    mask = cap - 1u;
    h = automap_hash_u64(key_plus1) & mask;
    for (uint32_t probe = 0; probe < cap; probe++) {
        uint64_t k = g_automap_door_lookup_keys[h];
        if (k == 0u) return 0;
        if (k == key_plus1) {
            *out_flags = g_automap_door_lookup_flags[h];
            return 1;
        }
        h = (h + 1u) & mask;
    }
    return 0;
}

static int automap_door_lookup_get_flags_by_gfx_fast(const LevelState *level,
                                                     uint32_t gfx_off,
                                                     uint16_t *out_flags)
{
    uint32_t key_plus1;
    uint32_t cap;
    uint32_t mask;
    uint32_t h;

    if (!out_flags) return 0;
    if (!automap_door_lookup_matches_level(level)) return 0;

    cap = g_automap_door_lookup_gfx_cap;
    if (!g_automap_door_lookup_gfx_keys || !g_automap_door_lookup_gfx_flags || cap == 0u) return 0;

    key_plus1 = automap_door_lookup_gfx_key_plus1(gfx_off);
    mask = cap - 1u;
    h = automap_hash_u32(key_plus1) & mask;
    for (uint32_t probe = 0; probe < cap; probe++) {
        uint32_t k = g_automap_door_lookup_gfx_keys[h];
        if (k == 0u) return 0;
        if (k == key_plus1) {
            *out_flags = g_automap_door_lookup_gfx_flags[h];
            return 1;
        }
        h = (h + 1u) & mask;
    }
    return 0;
}

static void automap_door_lookup_ensure_for_level(const LevelState *level)
{
    if (!level) return;
    automap_lock();
    if (!automap_door_lookup_matches_level(level)) {
        (void)automap_door_lookup_rebuild_locked(level);
    }
    automap_unlock();
}

static void automap_key_mask_cache_reset(void)
{
    g_automap_key_mask_level = NULL;
    g_automap_key_mask_cached = 0;
    g_automap_key_mask_frame_idx = UINT32_MAX;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    g_automap_key_mapping_valid = false;
#endif
}

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
void renderer_invalidate_key_mapping(void)
{
    automap_key_mask_cache_reset();
}
#endif

static void automap_refresh_key_mask_cache_for_frame(const LevelState *level, uint32_t frame_idx)
{
    if (!level) {
        automap_key_mask_cache_reset();
        return;
    }
    if (g_automap_key_mask_level != level || g_automap_key_mask_frame_idx != frame_idx) {
        g_automap_key_mask_level = level;
        g_automap_key_mask_cached = automap_level_key_mask(level);
        g_automap_key_mask_frame_idx = frame_idx;
    }
}

static uint8_t automap_get_cached_key_mask(const LevelState *level)
{
    if (level && level == g_automap_key_mask_level)
        return g_automap_key_mask_cached;
    return automap_level_key_mask(level);
}

uint32_t renderer_automap_seen_key_plus1(uint32_t gfx_off,
                                         int16_t x1, int16_t z1,
                                         int16_t x2, int16_t z2)
{
    /* Canonicalize endpoint order so drawing direction does not affect dedupe. */
    if (x2 < x1 || (x2 == x1 && z2 < z1)) {
        int16_t tx = x1, tz = z1;
        x1 = x2; z1 = z2;
        x2 = tx; z2 = tz;
    }

    uint32_t ep0 = (uint32_t)(uint16_t)x1 | ((uint32_t)(uint16_t)z1 << 16);
    uint32_t ep1 = (uint32_t)(uint16_t)x2 | ((uint32_t)(uint16_t)z2 << 16);

    uint32_t k = automap_hash_u32(gfx_off ^ 0x9E3779B9u);
    k = automap_hash_u32(k ^ ep0);
    k = automap_hash_u32(k ^ (ep1 * 0x85EBCA6Bu));

    /* Return key+1 so 0 remains reserved for "empty" sentinels. */
    k += 1u;
    if (k == 0u) k = 1u;
    return k;
}

static AB3D_ATTR_UNUSED void automap_reset(LevelState *level)
{
    if (!level) return;
    level->automap_seen_count = 0;
    if (level->automap_seen_hash && level->automap_seen_hash_cap) {
        memset(level->automap_seen_hash, 0, (size_t)level->automap_seen_hash_cap * sizeof(uint32_t));
    }
}

static int automap_ensure_hash(LevelState *level, uint32_t want_cap_pow2)
{
    if (!level) return 0;
#ifdef AB3D_DOS
    if (want_cap_pow2 < RENDERER_DOS_AUTOMAP_INITIAL_HASH)
        want_cap_pow2 = RENDERER_DOS_AUTOMAP_INITIAL_HASH;
#else
    if (want_cap_pow2 < 1024u) want_cap_pow2 = 1024u;
#endif
    /* ensure power-of-two */
    if ((want_cap_pow2 & (want_cap_pow2 - 1u)) != 0u) {
        uint32_t p = 1u;
        while (p < want_cap_pow2) p <<= 1u;
        want_cap_pow2 = p;
    }

    if (level->automap_seen_hash && level->automap_seen_hash_cap >= want_cap_pow2)
        return 1;

    uint32_t *new_tab = (uint32_t *)calloc((size_t)want_cap_pow2, sizeof(uint32_t));
#ifdef AB3D_DOS
    if (!new_tab && dos_ui_release_hud_blits())
        new_tab = (uint32_t *)calloc((size_t)want_cap_pow2, sizeof(uint32_t));
#endif
    if (!new_tab) return 0;

    /* Rehash existing entries if any. Table stores wall index + 1, 0 = empty. */
    if (level->automap_seen_walls && level->automap_seen_count > 0) {
        uint32_t mask = want_cap_pow2 - 1u;
        for (uint32_t i = 0; i < level->automap_seen_count; i++) {
            const AutomapSeenWall *w = &level->automap_seen_walls[i];
            uint32_t key_plus1 = renderer_automap_seen_key_plus1(w->gfx_off, w->x1, w->z1, w->x2, w->z2);
            uint32_t h = automap_hash_u32(key_plus1) & mask;
            while (new_tab[h] != AUTOMAP_HASH_EMPTY) {
                uint32_t existing_idx = new_tab[h] - 1u;
                if (existing_idx < level->automap_seen_count) {
                    const AutomapSeenWall *ew = &level->automap_seen_walls[existing_idx];
                    uint32_t existing_key = renderer_automap_seen_key_plus1(ew->gfx_off, ew->x1, ew->z1, ew->x2, ew->z2);
                    if (existing_key == key_plus1) break;
                }
                h = (h + 1u) & mask;
            }
            if (new_tab[h] == AUTOMAP_HASH_EMPTY)
                new_tab[h] = i + 1u;
        }
    }

    if (level->automap_seen_hash && level->automap_seen_hash_cap) {
        free(level->automap_seen_hash);
    }

    level->automap_seen_hash = new_tab;
    level->automap_seen_hash_cap = want_cap_pow2;
    return 1;
}

static int automap_ensure_walls(LevelState *level, uint32_t want_cap)
{
    if (!level) return 0;
#ifdef AB3D_DOS
    const uint32_t initial_cap = RENDERER_DOS_AUTOMAP_INITIAL_WALLS;
#else
    const uint32_t initial_cap = 256u;
#endif
    if (want_cap < initial_cap) want_cap = initial_cap;
    if (level->automap_seen_walls && level->automap_seen_cap >= want_cap)
        return 1;
    uint32_t new_cap = (level->automap_seen_cap > 0) ? level->automap_seen_cap : initial_cap;
    while (new_cap < want_cap) new_cap *= 2u;
    AutomapSeenWall *nw = (AutomapSeenWall *)realloc(level->automap_seen_walls, (size_t)new_cap * sizeof(AutomapSeenWall));
#ifdef AB3D_DOS
    if (!nw && dos_ui_release_hud_blits())
        nw = (AutomapSeenWall *)realloc(level->automap_seen_walls,(size_t)new_cap * sizeof(AutomapSeenWall));
#endif
    if (!nw) return 0;
    level->automap_seen_walls = nw;
    level->automap_seen_cap = new_cap;
    return 1;
}

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
static void automap_refresh_key_bit_colors(const LevelState *level);
#endif

static uint8_t automap_level_key_mask(const LevelState *level)
{
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    automap_refresh_key_bit_colors(level);
    return g_automap_key_bit_valid_mask;
#else
    /* Derive which condition bits correspond to keys by scanning key pickup objects.
     * Keys store their condition bit(s) in obj.can_see (int8). */
    if (!level || !level->object_data) return 0;
    uint8_t mask = 0;
    for (int i = 0; i < 250; i++) {
        const GameObject *obj = (const GameObject *)(level->object_data + (size_t)i * OBJECT_SIZE);
        if (OBJ_CID(obj) < 0) break;
        if ((int8_t)obj->obj.number != (int8_t)OBJ_NBR_KEY) continue;
        mask |= (uint8_t)obj->obj.can_see;
    }
    return mask;
#endif
}

/* Key sprite (type 5) layout matches frames_keys[] below. */
static const uint16_t k_automap_key_ptr_off[4] = { 0u, 0u, 32u * 4u, 32u * 4u };
static const uint16_t k_automap_key_down_strip[4] = { 0u, 32u, 0u, 32u };

static inline uint16_t sprite_palette_read_c12(const uint8_t *p)
{
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    return renderer_pixel_to_c12(renderer_pixel_from_palette(p));
#else
    return (uint16_t)((p[0] << 8) | p[1]);
#endif
}

static uint32_t automap_c12_saturation(uint16_t c12)
{
    uint32_t r = (uint32_t)((c12 >> 8) & 0xFu);
    uint32_t g = (uint32_t)((c12 >> 4) & 0xFu);
    uint32_t b = (uint32_t)(c12 & 0xFu);
    uint32_t mx = r > g ? r : g;
    mx = mx > b ? mx : b;
    uint32_t mn = r < g ? r : g;
    mn = mn < b ? mn : b;
    return mx - mn;
}

/* Sample key art like in-game sprites: brightness-graded .pal + pick saturated texels (not grey metal average). */
static AB3D_ATTR_UNUSED uint16_t automap_key_frame_representative_c12(const RendererState *r, int frame_idx)
{
    if (!r) return 0;
    if (frame_idx < 0 || frame_idx >= 4) return 0;
    if (!r->sprite_wad[5] || !r->sprite_ptr[5] || !r->sprite_pal_data[5]) return 0;

    uint32_t ptr_off = (uint32_t)k_automap_key_ptr_off[frame_idx];
    uint16_t down_strip = k_automap_key_down_strip[frame_idx];

    const uint8_t *wad = r->sprite_wad[5];
    size_t wad_size = r->sprite_wad_size[5];
    const uint8_t *ptr = r->sprite_ptr[5];
    size_t ptr_size = r->sprite_ptr_size[5];
    const uint8_t *pal = r->sprite_pal_data[5];
    size_t pal_size = r->sprite_pal_size[5];

    if (ptr_size < ptr_off + 4u) return 0;
    /* Multi-level palette: 15 x 32 colors x 2 bytes (see renderer_draw_sprite_ctx). */
    uint32_t pal_level_off = 0;
    if (pal_size >= 960u)
        pal_level_off = 64u * 7u; /* mid brightness (~typical mid-distance key) */
    if (pal_level_off + 64u > pal_size)
        pal_level_off = 0;

    const int cols = 32;
    const int rows = 32;
    uint16_t best_c12 = 0;
    uint32_t best_sat = 0;
    uint32_t best_luma = 0;

    for (int c = 0; c < cols; c++) {
        uint32_t entry_off = ptr_off + (uint32_t)c * 4u;
        if (entry_off + 4u > ptr_size) continue;
        const uint8_t *entry = ptr + entry_off;
        uint8_t mode = entry[0];
        uint32_t wad_off = ((uint32_t)entry[1] << 16) | ((uint32_t)entry[2] << 8) | (uint32_t)entry[3];
        if (mode == 0 && wad_off == 0) continue;
        if (wad_off >= wad_size) continue;
        const uint8_t *src = wad + wad_off;

        for (int r0 = 0; r0 < rows; r0++) {
            int row_idx = (int)down_strip + r0;
            if (wad_off + (size_t)(row_idx + 1) * 2u > wad_size) continue;
            uint16_t w = sprite_word_read(src+row_idx*2u);
            uint8_t texel;
            if (mode == 0) texel = (uint8_t)(w & 0x1Fu);
            else if (mode == 1) texel = (uint8_t)((w >> 5) & 0x1Fu);
            else texel = (uint8_t)((w >> 10) & 0x1Fu);
            if (texel == 0) continue;
            uint32_t ci = pal_level_off + (uint32_t)texel * 2u;
            if (ci + 1u >= pal_size) continue;
            uint16_t c12 = sprite_palette_read_c12(pal + ci);
            uint32_t sat = automap_c12_saturation(c12);
            uint32_t luma = (uint32_t)((c12 >> 8) & 0xFu) + (uint32_t)((c12 >> 4) & 0xFu) + (uint32_t)(c12 & 0xFu);
            if (sat > best_sat || (sat == best_sat && luma > best_luma)) {
                best_sat = sat;
                best_luma = luma;
                best_c12 = c12;
            }
        }
    }
    return best_c12;
}

static uintptr_t automap_key_cache_tag_for_level(const LevelState *level)
{
    uintptr_t tag = ((uintptr_t)g_renderer.sprite_wad[5] << 1) ^
                    ((uintptr_t)g_renderer.sprite_ptr[5] << 3) ^
                    ((uintptr_t)g_renderer.sprite_pal_data[5] << 5);
    if (!level || !level->object_data) return tag;

    uint32_t h = 0xA3612B29u;
    for (int i = 0; i < 250; i++) {
        const GameObject *obj = (const GameObject *)(level->object_data + (size_t)i * OBJECT_SIZE);
        if (OBJ_CID(obj) < 0) break;
        if ((int8_t)obj->obj.number != (int8_t)OBJ_NBR_KEY) continue;

        uint32_t v = (uint32_t)(uint8_t)obj->obj.can_see;
        v |= (uint32_t)(uint16_t)rd16(obj->raw + 10) << 8;
        v ^= (uint32_t)i * 0x9E3779B9u;
        h = automap_hash_u32(h ^ v);
    }

    tag ^= (uintptr_t)h;
#if UINTPTR_MAX > 0xFFFFFFFFu
    tag ^= (uintptr_t)automap_hash_u32(h ^ 0xD2511F53u) << 32;
#endif
    return tag;
}

static void automap_refresh_key_bit_colors(const LevelState *level)
{
    /* Recompute when level or key sprite assets change. */
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    /* Key pickup only changes the zone and ownership bits. The mapping is
     * invalidated on level replacement, save restoration and boss-to-key
     * conversion, so HUD and door colors can share a single object scan. */
    const uint8_t *objects = level ? level->object_data : NULL;
    uintptr_t tag = automap_key_cache_tag_for_level(NULL);
    if (g_automap_key_mapping_valid && g_automap_key_objects == objects && tag == g_automap_key_cache_tag)
        return;
    g_automap_key_objects = objects;
    g_automap_key_mapping_valid = true;
#else
    uintptr_t tag = automap_key_cache_tag_for_level(level);
    if (tag == g_automap_key_cache_tag) return;
#endif
    g_automap_key_cache_tag = tag;
    memset(g_automap_key_bit_to_c12, 0, sizeof(g_automap_key_bit_to_c12));
    memset(g_automap_key_bit_frame_idx, 0, sizeof(g_automap_key_bit_frame_idx));
    g_automap_key_bit_valid_mask = 0;
    if (!level || !level->object_data) return;

    /* Per-frame key color: use canonical stable colors to avoid palette-sampling
     * highlights tinting blue/green keys toward yellow on the automap. */
    uint16_t frame_c12[4];
    for (int fi = 0; fi < 4; fi++)
        frame_c12[fi] = k_automap_key_frame_default_c12[fi];

    /* Map condition bits -> key art: each key object ties can_see bits to objVectFrameNumber. */
    for (int i = 0; i < 250; i++) {
        const GameObject *obj = (const GameObject *)(level->object_data + (size_t)i * OBJECT_SIZE);
        if (OBJ_CID(obj) < 0) break;
        if ((int8_t)obj->obj.number != (int8_t)OBJ_NBR_KEY) continue;
        uint8_t bitmask = (uint8_t)obj->obj.can_see;
        int16_t frame_num = rd16(obj->raw + 10);
        int fi = (int)((frame_num % 4 + 4) % 4);

        for (int b = 0; b < 8; b++) {
            uint8_t bit = (uint8_t)(1u << b);
            if ((bitmask & bit) == 0) continue;
            if ((g_automap_key_bit_valid_mask & bit) != 0) continue;
            g_automap_key_bit_to_c12[b] = frame_c12[fi];
            g_automap_key_bit_frame_idx[b] = (uint8_t)fi;
            g_automap_key_bit_valid_mask |= bit;
        }
    }

    /* Fallback when a door bit has no key object in the map: 1->frame0, 2->frame1, 4->frame2, 8->frame3. */
    static const uint8_t k_nibble_to_frame[4] = { 0, 1, 2, 3 };
    for (int n = 0; n < 4; n++) {
        uint8_t bit = (uint8_t)(1u << n);
        if ((g_automap_key_bit_valid_mask & bit) != 0) continue;
        uint16_t c = frame_c12[k_nibble_to_frame[n]];
        if (c != 0) g_automap_key_bit_to_c12[n] = c;
        g_automap_key_bit_frame_idx[n] = k_nibble_to_frame[n];
    }
}

static uint8_t automap_key_id_from_door_flags_masked(uint16_t door_flags, uint8_t key_mask)
{
    /* Return:
     * - 0x00: no key requirement
     * - one key bit (low nibble always treated as key; plus discovered key_mask bits): keyed door
     * - 0x80: switch/condition door (non-zero flags but no key bits) */
    uint8_t f = (uint8_t)(door_flags & 0x00FFu);
    /* Original levels use key bits in low nibble; keep that as baseline even if
     * key objects are currently inactive, then expand with any discovered key bits. */
    uint8_t keys = (uint8_t)(f & (uint8_t)(key_mask | 0x0Fu));
    if (keys != 0) {
        /* Prefer single bit if present, else pick lowest set key bit. */
        if ((keys & (uint8_t)(keys - 1u)) == 0u) return keys;
        return (uint8_t)(keys & (uint8_t)(-(int8_t)keys));
    }
    if (f != 0) return 0x80u;
    return 0u;
}

static int automap_segments_match_unordered_i16(int16_t ax1, int16_t az1, int16_t ax2, int16_t az2,
                                                int16_t bx1, int16_t bz1, int16_t bx2, int16_t bz2)
{
    if (ax1 == bx1 && az1 == bz1 && ax2 == bx2 && az2 == bz2) return 1;
    if (ax1 == bx2 && az1 == bz2 && ax2 == bx1 && az2 == bz1) return 1;
    return 0;
}

static int automap_entry_fline_matches_segment(const LevelState *level, const uint8_t *ent,
                                               int16_t x1, int16_t z1, int16_t x2, int16_t z2)
{
    if (!level || !level->floor_lines || !ent) return 0;
    int16_t fline = rd16(ent + 0);
    if (fline < 0 || (int32_t)fline >= level->num_floor_lines) return 0;

    const uint8_t *fl = level->floor_lines + (size_t)(uint16_t)fline * 16u;
    int16_t fx1 = rd16(fl + 0);
    int16_t fz1 = rd16(fl + 2);
    int16_t fx2 = (int16_t)(fx1 + rd16(fl + 4));
    int16_t fz2 = (int16_t)(fz1 + rd16(fl + 6));
    return automap_segments_match_unordered_i16(x1, z1, x2, z2, fx1, fz1, fx2, fz2);
}

#define AUTOMAP_META_ZONE_MASK      0x3FFFu
#define AUTOMAP_META_INTERNAL_KNOWN 0x4000u
#define AUTOMAP_META_INTERNAL       0x8000u
#define AUTOMAP_META_NOT_INTERNAL   0x7FFFu

static uint16_t automap_pack_zone_hint(int16_t zone_id)
{
    if (zone_id < 0) return 0u;
    if (zone_id > (int16_t)(AUTOMAP_META_ZONE_MASK - 1u))
        zone_id = (int16_t)(AUTOMAP_META_ZONE_MASK - 1u);
    return (uint16_t)((uint16_t)zone_id + 1u);
}

static int16_t automap_unpack_zone_hint(uint16_t packed)
{
    uint16_t zone = (uint16_t)(packed & AUTOMAP_META_ZONE_MASK);
    if (zone == 0u) return -1;
    return (int16_t)(zone - 1u);
}

static uint16_t automap_meta_set_zone_hint(uint16_t meta, int16_t zone_id)
{
    uint16_t flags = (uint16_t)(meta & (AUTOMAP_META_INTERNAL_KNOWN | AUTOMAP_META_INTERNAL));
    uint16_t zone = automap_pack_zone_hint(zone_id);
    return (uint16_t)(flags | zone);
}

static int automap_meta_internal_known(uint16_t meta)
{
    return (meta & AUTOMAP_META_INTERNAL_KNOWN) != 0u;
}

static int automap_meta_internal(uint16_t meta)
{
    return (meta & AUTOMAP_META_INTERNAL) != 0u;
}

static uint16_t automap_meta_set_internal(uint16_t meta, int is_internal)
{
    meta |= AUTOMAP_META_INTERNAL_KNOWN;
    if (is_internal)
        meta |= AUTOMAP_META_INTERNAL;
    else
        meta = (uint16_t)(meta & AUTOMAP_META_NOT_INTERNAL);
    return meta;
}

/* Internal lines are floor lines that connect to another zone (connect >= 0). */
static int automap_segment_is_internal_connected(const LevelState *level,
                                                 int16_t x1, int16_t z1,
                                                 int16_t x2, int16_t z2)
{
    if (!level || !level->floor_lines || level->num_floor_lines <= 0) return 0;

    for (int32_t i = 0; i < level->num_floor_lines; i++) {
        const uint8_t *fl = level->floor_lines + (size_t)i * 16u;
        int16_t fx1 = rd16(fl + 0);
        int16_t fz1 = rd16(fl + 2);
        int16_t fx2 = (int16_t)(fx1 + rd16(fl + 4));
        int16_t fz2 = (int16_t)(fz1 + rd16(fl + 6));

        if (!automap_segments_match_unordered_i16(x1, z1, x2, z2, fx1, fz1, fx2, fz2))
            continue;

        if (rd16(fl + 8) >= 0) return 1;
    }
    return 0;
}

static uint8_t automap_door_key_for_wall_gfx_off(const LevelState *level, uint32_t gfx_off,
                                                  int16_t x1, int16_t z1, int16_t x2, int16_t z2,
                                                  int16_t zone_hint,
                                                  int *out_is_door)
{
    uint8_t key_mask;
    uint16_t cached_flags = 0;

    if (out_is_door) *out_is_door = 0;
    if (!level || !level->door_wall_list || !level->door_wall_list_offsets || level->num_doors <= 0)
        return 0;

    key_mask = automap_get_cached_key_mask(level);
    if (zone_hint >= 0 && automap_door_lookup_get_flags_fast(level, zone_hint, gfx_off, &cached_flags)) {
        if (out_is_door) *out_is_door = 1;
        return automap_key_id_from_door_flags_masked(cached_flags, key_mask);
    }
    if (automap_door_lookup_get_flags_by_gfx_fast(level, gfx_off, &cached_flags)) {
        if (out_is_door) *out_is_door = 1;
        return automap_key_id_from_door_flags_masked(cached_flags, key_mask);
    }

    /* Once caches are ready, a miss is final; avoid expensive per-wall fallback scans. */
    if (automap_door_lookup_matches_level(level))
        return 0;

    int matched_door = -1;
    int matched_score = -1;

    /* door_wall_list entries are 10 bytes: fline(be16) + gfx_off(be32) + gfx_base(be32) */
    const uint8_t *lst = level->door_wall_list;
    for (int di = 0; di < level->num_doors; di++) {
        uint32_t start = level->door_wall_list_offsets[di];
        uint32_t end = level->door_wall_list_offsets[di + 1];
        int door_zone = -1;
        if (level->door_data)
            door_zone = (int)rd16(level->door_data + (size_t)di * 22u + 0u);
        for (uint32_t j = start; j < end; j++) {
            const uint8_t *ent = lst + (size_t)j * 10u;
            uint32_t ent_gfx = (uint32_t)rd32(ent + 2);
            int seg_match = automap_entry_fline_matches_segment(level, ent, x1, z1, x2, z2);
            int gfx_match = (ent_gfx == gfx_off);
            int zone_match = (zone_hint >= 0 && door_zone >= 0 && door_zone == zone_hint);
            int score;

            if (!gfx_match && !seg_match) continue;

            /* Prefer zone+segment+gfx, then zone+segment, then segment+gfx, then segment, then gfx. */
            score = (zone_match ? 4 : 0) + (seg_match ? 2 : 0) + (gfx_match ? 1 : 0);
            if (score > matched_score) {
                matched_score = score;
                matched_door = di;
                if (score >= 7) break; /* best possible */
            }
        }
        if (matched_score >= 7) break;
    }

    {
        if (matched_door < 0) return 0;

        if (out_is_door) *out_is_door = 1;
        if (!level->door_data) return 0;
        const uint8_t *door = level->door_data + (size_t)matched_door * 22u;
        uint16_t door_flags = (uint16_t)rd16(door + 20);
        return automap_key_id_from_door_flags_masked(door_flags, key_mask);
    }
}

static void automap_refresh_seen_wall(LevelState *level, AutomapSeenWall *wall,
                                       int16_t zone_id, uint8_t is_door, uint8_t door_key_id)
{
    if (is_door) {
        wall->is_door = 1;
        wall->door_key_id = door_key_id;
    }
    uint16_t meta = wall->reserved;
    if (zone_id >= 0) meta = automap_meta_set_zone_hint(meta, zone_id);
    if (!automap_meta_internal_known(meta)) {
        int is_internal = automap_segment_is_internal_connected(level,
                                                               wall->x1, wall->z1,
                                                               wall->x2, wall->z2);
        meta = automap_meta_set_internal(meta, is_internal);
    }
    wall->reserved = meta;
}

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
/* Recheck the current hash bucket and complete wall identity on every hit.
 * Hash rebuilds, array growth, resets and reloads cannot retain a stale hit. */
static uint32_t g_dos_seen_wall_slots[256];
#endif

static AutomapSeenWall *automap_mark_seen_locked(LevelState *level,
                                     uint32_t gfx_off,
                                     int16_t zone_id,
                                     int16_t x1, int16_t z1, int16_t x2, int16_t z2,
                                     uint8_t is_door, uint8_t door_key_id)
{
    if (!level) return NULL;
    if (!level->graphics || level->graphics_byte_count == 0) return NULL;
    if (gfx_off == 0 || gfx_off >= level->graphics_byte_count) return NULL;

    /* Lazy init structures. */
#ifdef AB3D_DOS
    if (!automap_ensure_hash(level, RENDERER_DOS_AUTOMAP_INITIAL_HASH)) {
#else
    if (!automap_ensure_hash(level, 2048u)) {
#endif
        return NULL;
    }

    /* Maintain load factor <= ~0.6 */
    if (level->automap_seen_hash_cap && level->automap_seen_count * 10u >= level->automap_seen_hash_cap * 6u) {
        if (!automap_ensure_hash(level, level->automap_seen_hash_cap * 2u)) {
            return NULL;
        }
    }

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    uint32_t *cached_slot = &g_dos_seen_wall_slots[(gfx_off >> 1) & 255];
    uint32_t slot = *cached_slot;
    uint32_t cached = slot && slot <= level->automap_seen_hash_cap
        ? level->automap_seen_hash[slot - 1] : 0;
    if (cached && cached <= level->automap_seen_count) {
        AutomapSeenWall *wall = &level->automap_seen_walls[cached - 1];
        if (wall->gfx_off == gfx_off &&
            ((wall->x1 == x1 && wall->z1 == z1 && wall->x2 == x2 && wall->z2 == z2) ||
             (wall->x1 == x2 && wall->z1 == z2 && wall->x2 == x1 && wall->z2 == z1))) {
            automap_refresh_seen_wall(level, wall, zone_id, is_door, door_key_id);
            return wall;
        }
    }
#endif
    uint32_t key_plus1 = renderer_automap_seen_key_plus1(gfx_off, x1, z1, x2, z2);
    uint32_t cap = level->automap_seen_hash_cap;
    uint32_t mask = cap - 1u;
    uint32_t h = automap_hash_u32(key_plus1) & mask;
    while (1) {
        uint32_t v = level->automap_seen_hash[h];
        if (v == AUTOMAP_HASH_EMPTY) break;
        {
            uint32_t idx = v - 1u;
            if (idx < level->automap_seen_count) {
                AutomapSeenWall *ew = &level->automap_seen_walls[idx];
                uint32_t ek = renderer_automap_seen_key_plus1(ew->gfx_off, ew->x1, ew->z1, ew->x2, ew->z2);
                if (ek == key_plus1) {
                    /* Existing entry: refresh metadata so stale color assignments self-heal. */
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
                    *cached_slot = h + 1;
#endif
                    automap_refresh_seen_wall(level, ew, zone_id, is_door, door_key_id);
                    return ew;
                }
            }
        }
        h = (h + 1u) & mask;
    }

    if (!automap_ensure_walls(level, level->automap_seen_count + 1u)) {
        return NULL;
    }

    AutomapSeenWall *w = &level->automap_seen_walls[level->automap_seen_count++];
    w->gfx_off = gfx_off;
    w->x1 = x1; w->z1 = z1;
    w->x2 = x2; w->z2 = z2;
    w->is_door = is_door;
    w->door_key_id = door_key_id;
    {
        uint16_t meta = automap_pack_zone_hint(zone_id);
        int is_internal = automap_segment_is_internal_connected(level, x1, z1, x2, z2);
        w->reserved = automap_meta_set_internal(meta, is_internal);
    }

    level->automap_seen_hash[h] = level->automap_seen_count;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    *cached_slot = h + 1;
#endif
    return w;
}

static AB3D_ATTR_UNUSED void automap_mark_seen(LevelState *level,
                                               uint32_t gfx_off,
                                               int16_t zone_id,
                                               int16_t x1, int16_t z1, int16_t x2, int16_t z2,
                                               uint8_t is_door, uint8_t door_key_id)
{
    if (!automap_try_lock()) return;
    automap_mark_seen_locked(level, gfx_off, zone_id, x1, z1, x2, z2, is_door, door_key_id);
    automap_unlock();
}

static void automap_commit_staged_walls(LevelState *level)
{
    uint32_t total_staged = 0;

    if (!level) return;
    for (int slot = 0; slot < RENDERER_AUTOMAP_STAGE_SLOT_COUNT; slot++) {
        total_staged += g_automap_stage_counts[slot];
    }
    if (total_staged == 0u) return;

    automap_lock();
    if (!automap_door_lookup_matches_level(level)) {
        (void)automap_door_lookup_rebuild_locked(level);
    }

    for (int slot = 0; slot < RENDERER_AUTOMAP_STAGE_SLOT_COUNT; slot++) {
        AutomapStagedWall *walls = g_automap_stage_walls[slot];
        uint32_t count = g_automap_stage_counts[slot];
        if (!walls || count == 0u) continue;
        for (uint32_t i = 0; i < count; i++) {
            const AutomapStagedWall *w = &walls[i];
#ifdef AB3D_AMIGA
            unsigned hash=(w->gfx_off>>1)^(w->gfx_off>>11);
            AmigaAutomapCommit *cached=&amiga_automap_commits[hash&1023];
            uint8_t key_mask=automap_get_cached_key_mask(level);
            if(cached->index_plus_one && cached->index_plus_one<=level->automap_seen_count &&
               cached->key_mask==key_mask && cached->input.gfx_off==w->gfx_off &&
               cached->input.zone_id==w->zone_id && cached->input.x1==w->x1 && cached->input.z1==w->z1 &&
               cached->input.x2==w->x2 && cached->input.z2==w->z2) {
                const AutomapSeenWall *seen=&level->automap_seen_walls[cached->index_plus_one-1];
                const AutomapSeenWall *saved=&cached->result;
                if(seen->gfx_off==saved->gfx_off && seen->x1==saved->x1 && seen->z1==saved->z1 &&
                   seen->x2==saved->x2 && seen->z2==saved->z2 && seen->reserved==saved->reserved &&
                   seen->is_door==saved->is_door && seen->door_key_id==saved->door_key_id)continue;
            }
#endif
            int is_door = 0;
            uint8_t key_id = automap_door_key_for_wall_gfx_off(level, w->gfx_off,
                                                                w->x1, w->z1, w->x2, w->z2,
                                                                w->zone_id,
                                                                &is_door);
            AutomapSeenWall *seen=automap_mark_seen_locked(level, w->gfx_off, w->zone_id,
                                     w->x1, w->z1, w->x2, w->z2,
                                     (uint8_t)(is_door ? 1 : 0), key_id);
#ifdef AB3D_AMIGA
            if(seen) {
                cached->input=*w;cached->result=*seen;cached->key_mask=key_mask;
                cached->index_plus_one=(uint32_t)(seen-level->automap_seen_walls)+1;
            } else cached->index_plus_one=0;
#else
            (void)seen;
#endif
        }
    }
    automap_unlock();
}

static inline uint16_t automap_color_for(uint8_t is_door, uint8_t key_id)
{
    if (!is_door) return 0x0FFFu; /* white */
    if (key_id == 0) return 0x0888u; /* grey: door without key */
    if (key_id == 0x80u) return 0x0444u; /* dark grey: switch/condition door */
    return 0x0F0Fu; /* hot pink: any key-locked door */
}

uint16_t renderer_key_condition_bit_color_c12(const GameState *state, int bit_index)
{
    if (!state || bit_index < 0 || bit_index > 3) return 0;
    automap_refresh_key_bit_colors(&state->level);
    return g_automap_key_bit_to_c12[bit_index];
}

int renderer_key_sprite_frame_for_condition_bit(const GameState *state, int bit_index)
{
    if (!state || bit_index < 0 || bit_index > 3) return 0;
    automap_refresh_key_bit_colors(&state->level);
    return (int)g_automap_key_bit_frame_idx[bit_index];
}

uintptr_t renderer_key_sprite_hud_cache_tag(const GameState *state)
{
    if (!state) return 0;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    /* Frame bitmaps depend on shared sprite assets. Per-level key-to-frame
     * selection is separate and must not discard the prepared bitmaps. */
    return automap_key_cache_tag_for_level(NULL);
#else
    return automap_key_cache_tag_for_level(&state->level);
#endif
}

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
void renderer_key_sprite_condition_frames(const GameState *state,int frames[4])
{
    automap_refresh_key_bit_colors(&state->level);
    for(int i=0;i<4;i++)frames[i]=g_automap_key_bit_frame_idx[i];
}
#endif

/* Rasterize key sprite type 5 frame (0..3) to ARGB8888; texel 0 = transparent. Matches automap sampling. */
int renderer_key_sprite_rasterize_frame_argb(int frame_index, uint32_t *out, int stride_pixels)
{
    if (frame_index < 0 || frame_index >= 4 || !out || stride_pixels < 32) return 0;
    if (!g_renderer.sprite_wad[5] || !g_renderer.sprite_ptr[5] || !g_renderer.sprite_pal_data[5]) return 0;

    uint32_t ptr_off = (uint32_t)k_automap_key_ptr_off[frame_index];
    uint16_t down_strip = k_automap_key_down_strip[frame_index];

    const uint8_t *wad = g_renderer.sprite_wad[5];
    size_t wad_size = g_renderer.sprite_wad_size[5];
    const uint8_t *ptr = g_renderer.sprite_ptr[5];
    size_t ptr_size = g_renderer.sprite_ptr_size[5];
    const uint8_t *pal = g_renderer.sprite_pal_data[5];
    size_t pal_size = g_renderer.sprite_pal_size[5];

    uint32_t pal_level_off = 0;
    if (pal_size >= 960u)
        pal_level_off = 64u * 7u;
    if (pal_level_off + 64u > pal_size)
        pal_level_off = 0;

    for (int y = 0; y < 32; y++) {
        for (int x = 0; x < 32; x++) {
            uint32_t *dst = out + x + y * stride_pixels;
            uint32_t entry_off = ptr_off + (uint32_t)x * 4u;
            if (entry_off + 4u > ptr_size) {
                *dst = 0;
                continue;
            }
            const uint8_t *entry = ptr + entry_off;
            uint8_t mode = entry[0];
            uint32_t wad_off = ((uint32_t)entry[1] << 16) | ((uint32_t)entry[2] << 8) | (uint32_t)entry[3];
            if (mode == 0 && wad_off == 0) {
                *dst = 0;
                continue;
            }
            if (wad_off >= wad_size) {
                *dst = 0;
                continue;
            }
            const uint8_t *src = wad + wad_off;
            int row_idx = (int)down_strip + y;
            if (wad_off + (size_t)(row_idx + 1) * 2u > wad_size) {
                *dst = 0;
                continue;
            }
            uint16_t w = sprite_word_read(src+row_idx*2u);
            uint8_t texel;
            if (mode == 0) texel = (uint8_t)(w & 0x1Fu);
            else if (mode == 1) texel = (uint8_t)((w >> 5) & 0x1Fu);
            else texel = (uint8_t)((w >> 10) & 0x1Fu);
            if (texel == 0) {
                *dst = 0;
                continue;
            }
            uint32_t ci = pal_level_off + (uint32_t)texel * 2u;
            if (ci + 1u >= pal_size) {
                *dst = 0;
                continue;
            }
            uint16_t c12 = sprite_palette_read_c12(pal + ci);
            uint32_t argb = amiga12_to_argb(c12);
            *dst = (argb & 0x00FFFFFFu) | 0xFF000000u;
        }
    }
    return 1;
}

void renderer_automap_lock(void)
{
    automap_lock();
}

void renderer_automap_unlock(void)
{
    automap_unlock();
}

static uint32_t automap_prealloc_estimate_walls(const LevelState *level)
{
#ifdef AB3D_DOS
    /* Reserve from the map size on memory-limited PCs. The existing growth
     * path still retains every discovered segment if clipping adds more. */
    return level && level->num_floor_lines > 0 ? (uint32_t)level->num_floor_lines : 256u;
#else
    (void)level;
    /* Deliberately over-allocate to keep automap inserts allocation-free during
     * gameplay. 262,144 walls ~= 4 MiB for wall entries (+ hash table). */
    return 262144u;
#endif
}

bool renderer_automap_preallocate_for_level(LevelState *level)
{
    uint32_t want_walls;
    uint32_t want_hash;

    if (!level) return false;

    want_walls = automap_prealloc_estimate_walls(level);
    if (want_walls < level->automap_seen_count)
        want_walls = level->automap_seen_count;
    if (want_walls == 0) return false;

    automap_lock();
    bool walls_ready = automap_ensure_walls(level, want_walls) != 0;
    bool full_reservation = walls_ready;
#ifdef AB3D_DOS
    /* Large levels can exhaust a fragmented 4 MB heap with a full-map
     * reservation. Start with enough room for nearby walls and let the
     * existing growth path expand as the player explores. */
    if (!walls_ready) {
        walls_ready = automap_ensure_walls(level, level->automap_seen_count) != 0;
        want_walls = level->automap_seen_cap;
    }
    want_hash = RENDERER_DOS_AUTOMAP_INITIAL_HASH;
#else
    want_hash = 1024u;
#endif
    /* Keep hash load factor <= ~0.6 to match runtime insert policy. */
    while (want_hash < want_walls ||
           ((uint64_t)want_hash * 6u) < ((uint64_t)want_walls * 10u)) {
        if (want_hash > UINT32_MAX / 2u) {
            want_hash = (1u << 31);
            break;
        }
        want_hash <<= 1u;
    }

    bool hash_ready = automap_ensure_hash(level, want_hash) != 0;
    full_reservation = full_reservation && hash_ready;
#ifdef AB3D_DOS
    if (!hash_ready) {
        want_hash = RENDERER_DOS_AUTOMAP_INITIAL_HASH;
        while (want_hash < level->automap_seen_count * 2u) want_hash <<= 1u;
        hash_ready = automap_ensure_hash(level, want_hash) != 0;
    }
    /* Reserve the first stage before the optional HUD samples use the
     * remaining level heap. Later growth can also reclaim those samples. */
    bool stage_ready = automap_stage_ensure_slot_capacity(RENDERER_AUTOMAP_STAGE_MAIN_SLOT,64) != 0;
#else
    bool stage_ready = true;
#endif
    (void)automap_door_lookup_rebuild_locked(level);
    automap_unlock();

    /* Force a fresh per-frame recompute when the first frame for this level renders. */
    automap_key_mask_cache_reset();
    /* A compact reservation is sufficient to begin exploring, but leave
     * the rest of that tight heap available for gameplay and map growth. */
    return full_reservation && walls_ready && hash_ready && stage_ready;
}

static int automap_view_offset(int32_t value, int32_t divisor, int height)
{
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    /* Native wall coordinates are differences of two signed map words.
     * At supported heights their scaled product fits in a CPU longword. */
    if ((unsigned)height <= RENDER_INTERNAL_MAX_DIM && value >= -65535 && value <= 65535)
        return (value * height) / (divisor * RENDER_DEFAULT_HEIGHT);
#endif
    return (int)renderer_divide_i64_i32((int64_t)value * height,
                                        divisor * RENDER_DEFAULT_HEIGHT);
}

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
static int automap_marker_offset(int32_t component,int length)
{
    int32_t scaled = component * length;
    return (scaled + (scaled < 0 ? -16384 : 16384)) / 32768;
}
#endif

int renderer_automap_collect_line_segments(GameState *state,
                                           int *x0, int *y0, int *x1, int *y1,
                                           uint16_t *c12, int max_lines, int w, int h)
{
    if (!state || max_lines < 1 || w < 1 || h < 1 || !x0 || !y0 || !x1 || !y1 || !c12) return 0;
    LevelState *level = &state->level;

    PlayerState *plr = (state->mode == MODE_SLAVE) ? &state->plr2 : &state->plr1;
    int16_t px = (int16_t)(plr->xoff >> 16);
    int16_t pz = (int16_t)(plr->zoff >> 16);

    int cx = w / 2;
    int cy = h / 2;
    const int mx = w - 1; /* horizontal flip: x' = mx - x */

    int32_t map_scale = g_automap_units_per_px;
    if (map_scale < 1) map_scale = 1;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    /* Reject wholly offscreen segments in world space before projecting
     * their four coordinates. Allow two display pixels for the shadow. */
    int64_t denominator = (int64_t)map_scale * RENDER_DEFAULT_HEIGHT;
    int32_t x_limit = (int32_t)(((w/2+2)*denominator + h-1)/h);
    int32_t y_limit = (int32_t)(((h/2+2)*denominator + h-1)/h);
#endif

    int n = 0;
    /* Reserve last 3 slots for the player arrow so overlay draws walls first, player on top. */
    int wall_cap = (max_lines >= 3) ? (max_lines - 3) : max_lines;

    uint32_t now_ms = SDL_GetTicks();
    int refresh_doors = (g_automap_last_door_refresh_ms == 0u) ||
        (now_ms - g_automap_last_door_refresh_ms >= 250u);
    if (refresh_doors)
        g_automap_last_door_refresh_ms = now_ms;

    automap_lock();
    if (level->automap_seen_walls && level->automap_seen_count != 0) {
        automap_refresh_key_bit_colors(level);

        for (uint32_t i = 0; i < level->automap_seen_count && n < wall_cap; i++) {
        AutomapSeenWall *sw = &level->automap_seen_walls[i];
        uint8_t is_door = sw->is_door;
        uint8_t key_id = sw->door_key_id;
        /* Door state / key pickup: expensive scan — not every frame (was freezing the game). */
        if (is_door && refresh_doors) {
            int now_is_door = 0;
            int16_t zone_hint = automap_unpack_zone_hint(sw->reserved);
            uint8_t now_key_id = automap_door_key_for_wall_gfx_off(level, sw->gfx_off,
                                                                    sw->x1, sw->z1, sw->x2, sw->z2,
                                                                    zone_hint,
                                                                    &now_is_door);
            if (now_is_door && now_key_id != key_id) {
                key_id = now_key_id;
                sw->door_key_id = now_key_id;
            }
        }
        int32_t ax0 = (int32_t)sw->x1 - (int32_t)px;
        int32_t az0 = (int32_t)sw->z1 - (int32_t)pz;
        int32_t ax1 = (int32_t)sw->x2 - (int32_t)px;
        int32_t az1 = (int32_t)sw->z2 - (int32_t)pz;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
        if ((ax0 < -x_limit && ax1 < -x_limit) || (ax0 > x_limit && ax1 > x_limit) ||
            (az0 < -y_limit && az1 < -y_limit) || (az0 > y_limit && az1 > y_limit)) continue;
#endif
        int wx0 = cx + automap_view_offset(ax0, map_scale, h);
        int wy0 = cy + automap_view_offset(az0, map_scale, h);
        int wx1 = cx + automap_view_offset(ax1, map_scale, h);
        int wy1 = cy + automap_view_offset(az1, map_scale, h);
        x0[n] = mx - wx0;
        y0[n] = wy0;
        x1[n] = mx - wx1;
        y1[n] = wy1;
        {
            /* Internal edge dimming uses metadata from automap_mark_seen only. Per-frame
             * automap_segment_is_internal_connected here was O(seen * floor_lines) and froze. */
            uint16_t meta = sw->reserved;
            c12[n] = automap_color_for(is_door, key_id);
            if (automap_meta_internal_known(meta) && automap_meta_internal(meta))
                c12[n] = (uint16_t)(c12[n] | RENDERER_AUTOMAP_SEGFLAG_INTERNAL);
        }
        n++;
        }
    }
    automap_unlock();

    /* Player arrow (after walls so the SDL/GL overlay draws it last). */
    if (max_lines >= 3 && n + 3 <= max_lines) {
        uint16_t cw = (uint16_t)(0x0FFFu | RENDERER_AUTOMAP_SEGFLAG_PLAYER);
        int ang = (int)(plr->angpos & 0x1FFF);
        int32_t fx = (int32_t)sin_lookup(ang);
        int32_t fz = (int32_t)cos_lookup(ang);
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
        /* Keep the player's heading legible at every native zoom level. */
        int len = h / 30;
        if (len < 5) len = 5;
        int tipx = cx + automap_marker_offset(fx,len);
        int tipy = cy + automap_marker_offset(fz,len);
#else
        int32_t len = 40;
        int tipx = cx + automap_view_offset(fx * len, 32768, h);
        int tipy = cy + automap_view_offset(fz * len, 32768, h);
#endif
        int aL = (ang + (ANGLE_FULL * 3) / 8) & ANGLE_MASK;
        int aR = (ang + (ANGLE_FULL * 5) / 8) & ANGLE_MASK;
        int32_t lx = (int32_t)sin_lookup(aL);
        int32_t lz = (int32_t)cos_lookup(aL);
        int32_t rx = (int32_t)sin_lookup(aR);
        int32_t rz = (int32_t)cos_lookup(aR);
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
        int wing = len * 3 / 4;
        int lox = tipx + automap_marker_offset(lx,wing);
        int loy = tipy + automap_marker_offset(lz,wing);
        int rox = tipx + automap_marker_offset(rx,wing);
        int roy = tipy + automap_marker_offset(rz,wing);
#else
        int wing = 20;
        int lox = tipx + automap_view_offset(lx * wing, 32768, h);
        int loy = tipy + automap_view_offset(lz * wing, 32768, h);
        int rox = tipx + automap_view_offset(rx * wing, 32768, h);
        int roy = tipy + automap_view_offset(rz * wing, 32768, h);
#endif

        x0[n] = mx - cx; y0[n] = cy; x1[n] = mx - tipx; y1[n] = tipy; c12[n] = cw; n++;
        x0[n] = mx - tipx; y0[n] = tipy; x1[n] = mx - lox; y1[n] = loy; c12[n] = cw; n++;
        x0[n] = mx - tipx; y0[n] = tipy; x1[n] = mx - rox; y1[n] = roy; c12[n] = cw; n++;
    }
    return n;
}

/* -----------------------------------------------------------------------
 * SCALE table (from Macros.i)
 *
 * Amiga SCALE macro (Macros.i): d6 0..64 -> LUT block offset. 32 blocks of 64 bytes.
 *   d6=0  = closest (brightest), d6=64 = farthest (dimmest).
 * ----------------------------------------------------------------------- */
static const uint16_t wall_scale_table[65] = {
    64*0,  64*1,  64*1,  64*2,  64*2,  64*3,  64*3,  64*4,
    64*4,  64*5,  64*5,  64*6,  64*6,  64*7,  64*7,  64*8,
    64*8,  64*9,  64*9,  64*10, 64*10, 64*11, 64*11, 64*12,
    64*12, 64*13, 64*13, 64*14, 64*14, 64*15, 64*15,        /* d6 0..30 */
    64*16, 64*16, 64*17, 64*17, 64*18, 64*18, 64*19, 64*19,
    64*20, 64*20, 64*21, 64*21, 64*22, 64*22, 64*23, 64*23,
    64*24, 64*24, 64*25, 64*25, 64*26, 64*26, 64*27, 64*27,
    64*28, 64*28, 64*29, 64*29, 64*30, 64*30, 64*31, 64*31, 64*31, 64*31  /* d6 31..64 */
};

/* AB3DI.s floorbright table (index 0..28 -> FloorPalScaled level 0..14). */
static const uint8_t floor_bright_level_table[29] = {
    0, 1, 1, 2, 2, 3, 3, 4, 4, 5,
    5, 6, 6, 7, 7, 8, 8, 9, 9, 10,
    10, 11, 11, 12, 12, 13, 13, 14, 14
};

#define FLOOR_PAL_LEVEL_COUNT 15

/*
 * RenderSliceContext layout is tuned for cache efficiency:
 *   - wall_cache_cw[32] (64 B) starts at offset 0 = exactly 1 cache line
 *   - wall_cache_rgb[32] (128 B) follows at offset 64 = 2 cache lines
 *   - Per-column metadata and clip fields pack into cache line 3
 *   - Cold floor span caches (~23 KB, lazily filled) go last
 * The struct itself is cache-line-aligned so the hot arrays land on
 * cache-line boundaries for every stack / heap instance.
 */
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4324) /* structure was padded due to alignment specifier */
#endif
typedef AB3D_CACHELINE_ALIGN struct {
    /* ---- Hot: per-pixel wall shade LUT (inner loop reads) ---- */
    RendererPixel wall_cache_cw[32];          /* 64 B — cache line 0 */
    uint32_t wall_cache_rgb[32];         /* 128 B — cache lines 1-2 */

    /* ---- Warm: per-column wall state ---- */
    const uint8_t *wall_cache_pal;
    const uint8_t *cur_wall_pal;
    uint16_t wall_cache_block_off;
    int16_t  wall_cache_valid;

    /* ---- Warm: clip bounds (few reads per column) ---- */
    int16_t left_clip;
    int16_t right_clip;
    int16_t top_clip;
    int16_t bot_clip;
    int16_t strip_left;
    int16_t strip_right;
    int16_t wall_top_clip;
    int16_t wall_bot_clip;
    const int16_t *foreground_floor_occlude_top;
#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
    int16_t foreground_floor_min_top,foreground_floor_max_top;
#endif
    RendererZoneTraceFloorStats *active_floor_trace_stats;
    int16_t slice_left;
    int16_t slice_right;
    int16_t automap_stage_slot;
    int16_t pick_zone_id;
    uint32_t pick_graphic;
    uint32_t pick_object;
    uint8_t pick_player_id;
    int8_t  fill_screen_water;
    int8_t  update_column_clip;
    uint8_t profile_collect_stats;
    uint8_t transparent_wall;
    uint8_t _profile_pad[2];
    const RendererWorldZonePrepass *zone_prepass;
    RendererWorkloadStats workload_stats;

#ifdef AB3D_DOS_INDEXED
    const uint8_t *indexed_wall_pal_src;
    unsigned indexed_wall_pal_epoch;
    const RendererPixel *indexed_wall_pal_selected;
    RendererPixel indexed_wall_pal[1024];
#endif
    /* ---- Cold: floor palette span cache (lazily populated) ---- */
    const uint8_t *floor_pal_cache_src;
    uint8_t  floor_pal_cache_all_levels_ready;
    uint8_t  floor_pal_cache_valid[FLOOR_PAL_LEVEL_COUNT];
    const RendererPixel *floor_pal_cw_levels[FLOOR_PAL_LEVEL_COUNT];
    const uint32_t *floor_pal_rgb_levels[FLOOR_PAL_LEVEL_COUNT];
    RendererPixel floor_span_cw_cache[FLOOR_PAL_LEVEL_COUNT][256];
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    uint32_t (*floor_span_rgb_cache)[256]; /* No ARGB raster channel on DOS. */
#else
    uint32_t floor_span_rgb_cache[FLOOR_PAL_LEVEL_COUNT][256];
#endif
} RenderSliceContext;
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

static void render_slice_context_reset(RenderSliceContext *ctx,
                                       int16_t left, int16_t right,
                                       int16_t top, int16_t bot)
{
    ctx->left_clip = left;
    ctx->right_clip = right;
    ctx->top_clip = top;
    ctx->bot_clip = bot;
    ctx->wall_top_clip = -1;
    ctx->wall_bot_clip = -1;
    ctx->foreground_floor_occlude_top = NULL;
#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
    ctx->foreground_floor_min_top=0;
    ctx->foreground_floor_max_top=INT16_MAX;
#endif
    ctx->active_floor_trace_stats = NULL;
    ctx->slice_left = left;
    ctx->slice_right = right;
    /* Preserve caller-assigned stage slot (worker slot vs main slot). */
    ctx->pick_zone_id = -1;
    ctx->pick_graphic = UINT32_MAX;
    ctx->pick_object = UINT32_MAX;
    ctx->pick_player_id = 0;
    ctx->cur_wall_pal = NULL;
    ctx->fill_screen_water = 0;
}

static void render_slice_context_init(RenderSliceContext *ctx,
                                      int16_t left, int16_t right,
                                      int16_t top, int16_t bot)
{
    /* Zero only the hot/warm portion (wall caches + clip fields, ~240 B).
     * The cold floor span caches (~23 KB) are lazily populated and guarded
     * by floor_pal_cache_valid[], so we just zero the validity flags and
     * the source pointer instead of memset'ing the entire struct. */
    memset(ctx->wall_cache_cw, 0, sizeof(ctx->wall_cache_cw));
    memset(ctx->wall_cache_rgb, 0, sizeof(ctx->wall_cache_rgb));
    ctx->wall_cache_pal = NULL;
    ctx->wall_cache_valid = 0;
    renderer_workload_stats_reset(&ctx->workload_stats);
    ctx->profile_collect_stats = g_renderer_profile_collect_stats ? 1u : 0u;
    ctx->zone_prepass = NULL;
#ifdef AB3D_DOS_INDEXED
    ctx->indexed_wall_pal_src = NULL;
#endif
    ctx->floor_pal_cache_src = NULL;
    ctx->floor_pal_cache_all_levels_ready = 0u;
    memset(ctx->floor_pal_cache_valid, 0, sizeof(ctx->floor_pal_cache_valid));
    memset(ctx->floor_pal_cw_levels, 0, sizeof(ctx->floor_pal_cw_levels));
    memset(ctx->floor_pal_rgb_levels, 0, sizeof(ctx->floor_pal_rgb_levels));
    ctx->strip_left = left;
    ctx->strip_right = right;
    ctx->automap_stage_slot = RENDERER_AUTOMAP_STAGE_MAIN_SLOT;
    render_slice_context_reset(ctx, left, right, top, bot);
    ctx->wall_cache_block_off = 0xFFFFu;
    ctx->update_column_clip = 1;
    ctx->transparent_wall = 0;
}

static inline uint8_t *renderer_active_buf(void)
{
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    return NULL;
#else
    return g_renderer.buffer;
#endif
}

static inline uint32_t *renderer_active_rgb(void)
{
    return g_renderer.rgb_buffer;
}

static inline RendererPixel *renderer_active_cw(void)
{
    return g_renderer.cw_buffer;
}

static inline uint16_t *renderer_active_pick_zone(void)
{
    if (!g_pick_capture_active) return NULL;
    return g_pick_zone_buffer;
}

static inline uint8_t *renderer_active_pick_player(void)
{
    if (!g_pick_capture_active) return NULL;
    return g_pick_player_buffer;
}

uint32_t *renderer_get_graphic_pick_target(void)
{
    return g_pick_capture_active ? g_pick_graphic_buffer : NULL;
}

static inline uint16_t renderer_pick_zone_encode(int16_t zone_id)
{
    if (zone_id < 0) return RENDERER_PICK_ZONE_NONE;
    return (uint16_t)zone_id;
}

static void renderer_pick_clear_active_buffers(void)
{
    int w = g_renderer.width;
    int h = g_renderer.height;
    size_t count;
    if (!g_pick_zone_buffer || !g_pick_player_buffer) return;
    if (w <= 0 || h <= 0) return;
    count = (size_t)w * (size_t)h;
    memset(g_pick_zone_buffer, 0xFF, count * sizeof(uint16_t));
    memset(g_pick_player_buffer, 0, count * sizeof(uint8_t));
    if (g_pick_graphic_buffer) memset(g_pick_graphic_buffer, 0xFF, count * sizeof(uint32_t));
}

static inline void renderer_pick_mark_row_span(const RenderSliceContext *ctx,
                                               int y, int xl, int xr,
                                               uint16_t zone_value)
{
    uint16_t *pick_zone = renderer_active_pick_zone();
    uint8_t *pick_player = renderer_active_pick_player();
    uint32_t *pick_graphic = renderer_get_graphic_pick_target();
    int w = g_renderer.width;
    size_t row;
    if ((!pick_zone && !pick_player) || !ctx) return;
    if (w <= 0 || y < 0 || y >= g_renderer.height) return;
    if (xl < 0) xl = 0;
    if (xr >= w) xr = w - 1;
    if (xl > xr) return;
    row = (size_t)y * (size_t)w + (size_t)xl;
    if (pick_zone) {
        for (int x = xl; x <= xr; x++) pick_zone[row + (size_t)(x - xl)] = zone_value;
    }
    if (pick_player) {
        memset(pick_player + row, 0, (size_t)(xr - xl + 1));
    }
    if (pick_graphic) for (int x = xl; x <= xr; x++) pick_graphic[row + (size_t)(x - xl)] = ctx->pick_graphic;
}

static inline void renderer_pick_mark_wall_column(const RenderSliceContext *ctx,
                                                  int x, int ct, int cb,
                                                  int do_ext_l, int do_ext_r,
                                                  int top_ext, int bot_ext)
{
    uint16_t *pick_zone = renderer_active_pick_zone();
    uint8_t *pick_player = renderer_active_pick_player();
    uint32_t *pick_graphic = renderer_get_graphic_pick_target();
    uint16_t zone_value;
    int w = g_renderer.width;
    size_t pix;
    if ((!pick_zone && !pick_player) || !ctx) return;
    if (w <= 0 || x < 0 || x >= w || ct > cb) return;

    zone_value = renderer_pick_zone_encode(ctx->pick_zone_id);
    pix = (size_t)ct * (size_t)w + (size_t)x;
    for (int y = ct; y <= cb; y++) {
        if (pick_graphic) {
            pick_graphic[pix] = ctx->pick_graphic;
            if (do_ext_l && x > 0) pick_graphic[pix - 1] = ctx->pick_graphic;
            if (do_ext_r && x + 1 < w) pick_graphic[pix + 1] = ctx->pick_graphic;
        }
        if (pick_zone) {
            pick_zone[pix] = zone_value;
            if (do_ext_l && x > 0) pick_zone[pix - 1] = zone_value;
            if (do_ext_r && x + 1 < w) pick_zone[pix + 1] = zone_value;
        }
        if (pick_player) {
            pick_player[pix] = 0;
            if (do_ext_l && x > 0) pick_player[pix - 1] = 0;
            if (do_ext_r && x + 1 < w) pick_player[pix + 1] = 0;
        }
        pix += (size_t)w;
    }

    if (top_ext && ct > 0) {
        size_t up = ((size_t)(ct - 1) * (size_t)w) + (size_t)x;
        if (pick_zone) pick_zone[up] = zone_value;
        if (pick_graphic) pick_graphic[up] = ctx->pick_graphic;
        if (pick_player) pick_player[up] = 0;
    }
    if (bot_ext && cb + 1 < g_renderer.height) {
        size_t dn = ((size_t)(cb + 1) * (size_t)w) + (size_t)x;
        if (pick_zone) pick_zone[dn] = zone_value;
        if (pick_graphic) pick_graphic[dn] = ctx->pick_graphic;
        if (pick_player) pick_player[dn] = 0;
    }
}

uint32_t *renderer_get_active_rgb_target(void)
{
    return renderer_active_rgb();
}

RendererPixel *renderer_get_active_cw_target(void)
{
    return renderer_active_cw();
}

void renderer_set_rgb_raster_expand(int enabled)
{
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    if(enabled){fprintf(stderr,"Native rendering uses color-word output only\n");exit(1);}
#else
    g_renderer_rgb_raster_expand = enabled ? 1 : 0;
#endif
}

int renderer_get_rgb_raster_expand(void)
{
    return g_renderer_rgb_raster_expand;
}

#ifndef AB3D_NO_THREADS
static int8_t merge_fill_screen_water(int8_t a, int8_t b)
{
    if (a > 0 || b > 0) return 0x0F;
    if (a < 0 || b < 0) return (int8_t)-1;
    return 0;
}

static int renderer_thread_worker_main(void *userdata)
{
    RendererThreadWorker *worker = (RendererThreadWorker*)userdata;
    RendererThreadPool *pool = &g_renderer_thread_pool;
    int last_job_generation = 0;
    if (!worker) return 0;

    if (worker->index < 0 || worker->index >= pool->worker_count ||
        !pool->worker_sems[worker->index] || !pool->done_sem) {
        return 0;
    }

    last_job_generation = SDL_AtomicGet(&pool->job_generation);

    for (;;) {
        SDL_SemWait(pool->worker_sems[worker->index]);

        if (SDL_AtomicGet(&pool->stop)) {
            renderer_floor_fast_release_scratch();
            renderer_zone_trace_floor_stats_release_scratch();
            return 0;
        }

        {
            int job_generation = SDL_AtomicGet(&pool->job_generation);
            if (job_generation == last_job_generation) {
                /* Ignore duplicate/stale wakeups; each worker runs at most once per dispatch. */
                continue;
            }
            SDL_MemoryBarrierAcquire();
            last_job_generation = job_generation;
        }

        const int active = (worker->index < pool->active_workers);
        const int16_t col_start = worker->col_start;
        const int16_t col_end = worker->col_end;
        const RendererThreadJobType job_type = pool->job_type;
        GameState *state = pool->job_state;
        const RendererWorldZonePrepass *world_zone_prepass = pool->world_zone_prepass;
        uint32_t frame_idx = pool->frame_idx;
        int trace_clip = pool->trace_clip;
        int8_t tint_fill_screen_water = pool->tint_fill_screen_water;
        const uint32_t *post_src_rgb = pool->post_src_rgb;
        const RendererPixel *post_src_cw = pool->post_src_cw;
        uint32_t *post_dst_rgb = pool->post_dst_rgb;
        RendererPixel *post_dst_cw = pool->post_dst_cw;

        int8_t fill_screen_water = 0;
        RendererWorkloadStats world_stats;
        renderer_workload_stats_reset(&world_stats);
        if (active && col_start < col_end) {
            if (job_type == RENDERER_THREAD_JOB_WORLD && state) {
                /* Preserve frame history in this worker's disjoint columns.
                 * Copying the entire image on the main thread first adds a
                 * serial memory pass and transfers its cache ownership. */
                renderer_prefill_color_columns(col_start, col_end);
                /* Pre-size thread-local scratch once at the start of this worker
                 * job so we avoid first-use reallocs inside hot zone loops. */
                {
                    int w = g_renderer.width;
                    int h = g_renderer.height;
                    if (h > 0) {
                        (void)renderer_poly_edge_ensure_h(h);
#if AB3D_ENABLE_FLOOR_COL_FAST && AB3D_CW_COL_MAJOR
                        (void)renderer_floor_fast_ensure_rows_capacity(h);
#endif
                    }
                    if (w > 0) {
#if AB3D_ENABLE_FLOOR_COL_FAST && AB3D_CW_COL_MAJOR
                        (void)renderer_poly_col_ensure_w(w);
                        (void)renderer_floor_fast_ensure_cols_capacity(w);
#endif
                        (void)renderer_viewer_floor_occlude_get_scratch(w);
                    }
                }
                renderer_draw_world_slice(state, world_zone_prepass,
                                          col_start, col_end,
                                          frame_idx, trace_clip,
                                          worker->index,
                                          &fill_screen_water, &world_stats);
                if (state->cfg_weapon_draw && !s_weapon_post_gl_active)
                    renderer_draw_gun_columns(state, col_start, col_end);
            } else if (job_type == RENDERER_THREAD_JOB_WATER_TINT) {
                renderer_apply_underwater_tint_slice(tint_fill_screen_water,
                                                     0, (int16_t)g_renderer.height,
                                                     col_start, col_end,
                                                     post_src_rgb, post_src_cw,
                                                     post_dst_rgb, post_dst_cw);
            }
            AB3D_NT_STORE_FENCE();
        }

        worker->fill_screen_water = fill_screen_water;
        if (worker->index >= 0 && worker->index < RENDERER_MAX_THREADS) {
            pool->worker_world_stats[worker->index] = world_stats;
        }
        if (active) {
            /* SDL_AtomicAdd returns the value before the add; last worker sees previous==1. */
            int prev = SDL_AtomicAdd(&pool->pending_workers, -1);
            if (prev == 1) {
                SDL_SemPost(pool->done_sem);
            }
        }
    }
}

static void renderer_threads_shutdown(void)
{
    RendererThreadPool *pool = &g_renderer_thread_pool;

    SDL_AtomicSet(&pool->stop, 1);
    for (int i = 0; i < pool->worker_count; i++) {
        if (pool->worker_sems[i]) {
            SDL_SemPost(pool->worker_sems[i]);
        }
    }

    for (int i = 0; i < pool->worker_count; i++) {
        if (pool->workers[i].thread) {
            SDL_WaitThread(pool->workers[i].thread, NULL);
            pool->workers[i].thread = NULL;
        }
    }

    if (pool->done_sem) {
        SDL_DestroySemaphore(pool->done_sem);
        pool->done_sem = NULL;
    }
    for (int i = 0; i < RENDERER_MAX_THREADS; i++) {
        if (pool->worker_sems[i]) {
            SDL_DestroySemaphore(pool->worker_sems[i]);
            pool->worker_sems[i] = NULL;
        }
    }

    pool->initialized = 0;
    pool->worker_count = 0;
    pool->cpu_count = 0;
    SDL_AtomicSet(&pool->pending_workers, 0);
    pool->active_workers = 0;
    SDL_AtomicSet(&pool->stop, 0);
}

static void renderer_threads_init(void)
{
    RendererThreadPool *pool = &g_renderer_thread_pool;
    memset(pool, 0, sizeof(*pool));
    pool->last_logged_strip_width = -1;
    pool->last_logged_workers = -1;

    int cpu_count = SDL_GetCPUCount();
    if (cpu_count < 1) cpu_count = 1;
#if defined(__EMSCRIPTEN__)
    {
        int hw = renderer_emscripten_hw_concurrency();
        if (hw > cpu_count) {
            printf("[RENDERER] threading: SDL_GetCPUCount()=%d, using %d from navigator.hardwareConcurrency (wasm)\n",
                   cpu_count, hw);
            cpu_count = hw;
        }
    }
#endif
    if (cpu_count > RENDERER_MAX_THREADS) cpu_count = RENDERER_MAX_THREADS;
    pool->cpu_count = cpu_count;

    if (cpu_count <= 1) {
        printf("[RENDERER] threading: CPU count=%d (single-threaded runtime)\n", cpu_count);
        pool->initialized = 1;
        return;
    }

    pool->done_sem = SDL_CreateSemaphore(0);
    if (!pool->done_sem) {
        printf("[RENDERER] threading: disabled (failed to create done semaphore)\n");
        renderer_threads_shutdown();
        return;
    }

    pool->worker_count = cpu_count;
    for (int i = 0; i < pool->worker_count; i++) {
        pool->worker_sems[i] = SDL_CreateSemaphore(0);
        if (!pool->worker_sems[i]) {
            printf("[RENDERER] threading: disabled (failed to create worker semaphore %d)\n", i);
            pool->worker_count = i;
            renderer_threads_shutdown();
            pool->initialized = 1;
            return;
        }
    }

    for (int i = 0; i < pool->worker_count; i++) {
        pool->workers[i].index = i;
        pool->workers[i].col_start = 0;
        pool->workers[i].col_end = 0;
        pool->workers[i].fill_screen_water = 0;
        renderer_workload_stats_reset(&pool->worker_world_stats[i]);
        pool->workers[i].thread = SDL_CreateThread(renderer_thread_worker_main,
                                                   "ab3d_render_worker",
                                                   &pool->workers[i]);
        if (!pool->workers[i].thread) {
            printf("[RENDERER] threading: failed to create worker %d; falling back to single-threaded\n", i);
            pool->worker_count = i;
            renderer_threads_shutdown();
            pool->initialized = 1;
            return;
        }
    }

    pool->initialized = 1;
    printf("[RENDERER] threading: initialized %d worker thread(s), cpu_count=%d\n",
           pool->worker_count, pool->cpu_count);
}

static int renderer_prepare_worker_columns(RendererThreadPool *pool, int width,
                                           int log_columns)
{
    int active_workers = pool->worker_count;
    int worker_cap = g_renderer_thread_max_workers;
    if (worker_cap <= 0) worker_cap = pool->worker_count;
    if (worker_cap > RENDERER_MAX_THREADS) worker_cap = RENDERER_MAX_THREADS;
    if (active_workers > width) active_workers = width;
    if (active_workers > worker_cap) {
        active_workers = worker_cap;
    }
    {
        int max_workers_by_cols = width / RENDERER_MIN_COLS_PER_WORKER;
        if (max_workers_by_cols < 1) max_workers_by_cols = 1;
        if (active_workers > max_workers_by_cols) active_workers = max_workers_by_cols;
    }
    if (active_workers <= 0) return 0;

    int32_t bounds[RENDERER_MAX_THREADS + 1];
    for (int i = 0; i <= active_workers; i++) {
        bounds[i] = (int32_t)(((int64_t)i * (int64_t)width) / (int64_t)active_workers);
    }

    for (int i = 0; i < active_workers; i++) {
        pool->workers[i].col_start = (int16_t)bounds[i];
        pool->workers[i].col_end = (int16_t)bounds[i + 1];
        pool->workers[i].fill_screen_water = 0;
        renderer_workload_stats_reset(&pool->worker_world_stats[i]);
    }
    for (int i = active_workers; i < pool->worker_count; i++) {
        pool->workers[i].col_start = 0;
        pool->workers[i].col_end = 0;
        pool->workers[i].fill_screen_water = 0;
        renderer_workload_stats_reset(&pool->worker_world_stats[i]);
    }

    if (log_columns && (pool->last_logged_strip_width != width || pool->last_logged_workers != active_workers)) {
        printf("[RENDERER] threading: dispatch %d column strip(s) over width=%d\n",
               active_workers, width);
        for (int i = 0; i < active_workers; i++) {
            printf("[RENDERER] threading: cols %d = [%d,%d)\n",
                   i, (int)pool->workers[i].col_start, (int)pool->workers[i].col_end);
        }
        pool->last_logged_strip_width = width;
        pool->last_logged_workers = active_workers;
    }

    return active_workers;
}

static int renderer_dispatch_threaded_world(GameState *state,
                                            const RendererWorldZonePrepass *zone_prepass,
                                            uint32_t frame_idx,
                                            int trace_clip, int8_t *out_fill_screen_water,
                                            RendererWorkloadStats *out_workload_stats)
{
    RendererThreadPool *pool = &g_renderer_thread_pool;
    g_prof_last_world_workers = 0;
    if (out_workload_stats) renderer_workload_stats_reset(out_workload_stats);
    if (!pool->initialized || pool->worker_count <= 0 || pool->cpu_count <= 1) return 0;
    if (!state) return 0;
    if (!zone_prepass) return 0;

    int width = g_renderer.width;
    if (width <= 0) return 0;

    int active_workers = renderer_prepare_worker_columns(pool, width, 1);
    if (active_workers <= 0) {
        return 0;
    }

    pool->job_state = state;
    pool->world_zone_prepass = zone_prepass;
    pool->frame_idx = frame_idx;
    pool->trace_clip = trace_clip;
    pool->job_type = RENDERER_THREAD_JOB_WORLD;
    pool->tint_fill_screen_water = 0;
    pool->post_src_rgb = NULL;
    pool->post_src_cw = NULL;
    pool->post_dst_rgb = NULL;
    pool->post_dst_cw = NULL;
    pool->active_workers = active_workers;
    SDL_AtomicSet(&pool->pending_workers, active_workers);
    SDL_AtomicAdd(&pool->job_generation, 1);
    SDL_MemoryBarrierRelease();
    for (int i = 0; i < active_workers; i++) {
        SDL_SemPost(pool->worker_sems[i]);
    }

    SDL_SemWait(pool->done_sem);

    int8_t fill_screen_water = 0;
    RendererWorkloadStats merged_stats;
    renderer_workload_stats_reset(&merged_stats);
    for (int i = 0; i < active_workers; i++) {
        fill_screen_water = merge_fill_screen_water(fill_screen_water, pool->workers[i].fill_screen_water);
        renderer_workload_stats_add(&merged_stats, &pool->worker_world_stats[i]);
    }
    g_prof_last_world_workers = active_workers;

    if (out_fill_screen_water) *out_fill_screen_water = fill_screen_water;
    if (out_workload_stats) *out_workload_stats = merged_stats;
    return 1;
}

static int renderer_dispatch_threaded_underwater_tint(int8_t fill_screen_water)
{
    RendererThreadPool *pool = &g_renderer_thread_pool;
    g_prof_last_tint_workers = 0;
    if (!pool->initialized || pool->worker_count <= 0 || pool->cpu_count <= 1) return 0;
    if (fill_screen_water <= 0) return 0;

    RendererState *r = &g_renderer;
    if (!r->rgb_buffer || !r->cw_buffer) return 0;

    int width = r->width;
    int height = r->height;
    if (width <= 0 || height <= 0) return 0;

    int active_workers = renderer_prepare_worker_columns(pool, width, 0);
    if (active_workers <= 0) {
        return 0;
    }

    pool->job_state = NULL;
    pool->world_zone_prepass = NULL;
    pool->frame_idx = 0;
    pool->trace_clip = 0;
    pool->job_type = RENDERER_THREAD_JOB_WATER_TINT;
    pool->tint_fill_screen_water = fill_screen_water;
    pool->post_src_rgb = r->rgb_buffer;
    pool->post_src_cw = r->cw_buffer;
    pool->post_dst_rgb = r->rgb_buffer;
    pool->post_dst_cw = r->cw_buffer;
    pool->active_workers = active_workers;
    SDL_AtomicSet(&pool->pending_workers, active_workers);
    SDL_AtomicAdd(&pool->job_generation, 1);
    SDL_MemoryBarrierRelease();
    for (int i = 0; i < active_workers; i++) {
        SDL_SemPost(pool->worker_sems[i]);
    }

    SDL_SemWait(pool->done_sem);
    g_prof_last_tint_workers = active_workers;

    return 1;
}

#else
static void renderer_threads_shutdown(void) { }
static void renderer_threads_init(void) { }
#endif

/* Water animation / assets (Amiga: watertouse, wtan, wateroff, fillscrnwater). */
static uint16_t g_water_wtan = 0;
#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
bool renderer_smooth_water;
#endif
static uint8_t g_water_off = 0;
static uint8_t g_water_anim_cursor = 0;
static uint8_t g_water_src_phase = 0;
static uint16_t g_water_src_off = 0;
#define WATER_BRIGHTEN_ROW_BYTES 512u
#define WATER_BRIGHTEN_ROW_COUNT 22u
/* Amiga-style draw-loop cadence for visible water phase. */
#define WATER_ANIM_FRAME_STEP_VBLANKS 2u
/* Draw-latched refraction phase; render frames must not advance animation state. */
static uint16_t g_water_wtan_draw = 0;
/* VBlank/ms remainders for keeping cadence independent of presentation frame rate. */
static uint32_t g_water_vblank_remainder = 0;
static uint32_t g_water_ms_remainder = 0;
static const uint8_t *g_water_file = NULL;
static size_t g_water_file_size = 0;
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
static WaterSourceView g_water_source;
#endif
static uint8_t g_water_file_level_max = 0;
#ifdef AB3D_DOS
static const uint8_t (*g_water_level_phase_lut)[WATER_PHASE_BYTES];
#elif defined(AB3D_AMIGA)
/* Duplicate the first row so the packed U-byte carry can wrap V without
 * another mask in the native water sampler. */
static uint16_t g_water_level_phase_lut[8][64 * 64 + 64];
#else
static uint8_t g_water_level_phase_lut[8][64 * 64];
#endif
static int g_water_level_phase_lut_ready = 0;
static inline const uint8_t *renderer_water_phase_data(unsigned phase)
{
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    if(g_water_source.prepared)
        return g_water_source.data+phase*WATER_PHASE_BYTES*sizeof(uint16_t);
#endif
    return (const uint8_t *)g_water_level_phase_lut[phase];
}
static inline uint8_t renderer_water_phase_level(const uint8_t *phase,unsigned index)
{
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    if(g_water_source.prepared) {
        uint16_t value;memcpy(&value,phase+index*sizeof(value),sizeof(value));
        return (uint8_t)(value>>10);
    }
#endif
#ifdef AB3D_AMIGA
    return (uint8_t)(((const uint16_t *)phase)[index]>>8);
#else
    return phase[index];
#endif
}
static inline uint8_t renderer_water_source_byte(const uint8_t *data,size_t offset)
{
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    if(g_water_source.prepared)return water_view_byte(&g_water_source,offset);
#endif
    return water_source_byte(data,offset);
}

static const uint8_t *g_water_brighten = NULL;
static size_t g_water_brighten_size = 0;
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
static DosWaterLookup *g_water_native_lookup;
static DosWallPairLookup *g_wall_pair_lookup;
#endif
#ifndef AB3D_DOS
static RendererPixel g_water_brighten_cw_lut[WATER_BRIGHTEN_ROW_COUNT][256];
#endif
static inline RendererPixel renderer_water_color(unsigned row,unsigned sample)
{
#ifdef AB3D_DOS
    return dos_raster_water_color(row,sample);
#else
    return g_water_brighten_cw_lut[row][sample];
#endif
}
#ifdef AB3D_AMIGA
static uint8_t amiga_water_gb[65536];
static uint32_t amiga_water_components[WATER_BRIGHTEN_ROW_COUNT][256];
static uint16_t amiga_water_native[4096];
typedef struct {
    uint16_t red[256],green[256],blue[256];
} AmigaWaterBlend;
static AmigaWaterBlend *amiga_water_blends;
/* Four copies of each phase's 64-texel row preserve the packed U-byte
 * wrap/carry. A 512-byte pitch leaves a guard bit between the U/V bytes,
 * so integer U overflow cannot advance V in the packed fixed-point walk.
 * The eight green/blue bits in native RGB565PC pixels leave bits 3..7
 * free for the Brighten row. Merge the phase byte directly into those
 * bits, without converting the pixel's byte order. */
enum { AMIGA_WATER_GB_MASK=0x9e07, AMIGA_WATER_ROW_SHIFT=3,
       AMIGA_WATER_PHASE_PITCH=512 };
typedef struct {
    uint8_t phase[8][65*AMIGA_WATER_PHASE_PITCH];
    uint16_t colors[65536];
} AmigaWaterSingleLookup;
static AmigaWaterSingleLookup *amiga_water_single_lookup;
static uint8_t amiga_water_u_phase[256];
static unsigned amiga_water_u_offset=UINT_MAX;
static RendererPixel *amiga_water_verify_pixels;
static unsigned amiga_water_verify_capacity,amiga_water_verified;
static bool amiga_water_drawn;
static unsigned amiga_water_spans,amiga_water_pixels,amiga_water_wide_rows;
static unsigned amiga_floor_poly_rejects;

bool renderer_amiga_water_visible(const GameState *state)
{
    /* Use the previous rendered water coverage as well as the current
     * room's plane, so a drop into a pool switches before the first
     * submerged frame. A dry room looking into water is caught by the
     * rendered spans. */
    if(amiga_water_drawn || g_renderer.last_fill_screen_water!=0)return true;
    if(!state)return false;
    const PlayerState *view=state->mode==MODE_SLAVE?&state->plr2:&state->plr1;
    ZoneInfo room;
    return level_get_zone_info(&state->level,view->zone,&room)==0 && room.water_y<room.floor_y;
}

static void renderer_amiga_prepare_water_colors(void)
{
    for(unsigned p=0;p<65536;++p)amiga_water_gb[p]=renderer_pixel_gb_index(p);
    for(unsigned p=0;p<4096;++p)amiga_water_native[p]=renderer_pixel_from_c12(p);
    for(unsigned row=0;row<WATER_BRIGHTEN_ROW_COUNT;++row) {
        for(unsigned sample=0;sample<256;++sample) {
            unsigned c=renderer_pixel_to_c12(g_water_brighten_cw_lut[row][sample]);
            amiga_water_components[row][sample]=((c&0xf00)<<8)|((c&0xf0)<<4)|(c&15);
        }
    }
}

static inline unsigned renderer_amiga_water_index(uint32_t u,uint32_t v,unsigned offset)
{
    unsigned packed=(((v>>16)&255)<<8)|((u>>16)&255);
    packed=(packed+offset)&0x3f3f;
    return ((packed>>2)&0xfc0)|(packed&63);
}

/* The original scalar sampler is also our pixel oracle for the optimized
 * sampler, including the packed U-byte carry and rounded colour blend. */
static void renderer_amiga_water_reference(RendererPixel *out,unsigned count,
    const RendererPixel *bg0,const RendererPixel *bg1,const uint8_t *phase,
    unsigned shade,unsigned offset,const uint8_t *blend,
    uint32_t u,uint32_t v,uint32_t du,uint32_t dv)
{
    const RendererPixel (*colors)[256]=g_water_brighten_cw_lut+shade;
    if(!bg1) {
        while(count--) {
            unsigned row=renderer_water_phase_level(phase,renderer_amiga_water_index(u,v,offset));
            *out++=colors[row][amiga_water_gb[*bg0++]];
            u+=du;v+=dv;
        }
        return;
    }
    const uint32_t (*components)[256]=amiga_water_components+shade;
    while(count--) {
        unsigned row=renderer_water_phase_level(phase,renderer_amiga_water_index(u,v,offset));
        const uint32_t *palette=components[row];
        unsigned pair=(palette[amiga_water_gb[*bg0++]]<<4)|palette[amiga_water_gb[*bg1++]];
        unsigned rgb=(blend[pair>>16]<<8)|(blend[(pair>>8)&255]<<4)|blend[pair&255];
        *out++=amiga_water_native[rgb];
        u+=du;v+=dv;
    }
}

/* Phase entries contain the palette row in their high byte. On 68k the
 * sampled green/blue index can be moved straight into the low byte,
 * leaving a complete palette index with no shift, mask or add. */
static inline void renderer_amiga_water_single_span(RendererPixel *out,unsigned count,
    const RendererPixel *source,const uint16_t *phase,const uint8_t *colors,
    uint32_t u,uint32_t v,uint32_t du,uint32_t dv)
{
    if(!count)return;
    unsigned pixel=0,index,row;
    --count;
    if(!dv) {
        phase+=(v>>16)&0xfc0;
        __asm__ volatile(
            "1: move.l %[u],%[index]\n\tswap %[index]\n\tand.w #255,%[index]\n\t"
            "move.b (%[uphase],%[index].w),%[index]\n\t"
            "move.w (%[phase],%[index].w*2),%[index]\n\t"
            "move.w (%[source])+,%[pixel]\n\t"
            "move.b (%[gb],%[pixel].l),%[index]\n\t"
            "move.w (%[colors],%[index].w*2),(%[out])+\n\t"
            "add.l %[du],%[u]\n\tdbra %[count],1b"
            : [u] "+&d"(u),[index] "=&d"(index),[pixel] "+&d"(pixel),[count] "+&d"(count),
              [source] "+&a"(source),[out] "+&a"(out)
            : [du] "d"(du),[phase] "a"(phase),[colors] "a"(colors),
              [uphase] "a"(amiga_water_u_phase),[gb] "a"(amiga_water_gb) : "cc","memory");
    } else if(!du) {
        phase+=amiga_water_u_phase[(u>>16)&255];
        __asm__ volatile(
            "1: move.l %[v],%[index]\n\tswap %[index]\n\tand.w #0xfc0,%[index]\n\t"
            "move.w (%[phase],%[index].w*2),%[index]\n\t"
            "move.w (%[source])+,%[pixel]\n\t"
            "move.b (%[gb],%[pixel].l),%[index]\n\t"
            "move.w (%[colors],%[index].w*2),(%[out])+\n\t"
            "add.l %[dv],%[v]\n\tdbra %[count],1b"
            : [v] "+&d"(v),[index] "=&d"(index),[pixel] "+&d"(pixel),[count] "+&d"(count),
              [source] "+&a"(source),[out] "+&a"(out)
            : [dv] "d"(dv),[phase] "a"(phase),[colors] "a"(colors),
              [gb] "a"(amiga_water_gb) : "cc","memory");
    } else {
        __asm__ volatile(
            "1: move.l %[u],%[index]\n\tswap %[index]\n\tand.w #255,%[index]\n\t"
            "move.b (%[uphase],%[index].w),%[index]\n\t"
            "move.l %[v],%[row]\n\tswap %[row]\n\tand.w #0xfc0,%[row]\n\t"
            "add.w %[index],%[row]\n\tmove.w (%[phase],%[row].w*2),%[row]\n\t"
            "move.w (%[source])+,%[pixel]\n\t"
            "move.b (%[gb],%[pixel].l),%[row]\n\t"
            "move.w (%[colors],%[row].w*2),(%[out])+\n\t"
            "add.l %[du],%[u]\n\tadd.l %[dv],%[v]\n\tdbra %[count],1b"
            : [u] "+&d"(u),[v] "+&d"(v),[index] "=&d"(index),[row] "=&d"(row),
              [pixel] "+&d"(pixel),[count] "+&d"(count),[source] "+&a"(source),[out] "+&a"(out)
            : [du] "d"(du),[dv] "d"(dv),[phase] "a"(phase),[colors] "a"(colors),
              [uphase] "a"(amiga_water_u_phase),[gb] "a"(amiga_water_gb) : "cc","memory");
    }
}

static inline void renderer_amiga_water_packed_span(RendererPixel *out,unsigned count,
    const RendererPixel *source,const uint8_t *phase,const uint16_t *colors,
    uint32_t u,uint32_t v,uint32_t du,uint32_t dv)
{
    if(!count)return;
    unsigned row,pixel;
#define WATER_PACKED_COLOR(DISPLACEMENT) \
    "move.w (%[source])+,%[pixel]\n\t" \
    "and.w #0x9e07,%[pixel]\n\t" \
    "or.b " DISPLACEMENT "(%[phase],%[row].w),%[pixel]\n\t" \
    "move.w (%[colors],%[pixel].w*2),(%[out])+\n\t"
    if(!dv) {
        phase+=((v>>16)&63)*AMIGA_WATER_PHASE_PITCH;
        --count;
        __asm__ volatile(
            "1: move.l %[u],%[row]\n\tswap %[row]\n\tand.w #255,%[row]\n\t"
            WATER_PACKED_COLOR("") "add.l %[du],%[u]\n\tdbra %[count],1b"
            : [u] "+&d"(u),[row] "=&d"(row),[pixel] "=&d"(pixel),[count] "+&d"(count),
              [source] "+&a"(source),[out] "+&a"(out)
            : [du] "d"(du),[phase] "a"(phase),[colors] "a"(colors):"cc","memory");
        return;
    }
    if(!du) {
        phase+=(u>>16)&255;
        v<<=9;dv<<=9;
        --count;
        __asm__ volatile(
            "1: move.l %[v],%[row]\n\tswap %[row]\n\tand.w #0x7e00,%[row]\n\t"
            WATER_PACKED_COLOR("") "add.l %[dv],%[v]\n\tdbra %[count],1b"
            : [v] "+&d"(v),[row] "=&d"(row),[pixel] "=&d"(pixel),[count] "+&d"(count),
              [source] "+&a"(source),[out] "+&a"(out)
            : [dv] "d"(dv),[phase] "a"(phase),[colors] "a"(colors):"cc","memory");
        return;
    }
    /* As in AB3DI.s and the native floor walker, keep V's fraction in
     * the upper word and both integer coordinates in the lower word.
     * ADDX carries U's fraction into its integer byte. The alternate
     * path accounts for a V fraction carry from the previous step.
     * The padded phase row also preserves wateroff's exact byte carry. */
    uint32_t uv=(v<<16)|(((v>>16)&63)<<9)|((u>>16)&255);
    uint32_t step=(dv<<16)|(((dv>>16)&63)<<9)|((du>>16)&255);
    uint32_t carry=step+AMIGA_WATER_PHASE_PITCH;
#define WATER_NORMAL_SAMPLE \
    "and.w #0x7eff,%[row]\n\t" WATER_PACKED_COLOR("") \
    "add.w %[du],%[u]\n\taddx.l %[step],%[row]\n\t"
#define WATER_CARRY_SAMPLE \
    "and.w #0x7eff,%[row]\n\t" WATER_PACKED_COLOR("512") \
    "add.w %[du],%[u]\n\taddx.l %[carry],%[row]\n\t"
    unsigned groups=count/2;
    if(groups) {
        --groups;
        __asm__ volatile(
            "1: " WATER_NORMAL_SAMPLE "bcs.s 3f\n\t"
            "2: " WATER_NORMAL_SAMPLE "dbcs %[groups],1b\n\tdbcc %[groups],4f\n\tbra.s 5f\n\t"
            "4: " WATER_CARRY_SAMPLE "bcc.s 2b\n\t"
            "3: " WATER_CARRY_SAMPLE "dbcs %[groups],1b\n\tdbcc %[groups],4b\n\t"
            "5: scs %[groups]"
            : [u] "+&d"(u),[row] "+&d"(uv),
              [pixel] "=&d"(pixel),[groups] "+&d"(groups),[source] "+&a"(source),[out] "+&a"(out)
            : [du] "d"(du),[step] "d"(step),[carry] "d"(carry),[phase] "a"(phase),[colors] "a"(colors):"cc","memory");
    }
    if(count&1) {
        unsigned index=(uv&0x7effu)+((groups&255)?AMIGA_WATER_PHASE_PITCH:0);
        uint16_t key=(*source&AMIGA_WATER_GB_MASK)|phase[index];
        *out=colors[(int16_t)key];
    }
#undef WATER_NORMAL_SAMPLE
#undef WATER_CARRY_SAMPLE
#undef WATER_PACKED_COLOR
}

/* Exercise the packed integer/fraction carries independently of scene
 * coverage, including wide spans, odd tails and overlapping source rows. */
static void renderer_amiga_verify_packed_water(const AmigaWaterSingleLookup *lookup)
{
    static const uint32_t starts[]={0,1,65535,65536,0x003fffff,0x00ffffff,0x7fffffff,UINT32_MAX};
    static const uint32_t steps[]={0,1,32768,65535,65536,65537,0x00ffffff,0x01000000,
        0x7fffffff,0x80000000,0xffff0000,UINT32_MAX};
    static const unsigned lengths[]={1,2,3,4,7,8,319,320,321,640,647,1024,1025};
    RendererPixel actual[1028],expected[1028];
    uint32_t seed=0x619abc13u;
    for(unsigned test=0;test<768;++test) {
        for(unsigned i=0;i<1028;++i) {
            seed=seed*1664525u+1013904223u;
            actual[i]=expected[i]=(RendererPixel)(seed>>8);
        }
        unsigned phase=test&7,shade=(test/7)%13,offset=(test*17)&63;
        unsigned count=lengths[(test/3)%(sizeof(lengths)/sizeof(*lengths))];
        unsigned source=1+(test&1),out=1+(test%3);
        uint32_t u=starts[(test/5)%8],v=starts[(test/11)%8];
        uint32_t du=steps[test%12],dv=steps[(test/12)%12];
        renderer_amiga_water_reference(expected+out,count,expected+source,NULL,
            renderer_water_phase_data(phase),shade,offset,NULL,u,v,du,dv);
        renderer_amiga_water_packed_span(actual+out,count,actual+source,lookup->phase[phase]+offset,
            lookup->colors+32768+(shade<<AMIGA_WATER_ROW_SHIFT),u,v,du,dv);
        if(memcmp(actual,expected,sizeof actual)) {
            fprintf(stderr,"Native water packed carry mismatch in case %u\n",test);
            exit(1);
        }
    }
    printf("[RTG] Native water packed carry checks passed (768 spans)\n");
}

static __attribute__((noinline)) void renderer_amiga_water_sample(RendererPixel *out,unsigned count,
    const RendererPixel *bg0,const RendererPixel *bg1,unsigned phase_index,
    unsigned shade,unsigned offset,unsigned alpha,const uint8_t *blend,
    uint32_t u,uint32_t v,uint32_t du,uint32_t dv)
{
    /* Rounded 0RGB interpolation at these endpoints always selects a
     * single sample, including the largest possible channel difference. */
    if(bg1 && alpha>=247) { bg0=bg1; bg1=NULL; }
    else if(alpha<=8)bg1=NULL;

    if(!bg1 && amiga_water_single_lookup) {
        renderer_amiga_water_packed_span(out,count,bg0,
            amiga_water_single_lookup->phase[phase_index]+offset,
            amiga_water_single_lookup->colors+32768+(shade<<AMIGA_WATER_ROW_SHIFT),u,v,du,dv);
        return;
    }
    const uint8_t *phase=renderer_water_phase_data(phase_index);

    /* wateroff is an eight-bit bias added to the packed UV word. Cache
     * its U component and the carry into V once per animation offset.
     * Shifting V ahead of the loop lets the native sampler extract both
     * phase coordinates with word swaps and short masks. */
    if(amiga_water_u_offset!=offset) {
        for(unsigned i=0;i<256;++i) {
            unsigned biased=i+offset;
            amiga_water_u_phase[i]=(biased&63)|((biased>>8)<<6);
        }
        amiga_water_u_offset=offset;
    }
    v<<=6;
    dv<<=6;
    const uint16_t *phase_offsets=(const uint16_t *)phase;
    const uint8_t *colors=(const uint8_t *)&g_water_brighten_cw_lut+shade*WATER_BRIGHTEN_ROW_BYTES;
    if(!bg1) {
        renderer_amiga_water_single_span(out,count,bg0,phase_offsets,colors,u,v,du,dv);
    } else {
        const uint8_t *components=(const uint8_t *)&amiga_water_components+shade*256*sizeof(uint32_t);
        const AmigaWaterBlend *native=amiga_water_blends?amiga_water_blends+alpha:NULL;
        while(count--) {
            unsigned row_offset=phase_offsets[((v>>16)&0xfc0)+amiga_water_u_phase[(u>>16)&255]];
            unsigned first=amiga_water_gb[*bg0++],second=amiga_water_gb[*bg1++];
            if(first==second) {
                const RendererPixel *palette=(const RendererPixel *)(colors+row_offset*sizeof *out);
                *out++=palette[first];
            } else {
                const uint32_t *palette=(const uint32_t *)(components+row_offset*sizeof *palette);
                unsigned pair=(palette[first]<<4)|palette[second];
                if(native) {
                    *out++=native->red[pair>>16]|native->green[(pair>>8)&255]|native->blue[pair&255];
                } else {
                    unsigned rgb=(blend[pair>>16]<<8)|(blend[(pair>>8)&255]<<4)|blend[pair&255];
                    *out++=amiga_water_native[rgb];
                }
            }
            u+=du;v+=dv;
        }
    }
}

static void renderer_amiga_water_span(RendererPixel *out,unsigned count,
    const RendererPixel *bg0,const RendererPixel *bg1,unsigned phase_index,
    unsigned shade,unsigned offset,unsigned alpha,const uint8_t *blend,
    uint32_t u,uint32_t v,uint32_t du,uint32_t dv)
{
    if(amiga_verify_native_water) {
        if(count>amiga_water_verify_capacity) {
            RendererPixel *pixels=realloc(amiga_water_verify_pixels,(size_t)count*sizeof *pixels);
            if(!pixels)ab3d_out_of_memory("native water verification",(size_t)count*sizeof *pixels);
            amiga_water_verify_pixels=pixels;
            amiga_water_verify_capacity=count;
        }
        renderer_amiga_water_reference(amiga_water_verify_pixels,count,bg0,bg1,renderer_water_phase_data(phase_index),
            shade,offset,blend,u,v,du,dv);
    }
    renderer_amiga_water_sample(out,count,bg0,bg1,phase_index,shade,offset,alpha,blend,u,v,du,dv);
    if(amiga_verify_native_water) {
        if(memcmp(out,amiga_water_verify_pixels,(size_t)count*sizeof *out)) {
            fprintf(stderr,"Native water pixel mismatch in %u-pixel span\n",count);
            exit(1);
        }
        amiga_water_verified+=count;
    }
}
#endif
static int g_water_brighten_cw_lut_ready = 0;
static const uint16_t g_water_src_offsets[8] = { 0, 2, 256, 258, 512, 514, 768, 770 };
/* Debug view: show floor/ceiling Gouraud term without distance attenuation. */
static int g_debug_floor_gouraud_only = 0;
/* Debug view: tint spill-rendered billboard pixels pink during sprite draw. */
static int g_debug_spill_visualize = 0;

static uint16_t renderer_debug_zone_color_cw(int16_t zone_id)
{
    uint32_t h = ((uint32_t)(uint16_t)zone_id * 2654435761u) ^ 0x9E3779B9u;
    uint16_t r = (uint16_t)(8u + ((h >> 0) & 7u));
    uint16_t g = (uint16_t)(8u + ((h >> 5) & 7u));
    uint16_t b = (uint16_t)(8u + ((h >> 10) & 7u));
    if (r == g && g == b) {
        b = (uint16_t)((b + 5u) & 15u);
        if (b < 4u) b = (uint16_t)(b + 4u);
    }
    return (uint16_t)((r << 8) | (g << 4) | b);
}

static void renderer_debug_spill_reset_sprite_rects(void)
{
    g_debug_spill_sprite_rect_count = 0;
}

static void renderer_debug_spill_note_sprite_rect(int left,
                                                  int top,
                                                  int right,
                                                  int bot,
                                                  int center_x,
                                                  int is_spill)
{
    int w = g_renderer.width;
    int h = g_renderer.height;
    if (!g_debug_spill_visualize) return;
    if (g_debug_spill_sprite_rect_count >= RENDERER_DEBUG_SPILL_SPRITE_RECTS_MAX) return;
    if (w <= 0 || h <= 0) return;

    if (left < 0) left = 0;
    if (top < 0) top = 0;
    if (right >= w) right = w - 1;
    if (bot >= h) bot = h - 1;
    if (center_x < 0) center_x = 0;
    if (center_x >= w) center_x = w - 1;
    if (left > right || top > bot) return;

    {
        if(!g_debug_spill_sprite_rects) {
            g_debug_spill_sprite_rects=malloc(sizeof(*g_debug_spill_sprite_rects)*RENDERER_DEBUG_SPILL_SPRITE_RECTS_MAX);
            if(!g_debug_spill_sprite_rects){fprintf(stderr,"Cannot allocate spill diagnostic rectangles\n");exit(1);}
        }
        RendererDebugSpillSpriteRect *r =
            &g_debug_spill_sprite_rects[g_debug_spill_sprite_rect_count++];
        r->left = (int16_t)left;
        r->top = (int16_t)top;
        r->right = (int16_t)right;
        r->bot = (int16_t)bot;
        r->center_x = (int16_t)center_x;
        r->is_spill = (uint8_t)(is_spill ? 1 : 0);
    }
}

static void renderer_debug_draw_rect_outline(RendererPixel *cw,
                                             uint32_t *rgb,
                                             int left,
                                             int top,
                                             int right,
                                             int bot,
                                             uint16_t c12,
                                             uint32_t c32)
{
    int w = g_renderer.width;
    int h = g_renderer.height;
    if (!cw || w <= 0 || h <= 0) return;

    if (left < 0) left = 0;
    if (top < 0) top = 0;
    if (right >= w) right = w - 1;
    if (bot >= h) bot = h - 1;
    if (left > right || top > bot) return;

    for (int x = left; x <= right; x++) {
        renderer_cw_store_xy(cw, x, top, w, h, renderer_pixel_from_c12(c12));
        renderer_cw_store_xy(cw, x, bot, w, h, renderer_pixel_from_c12(c12));
        if (g_renderer_rgb_raster_expand && rgb) {
            rgb[(size_t)top * (size_t)w + (size_t)x] = c32;
            rgb[(size_t)bot * (size_t)w + (size_t)x] = c32;
        }
    }
    for (int y = top; y <= bot; y++) {
        renderer_cw_store_xy(cw, left, y, w, h, renderer_pixel_from_c12(c12));
        renderer_cw_store_xy(cw, right, y, w, h, renderer_pixel_from_c12(c12));
        if (g_renderer_rgb_raster_expand && rgb) {
            rgb[(size_t)y * (size_t)w + (size_t)left] = c32;
            rgb[(size_t)y * (size_t)w + (size_t)right] = c32;
        }
    }
}

static void renderer_debug_spill_log_zone_colors(const RendererWorldZonePrepass *zone_prepass,
                                                 uint32_t frame_idx)
{
    if (!g_debug_spill_visualize || !zone_prepass) return;

    int zone_count = zone_prepass->count;
    if (zone_count < 0) zone_count = 0;
    if (zone_count > RENDERER_MAX_ZONE_ORDER) zone_count = RENDERER_MAX_ZONE_ORDER;

    uint64_t sig = 1469598103934665603ull;
    int listed = 0;
    for (int i = zone_count - 1; i >= 0; i--) {
        if (!zone_prepass->valid[i]) continue;
        int16_t zone_id = zone_prepass->zone_ids[i];
        uint16_t c12 = renderer_debug_zone_color_cw(zone_id);
        sig ^= (uint64_t)(uint16_t)zone_id;
        sig *= 1099511628211ull;
        sig ^= (uint64_t)c12;
        sig *= 1099511628211ull;
        listed++;
    }

    if (g_debug_spill_zone_log_valid && sig == g_debug_spill_zone_log_sig)
        return;

    g_debug_spill_zone_log_sig = sig;
    g_debug_spill_zone_log_valid = 1;

    printf("[RENDER][F7] frame=%u zone_colors[%d]:",
           (unsigned)frame_idx,
           listed);
    for (int i = zone_count - 1; i >= 0; i--) {
        if (!zone_prepass->valid[i]) continue;
        int16_t zone_id = zone_prepass->zone_ids[i];
        uint16_t c12 = renderer_debug_zone_color_cw(zone_id);
        printf(" %d=#%03X", (int)zone_id, (unsigned)c12);
    }
    printf("\n");
}

static void renderer_apply_spill_visualize_debug_overlay(const RendererWorldZonePrepass *zone_prepass,
                                                         uint32_t frame_idx)
{
    if (!g_debug_spill_visualize) return;
    if (!g_pick_capture_active || !g_pick_zone_buffer) return;

    RendererPixel *cw = renderer_active_cw();
    uint32_t *rgb = renderer_active_rgb();
    int w = g_renderer.width;
    int h = g_renderer.height;
    if (!cw || w <= 0 || h <= 0) return;

    renderer_debug_spill_log_zone_colors(zone_prepass, frame_idx);

    for (int y = 0; y < h; y++) {
        size_t row = (size_t)y * (size_t)w;
        for (int x = 0; x < w; x++) {
            size_t idx = row + (size_t)x;
            uint16_t zone = g_pick_zone_buffer[idx];
            if (zone == RENDERER_PICK_ZONE_NONE) continue;
            uint16_t c12 = renderer_debug_zone_color_cw((int16_t)zone);
#if AB3D_CW_COL_MAJOR
            renderer_cw_store_xy(cw, x, y, w, h, renderer_pixel_from_c12(c12));
#else
            cw[idx] = renderer_pixel_from_c12(c12);
#endif
            if (g_renderer_rgb_raster_expand && rgb) {
                rgb[idx] = amiga12_to_argb(c12);
            }
        }
    }

    {
        const uint16_t local_c12 = 0x0FFFu;
        const uint16_t spill_c12 = 0x0F0Fu;
        const uint32_t local_c32 = amiga12_to_argb(local_c12);
        const uint32_t spill_c32 = amiga12_to_argb(spill_c12);
        for (int i = 0; i < g_debug_spill_sprite_rect_count; i++) {
            const RendererDebugSpillSpriteRect *r = &g_debug_spill_sprite_rects[i];
            renderer_debug_draw_rect_outline(cw,
                                             rgb,
                                             (int)r->left,
                                             (int)r->top,
                                             (int)r->right,
                                             (int)r->bot,
                                             r->is_spill ? spill_c12 : local_c12,
                                             r->is_spill ? spill_c32 : local_c32);
            if (r->is_spill) {
                int cx = (int)r->center_x;
                int top = (int)r->top;
                int bot = (int)r->bot;
                const uint16_t center_c12 = 0x00FFu;
                const uint32_t center_c32 = amiga12_to_argb(center_c12);
                if (cx < (int)r->left) cx = (int)r->left;
                if (cx > (int)r->right) cx = (int)r->right;
                for (int y = top; y <= bot; y++) {
                    renderer_cw_store_xy(cw, cx, y, w, h, renderer_pixel_from_c12(center_c12));
                    if (g_renderer_rgb_raster_expand && rgb) {
                        rgb[(size_t)y * (size_t)w + (size_t)cx] = center_c32;
                    }
                }
            }
        }
    }
}

/* AB3DI.s DrawDisplay:
 *   watertouse = *waterpt++;
 *   if (waterpt == end) waterpt = start;
 *   wtan += 640 (mod 8192), wateroff++ (mod 64). */
static void renderer_build_water_level_phase_lut(const uint8_t *water_file, size_t water_file_size)
{
    g_water_level_phase_lut_ready = 0;
    if (!water_file || water_file_size < 65536u) return;

#ifdef AB3D_DOS
#ifdef AB3D_NATIVE_RGB565
    if(g_water_source.prepared) {g_water_level_phase_lut_ready=1;return;}
#endif
    /* ABW1 already holds these planes in the resident WaterFile bank. */
    g_water_level_phase_lut=(const uint8_t (*)[WATER_PHASE_BYTES])water_file;
#else
    for (int phase = 0; phase < 8; phase++) {
        size_t phase_off = (size_t)g_water_src_offsets[phase];
        for (int v = 0; v < 64; v++) {
            for (int u = 0; u < 64; u++) {
                uint16_t d5 = (uint16_t)(((uint16_t)v << 8) | (uint16_t)u);
                size_t wi = ((size_t)d5 << 2) + phase_off;
                uint8_t level=(wi < water_file_size) ? water_file[wi] : 0;
#ifdef AB3D_AMIGA
                g_water_level_phase_lut[phase][(v << 6) | u]=(uint16_t)level<<8;
#else
                g_water_level_phase_lut[phase][(v << 6) | u]=level;
#endif
            }
        }
#ifdef AB3D_AMIGA
        memcpy(g_water_level_phase_lut[phase]+64*64,g_water_level_phase_lut[phase],
               64*sizeof g_water_level_phase_lut[phase][0]);
#endif
    }
#endif

    g_water_level_phase_lut_ready = 1;
}

static void renderer_build_water_brighten_cw_lut(const uint8_t *water_brighten, size_t water_brighten_size)
{
    g_water_brighten_cw_lut_ready = 0;
    if (!water_brighten || water_brighten_size < (WATER_BRIGHTEN_ROW_COUNT * WATER_BRIGHTEN_ROW_BYTES)) return;

#ifndef AB3D_DOS
    for (size_t row = 0; row < WATER_BRIGHTEN_ROW_COUNT; row++) {
        const uint8_t *src = water_brighten + row * WATER_BRIGHTEN_ROW_BYTES;
        for (int sample = 0; sample < 256; sample++) {
            size_t idx = (size_t)sample * 2u;
            g_water_brighten_cw_lut[row][sample] = renderer_pixel_from_be(src+idx);
        }
    }

#else
#ifdef AB3D_NATIVE_RGB565
    if(!g_water_native_lookup)g_water_native_lookup=dos_water_lookup_alloc(sizeof(*g_water_native_lookup));
    dos_raster_prepare_water(water_brighten,g_water_native_lookup);
#else
    dos_raster_prepare_water(water_brighten);
#endif
#endif
#ifdef AB3D_AMIGA
    renderer_amiga_prepare_water_colors();
#endif
    g_water_brighten_cw_lut_ready = 1;
}

static void renderer_advance_water_anim(void)
{
    g_water_src_phase = (uint8_t)(g_water_anim_cursor & 7u);
    g_water_src_off = g_water_src_offsets[g_water_src_phase];
    g_water_anim_cursor = (uint8_t)((g_water_src_phase + 1u) & 7u);
    g_water_wtan = (uint16_t)((g_water_wtan + 640u) & 8191u);
    g_water_off = (uint8_t)((g_water_off + 1u) & 63u);
}

void renderer_step_water_anim(int steps)
{
    if (steps <= 0) return;
    if (steps > 64) steps = 64;
    while (steps-- > 0) {
        renderer_advance_water_anim();
    }
    g_water_wtan_draw = g_water_wtan;
}

void renderer_step_water_anim_vblanks(int vblanks)
{
    if (vblanks <= 0) return;
    if (vblanks > 128) vblanks = 128;

    g_water_vblank_remainder += (uint32_t)vblanks;
    {
        int steps = (int)(g_water_vblank_remainder / WATER_ANIM_FRAME_STEP_VBLANKS);
        g_water_vblank_remainder %= WATER_ANIM_FRAME_STEP_VBLANKS;
        if (steps > 0) {
            renderer_step_water_anim(steps);
        }
    }
}

void renderer_step_water_anim_ms(uint32_t elapsed_ms)
{
    if (elapsed_ms == 0u) return;

    g_water_ms_remainder += elapsed_ms;
    if (g_water_ms_remainder > 2000u) g_water_ms_remainder = 2000u;

    int vblanks = (int)(g_water_ms_remainder / 20u);
    g_water_ms_remainder %= 20u;
    renderer_step_water_anim_vblanks(vblanks);
}

int renderer_toggle_floor_gouraud_debug_view(void)
{
    g_debug_floor_gouraud_only = g_debug_floor_gouraud_only ? 0 : 1;
    printf("[RENDER] Floor Gouraud-only visualization: %s (F6)\n",
           g_debug_floor_gouraud_only ? "ON" : "OFF");
    return g_debug_floor_gouraud_only;
}

int renderer_get_floor_gouraud_debug_view(void)
{
    return g_debug_floor_gouraud_only;
}

int renderer_toggle_spill_visualize_debug_view(void)
{
    g_debug_spill_visualize = g_debug_spill_visualize ? 0 : 1;
    renderer_debug_spill_reset_sprite_rects();
    g_debug_spill_zone_log_valid = 0;
    g_debug_spill_zone_log_sig = 0;
    printf("[RENDER] Spill visualization: %s (F7, zones solid + sprite outlines)\n",
           g_debug_spill_visualize ? "ON" : "OFF");
    return g_debug_spill_visualize;
}

int renderer_get_spill_visualize_debug_view(void)
{
    return g_debug_spill_visualize;
}

void renderer_automap_adjust_scale(int delta_steps)
{
    int32_t v = g_automap_units_per_px + (int32_t)delta_steps;
    if (v < (int32_t)AUTOMAP_UNITS_PER_PX_MIN) v = (int32_t)AUTOMAP_UNITS_PER_PX_MIN;
    if (v > (int32_t)AUTOMAP_UNITS_PER_PX_MAX) v = (int32_t)AUTOMAP_UNITS_PER_PX_MAX;
    g_automap_units_per_px = v;
}

/* -----------------------------------------------------------------------
 * Convert a 12-bit Amiga color word (0x0RGB) to ARGB8888.
 *
 * Only 4096 distinct input values exist, so we pre-build a lookup table
 * in renderer_init() and reduce every call site to a single array read.
 * ----------------------------------------------------------------------- */
#ifndef AB3D_DOS
static uint32_t amiga12_lut[4096];
#endif
/* Rounded 8-bit channel -> 4-bit nibble: exactly matches (v+8)/17 clamp. */
static uint8_t byte_to_nibble_lut[256];
/* Exact 4-bit channel blend for alpha 0..255 and packed (bg<<4)|fg nibble pairs. */
#ifndef AB3D_DOS
static uint8_t amiga12_blend_nibble_lut[256][256];
#endif
static int amiga12_blend_nibble_lut_ready = 0;
/* Full RGB24 -> Amiga12 lookup table (16,777,216 entries, ~32 MiB). */
static uint16_t *argb24_to_amiga12_lut = NULL;
static int argb24_to_amiga12_lut_ready = 0;
/* Exact floor(x/255) for x in [0, 130050] used by blend_argb. */
#define DIV255_LUT_MAX 130050u
#ifndef AB3D_DOS
static uint16_t div255_lut[DIV255_LUT_MAX + 1u];
#endif
static inline unsigned renderer_div255(unsigned value)
{
#ifdef AB3D_DOS
    return value/255u;
#else
    return div255_lut[value];
#endif
}
static const uint8_t *renderer_blend_lut(unsigned alpha)
{
#ifdef AB3D_DOS
    static uint8_t cache[4][256],index[256];
    static int values[4]={-1,-1,-1,-1};
    static unsigned next;
    unsigned slot=index[alpha];
    if(values[slot]!=(int)alpha) {
        slot=next;next=(next+1)&3;values[slot]=alpha;index[alpha]=slot;
        for(unsigned bg=0;bg<16;bg++)for(unsigned fg=0;fg<16;fg++)
            cache[slot][(bg<<4)|fg]=byte_to_nibble_lut[renderer_div255(bg*17u*(255u-alpha)+fg*17u*alpha)];
    }
    return cache[slot];
#else
    return amiga12_blend_nibble_lut[alpha];
#endif
}
static uint32_t g_render_frame_counter = 0;
static int g_renderer_zone_trace_active = 0;
static uint32_t g_renderer_zone_trace_frame_idx = 0;
static int g_renderer_zone_trace_requested = 0;
static int g_clip_trace_initialized = 0;
static int g_clip_trace_frames_left = 0;
static int g_zone_trace_initialized = 0;
static int g_zone_trace_frames_left = 0;
static int g_trace_filter_initialized = 0;
static int g_trace_filter_have_level = 0;
static int g_trace_filter_level = 0;
static int g_trace_filter_have_player_zone = 0;
static int g_trace_filter_player_zone = 0;

static void renderer_workload_stats_reset(RendererWorkloadStats *stats)
{
    if (!stats) return;
    memset(stats, 0, sizeof(*stats));
}

static void renderer_workload_stats_add(RendererWorkloadStats *dst, const RendererWorkloadStats *src)
{
    if (!dst || !src) return;
    dst->wall_segments += src->wall_segments;
    dst->wall_columns += src->wall_columns;
    dst->wall_pixels_core += src->wall_pixels_core;
    dst->wall_pixels_side_ext += src->wall_pixels_side_ext;
    dst->wall_pixels_cap_ext += src->wall_pixels_cap_ext;
    dst->ticks_wall += src->ticks_wall;
    dst->floor_spans += src->floor_spans;
    dst->floor_pixels += src->floor_pixels;
    dst->floor_fast_spans += src->floor_fast_spans;
    dst->floor_fast_pixels += src->floor_fast_pixels;
    dst->water_pixels += src->water_pixels;
    dst->ticks_floor += src->ticks_floor;
    dst->ticks_water += src->ticks_water;
    dst->sprite_calls += src->sprite_calls;
    dst->sprite_columns += src->sprite_columns;
    dst->sprite_pixels_visible += src->sprite_pixels_visible;
    dst->sprite_pixels_wall_occluded += src->sprite_pixels_wall_occluded;
    dst->sprite_pixels_spill_occluded += src->sprite_pixels_spill_occluded;
    dst->sprite_pixels_tested += src->sprite_pixels_tested;
    dst->sprite_pixels_drawn += src->sprite_pixels_drawn;
    dst->ticks_sprite += src->ticks_sprite;
    dst->ticks_objects += src->ticks_objects;
    dst->ticks_backdrop += src->ticks_backdrop;
    dst->ticks_floor_geometry += src->ticks_floor_geometry;
    dst->ticks_object_select += src->ticks_object_select;
    dst->ticks_occluder += src->ticks_occluder;
    dst->ticks_wall_kernel += src->ticks_wall_kernel;
    dst->ticks_wall_rows += src->ticks_wall_rows;
}

static void renderer_workload_stats_diff(RendererWorkloadStats *dst,
                                         const RendererWorkloadStats *after,
                                         const RendererWorkloadStats *before)
{
    if (!dst) return;
    renderer_workload_stats_reset(dst);
    if (!after || !before) return;
    dst->wall_segments = after->wall_segments - before->wall_segments;
    dst->wall_columns = after->wall_columns - before->wall_columns;
    dst->wall_pixels_core = after->wall_pixels_core - before->wall_pixels_core;
    dst->wall_pixels_side_ext = after->wall_pixels_side_ext - before->wall_pixels_side_ext;
    dst->wall_pixels_cap_ext = after->wall_pixels_cap_ext - before->wall_pixels_cap_ext;
    dst->ticks_wall = after->ticks_wall - before->ticks_wall;
    dst->floor_spans = after->floor_spans - before->floor_spans;
    dst->floor_pixels = after->floor_pixels - before->floor_pixels;
    dst->floor_fast_spans = after->floor_fast_spans - before->floor_fast_spans;
    dst->floor_fast_pixels = after->floor_fast_pixels - before->floor_fast_pixels;
    dst->water_pixels = after->water_pixels - before->water_pixels;
    dst->ticks_floor = after->ticks_floor - before->ticks_floor;
    dst->ticks_water = after->ticks_water - before->ticks_water;
    dst->sprite_calls = after->sprite_calls - before->sprite_calls;
    dst->sprite_columns = after->sprite_columns - before->sprite_columns;
    dst->sprite_pixels_visible = after->sprite_pixels_visible - before->sprite_pixels_visible;
    dst->sprite_pixels_wall_occluded = after->sprite_pixels_wall_occluded - before->sprite_pixels_wall_occluded;
    dst->sprite_pixels_spill_occluded = after->sprite_pixels_spill_occluded - before->sprite_pixels_spill_occluded;
    dst->sprite_pixels_tested = after->sprite_pixels_tested - before->sprite_pixels_tested;
    dst->sprite_pixels_drawn = after->sprite_pixels_drawn - before->sprite_pixels_drawn;
    dst->ticks_sprite = after->ticks_sprite - before->ticks_sprite;
    dst->ticks_objects = after->ticks_objects - before->ticks_objects;
    dst->ticks_backdrop = after->ticks_backdrop - before->ticks_backdrop;
    dst->ticks_floor_geometry = after->ticks_floor_geometry - before->ticks_floor_geometry;
    dst->ticks_object_select = after->ticks_object_select - before->ticks_object_select;
    dst->ticks_occluder = after->ticks_occluder - before->ticks_occluder;
    dst->ticks_wall_kernel = after->ticks_wall_kernel - before->ticks_wall_kernel;
    dst->ticks_wall_rows = after->ticks_wall_rows - before->ticks_wall_rows;
}

static uint64_t renderer_workload_estimated_writes(const RendererWorkloadStats *stats)
{
    if (!stats) return 0;
    return stats->wall_pixels_core +
           stats->wall_pixels_side_ext +
           stats->wall_pixels_cap_ext +
           stats->floor_pixels +
           stats->sprite_pixels_drawn;
}

typedef struct {
    int initialized;
    int enabled;
    uint64_t perf_freq;
    uint64_t report_interval_ticks;
    uint64_t report_window_start;
    uint64_t next_report_at;
    uint64_t frames;
    uint64_t threaded_world_frames;
    uint64_t threaded_tint_frames;
    uint64_t world_workers_total;
    uint64_t world_workers_samples;
    uint64_t tint_workers_total;
    uint64_t tint_workers_samples;
    uint64_t ticks_total;
    uint64_t ticks_setup_prepass;
    uint64_t ticks_world;
    uint64_t ticks_tint;
    uint64_t ticks_gun;
    uint64_t ticks_swap;
    uint64_t screen_pixels_total;
    uint64_t prepass_zone_total;
    uint64_t prepass_zone_valid_total;
    uint64_t prepass_clip_pixels_total;
    uint64_t fill_water_strong_frames;
    uint64_t fill_water_weak_frames;
    uint64_t slow_frames;
    double slow_threshold_ms;
    RendererWorkloadStats workload_totals;
    uint64_t worst_frame_idx;
    double worst_total_ms;
    double worst_setup_ms;
    double worst_world_ms;
    double worst_tint_ms;
    double worst_gun_ms;
    double worst_swap_ms;
    int worst_prepass_total;
    int worst_prepass_valid;
    int worst_prepass_clip_pixels;
    int worst_world_workers;
    int worst_tint_workers;
    int8_t worst_fill_screen_water;
    uint64_t worst_screen_pixels;
    RendererWorkloadStats worst_workload;
} RendererProfileState;

static RendererProfileState g_renderer_profile;

static int renderer_profile_enabled(void)
{
    if (!g_renderer_profile.initialized) {
        uint64_t now = SDL_GetPerformanceCounter();
        uint64_t freq = SDL_GetPerformanceFrequency();
        if (freq == 0) freq = 1;
        g_renderer_profile.initialized = 1;
        g_renderer_profile.perf_freq = freq;
        g_renderer_profile.report_window_start = now;

        {
            const char *env = SDL_getenv("AB3D_PROFILE_RENDER");
            /* Default off; profiling is opt-in with a positive env value. */
            if (!env || !*env) {
                g_renderer_profile.enabled = 0;
            } else {
                g_renderer_profile.enabled = (atoi(env) > 0) ? 1 : 0;
            }
        }

        {
            int report_ms = 1000;
            const char *env = SDL_getenv("AB3D_PROFILE_RENDER_EVERY_MS");
            if (env && *env) {
                int v = atoi(env);
                if (v >= 100 && v <= 30000) report_ms = v;
            }
            g_renderer_profile.report_interval_ticks = (uint64_t)(((double)freq * (double)report_ms) / 1000.0);
            if (g_renderer_profile.report_interval_ticks == 0) g_renderer_profile.report_interval_ticks = 1;
        }
        {
            double slow_ms = 12.5;
            const char *env = SDL_getenv("AB3D_PROFILE_RENDER_SLOW_MS");
            if (env && *env) {
                double v = atof(env);
                if (v >= 1.0 && v <= 1000.0) slow_ms = v;
                else if (v <= 0.0) slow_ms = 0.0;
            }
            g_renderer_profile.slow_threshold_ms = slow_ms;
        }
        g_renderer_profile.next_report_at = now + g_renderer_profile.report_interval_ticks;

        if (g_renderer_profile.enabled) {
            printf("[RPROF] enabled (interval=%llu ms, slow>=%.2f ms)\n",
                   (unsigned long long)((g_renderer_profile.report_interval_ticks * 1000ULL) / g_renderer_profile.perf_freq),
                   g_renderer_profile.slow_threshold_ms);
            fflush(stdout);
        }
    }
    return g_renderer_profile.enabled;
}

static void renderer_profile_maybe_report(uint64_t now)
{
    if (!renderer_profile_enabled()) return;
    if (now < g_renderer_profile.next_report_at) return;
    if (g_renderer_profile.frames == 0) {
        g_renderer_profile.report_window_start = now;
        g_renderer_profile.next_report_at = now + g_renderer_profile.report_interval_ticks;
        return;
    }

    {
        double freq = (double)g_renderer_profile.perf_freq;
        double frames = (double)g_renderer_profile.frames;
        double elapsed_ms = ((double)(now - g_renderer_profile.report_window_start) * 1000.0) / freq;
        double avg_total = ((double)g_renderer_profile.ticks_total * 1000.0) / (freq * frames);
        double avg_setup = ((double)g_renderer_profile.ticks_setup_prepass * 1000.0) / (freq * frames);
        double avg_world = ((double)g_renderer_profile.ticks_world * 1000.0) / (freq * frames);
        double avg_tint = ((double)g_renderer_profile.ticks_tint * 1000.0) / (freq * frames);
        double avg_gun = ((double)g_renderer_profile.ticks_gun * 1000.0) / (freq * frames);
        double avg_swap = ((double)g_renderer_profile.ticks_swap * 1000.0) / (freq * frames);
        double fps = (elapsed_ms > 0.0) ? (frames * 1000.0 / elapsed_ms) : 0.0;
        double threaded_world_pct = (100.0 * (double)g_renderer_profile.threaded_world_frames) / frames;
        double threaded_tint_pct = (100.0 * (double)g_renderer_profile.threaded_tint_frames) / frames;
        double avg_world_workers = (g_renderer_profile.world_workers_samples > 0)
            ? ((double)g_renderer_profile.world_workers_total / (double)g_renderer_profile.world_workers_samples)
            : 0.0;
        double avg_tint_workers = (g_renderer_profile.tint_workers_samples > 0)
            ? ((double)g_renderer_profile.tint_workers_total / (double)g_renderer_profile.tint_workers_samples)
            : 0.0;
        double avg_prepass_total = (double)g_renderer_profile.prepass_zone_total / frames;
        double avg_prepass_valid = (double)g_renderer_profile.prepass_zone_valid_total / frames;
        double avg_prepass_clip_px = (double)g_renderer_profile.prepass_clip_pixels_total / frames;
        uint64_t writes_total = renderer_workload_estimated_writes(&g_renderer_profile.workload_totals);
        uint64_t sprite_alpha_reject = 0;
        if (g_renderer_profile.workload_totals.sprite_pixels_tested >
            g_renderer_profile.workload_totals.sprite_pixels_drawn) {
            sprite_alpha_reject = g_renderer_profile.workload_totals.sprite_pixels_tested -
                                  g_renderer_profile.workload_totals.sprite_pixels_drawn;
        }
        double avg_writes = (double)writes_total / frames;
        double avg_world_wall = ((double)g_renderer_profile.workload_totals.ticks_wall * 1000.0) / (freq * frames);
        double avg_world_floor = ((double)g_renderer_profile.workload_totals.ticks_floor * 1000.0) / (freq * frames);
        double avg_world_sprite = ((double)g_renderer_profile.workload_totals.ticks_sprite * 1000.0) / (freq * frames);
        double avg_floor_px = (double)g_renderer_profile.workload_totals.floor_pixels / frames;
        double avg_floor_fast_px = (double)g_renderer_profile.workload_totals.floor_fast_pixels / frames;
        double avg_floor_fast_spans = (double)g_renderer_profile.workload_totals.floor_fast_spans / frames;
        double avg_wall_px = (double)(g_renderer_profile.workload_totals.wall_pixels_core +
                                      g_renderer_profile.workload_totals.wall_pixels_side_ext +
                                      g_renderer_profile.workload_totals.wall_pixels_cap_ext) / frames;
        double avg_wall_side_px = (double)g_renderer_profile.workload_totals.wall_pixels_side_ext / frames;
        double avg_wall_cap_px = (double)g_renderer_profile.workload_totals.wall_pixels_cap_ext / frames;
        double avg_wall_cols = (double)g_renderer_profile.workload_totals.wall_columns / frames;
        double avg_wall_segs = (double)g_renderer_profile.workload_totals.wall_segments / frames;
        double avg_wall_px_per_col = (g_renderer_profile.workload_totals.wall_columns > 0)
            ? ((double)(g_renderer_profile.workload_totals.wall_pixels_core +
                        g_renderer_profile.workload_totals.wall_pixels_side_ext +
                        g_renderer_profile.workload_totals.wall_pixels_cap_ext) /
               (double)g_renderer_profile.workload_totals.wall_columns)
            : 0.0;
        double avg_wall_cols_per_seg = (g_renderer_profile.workload_totals.wall_segments > 0)
            ? ((double)g_renderer_profile.workload_totals.wall_columns /
               (double)g_renderer_profile.workload_totals.wall_segments)
            : 0.0;
        double avg_wall_ext_pct = (avg_wall_px > 0.0)
            ? (100.0 * (avg_wall_side_px + avg_wall_cap_px) / avg_wall_px)
            : 0.0;
        double avg_wall_ms_per_mpx = (avg_wall_px > 0.0)
            ? (avg_world_wall * 1000000.0 / avg_wall_px)
            : 0.0;
        double avg_floor_ms_per_mpx = (avg_floor_px > 0.0)
            ? (avg_world_floor * 1000000.0 / avg_floor_px)
            : 0.0;
        double avg_floor_fast_pct = (avg_floor_px > 0.0)
            ? (100.0 * avg_floor_fast_px / avg_floor_px)
            : 0.0;
        double avg_world_ms_per_mwrite = (avg_writes > 0.0)
            ? (avg_world * 1000000.0 / avg_writes)
            : 0.0;
        double avg_overdraw = (g_renderer_profile.screen_pixels_total > 0)
            ? ((double)writes_total / (double)g_renderer_profile.screen_pixels_total)
            : 0.0;
        uint64_t worst_writes = renderer_workload_estimated_writes(&g_renderer_profile.worst_workload);
        double worst_world_wall = ((double)g_renderer_profile.worst_workload.ticks_wall * 1000.0) / freq;
        double worst_world_floor = ((double)g_renderer_profile.worst_workload.ticks_floor * 1000.0) / freq;
        double worst_world_sprite = ((double)g_renderer_profile.worst_workload.ticks_sprite * 1000.0) / freq;
        double worst_floor_px = (double)g_renderer_profile.worst_workload.floor_pixels;
        double worst_floor_fast_px = (double)g_renderer_profile.worst_workload.floor_fast_pixels;
        double worst_wall_px = (double)(g_renderer_profile.worst_workload.wall_pixels_core +
                                        g_renderer_profile.worst_workload.wall_pixels_side_ext +
                                        g_renderer_profile.worst_workload.wall_pixels_cap_ext);
        double worst_wall_px_per_col = (g_renderer_profile.worst_workload.wall_columns > 0)
            ? (worst_wall_px / (double)g_renderer_profile.worst_workload.wall_columns)
            : 0.0;
        double worst_wall_cols_per_seg = (g_renderer_profile.worst_workload.wall_segments > 0)
            ? ((double)g_renderer_profile.worst_workload.wall_columns /
               (double)g_renderer_profile.worst_workload.wall_segments)
            : 0.0;
        double worst_wall_ext_pct = (worst_wall_px > 0.0)
            ? (100.0 * (double)(g_renderer_profile.worst_workload.wall_pixels_side_ext +
                                g_renderer_profile.worst_workload.wall_pixels_cap_ext) / worst_wall_px)
            : 0.0;
        double worst_wall_ms_per_mpx = (worst_wall_px > 0.0)
            ? (worst_world_wall * 1000000.0 / worst_wall_px)
            : 0.0;
        double worst_floor_ms_per_mpx = (worst_floor_px > 0.0)
            ? (worst_world_floor * 1000000.0 / worst_floor_px)
            : 0.0;
        double worst_floor_fast_pct = (worst_floor_px > 0.0)
            ? (100.0 * worst_floor_fast_px / worst_floor_px)
            : 0.0;
        double worst_world_ms_per_mwrite = (worst_writes > 0)
            ? (g_renderer_profile.worst_world_ms * 1000000.0 / (double)worst_writes)
            : 0.0;
        double worst_overdraw = (g_renderer_profile.worst_screen_pixels > 0)
            ? ((double)worst_writes / (double)g_renderer_profile.worst_screen_pixels)
            : 0.0;
        const char *worst_water = "none";
        if (g_renderer_profile.worst_fill_screen_water > 0) worst_water = "strong";
        else if (g_renderer_profile.worst_fill_screen_water < 0) worst_water = "weak";

        printf("[RPROF] frames=%llu fps=%.1f ms(avg): total=%.3f setup=%.3f world=%.3f tint=%.3f gun=%.3f swap=%.3f threaded: world=%.0f%% tint=%.0f%% workers(avg): world=%.1f tint=%.1f\n",
               (unsigned long long)g_renderer_profile.frames,
               fps,
               avg_total, avg_setup, avg_world, avg_tint, avg_gun, avg_swap,
               threaded_world_pct, threaded_tint_pct,
               avg_world_workers, avg_tint_workers);
        printf("[RPROF] workload(avg/frame): prepass=%.1f/%.1f clip_px=%.0f writes=%.0f overdraw=%.2fx wall_px=%.0f floor_px=%.0f water_px=%.0f sprite_draw=%.0f sprite_test=%.0f sprite_wall_occ=%.0f sprite_spill_occ=%.0f sprite_alpha_drop=%.0f water_frames: strong=%llu weak=%llu slow>=%.2fms=%llu\n",
               avg_prepass_valid, avg_prepass_total, avg_prepass_clip_px,
               avg_writes, avg_overdraw,
               (double)(g_renderer_profile.workload_totals.wall_pixels_core +
                        g_renderer_profile.workload_totals.wall_pixels_side_ext +
                        g_renderer_profile.workload_totals.wall_pixels_cap_ext) / frames,
               (double)g_renderer_profile.workload_totals.floor_pixels / frames,
               (double)g_renderer_profile.workload_totals.water_pixels / frames,
               (double)g_renderer_profile.workload_totals.sprite_pixels_drawn / frames,
               (double)g_renderer_profile.workload_totals.sprite_pixels_tested / frames,
               (double)g_renderer_profile.workload_totals.sprite_pixels_wall_occluded / frames,
               (double)g_renderer_profile.workload_totals.sprite_pixels_spill_occluded / frames,
               (double)sprite_alpha_reject / frames,
               (unsigned long long)g_renderer_profile.fill_water_strong_frames,
               (unsigned long long)g_renderer_profile.fill_water_weak_frames,
               g_renderer_profile.slow_threshold_ms,
               (unsigned long long)g_renderer_profile.slow_frames);
         printf("[RPROF] world(avg): wall=%.3fms(%.0f%%) floor=%.3fms(%.0f%%) sprite=%.3fms(%.0f%%) efficiency=%.3f ms/Mwrite\n",
             avg_world_wall, (avg_world > 0.0) ? (100.0 * avg_world_wall / avg_world) : 0.0,
             avg_world_floor, (avg_world > 0.0) ? (100.0 * avg_world_floor / avg_world) : 0.0,
             avg_world_sprite, (avg_world > 0.0) ? (100.0 * avg_world_sprite / avg_world) : 0.0,
             avg_world_ms_per_mwrite);
         printf("[RPROF] wall(avg): segs=%.0f cols=%.0f px/col=%.1f cols/seg=%.1f side_px=%.0f cap_px=%.0f ext=%.1f%% efficiency=%.3f ms/Mwallpx\n",
             avg_wall_segs, avg_wall_cols, avg_wall_px_per_col, avg_wall_cols_per_seg,
             avg_wall_side_px, avg_wall_cap_px, avg_wall_ext_pct, avg_wall_ms_per_mpx);
         printf("[RPROF] floor(avg): px=%.0f fast_px=%.0f fast_spans=%.0f fast=%.0f%% efficiency=%.3f ms/Mfloorpx\n",
             avg_floor_px, avg_floor_fast_px, avg_floor_fast_spans, avg_floor_fast_pct, avg_floor_ms_per_mpx);
        printf("[RPROF] world setup(avg): objects=%.3fms (includes sprites) backdrop=%.3fms\n",
               g_renderer_profile.workload_totals.ticks_objects * 1000.0 / (freq * frames),
               g_renderer_profile.workload_totals.ticks_backdrop * 1000.0 / (freq * frames));
        printf("[RPROF] detail(avg): floor_geometry=%.3f object_select=%.3f occluder=%.3f wall_kernel=%.3f wall_rows=%.3f ms\n",
               g_renderer_profile.workload_totals.ticks_floor_geometry * 1000.0 / (freq * frames),
               g_renderer_profile.workload_totals.ticks_object_select * 1000.0 / (freq * frames),
               g_renderer_profile.workload_totals.ticks_occluder * 1000.0 / (freq * frames),
               g_renderer_profile.workload_totals.ticks_wall_kernel * 1000.0 / (freq * frames),
               g_renderer_profile.workload_totals.ticks_wall_rows * 1000.0 / (freq * frames));
        if (g_renderer_profile.worst_total_ms > 0.0) {
            printf("[RPROF] worst frame=%llu total=%.3fms setup=%.3f world=%.3f tint=%.3f gun=%.3f swap=%.3f prepass=%d/%d clip_px=%d workers(world/tint)=%d/%d writes=%llu overdraw=%.2fx wall_px=%llu floor_px=%llu water_px=%llu sprite_draw=%llu sprite_test=%llu sprite_wall_occ=%llu sprite_spill_occ=%llu water=%s\n",
                   (unsigned long long)g_renderer_profile.worst_frame_idx,
                   g_renderer_profile.worst_total_ms,
                   g_renderer_profile.worst_setup_ms,
                   g_renderer_profile.worst_world_ms,
                   g_renderer_profile.worst_tint_ms,
                   g_renderer_profile.worst_gun_ms,
                   g_renderer_profile.worst_swap_ms,
                   g_renderer_profile.worst_prepass_valid,
                   g_renderer_profile.worst_prepass_total,
                   g_renderer_profile.worst_prepass_clip_pixels,
                   g_renderer_profile.worst_world_workers,
                   g_renderer_profile.worst_tint_workers,
                   (unsigned long long)worst_writes,
                   worst_overdraw,
                   (unsigned long long)(g_renderer_profile.worst_workload.wall_pixels_core +
                                        g_renderer_profile.worst_workload.wall_pixels_side_ext +
                                        g_renderer_profile.worst_workload.wall_pixels_cap_ext),
                   (unsigned long long)g_renderer_profile.worst_workload.floor_pixels,
                   (unsigned long long)g_renderer_profile.worst_workload.water_pixels,
                   (unsigned long long)g_renderer_profile.worst_workload.sprite_pixels_drawn,
                   (unsigned long long)g_renderer_profile.worst_workload.sprite_pixels_tested,
                   (unsigned long long)g_renderer_profile.worst_workload.sprite_pixels_wall_occluded,
                   (unsigned long long)g_renderer_profile.worst_workload.sprite_pixels_spill_occluded,
                   worst_water);
                 printf("[RPROF] worst world breakdown: wall=%.3fms floor=%.3fms sprite=%.3fms efficiency=%.3f ms/Mwrite\n",
                     worst_world_wall, worst_world_floor, worst_world_sprite, worst_world_ms_per_mwrite);
                     printf("[RPROF] worst wall breakdown: cols=%llu segs=%llu px/col=%.1f cols/seg=%.1f ext=%.1f%% efficiency=%.3f ms/Mwallpx\n",
                         (unsigned long long)g_renderer_profile.worst_workload.wall_columns,
                         (unsigned long long)g_renderer_profile.worst_workload.wall_segments,
                         worst_wall_px_per_col, worst_wall_cols_per_seg,
                         worst_wall_ext_pct, worst_wall_ms_per_mpx);
                    printf("[RPROF] worst floor breakdown: px=%llu fast_px=%llu fast=%.0f%% efficiency=%.3f ms/Mfloorpx\n",
                        (unsigned long long)g_renderer_profile.worst_workload.floor_pixels,
                        (unsigned long long)g_renderer_profile.worst_workload.floor_fast_pixels,
                        worst_floor_fast_pct,
                        worst_floor_ms_per_mpx);
        }
        fflush(stdout);
    }

    g_renderer_profile.report_window_start = now;
    g_renderer_profile.next_report_at = now + g_renderer_profile.report_interval_ticks;
    g_renderer_profile.frames = 0;
    g_renderer_profile.threaded_world_frames = 0;
    g_renderer_profile.threaded_tint_frames = 0;
    g_renderer_profile.world_workers_total = 0;
    g_renderer_profile.world_workers_samples = 0;
    g_renderer_profile.tint_workers_total = 0;
    g_renderer_profile.tint_workers_samples = 0;
    g_renderer_profile.ticks_total = 0;
    g_renderer_profile.ticks_setup_prepass = 0;
    g_renderer_profile.ticks_world = 0;
    g_renderer_profile.ticks_tint = 0;
    g_renderer_profile.ticks_gun = 0;
    g_renderer_profile.ticks_swap = 0;
    g_renderer_profile.screen_pixels_total = 0;
    g_renderer_profile.prepass_zone_total = 0;
    g_renderer_profile.prepass_zone_valid_total = 0;
    g_renderer_profile.prepass_clip_pixels_total = 0;
    g_renderer_profile.fill_water_strong_frames = 0;
    g_renderer_profile.fill_water_weak_frames = 0;
    g_renderer_profile.slow_frames = 0;
    renderer_workload_stats_reset(&g_renderer_profile.workload_totals);
    g_renderer_profile.worst_frame_idx = 0;
    g_renderer_profile.worst_total_ms = 0.0;
    g_renderer_profile.worst_setup_ms = 0.0;
    g_renderer_profile.worst_world_ms = 0.0;
    g_renderer_profile.worst_tint_ms = 0.0;
    g_renderer_profile.worst_gun_ms = 0.0;
    g_renderer_profile.worst_swap_ms = 0.0;
    g_renderer_profile.worst_prepass_total = 0;
    g_renderer_profile.worst_prepass_valid = 0;
    g_renderer_profile.worst_prepass_clip_pixels = 0;
    g_renderer_profile.worst_world_workers = 0;
    g_renderer_profile.worst_tint_workers = 0;
    g_renderer_profile.worst_fill_screen_water = 0;
    g_renderer_profile.worst_screen_pixels = 0;
    renderer_workload_stats_reset(&g_renderer_profile.worst_workload);
}

/* Debug helper:
 * Set AB3D_CLIP_TRACE_FRAMES=N to print portal clip windows for first N frames. */
static AB3D_ATTR_UNUSED int renderer_take_clip_trace_slot(void)
{
    if (!g_clip_trace_initialized) {
        const char *env = getenv("AB3D_CLIP_TRACE_FRAMES");
        if (env) g_clip_trace_frames_left = atoi(env);
        g_clip_trace_initialized = 1;
    }
    if (g_clip_trace_frames_left > 0) {
        g_clip_trace_frames_left--;
        return 1;
    }
    return 0;
}

static int renderer_peek_clip_trace_slot(void)
{
    if (!g_clip_trace_initialized) {
        const char *env = getenv("AB3D_CLIP_TRACE_FRAMES");
        if (env) g_clip_trace_frames_left = atoi(env);
        g_clip_trace_initialized = 1;
    }
    return (g_clip_trace_frames_left > 0) ? 1 : 0;
}

static void renderer_consume_clip_trace_slot(void)
{
    if (!g_clip_trace_initialized) {
        (void)renderer_peek_clip_trace_slot();
    }
    if (g_clip_trace_frames_left > 0) g_clip_trace_frames_left--;
}

/* Debug helper:
 * Set AB3D_ZONE_TRACE_FRAMES=N to print prepass visibility and per-zone draw deltas
 * for the first N frames. Intended for diagnosing unexpected zone visibility. */
static AB3D_ATTR_UNUSED int renderer_take_zone_trace_slot(void)
{
    if (!g_zone_trace_initialized) {
        const char *env = getenv("AB3D_ZONE_TRACE_FRAMES");
        if (env) g_zone_trace_frames_left = atoi(env);
        g_zone_trace_initialized = 1;
    }
    if (g_zone_trace_frames_left > 0) {
        g_zone_trace_frames_left--;
        return 1;
    }
    return 0;
}

static int renderer_peek_zone_trace_slot(void)
{
    if (!g_zone_trace_initialized) {
        const char *env = getenv("AB3D_ZONE_TRACE_FRAMES");
        if (env) g_zone_trace_frames_left = atoi(env);
        g_zone_trace_initialized = 1;
    }
    return (g_zone_trace_frames_left > 0) ? 1 : 0;
}

static void renderer_consume_zone_trace_slot(void)
{
    if (!g_zone_trace_initialized) {
        (void)renderer_peek_zone_trace_slot();
    }
    if (g_zone_trace_frames_left > 0) g_zone_trace_frames_left--;
}

static int renderer_profile_env_enabled(void)
{
    static int s_cached = -1;
    if (s_cached < 0) {
        const char *env = SDL_getenv("AB3D_PROFILE_RENDER");
        if (!env || !*env) s_cached = 0;
        else s_cached = (atoi(env) > 0) ? 1 : 0;
    }
    return s_cached;
}

/* Optional trace-area filters shared by CLIP and ZONEVIS traces.
 * If unset, traces fire on the next eligible frame.
 * If set, traces only consume a slot when the current frame matches.
 * Values use the engine's internal indexing (same as logs / save data). */
static void renderer_trace_filter_init(void)
{
    if (!g_trace_filter_initialized) {
        const char *env = SDL_getenv("AB3D_TRACE_LEVEL");
        if (env && *env) {
            g_trace_filter_have_level = 1;
            g_trace_filter_level = atoi(env);
        }
        env = SDL_getenv("AB3D_TRACE_PLAYER_ZONE");
        if (env && *env) {
            g_trace_filter_have_player_zone = 1;
            g_trace_filter_player_zone = atoi(env);
        }
        g_trace_filter_initialized = 1;
    }
}

static int renderer_trace_filters_match(const GameState *state)
{
    const PlayerState *plr;
    renderer_trace_filter_init();
    if (!state) return 0;
    plr = (state->mode == MODE_SLAVE) ? &state->plr2 : &state->plr1;
    if (g_trace_filter_have_level && state->current_level != g_trace_filter_level) {
        return 0;
    }
    if (g_trace_filter_have_player_zone && plr->zone != g_trace_filter_player_zone) {
        return 0;
    }
    return 1;
}

void renderer_request_zone_trace(void)
{
    g_renderer_zone_trace_requested = 1;
}

static const uint8_t *renderer_find_lgr_entry_for_zone(const GameState *state,
                                                       int16_t zone_id,
                                                       int *out_lgr_index,
                                                       int16_t *out_clip_off)
{
    const uint8_t *lgr = state ? state->view_list_of_graph_rooms : NULL;
    int lgr_index = 0;

    if (out_lgr_index) *out_lgr_index = -1;
    if (out_clip_off) *out_clip_off = -1;
    if (!state || !lgr || zone_id < 0) return NULL;

    while (rd16(lgr) >= 0) {
        int16_t entry_zone = -1;
        if (renderer_resolve_lgr_entry_zone_id(&state->level, rd16(lgr), &entry_zone) &&
            entry_zone == zone_id) {
            if (out_lgr_index) *out_lgr_index = lgr_index;
            if (out_clip_off) *out_clip_off = rd16(lgr + 2);
            return lgr;
        }
        lgr += 8;
        lgr_index++;
    }

    return NULL;
}

#ifdef AB3D_AMIGA
static const uint8_t *amiga_lgr_source,*amiga_lgr_level;
static const uint8_t *amiga_lgr_entries[RENDERER_MAX_ZONE_ORDER];
#endif
static void renderer_build_lgr_first_entry_lookup(const GameState *state,
                                                  const uint8_t **out_entries)
{
    if (!out_entries) return;

    for (int i = 0; i < RENDERER_MAX_ZONE_ORDER; i++) {
        out_entries[i] = NULL;
    }

    const uint8_t *lgr = state ? state->view_list_of_graph_rooms : NULL;
    if (!state || !lgr) return;

    int zone_slots = level_zone_slot_count(&state->level);
    while (rd16(lgr) >= 0) {
        int16_t entry_zone = -1;
        if (renderer_resolve_lgr_entry_zone_id(&state->level, rd16(lgr), &entry_zone) &&
            entry_zone >= 0 && entry_zone < RENDERER_MAX_ZONE_ORDER &&
            (zone_slots <= 0 || entry_zone < zone_slots) &&
            !out_entries[(uint16_t)entry_zone]) {
            out_entries[(uint16_t)entry_zone] = lgr;
        }
        lgr += 8;
    }
}

static int renderer_count_lgr_entries(const GameState *state)
{
    const uint8_t *lgr = state ? state->view_list_of_graph_rooms : NULL;
    int count = 0;
    if (!lgr) return 0;
    while (rd16(lgr) >= 0) {
        count++;
        lgr += 8;
    }
    return count;
}

static void renderer_log_world_zone_prepass(const GameState *state,
                                            const RendererWorldZonePrepass *prepass,
                                            uint32_t frame_idx)
{
    const PlayerState *plr = state ? ((state->mode == MODE_SLAVE) ? &state->plr2 : &state->plr1) : NULL;
    int count = 0;
    int valid = 0;
    int lgr_count = renderer_count_lgr_entries(state);

    if (!prepass) return;
    count = prepass->count;
    if (count < 0) count = 0;
    if (count > RENDERER_MAX_ZONE_ORDER) count = RENDERER_MAX_ZONE_ORDER;
    for (int i = 0; i < count; i++) {
        if (prepass->valid[i]) valid++;
    }

        printf("[ZONEVIS][frame %u] begin level=%d player_zone=%d zone_order=%d lgr=%d prepass_valid=%d width=%d threads=%d\n",
            (unsigned)frame_idx,
            state ? (int)state->current_level : -1,
            plr ? (int)plr->zone : -1,
            count, lgr_count, valid, g_renderer.width,
            (state && state->cfg_render_threads && !g_renderer_zone_trace_active) ? 1 : 0);
    for (int i = 0; i < count; i++) {
        int16_t zone_id = prepass->zone_ids[i];
        int lgr_index = -1;
        int16_t clip_off = -1;
        int dup_of = -1;
        int clip_left = (int)prepass->left_px[i];
        int clip_right = (int)prepass->right_px[i];
        int clip_w = clip_right - clip_left;

        (void)renderer_find_lgr_entry_for_zone(state, zone_id, &lgr_index, &clip_off);
        for (int j = 0; j < i; j++) {
            if (prepass->zone_ids[j] == zone_id) {
                dup_of = j;
                break;
            }
        }

        if (!prepass->valid[i]) {
            clip_left = 0;
            clip_right = 0;
            clip_w = 0;
        }

         printf("[ZONEVIS][frame %u] prepass[%02d] zone=%d dup_of=%d lgr_idx=%d clip_off=%d valid=%d clip=[%d,%d) w=%d lower=%d[%d,%d] upper=%d[%d,%d] order=%s\n",
               (unsigned)frame_idx, i, (int)zone_id, dup_of, lgr_index, (int)clip_off,
             prepass->valid[i] ? 1 : 0, clip_left, clip_right, clip_w,
             prepass->lower_clip[i].valid ? 1 : 0,
             (int)prepass->lower_clip[i].top_clip,
             (int)prepass->lower_clip[i].bot_clip,
             prepass->upper_clip[i].valid ? 1 : 0,
             (int)prepass->upper_clip[i].top_clip,
             (int)prepass->upper_clip[i].bot_clip,
             prepass->draw_upper_first[i] ? "upper-first" : "lower-first");
    }
    fflush(stdout);
}

static void renderer_log_world_zone_draw(uint32_t frame_idx,
                                         int order_idx,
                                         int16_t zone_id,
                                         int left_clip_px,
                                         int right_clip_px,
                                         int drew_lower,
                                         int drew_upper,
                                         int upper_first,
                                         uint64_t zone_ticks,
                                         const RendererWorkloadStats *delta)
{
    double zone_ms = 0.0;
    double wall_ms = 0.0;
    double floor_ms = 0.0;
    double water_ms = 0.0;
    double dry_floor_ms = 0.0;
    double sprite_ms = 0.0;
    uint64_t writes = renderer_workload_estimated_writes(delta);
    uint64_t wall_px = 0;
    uint64_t dry_floor_px = 0;
    uint64_t freq = 0;

    if (!delta) return;
    wall_px = delta->wall_pixels_core + delta->wall_pixels_side_ext + delta->wall_pixels_cap_ext;
    freq = SDL_GetPerformanceFrequency();
    if (freq == 0) freq = 1;
    zone_ms = ((double)zone_ticks * 1000.0) / (double)freq;
    wall_ms = ((double)delta->ticks_wall * 1000.0) / (double)freq;
    floor_ms = ((double)delta->ticks_floor * 1000.0) / (double)freq;
    water_ms = ((double)delta->ticks_water * 1000.0) / (double)freq;
    dry_floor_ms = floor_ms - water_ms;
    if (dry_floor_ms < 0.0) dry_floor_ms = 0.0;
    sprite_ms = ((double)delta->ticks_sprite * 1000.0) / (double)freq;
    dry_floor_px = (delta->floor_pixels >= delta->water_pixels)
        ? (delta->floor_pixels - delta->water_pixels)
        : 0;

    const char *passes = "none";
    const char *order = "none";
    if (drew_lower && drew_upper) {
        passes = "upper+lower";
        order = upper_first ? "upper-first" : "lower-first";
    } else if (drew_upper) {
        passes = "upper";
        order = "upper-only";
    } else if (drew_lower) {
        passes = "lower";
        order = "lower-only";
    }

    printf("[ZONEVIS][frame %u] draw[%02d] zone=%d clip=[%d,%d) passes=%s order=%s ms=%.3f wall_ms=%.3f floor_ms=%.3f dry_floor_ms=%.3f water_ms=%.3f sprite_ms=%.3f writes=%llu wall_px=%llu floor_px=%llu dry_floor_px=%llu water_px=%llu sprite_draw=%llu sprite_test=%llu\n",
           (unsigned)frame_idx, order_idx, (int)zone_id,
           left_clip_px, right_clip_px,
           passes,
           order,
           zone_ms,
           wall_ms,
           floor_ms,
           dry_floor_ms,
           water_ms,
           sprite_ms,
           (unsigned long long)writes,
           (unsigned long long)wall_px,
           (unsigned long long)delta->floor_pixels,
           (unsigned long long)dry_floor_px,
           (unsigned long long)delta->water_pixels,
           (unsigned long long)delta->sprite_pixels_drawn,
           (unsigned long long)delta->sprite_pixels_tested);
}

/* Project rotated X/Z to current render pixel-space X, matching wall path math.
 * vz is in 24.8 fixed-point (ROT_Z_FRAC_BITS fractional bits). */
static inline int64_t project_x_to_pixels_wide(int32_t vx, int32_t vz)
{
    if (vz <= 0) return (vx >= 0) ? g_renderer.width : -g_renderer.width;
    int center_x = g_renderer.view_center_x;
    int w = g_renderer.width;
    if (w < 1) w = 1;
    if (center_x < 0 || center_x >= w)
        center_x = (w * 47) / 96;
    int proj_x = renderer_proj_x_scale_px();
#ifdef AB3D_AMIGA
    if(proj_x==3 && vx>=-2796202 && vx<=2796202)return (vx*768)/vz+center_x;
#endif
    return renderer_divide_i64_i32((int64_t)vx * proj_x * (1 << ROT_Z_FRAC_BITS), vz) + center_x;
}

static inline int project_x_to_pixels(int32_t vx, int32_t vz)
{
    return (int)project_x_to_pixels_wide(vx, vz);
}

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
static int g_dos_level_projection_active;
static RendererRoundCache g_dos_y_projection_cache;
#ifdef AB3D_AMIGA
static RendererRoundCache amiga_y_projection_cache[256];
static inline int32_t renderer_amiga_project_y(int64_t numerator,int32_t depth)
{
    unsigned hash=(unsigned)numerator ^ (unsigned)(numerator>>32) ^ (unsigned)depth;
    hash^=hash>>8;
    return renderer_divide_round_cached(&amiga_y_projection_cache[hash&255],numerator,depth);
}
#endif
#endif

/* Shared vertices recur in portal clips and floor/ceiling edges. DOS reuses
 * the unused legacy on_screen storage, retaining the exact division result.
 * Near-clipped endpoints use the ordinary projection instead. */
static inline int64_t project_level_point_x_wide(int index)
{
    RendererState *r = &g_renderer;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    int current = g_dos_level_projection_active && r->rotate_stamp &&
        r->rotated_stamp[index] == r->rotate_stamp;
    if (current && r->point_screen_x[index] != INT32_MIN)
        return r->point_screen_x[index];
#endif
    int64_t x = project_x_to_pixels_wide(r->rotated[index].x, r->rotated[index].z);
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    /* Very near water vertices can project beyond signed 32 bits. Preserve
     * those wide results without assigning a truncated cache entry. */
    if (current && x > INT32_MIN && x <= INT32_MAX)
        r->point_screen_x[index] = (int32_t)x;
#endif
    return x;
}

#ifdef AB3D_DOS
void renderer_dos_check_projection_cache(void)
{
    RendererState *r = &g_renderer;
    const int index = MAX_POINTS - 1;
    RotatedPoint saved_point = r->rotated[index];
    int32_t saved_x = r->point_screen_x[index];
    uint32_t saved_stamp = r->rotated_stamp[index], saved_frame = r->rotate_stamp;
    int saved_active = g_dos_level_projection_active, saved_center = r->view_center_x;
    static const int32_t xs[] = {INT32_MIN, -4194304, -65537, -1, 0, 1, 65537, 4194303, INT32_MAX};
    static const int32_t zs[] = {-1, 0, 1, 2, 3, 127, 255, 256, 257, 65535, INT32_MAX};
    unsigned checked = 0;
    r->view_center_x = 0;
    for (int mode = 0; mode < 4; mode++) {
        for (unsigned x = 0; x < sizeof(xs) / sizeof(*xs); x++) {
            for (unsigned z = 0; z <= sizeof(zs) / sizeof(*zs); z++) {
                r->rotated[index].x = xs[x];
                r->rotated[index].z = z < sizeof(zs) / sizeof(*zs) ? zs[z]
                    : renderer_proj_x_scale_px() * (1 << ROT_Z_FRAC_BITS);
                r->rotate_stamp = mode == 3 ? 0 : 1;
                r->rotated_stamp[index] = mode == 2 ? 2 : r->rotate_stamp;
                g_dos_level_projection_active = mode != 1;
                r->point_screen_x[index] = mode == 0 ? INT32_MIN : 13;
                int64_t expected = project_x_to_pixels_wide(r->rotated[index].x, r->rotated[index].z);
                int32_t expected_cache = mode != 0 ? 13
                    : expected > INT32_MIN && expected <= INT32_MAX ? (int32_t)expected : INT32_MIN;
                if (project_level_point_x_wide(index) != expected ||
                    project_level_point_x_wide(index) != expected ||
                    r->point_screen_x[index] != expected_cache) {
                    fprintf(stderr, "DOS level-point projection cache mismatch\n"); exit(1);
                }
                checked++;
            }
        }
    }
    r->rotated[index] = saved_point;
    r->point_screen_x[index] = saved_x;
    r->rotated_stamp[index] = saved_stamp;
    r->rotate_stamp = saved_frame;
    r->view_center_x = saved_center;
    g_dos_level_projection_active = saved_active;
    printf("[DOSCHECK] %u level-point projection cache cases match uncached results, including stale and wide inputs\n", checked);
}
#endif

#ifdef AB3D_AMIGA
static unsigned amiga_floor_edges_verified;
/* When both projected endpoints lie in this signed range, the 16.16
 * interpolation step and every clipped intermediate fit in a signed long.
 * Reuse the same edge walker without computing wide products per edge. */
static inline bool renderer_amiga_floor_edge_narrow(int64_t sx1,int64_t sx2,
    int sy1,int sy2,int dy,int first,int last,int h,int eb1,int eb2,
    int16_t *left,int16_t *right,int16_t *left_bright,int16_t *right_bright)
{
    if(sx1<-16384 || sx1>16383 || sx2<-16384 || sx2>16383 ||
       (uint32_t)sy1+0x100000u>0x200000u || (uint32_t)sy2+0x100000u>0x200000u ||
       !dy || first<0 || last>=h || first>last ||
       first<(dy>0?sy1:sy2) || last>(dy>0?sy2:sy1))return false;
    bool gouraud=left_bright || right_bright;
    if(gouraud && ((uint32_t)eb1+16384u>32767u || (uint32_t)eb2+16384u>32767u))return false;
    int32_t dx=((int32_t)sx2-(int32_t)sx1)*65536/dy;
    int offset=first-(dy>0?sy1:sy2);
    int32_t x=(int32_t)(dy>0?sx1:sx2)*65536+dx*offset;
    int32_t db=0,b=0;
    if(gouraud) {
        db=(eb2-eb1)*65536/dy;
        b=(dy>0?eb1:eb2)*65536+db*offset;
    }
    if(amiga_verify_floor_math) {
        int64_t ref_dx=renderer_divide_i64_i32((sx2-sx1)*65536,dy);
        int64_t ref_x=(dy>0?sx1:sx2)*65536+ref_dx*offset;
        int64_t ref_db=renderer_divide_i64_i32(((int64_t)eb2-eb1)*65536,dy);
        int64_t ref_b=(int64_t)(dy>0?eb1:eb2)*65536+ref_db*offset;
        if(x!=ref_x || dx!=ref_dx || (gouraud && (b!=ref_b || db!=ref_db))) {
            fprintf(stderr,"Native floor edge interpolation mismatch\n");exit(1);
        }
        ++amiga_floor_edges_verified;
    }
    raster_floor_edge(left+first,right+first,left_bright?left_bright+first:NULL,
        right_bright?right_bright+first:NULL,last-first+1,(uint32_t)x,(uint32_t)dx,(uint32_t)b,(uint32_t)db);
    return true;
}
#endif

/* Project world Y to current render pixel-space Y using nearest-pixel rounding.
 * Matching wall/floor rounding avoids 1px seams along shared edges.
 * vz is in 24.8 fixed-point (ROT_Z_FRAC_BITS fractional bits). */
static inline int project_y_to_pixels_round(int32_t vy, int32_t vz, int32_t proj_y_scale, int center_y)
{
    int64_t den = (vz > 0) ? (int64_t)vz : 1;
    int64_t num = ((int64_t)vy * (int64_t)proj_y_scale * (int64_t)RENDER_SCALE) << ROT_Z_FRAC_BITS;
#ifdef AB3D_AMIGA
    return renderer_amiga_project_y(num,(int32_t)den)+center_y;
#elif defined(AB3D_DOS)
    return renderer_divide_round_cached(&g_dos_y_projection_cache, num, (int32_t)den) + center_y;
#else
    int64_t q = renderer_divide_i64_i32(num >= 0 ? num + den / 2 : num - den / 2, (int32_t)den);
    return (int)q + center_y;
#endif
}

/* Inverse of rotate_one_point and project_x/y_to_pixels, using the active
 * renderer scales/centres rather than an editor approximation of its FOV. */
int renderer_unproject_plane(int x, int y, int32_t plane_y, double *out_x, double *out_z)
{
    const RendererState *r = &g_renderer;
    if (!out_x || !out_z || x < 0 || y < 0 || x >= r->width || y >= r->height || r->proj_y_scale <= 0) return 0;
    const double row = (double)y - r->view_center_y;
    if (fabs(row) < 0.5) return 0;
    const double depth = (((double)plane_y - r->yoff) / WORLD_Y_SUBUNITS) * r->proj_y_scale * RENDER_SCALE / row;
    const double side = ((double)x - r->view_center_x) / (64.0 * renderer_proj_x_scale_px());
    const double determinant = (double)r->sinval * r->sinval + (double)r->cosval * r->cosval;
    if (depth <= 0 || determinant < 1) return 0;
    *out_x = r->xoff + depth * 16384.0 * (r->cosval * side + r->sinval) / determinant;
    *out_z = r->zoff + depth * 16384.0 * (r->cosval - r->sinval * side) / determinant;
    return isfinite(*out_x) && isfinite(*out_z) && *out_x >= -32768 && *out_x <= 32767 && *out_z >= -32768 && *out_z <= 32767;
}

/* Water can pass through the interpolated eye height. Keep its fractional Y
 * through projection instead of rounding a whole half-screen to the horizon. */
static inline int project_water_y_to_pixels(int32_t vy, int32_t vz, int32_t proj_y_scale, int center_y)
{
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    _Static_assert(ROT_Z_FRAC_BITS == WORLD_Y_FRAC_BITS, "Water projection requires equal Y/Z fractional bits");
    /* Cancel equal coordinate scales before dividing. Odd depths retain
     * exactly the same nearest-integer rounding as the expanded fraction. */
#ifdef AB3D_AMIGA
    return renderer_amiga_project_y((int64_t)vy*proj_y_scale*RENDER_SCALE,vz)+center_y;
#else
    return renderer_divide_round_cached(&g_dos_y_projection_cache, (int64_t)vy * proj_y_scale * RENDER_SCALE, vz) + center_y;
#endif
#else
    int64_t den = (int64_t)vz * (1 << WORLD_Y_FRAC_BITS);
    int64_t num = (int64_t)vy * proj_y_scale * RENDER_SCALE * (1 << ROT_Z_FRAC_BITS);
    return (int)((num >= 0 ? num + den / 2 : num - den / 2) / den) + center_y;
#endif
}

static int renderer_water_contains_eye(const LevelState *level, const int16_t *points, int count)
{
    int inside = 0;
    for (int i = 0, j = count - 1; i < count; j = i++) {
        int a = points[i], b = points[j];
        if (a < 0 || a >= MAX_POINTS || b < 0 || b >= MAX_POINTS) return 0;
        int32_t ax = rd16(level->points + a * 4) - g_renderer.xoff;
        int32_t az = rd16(level->points + a * 4 + 2) - g_renderer.zoff;
        int32_t bx = rd16(level->points + b * 4) - g_renderer.xoff;
        int32_t bz = rd16(level->points + b * 4 + 2) - g_renderer.zoff;
        if ((az > 0) != (bz > 0)) {
            int64_t cross = (int64_t)ax * bz - (int64_t)bx * az;
            if (cross != 0 && ((cross > 0) == (bz > az))) inside ^= 1;
        }
    }
    return inside;
}

static inline int renderer_view_center_y(void)
{
    int center_y = g_renderer.view_center_y;
    int h = g_renderer.height;
    if (h < 1) h = 1;
    if (center_y < 0 || center_y > h) center_y = h / 2;
    return center_y;
}

#ifdef AB3D_AMIGA
typedef struct AmigaFloorRows AmigaFloorRows;
#endif
typedef struct {
    int width;
    int base_w;
    int center_x;
    int16_t scaleval;
    int32_t cam_scale;
    int32_t cos_v;
    int32_t sin_v;
    uint64_t dist_num_abs;
#ifdef AB3D_AMIGA
    AmigaFloorRows *cache;
    uint32_t cam_u,cam_v;
#endif
} FloorDrawCommon;

typedef struct {
    int32_t dist;
    int32_t u_step;
    int32_t v_step;
    uint32_t u_base;
    uint32_t v_base;
    int16_t bright_term;
} FloorRowMath;

#ifdef AB3D_AMIGA
/* Equal-height floor polygons share the rotation-relative UV math. Cache
 * the exact scanline steps independently of camera X/Z translation. */
enum { AMIGA_FLOOR_CACHE_SLOTS=24, AMIGA_FLOOR_CACHE_ROWS=1201 };
typedef struct {
    uint32_t math_stamp,distance_stamp;
    FloorRowMath math;
} __attribute__((aligned(4))) AmigaFloorRow;
struct AmigaFloorRows {
    uint64_t distance;
    int16_t scale;
    uint32_t generation;
    uint32_t math_stamp,distance_stamp,last_used;
    int32_t near_dist,max_dist;
    AmigaFloorRow *rows;
};
static AmigaFloorRows amiga_floor_rows[AMIGA_FLOOR_CACHE_SLOTS];
static AmigaFloorRow *amiga_floor_row_storage;
static unsigned amiga_floor_row_capacity;
static unsigned amiga_floor_row_slots,amiga_floor_row_generation=1;
static unsigned amiga_floor_use_frame=1;
static bool amiga_floor_cache_active;
static unsigned amiga_floor_math_verified;

static void renderer_amiga_release_floor_rows(void)
{
    ab3d_aligned_free(amiga_floor_row_storage);
    amiga_floor_row_storage=NULL;
    amiga_floor_row_capacity=amiga_floor_row_slots=0;
    amiga_floor_cache_active=false;
    memset(amiga_floor_rows,0,sizeof amiga_floor_rows);
}

/* Reserve only the active view's scanlines in Fast RAM. Keep the exact
 * distance and UV math together in the record used by a row lookup. */
static void renderer_amiga_prepare_floor_rows(int height)
{
    unsigned capacity=height>=0 && height<AMIGA_FLOOR_CACHE_ROWS?(unsigned)height+1:0;
    if(amiga_floor_row_capacity==capacity)return;
    renderer_amiga_release_floor_rows();
    amiga_floor_row_capacity=capacity;
    if(!capacity)return;
    amiga_floor_row_storage=ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE,
        AMIGA_FLOOR_CACHE_SLOTS*capacity,sizeof *amiga_floor_row_storage);
    if(!amiga_floor_row_storage)return;
    for(unsigned i=0;i<AMIGA_FLOOR_CACHE_SLOTS;++i)
        amiga_floor_rows[i].rows=amiga_floor_row_storage+i*capacity;
}
#endif

static void renderer_floor_prepare_row_recip_table(int height)
{
    int max_dist = height;
    if (max_dist < 1) max_dist = 1;
    if (max_dist > RENDER_INTERNAL_MAX_DIM) max_dist = RENDER_INTERNAL_MAX_DIM;
    if (g_floor_row_abs_recip_limit >= max_dist) return;

    for (int dist = g_floor_row_abs_recip_limit + 1; dist <= max_dist; dist++) {
        g_floor_row_abs_recip_fp[dist] = (uint32_t)((((uint64_t)1u << FLOOR_ROW_RECIP_SHIFT) + (uint64_t)dist / 2u) / (uint64_t)dist);
    }
    g_floor_row_abs_recip_limit = max_dist;
}

static inline int renderer_floor_row_dist_from_screen_y(int y, int center_y)
{
    int row_dist = y - center_y;
    if (row_dist == 0) row_dist = (y < center_y) ? -1 : 1;
    return row_dist;
}

static inline void renderer_floor_apply_scale_pair(int32_t *d1, int32_t *d2, int16_t scaleval)
{
    if (scaleval == 0) return;

    int s = (int)scaleval;
    if (s > 0) {
        if (s > 15) s = 15;
        {
            int64_t t1 = (int64_t)(*d1) << s;
            int64_t t2 = (int64_t)(*d2) << s;
            if (t1 > INT32_MAX) t1 = INT32_MAX;
            if (t1 < INT32_MIN) t1 = INT32_MIN;
            if (t2 > INT32_MAX) t2 = INT32_MAX;
            if (t2 < INT32_MIN) t2 = INT32_MIN;
            *d1 = (int32_t)t1;
            *d2 = (int32_t)t2;
        }
    } else {
        s = -s;
        if (s > 15) s = 15;
        *d1 >>= s;
        *d2 >>= s;
    }
}

static inline int32_t renderer_floor_compute_cam_scale(int16_t scaleval)
{
    int32_t cam_scale = FLOOR_CAM_UV_SCALE;
    if (scaleval != 0) {
        int s = (int)scaleval;
        if (s > 0) {
            if (s > 15) s = 15;
            {
                int64_t t = (int64_t)cam_scale << s;
                if (t > INT32_MAX) t = INT32_MAX;
                cam_scale = (int32_t)t;
            }
        } else {
            s = -s;
            if (s > 15) s = 15;
            cam_scale >>= s;
            if (cam_scale < 1) cam_scale = 1;
        }
    }
    return cam_scale;
}

static inline void renderer_floor_prepare_common(FloorDrawCommon *common,
                                                 const RendererState *rs,
                                                 int32_t floor_height,
                                                 int16_t scaleval,
                                                 bool fractional_height)
{
    /* Keep the established Floor Parallax Fix 2x distance scale, but quantize
     * view-height changes to the same 1/256 world-Y unit used by wall/floor edge
     * projection. AB3DI.s DrawDisplay builds flooryoff from yoff>>8 before
     * itsafloordraw, so sub-unit bob must not move floor UVs ahead of walls. */
    uint64_t dist_num_abs;
    if(fractional_height) {
        /* Water retains its fractional height on both sides of the eye.
         * Use that exact distance as the scanline cache key too. */
        int64_t height=floor_height;
        if(height<0)height=-height;
        dist_num_abs=(uint64_t)(height*2*rs->proj_y_scale*RENDER_SCALE/(1<<WORLD_Y_FRAC_BITS));
    } else {
        int32_t fh_8=(floor_height>>WORLD_Y_FRAC_BITS)*2;
        int64_t dist_num=(int64_t)fh_8*rs->proj_y_scale*RENDER_SCALE;
        dist_num_abs=dist_num<0?(uint64_t)(-dist_num):(uint64_t)dist_num;
    }

    common->width = (rs->width > 0) ? rs->width : 1;
    common->base_w = renderer_clamp_base_width(g_proj_base_width);
    common->center_x = rs->view_center_x;
    if (common->center_x < 0 || common->center_x >= common->width)
        common->center_x = (common->width * 47) / 96;
    common->scaleval = scaleval;
    common->cam_scale = renderer_floor_compute_cam_scale(scaleval);
    common->cos_v = ((int32_t)rs->cosval) << 1;
    common->sin_v = ((int32_t)rs->sinval) << 1;
    common->dist_num_abs = dist_num_abs;
#ifdef AB3D_AMIGA
    common->cache=NULL;
    common->cam_u=(uint32_t)rs->xoff*(uint32_t)common->cam_scale;
    common->cam_v=(uint32_t)rs->zoff*(uint32_t)common->cam_scale;
    if(amiga_floor_cache_active) {
        unsigned i;
        for(i=0;i<amiga_floor_row_slots;i++) {
            if(amiga_floor_rows[i].distance==dist_num_abs && amiga_floor_rows[i].scale==scaleval)break;
        }
        if(i==AMIGA_FLOOR_CACHE_SLOTS) {
            for(i=0;i<AMIGA_FLOOR_CACHE_SLOTS;i++)
                if(amiga_floor_rows[i].last_used!=amiga_floor_use_frame)break;
        }
        if(i<AMIGA_FLOOR_CACHE_SLOTS) {
            AmigaFloorRows *rows=&amiga_floor_rows[i];
            if(i==amiga_floor_row_slots || rows->distance!=dist_num_abs || rows->scale!=scaleval ||
               rows->near_dist!=rs->floor_uv_dist_near || rows->max_dist!=rs->floor_uv_dist_max) {
                if(i==amiga_floor_row_slots)++amiga_floor_row_slots;
                rows->distance=dist_num_abs;rows->scale=scaleval;
                rows->near_dist=rs->floor_uv_dist_near;rows->max_dist=rs->floor_uv_dist_max;
                if(++rows->distance_stamp==0) {
                    for(unsigned row=0;row<amiga_floor_row_capacity;++row)
                        rows->rows[row].distance_stamp=0;
                    rows->distance_stamp=1;
                }
                rows->generation=0;
            }
            if(rows->generation!=amiga_floor_row_generation) {
                rows->generation=amiga_floor_row_generation;
                if(++rows->math_stamp==0) {
                    for(unsigned row=0;row<amiga_floor_row_capacity;++row)
                        rows->rows[row].math_stamp=0;
                    rows->math_stamp=1;
                }
            }
            rows->last_used=amiga_floor_use_frame;
            common->cache=rows;
        }
    }
#endif
}

static inline int32_t renderer_floor_compute_dist(const RendererState *rs,
                                                  const FloorDrawCommon *common,
                                                  int row_dist)
{
    int abs_row_dist = (row_dist < 0) ? -row_dist : row_dist;
    uint64_t dist_u64;

    if (abs_row_dist <= 3) {
        return rs->floor_uv_dist_near;
    }

    if (abs_row_dist <= g_floor_row_abs_recip_limit && g_floor_row_abs_recip_fp[abs_row_dist] != 0u) {
#ifdef AB3D_AMIGA
        /* The reciprocal is at most 2^22 (the near-plane rows have
         * already returned). Split a 32-bit distance numerator's
         * 24-bit-rounded product into 16-bit partial products so a
         * software 64-bit multiply and shift are unnecessary on the 060. */
        if(common->dist_num_abs<=UINT32_MAX) {
            uint32_t a=(uint32_t)common->dist_num_abs;
            uint32_t b=g_floor_row_abs_recip_fp[abs_row_dist];
            uint32_t ah=a>>16,bh=b>>16,al=a&65535,bl=b&65535;
            uint32_t low=al*bl,cross1=ah*bl,cross2=al*bh;
            uint32_t fraction=(low&0xffffff)+((cross1&255)<<16)+((cross2&255)<<16)+(1u<<23);
            uint32_t distance=(ah*bh<<8)+(cross1>>8)+(cross2>>8)+(low>>24)+(fraction>>24);
            if(distance<16)distance=16;
            if(distance>(uint32_t)rs->floor_uv_dist_max)distance=rs->floor_uv_dist_max;
            return (int32_t)distance;
        }
#endif
        uint64_t scaled = common->dist_num_abs * (uint64_t)g_floor_row_abs_recip_fp[abs_row_dist];
        dist_u64 = (scaled + ((uint64_t)1u << (FLOOR_ROW_RECIP_SHIFT - 1))) >> FLOOR_ROW_RECIP_SHIFT;
    } else {
        dist_u64 = (common->dist_num_abs + (uint64_t)abs_row_dist / 2u) / (uint64_t)abs_row_dist;
    }

    if (dist_u64 < 16u) dist_u64 = 16u;
    if (dist_u64 > (uint64_t)rs->floor_uv_dist_max) dist_u64 = (uint64_t)rs->floor_uv_dist_max;
    return (int32_t)dist_u64;
}

#ifdef AB3D_AMIGA
/* At 320x240/640x480 the height-relative projection base is 853 and the
 * floor step denominator is 5*2^15 or 5*2^16. Split off the low bits before
 * multiplying so the exact rounded quotient uses only 32-bit arithmetic. */
static inline int32_t renderer_amiga_floor_step_853(int32_t value,unsigned shift)
{
    uint32_t magnitude=value<0?0u-(uint32_t)value:(uint32_t)value;
    uint32_t mask=(1u<<shift)-1;
    uint32_t scaled=(magnitude>>shift)*853u+(((magnitude&mask)*853u+(5u<<(shift-1)))>>shift);
    int32_t result=(int32_t)(scaled/5);
    return value<0?-result:result;
}

/* The equivalent base at 320x256/640x512 is 800. Cancel the ratio
 * to 5/1024 or 5/2048 and split the product so signed steps stay exact. */
static inline int32_t renderer_amiga_floor_step_800(int32_t value,unsigned shift)
{
    uint32_t magnitude=value<0?0u-(uint32_t)value:(uint32_t)value;
    uint32_t mask=(1u<<shift)-1;
    int32_t result=(int32_t)((magnitude>>shift)*5u+(((magnitude&mask)*5u+(1u<<(shift-1)))>>shift));
    return value<0?-result:result;
}

/* Cancel the binary part of an arbitrary native-width projection ratio.
 * Split the unsigned product at bit 16, retaining the original half-unit
 * rounding before the shift and final division. Both products fit a native
 * longword for the supported base widths. */
static inline int32_t renderer_amiga_floor_step_reduced(int32_t value,unsigned base,
    unsigned shift,unsigned divisor,uint32_t rounding)
{
    uint32_t magnitude=value<0?0u-(uint32_t)value:(uint32_t)value;
    uint32_t high=(magnitude>>16)*base;
    uint32_t low=(magnitude&65535u)*base+rounding;
    uint32_t scaled=shift>=16?(high+(low>>16))>>(shift-16):
        (high<<(16-shift))+(low>>shift);
    uint32_t result=divisor==1?scaled:scaled/divisor;
    return (int32_t)(value<0?0u-result:result);
}

static inline bool renderer_amiga_floor_steps_reduced(int32_t *u,int32_t *v,
    const FloorDrawCommon *common,int32_t d1,int32_t d2)
{
    unsigned denominator=(unsigned)common->width<<FLOOR_STEP_SHIFT;
    unsigned shift=__builtin_ctz(denominator);
    unsigned base=common->base_w;
    /* For a small shift, bound the entire reduced product to 32 bits.
     * Larger shifts already fit for every supported base width. */
    if(shift<16 && base>=(2u<<shift))return false;
    unsigned divisor=denominator>>shift;
    *u=renderer_amiga_floor_step_reduced(d1,base,shift,divisor,denominator/2);
    *v=renderer_amiga_floor_step_reduced(d2,base,shift,divisor,denominator/2);
    return true;
}

/* The diagnostic retains the original wide arithmetic, with no row
 * cache, so camera motion and the native-size shortcuts can be checked
 * against it on the actual m68k build. */
static void renderer_amiga_check_floor_math(const FloorRowMath *actual,const RendererState *rs,
                                           const FloorDrawCommon *common,int row)
{
    unsigned abs_row=row<0?-row:row;
    uint64_t distance;
    if(abs_row<=3)distance=rs->floor_uv_dist_near;
    else {
        if(abs_row<=(unsigned)g_floor_row_abs_recip_limit && g_floor_row_abs_recip_fp[abs_row])
            distance=(common->dist_num_abs*g_floor_row_abs_recip_fp[abs_row]+(1u<<23))>>24;
        else distance=(common->dist_num_abs+abs_row/2)/abs_row;
        if(distance<16)distance=16;
        if(distance>(uint32_t)rs->floor_uv_dist_max)distance=rs->floor_uv_dist_max;
    }
    int32_t d1=(int32_t)((int64_t)distance*common->cos_v);
    int32_t d2=(int32_t)(-((int64_t)distance*common->sin_v));
    renderer_floor_apply_scale_pair(&d1,&d2,common->scaleval);
    int32_t du,dv;
    if(common->width==common->base_w) {
        du=d1>>FLOOR_STEP_SHIFT;dv=d2>>FLOOR_STEP_SHIFT;
    } else {
        int32_t den=common->width<<FLOOR_STEP_SHIFT;
        int64_t u=(int64_t)d1*common->base_w,v=(int64_t)d2*common->base_w;
        du=(int32_t)renderer_divide_i64_i32(u+(u>=0?den/2:-den/2),den);
        dv=(int32_t)renderer_divide_i64_i32(v+(v>=0?den/2:-den/2),den);
    }
    uint32_t u=0u-(uint32_t)d2-(uint32_t)common->center_x*(uint32_t)du+common->cam_u;
    uint32_t v=(uint32_t)d1-(uint32_t)common->center_x*(uint32_t)dv+common->cam_v;
    if(actual->dist!=(int32_t)distance || actual->u_step!=du || actual->v_step!=dv ||
       actual->u_base!=u || actual->v_base!=v || actual->bright_term!=(int16_t)(5+(distance>>8))) {
        fprintf(stderr,"Native floor row math mismatch at row %d\n",row);
        exit(1);
    }
    ++amiga_floor_math_verified;
}
#endif

static inline void renderer_floor_prepare_row_math(FloorRowMath *row_math,
                                                   const RendererState *rs,
                                                   const FloorDrawCommon *common,
                                                   int row_dist)
{
#ifdef AB3D_AMIGA
    int cache_row=row_dist<0?-row_dist:row_dist;
    AmigaFloorRows *cache=common->cache;
    AmigaFloorRow *entry=cache && (unsigned)cache_row<amiga_floor_row_capacity
        ? &cache->rows[cache_row] : NULL;
    if(entry && entry->math_stamp==cache->math_stamp) {
        *row_math=entry->math;
        row_math->u_base+=common->cam_u;
        row_math->v_base+=common->cam_v;
        if(amiga_verify_floor_math)renderer_amiga_check_floor_math(row_math,rs,common,row_dist);
        return;
    }
#endif
#ifdef AB3D_AMIGA
    int32_t dist;
    if(entry && entry->distance_stamp==cache->distance_stamp)dist=entry->math.dist;
    else dist=renderer_floor_compute_dist(rs,common,row_dist);
#else
    int32_t dist = renderer_floor_compute_dist(rs, common, row_dist);
#endif
    int32_t d1 = (int32_t)((int64_t)dist * (int64_t)common->cos_v);
    int32_t d2 = (int32_t)(-((int64_t)dist * (int64_t)common->sin_v));
    int32_t u_step;
    int32_t v_step;

    renderer_floor_apply_scale_pair(&d1, &d2, common->scaleval);

    if (common->width == common->base_w) {
        u_step = (int32_t)(d1 >> FLOOR_STEP_SHIFT);
        v_step = (int32_t)(d2 >> FLOOR_STEP_SHIFT);
#if (defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)) || defined(AB3D_AMIGA)
    } else if(!(common->base_w&1) && common->width==common->base_w/2) {
        /* Cancel base_w == 2*width in the original rounded quotient.
         * Keep signed half ties and extreme int32 deltas exact. */
        u_step=renderer_round_shift_away_i32(d1,FLOOR_STEP_SHIFT-1);
        v_step=renderer_round_shift_away_i32(d2,FLOOR_STEP_SHIFT-1);
#endif
#ifdef AB3D_AMIGA
    } else if(common->base_w==853 && common->width==320) {
        u_step=renderer_amiga_floor_step_853(d1,15);
        v_step=renderer_amiga_floor_step_853(d2,15);
    } else if(common->base_w==853 && common->width==640) {
        u_step=renderer_amiga_floor_step_853(d1,16);
        v_step=renderer_amiga_floor_step_853(d2,16);
    } else if(common->base_w==800 && common->width==320) {
        u_step=renderer_amiga_floor_step_800(d1,10);
        v_step=renderer_amiga_floor_step_800(d2,10);
    } else if(common->base_w==800 && common->width==640) {
        u_step=renderer_amiga_floor_step_800(d1,11);
        v_step=renderer_amiga_floor_step_800(d2,11);
#endif
    } else {
#ifdef AB3D_AMIGA
        if(!renderer_amiga_floor_steps_reduced(&u_step,&v_step,common,d1,d2))
#endif
        {
            int64_t den = ((int64_t)common->width << FLOOR_STEP_SHIFT);
            int64_t num_u = (int64_t)d1 * (int64_t)common->base_w;
            int64_t num_v = (int64_t)d2 * (int64_t)common->base_w;
            u_step = (int32_t)renderer_divide_i64_i32(num_u >= 0 ? num_u + den / 2 : num_u - den / 2, (int32_t)den);
            v_step = (int32_t)renderer_divide_i64_i32(num_v >= 0 ? num_v + den / 2 : num_v - den / 2, (int32_t)den);
        }
    }

    {
#ifdef AB3D_AMIGA
        row_math->u_base=0u-(uint32_t)d2-(uint32_t)common->center_x*(uint32_t)u_step;
        row_math->v_base=(uint32_t)d1-(uint32_t)common->center_x*(uint32_t)v_step;
        row_math->dist=dist;row_math->u_step=u_step;row_math->v_step=v_step;
#else
        int64_t start_u64 = -(int64_t)d2 - (int64_t)common->center_x * (int64_t)u_step;
        int64_t start_v64 = (int64_t)d1 - (int64_t)common->center_x * (int64_t)v_step;
        start_u64 += (int64_t)rs->xoff * (int64_t)common->cam_scale;
        start_v64 += (int64_t)rs->zoff * (int64_t)common->cam_scale;

        row_math->dist = dist;
        row_math->u_step = u_step;
        row_math->v_step = v_step;
        row_math->u_base = (uint32_t)(int32_t)start_u64;
        row_math->v_base = (uint32_t)(int32_t)start_v64;
#endif
        row_math->bright_term = (int16_t)(5 + (dist >> 8));
    }
#ifdef AB3D_AMIGA
    if(entry) {
        entry->math=*row_math;
        entry->math_stamp=cache->math_stamp;
        entry->distance_stamp=cache->distance_stamp;
    }
    row_math->u_base+=common->cam_u;
    row_math->v_base+=common->cam_v;
    if(amiga_verify_floor_math)renderer_amiga_check_floor_math(row_math,rs,common,row_dist);
#endif
}

static RendererZoneSectionClip renderer_make_zone_section_clip_invalid(void)
{
    RendererZoneSectionClip clip;
    clip.top_clip = 0;
    clip.bot_clip = -1;
    clip.wall_top_clip = -1;
    clip.wall_bot_clip = -1;
    clip.valid = 0;
    return clip;
}

static RendererZoneSectionClip renderer_make_zone_section_clip_full(int height)
{
    RendererZoneSectionClip clip = renderer_make_zone_section_clip_invalid();
    if (height <= 0) return clip;
    clip.bot_clip = (int16_t)(height - 1);
    clip.valid = 1;
    return clip;
}

static void renderer_apply_zone_section_clip(RenderSliceContext *ctx,
                                             const RendererZoneSectionClip *clip)
{
    if (!ctx || !clip) return;
    ctx->top_clip = clip->top_clip;
    ctx->bot_clip = clip->bot_clip;
    ctx->wall_top_clip = clip->wall_top_clip;
    ctx->wall_bot_clip = clip->wall_bot_clip;
}

static void renderer_build_zone_section_clips(GameState *state, int16_t zone_id,
                                              RendererZoneSectionClip *out_lower,
                                              RendererZoneSectionClip *out_upper,
                                              uint8_t *out_draw_upper_first)
{
    RendererZoneSectionClip invalid = renderer_make_zone_section_clip_invalid();
    RendererZoneSectionClip full = renderer_make_zone_section_clip_full(g_renderer.height);
    int h = g_renderer.height;

    if (out_lower) *out_lower = invalid;
    if (out_upper) *out_upper = invalid;
    if (out_draw_upper_first) *out_draw_upper_first = 0;

    if (!out_lower || !out_upper || h <= 0) return;
    if (!state || !level_zone_has_upper_layer(&state->level, zone_id)) {
        *out_lower = full;
        return;
    }

    if (!state->level.zone_adds || !state->level.data) {
        *out_lower = full;
        return;
    }

    {
        int zone_slots = level_zone_slot_count(&state->level);
        if (zone_id < 0 || zone_id >= zone_slots) {
            *out_lower = full;
            return;
        }
        if (state->level.num_zone_graph_entries > 0 && zone_id >= state->level.num_zone_graph_entries) {
            *out_lower = full;
            return;
        }
    }

    {
        PlayerState *plr = (state->mode == MODE_SLAVE) ? &state->plr2 : &state->plr1;
        int32_t zone_off = rd32(state->level.zone_adds + zone_id * 4);
        const uint8_t *zd;
        int32_t split_height;

        if (zone_off < 0) {
            *out_lower = full;
            return;
        }
        if (state->level.data_byte_count > 0 && ((size_t)zone_off + 10u > state->level.data_byte_count)) {
            *out_lower = full;
            return;
        }

        zd = state->level.data + zone_off;
        split_height = rd32(zd + ZONE_OFF_ROOF);
        if (out_draw_upper_first) *out_draw_upper_first = (plr->yoff >= split_height) ? 1u : 0u;

        /* A single flat split line in screen space is not perspective-correct
         * for two-level rooms viewed through angled/distant portals and can
         * drop valid upper geometry. Keep both passes full-room and let the
         * existing in-zone clipping paths handle final visibility. */
        *out_upper = full;
        *out_lower = full;
    }
}

/* 16.16 fixed-point screen X to pixel column: floor for left span bound, ceil for right.
 * Polygon DDA used truncation for both; trunc underestimates the right edge by up to 1px. */
static inline int renderer_fp16_x_floor_px(int64_t x_fp)
{
    return (int)(x_fp >> 16);
}

static inline int renderer_fp16_x_ceil_px(int64_t x_fp)
{
    if (x_fp <= 0)
        return (int)(x_fp >> 16);
    return (int)((x_fp + 65535LL) >> 16);
}

static inline int renderer_fp16_y_floor_px(int64_t y_fp)
{
    return (int)(y_fp >> 16);
}

static inline int renderer_fp16_y_ceil_px(int64_t y_fp)
{
    if (y_fp <= 0)
        return (int)(y_fp >> 16);
    return (int)((y_fp + 65535LL) >> 16);
}

/* Floor/ceiling edge tables are int16_t; clamp projected X before storing so
 * near-plane projection spikes cannot wrap and corrupt span bounds. */
static inline int16_t renderer_clamp_edge_x_i16(int64_t x)
{
    if (x < INT16_MIN) return INT16_MIN;
    if (x > INT16_MAX) return INT16_MAX;
    return (int16_t)x;
}

static inline int16_t renderer_clamp_edge_y_i16(int y)
{
    if (y < INT16_MIN) return INT16_MIN;
    if (y > INT16_MAX) return INT16_MAX;
    return (int16_t)y;
}

static inline void renderer_floor_column_bounds_add_run(int16_t *col_top_tab,
                                                        int16_t *col_bot_tab,
                                                        int x,
                                                        int top_y,
                                                        int bot_y,
                                                        int *x_min_io,
                                                        int *x_max_io)
{
    if (!col_top_tab || !col_bot_tab || x < 0) return;
    if (top_y > bot_y) return;

    if (top_y < col_top_tab[x]) col_top_tab[x] = renderer_clamp_edge_y_i16(top_y);
    if (bot_y > col_bot_tab[x]) col_bot_tab[x] = renderer_clamp_edge_y_i16(bot_y);
    if (x_min_io && x < *x_min_io) *x_min_io = x;
    if (x_max_io && x > *x_max_io) *x_max_io = x;
}

static inline int renderer_floor_col_bounds_find_next(int *next_idx, int idx)
{
    while (next_idx[idx] != idx) {
        next_idx[idx] = next_idx[next_idx[idx]];
        idx = next_idx[idx];
    }
    return idx;
}

static void renderer_floor_column_bounds_add_edge(int16_t *col_top_tab,
                                                  int16_t *col_bot_tab,
                                                  int x_min_clamp,
                                                  int x_max_clamp,
                                                  int y_min_clamp,
                                                  int y_max_clamp,
                                                  int sx1,
                                                  int sy1_raw,
                                                  int sx2,
                                                  int sy2_raw,
                                                  int *x_min_io,
                                                  int *x_max_io)
{
    if (!col_top_tab || !col_bot_tab) return;

    if (sx1 == sx2) {
        int x = sx1;
        int top_y = sy1_raw;
        int bot_y = sy2_raw;
        if (x < x_min_clamp || x > x_max_clamp) return;
        if (top_y > bot_y) {
            int t = top_y;
            top_y = bot_y;
            bot_y = t;
        }
        if (top_y < y_min_clamp) top_y = y_min_clamp;
        if (bot_y > y_max_clamp) bot_y = y_max_clamp;
        renderer_floor_column_bounds_add_run(col_top_tab, col_bot_tab, x,
                                             top_y, bot_y,
                                             x_min_io, x_max_io);
        return;
    }

    {
        int col_start = (sx1 < sx2) ? sx1 : sx2;
        int col_end = (sx1 > sx2) ? sx1 : sx2;
        int64_t y_fp;
        int64_t dy_fp;

        if (col_start < x_min_clamp) col_start = x_min_clamp;
        if (col_end > x_max_clamp) col_end = x_max_clamp;
        if (col_start > col_end) return;

        if (sx1 < sx2) {
            y_fp = (int64_t)sy1_raw << 16;
            dy_fp = ((int64_t)(sy2_raw - sy1_raw) << 16) / (int64_t)(sx2 - sx1);
            y_fp += dy_fp * (int64_t)(col_start - sx1);
        } else {
            y_fp = (int64_t)sy2_raw << 16;
            dy_fp = ((int64_t)(sy1_raw - sy2_raw) << 16) / (int64_t)(sx1 - sx2);
            y_fp += dy_fp * (int64_t)(col_start - sx2);
        }

        for (int x = col_start; x <= col_end; x++) {
            int top_y = renderer_fp16_y_floor_px(y_fp);
            int bot_y = renderer_fp16_y_ceil_px(y_fp);
            if (top_y < y_min_clamp) top_y = y_min_clamp;
            if (bot_y > y_max_clamp) bot_y = y_max_clamp;
            renderer_floor_column_bounds_add_run(col_top_tab, col_bot_tab, x,
                                                 top_y, bot_y,
                                                 x_min_io, x_max_io);
            y_fp += dy_fp;
        }
    }
}

static void build_argb24_to_amiga12_lut(void)
{
    if (argb24_to_amiga12_lut_ready) return;
    if (!argb24_to_amiga12_lut) {
        size_t lut_size = (size_t)(1u << 24) * sizeof(uint16_t);
        argb24_to_amiga12_lut = (uint16_t*)malloc(lut_size);
    }
    if (!argb24_to_amiga12_lut) {
        argb24_to_amiga12_lut_ready = 0;
        return;
    }

    for (uint32_t r = 0; r < 256u; r++) {
        uint16_t r4 = (uint16_t)((uint16_t)byte_to_nibble_lut[r] << 8);
        for (uint32_t g = 0; g < 256u; g++) {
            uint16_t rg = (uint16_t)(r4 | ((uint16_t)byte_to_nibble_lut[g] << 4));
            uint32_t base = (r << 16) | (g << 8);
            for (uint32_t b = 0; b < 256u; b++) {
                argb24_to_amiga12_lut[base | b] = (uint16_t)(rg | byte_to_nibble_lut[b]);
            }
        }
    }
    argb24_to_amiga12_lut_ready = 1;
}

static void build_amiga12_lut(void)
{
#ifndef AB3D_DOS
    for (int i = 0; i < 4096; i++) {
        uint32_t r4 = ((unsigned)i >> 8) & 0xFu;
        uint32_t g4 = ((unsigned)i >> 4) & 0xFu;
        uint32_t b4 =  (unsigned)i       & 0xFu;
        amiga12_lut[i] = RENDER_RGB_RASTER_PIXEL((r4 * 0x11u << 16) | (g4 * 0x11u << 8) | (b4 * 0x11u));
    }
#endif
    for (int i = 0; i < 256; i++) {
        unsigned n = (unsigned)(i + 8) / 17u;
        if (n > 15u) n = 15u;
        byte_to_nibble_lut[i] = (uint8_t)n;
    }
#ifndef AB3D_DOS
    for (unsigned i = 0; i <= DIV255_LUT_MAX; i++) {
        div255_lut[i] = (uint16_t)(i / 255u);
    }
#endif
    amiga12_blend_nibble_lut_ready = 0;
#ifndef AB3D_DOS
    for (unsigned alpha = 0; alpha < 256u; alpha++) {
        unsigned inv = 255u - alpha;
        uint8_t *alpha_lut = amiga12_blend_nibble_lut[alpha];
        for (unsigned bg4 = 0; bg4 < 16u; bg4++) {
            unsigned bg8 = bg4 * 0x11u;
            for (unsigned fg4 = 0; fg4 < 16u; fg4++) {
                unsigned fg8 = fg4 * 0x11u;
                unsigned pair = (bg4 << 4) | fg4;
                alpha_lut[pair] = byte_to_nibble_lut[renderer_div255(bg8 * inv + fg8 * alpha)];
            }
        }
    }
    amiga12_blend_nibble_lut_ready = 1;
#ifndef AB3D_AMIGA
    build_argb24_to_amiga12_lut();
#endif
#else
    amiga12_blend_nibble_lut_ready = 1;
#endif
}

static inline uint32_t amiga12_to_argb(uint16_t w)
{
#ifdef AB3D_DOS
    return RENDER_RGB_RASTER_PIXEL((((w>>8)&15)*17u<<16)|(((w>>4)&15)*17u<<8)|((w&15)*17u));
#else
    return amiga12_lut[w & 0xFFFu];
#endif
}

static inline uint16_t argb_to_amiga12(uint32_t c)
{
    if (argb24_to_amiga12_lut_ready) {
        return renderer_pixel_from_c12(argb24_to_amiga12_lut[c & 0x00FFFFFFu]);
    }
    uint32_t r4 = (uint32_t)byte_to_nibble_lut[(c >> 16) & 0xFFu];
    uint32_t g4 = (uint32_t)byte_to_nibble_lut[(c >> 8) & 0xFFu];
    uint32_t b4 = (uint32_t)byte_to_nibble_lut[c & 0xFFu];
    return renderer_pixel_from_c12((uint16_t)((r4 << 8) | (g4 << 4) | b4));
}

uint16_t renderer_argb_to_amiga12(uint32_t argb)
{
    return argb_to_amiga12(argb);
}

static inline uint32_t renderer_pixel_to_argb(uint16_t pixel)
{
    return amiga12_to_argb(renderer_pixel_to_c12(pixel));
}

static inline uint32_t blend_argb(uint32_t bg, uint32_t fg, uint32_t alpha_fg)
{
    if (alpha_fg >= 255u) return fg;
    if (alpha_fg == 0u) return bg;
    uint32_t inv = 255u - alpha_fg;
    uint32_t br = (bg >> 16) & 0xFFu;
    uint32_t bg_g = (bg >> 8) & 0xFFu;
    uint32_t bb = bg & 0xFFu;
    uint32_t fr = (fg >> 16) & 0xFFu;
    uint32_t fg_g = (fg >> 8) & 0xFFu;
    uint32_t fb = fg & 0xFFu;
    uint32_t r = renderer_div255(br * inv + fr * alpha_fg);
    uint32_t g = renderer_div255(bg_g * inv + fg_g * alpha_fg);
    uint32_t b = renderer_div255(bb * inv + fb * alpha_fg);
    return RENDER_RGB_RASTER_PIXEL((r << 16) | (g << 8) | b);
}

static inline uint16_t blend_amiga12(uint16_t bg, uint16_t fg, uint32_t alpha_fg)
{
#if defined(AB3D_NATIVE_RGB565) || defined(AB3D_DOS_INDEXED)
    if(alpha_fg>=255u)return fg;
    if(!alpha_fg)return bg;
    bg=renderer_pixel_to_c12(bg);fg=renderer_pixel_to_c12(fg);
#endif
    if (alpha_fg >= 255u) return (uint16_t)(fg & 0x0FFFu);
    if (alpha_fg == 0u) return (uint16_t)(bg & 0x0FFFu);
    if (amiga12_blend_nibble_lut_ready) {
        const uint8_t *blend_lut = renderer_blend_lut(alpha_fg & 0xFFu);
        uint16_t r4 = blend_lut[((((uint32_t)bg >> 8) & 0xFu) << 4) | (((uint32_t)fg >> 8) & 0xFu)];
        uint16_t g4 = blend_lut[((((uint32_t)bg >> 4) & 0xFu) << 4) | (((uint32_t)fg >> 4) & 0xFu)];
        uint16_t b4 = blend_lut[(((uint32_t)bg & 0xFu) << 4) | ((uint32_t)fg & 0xFu)];
        return renderer_pixel_from_c12((uint16_t)((r4 << 8) | (g4 << 4) | b4));
    }
    uint32_t inv = 255u - alpha_fg;

    uint32_t br = (((uint32_t)bg >> 8) & 0xFu) * 0x11u;
    uint32_t bg_g = (((uint32_t)bg >> 4) & 0xFu) * 0x11u;
    uint32_t bb = ((uint32_t)bg & 0xFu) * 0x11u;

    uint32_t fr = (((uint32_t)fg >> 8) & 0xFu) * 0x11u;
    uint32_t fg_g = (((uint32_t)fg >> 4) & 0xFu) * 0x11u;
    uint32_t fb = ((uint32_t)fg & 0xFu) * 0x11u;

    uint32_t r = renderer_div255(br * inv + fr * alpha_fg);
    uint32_t g = renderer_div255(bg_g * inv + fg_g * alpha_fg);
    uint32_t b = renderer_div255(bb * inv + fb * alpha_fg);

    uint16_t r4 = (uint16_t)byte_to_nibble_lut[r];
    uint16_t g4 = (uint16_t)byte_to_nibble_lut[g];
    uint16_t b4 = (uint16_t)byte_to_nibble_lut[b];
    return renderer_pixel_from_c12((uint16_t)((r4 << 8) | (g4 << 4) | b4));
}

static void floor_span_prepare_pal_cache(RenderSliceContext *ctx,
                                         const uint8_t *pal_lut_src, int level,
                                         const RendererPixel **cw_out)
{
    if (!pal_lut_src || level < 0 || level >= FLOOR_PAL_LEVEL_COUNT) {
        *cw_out = NULL;
        return;
    }

    if (ctx->floor_pal_cache_src != pal_lut_src) {
        ctx->floor_pal_cache_src = pal_lut_src;
        ctx->floor_pal_cache_all_levels_ready = 0u;
        memset(ctx->floor_pal_cache_valid, 0, sizeof(ctx->floor_pal_cache_valid));
        memset(ctx->floor_pal_cw_levels, 0, sizeof(ctx->floor_pal_cw_levels));
        memset(ctx->floor_pal_rgb_levels, 0, sizeof(ctx->floor_pal_rgb_levels));
    }

    if (!ctx->floor_pal_cache_valid[level]) {
        const uint8_t *lut = pal_lut_src + level * 512;
#if (defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)) || defined(AB3D_AMIGA)
        ctx->floor_pal_cw_levels[level] = (const RendererPixel *)(const void *)lut;
#else
        for (int ti = 0; ti < 256; ti++) {
            uint16_t cw = (uint16_t)((lut[ti * 2] << 8) | lut[ti * 2 + 1]);
            ctx->floor_span_cw_cache[level][ti] = renderer_pixel_from_c12(cw);
            if(g_renderer_rgb_raster_expand)ctx->floor_span_rgb_cache[level][ti] = amiga12_to_argb(cw);
        }
        ctx->floor_pal_cw_levels[level] = ctx->floor_span_cw_cache[level];
#endif
        ctx->floor_pal_cache_valid[level] = 1;
        ctx->floor_pal_rgb_levels[level] = g_renderer_rgb_raster_expand?ctx->floor_span_rgb_cache[level]:NULL;
    }

    *cw_out = ctx->floor_pal_cw_levels[level];
}

static void floor_span_prepare_pal_cache_all_levels(RenderSliceContext *ctx,
                                                    const uint8_t *pal_lut_src)
{
    if (!ctx || !pal_lut_src) return;
    if (ctx->floor_pal_cache_src != pal_lut_src) {
        ctx->floor_pal_cache_src = pal_lut_src;
        ctx->floor_pal_cache_all_levels_ready = 0u;
        memset(ctx->floor_pal_cache_valid, 0, sizeof(ctx->floor_pal_cache_valid));
        memset(ctx->floor_pal_cw_levels, 0, sizeof(ctx->floor_pal_cw_levels));
        memset(ctx->floor_pal_rgb_levels, 0, sizeof(ctx->floor_pal_rgb_levels));
    }
    if (ctx->floor_pal_cache_all_levels_ready) return;

    for (int level = 0; level < FLOOR_PAL_LEVEL_COUNT; level++) {
        const RendererPixel *cw_level = NULL;
        floor_span_prepare_pal_cache(ctx, pal_lut_src, level, &cw_level);
    }
    ctx->floor_pal_cache_all_levels_ready = 1u;
}

static void renderer_configure_water_assets(const uint8_t *water_file,size_t water_file_size,
                               const uint8_t *water_brighten,size_t water_brighten_size
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
                               ,const WaterSourceView *source
#endif
                               )
{
#ifdef AB3D_AMIGA
    ab3d_aligned_free(amiga_water_single_lookup);
    amiga_water_single_lookup=NULL;
#endif
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    g_water_source=*source;
#endif
    g_water_file = water_file;
    g_water_file_size = water_file_size;
    g_water_file_level_max = 0;
    g_water_level_phase_lut_ready = 0;
#ifdef AB3D_DOS
    g_water_level_phase_lut = NULL;
#endif
    g_water_brighten_cw_lut_ready = 0;
    if (water_file && water_file_size > 0) {
        uint8_t level_max = 0;
        for (size_t i = 0; i < water_file_size; i++) {
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
            uint8_t value=source->prepared?water_view_byte(source,i):water_file[i];
            if(value>level_max)level_max=value;
#else
            if (water_file[i] > level_max) level_max = water_file[i];
#endif
        }
        g_water_file_level_max = level_max;
        renderer_build_water_level_phase_lut(water_file, water_file_size);
    }
    g_water_brighten = water_brighten;
    g_water_brighten_size = water_brighten_size;
    if (g_water_file_level_max <= 9u) {
        renderer_build_water_brighten_cw_lut(water_brighten, water_brighten_size);
    }
    g_water_anim_cursor = 0;
    g_water_src_phase = 0;
    g_water_src_off = 0;
    g_water_vblank_remainder = 0;
    g_water_ms_remainder = 0;
    /* First DrawDisplay on Amiga immediately sets watertouse/wtan/wateroff. */
    renderer_advance_water_anim();
    g_water_wtan_draw = g_water_wtan;
}

void renderer_set_water_assets(const uint8_t *water_file,size_t water_file_size,
                               const uint8_t *water_brighten,size_t water_brighten_size)
{
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    WaterSourceView source={water_file,water_file_size,0,0};
    renderer_configure_water_assets(water_file,water_file_size,water_brighten,water_brighten_size,&source);
#else
    renderer_configure_water_assets(water_file,water_file_size,water_brighten,water_brighten_size);
#endif
}
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
void renderer_set_prepared_water_assets(const WaterSourceView *source,
                                       const uint8_t *brighten,size_t brighten_bytes)
{
    renderer_configure_water_assets(source->data,source->bytes,brighten,brighten_bytes,source);
}
#endif

/* Sprite brightness -> palette level mapping (from ObjDraw3.ChipRam.s objscalecols).
 * Raw brightness d6 (0..61+) maps to palette byte offset (64*level).
 * dcb.w 2,64*0 / dcb.w 4,64*1 / ... / dcb.w 20,64*14
 * Index clamped to 0..61; returns byte offset into .pal data. */
static const uint16_t obj_scale_cols[] = {
    64*0,  64*0,                                                   /* d6=0..1 */
    64*1,  64*1,  64*1,  64*1,                                     /* d6=2..5 */
    64*2,  64*2,  64*2,  64*2,                                     /* d6=6..9 */
    64*3,  64*3,  64*3,  64*3,                                     /* d6=10..13 */
    64*4,  64*4,  64*4,  64*4,                                     /* d6=14..17 */
    64*5,  64*5,  64*5,  64*5,                                     /* d6=18..21 */
    64*6,  64*6,  64*6,  64*6,                                     /* d6=22..25 */
    64*7,  64*7,  64*7,  64*7,                                     /* d6=26..29 */
    64*8,  64*8,  64*8,  64*8,                                     /* d6=30..33 */
    64*9,  64*9,  64*9,  64*9,                                     /* d6=34..37 */
    64*10, 64*10, 64*10, 64*10,                                    /* d6=38..41 */
    64*11, 64*11, 64*11, 64*11,                                    /* d6=42..45 */
    64*12, 64*12, 64*12, 64*12,                                    /* d6=46..49 */
    64*13, 64*13, 64*13, 64*13,                                    /* d6=50..53 */
    64*14, 64*14, 64*14, 64*14, 64*14, 64*14, 64*14, 64*14,       /* d6=54..61 */
    64*14, 64*14, 64*14, 64*14, 64*14, 64*14, 64*14, 64*14,
    64*14, 64*14, 64*14, 64*14
};
#define OBJ_SCALE_COLS_SIZE (sizeof(obj_scale_cols) / sizeof(obj_scale_cols[0]))
/* Gun ptr frame offsets (GUNS_FRAMES): 8 guns x 4 frames = 32 entries.
 * Each entry is byte offset into gun_ptr for that (gun, frame) column list. */
#define GUN_COLS 96
#define GUN_STRIDE (GUN_COLS * 4)
#define GUN_LINES 58
#define ROCKET_LAUNCHER_GUN_IDX 2
static const uint32_t gun_ptr_frame_offsets[32] = {
    GUN_STRIDE * 20, GUN_STRIDE * 21, GUN_STRIDE * 22, GUN_STRIDE * 23, /* gun 0 */
    GUN_STRIDE * 4,  GUN_STRIDE * 5,  GUN_STRIDE * 6,  GUN_STRIDE * 7,  /* gun 1 */
    GUN_STRIDE * 16, GUN_STRIDE * 17, GUN_STRIDE * 18, GUN_STRIDE * 19, /* gun 2 */
    GUN_STRIDE * 12, GUN_STRIDE * 13, GUN_STRIDE * 14, GUN_STRIDE * 15, /* gun 3 */
    GUN_STRIDE * 24, GUN_STRIDE * 25, GUN_STRIDE * 26, GUN_STRIDE * 27, /* gun 4 */
    0, 0, 0, 0, 0, 0, 0, 0,                                             /* guns 5,6 */
    GUN_STRIDE * 0,  GUN_STRIDE * 1,  GUN_STRIDE * 2,  GUN_STRIDE * 3,  /* gun 7 */
};

/* -----------------------------------------------------------------------
 * Initialization / Shutdown
 * ----------------------------------------------------------------------- */
static void free_buffers(void)
{
#ifdef AB3D_DOS
    g_dos_buffer_width=g_dos_buffer_height=0;
#endif
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    free(g_dos_wall_columns);
    g_dos_wall_columns = NULL;
    g_sprite_src_row_lut=NULL;g_dos_sky_offsets=NULL;g_dos_gun_columns=NULL;
    g_floor_row_abs_recip_fp=NULL;g_floor_row_abs_recip_limit=0;
    g_dos_sky_offsets_valid=0;
#elif defined(AB3D_DOS_INDEXED)
    free(g_dos_wall_columns);g_dos_wall_columns=NULL;
#endif
    ab3d_aligned_free(g_pick_graphic_buffer);
    g_pick_graphic_buffer = NULL;
    ab3d_aligned_free(g_pick_graphic_back_buffer);
    g_pick_graphic_back_buffer = NULL;
    ab3d_aligned_free(g_renderer.buffer);
    g_renderer.buffer = NULL;
    ab3d_aligned_free(g_renderer.back_buffer);
    g_renderer.back_buffer = NULL;
    ab3d_aligned_free(g_renderer.rgb_buffer);
    g_renderer.rgb_buffer = NULL;
    ab3d_aligned_free(g_renderer.rgb_back_buffer);
    g_renderer.rgb_back_buffer = NULL;
    if(g_renderer.cw_back_buffer!=g_renderer.cw_buffer)
        ab3d_aligned_free(g_renderer.cw_back_buffer);
    ab3d_aligned_free(g_renderer.cw_buffer);
    g_renderer.cw_buffer = NULL;
    g_renderer.cw_back_buffer = NULL;
    ab3d_aligned_free(g_pick_zone_buffer);
    g_pick_zone_buffer = NULL;
    ab3d_aligned_free(g_pick_zone_back_buffer);
    g_pick_zone_back_buffer = NULL;
    ab3d_aligned_free(g_pick_player_buffer);
    g_pick_player_buffer = NULL;
    ab3d_aligned_free(g_pick_player_back_buffer);
    g_pick_player_back_buffer = NULL;
    ab3d_aligned_free(g_renderer.clip.top);
    g_renderer.clip.top = NULL;
    ab3d_aligned_free(g_renderer.clip.bot);
    g_renderer.clip.bot = NULL;
    ab3d_aligned_free(g_renderer.clip.z);
    g_renderer.clip.z = NULL;
    ab3d_aligned_free(g_renderer.clip.top2);
    g_renderer.clip.top2 = NULL;
    ab3d_aligned_free(g_renderer.clip.bot2);
    g_renderer.clip.bot2 = NULL;
    ab3d_aligned_free(g_renderer.clip.z2);
    g_renderer.clip.z2 = NULL;
}

static int allocate_graphic_pick_buffers(int w, int h)
{
    if (!g_pick_graphic_enabled) return 1;
    g_pick_graphic_buffer = ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, (size_t)w * h, sizeof(uint32_t));
    g_pick_graphic_back_buffer = ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, (size_t)w * h, sizeof(uint32_t));
    if (g_pick_graphic_buffer && g_pick_graphic_back_buffer) {
        memset(g_pick_graphic_buffer, 0xFF, (size_t)w * h * sizeof(uint32_t));
        memset(g_pick_graphic_back_buffer, 0xFF, (size_t)w * h * sizeof(uint32_t));
        return 1;
    }
    ab3d_aligned_free(g_pick_graphic_buffer); g_pick_graphic_buffer = NULL;
    ab3d_aligned_free(g_pick_graphic_back_buffer); g_pick_graphic_back_buffer = NULL;
    return 0;
}

int renderer_set_graphic_picking(int enabled)
{
    if (!!enabled == g_pick_graphic_enabled) return 1;
    if (enabled && (g_renderer.width <= 0 || g_renderer.height <= 0)) return 0;
    g_pick_graphic_enabled = !!enabled;
    if (enabled) {
        if (allocate_graphic_pick_buffers(g_renderer.width, g_renderer.height)) return 1;
        g_pick_graphic_enabled = 0; return 0;
    }
    ab3d_aligned_free(g_pick_graphic_buffer); g_pick_graphic_buffer = NULL;
    ab3d_aligned_free(g_pick_graphic_back_buffer); g_pick_graphic_back_buffer = NULL;
    return 1;
}

static void renderer_reset_view_bounds(int w, int h)
{
    g_renderer.top_clip = 0;
    g_renderer.bot_clip = (int16_t)(h - 1);
    g_renderer.wall_top_clip = -1;
    g_renderer.wall_bot_clip = -1;
    g_renderer.left_clip = 0;
    g_renderer.right_clip = (int16_t)w;
    g_renderer.floor_uv_dist_max = 30000;
    g_renderer.floor_uv_dist_near = 32000;
}

static void renderer_reset_view_projection(void)
{
    g_proj_base_width = renderer_proj_effective_base_width_from_dims(g_renderer.width, g_renderer.height);
    g_renderer.view_center_x = (g_renderer.width * 47) / 96;
}

static void allocate_buffers(int w, int h)
{
    g_renderer.width = w;
    g_renderer.height = h;
    g_renderer.present_width = w;
    g_renderer.present_height = h;
#ifdef AB3D_DOS
    g_dos_buffer_width=w;g_dos_buffer_height=h;
#endif
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    _Static_assert(GUN_COLS<=256,"DOS byte gun-column cache fits the original source");
    /* Size all synchronous raster scratch to this viewport. The 96-column
     * original gun source needs only byte indices; sky offsets remain wide. */
    size_t scratch_bytes=(size_t)w*(sizeof(*g_dos_wall_columns)+sizeof(uint32_t)+1u)
        +(size_t)h*(sizeof(int)+sizeof(uint32_t))+sizeof(uint32_t);
    g_dos_wall_columns=malloc(scratch_bytes);
    if(!g_dos_wall_columns)ab3d_out_of_memory("DOS raster scratch",scratch_bytes);
    g_sprite_src_row_lut=(int *)(void *)(g_dos_wall_columns+w);
    g_dos_sky_offsets=(uint32_t *)(void *)(g_sprite_src_row_lut+h);
    g_floor_row_abs_recip_fp=g_dos_sky_offsets+w;
    g_dos_gun_columns=(uint8_t *)(void *)(g_floor_row_abs_recip_fp+h+1);
    g_floor_row_abs_recip_limit=0;g_dos_sky_offsets_valid=0;
#elif defined(AB3D_DOS_INDEXED)
    g_dos_wall_columns=malloc((size_t)w*sizeof(*g_dos_wall_columns));
    if(!g_dos_wall_columns)ab3d_out_of_memory("indexed wall columns",(size_t)w*sizeof(*g_dos_wall_columns));
#endif

    size_t buf_size = (size_t)w * h;
    if (!allocate_graphic_pick_buffers(w, h)) {
        fprintf(stderr, "[RENDERER] Cannot allocate %dx%d editor graphics picking buffers\n", w, h);
        exit(1);
    }
#if !defined(AB3D_DOS) && !defined(AB3D_AMIGA)
    g_renderer.buffer = (uint8_t *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, buf_size, 1);
    g_renderer.back_buffer = (uint8_t *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, buf_size, 1);

    size_t rgb_size = buf_size * sizeof(uint32_t);
    g_renderer.rgb_buffer = (uint32_t *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, 1, rgb_size);
    g_renderer.rgb_back_buffer = (uint32_t *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, 1, rgb_size);
#endif

    size_t cw_size = buf_size * sizeof(RendererPixel);
    g_renderer.cw_buffer = (RendererPixel *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, 1, cw_size);
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    /* DOS renders synchronously. AB3DI's water sampling reads the current
     * canvas, so retaining it directly also preserves RENDER_CLEAR=0 history.
     * The independent SDL display surface receives the completed image. */
    g_renderer.cw_back_buffer = g_renderer.cw_buffer;
#else
    g_renderer.cw_back_buffer = (RendererPixel *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, 1, cw_size);
#endif

#if !defined(AB3D_DOS) && !defined(AB3D_AMIGA)
    g_pick_zone_buffer = (uint16_t *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, 1, cw_size);
    g_pick_zone_back_buffer = (uint16_t *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, 1, cw_size);
    g_pick_player_buffer = (uint8_t *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, 1, buf_size);
    g_pick_player_back_buffer = (uint8_t *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, 1, buf_size);
    if (g_pick_zone_buffer) memset(g_pick_zone_buffer, 0xFF, cw_size);
    if (g_pick_zone_back_buffer) memset(g_pick_zone_back_buffer, 0xFF, cw_size);
#endif

    size_t clip_size = (size_t)w * sizeof(int16_t);
    g_renderer.clip.top = (int16_t *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, 1, clip_size);
    g_renderer.clip.bot = (int16_t *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, 1, clip_size);
    g_renderer.clip.z = (int32_t *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, (size_t)w, sizeof(int32_t));
    g_renderer.clip.top2 = (int16_t *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, 1, clip_size);
    g_renderer.clip.bot2 = (int16_t *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, 1, clip_size);
    g_renderer.clip.z2 = (int32_t *)ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE, (size_t)w, sizeof(int32_t));
    if (!g_renderer.cw_buffer || !g_renderer.cw_back_buffer ||
#if !defined(AB3D_DOS) && !defined(AB3D_AMIGA)
        !g_renderer.buffer || !g_renderer.back_buffer ||
        !g_renderer.rgb_buffer || !g_renderer.rgb_back_buffer ||
        !g_pick_zone_buffer || !g_pick_zone_back_buffer || !g_pick_player_buffer ||
        !g_pick_player_back_buffer ||
#endif
        !g_renderer.clip.top || !g_renderer.clip.bot ||
        !g_renderer.clip.z || !g_renderer.clip.top2 || !g_renderer.clip.bot2 || !g_renderer.clip.z2) {
#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
        ab3d_out_of_memory("world framebuffer and clip tables",
            !g_renderer.cw_buffer?cw_size:(size_t)w*sizeof(int32_t));
#else
        fprintf(stderr,"[RENDERER] Cannot allocate %dx%d framebuffers and clip tables\n",w,h);
        exit(1);
#endif
    }
#ifdef AB3D_AMIGA
    printf("[RTG] World framebuffer: %lu bytes, memory attributes $%lx\n",
           (unsigned long)cw_size, (unsigned long)TypeOfMem(g_renderer.cw_buffer));
#endif

    /* Safe defaults before renderer_draw_display sets projection-based caps. */
    renderer_reset_view_bounds(w, h);

    /* Pre-size main-thread scratch to current render dimensions so normal frame
     * rendering does not need first-use allocations. Worker-thread scratch is
     * still grown lazily on each worker thread. */
    (void)renderer_poly_edge_ensure_h(h);
    (void)renderer_viewer_floor_occlude_get_scratch(w);
#if AB3D_ENABLE_FLOOR_COL_FAST && AB3D_CW_COL_MAJOR
    (void)renderer_poly_col_ensure_w(w);
    (void)renderer_floor_fast_ensure_rows_capacity(h);
    (void)renderer_floor_fast_ensure_cols_capacity(w);
#endif
}

#ifdef AB3D_AMIGA
/* Exact rounded inverse depth. Distant walls use a direct word table;
 * closer walls use one byte per 256 inverse-depth values. From 2^17
 * onward the rounded quotient can decrease by at most one in a bucket.
 * An integer product identifies the exact boundary within the bucket. */
enum { AMIGA_WALL_DEPTH_DIRECT=1<<17, AMIGA_WALL_DEPTH_MAX=1<<24,
       AMIGA_WALL_DEPTH_SHIFT=8,
       AMIGA_WALL_DEPTH_BUCKETS=(AMIGA_WALL_DEPTH_MAX-AMIGA_WALL_DEPTH_DIRECT)/256+1 };
static uint16_t *amiga_wall_depth;
static void renderer_amiga_prepare_wall_depth(void)
{
    if(amiga_wall_depth)return;
    amiga_wall_depth=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,
        AMIGA_WALL_DEPTH_DIRECT*sizeof *amiga_wall_depth+AMIGA_WALL_DEPTH_BUCKETS);
    if(!amiga_wall_depth)return;
    for(unsigned inv=257;inv<AMIGA_WALL_DEPTH_DIRECT;) {
        unsigned z=(16777216u+inv/2)/inv;
        unsigned end=33554432u/(2*z-1);
        if(end>=AMIGA_WALL_DEPTH_DIRECT)end=AMIGA_WALL_DEPTH_DIRECT-1;
        do { amiga_wall_depth[inv++]=(uint16_t)z; } while(inv<=end);
    }
    uint8_t *buckets=(uint8_t *)(amiga_wall_depth+AMIGA_WALL_DEPTH_DIRECT);
    for(unsigned i=0;i<AMIGA_WALL_DEPTH_BUCKETS;++i) {
        unsigned inv=AMIGA_WALL_DEPTH_DIRECT+(i<<AMIGA_WALL_DEPTH_SHIFT);
        buckets[i]=(uint8_t)((16777216u+inv/2)/inv);
    }
}

static inline uint32_t renderer_amiga_wall_z(uint32_t inv)
{
    if(amiga_wall_depth) {
        if(inv>=257 && inv<AMIGA_WALL_DEPTH_DIRECT)return amiga_wall_depth[inv];
        if(inv>=AMIGA_WALL_DEPTH_DIRECT && inv<=AMIGA_WALL_DEPTH_MAX) {
            const uint8_t *buckets=(const uint8_t *)(amiga_wall_depth+AMIGA_WALL_DEPTH_DIRECT);
            unsigned z=buckets[(inv-AMIGA_WALL_DEPTH_DIRECT)>>AMIGA_WALL_DEPTH_SHIFT];
            return z-(z*inv>16777216u+inv/2);
        }
    }
    return (16777216u+inv/2)/inv;
}
#endif

#ifdef AB3D_AMIGA
/* The authored sprite palettes are immutable big-endian 0RGB words.
 * Prepare their native colors before play, while retaining the original
 * palette for callers that need its 12-bit colors. */
static const uint8_t *amiga_sprite_palette_sources[MAX_SPRITE_TYPES];
static unsigned amiga_sprite_palette_bytes[MAX_SPRITE_TYPES];
static uint16_t amiga_sprite_palette_colors[MAX_SPRITE_TYPES][15*32];

static void renderer_amiga_prepare_sprite_palettes(void)
{
    for(unsigned type=0;type<MAX_SPRITE_TYPES;++type) {
        const uint8_t *source=g_renderer.sprite_pal_data[type];
        size_t bytes=g_renderer.sprite_pal_size[type];
        if(bytes>sizeof amiga_sprite_palette_colors[type])bytes=sizeof amiga_sprite_palette_colors[type];
        bytes&=~(size_t)1;
        amiga_sprite_palette_sources[type]=source;
        amiga_sprite_palette_bytes[type]=source?(unsigned)bytes:0;
        if(source)for(unsigned i=0;i<bytes/2;++i)
            amiga_sprite_palette_colors[type][i]=renderer_pixel_from_be(source+i*2);
    }
}

static void renderer_amiga_prepare_explosion_frames(void);

void renderer_amiga_prepare_gameplay(void)
{
    renderer_amiga_prepare_sprite_palettes();
    renderer_amiga_prepare_explosion_frames();
    renderer_amiga_prepare_wall_depth();
    renderer_amiga_prepare_floor_rows(g_renderer.height);
    amiga_raster_prepare_gameplay_caches();
    amiga_prepare_flash_luts();
}
static void renderer_amiga_prepare_water_single_lookup(void)
{
    if(amiga_water_single_lookup || !g_water_level_phase_lut_ready ||
       !g_water_brighten_cw_lut_ready || g_water_file_level_max>9)return;
    size_t bytes=sizeof *amiga_water_single_lookup;
    if(AvailMem(MEMF_FAST)<bytes+512u*1024)return;
    AmigaWaterSingleLookup *lookup=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,bytes);
    if(!lookup)return;
    for(unsigned phase=0;phase<8;++phase) {
        for(unsigned v=0;v<64;++v)for(unsigned u=0;u<320;++u) {
            unsigned level=g_water_level_phase_lut[phase][((v+(u>>8))&63)*64+(u&63)]>>8;
            lookup->phase[phase][v*AMIGA_WATER_PHASE_PITCH+u]=(uint8_t)(level<<AMIGA_WATER_ROW_SHIFT);
        }
        memcpy(lookup->phase[phase]+64*AMIGA_WATER_PHASE_PITCH,lookup->phase[phase],320);
    }
    /* The sampler uses a signed word index into this table. Bias the
     * base by 32768 words, so both halves of the native pixel range fit. */
    for(unsigned row=0;row<WATER_BRIGHTEN_ROW_COUNT;++row)for(unsigned sample=0;sample<256;++sample) {
        unsigned pixel=renderer_pixel_from_c12((uint16_t)sample)&AMIGA_WATER_GB_MASK;
        unsigned key=pixel|(row<<AMIGA_WATER_ROW_SHIFT);
        lookup->colors[key^0x8000]=g_water_brighten_cw_lut[row][sample];
    }
    amiga_water_single_lookup=lookup;
    if(amiga_verify_native_water)renderer_amiga_verify_packed_water(lookup);
    if(amiga_coarse_profile)printf("[RTG] Native single-row water tables: %lu KiB Fast RAM\n",
        (unsigned long)(bytes/1024));
}

void renderer_amiga_prepare_water_blends(const LevelState *level)
{
    printf("[RTG] Water refraction: %s\n",renderer_smooth_water?"smooth":"original");
    bool wet=false;
    for(int zone=0;zone<level_zone_slot_count(level);++zone) {
        ZoneInfo room;
        if(level_get_zone_info(level,(int16_t)zone,&room)==0 && room.water_y<room.floor_y) {
            wet=true;
            break;
        }
    }
    if(!renderer_smooth_water) {
        ab3d_aligned_free(amiga_water_blends);amiga_water_blends=NULL;
        if(wet)renderer_amiga_prepare_water_single_lookup();
        return;
    }
    ab3d_aligned_free(amiga_water_single_lookup);amiga_water_single_lookup=NULL;
    if(amiga_water_blends || !amiga12_blend_nibble_lut_ready)return;
    size_t bytes=256*sizeof *amiga_water_blends;
    if(!wet || AvailMem(MEMF_FAST)<bytes+512u*1024)return;
    amiga_water_blends=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,bytes);
    if(!amiga_water_blends)return;

    /* Expand each rounded nibble directly into its RGB565PC channel.
     * Combining the three lookups eliminates the separate 0RGB conversion
     * for interpolated water pixels. Allocate only after required level
     * assets and the other gameplay caches are ready. */
    uint16_t red[16],green[16],blue[16];
    for(unsigned n=0;n<16;++n) {
        red[n]=renderer_pixel_from_c12(n<<8);
        green[n]=renderer_pixel_from_c12(n<<4);
        blue[n]=renderer_pixel_from_c12(n);
    }
    for(unsigned alpha=0;alpha<256;++alpha) {
        AmigaWaterBlend *native=&amiga_water_blends[alpha];
        const uint8_t *blend=amiga12_blend_nibble_lut[alpha];
        for(unsigned pair=0;pair<256;++pair) {
            unsigned n=blend[pair];
            native->red[pair]=red[n];
            native->green[pair]=green[n];
            native->blue[pair]=blue[n];
        }
    }
    if(amiga_coarse_profile)printf("[RTG] Native water blend tables: %lu KiB Fast RAM\n",
        (unsigned long)(bytes/1024));
}
void renderer_amiga_release_gameplay(void)
{
    amiga_raster_clear_prepared_sprites();
    renderer_amiga_scene_reset();
    renderer_amiga_release_floor_rows();
    amiga_raster_release_gameplay_caches();
    amiga_release_flash_luts();
    ab3d_aligned_free(amiga_water_blends);amiga_water_blends=NULL;
    ab3d_aligned_free(amiga_water_single_lookup);amiga_water_single_lookup=NULL;
    renderer_amiga_release_gun_frames();
    ab3d_aligned_free(amiga_wall_depth);amiga_wall_depth=NULL;
}
#endif

void renderer_init(int width, int height)
{
#ifdef AB3D_AMIGA
    renderer_amiga_prepare_wall_depth();
#endif
    build_amiga12_lut();
    memset(&g_renderer, 0, sizeof(g_renderer));
    automap_stage_release();
    automap_door_lookup_release();
    automap_key_mask_cache_reset();
    allocate_buffers(width, height);
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    if(!g_wall_pair_lookup)g_wall_pair_lookup=malloc(sizeof(*g_wall_pair_lookup));
    if(!g_wall_pair_lookup)ab3d_out_of_memory("native wall-pair workspace",sizeof(*g_wall_pair_lookup));
    dos_raster_prepare_wall_pairs(g_wall_pair_lookup);
#endif
    renderer_reset_view_projection();
    g_automap_mutex = SDL_CreateMutex();
    if (!g_automap_mutex) {
        printf("[RENDERER] Warning: automap mutex unavailable (possible data races with threaded draw)\n");
    }
    renderer_threads_init();
    printf("[RENDERER] Initialized: %dx%d\n", g_renderer.width, g_renderer.height);
}

void renderer_resize(int w, int h)
{
    if (w == g_renderer.width && h == g_renderer.height && g_renderer.cw_buffer) return;
    if (w < 96) w = 96;
    if (h < 80) h = 80;
    if (w > RENDER_INTERNAL_MAX_DIM) w = RENDER_INTERNAL_MAX_DIM;
    if (h > RENDER_INTERNAL_MAX_DIM) h = RENDER_INTERNAL_MAX_DIM;
    free_buffers();
    allocate_buffers(w, h);
    renderer_reset_view_projection();
}

#ifdef AB3D_DOS
__attribute__((cold)) void renderer_dos_set_view_size(int w, int h)
{
    if (w < 96 || h < 80 || w > g_dos_buffer_width || h > g_dos_buffer_height ||
        !g_renderer.cw_buffer) {
        ab3d_fatal("DOS view %dx%d exceeds its reserved %dx%d canvas",
                   w,h,g_dos_buffer_width,g_dos_buffer_height);
    }
    if (w == g_renderer.width && h == g_renderer.height) return;
    /* Compact rows reuse the full-size reservation. Keep every clip/scratch
     * allocation and the largest weapon cache alive while changing the view. */
    g_renderer.width=w;g_renderer.height=h;
    g_renderer.present_width=w;g_renderer.present_height=h;
    renderer_reset_view_bounds(w,h);
    renderer_reset_view_projection();
    memset(g_renderer.cw_buffer,0,(size_t)g_dos_buffer_width*g_dos_buffer_height*sizeof(RendererPixel));
#ifdef AB3D_NATIVE_RGB565
    g_floor_row_abs_recip_limit=0;g_dos_sky_offsets_valid=0;
#endif
}
#endif

void renderer_shutdown(void)
{
#ifdef AB3D_AMIGA
    renderer_amiga_release_floor_rows();
    ab3d_aligned_free(amiga_wall_depth);amiga_wall_depth=NULL;
#endif
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    g_water_brighten_cw_lut_ready=0;
    dos_raster_release_water();
    dos_water_lookup_free(g_water_native_lookup);g_water_native_lookup=NULL;
    dos_raster_release_wall_pairs();
    free(g_wall_pair_lookup);g_wall_pair_lookup=NULL;
#endif
#ifdef AB3D_DOS_INDEXED
    for(unsigned slot=0;slot<MAX_WALL_TILES;slot++) {
        free(indexed_wall_palettes[slot]);indexed_wall_palettes[slot]=NULL;
    }
#endif
    free(g_renderer_f2_pick_snapshot);g_renderer_f2_pick_snapshot=NULL;
    free(g_debug_spill_sprite_rects);g_debug_spill_sprite_rects=NULL;
#if defined(AB3D_DOS) && (defined(AB3D_NATIVE_RGB565) || defined(AB3D_DOS_INDEXED))
    renderer_dos_release_gun_frames();
#elif defined(AB3D_AMIGA)
    renderer_amiga_release_gun_frames();
#endif
    renderer_threads_shutdown();
    renderer_reset_level_sky_cache_internal();
    renderer_floor_fast_release_scratch();
    renderer_zone_trace_floor_stats_release_scratch();
    automap_stage_release();
    automap_door_lookup_release();
    automap_key_mask_cache_reset();
    if (g_automap_mutex) {
        SDL_DestroyMutex(g_automap_mutex);
        g_automap_mutex = NULL;
    }
    free_buffers();
    free(argb24_to_amiga12_lut);
    argb24_to_amiga12_lut = NULL;
    argb24_to_amiga12_lut_ready = 0;
    printf("[RENDERER] Shutdown\n");
}

/* Row templates for fast RGB clear (avoid per-pixel loops). Max width from renderer_resize. */
#define CLEAR_ROW_MAX RENDER_INTERNAL_MAX_DIM
static uint32_t s_clear_sky_row[CLEAR_ROW_MAX];
static RendererPixel s_clear_sky_cw_row[CLEAR_ROW_MAX];
static int s_clear_rows_inited = 0;

static void renderer_f2_pick_snapshot_clear(RendererF2PickSnapshot *snap);

static AB3D_ATTR_UNUSED void init_clear_rows(void)
{
    if (s_clear_rows_inited) return;
    for (int i = 0; i < CLEAR_ROW_MAX; i++) {
        s_clear_sky_row[i] = RENDER_RGB_CLEAR_SKY_PIXEL;
        s_clear_sky_cw_row[i] = renderer_pixel_from_c12(0x0EEEu);
    }
    s_clear_rows_inited = 1;
}

static void renderer_clear_rgb_history_buffer(uint32_t *p, int w, int h)
{
    if (!p || w <= 0 || h <= 0) return;
    init_clear_rows();
    if (w <= CLEAR_ROW_MAX) {
        size_t row_bytes = (size_t)w * sizeof(uint32_t);
        for (int y = 0; y < h; y++)
            memcpy(p + (size_t)y * (size_t)w, s_clear_sky_row, row_bytes);
    } else {
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++)
                p[(size_t)y * (size_t)w + (size_t)x] = RENDER_RGB_CLEAR_SKY_PIXEL;
        }
    }
}

static void renderer_clear_cw_history_buffer(RendererPixel *p, int w, int h)
{
    if (!p || w <= 0 || h <= 0) return;
    init_clear_rows();
    if (w <= CLEAR_ROW_MAX) {
        size_t row_bytes = (size_t)w * sizeof(RendererPixel);
        for (int y = 0; y < h; y++)
            memcpy(p + (size_t)y * (size_t)w, s_clear_sky_cw_row, row_bytes);
    } else {
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++)
                p[(size_t)y * (size_t)w + (size_t)x] = renderer_pixel_from_c12(0x0EEEu);
        }
    }
}

void renderer_clear_frame_history(void)
{
#ifdef AB3D_AMIGA
    amiga_discard_render_history();
#endif
    int w = g_renderer.width;
    int h = g_renderer.height;
    size_t pixel_count;
    size_t buf_size;
    size_t cw_size;

    if (w <= 0 || h <= 0) return;
    pixel_count = (size_t)w * (size_t)h;
    buf_size = pixel_count;
    cw_size = pixel_count * sizeof(RendererPixel);

#ifndef AB3D_DOS
    if (g_renderer.buffer) memset(g_renderer.buffer, 0, buf_size);
    if (g_renderer.back_buffer) memset(g_renderer.back_buffer, 0, buf_size);
#endif
    renderer_clear_rgb_history_buffer(g_renderer.rgb_buffer, w, h);
    renderer_clear_rgb_history_buffer(g_renderer.rgb_back_buffer, w, h);
    renderer_clear_cw_history_buffer(g_renderer.cw_buffer, w, h);
    if(g_renderer.cw_back_buffer!=g_renderer.cw_buffer)
        renderer_clear_cw_history_buffer(g_renderer.cw_back_buffer, w, h);

    if (g_pick_zone_buffer) memset(g_pick_zone_buffer, 0xFF, cw_size);
    if (g_pick_zone_back_buffer) memset(g_pick_zone_back_buffer, 0xFF, cw_size);
    if (g_pick_player_buffer) memset(g_pick_player_buffer, 0, buf_size);
    if (g_pick_player_back_buffer) memset(g_pick_player_back_buffer, 0, buf_size);
    g_pick_capture_armed = 0;
    g_pick_capture_active = 0;
    g_pick_last_frame_valid = 0;
    renderer_f2_pick_snapshot_clear(g_renderer_f2_pick_snapshot);
}

void renderer_clear(uint8_t color)
{
#if RENDER_CLEAR
    int w = g_renderer.width, h = g_renderer.height;
#ifndef AB3D_DOS
    if (g_renderer.buffer) {
        memset(g_renderer.buffer, color, (size_t)w * h);
    }
#endif
    if (g_renderer.rgb_buffer) {
        init_clear_rows();
        uint32_t *p = g_renderer.rgb_buffer;
        size_t row_bytes = (size_t)w * sizeof(uint32_t);
        if (w <= CLEAR_ROW_MAX) {
            for (int y = 0; y < h; y++)
                memcpy(p + (size_t)y * w, s_clear_sky_row, row_bytes);
        } else {
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) p[y * w + x] = RENDER_RGB_CLEAR_SKY_PIXEL;
            }
        }
    }
    if (g_renderer.cw_buffer) {
        init_clear_rows();
        RendererPixel *p = g_renderer.cw_buffer;
        size_t row_bytes = (size_t)w * sizeof(RendererPixel);
        if (w <= CLEAR_ROW_MAX) {
            for (int y = 0; y < h; y++)
                memcpy(p + (size_t)y * w, s_clear_sky_cw_row, row_bytes);
        } else {
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) p[y * w + x] = 0x0EEEu;
            }
        }
    }
#else
    (void)color;
#endif
}

static void renderer_prefill_color_columns(int col_start, int col_end)
{
#if !RENDER_CLEAR && !defined(AB3D_DOS) && !defined(AB3D_AMIGA)
    int w = g_renderer.width;
    int h = g_renderer.height;
    if (w <= 0 || h <= 0) return;

    if (col_start < 0) col_start = 0;
    if (col_end > w) col_end = w;
    if (col_start >= col_end) return;
    if (g_renderer.cw_buffer && g_renderer.cw_back_buffer) {
#if AB3D_CW_COL_MAJOR
        size_t first = (size_t)col_start * (size_t)h;
        size_t count = (size_t)(col_end - col_start) * (size_t)h;
        memcpy(g_renderer.cw_buffer + first, g_renderer.cw_back_buffer + first,
               count * sizeof(RendererPixel));
#else
        if (col_start == 0 && col_end == w) {
            memcpy(g_renderer.cw_buffer, g_renderer.cw_back_buffer,
                   (size_t)w * (size_t)h * sizeof(RendererPixel));
        } else {
            for (int y = 0; y < h; y++) {
                size_t first = (size_t)y * (size_t)w + (size_t)col_start;
                memcpy(g_renderer.cw_buffer + first, g_renderer.cw_back_buffer + first,
                       (size_t)(col_end - col_start) * sizeof(RendererPixel));
            }
        }
#endif
    }
    /* GPU unpack presents cw_buffer directly. Its unused ARGB history is
     * 33 MB at 4K and must not evict the actual raster/texture working set. */
    if (g_renderer_rgb_raster_expand && g_renderer.rgb_buffer && g_renderer.rgb_back_buffer) {
        if (col_start == 0 && col_end == w) {
            memcpy(g_renderer.rgb_buffer, g_renderer.rgb_back_buffer,
                   (size_t)w * (size_t)h * sizeof(uint32_t));
        } else {
            for (int y = 0; y < h; y++) {
                size_t first = (size_t)y * (size_t)w + (size_t)col_start;
                memcpy(g_renderer.rgb_buffer + first, g_renderer.rgb_back_buffer + first,
                       (size_t)(col_end - col_start) * sizeof(uint32_t));
            }
        }
    }
#else
    (void)col_start;
    (void)col_end;
#endif
}

/* Amiga Anims.s putinbackdrop: pan u0 = (ang & 8191) * 432 / 8192 into cylindrical sky map (432 px wrap). */
#define SKY_PAN_WIDTH 432
/* Standard backfile: 76 bytes per column = 38 x 16-bit Amiga color words (column-major). */
#define SKY_AMIGA_BYTES_PER_COL 76

static const uint8_t *s_sky_pixels;
static int s_sky_tex_w = 1;
static int s_sky_tex_h = 1;
static size_t s_sky_data_bytes;
static int s_sky_bytes_per_col = SKY_AMIGA_BYTES_PER_COL;
/* 1 = row-major (stride = tex_w*2 per texel row); 0 = column-major (Amiga fromback, 76 bytes/col). */
static int s_sky_row_major = 0;
/* 0 = Amiga 16-bit BE column-major (no separate palette), 1 = 8-bit row-major + LUT, 2 = procedural */
static int s_sky_mode = 2;
/* Cached sky column count: depends on width + projection (recomputed when width changes). */
static int s_cached_sky_view_cols = 0;
static int s_cached_sky_view_cols_w = -1;
static int s_cached_sky_view_cols_h = -1;
static int s_cached_sky_view_cols_center_x = -1;
static uint32_t s_sky_argb[256];
static RendererPixel s_sky_cw[256];
#ifdef AB3D_AMIGA
static RendererPixel *amiga_sky_rows;
static unsigned amiga_sky_rows_width,amiga_sky_rows_height;
static uint8_t amiga_sky_row_valid[256];
#endif

static void sky_build_lut_default(void)
{
    for (int i = 0; i < 256; i++) {
        int r = (i * 45) / 255;
        int g = (i * 70) / 255;
        int b = 30 + (i * 225) / 255;
        uint32_t px = RENDER_RGB_RASTER_PIXEL(((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b);
        s_sky_argb[i] = px;
        s_sky_cw[i] = argb_to_amiga12(px);
    }
}

static void sky_build_lut_from_rgb768(const uint8_t *rgb_palette_768)
{
    for (int i = 0; i < 256; i++) {
        uint32_t r = rgb_palette_768[i * 3 + 0];
        uint32_t g = rgb_palette_768[i * 3 + 1];
        uint32_t b = rgb_palette_768[i * 3 + 2];
        uint32_t px = RENDER_RGB_RASTER_PIXEL((r << 16) | (g << 8) | b);
        s_sky_argb[i] = px;
        s_sky_cw[i] = argb_to_amiga12(px);
    }
}

static inline uint16_t sky_read_word(const uint8_t *p)
{
#if (defined(AB3D_DOS) || defined(AB3D_AMIGA)) && defined(AB3D_NATIVE_RGB565)
    return *(const uint16_t *)(const void *)p;
#elif defined(AB3D_DOS_INDEXED)
    return renderer_pixel_from_be(p);
#else
    return (uint16_t)((p[0]<<8)|p[1]);
#endif
}

static inline uint16_t sky_fetch_cw_mode0(int tx, int ty)
{
    if (tx < 0) tx = 0;
    if (ty < 0) ty = 0;
    if (tx >= s_sky_tex_w) tx = s_sky_tex_w - 1;
    if (ty >= s_sky_tex_h) ty = s_sky_tex_h - 1;
    size_t off;
    if (s_sky_row_major) {
        off = (size_t)ty * (size_t)s_sky_tex_w * 2u + (size_t)tx * 2u;
    } else {
        off = (size_t)tx * (size_t)s_sky_bytes_per_col + (size_t)ty * 2u;
    }
    if (off + 1u >= s_sky_data_bytes) return renderer_pixel_from_c12(0x0FFFu);
    return sky_read_word(s_sky_pixels+off);
}

/* Unchecked: tx, ty must be in [0,tw-1] x [0,th-1] and off in bounds (bilinear inner loop). */
static inline uint16_t sky_fetch_cw_mode0_uc(int tx, int ty)
{
    size_t off;
    if (s_sky_row_major) {
        off = (size_t)ty * (size_t)s_sky_tex_w * 2u + (size_t)tx * 2u;
    } else {
        off = (size_t)tx * (size_t)s_sky_bytes_per_col + (size_t)ty * 2u;
    }
    return sky_read_word(s_sky_pixels+off);
}

static AB3D_ATTR_UNUSED inline uint32_t sky_fetch_argb_mode0(int tx, int ty)
{
    return renderer_pixel_to_argb(sky_fetch_cw_mode0(tx, ty));
}

static inline uint32_t sky_fetch_argb_mode1(int tx, int ty)
{
    if (tx < 0) tx = 0;
    if (ty < 0) ty = 0;
    if (tx >= s_sky_tex_w) tx = s_sky_tex_w - 1;
    if (ty >= s_sky_tex_h) ty = s_sky_tex_h - 1;
    size_t off = (size_t)ty * (size_t)s_sky_tex_w + (size_t)tx;
    size_t lim = (size_t)s_sky_tex_w * (size_t)s_sky_tex_h;
    if (off >= lim) return s_sky_argb[0];
    return s_sky_argb[s_sky_pixels[off]];
}

static inline uint32_t sky_lerp_chan(uint32_t a, uint32_t b, uint32_t t16)
{
    return (uint32_t)((int32_t)a + ((((int32_t)b - (int32_t)a) * (int32_t)t16 + 32768) >> 16));
}

static inline uint32_t sky_bilinear_argb(uint32_t c00, uint32_t c10, uint32_t c01, uint32_t c11,
                                         uint32_t fx, uint32_t fy)
{
    uint32_t r00 = (c00 >> 16) & 0xFFu, g00 = (c00 >> 8) & 0xFFu, b00 = c00 & 0xFFu;
    uint32_t r10 = (c10 >> 16) & 0xFFu, g10 = (c10 >> 8) & 0xFFu, b10 = c10 & 0xFFu;
    uint32_t r01 = (c01 >> 16) & 0xFFu, g01 = (c01 >> 8) & 0xFFu, b01 = c01 & 0xFFu;
    uint32_t r11 = (c11 >> 16) & 0xFFu, g11 = (c11 >> 8) & 0xFFu, b11 = c11 & 0xFFu;

    uint32_t r0 = sky_lerp_chan(r00, r10, fx);
    uint32_t g0 = sky_lerp_chan(g00, g10, fx);
    uint32_t b0 = sky_lerp_chan(b00, b10, fx);
    uint32_t r1 = sky_lerp_chan(r01, r11, fx);
    uint32_t g1 = sky_lerp_chan(g01, g11, fx);
    uint32_t b1 = sky_lerp_chan(b01, b11, fx);

    uint32_t r = sky_lerp_chan(r0, r1, fy);
    uint32_t g = sky_lerp_chan(g0, g1, fy);
    uint32_t b = sky_lerp_chan(b0, b1, fy);
    return RENDER_RGB_RASTER_PIXEL((r << 16) | (g << 8) | b);
}

void renderer_set_sky_assets(uint8_t *chunky_pixels, int tex_w, int tex_h, size_t data_bytes,
                              const uint8_t *rgb_palette_768)
{
#ifdef AB3D_NATIVE_RGB565
    if(chunky_pixels && tex_w==432 && data_bytes%432u==0 &&
       (data_bytes/432u)%2u==0 && !(data_bytes==32832u && tex_h==76)) {
        /* IO owns this mutable asset for the session. Convert in place once.
         * DOS also prepares host byte order, removing swaps while drawing. */
#ifdef AB3D_DOS
        renderer_pixel_prepare_palette(chunky_pixels,data_bytes);
#else
        for(size_t i=0;i+1<data_bytes;i+=2) {
            uint16_t color=renderer_pixel_from_be(chunky_pixels+i);
            chunky_pixels[i]=(uint8_t)(color>>8);chunky_pixels[i+1]=(uint8_t)color;
        }
#endif
    }
#endif
#ifdef AB3D_AMIGA
    memset(amiga_sky_row_valid,0,sizeof amiga_sky_row_valid);
#endif
    s_sky_pixels = chunky_pixels;
    s_sky_tex_w = tex_w > 0 ? tex_w : 1;
    s_sky_tex_h = tex_h > 0 ? tex_h : 1;
    s_sky_data_bytes = data_bytes;
    s_sky_mode = 2;
    s_sky_bytes_per_col = SKY_AMIGA_BYTES_PER_COL;

    if (!chunky_pixels) {
        s_sky_row_major = 0;
        sky_build_lut_default();
        return;
    }

    /* Amiga backfile (Anims.s): 32832 B = 432 cols x 38 rows x 2 bytes, column-major BE color words. */
    if (data_bytes == 32832u && tex_w == 432 && tex_h == 38) {
        s_sky_mode = 0;
        s_sky_bytes_per_col = 76;
        s_sky_row_major = 0; /* strict Amiga parity for canonical backfile */
        return;
    }

    /* Same byte count can be 432x76 8-bit row-major — only when height says so. */
    if (data_bytes == 32832u && tex_w == 432 && tex_h == 76) {
        s_sky_mode = 1;
        if (rgb_palette_768)
            sky_build_lut_from_rgb768(rgb_palette_768);
        else
            sky_build_lut_default();
        return;
    }

    /* 8-bit indexed row-major */
    if ((size_t)tex_w * (size_t)tex_h == data_bytes) {
        s_sky_mode = 1;
        if (rgb_palette_768)
            sky_build_lut_from_rgb768(rgb_palette_768);
        else
            sky_build_lut_default();
        return;
    }

    /* Non-standard Amiga column-major: width 432, even bytes per column */
    if (tex_w == 432 && data_bytes % 432u == 0u) {
        int bpc = (int)(data_bytes / 432u);
        if (bpc >= 2 && (bpc % 2) == 0) {
            int rows = bpc / 2;
            if (rows >= 1) {
                s_sky_tex_h = rows;
                s_sky_bytes_per_col = bpc;
                s_sky_mode = 0;
                return;
            }
        }
    }

    /* Unknown — procedural only (avoid wrong striping). */
    s_sky_pixels = NULL;
    s_sky_mode = 2;
    s_sky_row_major = 1;
    sky_build_lut_default();
}

static void renderer_draw_sky_pass_rows(int16_t angpos, int16_t row_start, int16_t row_end,
                                        int16_t col_start, int16_t col_end)
{
    uint8_t *buf = renderer_active_buf();
    uint32_t *rgb = renderer_active_rgb();
    RendererPixel *cw = renderer_active_cw();
    if ((RENDER_TAGS_ENABLED && !buf) || !cw || (g_renderer_rgb_raster_expand && !rgb)) return;
    int w = g_renderer.width;
    int h = g_renderer.height;
    if (w < 1 || h < 1) return;
    int y0 = row_start;
    int y1 = row_end;
    if (y0 < 0) y0 = 0;
    if (y1 > h) y1 = h;
    if (y0 >= y1) return;
    int x0 = (int)col_start;
    int x1 = (int)col_end;
    if (x0 < 0) x0 = 0;
    if (x1 > w) x1 = w;
    if (x0 >= x1) return;

#if !RENDER_SKY
    (void)angpos;
#if RENDER_CLEAR
    {
        init_clear_rows();
        size_t row_bytes_rgb = (size_t)(x1 - x0) * sizeof(uint32_t);
        size_t row_bytes_cw = (size_t)(x1 - x0) * sizeof(RendererPixel);
        if (w <= CLEAR_ROW_MAX) {
            for (int y = y0; y < y1; y++) {
                size_t row = (size_t)y * (size_t)w + (size_t)x0;
                RENDER_TAG_FILL(buf + row, 0, (size_t)(x1 - x0));
                if (g_renderer_rgb_raster_expand)
                    memcpy(rgb + row, s_clear_sky_row + (size_t)x0, row_bytes_rgb);
                memcpy(cw + row, s_clear_sky_cw_row + (size_t)x0, row_bytes_cw);
            }
        } else {
            const uint32_t below_px = RENDER_RGB_CLEAR_SKY_PIXEL;
            const uint16_t below_cw = renderer_pixel_from_c12(0x0EEEu);
            for (int y = y0; y < y1; y++) {
                size_t row = (size_t)y * (size_t)w;
                for (int x = x0; x < x1; x++) {
                    size_t p = row + (size_t)x;
                    RENDER_TAG_STORE(buf[p], 0);
                    if (g_renderer_rgb_raster_expand)
                        rgb[p] = below_px;
                    renderer_cw_store_xy(cw, x, y, w, h, below_cw);
                }
            }
        }
    }
#endif
#else

    /* Use sub-column pan precision so sky rotation does not quantize/judder at small turns. */
    const int32_t sky_pan_period_fp = SKY_PAN_WIDTH << 16;
    int32_t u0_fp = (int32_t)(((int64_t)(angpos & 8191) * ((int64_t)SKY_PAN_WIDTH << 16)) / 8192);
    /* Sky + below-band clear: each threaded worker fills only its column strip. */
    int sky_h = h;
    /* Match sky horizontal span to the renderer's actual projection FOV (cached: same for all strips). */
    int sky_view_cols;
    int center_x = g_renderer.view_center_x;
    if (center_x < 0 || center_x >= w)
        center_x = (w * 47) / 96;
    if (w != s_cached_sky_view_cols_w ||
        h != s_cached_sky_view_cols_h ||
        center_x != s_cached_sky_view_cols_center_x) {
        int left_px = center_x;
        int right_px = (w - 1) - center_x;
        sky_view_cols=math_sky_view_columns(left_px,right_px,64*renderer_proj_x_scale_px(),SKY_PAN_WIDTH);
        s_cached_sky_view_cols = sky_view_cols;
        s_cached_sky_view_cols_w = w;
        s_cached_sky_view_cols_h = h;
        s_cached_sky_view_cols_center_x = center_x;
    } else {
        sky_view_cols = s_cached_sky_view_cols;
    }

    if (s_sky_pixels && s_sky_mode == 0) {
        int th = s_sky_tex_h;
        int tw = s_sky_tex_w;
        const int32_t tw_scale_fp = ((int32_t)tw << 16) / SKY_PAN_WIDTH;
#if SKY_BILINEAR_FILTER
        if (th > 1 && tw > 1 && w > 1 && sky_h > 1) {
            const int32_t sx_step_fp = (int32_t)(((int64_t)(sky_view_cols - 1) << 16) / (int64_t)(w - 1));
            const int64_t v_den = (int64_t)(sky_h > 1 ? sky_h - 1 : 1);
            for (int y = y0; y < y1 && y < sky_h; y++) {
                int64_t v_fp = (((int64_t)y * (th - 1)) << 16) / v_den;
                int v0 = (int)(v_fp >> 16);
                int v1 = (v0 < th - 1) ? (v0 + 1) : v0;
                uint32_t fy = (uint32_t)(v_fp & 0xFFFF);
                size_t row = (size_t)y * (size_t)w;
                int32_t sx_fp = 0;
                for (int xi = 0; xi < x0; xi++) sx_fp += sx_step_fp;
                for (int x = x0; x < x1; x++, sx_fp += sx_step_fp) {
                    int32_t pan_fp = u0_fp + sx_fp;
                    if (pan_fp >= sky_pan_period_fp) pan_fp -= sky_pan_period_fp;
                    int32_t tx_fp = (int32_t)(((int64_t)pan_fp * (int64_t)tw_scale_fp) >> 16);
                    int tx0 = (int)(tx_fp >> 16);
                    uint32_t fx = (uint32_t)(tx_fp & 0xFFFF);
                    int tx1 = tx0 + 1;
                    if (tx1 >= tw) tx1 = 0;
                    uint32_t c00 = renderer_pixel_to_argb(sky_fetch_cw_mode0_uc(tx0, v0));
                    uint32_t c10 = renderer_pixel_to_argb(sky_fetch_cw_mode0_uc(tx1, v0));
                    uint32_t c01 = renderer_pixel_to_argb(sky_fetch_cw_mode0_uc(tx0, v1));
                    uint32_t c11 = renderer_pixel_to_argb(sky_fetch_cw_mode0_uc(tx1, v1));
                    uint32_t px = sky_bilinear_argb(c00, c10, c01, c11, fx, fy);
                    size_t p = row + (size_t)x;
                    RENDER_TAG_STORE(buf[p], 0);
                    if (g_renderer_rgb_raster_expand)
                        rgb[p] = px;
                    renderer_cw_store_xy(cw, x, y, w, h, argb_to_amiga12(px));
                }
            }
        } else
#endif
        {
            /* Nearest-neighbour path (or filtering disabled). */
            int bpc = s_sky_bytes_per_col;
            size_t row_stride = (size_t)tw * 2u;
            const int64_t r_den = (int64_t)(sky_h > 1 ? sky_h - 1 : 1);
            const int32_t sx_step_fp = (int32_t)(((int64_t)sky_view_cols << 16) / (int64_t)w);
            for (int y = y0; y < y1 && y < sky_h; y++) {
                int rpix = (int)((int64_t)y * (th - 1) / r_den);
                if (rpix < 0) rpix = 0;
                if (rpix >= th) rpix = th - 1;
                size_t row = (size_t)y * (size_t)w;
                int32_t sx_fp = 0;
                for (int xi = 0; xi < x0; xi++) sx_fp += sx_step_fp;
                for (int x = x0; x < x1; x++) {
                    int32_t pan_fp = u0_fp + sx_fp;
                    if (pan_fp >= sky_pan_period_fp) pan_fp -= sky_pan_period_fp;
                    int c = (int)(pan_fp >> 16);
                    c = (int)(((int64_t)c * (int64_t)tw_scale_fp) >> 16);
                    if (c >= tw) c = tw - 1;
                    size_t off;
                    if (s_sky_row_major) off = (size_t)rpix * row_stride + (size_t)c * 2u;
                    else                 off = (size_t)c * (size_t)bpc + (size_t)rpix * 2u;
                    if (off + 2u > s_sky_data_bytes) continue;
                    uint16_t cw12 = sky_read_word(s_sky_pixels+off);
                    size_t p = row + (size_t)x;
                    RENDER_TAG_STORE(buf[p], 0);
                    if (g_renderer_rgb_raster_expand)
                        rgb[p] = renderer_pixel_to_argb(cw12);
                    renderer_cw_store_xy(cw, x, y, w, h, cw12);
                    sx_fp += sx_step_fp;
                }
            }
        }
    } else if (s_sky_pixels && s_sky_mode == 1) {
        int th = s_sky_tex_h;
        int tw = s_sky_tex_w;
        const int32_t tw_scale_fp = ((int32_t)tw << 16) / SKY_PAN_WIDTH;
#if SKY_BILINEAR_FILTER
        if (th > 1 && tw > 1 && w > 1 && sky_h > 1) {
            const int32_t sx_step_fp = (int32_t)(((int64_t)(sky_view_cols - 1) << 16) / (int64_t)(w - 1));
            const int64_t v_den = (int64_t)(sky_h > 1 ? sky_h - 1 : 1);
            for (int y = y0; y < y1 && y < sky_h; y++) {
                int64_t v_fp = (((int64_t)y * (th - 1)) << 16) / v_den;
                int v0 = (int)(v_fp >> 16);
                int v1 = (v0 < th - 1) ? (v0 + 1) : v0;
                uint32_t fy = (uint32_t)(v_fp & 0xFFFF);
                size_t row = (size_t)y * (size_t)w;
                int32_t sx_fp = 0;
                for (int xi = 0; xi < x0; xi++) sx_fp += sx_step_fp;
                for (int x = x0; x < x1; x++, sx_fp += sx_step_fp) {
                    int32_t pan_fp = u0_fp + sx_fp;
                    if (pan_fp >= sky_pan_period_fp) pan_fp -= sky_pan_period_fp;
                    int32_t tx_fp = (int32_t)(((int64_t)pan_fp * (int64_t)tw_scale_fp) >> 16);
                    int tx0 = (int)(tx_fp >> 16);
                    uint32_t fx = (uint32_t)(tx_fp & 0xFFFF);
                    int tx1 = tx0 + 1;
                    if (tx1 >= tw) tx1 = 0;
                    uint32_t c00 = sky_fetch_argb_mode1(tx0, v0);
                    uint32_t c10 = sky_fetch_argb_mode1(tx1, v0);
                    uint32_t c01 = sky_fetch_argb_mode1(tx0, v1);
                    uint32_t c11 = sky_fetch_argb_mode1(tx1, v1);
                    uint32_t px = sky_bilinear_argb(c00, c10, c01, c11, fx, fy);
                    size_t p = row + (size_t)x;
                    RENDER_TAG_STORE(buf[p], 0);
                    if (g_renderer_rgb_raster_expand)
                        rgb[p] = px;
                    renderer_cw_store_xy(cw, x, y, w, h, argb_to_amiga12(px));
                }
            }
        } else
#endif
        {
            /* Nearest-neighbour path (or filtering disabled). */
            const int64_t v_den = (int64_t)(sky_h > 1 ? sky_h - 1 : 1);
            const int32_t sx_step_fp = (int32_t)(((int64_t)sky_view_cols << 16) / (int64_t)w);
            for (int y = y0; y < y1 && y < sky_h; y++) {
                int v = (int)((int64_t)y * (th - 1) / v_den);
                if (v < 0) v = 0;
                if (v >= th) v = th - 1;
                size_t row = (size_t)y * (size_t)w;
                int32_t sx_fp = 0;
                for (int xi = 0; xi < x0; xi++) sx_fp += sx_step_fp;
                for (int x = x0; x < x1; x++) {
                    int32_t pan_fp = u0_fp + sx_fp;
                    if (pan_fp >= sky_pan_period_fp) pan_fp -= sky_pan_period_fp;
                    int tu = (int)(pan_fp >> 16);
                    tu = (int)(((int64_t)tu * (int64_t)tw_scale_fp) >> 16);
                    if (tu >= tw) tu = tw - 1;
                    size_t toff = (size_t)v * (size_t)tw + (size_t)tu;
                    if (toff >= (size_t)tw * (size_t)th) continue;
                    uint8_t idx = s_sky_pixels[toff];
                    size_t p = row + (size_t)x;
                    RENDER_TAG_STORE(buf[p], 0);
                    if (g_renderer_rgb_raster_expand)
                        rgb[p] = s_sky_argb[idx];
                    renderer_cw_store_xy(cw, x, y, w, h, s_sky_cw[idx]);
                    sx_fp += sx_step_fp;
                }
            }
        }
    } else {
        const int32_t sx_step_fp = (int32_t)(((int64_t)sky_view_cols << 16) / (int64_t)w);
        const int32_t shade_u_scale_fp = ((int32_t)40 << 16) / SKY_PAN_WIDTH;
        for (int y = y0; y < y1 && y < sky_h; y++) {
            int t = (y * 255) / (sky_h > 1 ? sky_h - 1 : 1);
            size_t row = (size_t)y * (size_t)w;
            int32_t sx_fp = 0;
            for (int xi = 0; xi < x0; xi++) sx_fp += sx_step_fp;
            for (int x = x0; x < x1; x++) {
                int32_t pan_fp = u0_fp + sx_fp;
                if (pan_fp >= sky_pan_period_fp) pan_fp -= sky_pan_period_fp;
                int u = (int)(pan_fp >> 16);
                int shade = t + (int)(((int64_t)u * (int64_t)shade_u_scale_fp) >> 16);
                if (shade > 255) shade = 255;
                int r = (shade * 40) / 255;
                int g = (shade * 90) / 255;
                int b = 30 + (shade * 200) / 255;
                uint32_t px = RENDER_RGB_RASTER_PIXEL(((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b);
                size_t p = row + (size_t)x;
                RENDER_TAG_STORE(buf[p], 0);
                if (g_renderer_rgb_raster_expand)
                    rgb[p] = px;
                renderer_cw_store_xy(cw, x, y, w, h, argb_to_amiga12(px));
                sx_fp += sx_step_fp;
            }
        }
    }

#if RENDER_CLEAR
    /* Below sky band: same clear as renderer_clear (empty canvas for world draw). */
    {
        init_clear_rows();
        const uint32_t below_px = RENDER_RGB_CLEAR_SKY_PIXEL;
        const uint16_t below_cw = renderer_pixel_from_c12(0x0EEEu);
        size_t row_bytes_rgb = (size_t)(x1 - x0) * sizeof(uint32_t);
        size_t row_bytes_cw = (size_t)(x1 - x0) * sizeof(RendererPixel);
        if (w <= CLEAR_ROW_MAX) {
            for (int y = sky_h; y < h; y++) {
                size_t row = (size_t)y * (size_t)w + (size_t)x0;
                RENDER_TAG_FILL(buf + row, 0, (size_t)(x1 - x0));
                if (g_renderer_rgb_raster_expand)
                    memcpy(rgb + row, s_clear_sky_row + (size_t)x0, row_bytes_rgb);
                memcpy(cw + row, s_clear_sky_cw_row + (size_t)x0, row_bytes_cw);
            }
        } else {
            for (int y = sky_h; y < h; y++) {
                size_t row = (size_t)y * (size_t)w;
                for (int x = x0; x < x1; x++) {
                    size_t p = row + (size_t)x;
                    RENDER_TAG_STORE(buf[p], 0);
                    if (g_renderer_rgb_raster_expand)
                        rgb[p] = below_px;
                    cw[p] = below_cw;
                }
            }
        }
    }
#endif
#endif
}

void renderer_draw_sky_pass(int16_t angpos)
{
    renderer_draw_sky_pass_rows(angpos, 0, (int16_t)g_renderer.height,
                                0, (int16_t)g_renderer.width);
}

void renderer_swap(void)
{
    uint32_t *tmp_pick_graphic = g_pick_graphic_buffer;
    g_pick_graphic_buffer = g_pick_graphic_back_buffer;
    g_pick_graphic_back_buffer = tmp_pick_graphic;
#ifndef AB3D_DOS
    uint8_t *tmp = g_renderer.buffer;
    g_renderer.buffer = g_renderer.back_buffer;
    g_renderer.back_buffer = tmp;
#endif

    uint32_t *tmp2 = g_renderer.rgb_buffer;
    g_renderer.rgb_buffer = g_renderer.rgb_back_buffer;
    g_renderer.rgb_back_buffer = tmp2;

    RendererPixel *tmp3 = g_renderer.cw_buffer;
    g_renderer.cw_buffer = g_renderer.cw_back_buffer;
    g_renderer.cw_back_buffer = tmp3;

    {
        uint16_t *tmp_pick_zone = g_pick_zone_buffer;
        g_pick_zone_buffer = g_pick_zone_back_buffer;
        g_pick_zone_back_buffer = tmp_pick_zone;
    }
    {
        uint8_t *tmp_pick_player = g_pick_player_buffer;
        g_pick_player_buffer = g_pick_player_back_buffer;
        g_pick_player_back_buffer = tmp_pick_player;
    }
}

const uint8_t *renderer_get_buffer(void)
{
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    return NULL; /* Diagnostic tags are not allocated on native builds. */
#else
    return g_renderer.back_buffer; /* The just-drawn frame */
#endif
}

const uint32_t *renderer_get_rgb_buffer(void)
{
    return g_renderer.rgb_back_buffer; /* The just-drawn RGB frame */
}

const RendererPixel *renderer_get_cw_buffer(void)
{
    return g_renderer.cw_back_buffer; /* The just-drawn 12-bit color-word frame */
}

void renderer_request_center_pick_capture(void)
{
    g_pick_capture_armed = 1;
}

void renderer_get_center_pick(int16_t *out_zone_id, int *out_player_id)
{
    renderer_get_pixel_pick(g_renderer.width / 2, g_renderer.height / 2,
                            out_zone_id, out_player_id);
}

int renderer_get_graphic_pick(int x, int y, int32_t *out_offset, int *out_upper)
{
    if (out_offset) *out_offset = -1;
    if (out_upper) *out_upper = 0;
    if (!g_pick_last_frame_valid || !g_pick_graphic_back_buffer
        || x < 0 || y < 0 || x >= g_renderer.width || y >= g_renderer.height) return 0;
    uint32_t value = g_pick_graphic_back_buffer[(size_t)y * g_renderer.width + x];
    if (value & RENDERER_PICK_OBJECT_TAG) return 0;
    if (out_offset) *out_offset = (int32_t)(value >> 1);
    if (out_upper) *out_upper = value & 1;
    return 1;
}

uint32_t renderer_encode_object_pick(int object_id)
{
    return object_id < 0 || object_id == INT_MAX ? UINT32_MAX : RENDERER_PICK_OBJECT_TAG | (uint32_t)object_id;
}

int renderer_get_object_pick(int x, int y)
{
    if (!g_pick_last_frame_valid || !g_pick_graphic_back_buffer
        || x < 0 || y < 0 || x >= g_renderer.width || y >= g_renderer.height) return -1;
    uint32_t value = g_pick_graphic_back_buffer[(size_t)y * g_renderer.width + x];
    return value != UINT32_MAX && (value & RENDERER_PICK_OBJECT_TAG) ? (int)(value & ~RENDERER_PICK_OBJECT_TAG) : -1;
}

void renderer_get_pixel_pick(int x, int y, int16_t *out_zone_id, int *out_player_id)
{
    int w = g_renderer.width;
    int h = g_renderer.height;
    if (out_zone_id) *out_zone_id = -1;
    if (out_player_id) *out_player_id = 0;
    if (!g_pick_last_frame_valid) return;
    if (w <= 0 || h <= 0 || !g_pick_zone_back_buffer || !g_pick_player_back_buffer) return;
    if (x < 0 || y < 0 || x >= w || y >= h) return;

    {
        size_t idx = (size_t)y * (size_t)w + (size_t)x;
        uint16_t zone = g_pick_zone_back_buffer[idx];
        if (out_zone_id) {
            *out_zone_id = (zone == RENDERER_PICK_ZONE_NONE) ? -1 : (int16_t)zone;
        }
        if (out_player_id) {
            *out_player_id = (int)g_pick_player_back_buffer[idx];
        }
    }
}

static double renderer_percent_u64(uint64_t part, uint64_t whole)
{
    if (whole == 0) return 0.0;
    return ((double)part * 100.0) / (double)whole;
}

static void renderer_f2_pick_snapshot_clear(RendererF2PickSnapshot *snap)
{
    if (!snap) return;
    memset(snap, 0, sizeof(*snap));
}

static const char *renderer_f2_sprite_source_name(uint8_t source_type)
{
    switch (source_type) {
    case RENDERER_F2_SPRITE_SOURCE_OBJECT:
        return "obj";
    case RENDERER_F2_SPRITE_SOURCE_SHOT:
        return "shot";
    case RENDERER_F2_SPRITE_SOURCE_EXPLOSION:
        return "expl";
    default:
        return "unknown";
    }
}

static void renderer_f2_log_zone_list(const int16_t *zones, uint8_t count)
{
    if (!zones || count == 0) {
        printf("none");
        return;
    }
    for (int i = 0; i < (int)count; i++) {
        printf((i == 0) ? "%d" : ",%d", (int)zones[i]);
    }
}

void renderer_log_f2_pick_debug(const GameState *state,
                                int16_t standing_zone,
                                int16_t looking_zone)
{
    const RendererF2PickSnapshot *snap = g_renderer_f2_pick_snapshot;
    if(!snap){printf("[DEBUG][F2] renderer snapshot unavailable\n");return;}
    const PlayerState *view_plr = (state && state->mode == MODE_SLAVE) ? &state->plr2 : (state ? &state->plr1 : NULL);
    int level_1_indexed = state ? ((state->current_level >= 0) ? ((int)state->current_level + 1) : -1) : -1;
    int player_x = view_plr ? (int)(view_plr->xoff >> 16) : 0;
    int player_y = view_plr ? (int)(view_plr->yoff >> 8) : 0;
    int player_z = view_plr ? (int)(view_plr->zoff >> 16) : 0;
    int player_x_raw = view_plr ? (int)view_plr->xoff : 0;
    int player_y_raw = view_plr ? (int)view_plr->yoff : 0;
    int player_z_raw = view_plr ? (int)view_plr->zoff : 0;
    int fps_hud = state ? (int)state->fps_display : 0;
    double frame_ms = snap->valid ? snap->frame_ms : 0.0;
    uint64_t wall_px = 0;
    uint64_t dry_floor_px = 0;
    uint64_t sprite_alpha_drop = 0;
    uint64_t writes = 0;
    uint64_t screen_px = 0;
    double overdraw = 0.0;
    double fps_frame = (frame_ms > 0.0) ? (1000.0 / frame_ms) : 0.0;

            printf("[DEBUG][F2] level=%d standing_zone=%d looking_zone=%d player_xyz=(%d,%d,%d) player_raw=(%d,%d,%d) fps_hud=%d fps_frame=%.1f frame_ms=%.3f\n",
            level_1_indexed,
           (int)standing_zone,
           (int)looking_zone,
            player_x,
            player_y,
            player_z,
                player_x_raw,
                player_y_raw,
                player_z_raw,
           fps_hud,
           fps_frame,
           frame_ms);

    if (!snap || !snap->valid) {
        printf("[DEBUG][F2] renderer snapshot unavailable\n");
        fflush(stdout);
        return;
    }

    wall_px = snap->workload.wall_pixels_core +
              snap->workload.wall_pixels_side_ext +
              snap->workload.wall_pixels_cap_ext;
    dry_floor_px = (snap->workload.floor_pixels >= snap->workload.water_pixels)
        ? (snap->workload.floor_pixels - snap->workload.water_pixels)
        : 0;
    sprite_alpha_drop = (snap->workload.sprite_pixels_tested >= snap->workload.sprite_pixels_drawn)
        ? (snap->workload.sprite_pixels_tested - snap->workload.sprite_pixels_drawn)
        : 0;
    writes = renderer_workload_estimated_writes(&snap->workload);
    screen_px = (uint64_t)(snap->width > 0 ? snap->width : 0) *
                (uint64_t)(snap->height > 0 ? snap->height : 0);
    overdraw = (screen_px > 0) ? ((double)writes / (double)screen_px) : 0.0;

    printf("[DEBUG][F2] frame=%u size=%dx%d zones_drawn=%d (lower_passes=%d upper_passes=%d) prepass_valid=%d prepass_total=%d\n",
           (unsigned)snap->frame_idx,
           snap->width,
           snap->height,
           snap->zones_drawn,
           snap->zones_drawn_lower,
           snap->zones_drawn_upper,
           snap->prepass_valid_zones,
           snap->prepass_total_zones);

    if (snap->zone_draw_order_count > 0) {
        printf("[DEBUG][F2] zones_draw_order[%d]:", snap->zone_draw_order_count);
        for (int i = 0; i < snap->zone_draw_order_count; i++) {
            printf((i == 0) ? " %d" : ",%d", (int)snap->zone_draw_order[i]);
        }
        printf("\n");
    } else {
        printf("[DEBUG][F2] zones_draw_order[0]: none\n");
    }

    printf("[DEBUG][F2] walls segments=%llu columns=%llu pixels(core=%llu side_ext=%llu cap_ext=%llu total=%llu)\n",
           (unsigned long long)snap->workload.wall_segments,
           (unsigned long long)snap->workload.wall_columns,
           (unsigned long long)snap->workload.wall_pixels_core,
           (unsigned long long)snap->workload.wall_pixels_side_ext,
           (unsigned long long)snap->workload.wall_pixels_cap_ext,
           (unsigned long long)wall_px);

    printf("[DEBUG][F2] billboards calls=%llu columns=%llu visible_rows=%llu tested_rows=%llu drawn_px=%llu wall_occluded_rows=%llu spill_occluded_rows=%llu alpha_drop=%llu\n",
           (unsigned long long)snap->workload.sprite_calls,
           (unsigned long long)snap->workload.sprite_columns,
           (unsigned long long)snap->workload.sprite_pixels_visible,
           (unsigned long long)snap->workload.sprite_pixels_tested,
           (unsigned long long)snap->workload.sprite_pixels_drawn,
           (unsigned long long)snap->workload.sprite_pixels_wall_occluded,
           (unsigned long long)snap->workload.sprite_pixels_spill_occluded,
           (unsigned long long)sprite_alpha_drop);

    printf("[DEBUG][F2] spill breakdown tested=%.1f%% of visible spill_occ=%.1f%% of visible wall_occ=%.1f%% of visible alpha_drop=%.1f%% of tested drawn=%.1f%% of tested (%.1f%% of visible)\n",
           renderer_percent_u64(snap->workload.sprite_pixels_tested,
                                snap->workload.sprite_pixels_visible),
           renderer_percent_u64(snap->workload.sprite_pixels_spill_occluded,
                                snap->workload.sprite_pixels_visible),
           renderer_percent_u64(snap->workload.sprite_pixels_wall_occluded,
                                snap->workload.sprite_pixels_visible),
           renderer_percent_u64(sprite_alpha_drop,
                                snap->workload.sprite_pixels_tested),
           renderer_percent_u64(snap->workload.sprite_pixels_drawn,
                                snap->workload.sprite_pixels_tested),
           renderer_percent_u64(snap->workload.sprite_pixels_drawn,
                                snap->workload.sprite_pixels_visible));

    printf("[DEBUG][F2] overdraw writes=%llu screen_px=%llu overdraw=%.2fx write_mix(wall=%.1f%% floor=%.1f%% sprite=%.1f%%) floor(dry=%llu water=%llu)\n",
           (unsigned long long)writes,
           (unsigned long long)screen_px,
           overdraw,
           renderer_percent_u64(wall_px, writes),
           renderer_percent_u64(snap->workload.floor_pixels, writes),
           renderer_percent_u64(snap->workload.sprite_pixels_drawn, writes),
           (unsigned long long)dry_floor_px,
           (unsigned long long)snap->workload.water_pixels);

    if (snap->sprite_spill_count > 0) {
        printf("[DEBUG][F2] sprite_spill_entries=%d%s\n",
               snap->sprite_spill_count,
               snap->sprite_spill_overflow ? " (truncated)" : "");
        for (int i = 0; i < snap->sprite_spill_count; i++) {
            const RendererF2SpriteSpillEntry *entry = &snap->sprite_spill_entries[i];
            printf("[DEBUG][F2] sprite[%s#%d] zone=%d adjacent[%u]={",
                   renderer_f2_sprite_source_name(entry->source_type),
                   (int)entry->source_slot,
                   (int)entry->zone_id,
                   (unsigned)entry->adjacent_count);
            renderer_f2_log_zone_list(entry->adjacent_zones, entry->adjacent_count);
            printf("} spill_zones[%u]={", (unsigned)entry->spill_zone_count);
            renderer_f2_log_zone_list(entry->spill_zones, entry->spill_zone_count);
            printf("} draws=%u spill_draws=%u local_suppressed=%u\n",
                   (unsigned)entry->draw_count,
                   (unsigned)entry->spill_draw_count,
                   (unsigned)entry->local_suppressed_count);
        }
    } else {
        printf("[DEBUG][F2] sprite_spill_entries=0\n");
    }
    fflush(stdout);
}

int renderer_get_width(void)  { return g_renderer.width; }
int renderer_get_height(void) { return g_renderer.height; }
int renderer_get_stride(void) { return g_renderer.width; }
void renderer_set_present_size(int w, int h)
{
    if (w < 1) w = 1;
    if (h < 1) h = 1;
    g_renderer.present_width = w;
    g_renderer.present_height = h;
}

/* -----------------------------------------------------------------------
 * Pixel writing helpers
 * ----------------------------------------------------------------------- */
static AB3D_ATTR_UNUSED inline void put_pixel(uint8_t *buf, int x, int y, uint8_t color)
{
    int w = g_renderer.width, h = g_renderer.height;
    if (x >= 0 && x < w && y >= 0 && y < h) {
        RENDER_TAG_STORE(buf[y * w + x], color);
    }
}

static AB3D_ATTR_UNUSED inline void draw_vline(uint8_t *buf, int x, int y_top, int y_bot,
                               uint8_t color)
{
    int w = g_renderer.width, h = g_renderer.height;
    if (x < 0 || x >= w) return;
    if (y_top < 0) y_top = 0;
    if (y_bot >= h) y_bot = h - 1;
    for (int y = y_top; y <= y_bot; y++) {
        RENDER_TAG_STORE(buf[y * w + x], color);
    }
}

/* -----------------------------------------------------------------------
 * Rotate a single level point
 *
 * Translated from AB3DI.s RotateLevelPts (lines 4087-4166).
 *
 * For each point:
 *   dx = point.x - xoff
 *   dz = point.z - zoff
 *   rotated.x = dx * cos - dz * sin  (scaled, with xwobble added)
 *   rotated.z = dx * sin + dz * cos  (depth)
 *   on_screen.x = rotated.x / rotated.z  (perspective divide)
 * ----------------------------------------------------------------------- */
#ifdef AB3D_AMIGA
typedef struct { uint32_t inverse,remainder; } AmigaWallReciprocal;
static AmigaWallReciprocal amiga_point_reciprocal[MAX_POINTS];
static uint32_t amiga_point_reciprocal_frame[MAX_POINTS];
#endif
static void rotate_one_point(RendererState *r, const uint8_t *pts, int idx)
{
    int16_t sin_v = r->sinval;
    int16_t cos_v = r->cosval;
    int16_t cam_x = r->xoff;
    int16_t cam_z = r->zoff;

    int16_t px = rd16(pts + idx * 4);
    int16_t pz = rd16(pts + idx * 4 + 2);

    int16_t dx = (int16_t)(px - cam_x);
    int16_t dz = (int16_t)(pz - cam_z);

    /* Rotation (from ASM):
     * view_x = dx * cos - dz * sin    (d2 = d0*d6 - d1*d6_swapped)
     * view_z = dx * sin + dz * cos    (d1 = d0*d6_swapped + d1*d6)
     *
     * Amiga used swap (>>16) then <<7 for X, losing 7 fractional bits.
     * We keep full precision: (vx*2) >> 9 == (vx>>16)<<7 but without
     * the intermediate int16 truncation. Z is stored in 24.8 fixed-point
     * instead of integer to eliminate single-step jitter in projection. */
    int32_t vx = (int32_t)dx * cos_v - (int32_t)dz * sin_v;
    vx <<= 1;              /* add.l d2,d2 in ASM */
    int32_t vx_fine = (vx >> 9) + r->xwobble;

    int32_t vz = (int32_t)dx * sin_v + (int32_t)dz * cos_v;
    vz <<= 2;              /* asl.l #2 in ASM */

    r->rotated[idx].x = vx_fine;
    r->rotated[idx].z = vz >> (16 - ROT_Z_FRAC_BITS);

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    r->point_screen_x[idx] = INT32_MIN;
#ifdef AB3D_AMIGA
    amiga_point_reciprocal_frame[idx]=0;
#endif
#else
    /* Legacy 96-column projection. DOS clips in actual pixel coordinates. */
    int16_t vz16 = (int16_t)(vz >> 16);
    if (vz16 > 0) {
        int32_t screen_x = (vx_fine / vz16) + 47;
        r->on_screen[idx].screen_x = (int16_t)screen_x;
        r->on_screen[idx].flags = 0;
    } else {
        r->on_screen[idx].screen_x = (int16_t)(((int16_t)vx_fine > 0) ? 96 : 0);
        r->on_screen[idx].flags = 1;
    }
#endif
    r->rotated_stamp[idx] = r->rotate_stamp;
}

static void renderer_begin_rotate_frame(RendererState *r)
{
    if (!r) return;
    r->rotate_stamp++;
    if (r->rotate_stamp == 0) {
        memset(r->rotated_stamp, 0, sizeof(r->rotated_stamp));
        r->rotate_stamp = 1;
    }
}

static int renderer_ensure_level_point_rotated(GameState *state, int16_t idx)
{
    RendererState *r = &g_renderer;
    if (!state || !state->level.points) return 0;
    if (idx < 0 || idx >= MAX_POINTS) return 0;
    if (r->rotate_stamp != 0 && r->rotated_stamp[idx] == r->rotate_stamp) return 1;
    rotate_one_point(r, state->level.points, idx);
    return 1;
}

/* -----------------------------------------------------------------------
 * RotateLevelPts
 *
 * Translated from AB3DI.s RotateLevelPts (lines 4087-4166).
 *
 * Uses PointsToRotatePtr: a list of 16-bit indices into the Points array,
 * terminated by a negative value. Only the listed points are transformed.
 * This list comes from the current zone data at offset ToZonePts (34).
 * ----------------------------------------------------------------------- */
#define TO_ZONE_PTS_OFFSET 34

#ifdef AB3D_AMIGA
typedef struct {
    const uint8_t *points;
    int32_t room,x,z,cosine,sine,wobble,center,scale,width,base_width;
} AmigaRotationKey;
static AmigaRotationKey amiga_rotation_key;
static bool amiga_rotation_valid,amiga_rotation_reused;

static inline void renderer_amiga_floor_shaded(uint16_t *dst,unsigned count,
    const AmigaFloorShade *shade,uint32_t u,uint32_t v,int32_t du,int32_t dv)
{
    if(amiga_rotation_reused)amiga_raster_floor_span_cached(dst,count,shade,u,v,du,dv,0,0);
    else amiga_raster_floor_shaded(dst,count,shade,u,v,du,dv);
}

static inline void renderer_amiga_floor_gouraud(uint16_t *dst,unsigned count,
    const AmigaFloorShade *shade,uint32_t u,uint32_t v,int32_t du,int32_t dv,int32_t level,int32_t step)
{
    if(amiga_rotation_reused)amiga_raster_floor_span_cached(dst,count,shade,u,v,du,dv,level,step);
    else amiga_raster_floor_shaded_gouraud(dst,count,shade,u,v,du,dv,level,step);
}


static bool amiga_reuse_rotation(const RendererState *r,const GameState *state)
{
    const PlayerState *plr=state->mode==MODE_SLAVE?&state->plr2:&state->plr1;
    AmigaRotationKey key={state->level.points,plr->roompt,r->xoff,r->zoff,
                          r->cosval,r->sinval,r->xwobble,r->view_center_x,
                          renderer_proj_x_scale_px(),r->width,g_proj_base_width};
    bool reused=r->rotate_stamp && amiga_rotation_valid && memcmp(&amiga_rotation_key,&key,sizeof key)==0;
    amiga_rotation_key=key;
    amiga_rotation_valid=true;
    return reused;
}
#endif

void renderer_rotate_level_pts(GameState *state)
{
    RendererState *r = &g_renderer;

    if (!state->level.points) return;
    const uint8_t *pts = state->level.points;
#ifdef AB3D_AMIGA
    amiga_rotation_reused=amiga_reuse_rotation(r,state);
    if(amiga_rotation_reused)return;
#endif
    renderer_begin_rotate_frame(r);

    /* Get the PointsToRotatePtr from the current player's zone data.
     * It's stored as an offset from the room pointer into level data. */
    PlayerState *plr = (state->mode == MODE_SLAVE) ? &state->plr2 : &state->plr1;

    if (plr->roompt > 0 && state->level.data) {
        /* The zone data at roompt+34 (ToZonePts) contains a word offset.
         * Adding that to roompt gives the points-to-rotate list location. */
        const uint8_t *room = state->level.data + plr->roompt;
        int16_t ptr_off = rd16(room + TO_ZONE_PTS_OFFSET);
        const uint8_t *pt_list = room + ptr_off;

        /* Iterate the list of point indices */
        int safety = MAX_POINTS;
        while (safety-- > 0) {
            int16_t idx = rd16(pt_list);
            if (idx < 0) break;
            pt_list += 2;

            if (idx < MAX_POINTS) {
                rotate_one_point(r, pts, idx);
            }
        }
    } else {
        /* Fallback: no room data loaded yet - rotate all points */
        int num_pts = state->level.num_object_points;
        if (num_pts <= 0) return;
        if (num_pts > MAX_POINTS) num_pts = MAX_POINTS;

        for (int i = 0; i < num_pts; i++) {
            rotate_one_point(r, pts, i);
        }
    }
}

/* -----------------------------------------------------------------------
 * RotateObjectPts
 *
 * Translated from AB3DI.s RotateObjectPts (lines 4308-4362).
 *
 * Rotates object (enemy/pickup/bullet) positions from world space
 * to view space for sprite rendering.
 * ----------------------------------------------------------------------- */
/* Use the displayed position for both rotation and the billboard footprint.
 * ObjectMove's current point and its previous tick are interpolated together. */
static void renderer_object_world_position(const GameState *state, int point,
                                            int32_t *x, int32_t *z)
{
    const uint8_t *pts = state->level.object_points + (size_t)point * 8u;
    const uint8_t *prev = state->level.prev_object_points;
    int16_t px = rd16(pts), pz = rd16(pts + 4);
    RendererInterpAlpha alpha = state->obj_interp_alpha;
    if (prev && alpha > 0) {
        int16_t px0 = rd16(prev + (size_t)point * 8u);
        int16_t pz0 = rd16(prev + (size_t)point * 8u + 4);
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
#ifdef AB3D_AMIGA
        if(px!=px0)px=(int16_t)(px0+renderer_interp_fixed_delta_i32(px-px0,alpha));
        if(pz!=pz0)pz=(int16_t)(pz0+renderer_interp_fixed_delta_i32(pz-pz0,alpha));
#else
        px = (int16_t)(px0+renderer_interp_fixed_delta_i32(px-px0,alpha));
        pz = (int16_t)(pz0+renderer_interp_fixed_delta_i32(pz-pz0,alpha));
#endif
#else
        px = (int16_t)(px0 + (int16_t)((float)(px - px0) * alpha));
        pz = (int16_t)(pz0 + (int16_t)((float)(pz - pz0) * alpha));
#endif
    }
    *x = px; *z = pz;
}

static void renderer_rotate_object_pts_impl(GameState *state,const uint8_t *used)
{
    RendererState *r = &g_renderer;

    if (!state->level.object_points || !state->level.object_data) return;

    int16_t sin_v = r->sinval;
    int16_t cos_v = r->cosval;
    int16_t cam_x = r->xoff;
    int16_t cam_z = r->zoff;

    int num_pts = state->level.num_object_points;
    if (num_pts <= 0) return;
    if (num_pts > MAX_OBJ_POINTS) num_pts = MAX_OBJ_POINTS;

    /* Amiga ObjDraw: ObjRotated is indexed by POINT number, not object index.
     * Rotate every point; when drawing, object uses (object_data[0]) as pt num
     * to look up ObjRotated[pt_num]. So keys (and others) scale correctly.
     *
     * When a prev snapshot is available, linearly interpolate between the
     * previous tick's positions and the current tick's positions using alpha
     * (0 = just ticked, 1 = about to tick next).  This produces sub-tick
     * smooth motion at display frame rate without changing the 50 Hz simulation. */
    for (int pt = 0; pt < num_pts; pt++) {
        if(used && !used[pt])continue;
        int32_t px, pz;
        renderer_object_world_position(state, pt, &px, &pz);

        int16_t dx = (int16_t)(px - cam_x);
        int16_t dz = (int16_t)(pz - cam_z);

        /* Same rotation as level points — full-precision X and 24.8 Z */
        int32_t vx = (int32_t)dx * cos_v - (int32_t)dz * sin_v;
        vx <<= 1;

        int32_t vz = (int32_t)dx * sin_v + (int32_t)dz * cos_v;
        vz <<= 2;

        int32_t vx_fine = (vx >> 9) + r->xwobble;

        r->obj_rotated[pt].x = (int16_t)(vx >> 16);
        r->obj_rotated[pt].z = vz >> (16 - ROT_Z_FRAC_BITS);
        r->obj_rotated[pt].x_fine = vx_fine;
    }
}

void renderer_rotate_object_pts(GameState *state)
{
    renderer_rotate_object_pts_impl(state,NULL);
}

#ifdef AB3D_AMIGA
/* Match the point eligibility used by renderer_objects_prepare. Inactive
 * object and shot slots cannot contribute geometry to the live room index. */
static void renderer_amiga_rotate_live_objects(GameState *state)
{
    const LevelState *level=&state->level;
    if(!level->object_data || !level->object_points)return;
    uint8_t used[MAX_OBJ_POINTS]={0};
    for(unsigned i=0;i<RENDERER_OBJECT_SHOTS;++i) {
        const uint8_t *obj=level->object_data+i*OBJECT_SIZE;
        int pt=rd16(obj);
        if(pt<0)break;
        if(pt<MAX_OBJ_POINTS && rd16(obj+12)>=0)used[pt]=1;
    }
    for(unsigned pool=0;pool<2;++pool) {
        const uint8_t *data=pool?level->player_shot_data:level->nasty_shot_data;
        unsigned count=pool?PLAYER_SHOT_SLOT_COUNT:NASTY_SHOT_SLOT_COUNT;
        for(unsigned i=0;data && i<count;++i) {
            const uint8_t *obj=data+i*OBJECT_SIZE;
            int pt=rd16(obj);
            if(pt>=0 && pt<MAX_OBJ_POINTS && rd16(obj+12)>=0)used[pt]=1;
        }
    }
    renderer_rotate_object_pts_impl(state,used);
}
#endif

/* Wall texture index for switches (io.c wall_texture_table). Must be before wall raster helpers. */
#define SWITCHES_WALL_TEX_ID  11

/* Inputs are validated by the guarded wrapper or once for a native wall
 * span. Both native callers clamp depth to at least one before registering. */
#ifdef AB3D_DOS
__attribute__((always_inline)) static inline
#else
static
#endif
void renderer_column_clip_add_span_prechecked(ColumnClip *clip, int col, int top, int bot, int32_t z)
{
    if (top > bot) {
        int t = top;
        top = bot;
        bot = t;
    }

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    /* The common single-span case needs no temporary arrays or sorting.
     * Keep the two-span merge/replacement policy below unchanged. */
    if (clip->z2[col] == 0) {
        int32_t first_z = clip->z[col];
        if (first_z == 0) {
            clip->top[col] = (int16_t)top;
            clip->bot[col] = (int16_t)bot;
            clip->z[col] = z;
            return;
        }
        int first_top = clip->top[col], first_bot = clip->bot[col];
        if (first_z > 0 && first_top <= first_bot && bot >= first_top - 1 && top <= first_bot + 1) {
            if (top < first_top) clip->top[col] = (int16_t)top;
            if (bot > first_bot) clip->bot[col] = (int16_t)bot;
            if (z < first_z) clip->z[col] = z;
            return;
        }
    }
#endif

#ifdef AB3D_AMIGA
    int top1=clip->top[col],bot1=clip->bot[col],top2=clip->top2[col],bot2=clip->bot2[col];
    int32_t z1=clip->z[col],z2=clip->z2[col];
    bool valid1=z1>0 && top1<=bot1,valid2=z2>0 && top2<=bot2;
    if(valid1 && bot>=top1-1 && top<=bot1+1) {
        if(top<top1)top1=top;
        if(bot>bot1)bot1=bot;
        if(z<z1)z1=z;
        if(z2<=0 || top1<=top2) {
            clip->top[col]=top1;clip->bot[col]=bot1;clip->z[col]=z1;
            return;
        }
    } else if(valid2 && bot>=top2-1 && top<=bot2+1) {
        if(top<top2)top2=top;
        if(bot>bot2)bot2=bot;
        if(z<z2)z2=z;
        if(z1<=0 || top1<=top2) {
            clip->top2[col]=top2;clip->bot2[col]=bot2;clip->z2[col]=z2;
            return;
        }
    } else if(!valid1 || (valid2 && z1>=z2 && z<z1)) {
        top1=top;bot1=bot;z1=z;
    } else if(!valid2 || (z2>z1 && z<z2)) {
        top2=top;bot2=bot;z2=z;
    } else return;
    if(z1>0 && z2>0 && top1>top2) {
        clip->top[col]=top2;clip->bot[col]=bot2;clip->z[col]=z2;
        clip->top2[col]=top1;clip->bot2[col]=bot1;clip->z2[col]=z1;
    } else {
        clip->top[col]=top1;clip->bot[col]=bot1;clip->z[col]=z1;
        clip->top2[col]=top2;clip->bot2[col]=bot2;clip->z2[col]=z2;
    }
#else
    int16_t tops[2] = { clip->top[col], clip->top2[col] };
    int16_t bots[2] = { clip->bot[col], clip->bot2[col] };
    int32_t zs[2] = { clip->z[col], clip->z2[col] };

    for (int i = 0; i < 2; i++) {
        int valid = (zs[i] > 0 && tops[i] <= bots[i]);
        if (!valid) continue;
        /* Touching spans are merged to keep compact upper/lower coverage. */
        if (!(bot < (int)tops[i] - 1 || top > (int)bots[i] + 1)) {
            if (top < tops[i]) tops[i] = (int16_t)top;
            if (bot > bots[i]) bots[i] = (int16_t)bot;
            if (z < zs[i]) zs[i] = z;
            goto write_back;
        }
    }

    for (int i = 0; i < 2; i++) {
        int valid = (zs[i] > 0 && tops[i] <= bots[i]);
        if (!valid) {
            tops[i] = (int16_t)top;
            bots[i] = (int16_t)bot;
            zs[i] = z;
            goto write_back;
        }
    }

    /* Two spans already present: keep the two nearest spans by depth. */
    {
        int replace = (zs[0] >= zs[1]) ? 0 : 1;
        if (z < zs[replace]) {
            tops[replace] = (int16_t)top;
            bots[replace] = (int16_t)bot;
            zs[replace] = z;
        } else {
            return;
        }
    }

write_back:
    if (zs[0] > 0 && zs[1] > 0 && tops[0] > tops[1]) {
        int16_t tt = tops[0];
        int16_t tb = bots[0];
        int32_t tz = zs[0];
        tops[0] = tops[1];
        bots[0] = bots[1];
        zs[0] = zs[1];
        tops[1] = tt;
        bots[1] = tb;
        zs[1] = tz;
    }
    clip->top[col] = tops[0];
    clip->bot[col] = bots[0];
    clip->z[col] = zs[0];
    clip->top2[col] = tops[1];
    clip->bot2[col] = bots[1];
    clip->z2[col] = zs[1];
#endif
}

static void renderer_column_clip_add_span(int col, int top, int bot, int32_t z)
{
    ColumnClip *clip = &g_renderer.clip;
    if (col < 0 || col >= g_renderer.width || z <= 0) return;
    if (!clip->top || !clip->bot || !clip->z || !clip->top2 || !clip->bot2 || !clip->z2) return;
    renderer_column_clip_add_span_prechecked(clip, col, top, bot, z);
}

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
static inline ColumnClip *renderer_wall_clip_for_span(const RenderSliceContext *ctx, int first, int last)
{
    ColumnClip *clip = &g_renderer.clip;
    return ctx->update_column_clip && first >= 0 && last < g_renderer.width &&
        clip->top && clip->bot && clip->z && clip->top2 && clip->bot2 && clip->z2 ? clip : NULL;
}
#endif

int32_t renderer_column_clip_nearest_z_at(int col, int row)
{
    const ColumnClip *clip = &g_renderer.clip;
    int32_t nearest_z = 0;
    if (col < 0 || col >= g_renderer.width) return 0;
    if (row < 0 || row >= g_renderer.height) return 0;

    if (!clip->top || !clip->bot || !clip->z ||
        !clip->top2 || !clip->bot2 || !clip->z2) {
        return 0;
    }

    if (clip->z[col] > 0 && clip->top[col] <= clip->bot[col] &&
        row >= clip->top[col] && row <= clip->bot[col]) {
        nearest_z = clip->z[col];
    }
    if (clip->z2[col] > 0 && clip->top2[col] <= clip->bot2[col] &&
        row >= clip->top2[col] && row <= clip->bot2[col]) {
        if (nearest_z <= 0 || clip->z2[col] < nearest_z) {
            nearest_z = clip->z2[col];
        }
    }
    return nearest_z;
}

/* Nearest wall Z in a column that overlaps [top, bot]. Used to decide whether
 * boundary extension pixels (x+/-1) have matching real wall geometry nearby. */
static int32_t renderer_column_clip_nearest_z_overlap(const ColumnClip *clip, int col, int top, int bot)
{
    int32_t nearest_z = 0;
    if (!clip) return 0;
    if (col < 0 || col >= g_renderer.width) return 0;
    if (top > bot) {
        int t = top;
        top = bot;
        bot = t;
    }

    if (!clip->top || !clip->bot || !clip->z ||
        !clip->top2 || !clip->bot2 || !clip->z2) {
        return 0;
    }

    if (clip->z[col] > 0 && clip->top[col] <= clip->bot[col]) {
        if (!(bot < clip->top[col] || top > clip->bot[col])) {
            nearest_z = clip->z[col];
        }
    }
    if (clip->z2[col] > 0 && clip->top2[col] <= clip->bot2[col]) {
        if (!(bot < clip->top2[col] || top > clip->bot2[col])) {
            if (nearest_z <= 0 || clip->z2[col] < nearest_z) {
                nearest_z = clip->z2[col];
            }
        }
    }
    return nearest_z;
}

static void renderer_zone_trace_floor_stats_init(RendererZoneTraceFloorStats *stats,
                                                 int active,
                                                 int zone_id,
                                                 int entry_index,
                                                 int entry_type,
                                                 int is_water)
{
    if (!stats) return;
#ifdef AB3D_DOS
    if (active) {
        fprintf(stderr, "Pixel tag floor tracing requires a desktop build; DOS omits tag buffers\n");
        exit(1);
    }
#endif
    memset(stats, 0, sizeof(*stats));
    stats->active = active ? 1 : 0;
    stats->zone_id = zone_id;
    stats->entry_index = entry_index;
    stats->entry_type = entry_type;
    stats->is_water = is_water ? 1 : 0;
    stats->row_min = INT_MAX;
    stats->row_max = INT_MIN;
    stats->col_min = INT_MAX;
    stats->col_max = INT_MIN;
    stats->before_tags = NULL;
    stats->before_cw = NULL;
}

static inline void renderer_zone_trace_floor_stats_note_water_span(RendererZoneTraceFloorStats *stats,
                                                                   uint64_t pixel_count,
                                                                   int used_fast_path,
                                                                   int used_blend)
{
    if (!stats || !stats->active || !stats->is_water || pixel_count == 0) return;
    if (used_fast_path) stats->water_fast_path_pixels += pixel_count;
    else stats->water_fallback_pixels += pixel_count;
    if (used_blend) stats->water_blend_pixels += pixel_count;
    else stats->water_single_pixels += pixel_count;
}

static inline void renderer_zone_trace_floor_stats_note_water_sample0(RendererZoneTraceFloorStats *stats,
                                                                      int used_back_buffer)
{
    if (!stats || !stats->active || !stats->is_water || !used_back_buffer) return;
    stats->water_backbuf0_pixels++;
}

static inline void renderer_zone_trace_floor_stats_note_water_sample1(RendererZoneTraceFloorStats *stats,
                                                                      int used_back_buffer)
{
    if (!stats || !stats->active || !stats->is_water || !used_back_buffer) return;
    stats->water_backbuf1_pixels++;
}

static void renderer_zone_trace_floor_stats_accumulate_edges(RendererZoneTraceFloorStats *stats,
                                                             const RenderSliceContext *ctx,
                                                             const int16_t *left_edge,
                                                             const int16_t *right_edge,
                                                             int poly_top,
                                                             int poly_bot)
{
    uint8_t *buf = renderer_active_buf();
    RendererPixel *cw = renderer_active_cw();
    int w = g_renderer.width;
    int h = g_renderer.height;

    if (!stats || !stats->active || !ctx || !left_edge || !right_edge || !buf) return;
    if (poly_top > poly_bot) return;

    for (int row = poly_top; row <= poly_bot; row++) {
        if (row < 0 || row >= h) continue;
        if (row < ctx->top_clip || row > ctx->bot_clip) continue;

        int16_t le = left_edge[row];
        int16_t re = right_edge[row];
        if (le >= w || re < 0) continue;

        int cle = (le < ctx->left_clip) ? ctx->left_clip : le;
        int cre = (re >= ctx->right_clip) ? (ctx->right_clip - 1) : re;
        if (cle > cre) continue;

        stats->submitted_pixels += (uint64_t)(cre - cle + 1);
        if (row < stats->row_min) stats->row_min = row;
        if (row > stats->row_max) stats->row_max = row;
        if (cle < stats->col_min) stats->col_min = cle;
        if (cre > stats->col_max) stats->col_max = cre;

        {
            size_t row_off = (size_t)row * (size_t)w;
            for (int x = cle; x <= cre; x++) {
                if (buf[row_off + (size_t)x] != 0) stats->prefilled_pixels++;
                else stats->first_claim_pixels++;
                if (renderer_column_clip_nearest_z_at(x, row) > 0) {
                    stats->wall_clip_cover_pixels++;
                }
            }
        }
    }

    if (!cw || stats->submitted_pixels == 0) return;

    if (!renderer_zone_trace_floor_stats_ensure_scratch((size_t)stats->submitted_pixels)) {
        stats->before_tags = NULL;
        stats->before_cw = NULL;
        return;
    }
    stats->before_tags = g_zone_trace_floor_before_tags_scratch;
    stats->before_cw = g_zone_trace_floor_before_cw_scratch;

    {
        size_t idx = 0;
        for (int row = poly_top; row <= poly_bot; row++) {
            if (row < 0 || row >= h) continue;
            if (row < ctx->top_clip || row > ctx->bot_clip) continue;

            int16_t le = left_edge[row];
            int16_t re = right_edge[row];
            if (le >= w || re < 0) continue;

            int cle = (le < ctx->left_clip) ? ctx->left_clip : le;
            int cre = (re >= ctx->right_clip) ? (ctx->right_clip - 1) : re;
            if (cle > cre) continue;

            {
                size_t row_off = (size_t)row * (size_t)w;
                for (int x = cle; x <= cre; x++) {
                    stats->before_tags[idx] = buf[row_off + (size_t)x];
                    stats->before_cw[idx] = renderer_cw_load_xy(cw, x, row, w, h);
                    idx++;
                }
            }
        }
        stats->before_count = idx;
        stats->before_ready = (idx == (size_t)stats->submitted_pixels) ? 1 : 0;
        if (!stats->before_ready) {
            stats->before_tags = NULL;
            stats->before_cw = NULL;
            stats->before_count = 0;
        }
    }
}

static void renderer_zone_trace_floor_stats_finalize(RendererZoneTraceFloorStats *stats,
                                                     const RenderSliceContext *ctx,
                                                     const int16_t *left_edge,
                                                     const int16_t *right_edge,
                                                     int poly_top,
                                                     int poly_bot)
{
    uint8_t *buf = renderer_active_buf();
    RendererPixel *cw = renderer_active_cw();
    int w = g_renderer.width;
    int h = g_renderer.height;

    if (!stats || !stats->active || !stats->before_ready || !ctx || !left_edge || !right_edge || !buf || !cw) return;
    if (poly_top > poly_bot) return;

    {
        size_t idx = 0;
        for (int row = poly_top; row <= poly_bot; row++) {
            if (row < 0 || row >= h) continue;
            if (row < ctx->top_clip || row > ctx->bot_clip) continue;

            int16_t le = left_edge[row];
            int16_t re = right_edge[row];
            if (le >= w || re < 0) continue;

            int cle = (le < ctx->left_clip) ? ctx->left_clip : le;
            int cre = (re >= ctx->right_clip) ? (ctx->right_clip - 1) : re;
            if (cle > cre) continue;

            {
                size_t row_off = (size_t)row * (size_t)w;
                for (int x = cle; x <= cre && idx < stats->before_count; x++) {
                    uint8_t after_tag = buf[row_off + (size_t)x];
                    uint16_t after_cw = renderer_cw_load_xy(cw, x, row, w, h);
                    if (after_tag == stats->before_tags[idx] && after_cw == stats->before_cw[idx])
                        stats->same_output_pixels++;
                    else
                        stats->changed_output_pixels++;
                    idx++;
                }
            }
        }
    }

    stats->before_tags = NULL;
    stats->before_cw = NULL;
    stats->before_count = 0;
    stats->before_ready = 0;
}

static void renderer_zone_trace_floor_stats_log(const RendererZoneTraceFloorStats *stats)
{
    double first_claim_pct;
    double prefilled_pct;
    double wall_clip_pct;
    double same_output_pct;
    double changed_output_pct;
    uint64_t water_drawn_pixels;
    double water_fast_path_pct;
    double water_fallback_pct;
    double water_blend_pct;
    double water_single_pct;
    double water_backbuf0_pct;
    double water_backbuf1_pct;

    if (!stats || !stats->active) return;

    first_claim_pct = (stats->submitted_pixels > 0)
        ? (100.0 * (double)stats->first_claim_pixels / (double)stats->submitted_pixels)
        : 0.0;
    prefilled_pct = (stats->submitted_pixels > 0)
        ? (100.0 * (double)stats->prefilled_pixels / (double)stats->submitted_pixels)
        : 0.0;
    wall_clip_pct = (stats->submitted_pixels > 0)
        ? (100.0 * (double)stats->wall_clip_cover_pixels / (double)stats->submitted_pixels)
        : 0.0;
    same_output_pct = (stats->submitted_pixels > 0)
        ? (100.0 * (double)stats->same_output_pixels / (double)stats->submitted_pixels)
        : 0.0;
    changed_output_pct = (stats->submitted_pixels > 0)
        ? (100.0 * (double)stats->changed_output_pixels / (double)stats->submitted_pixels)
        : 0.0;
    water_drawn_pixels = stats->water_fast_path_pixels + stats->water_fallback_pixels;
    water_fast_path_pct = (water_drawn_pixels > 0)
        ? (100.0 * (double)stats->water_fast_path_pixels / (double)water_drawn_pixels)
        : 0.0;
    water_fallback_pct = (water_drawn_pixels > 0)
        ? (100.0 * (double)stats->water_fallback_pixels / (double)water_drawn_pixels)
        : 0.0;
    water_blend_pct = (water_drawn_pixels > 0)
        ? (100.0 * (double)stats->water_blend_pixels / (double)water_drawn_pixels)
        : 0.0;
    water_single_pct = (water_drawn_pixels > 0)
        ? (100.0 * (double)stats->water_single_pixels / (double)water_drawn_pixels)
        : 0.0;
    water_backbuf0_pct = (water_drawn_pixels > 0)
        ? (100.0 * (double)stats->water_backbuf0_pixels / (double)water_drawn_pixels)
        : 0.0;
    water_backbuf1_pct = (stats->water_blend_pixels > 0)
        ? (100.0 * (double)stats->water_backbuf1_pixels / (double)stats->water_blend_pixels)
        : 0.0;

    if (stats->is_water) {
        printf("[ZONEFLOOR][frame %u] zone=%d entry[%02d] type=%d water=%d rows=[%d,%d] cols=[%d,%d] submitted=%llu first_claim=%llu(%.1f%%) prefilled=%llu(%.1f%%) same_out=%llu(%.1f%%) changed_out=%llu(%.1f%%) wall_clip_cover=%llu(%.1f%%) water_drawn=%llu fast=%llu(%.1f%%) fallback=%llu(%.1f%%) blend=%llu(%.1f%%) single=%llu(%.1f%%) backbuf0=%llu(%.1f%%) backbuf1=%llu(%.1f%% of blend)\n",
               (unsigned)g_renderer_zone_trace_frame_idx,
               stats->zone_id,
               stats->entry_index,
               stats->entry_type,
               stats->is_water,
               (stats->row_min == INT_MAX) ? -1 : stats->row_min,
               (stats->row_max == INT_MIN) ? -1 : stats->row_max,
               (stats->col_min == INT_MAX) ? -1 : stats->col_min,
               (stats->col_max == INT_MIN) ? -1 : stats->col_max,
               (unsigned long long)stats->submitted_pixels,
               (unsigned long long)stats->first_claim_pixels,
               first_claim_pct,
               (unsigned long long)stats->prefilled_pixels,
               prefilled_pct,
               (unsigned long long)stats->same_output_pixels,
               same_output_pct,
               (unsigned long long)stats->changed_output_pixels,
               changed_output_pct,
               (unsigned long long)stats->wall_clip_cover_pixels,
               wall_clip_pct,
               (unsigned long long)water_drawn_pixels,
               (unsigned long long)stats->water_fast_path_pixels,
               water_fast_path_pct,
               (unsigned long long)stats->water_fallback_pixels,
               water_fallback_pct,
               (unsigned long long)stats->water_blend_pixels,
               water_blend_pct,
               (unsigned long long)stats->water_single_pixels,
               water_single_pct,
               (unsigned long long)stats->water_backbuf0_pixels,
               water_backbuf0_pct,
               (unsigned long long)stats->water_backbuf1_pixels,
               water_backbuf1_pct);
    } else {
        printf("[ZONEFLOOR][frame %u] zone=%d entry[%02d] type=%d water=%d rows=[%d,%d] cols=[%d,%d] submitted=%llu first_claim=%llu(%.1f%%) prefilled=%llu(%.1f%%) same_out=%llu(%.1f%%) changed_out=%llu(%.1f%%) wall_clip_cover=%llu(%.1f%%)\n",
               (unsigned)g_renderer_zone_trace_frame_idx,
               stats->zone_id,
               stats->entry_index,
               stats->entry_type,
               stats->is_water,
               (stats->row_min == INT_MAX) ? -1 : stats->row_min,
               (stats->row_max == INT_MIN) ? -1 : stats->row_max,
               (stats->col_min == INT_MAX) ? -1 : stats->col_min,
               (stats->col_max == INT_MIN) ? -1 : stats->col_max,
               (unsigned long long)stats->submitted_pixels,
               (unsigned long long)stats->first_claim_pixels,
               first_claim_pct,
               (unsigned long long)stats->prefilled_pixels,
               prefilled_pct,
               (unsigned long long)stats->same_output_pixels,
               same_output_pct,
               (unsigned long long)stats->changed_output_pixels,
               changed_output_pct,
               (unsigned long long)stats->wall_clip_cover_pixels,
               wall_clip_pct);
    }
}

#ifdef AB3D_AMIGA
/* The stationary terrain cache records the authored wall clip operations
 * during capture so the same geometry can be registered against a changed
 * incoming clip table. */
typedef struct {
    int16_t x,top,bot;
    uint8_t left,right;
    int32_t z;
} AmigaSceneClipOp;
enum { AMIGA_SCENE_MAX_CLIP_OPS=8192 };
static AmigaSceneClipOp amiga_scene_clip_ops[AMIGA_SCENE_MAX_CLIP_OPS];
static unsigned amiga_scene_clip_count;
static bool amiga_scene_record_clip;
#endif

#ifdef AB3D_DOS
__attribute__((always_inline)) static inline
#else
static
#endif
void renderer_wall_register_column(const RenderSliceContext *ctx, int x, int ct, int cb,
                                          int32_t col_z, int extend_left, int extend_right, ColumnClip *prechecked_clip)
{
#ifdef AB3D_AMIGA
    if(amiga_scene_record_clip) {
        if(amiga_scene_clip_count<AMIGA_SCENE_MAX_CLIP_OPS)
            amiga_scene_clip_ops[amiga_scene_clip_count]=(AmigaSceneClipOp){x,ct,cb,extend_left,extend_right,col_z};
        ++amiga_scene_clip_count;
    }
#endif
    int occ_top = ct > ctx->top_clip ? ct - 1 : ct;
    int occ_bot = cb + 1 <= ctx->bot_clip ? cb + 1 : cb;
    if (prechecked_clip) renderer_column_clip_add_span_prechecked(prechecked_clip, x, occ_top, occ_bot, col_z);
    else renderer_column_clip_add_span(x, occ_top, occ_bot, col_z);
    for (int side = -1; side <= 1; side += 2) {
        if (side < 0 ? !extend_left : !extend_right) continue;
        int32_t nz = renderer_column_clip_nearest_z_overlap(&g_renderer.clip, x + side, ct, cb);
        if (nz > 0) {
            int32_t dz = nz - col_z;
            if (dz < 0) dz = -dz;
            if (dz <= 3)
                renderer_column_clip_add_span(x + side, ct, cb, nz < col_z ? nz : col_z);
        }
    }
}

#ifdef AB3D_DOS_INDEXED
/* IO keeps the original wall palette bytes. Rebuild display indices only
 * when those assets or the level's display palette change. */
void renderer_indexed_wall_palettes_changed(void)
{
    for(unsigned slot=0;slot<MAX_WALL_TILES;slot++) {
        const uint8_t *source=g_renderer.wall_palettes[slot];
        if(!source) {
            free(indexed_wall_palettes[slot]);indexed_wall_palettes[slot]=NULL;continue;
        }
        if(!indexed_wall_palettes[slot]) {
            indexed_wall_palettes[slot]=malloc(1024*sizeof(RendererPixel));
            if(!indexed_wall_palettes[slot])ab3d_out_of_memory("indexed wall palette",1024*sizeof(RendererPixel));
        }
        for(unsigned c=0;c<1024;c++)indexed_wall_palettes[slot][c]=renderer_pixel_from_be(source+c*2);
    }
}
#endif

#ifdef AB3D_DOS_INDEXED
/* WallRoutine3 SCALE selects one of 32 original 32-colour shade rows.
 * IO-owned palettes share their prepared bank across frames. Preserve the
 * per-frame cache for callers supplying other palette bytes. */
static const RendererPixel *renderer_indexed_wall_palette(RenderSliceContext *ctx,
                                                           const uint8_t *pal,unsigned offset)
{
    if(ctx->indexed_wall_pal_src!=pal || ctx->indexed_wall_pal_epoch!=dos_palette_epoch){
        ctx->indexed_wall_pal_selected=ctx->indexed_wall_pal;
        for(unsigned slot=0;slot<MAX_WALL_TILES;slot++)if(g_renderer.wall_palettes[slot]==pal) {
            ctx->indexed_wall_pal_selected=indexed_wall_palettes[slot];break;
        }
        if(ctx->indexed_wall_pal_selected==ctx->indexed_wall_pal)
            for(unsigned i=0;i<1024;i++)ctx->indexed_wall_pal[i]=renderer_pixel_from_be(pal+i*2);
        ctx->indexed_wall_pal_src=pal;ctx->indexed_wall_pal_epoch=dos_palette_epoch;
    }
    return ctx->indexed_wall_pal_selected+(offset>>1);
}
#endif

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
/* ScreenWallstripdraw at constant inverse Z: identical samples and painter
 * order, gathered into rows for the native framebuffer. */
static void renderer_wall_flat_rows(RenderSliceContext *ctx, int first, int last, int32_t inv_z,
                                    int64_t tex_acc, int64_t tex_step_acc,
                                    int64_t bright_acc, int64_t bright_step_acc,
                                    int64_t top_proj, int64_t bot_proj, int64_t texture_height,
                                    const uint8_t *texture, const uint8_t *pal,
                                    int rows, int mask, int horand, int fromtile,
                                    int32_t yoff, int d6_max)
{
    ColumnClip *prechecked_clip = renderer_wall_clip_for_span(ctx, first, last);
    int center = renderer_view_center_y();
    if (inv_z < 1) inv_z = 1;
    int32_t z = (16777216u + (uint32_t)inv_z / 2) / (uint32_t)inv_z;
    if (z < 1) z = 1;
    int64_t n = top_proj * inv_z;
    int top = renderer_project_round_24(n) + center;
    n = bot_proj * inv_z;
    int bot = renderer_project_round_24(n) + center;
    if (bot <= top) bot = top + 1;
    int clip_top = ctx->wall_top_clip >= 0 ? ctx->wall_top_clip : ctx->top_clip;
    int clip_bot = ctx->wall_bot_clip >= 0 ? ctx->wall_bot_clip : ctx->bot_clip;
    int ct = top < clip_top ? clip_top : top;
    int cb = bot > clip_bot ? clip_bot : bot;
    if (ct > cb) return;
    int count = last - first + 1;
#ifdef AB3D_AMIGA
    AmigaFlatWallColumn columns[count];
    const AmigaWallTexture *decoded=amiga_wall_texture_lookup(texture);
#else
    DosWallColumn *columns = g_dos_wall_columns;
#endif
    /* The original negative packed-column shifts select palette entry zero. */
    static const uint8_t zero_texels[768] = {0};
    RendererWallTextureWalk texture_walk;
    if (count >= 16 && renderer_wall_texture_walk_init(&texture_walk, tex_acc, tex_step_acc, inv_z)) {
        for (int i = 0; i < count; i++) {
            int col = ((int32_t)texture_walk.quotient & horand) + fromtile;
#ifdef AB3D_AMIGA
            amiga_flat_wall_column(&columns[i], texture, decoded, zero_texels, col, rows);
#else
            columns[i].texels = col >= 0 ? dos_wall_column(texture,col,rows) : zero_texels;
#endif
            renderer_wall_texture_walk_advance(&texture_walk);
        }
    } else {
        for (int i = 0; i < count; i++) {
            int col = (renderer_wall_tex_column(tex_acc >> 16, inv_z) & horand) + fromtile;
#ifdef AB3D_AMIGA
            amiga_flat_wall_column(&columns[i], texture, decoded, zero_texels, col, rows);
#else
            columns[i].texels = col >= 0 ? dos_wall_column(texture,col,rows) : zero_texels;
#endif
            tex_acc += tex_step_acc;
        }
    }
    /* Constant brightness selects one authored palette for the whole span. */
    const RendererPixel *shared_palette = NULL;
    if (!bright_step_acc) {
        int d6 = (z >> 7) + (int32_t)(bright_acc >> 32) * 2;
        if (d6 < 0) d6 = 0;
        if (d6 > d6_max) d6 = d6_max;
#ifdef AB3D_DOS_INDEXED
        shared_palette = renderer_indexed_wall_palette(ctx,pal,wall_scale_table[d6]);
#else
        shared_palette = (const RendererPixel *)(const void *)(pal + wall_scale_table[d6]);
#endif
    } else {
        for (int i = 0; i < count; i++) {
            int d6 = (z >> 7) + (int32_t)(bright_acc >> 32) * 2;
            if (d6 < 0) d6 = 0;
            if (d6 > d6_max) d6 = d6_max;
#ifdef AB3D_DOS_INDEXED
            columns[i].palette = renderer_indexed_wall_palette(ctx,pal,wall_scale_table[d6]);
#else
            columns[i].palette = (const RendererPixel *)(const void *)(pal + wall_scale_table[d6]);
#endif
            bright_acc += bright_step_acc;
        }
    }
    if (ctx->update_column_clip) {
        for (int i = 0; i < count; i++) {
            int left = i == 0 && first > ctx->slice_left;
            int right = i == count - 1 && last + 1 < ctx->slice_right;
            renderer_wall_register_column(ctx, first + i, ct, cb, z, left, right, prechecked_clip);
        }
    }
    unsigned width = g_renderer.width;
    RendererPixel *pixels = renderer_active_cw();
    int32_t dy = (int32_t)renderer_divide_i64_i32(texture_height, bot - top);
    uint32_t y = (uint32_t)(ct - top) * (uint32_t)dy + (uint32_t)yoff;
    uint64_t kernel_start = ctx->profile_collect_stats ? SDL_GetPerformanceCounter() : 0;
#ifdef AB3D_AMIGA
    /* Long, constant-depth strips share one compiled vertical sampling
     * pattern. Reuse that code across the whole wall; short strips retain
     * the contiguous row gather. */
    if(decoded && count>=16 && cb-ct+1>=64 && (uint32_t)dy<=16384) {
        AmigaWallRectColumn rect[320];
        for(int start=0;start<count;) {
            int batch=count-start;
            if(batch>320)batch=320;
            for(int i=0;i<batch;++i)
                rect[i]=(AmigaWallRectColumn){columns[start+i].strip,shared_palette?shared_palette:columns[start+i].palette,y,dy};
            amiga_raster_wall_rect(pixels+ct*width+first+start,width,batch,cb-ct+1,rect,mask,false,false);
            start+=batch;
        }
    } else if(decoded && width==320 && count>=16 && cb-ct+1>=48) {
        for(int i=0;i<count;++i) {
            const uint16_t *palette=shared_palette?shared_palette:columns[i].palette;
            RendererPixel *out=pixels+ct*width+first+i;
            amiga_raster_wall_mapped(out,cb-ct+1,width,columns[i].strip,palette,y,dy,mask);
        }
    } else amiga_raster_flat_wall(pixels + ct * width + first, count, cb - ct + 1, width,
                           columns, shared_palette, y, dy, mask, decoded!=NULL);
#else
    dos_raster_wall_rows(pixels + ct * width + first, count, cb - ct + 1, width,
                         columns, shared_palette, y, dy, mask);
#endif
    for (int row = ct; row <= cb; row++) {
        RendererPixel *p = pixels + row * width;
        if (first > ctx->slice_left) p[first - 1] = p[first];
        if (last + 1 < ctx->slice_right) p[last + 1] = p[last];
    }
    if (ct > ctx->top_clip)
        memcpy(pixels + (ct - 1) * width + first, pixels + ct * width + first, count * sizeof(*pixels));
    if (cb + 1 <= ctx->bot_clip)
        memcpy(pixels + (cb + 1) * width + first, pixels + cb * width + first, count * sizeof(*pixels));
    if (ctx->profile_collect_stats) {
        uint64_t elapsed = SDL_GetPerformanceCounter() - kernel_start;
        ctx->workload_stats.ticks_wall_kernel += elapsed;
        ctx->workload_stats.ticks_wall_rows += elapsed;
        ctx->workload_stats.wall_columns += count;
        ctx->workload_stats.wall_pixels_core += count * (cb - ct + 1);
        ctx->workload_stats.wall_pixels_side_ext += (cb - ct + 1) *
            ((first > ctx->slice_left) + (last + 1 < ctx->slice_right));
        ctx->workload_stats.wall_pixels_cap_ext += count *
            ((ct > ctx->top_clip) + (cb + 1 <= ctx->bot_clip));
    }
}
#endif

/* Wall column loop uses inverse-Z in 8.24 (INVZ_ONE). Projecting Y as world_y*K/z with an
 * integer z from z = INVZ_ONE/inv_z truncates twice vs. world_y*K*inv_z/INVZ_ONE (one divide).
 * The latter matches true perspective along the span and reduces stair-steps at floor/ceiling. */
static AB3D_ATTR_UNUSED int wall_proj_y_screen_invz(int16_t world_y, int64_t inv_z_fp, int32_t proj_y_scale, int height)
{
    const int64_t INVZ_ONE = (1LL << 24);
    if (inv_z_fp <= 0) inv_z_fp = 1;
    int64_t num = (int64_t)world_y * (int64_t)proj_y_scale * (int64_t)RENDER_SCALE * inv_z_fp;
    int64_t q = (num >= 0)
        ? ((num + INVZ_ONE / 2) / INVZ_ONE)
        : ((num - INVZ_ONE / 2) / INVZ_ONE);
    return (int)q + height / 2;
}

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
typedef struct {
    int64_t inv_z, texture, brightness;
    int64_t inv_z_step, texture_step, brightness_step;
} DosWallInterpolants;

/* ScreenWallstripdraw for native pixels. The caller proves the projection
 * factors and inverse-Z fit signed 32 bits before selecting this loop.
 * Products stay 64-bit; full subpixel interpolants and painter order remain. */
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
/* Pixel output stays separate from projection and column-clip registration. */
__attribute__((always_inline)) static inline
void renderer_dos_wall_column_draw(RenderSliceContext *ctx,RendererPixel *out,const DosWallSpan *span,
                                   const RendererPixel *palette,unsigned mask,int left,int right)
{
    unsigned width=g_renderer.width,count=(unsigned)(span->bottom-span->top+1);
    uint64_t start=ctx->profile_collect_stats?SDL_GetPerformanceCounter():0;
    if(left || right)dos_raster_wall_edges(out-left,count,width,span->texels,palette,span->y,span->dy,mask,1+left+right);
    else dos_raster_wall(out,count,width,span->texels,palette,span->y,span->dy,mask);
    if(span->caps&DOS_WALL_CAP_TOP)out[-(int)width]=out[0];
    if(span->caps&DOS_WALL_CAP_BOTTOM)out[count*width]=out[(count-1)*width];
    if(ctx->profile_collect_stats)ctx->workload_stats.ticks_wall_kernel+=SDL_GetPerformanceCounter()-start;
}
/* A bounded frame-local list owns no texture/palette memory. Projection
 * and column-clip registration still advance in their original order. */
typedef struct {
    DosWallSpan spans[320];
    RenderSliceContext *ctx;
    const RendererPixel *palette;
    unsigned count,mask;
    int first,enabled;
} RendererDosWallBatch;

static void renderer_dos_wall_batch_flush(RendererDosWallBatch *batch)
{
    if(!batch->count)return;
    uint64_t start=batch->ctx->profile_collect_stats?SDL_GetPerformanceCounter():0;
    dos_raster_wall_spans(renderer_active_cw()+batch->first,g_renderer.width,
                          batch->spans,batch->count,batch->palette,batch->mask);
    if(batch->ctx->profile_collect_stats)
        batch->ctx->workload_stats.ticks_wall_kernel+=SDL_GetPerformanceCounter()-start;
    batch->count=0;
}

__attribute__((always_inline)) static inline
void renderer_dos_wall_column_submit(RendererDosWallBatch *batch,int x,RendererPixel *out,
                                     const DosWallSpan *span,const RendererPixel *palette,
                                     unsigned mask,int left,int right)
{
    int queue=batch->enabled && !left && !right && span->bottom-span->top+1>=8 &&
              (mask==15 || mask==31 || mask==63 || mask==127 || mask==255);
    if(queue){
        if(batch->count && (batch->palette!=palette || batch->mask!=mask ||
           batch->first+(int)batch->count!=x || batch->count==320))renderer_dos_wall_batch_flush(batch);
        if(!batch->count){batch->first=x;batch->palette=palette;batch->mask=mask;}
        batch->spans[batch->count++]=*span;
    }else{
        renderer_dos_wall_batch_flush(batch);
        renderer_dos_wall_column_draw(batch->ctx,out,span,palette,mask,left,right);
    }
}
#endif

#ifdef AB3D_AMIGA
static unsigned amiga_wall_fast_columns,amiga_wall_reference_columns;
static unsigned amiga_wall_projection_reject,amiga_wall_texture_reject,amiga_wall_divisions;
static inline int32_t renderer_amiga_texture_column(int32_t numerator,int32_t depth)
{
    if(amiga_coarse_profile)++amiga_wall_divisions;
    int32_t remainder;
    __asm__("divsl.l %2,%1:%0" : "+&d"(numerator),"=&d"(remainder) : "dm"(depth) : "cc");
    return numerator-(remainder<0);
}
#endif
#ifdef AB3D_AMIGA
/* Split the 16 fractional bits from the full integer portion; ADDX carries
 * exactly the same bit as the original wide interpolator. */
static inline void renderer_amiga_walk_16(uint32_t *fraction,int32_t *whole,
                                          uint32_t fraction_step,int32_t whole_step)
{
    __asm__("add.w %[fs],%[f]\n\taddx.l %[ws],%[w]"
        : [f] "+&d"(*fraction),[w] "+&d"(*whole)
        : [fs] "d"(fraction_step),[ws] "d"(whole_step) : "cc");
}

/* Split the inverse depth into its low byte and upper bits. Moving the
 * low product and rounding bias down eight bits before adding the upper
 * product is exact, including signed projections and negative half ties. */
static inline int32_t renderer_amiga_project_split(int32_t factor,int32_t upper,int32_t lower,
                                                    int32_t bias,unsigned shift)
{
    int32_t low=(int32_t)((uint32_t)factor*(uint32_t)lower+(uint32_t)bias);
    return (int32_t)((uint32_t)factor*(uint32_t)upper+(uint32_t)(low>>8))>>shift;
}

typedef struct {
    uint16_t *out;
    unsigned width,height;
    bool cap_top,cap_bottom;
    AmigaWallRectColumn columns[320];
} AmigaWallRectBatch;

static void renderer_amiga_flush_wall_rect(AmigaWallRectBatch *batch,unsigned stride,unsigned mask)
{
    if(batch->width>=16)
        amiga_raster_wall_rect(batch->out,stride,batch->width,batch->height,batch->columns,
                                    mask,batch->cap_top,batch->cap_bottom);
    else for(unsigned i=0;i<batch->width;++i) {
        const AmigaWallRectColumn *c=&batch->columns[i];
        uint16_t *out=batch->out+i;
        amiga_raster_wall_mapped(out,batch->height,stride,c->column,c->palette,c->y,c->dy,mask);
        if(batch->cap_top)out[-(int)stride]=out[0];
        if(batch->cap_bottom)out[batch->height*stride]=out[(batch->height-1)*stride];
    }
    batch->width=0;
}

/* Native opaque wall strips have bounded texture numerators.
 * Wider projection products use two 32-bit multiplies when both parts fit. */
static __attribute__((noinline)) bool renderer_amiga_wall_columns(RenderSliceContext *ctx,int first,int last,
    const DosWallInterpolants *walk,int32_t top_factor,int32_t bot_factor,uint32_t texture_height,
    const uint8_t *texture,const uint8_t *pal,int rows,unsigned mask,int horand,int fromtile,
    uint32_t yoff,int d6_max)
{
    const int width=g_renderer.width;
    if(ctx->profile_collect_stats || fromtile<0 ||
       horand<0 || fromtile+horand>=1024 || rows<16 || rows>256)return false;
    const AmigaWallTexture *decoded=amiga_wall_texture_lookup(texture);
    if(!decoded || !decoded->column_offsets)return false;
    int32_t inv=(int32_t)(walk->inv_z>>16);
    int32_t end_inv=(int32_t)((walk->inv_z+walk->inv_z_step*(last-first))>>16);
    int32_t largest=inv>end_inv?inv:end_inv;
    unsigned factors=(uint32_t)top_factor|(uint32_t)bot_factor;
    unsigned shift=factors?__builtin_ctz(factors):5;
    if(shift>16)shift=16;
    unsigned projection_shift=24-shift;
    int32_t rounding=(int32_t)(1u<<(projection_shift-1));
    int32_t top_scale=top_factor>>shift,bot_scale=bot_factor>>shift;
    int64_t top_limit=(int64_t)top_scale*largest,bot_limit=(int64_t)bot_scale*largest;
    int64_t tex_start=walk->texture>>16,tex_end=(walk->texture+walk->texture_step*(last-first))>>16;
    int top_bias=rounding-(top_scale<0),bot_bias=rounding-(bot_scale<0);
    bool split_projection=top_limit<INT32_MIN || top_limit>INT32_MAX-rounding ||
                          bot_limit<INT32_MIN || bot_limit>INT32_MAX-rounding;
    if(largest>0x1000000) {
        if(amiga_coarse_profile)amiga_wall_projection_reject+=last-first+1;
        return false;
    }
    if(split_projection) {
        int64_t top_low=(int64_t)top_scale*255+top_bias;
        int64_t bot_low=(int64_t)bot_scale*255+bot_bias;
        int64_t top_upper=(top_limit+top_bias)>>8;
        int64_t bot_upper=(bot_limit+bot_bias)>>8;
        if(top_low<INT32_MIN || top_low>INT32_MAX || bot_low<INT32_MIN || bot_low>INT32_MAX ||
           top_upper<INT32_MIN || top_upper>INT32_MAX || bot_upper<INT32_MIN || bot_upper>INT32_MAX) {
            if(amiga_coarse_profile)amiga_wall_projection_reject+=last-first+1;
            return false;
        }
    }
    if(tex_start<-0x1fffffff || tex_start>0x1fffffff || tex_end<-0x1fffffff || tex_end>0x1fffffff) {
        if(amiga_coarse_profile)amiga_wall_texture_reject+=last-first+1;
        return false;
    }
    if(amiga_coarse_profile)amiga_wall_fast_columns+=last-first+1;
    const uint32_t *offsets=decoded->column_offsets+(__builtin_ctz((unsigned)rows)-4)*1024;
    ColumnClip *clip=renderer_wall_clip_for_span(ctx,first,last);
    const int center=renderer_view_center_y();
    int clip_top=ctx->wall_top_clip>=0?ctx->wall_top_clip:ctx->top_clip;
    int clip_bot=ctx->wall_bot_clip>=0?ctx->wall_bot_clip:ctx->bot_clip;
    int32_t tex=(int32_t)tex_start;
    uint32_t inv_frac=(uint16_t)walk->inv_z,tex_frac=(uint16_t)walk->texture;
    uint32_t inv_frac_step=(uint16_t)walk->inv_z_step,tex_frac_step=(uint16_t)walk->texture_step;
    int32_t inv_step=(int32_t)(walk->inv_z_step>>16),tex_step=(int32_t)(walk->texture_step>>16);
    int64_t bright=walk->brightness;
    uint32_t prior_height=0,dy=0,previous_inverse=0;
    int32_t previous_column=0;
    RendererPixel *pixels=renderer_active_cw();
    AmigaWallRectBatch rect;
    rect.width=0;
    bool rect_enabled=!amiga_rotation_reused && last-first+1>=16;
    for(int x=first;x<=last;++x,bright+=walk->brightness_step,
        renderer_amiga_walk_16(&inv_frac,&inv,inv_frac_step,inv_step),
        renderer_amiga_walk_16(&tex_frac,&tex,tex_frac_step,tex_step)) {
        int top,bot;
        if(split_projection) {
            int32_t upper=inv>>8,lower=inv&255;
            top=renderer_amiga_project_split(top_scale,upper,lower,top_bias,projection_shift-8)+center;
            bot=renderer_amiga_project_split(bot_scale,upper,lower,bot_bias,projection_shift-8)+center;
        } else {
            top=((top_scale*inv+top_bias)>>projection_shift)+center;
            bot=((bot_scale*inv+bot_bias)>>projection_shift)+center;
        }
        if(bot<=top)bot=top+1;
        int ct=top<clip_top?clip_top:top,cb=bot>clip_bot?clip_bot:bot;
        bool floor_occluded=false;
        if(ctx->foreground_floor_occlude_top && ctx->foreground_floor_occlude_top[x]<=cb) {
            cb=ctx->foreground_floor_occlude_top[x]-1;
            floor_occluded=true;
        }
        if(ct>cb)continue;
        int32_t z=(int32_t)renderer_amiga_wall_z((uint32_t)inv);
        if(!z)z=1;
        int32_t column=previous_column;
        /* The previous quotient's product is bounded when inverse depth
         * grows by no more than a factor of two. Check the exact remainder
         * before reusing it, or use the ordinary signed division. */
        if(previous_inverse && (uint32_t)inv<=previous_inverse*2) {
            int32_t remainder=tex-column*inv;
            if(remainder<0) {
                if(remainder>=-inv)--column;
                else column=renderer_amiga_texture_column(tex,inv);
            } else if(remainder>=inv) {
                if(remainder<inv*2)++column;
                else column=renderer_amiga_texture_column(tex,inv);
            }
        } else column=renderer_amiga_texture_column(tex,inv);
        previous_column=column;previous_inverse=inv;
        int shade=(z>>7)+(int32_t)(bright>>32)*2;
        if(shade<0)shade=0;
        if(shade>d6_max)shade=d6_max;
        const uint16_t *palette=(const void *)(pal+wall_scale_table[shade]);
        const uint8_t *strip=decoded->texels+offsets[(column&horand)+fromtile];
        uint32_t height=bot-top;
        if(height!=prior_height){prior_height=height;dy=texture_height/height;}
        uint32_t y=(uint32_t)(ct-top)*dy+yoff;
        uint16_t *out=pixels+ct*width+x;
        unsigned count=cb-ct+1;
        int left=x==first && x>ctx->slice_left,right=x==last && x+1<ctx->slice_right;
        bool cap_top=ct>ctx->top_clip,cap_bottom=!floor_occluded && cb<ctx->bot_clip;
        if(rect_enabled && !left && !right && dy<=16384 && count>=64) {
            if(rect.width && (rect.width==320 || rect.out+rect.width!=out || rect.height!=count ||
               rect.cap_top!=cap_top || rect.cap_bottom!=cap_bottom))
                renderer_amiga_flush_wall_rect(&rect,width,mask);
            if(!rect.width) {
                rect.out=out;rect.height=count;rect.cap_top=cap_top;rect.cap_bottom=cap_bottom;
            }
            rect.columns[rect.width++]=(AmigaWallRectColumn){strip,palette,y,dy};
        } else {
            if(rect.width)renderer_amiga_flush_wall_rect(&rect,width,mask);
            if(amiga_rotation_reused) {
                amiga_raster_wall_cached(out,count,width,strip,palette,y,dy,mask);
                if(left)amiga_raster_wall_cached(out-1,count,width,strip,palette,y,dy,mask);
                if(right)amiga_raster_wall_cached(out+1,count,width,strip,palette,y,dy,mask);
            } else {
                amiga_raster_wall_mapped(out,count,width,strip,palette,y,dy,mask);
                if(left)amiga_raster_wall_decoded(out-1,count,width,strip,palette,y,dy,mask);
                if(right)amiga_raster_wall_decoded(out+1,count,width,strip,palette,y,dy,mask);
            }
            if(cap_top)out[-width]=out[0];
            if(cap_bottom)out[count*width]=out[(count-1)*width];
        }
        if(clip && !amiga_scene_record_clip && !left && !right)
            renderer_column_clip_add_span_prechecked(clip,x,ct>ctx->top_clip?ct-1:ct,cb<ctx->bot_clip?cb+1:cb,z);
        else if(ctx->update_column_clip)renderer_wall_register_column(ctx,x,ct,cb,z,left,right,clip);
    }
    if(rect.width)renderer_amiga_flush_wall_rect(&rect,width,mask);
    return true;
}
#endif

#ifdef AB3D_AMIGA
static void *amiga_wall_verify;
static size_t amiga_wall_verify_bytes;
static unsigned amiga_wall_verified;

typedef enum { AMIGA_CLIP_SAVE, AMIGA_CLIP_RESTORE, AMIGA_CLIP_COMPARE } AmigaClipCheck;

static bool renderer_amiga_verify_clip(uint8_t *saved,AmigaClipCheck mode)
{
    ColumnClip *clip=&g_renderer.clip;
    unsigned width=g_renderer.width;
#define VERIFY_CLIP(field) do { \
    size_t bytes=width*sizeof *clip->field; \
    if(mode==AMIGA_CLIP_RESTORE)memcpy(clip->field,saved,bytes); \
    else if(mode==AMIGA_CLIP_SAVE)memcpy(saved,clip->field,bytes); \
    else if(memcmp(saved,clip->field,bytes))return false; \
    saved+=bytes; \
} while(0)
    VERIFY_CLIP(top);VERIFY_CLIP(bot);VERIFY_CLIP(top2);VERIFY_CLIP(bot2);VERIFY_CLIP(z);VERIFY_CLIP(z2);
#undef VERIFY_CLIP
    return true;
}
#endif

__attribute__((noinline))
static void renderer_wall_native_columns_reference(RenderSliceContext *ctx, int first, int last,
                                          const DosWallInterpolants *walk,
                                          int32_t top_factor, int32_t bot_factor, uint32_t texture_height,
                                          const uint8_t *texture, const uint8_t *pal,
                                          int rows, unsigned mask, int horand, int fromtile,
                                          uint32_t yoff, int d6_max)
{
#ifdef AB3D_AMIGA
    if(amiga_coarse_profile)amiga_wall_reference_columns+=last-first+1;
#endif
    ColumnClip *prechecked_clip = renderer_wall_clip_for_span(ctx, first, last);
    int width = g_renderer.width, center = renderer_view_center_y();
    RendererPixel *pixels = renderer_active_cw();
    int clip_top = ctx->wall_top_clip >= 0 ? ctx->wall_top_clip : ctx->top_clip;
    int clip_bot = ctx->wall_bot_clip >= 0 ? ctx->wall_bot_clip : ctx->bot_clip;
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    RendererDosWallBatch batch;batch.count=0;batch.ctx=ctx;
    /* A small screen-space bound cannot amortize a new pair palette. */
    batch.enabled=width==320 && (last-first+1)*(clip_bot-clip_top+1)>=8192;
#endif
    int64_t inv_acc = walk->inv_z, tex_acc = walk->texture, bright_acc = walk->brightness;
#ifdef AB3D_AMIGA
    const AmigaWallTexture *decoded=amiga_wall_texture_lookup(texture);
    uint32_t previous_height=0,previous_dy=0;
    unsigned inverse_frac=(uint16_t)walk->inv_z;
    unsigned inverse_frac_step=(uint16_t)walk->inv_z_step;
    int32_t inverse_step=(int32_t)(walk->inv_z_step>>16);
    uint32_t inverse_integer=(uint32_t)(walk->inv_z>>16);
    int32_t narrow_top=top_factor>>5,narrow_bot=bot_factor>>5;
    int32_t end_inverse=(int32_t)((walk->inv_z+walk->inv_z_step*(last-first))>>16);
    int32_t largest_inverse=end_inverse>(int32_t)inverse_integer?end_inverse:(int32_t)inverse_integer;
    bool narrow=false;
    if(!((top_factor|bot_factor)&31)) {
        int64_t a=(int64_t)narrow_top*largest_inverse;
        int64_t b=(int64_t)narrow_bot*largest_inverse;
        narrow=a>=INT32_MIN && a<=INT32_MAX && b>=INT32_MIN && b<=INT32_MAX;
    }
    int64_t top_product=0,bot_product=0,top_delta=0,bot_delta=0;
    if(!narrow) {
        top_product=(int64_t)top_factor*(int32_t)inverse_integer;
        bot_product=(int64_t)bot_factor*(int32_t)inverse_integer;
        top_delta=(int64_t)top_factor*inverse_step;
        bot_delta=(int64_t)bot_factor*inverse_step;
    }
    uint32_t previous_inverse=0;
    int32_t previous_texture_column=0;
    int64_t tex_first=walk->texture>>16;
    int64_t tex_last=(walk->texture+walk->texture_step*(last-first))>>16;
    /* Within these bounds, the preceding quotient times twice the previous
     * inverse depth and the signed remainder both fit in 32 bits. */
    bool reuse_texture=largest_inverse<=0x1000000 &&
        tex_first>=-0x1fffffff && tex_first<=0x1fffffff &&
        tex_last>=-0x1fffffff && tex_last<=0x1fffffff;
#endif
    /* Rejected columns still advance every interpolant. Defer texture/depth
     * divisions and shade selection until projection/clipping accepts a span. */
    for (int x = first; x <= last; x++, inv_acc += walk->inv_z_step,
             tex_acc += walk->texture_step, bright_acc += walk->brightness_step) {
#ifdef AB3D_AMIGA
        int32_t inv_z=(int32_t)inverse_integer;
        int top,bot;
        inverse_frac+=inverse_frac_step;
        unsigned carry=inverse_frac>>16;
        inverse_frac&=65535;
        inverse_integer+=(uint32_t)inverse_step+carry;
        if(narrow) {
            top=renderer_round_shift_away_i32(narrow_top*inv_z,19)+center;
            bot=renderer_round_shift_away_i32(narrow_bot*inv_z,19)+center;
        } else {
            top=renderer_project_round_24(top_product)+center;
            bot=renderer_project_round_24(bot_product)+center;
            top_product+=top_delta;
            bot_product+=bot_delta;
            if(carry) {
                top_product+=top_factor;
                bot_product+=bot_factor;
            }
        }
#else
        int32_t inv_z = (int32_t)(inv_acc >> 16);
        if (inv_z < 1) inv_z = 1;
        int top = renderer_project_round_24((int64_t)top_factor * inv_z) + center;
        int bot = renderer_project_round_24((int64_t)bot_factor * inv_z) + center;
#endif
        if (bot <= top) bot = top + 1;
        int ct = top < clip_top ? clip_top : top;
        int cb = bot > clip_bot ? clip_bot : bot;
        int floor_occluded = 0;
        if (ctx->foreground_floor_occlude_top && ctx->foreground_floor_occlude_top[x] <= cb) {
            int occ = ctx->foreground_floor_occlude_top[x];
            if (occ <= ct) continue;
            cb = occ - 1;
            floor_occluded = 1;
        }
        if (ct > cb) continue;
#ifdef AB3D_AMIGA
        uint32_t depth=amiga_verify_native_walls?
            (16777216u+(uint32_t)inv_z/2)/(uint32_t)inv_z:
            renderer_amiga_wall_z((uint32_t)inv_z);
        if(!depth)depth=1;
        int32_t z=(int32_t)depth;
#else
        int32_t z = (16777216u + (uint32_t)inv_z / 2) / (uint32_t)inv_z;
        if (z < 1) z = 1;
#endif
        int shade = (z >> 7) + (int32_t)(bright_acc >> 32) * 2;
        if (shade < 0) shade = 0;
        if (shade > d6_max) shade = d6_max;
#ifdef AB3D_AMIGA
        int32_t texture_column=previous_texture_column;
        if(reuse_texture && previous_inverse && (uint32_t)inv_z<=previous_inverse*2) {
            int32_t n=(int32_t)(tex_acc>>16);
            int32_t remainder=n-texture_column*inv_z;
            if(remainder<0) {
                if(remainder>=-inv_z)--texture_column;
                else texture_column=renderer_amiga_texture_column(n,inv_z);
            } else if(remainder>=inv_z) {
                if(remainder<inv_z*2)++texture_column;
                else texture_column=renderer_amiga_texture_column(n,inv_z);
            }
        } else texture_column=reuse_texture?renderer_amiga_texture_column((int32_t)(tex_acc>>16),inv_z):renderer_wall_tex_column(tex_acc>>16,inv_z);
        previous_texture_column=texture_column;
        previous_inverse=(uint32_t)inv_z;
        if(amiga_verify_native_walls && texture_column!=renderer_wall_tex_column(tex_acc>>16,inv_z)) {
            fprintf(stderr,"Native wall texture coordinate mismatch at column %d\n",x);
            exit(1);
        }
        int col=(texture_column&horand)+fromtile;
#else
        int col = (renderer_wall_tex_column(tex_acc >> 16, inv_z) & horand) + fromtile;
#endif
#ifdef AB3D_DOS_INDEXED
        const RendererPixel *palette = renderer_indexed_wall_palette(ctx,pal,wall_scale_table[shade]);
#else
        const RendererPixel *palette = (const void *)(pal + wall_scale_table[shade]);
#endif
#ifdef AB3D_AMIGA
        static const uint16_t zero_texel;
        if(amiga_verify_native_walls && decoded && col>=0 &&
           (uint64_t)((unsigned)col/3)*rows+mask>=decoded->words) {
            fprintf(stderr,"Native wall texture column %d exceeds %u words (rows=%d, mask=%u)\n",
                col,decoded->words,rows,mask);
            exit(1);
        }
        const uint8_t *column = col < 0 ? (const uint8_t *)&zero_texel :
            decoded ? amiga_decoded_wall_column(decoded,col,rows) : texture+(col/3)*rows*2;
        unsigned shift = col < 0 ? 0 : (col % 3) * 5;
#else
        static const uint8_t zero_texel;
        const uint8_t *column = col < 0 ? &zero_texel : dos_wall_column(texture,col,rows);
#endif
        unsigned row_mask = col < 0 ? 0 : mask;
#ifdef AB3D_AMIGA
        uint32_t height=(uint32_t)(bot-top);
        if(height!=previous_height) {
            previous_height=height;
            previous_dy=texture_height/height;
        }
        uint32_t dy=previous_dy;
#else
        uint32_t dy = texture_height / (uint32_t)(bot - top);
#endif
        uint32_t y = (uint32_t)(ct - top) * dy + yoff;
        int left = x == first && x > ctx->slice_left;
        int right = x == last && x + 1 < ctx->slice_right;
        RendererPixel *out = pixels + ct * width + x;
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
        DosWallSpan sample={column,y,dy,(int16_t)ct,(int16_t)cb,
            (ct>ctx->top_clip?DOS_WALL_CAP_TOP:0)|(!floor_occluded && cb+1<=ctx->bot_clip?DOS_WALL_CAP_BOTTOM:0)};
        renderer_dos_wall_column_submit(&batch,x,out,&sample,palette,row_mask,left,right);
#else
        uint64_t start = ctx->profile_collect_stats ? SDL_GetPerformanceCounter() : 0;
#ifdef AB3D_AMIGA
        if(decoded) {
            if(amiga_verify_native_walls) {
                uint32_t phase=y;
                for(int row=0;row<=cb-ct;++row,phase+=dy) {
                    uint16_t color=palette[column[(phase>>16)&row_mask]];
                    out[row*width]=color;
                    if(left)out[row*width-1]=color;
                    if(right)out[row*width+1]=color;
                }
            } else if(amiga_rotation_reused) {
                amiga_raster_wall_cached(out,cb-ct+1,width,column,palette,y,dy,row_mask);
                if(left)amiga_raster_wall_cached(out-1,cb-ct+1,width,column,palette,y,dy,row_mask);
                if(right)amiga_raster_wall_cached(out+1,cb-ct+1,width,column,palette,y,dy,row_mask);
            } else {
                amiga_raster_wall_mapped(out,cb-ct+1,width,column,palette,y,dy,row_mask);
                if(left)amiga_raster_wall_decoded(out-1,cb-ct+1,width,column,palette,y,dy,row_mask);
                if(right)amiga_raster_wall_decoded(out+1,cb-ct+1,width,column,palette,y,dy,row_mask);
            }
        } else {
            amiga_raster_wall(out, cb - ct + 1, width, column, palette, y, dy, row_mask, shift);
            if (left) amiga_raster_wall(out - 1, cb - ct + 1, width, column, palette, y, dy, row_mask, shift);
            if (right) amiga_raster_wall(out + 1, cb - ct + 1, width, column, palette, y, dy, row_mask, shift);
        }
#else
        if (left || right)
            dos_raster_wall_edges(out - left, cb - ct + 1, width, column, palette,
                                   y, dy, row_mask, 1 + left + right);
        else dos_raster_wall(out, cb - ct + 1, width, column, palette, y, dy, row_mask);
#endif
        if (ct > ctx->top_clip) out[-width] = out[0];
        if (!floor_occluded && cb + 1 <= ctx->bot_clip)
            pixels[(cb + 1) * width + x] = pixels[cb * width + x];
#endif
        if (ctx->profile_collect_stats) {
            uint64_t count = cb - ct + 1;
#if !defined(AB3D_NATIVE_RGB565) || defined(AB3D_AMIGA)
            ctx->workload_stats.ticks_wall_kernel += SDL_GetPerformanceCounter() - start;
#endif
            ctx->workload_stats.wall_columns++;
            ctx->workload_stats.wall_pixels_core += count;
            ctx->workload_stats.wall_pixels_side_ext += count * (left + right);
            ctx->workload_stats.wall_pixels_cap_ext +=
                (ct > ctx->top_clip) + (!floor_occluded && cb + 1 <= ctx->bot_clip);
        }
        if (ctx->update_column_clip)
            renderer_wall_register_column(ctx, x, ct, cb, z, left, right, prechecked_clip);
    }
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    renderer_dos_wall_batch_flush(&batch);
#endif

}
#endif

#ifdef AB3D_AMIGA
static __attribute__((noinline)) void renderer_amiga_wall_verify_dispatch(RenderSliceContext *ctx,int first,int last,const DosWallInterpolants *walk,
    int32_t top_factor,int32_t bot_factor,uint32_t texture_height,const uint8_t *texture,
    const uint8_t *pal,int rows,unsigned mask,int horand,int fromtile,uint32_t yoff,int d6_max)
{
    bool verify=amiga_verify_native_walls &&
        !amiga_scene_record_clip && g_renderer.clip.top && g_renderer.clip.bot && g_renderer.clip.top2 &&
        g_renderer.clip.bot2 && g_renderer.clip.z && g_renderer.clip.z2;
    int width=g_renderer.width,height=g_renderer.height;
    RendererPixel *target=g_renderer.cw_buffer;
    int verify_left=first>0?first-1:0,verify_right=last<width-1?last+2:width;
    RendererPixel *pixels=NULL;
    uint8_t *before=NULL,*after=NULL;
    if(verify) {
        size_t pixel_bytes=(size_t)width*height*sizeof(RendererPixel);
        size_t clip_bytes=(size_t)width*(4*sizeof(int16_t)+2*sizeof(int32_t));
        size_t bytes=pixel_bytes+2*clip_bytes;
        if(amiga_wall_verify_bytes!=bytes) {
            ab3d_aligned_free(amiga_wall_verify);
            amiga_wall_verify=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,bytes);
            amiga_wall_verify_bytes=bytes;
        }
        if(!amiga_wall_verify){fprintf(stderr,"Native wall verification allocation failed\n");exit(1);}
        pixels=amiga_wall_verify;
        before=(uint8_t *)pixels+pixel_bytes;
        after=before+clip_bytes;
        for(int y=0;y<height;++y)memcpy(pixels+y*width+verify_left,
            target+y*width+verify_left,(verify_right-verify_left)*sizeof *pixels);
        renderer_amiga_verify_clip(before,AMIGA_CLIP_SAVE);
        g_renderer.cw_buffer=pixels;
    }
    bool fast=renderer_amiga_wall_columns(ctx,first,last,walk,top_factor,bot_factor,texture_height,
       texture,pal,rows,mask,horand,fromtile,yoff,d6_max);
    if(verify) {
        g_renderer.cw_buffer=target;
        if(fast) {
            renderer_amiga_verify_clip(after,AMIGA_CLIP_SAVE);
            renderer_amiga_verify_clip(before,AMIGA_CLIP_RESTORE);
        } else verify=false;
    }
    if(fast && !verify)return;
    renderer_wall_native_columns_reference(ctx,first,last,walk,top_factor,bot_factor,texture_height,texture,pal,rows,mask,horand,fromtile,yoff,d6_max);
    if(verify) {
        for(int y=0;y<height;++y)if(memcmp(pixels+y*width+verify_left,
            target+y*width+verify_left,(verify_right-verify_left)*sizeof *pixels)) {
            fprintf(stderr,"Native wall pixel mismatch at row %d, columns %d-%d\n",y,first,last);exit(1);
        }
        if(!renderer_amiga_verify_clip(after,AMIGA_CLIP_COMPARE)) {
            fprintf(stderr,"Native wall clip mismatch, columns %d-%d\n",first,last);exit(1);
        }
        ++amiga_wall_verified;
    }
 }
#endif

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
static inline void renderer_wall_native_columns(RenderSliceContext *ctx,int first,int last,const DosWallInterpolants *walk,
    int32_t top_factor,int32_t bot_factor,uint32_t texture_height,const uint8_t *texture,
    const uint8_t *pal,int rows,unsigned mask,int horand,int fromtile,uint32_t yoff,int d6_max)
{
#ifdef AB3D_AMIGA
    if(amiga_verify_native_walls) {
        renderer_amiga_wall_verify_dispatch(ctx,first,last,walk,top_factor,bot_factor,texture_height,texture,pal,rows,mask,horand,fromtile,yoff,d6_max);
        return;
    }
    if(renderer_amiga_wall_columns(ctx,first,last,walk,top_factor,bot_factor,texture_height,texture,pal,rows,mask,horand,fromtile,yoff,d6_max))return;
#endif
    renderer_wall_native_columns_reference(ctx,first,last,walk,top_factor,bot_factor,texture_height,texture,pal,rows,mask,horand,fromtile,yoff,d6_max);
}
#endif

/* -----------------------------------------------------------------------
 * Wall rendering — one entry per wall segment (not per screen column).
 *
 * Translated from WallRoutine3.ChipMem.s ScreenWallstripdraw / walldraw.
 * Perspective-correct 1/z and tex/z interpolation runs in the outer loop;
 * each column runs the vertical strip raster (formerly draw_wall_column).
 * ----------------------------------------------------------------------- */
#ifdef AB3D_AMIGA
/* Diagnostic long division in 32-bit pieces. Keep the reference independent
 * of the optimized quotient and the compiler's wide division routines. */
static bool renderer_amiga_wall_quotient_matches(int64_t numerator,uint32_t divisor,int64_t actual)
{
    uint64_t magnitude=numerator<0?0u-(uint64_t)numerator:(uint64_t)numerator;
    uint32_t high=magnitude>>32,low=(uint32_t)magnitude;
    uint32_t quotient_high=high/divisor,remainder=high%divisor,quotient_low=0;
    for(unsigned bit=32;bit;--bit) {
        remainder=(remainder<<1)|(low>>31);
        low<<=1;
        quotient_low<<=1;
        if(remainder>=divisor) {
            remainder-=divisor;
            ++quotient_low;
        }
    }
    uint64_t expected=((uint64_t)quotient_high<<32)|quotient_low;
    if(numerator<0)expected=0u-expected;
    return (uint64_t)actual==expected;
}

static inline int64_t renderer_amiga_wall_step(int64_t delta,int32_t columns)
{
    if(delta>=INT32_MIN && delta<=INT32_MAX && columns>0 && columns<=32767) {
        int32_t q=(int32_t)delta,rem;
        __asm__("divsl.l %2,%1:%0" : "+&d"(q),"=&d"(rem) : "dm"(columns) : "cc");
        int64_t step=(int64_t)q*65536+(rem*65536)/columns;
        if(amiga_verify_native_walls && !renderer_amiga_wall_quotient_matches(delta*65536,(uint32_t)columns,step)) {
            fprintf(stderr,"Native wall interpolation step mismatch\n");
            exit(1);
        }
        return step;
    }
    return renderer_divide_i64_i32(delta*65536,columns);
}
#endif
static void draw_wall_rasterize_segment(
    RenderSliceContext *ctx,
    int draw_start, int draw_end, int scr_x1, int span,
    int64_t inv_z1_fp, int64_t inv_z_delta_fp,
    int64_t tex_over_z1_fp, int64_t tex_over_z_delta_fp,
    int32_t left_brightness, int32_t bright_delta,
    int16_t top, int16_t bot,
    const uint8_t *texture,
    uint8_t valand, uint8_t valshift, int16_t horand,
    int32_t texture_yoff_fp, int16_t fromtile,
    int16_t tex_id, int32_t texture_span_fp,
    int16_t d6_max)
{
    const int profile_collect_stats = (ctx && ctx->profile_collect_stats);

    uint8_t * AB3D_RESTRICT buf = renderer_active_buf();
    uint32_t * AB3D_RESTRICT rgb = renderer_active_rgb();
    RendererPixel * AB3D_RESTRICT cw = renderer_active_cw();
    if (!ctx) return;
    if ((RENDER_TAGS_ENABLED && !buf) || !cw || (g_renderer_rgb_raster_expand && !rgb)) return;

    const int expand = g_renderer_rgb_raster_expand;
    const int width = g_renderer.width;
    const int height = g_renderer.height;
    const size_t wstride = (size_t)width;
    const size_t cw_step_y = renderer_cw_step_y(width);
    const size_t cw_step_x = renderer_cw_step_x(height);
    const int32_t proj_y_scale = g_renderer.proj_y_scale;
    const int center_y = renderer_view_center_y();

    if (d6_max < 0) d6_max = 0;
    if (d6_max > 64) d6_max = 64;

    /* --- Hoisted constants (invariant across all columns) --- */
    const int effective_top = (ctx->wall_top_clip >= 0) ? (int)ctx->wall_top_clip : (int)ctx->top_clip;
    const int effective_bot = (ctx->wall_bot_clip >= 0) ? (int)ctx->wall_bot_clip : (int)ctx->bot_clip;
    const int top_clip_val = (int)ctx->top_clip;
    const int bot_clip_val = (int)ctx->bot_clip;
    const int update_column_clip = (ctx->update_column_clip != 0);
    const int16_t *foreground_floor_occlude_top = ctx->foreground_floor_occlude_top;
    const int pick_capture_active = (g_pick_capture_active != 0);

    /* Precompute projection factors: top/bot * proj_y_scale * RENDER_SCALE */
    const int64_t top_proj = (int64_t)top * (int64_t)proj_y_scale * (int64_t)RENDER_SCALE;
    const int64_t bot_proj = (int64_t)bot * (int64_t)proj_y_scale * (int64_t)RENDER_SCALE;

    /* Precompute texture height constants */
    const int rows = 1 << valshift;
    int64_t h_shifted = texture_span_fp;
    if (h_shifted < 1) h_shifted = 1LL << 16;
    if (tex_id == SWITCHES_WALL_TEX_ID) h_shifted = (int64_t)rows << 16;
    else if (rows < 64 && h_shifted < (64LL << 16)) h_shifted = 64LL << 16;
    const int32_t yoff_base_fp = (int32_t)((uint32_t)texture_yoff_fp &
                                         (((uint32_t)valand << 16) | 0xFFFFu));

    const uint8_t *pal = ctx->cur_wall_pal;
    const int has_tex_pal = (texture != NULL && pal != NULL);

    /* --- Endpoint-anchored interpolation ---
     * Compute start/end from the full line equation, then walk with extra fractional precision.
     * This keeps motion stable while preserving accurate segment endpoints when clipping shifts. */
    enum { INTERP_SUB_BITS = 16 };
    const int64_t start_col = (int64_t)(draw_start - scr_x1);
    const int64_t end_col = (int64_t)(draw_end - scr_x1);
    const int64_t draw_cols = end_col - start_col;

    const int64_t inv_z_start = inv_z1_fp + renderer_wall_interpolate_delta(inv_z_delta_fp, (int32_t)start_col, span);
    const int64_t inv_z_end = inv_z1_fp + renderer_wall_interpolate_delta(inv_z_delta_fp, (int32_t)end_col, span);
    const int64_t tex_z_start = tex_over_z1_fp + renderer_wall_interpolate_delta(tex_over_z_delta_fp, (int32_t)start_col, span);
    const int64_t tex_z_end = tex_over_z1_fp + renderer_wall_interpolate_delta(tex_over_z_delta_fp, (int32_t)end_col, span);
    const int64_t bright_start_fp = ((int64_t)left_brightness << 16) +
                                    renderer_wall_interpolate_delta(((int64_t)bright_delta << 16), (int32_t)start_col, span);
    const int64_t bright_end_fp = ((int64_t)left_brightness << 16) +
                                  renderer_wall_interpolate_delta(((int64_t)bright_delta << 16), (int32_t)end_col, span);

    int64_t inv_z_acc = inv_z_start << INTERP_SUB_BITS;
    int64_t tex_z_acc = tex_z_start << INTERP_SUB_BITS;
    int64_t bright_acc = bright_start_fp << INTERP_SUB_BITS;
    int64_t inv_z_step_acc = 0;
    int64_t tex_z_step_acc = 0;
    int64_t bright_step_acc = 0;
#ifdef AB3D_AMIGA
    if (draw_cols > 0) {
        if (inv_z_end != inv_z_start)
            inv_z_step_acc = renderer_amiga_wall_step(inv_z_end-inv_z_start,(int32_t)draw_cols);
        if (tex_z_end != tex_z_start)
            tex_z_step_acc = renderer_amiga_wall_step(tex_z_end-tex_z_start,(int32_t)draw_cols);
        if (bright_end_fp != bright_start_fp)
            bright_step_acc = renderer_amiga_wall_step(bright_end_fp-bright_start_fp,(int32_t)draw_cols);
    }
#else
    if (draw_cols > 0) {
        if (inv_z_end != inv_z_start)
            inv_z_step_acc = renderer_divide_i64_i32((inv_z_end - inv_z_start) << INTERP_SUB_BITS, (int32_t)draw_cols);
        if (tex_z_end != tex_z_start)
            tex_z_step_acc = renderer_divide_i64_i32((tex_z_end - tex_z_start) << INTERP_SUB_BITS, (int32_t)draw_cols);
        if (bright_end_fp != bright_start_fp)
            bright_step_acc = renderer_divide_i64_i32((bright_end_fp - bright_start_fp) << INTERP_SUB_BITS, (int32_t)draw_cols);
    }
#endif

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    if (!ctx->transparent_wall && !inv_z_step_acc && has_tex_pal && !foreground_floor_occlude_top && !pick_capture_active) {
        renderer_wall_flat_rows(ctx, draw_start, draw_end, (int32_t)inv_z_start,
                                 tex_z_acc, tex_z_step_acc, bright_acc, bright_step_acc,
                                 top_proj, bot_proj, h_shifted, texture, pal, rows, valand,
                                 horand, fromtile, yoff_base_fp, d6_max);
        return;
    }
#endif
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    if (!ctx->transparent_wall && has_tex_pal && !pick_capture_active &&
        top_proj >= INT32_MIN && top_proj <= INT32_MAX &&
        bot_proj >= INT32_MIN && bot_proj <= INT32_MAX && h_shifted <= UINT32_MAX &&
        inv_z_start >= 1 && inv_z_end >= 1 && inv_z_start <= INT32_MAX && inv_z_end <= INT32_MAX) {
        DosWallInterpolants walk = {inv_z_acc, tex_z_acc, bright_acc,
            inv_z_step_acc, tex_z_step_acc, bright_step_acc};
        renderer_wall_native_columns(ctx, draw_start, draw_end, &walk,
            (int32_t)top_proj, (int32_t)bot_proj, (uint32_t)h_shifted,
            texture, pal, rows, valand, horand, fromtile, yoff_base_fp, d6_max);
        return;
    }
#endif

    for (int screen_x = draw_start; screen_x <= draw_end; screen_x++) {
        int64_t inv_z_fp = inv_z_acc >> INTERP_SUB_BITS;
        if (inv_z_fp <= 0) inv_z_fp = 1;

        const uint32_t inv_z_u = (uint32_t)inv_z_fp;
        int32_t col_z = (int32_t)((16777216u + inv_z_u / 2u) / inv_z_u);
        if (col_z < 1) col_z = 1;

        int32_t wall_bright = (int32_t)(bright_acc >> (16 + INTERP_SUB_BITS));
        int amiga_d6 = (col_z >> 7) + (wall_bright * 2);
        if (amiga_d6 < 0) amiga_d6 = 0;
        if (amiga_d6 > d6_max) amiga_d6 = d6_max;

        int64_t tnum = top_proj * inv_z_fp;
        int64_t bnum = bot_proj * inv_z_fp;
        int y_top_scr = renderer_project_round_24(tnum) + center_y;
        int y_bot_scr = renderer_project_round_24(bnum) + center_y;

        /* Texture column via perspective divide */
        int tex_col = (renderer_wall_tex_column(tex_z_acc >> INTERP_SUB_BITS,
                                                (int32_t)inv_z_fp) & horand) + fromtile;

        /* Step interpolators */
        inv_z_acc += inv_z_step_acc;
        tex_z_acc += tex_z_step_acc;
        bright_acc += bright_step_acc;

        const int x = screen_x;

        int yt = y_top_scr, yb = y_bot_scr;
        if (yb <= yt) yb = yt + 1;
        int ct = (yt < effective_top) ? effective_top : yt;
        int cb = (yb > effective_bot) ? effective_bot : yb;
        int floor_occluded_bot = 0;
        if (foreground_floor_occlude_top) {
            int occ_top = (int)foreground_floor_occlude_top[x];
            if (occ_top <= cb) {
                if (occ_top <= ct) continue;
                cb = occ_top - 1;
                floor_occluded_bot = 1;
            }
        }
        if (ct > cb) continue;

        /* Palette cache */
        uint16_t lut_block_off = wall_scale_table[amiga_d6];
        uint32_t fallback_rgb = 0;
        uint16_t fallback_cw = 0;
        if (has_tex_pal) {
#if !(defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)) && !defined(AB3D_AMIGA)
            if (!ctx->wall_cache_valid || ctx->wall_cache_pal != pal || ctx->wall_cache_block_off != lut_block_off) {
                for (int ti = 0; ti < 32; ti++) {
                    int lut_off = lut_block_off + ti * 2;
                    uint16_t c12 = ((uint16_t)pal[lut_off] << 8) | pal[lut_off + 1];
                    ctx->wall_cache_cw[ti] = renderer_pixel_from_c12(c12);
                    if (g_renderer_rgb_raster_expand)
                        ctx->wall_cache_rgb[ti] = amiga12_to_argb(c12);
                }
                ctx->wall_cache_pal = pal;
                ctx->wall_cache_block_off = lut_block_off;
                ctx->wall_cache_valid = 1;
            }
#endif
        } else {
            int gray = (64 - amiga_d6) * 255 / 64;
            if (gray < 0)   gray = 0;
            if (gray > 255) gray = 255;
            fallback_rgb = RENDER_RGB_RASTER_PIXEL(((uint32_t)gray << 16) | ((uint32_t)gray << 8) | (uint32_t)gray);
            fallback_cw = argb_to_amiga12(fallback_rgb);
        }

        /* Texture addressing */
        int strip_index = tex_col / 3;
        int pack_mode   = tex_col % 3;
        int strip_offset = strip_index << (valshift + 1);
        const uint8_t pack_shift = (uint8_t)(pack_mode * 5);

        int wall_pixels = yb - y_top_scr;
        if (wall_pixels < 1) wall_pixels = 1;
        int32_t tex_step = (int32_t)renderer_divide_i64_i32(h_shifted, wall_pixels);
        int32_t tex_y = (ct - y_top_scr) * tex_step + yoff_base_fp;

        if (ctx->transparent_wall && has_tex_pal && strip_offset >= 0 && (unsigned)pack_mode < 3u) {
            /* WallRoutine3.ChipMem.s ScreenWallstripdrawthru PACK0/1/2:
             * packed texel zero leaves the destination untouched. Do not
             * extend coverage across holes or mark them as picked geometry. */
            const uint8_t *strip = texture + strip_offset;
#if (defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)) || defined(AB3D_AMIGA)
            const RendererPixel *palette = (const RendererPixel *)(const void *)(pal + lut_block_off);
#else
            const RendererPixel *palette = ctx->wall_cache_cw;
#endif
            int run = -1;
            for (int y = ct; y <= cb; ++y) {
                const int row = ((int)(tex_y >> 16) & valand) * 2;
                const uint16_t packed = ((uint16_t)strip[row] << 8) | strip[row + 1];
                const unsigned texel = (packed >> pack_shift) & 31u;
                if (texel) {
                    const size_t at = renderer_cw_index_xy(x, y, width, height);
                    RENDER_TAG_STORE(buf[(size_t)y * wstride + x], 2);
                    cw[at] = palette[texel];
                    if (expand) rgb[(size_t)y * wstride + x] = ctx->wall_cache_rgb[texel];
                    if (run < 0) run = y;
                } else if (run >= 0) {
                    if (pick_capture_active) renderer_pick_mark_wall_column(ctx, x, run, y - 1, 0, 0, 0, 0);
                    run = -1;
                }
                tex_y += tex_step;
            }
            if (run >= 0 && pick_capture_active) renderer_pick_mark_wall_column(ctx, x, run, cb, 0, 0, 0, 0);
            continue;
        }

        /* Edge extension only on segment boundary columns.  Interior columns
         * of the same segment are consecutive, so the ±1 extension from one
         * column is immediately overwritten by the adjacent column's center
         * pixel — pure redundant overdraw (~67% of wall pixel writes). */
        const int do_ext_l = (screen_x == draw_start) && (x > ctx->slice_left);
        const int do_ext_r = (screen_x == draw_end) && (x + 1 < ctx->slice_right);

        if (profile_collect_stats) {
            uint64_t run = (uint64_t)(cb - ct + 1);
            ctx->workload_stats.wall_columns++;
            ctx->workload_stats.wall_pixels_core += run;
            if (do_ext_l) ctx->workload_stats.wall_pixels_side_ext += run;
            if (do_ext_r) ctx->workload_stats.wall_pixels_side_ext += run;
            if (ct > top_clip_val) ctx->workload_stats.wall_pixels_cap_ext++;
            if (!floor_occluded_bot && cb + 1 <= bot_clip_val) ctx->workload_stats.wall_pixels_cap_ext++;
        }

        size_t pix = (size_t)ct * wstride + (size_t)x;
        size_t pix_cw = renderer_cw_index_xy(x, ct, width, height);

        /* ---- Main vertical raster with merged horizontal edge extension ----
         * Textured loops are 4-way specialized on the column-constant
         * (do_ext_l, do_ext_r) pair so the compiler eliminates dead extension
         * writes instead of branching every pixel.  Write prefetches hide the
         * vertical-stride cache misses inherent to column-major rasterization. */
#define WALL_PF_DIST 8
        if (has_tex_pal && strip_offset >= 0) {
            const uint8_t *tex_strip = texture + strip_offset;
#if (defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)) || defined(AB3D_AMIGA)
            const RendererPixel *cache_cw = (const RendererPixel *)(const void *)(pal + lut_block_off);
#else
            const RendererPixel *cache_cw = ctx->wall_cache_cw;
#endif
            const uint32_t *cache_rgb = ctx->wall_cache_rgb;

#if defined(AB3D_DOS) && (defined(AB3D_NATIVE_RGB565) || defined(AB3D_DOS_INDEXED))
            static const uint8_t zero_texel = 0;
            const uint8_t *column = tex_col >= 0
                ? dos_wall_column(texture,tex_col,rows) : &zero_texel;
            unsigned row_mask = tex_col >= 0 ? valand : 0;
            uint64_t kernel_start = profile_collect_stats ? SDL_GetPerformanceCounter() : 0;
            dos_raster_wall(cw + pix_cw, cb - ct + 1, cw_step_y, column, cache_cw,
                            tex_y, tex_step, row_mask);
            if (do_ext_l)
                dos_raster_wall(cw + pix_cw - cw_step_x, cb - ct + 1, cw_step_y,
                                column, cache_cw, tex_y, tex_step, row_mask);
            if (do_ext_r)
                dos_raster_wall(cw + pix_cw + cw_step_x, cb - ct + 1, cw_step_y,
                                column, cache_cw, tex_y, tex_step, row_mask);
            if (profile_collect_stats)
                ctx->workload_stats.ticks_wall_kernel += SDL_GetPerformanceCounter() - kernel_start;
#elif defined(AB3D_AMIGA)
            if ((unsigned)pack_mode < 3u) {
                amiga_raster_wall(cw + pix_cw, cb - ct + 1, cw_step_y,
                                  tex_strip, cache_cw, tex_y, tex_step, valand, pack_shift);
                if (do_ext_l)
                    amiga_raster_wall(cw + pix_cw - cw_step_x, cb - ct + 1, cw_step_y,
                                      tex_strip, cache_cw, tex_y, tex_step, valand, pack_shift);
                if (do_ext_r)
                    amiga_raster_wall(cw + pix_cw + cw_step_x, cb - ct + 1, cw_step_y,
                                      tex_strip, cache_cw, tex_y, tex_step, valand, pack_shift);
            }
#else
            /* Dominant wall path: no RGB expand, no side extension. Keep loop body minimal. */
            if (!expand && !do_ext_l && !do_ext_r && (unsigned)pack_mode < 3u) {
                size_t pix_hot = pix;
                size_t pix_hot_cw = pix_cw;
                size_t pf_hot = pix_hot + (size_t)wstride * WALL_PF_DIST;
                int32_t tex_y_hot = tex_y;
                const int hot_count = cb - ct + 1;
                const int do_pf_hot = (hot_count > WALL_PF_DIST);

#define WALL_TEX_HOT_ROW(SHIFT_) \
    do { \
        int ra_ = ((int)(tex_y_hot >> 16) & valand) << 1; \
        uint16_t w_ = ((uint16_t)tex_strip[ra_] << 8) | tex_strip[ra_ + 1]; \
        uint8_t t_ = (uint8_t)((w_ >> (SHIFT_)) & 31u); \
        RENDER_TAG_STORE(buf[pix_hot], 2); \
        AB3D_NT_STORE_PIXEL(&cw[pix_hot_cw], cache_cw[t_]); \
        pix_hot += wstride; \
        pix_hot_cw += cw_step_y; \
        pf_hot += wstride; \
        tex_y_hot += tex_step; \
    } while (0)

                switch (pack_mode) {
                    case 0:
                        if (do_pf_hot) {
                            int i = 0;
                            for (; i + 3 < hot_count; i += 4) {
                                RENDER_TAG_PREFETCH(&buf[pf_hot]);
                                WALL_TEX_HOT_ROW(0);
                                WALL_TEX_HOT_ROW(0);
                                WALL_TEX_HOT_ROW(0);
                                WALL_TEX_HOT_ROW(0);
                            }
                            for (; i < hot_count; i++) {
                                WALL_TEX_HOT_ROW(0);
                            }
                        } else {
                            for (int i = 0; i < hot_count; i++) {
                                WALL_TEX_HOT_ROW(0);
                            }
                        }
                        break;
                    case 1:
                        if (do_pf_hot) {
                            int i = 0;
                            for (; i + 3 < hot_count; i += 4) {
                                RENDER_TAG_PREFETCH(&buf[pf_hot]);
                                WALL_TEX_HOT_ROW(5);
                                WALL_TEX_HOT_ROW(5);
                                WALL_TEX_HOT_ROW(5);
                                WALL_TEX_HOT_ROW(5);
                            }
                            for (; i < hot_count; i++) {
                                WALL_TEX_HOT_ROW(5);
                            }
                        } else {
                            for (int i = 0; i < hot_count; i++) {
                                WALL_TEX_HOT_ROW(5);
                            }
                        }
                        break;
                    default: /* pack_mode == 2 */
                        if (do_pf_hot) {
                            int i = 0;
                            for (; i + 3 < hot_count; i += 4) {
                                RENDER_TAG_PREFETCH(&buf[pf_hot]);
                                WALL_TEX_HOT_ROW(10);
                                WALL_TEX_HOT_ROW(10);
                                WALL_TEX_HOT_ROW(10);
                                WALL_TEX_HOT_ROW(10);
                            }
                            for (; i < hot_count; i++) {
                                WALL_TEX_HOT_ROW(10);
                            }
                        } else {
                            for (int i = 0; i < hot_count; i++) {
                                WALL_TEX_HOT_ROW(10);
                            }
                        }
                        break;
                }
#undef WALL_TEX_HOT_ROW

                pix = pix_hot;
                pix_cw = pix_hot_cw;
                tex_y = tex_y_hot;
            } else if (expand) {
#define WALL_TEX_E(EL, ER) \
    do { for (int y_ = ct; y_ <= cb; y_++) { \
        RENDER_TAG_PREFETCH(&buf[pix + (size_t)wstride * WALL_PF_DIST]); \
        if(rgb)AB3D_PREFETCH_WRITE(&rgb[pix + (size_t)wstride * WALL_PF_DIST]); \
        int ra_ = ((int)(tex_y >> 16) & valand) << 1; \
        uint16_t w_ = ((uint16_t)tex_strip[ra_] << 8) | tex_strip[ra_ + 1]; \
        uint8_t t_ = (uint8_t)((w_ >> pack_shift) & 31u); \
        uint16_t cv_ = cache_cw[t_]; uint32_t rv_ = cache_rgb[t_]; \
        RENDER_TAG_STORE(buf[pix], 2); AB3D_NT_STORE_PIXEL(&cw[pix_cw], cv_); rgb[pix] = rv_; \
        if (EL) { RENDER_TAG_STORE(buf[pix - 1], 2); cw[pix_cw - cw_step_x] = cv_; rgb[pix - 1] = rv_; } \
        if (ER) { RENDER_TAG_STORE(buf[pix + 1], 2); cw[pix_cw + cw_step_x] = cv_; rgb[pix + 1] = rv_; } \
        pix += wstride; pix_cw += cw_step_y; tex_y += tex_step; \
    } } while (0)
                if      ( do_ext_l &&  do_ext_r) WALL_TEX_E(1, 1);
                else if ( do_ext_l             ) WALL_TEX_E(1, 0);
                else if (              do_ext_r) WALL_TEX_E(0, 1);
                else                             WALL_TEX_E(0, 0);
#undef WALL_TEX_E
            } else {
#define WALL_TEX_C(EL, ER) \
    do { for (int y_ = ct; y_ <= cb; y_++) { \
        RENDER_TAG_PREFETCH(&buf[pix + (size_t)wstride * WALL_PF_DIST]); \
        int ra_ = ((int)(tex_y >> 16) & valand) << 1; \
        uint16_t w_ = ((uint16_t)tex_strip[ra_] << 8) | tex_strip[ra_ + 1]; \
        uint8_t t_ = (uint8_t)((w_ >> pack_shift) & 31u); \
        uint16_t cv_ = cache_cw[t_]; \
        RENDER_TAG_STORE(buf[pix], 2); AB3D_NT_STORE_PIXEL(&cw[pix_cw], cv_); \
        if (EL) { RENDER_TAG_STORE(buf[pix - 1], 2); cw[pix_cw - cw_step_x] = cv_; } \
        if (ER) { RENDER_TAG_STORE(buf[pix + 1], 2); cw[pix_cw + cw_step_x] = cv_; } \
        pix += wstride; pix_cw += cw_step_y; tex_y += tex_step; \
    } } while (0)
                if      ( do_ext_l &&  do_ext_r) WALL_TEX_C(1, 1);
                else if ( do_ext_l             ) WALL_TEX_C(1, 0);
                else if (              do_ext_r) WALL_TEX_C(0, 1);
                else                             WALL_TEX_C(0, 0);
#undef WALL_TEX_C
            }
#endif
        } else if (has_tex_pal) {
            uint16_t cw0 = renderer_pixel_from_palette(pal + lut_block_off);
            uint32_t rgb0 = ctx->wall_cache_rgb[0];
            if (expand) {
                for (int y = ct; y <= cb; y++) {
                    RENDER_TAG_PREFETCH(&buf[pix + (size_t)wstride * WALL_PF_DIST]);
                    if(rgb)AB3D_PREFETCH_WRITE(&rgb[pix + (size_t)wstride * WALL_PF_DIST]);
                    RENDER_TAG_STORE(buf[pix], 2); AB3D_NT_STORE_PIXEL(&cw[pix_cw], cw0); rgb[pix] = rgb0;
                    if (do_ext_l) { RENDER_TAG_STORE(buf[pix - 1], 2); cw[pix_cw - cw_step_x] = cw0; rgb[pix - 1] = rgb0; }
                    if (do_ext_r) { RENDER_TAG_STORE(buf[pix + 1], 2); cw[pix_cw + cw_step_x] = cw0; rgb[pix + 1] = rgb0; }
                    pix += wstride;
                    pix_cw += cw_step_y;
                }
            } else {
                for (int y = ct; y <= cb; y++) {
                    RENDER_TAG_PREFETCH(&buf[pix + (size_t)wstride * WALL_PF_DIST]);
                    RENDER_TAG_STORE(buf[pix], 2); AB3D_NT_STORE_PIXEL(&cw[pix_cw], cw0);
                    if (do_ext_l) { RENDER_TAG_STORE(buf[pix - 1], 2); cw[pix_cw - cw_step_x] = cw0; }
                    if (do_ext_r) { RENDER_TAG_STORE(buf[pix + 1], 2); cw[pix_cw + cw_step_x] = cw0; }
                    pix += wstride;
                    pix_cw += cw_step_y;
                }
            }
        } else {
            if (expand) {
                for (int y = ct; y <= cb; y++) {
                    RENDER_TAG_PREFETCH(&buf[pix + (size_t)wstride * WALL_PF_DIST]);
                    if(rgb)AB3D_PREFETCH_WRITE(&rgb[pix + (size_t)wstride * WALL_PF_DIST]);
                    RENDER_TAG_STORE(buf[pix], 2); rgb[pix] = fallback_rgb; AB3D_NT_STORE_PIXEL(&cw[pix_cw], fallback_cw);
                    if (do_ext_l) { RENDER_TAG_STORE(buf[pix - 1], 2); rgb[pix - 1] = fallback_rgb; cw[pix_cw - cw_step_x] = fallback_cw; }
                    if (do_ext_r) { RENDER_TAG_STORE(buf[pix + 1], 2); rgb[pix + 1] = fallback_rgb; cw[pix_cw + cw_step_x] = fallback_cw; }
                    pix += wstride;
                    pix_cw += cw_step_y;
                }
            } else {
                for (int y = ct; y <= cb; y++) {
                    RENDER_TAG_PREFETCH(&buf[pix + (size_t)wstride * WALL_PF_DIST]);
                    RENDER_TAG_STORE(buf[pix], 2); AB3D_NT_STORE_PIXEL(&cw[pix_cw], fallback_cw);
                    if (do_ext_l) { RENDER_TAG_STORE(buf[pix - 1], 2); cw[pix_cw - cw_step_x] = fallback_cw; }
                    if (do_ext_r) { RENDER_TAG_STORE(buf[pix + 1], 2); cw[pix_cw + cw_step_x] = fallback_cw; }
                    pix += wstride;
                    pix_cw += cw_step_y;
                }
            }
        }
#undef WALL_PF_DIST

        /* Vertical edge extension (one row above/below) */
        {
            size_t first_pix = (size_t)ct * wstride + (size_t)x;
            size_t last_pix  = (size_t)cb * wstride + (size_t)x;
            size_t first_pix_cw = renderer_cw_index_xy(x, ct, width, height);
            size_t last_pix_cw  = renderer_cw_index_xy(x, cb, width, height);
            if (ct > top_clip_val) {
                size_t up = first_pix - wstride;
                RENDER_TAG_STORE(buf[up], 2);
                cw[first_pix_cw - cw_step_y] = cw[first_pix_cw];
                if (expand) rgb[up] = rgb[first_pix];
            }
            if (!floor_occluded_bot && cb + 1 <= bot_clip_val) {
                size_t dn = last_pix + wstride;
                RENDER_TAG_STORE(buf[dn], 2);
                cw[last_pix_cw + cw_step_y] = cw[last_pix_cw];
                if (expand) rgb[dn] = rgb[last_pix];
            }
        }
        if (pick_capture_active) {
            renderer_pick_mark_wall_column(ctx, x, ct, cb,
                                           do_ext_l, do_ext_r,
                                           (ct > top_clip_val),
                                           (!floor_occluded_bot && (cb + 1 <= bot_clip_val)));
        }

        /* Column clip update.
         * Register real wall geometry at x unconditionally.
         *
         * For extension pixels at x+/-1, add clip spans only when neighboring
         * columns already contain overlapping wall spans. This preserves seam
         * occlusion while avoiding phantom occluders at stepped boundaries. */
        if (update_column_clip) {
            renderer_wall_register_column(ctx, x, ct, cb, col_z, do_ext_l, do_ext_r, NULL);
        }
    }
}

/* -----------------------------------------------------------------------
 * Draw a wall segment between two rotated endpoints
 *
 * Translated from WallRoutine3.ChipMem.s walldraw/screendivide.
 *
 * Takes two endpoints in view space, projects them, and draws
 * columns from left to right with perspective-correct texturing.
 * ----------------------------------------------------------------------- */
#ifdef AB3D_AMIGA
/* A WallRoutine3 endpoint uses 2^32/z for inverse depth and tex*2^32/z.
 * The former fits in 32 bits after near clipping. Divide UINT32_MAX and
 * account for its missing unit, then reuse the remainder for texture Z. */
static inline AmigaWallReciprocal renderer_amiga_wall_reciprocal(uint32_t z)
{
    uint32_t q=UINT32_MAX/z;
    uint32_t rem=UINT32_MAX-q*z;
    if(rem==z-1)return (AmigaWallReciprocal){q+1,0};
    return (AmigaWallReciprocal){q,rem+1};
}
static AmigaWallReciprocal renderer_amiga_wall_endpoint(int point,int32_t z)
{
    RendererState *r=&g_renderer;
    if(point>=0 && point<MAX_POINTS && g_dos_level_projection_active &&
       r->rotate_stamp && r->rotated_stamp[point]==r->rotate_stamp && r->rotated[point].z==z) {
        if(amiga_point_reciprocal_frame[point]!=r->rotate_stamp) {
            amiga_point_reciprocal_frame[point]=r->rotate_stamp;
            amiga_point_reciprocal[point]=renderer_amiga_wall_reciprocal((uint32_t)z);
        }
        return amiga_point_reciprocal[point];
    }
    return renderer_amiga_wall_reciprocal((uint32_t)z);
}
static inline int64_t renderer_amiga_wall_texture_z(int16_t tex,int32_t z,AmigaWallReciprocal reciprocal)
{
    if(!tex)return 0;
    /* Exact reciprocals, including the clipped near-plane endpoint, need
     * only a product. Keep the full signed texture numerator when the
     * product exceeds 32 bits. */
    if(!reciprocal.remainder)return (int64_t)tex*reciprocal.inverse;
    unsigned magnitude=tex<0?-(int32_t)tex:tex;
    if(magnitude==1)return tex<0?-(int32_t)reciprocal.inverse:(int32_t)reciprocal.inverse;
    if(magnitude<=1024 && reciprocal.inverse<=0x1fffff && reciprocal.remainder<=0x3fffff) {
        uint32_t value=magnitude*reciprocal.inverse + magnitude*reciprocal.remainder/(uint32_t)z;
        return tex<0?-(int32_t)value:(int32_t)value;
    }
    /* For a wide texture coordinate, extend the already computed inverse
     * and divide only its residual product. The latter's quotient always
     * fits the original 16-bit texture coordinate. */
    uint64_t residual=(uint64_t)magnitude*reciprocal.remainder;
    uint32_t high=(uint32_t)(residual>>32),low=(uint32_t)residual;
    uint32_t fraction=high?renderer_amiga_divide_low(high,low,(uint32_t)z):low/(uint32_t)z;
    uint64_t value=(uint64_t)magnitude*reciprocal.inverse+fraction;
    return tex<0?-(int64_t)value:(int64_t)value;
}
#endif

static void renderer_draw_wall_ctx(RenderSliceContext *ctx,
                                   int32_t x1, int32_t z1, int32_t x2, int32_t z2,
                                   int point1,int point2,
                                   int16_t top, int16_t bot,
                                   const uint8_t *texture, int16_t tex_start,
                                   int16_t tex_end, int16_t left_brightness, int16_t right_brightness,
                                   uint8_t valand, uint8_t valshift, int16_t horand,
                                   int32_t texture_yoff_fp, int16_t fromtile,
                                   int16_t tex_id, int32_t texture_span_fp,
                                   int16_t d6_max)
{
#ifndef AB3D_AMIGA
    (void)point1;(void)point2;
#endif
    /* Both behind camera - skip */
    if (z1 <= 0 && z2 <= 0) return;

    /* Clip to near plane */
    int32_t cx1 = x1, cz1 = z1;
    int32_t cx2 = x2, cz2 = z2;
    int16_t ct1 = tex_start, ct2 = tex_end;

    /* Z values are 24.8 fixed-point; near plane = 1 in world units = ROT_Z_ONE in fp. */
    const int32_t NEAR_PLANE = ROT_Z_FROM_INT(1);
    
    if (cz1 < NEAR_PLANE) {
        int32_t dz = cz2 - cz1;
        if (dz == 0) { cz1 = NEAR_PLANE; cx1 = (int16_t)((cx1 + cx2) / 2); ct1 = (int16_t)((ct1 + ct2) / 2); }
        else {
            int32_t t = (int32_t)((int64_t)(NEAR_PLANE - cz1) * 65536 / dz);
            cx1 = (int32_t)(cx1 + (int64_t)(cx2 - cx1) * t / 65536);
            cz1 = NEAR_PLANE;
            ct1 = (int16_t)(ct1 + (int32_t)(ct2 - ct1) * t / 65536);
        }
    }
    if (cz2 < NEAR_PLANE) {
        int32_t dz = cz1 - cz2;
        if (dz == 0) { cz2 = NEAR_PLANE; cx2 = cx1; ct2 = ct1; }
        else {
            int32_t t = (int32_t)((int64_t)(NEAR_PLANE - cz2) * 65536 / dz);
            cx2 = (int32_t)(cx2 + (int64_t)(cx1 - cx2) * t / 65536);
            cz2 = NEAR_PLANE;
            ct2 = (int16_t)(ct2 + (int32_t)(ct1 - ct2) * t / 65536);
        }
    }

#ifdef AB3D_AMIGA
    /* Unclipped vertices share the exact projection already used by the
     * portal and floor paths. Integer X ordering proves the backface test
     * except when both endpoints round to the same screen column. */
    if(cz1!=z1)point1=-1;
    if(cz2!=z2)point2=-1;
    int64_t wide_x1=point1>=0?project_level_point_x_wide(point1):project_x_to_pixels_wide(cx1,cz1);
    int64_t wide_x2=point2>=0?project_level_point_x_wide(point2):project_x_to_pixels_wide(cx2,cz2);
    if(wide_x1>wide_x2)return;
    if(wide_x1==wide_x2 && (int64_t)cx1*cz2-(int64_t)cz1*cx2>0)return;
    int scr_x1=(int)wide_x1,scr_x2=(int)wide_x2;
#else
    /* Back-face cull (Amiga itsawalldraw/pastclip behavior):
     * with z>0, front-facing walls project left->right and satisfy x1/z1 < x2/z2.
     * Equivalent signed test in view space: (x1*z2 - z1*x2) < 0. */
    {
        int64_t face = (int64_t)cx1 * (int64_t)cz2 - (int64_t)cz1 * (int64_t)cx2;
        if (face > 0) return;
    }

    /* Project in fine pixel space for smooth motion. */
    int scr_x1 = project_x_to_pixels(cx1, cz1);
    int scr_x2 = project_x_to_pixels(cx2, cz2);
#endif

    if (scr_x2 < ctx->left_clip || scr_x1 >= ctx->right_clip) return;

    /* Clamp drawn range to clip region so we only iterate over visible columns.
     * This avoids int32 overflow in interpolation when the wall extends far off the left
     * (col = left_clip - scr_x1 can be huge, and col * 65536 overflows). */
    int draw_start = scr_x1;
    if (draw_start < ctx->left_clip) draw_start = ctx->left_clip;
    int draw_end = scr_x2;
    if (draw_end >= ctx->right_clip) draw_end = ctx->right_clip - 1;
    if (draw_start > draw_end) return;

    /* Wall span for interpolation (use at least 1 to avoid division by zero) */
    int span = scr_x2 - scr_x1;
    if (span <= 0) span = 1;

    /* Perspective-correct: interpolate 1/z and tex/z with higher fixed-point precision.
     * cz1/cz2 are 24.8 fixed-point Z; scale INVZ numerator by ROT_Z_ONE so the
     * resulting inv_z is in the same scale as the old integer-Z path. */
    const int64_t INVZ_ONE = (1LL << 24); /* 8.24 — used in the rasterizer denominator */
    const int64_t INVZ_FP_SCALE = ((int64_t)INVZ_ONE << ROT_Z_FRAC_BITS);
#ifdef AB3D_AMIGA
    AmigaWallReciprocal reciprocal1=renderer_amiga_wall_endpoint(point1,cz1);
    AmigaWallReciprocal reciprocal2=renderer_amiga_wall_endpoint(point2,cz2);
    int64_t inv_z1_fp=reciprocal1.inverse,inv_z2_fp=reciprocal2.inverse;
    int64_t tex_over_z1_fp=renderer_amiga_wall_texture_z(ct1,cz1,reciprocal1);
    int64_t tex_over_z2_fp=renderer_amiga_wall_texture_z(ct2,cz2,reciprocal2);
    if(amiga_verify_native_walls &&
       (!renderer_amiga_wall_quotient_matches(INVZ_FP_SCALE,(uint32_t)cz1,inv_z1_fp) ||
        !renderer_amiga_wall_quotient_matches(INVZ_FP_SCALE,(uint32_t)cz2,inv_z2_fp) ||
        !renderer_amiga_wall_quotient_matches((int64_t)ct1*INVZ_FP_SCALE,(uint32_t)cz1,tex_over_z1_fp) ||
        !renderer_amiga_wall_quotient_matches((int64_t)ct2*INVZ_FP_SCALE,(uint32_t)cz2,tex_over_z2_fp))) {
        fprintf(stderr,"Native wall endpoint texture projection mismatch (depths %ld/%ld, texture %d/%d)\n",
            (long)cz1,(long)cz2,ct1,ct2);
        exit(1);
    }
#else
    int64_t inv_z1_fp = renderer_divide_i64_i32(INVZ_FP_SCALE, cz1);
    int64_t inv_z2_fp = renderer_divide_i64_i32(INVZ_FP_SCALE, cz2);
    int64_t tex_over_z1_fp = renderer_divide_i64_i32((int64_t)ct1 * INVZ_FP_SCALE, cz1);
    int64_t tex_over_z2_fp = renderer_divide_i64_i32((int64_t)ct2 * INVZ_FP_SCALE, cz2);
#endif
    int64_t inv_z_delta_fp = inv_z2_fp - inv_z1_fp;
    int64_t tex_over_z_delta_fp = tex_over_z2_fp - tex_over_z1_fp;
    int32_t bright_delta = (int32_t)right_brightness - (int32_t)left_brightness;

    int profile_collect_stats = (ctx && ctx->profile_collect_stats);
    uint64_t wall_t0 = 0;
    if (profile_collect_stats) {
        ctx->workload_stats.wall_segments++;
        wall_t0 = SDL_GetPerformanceCounter();
    }

    draw_wall_rasterize_segment(ctx,
                                draw_start, draw_end, scr_x1, span,
                                inv_z1_fp, inv_z_delta_fp,
                                tex_over_z1_fp, tex_over_z_delta_fp,
                                (int32_t)left_brightness, bright_delta,
                                top, bot, texture,
                                valand, valshift, horand, texture_yoff_fp, fromtile,
                                tex_id, texture_span_fp, d6_max);
    if (profile_collect_stats) {
        ctx->workload_stats.ticks_wall += SDL_GetPerformanceCounter() - wall_t0;
    }
}

void renderer_draw_wall(int32_t x1, int32_t z1, int32_t x2, int32_t z2,
                        int16_t top, int16_t bot,
                        const uint8_t *texture, int16_t tex_start,
                        int16_t tex_end, int16_t left_brightness, int16_t right_brightness,
                        uint8_t valand, uint8_t valshift, int16_t horand,
                        int16_t totalyoff, int16_t fromtile,
                        int16_t tex_id, int16_t wall_height_for_tex,
                        int16_t d6_max)
{
    RenderSliceContext ctx;
    render_slice_context_init(&ctx, g_renderer.left_clip, g_renderer.right_clip,
                              g_renderer.top_clip, g_renderer.bot_clip);
    ctx.wall_top_clip = g_renderer.wall_top_clip;
    ctx.wall_bot_clip = g_renderer.wall_bot_clip;
    ctx.cur_wall_pal = g_renderer.cur_wall_pal;
    renderer_draw_wall_ctx(&ctx, x1, z1, x2, z2, -1,-1,top, bot, texture, tex_start, tex_end,
                           left_brightness, right_brightness, valand, valshift, horand,
                           (int32_t)((uint32_t)(uint16_t)totalyoff << 16), fromtile,
                           tex_id, (int32_t)wall_height_for_tex * 65536, d6_max);
}

/* -----------------------------------------------------------------------
 * Backdrop ceiling span (screen-space)
 *
 * Used for synthesized backdrop ceiling spans. Explicit roof polygons
 * are still rendered by the normal floor/roof span path.
 * ----------------------------------------------------------------------- */
#ifdef AB3D_AMIGA
/* All backdrop polygons sample the same sky at a given screen pixel.
 * Merge touching spans before sampling it, retaining gaps and falling
 * back to immediate drawing if an unusually fragmented row fills up. */
typedef struct { int16_t left,right; } AmigaSkySpan;
static AmigaSkySpan amiga_sky_spans[256][4];
static uint8_t amiga_sky_span_counts[256];
static bool amiga_sky_collect_spans;

static bool renderer_amiga_collect_sky_span(int y,int left,int right)
{
    AmigaSkySpan *spans=amiga_sky_spans[y];
    unsigned count=amiga_sky_span_counts[y];
    for(unsigned i=0;i<count;) {
        if(left<=spans[i].right+1 && right>=spans[i].left-1) {
            if(spans[i].left<left)left=spans[i].left;
            if(spans[i].right>right)right=spans[i].right;
            spans[i]=spans[--count];
            i=0;
        } else ++i;
    }
    if(count==4)return false;
    spans[count++]=(AmigaSkySpan){left,right};
    amiga_sky_span_counts[y]=count;
    return true;
}
#endif

static void renderer_draw_sky_ceiling_span_ctx(RenderSliceContext *ctx,
                                               int16_t y, int16_t x_left, int16_t x_right)
{
    RendererState *rs = &g_renderer;
    uint8_t *buf = renderer_active_buf();
    uint32_t *rgb = renderer_active_rgb();
    RendererPixel *cwbuf = renderer_active_cw();
    uint16_t *pick_zone = renderer_active_pick_zone();
    uint8_t *pick_player = renderer_active_pick_player();
    uint32_t *pick_graphic = renderer_get_graphic_pick_target();
    if ((RENDER_TAGS_ENABLED && !buf) || !cwbuf || (g_renderer_rgb_raster_expand && !rgb)) return;
    if (y < 0 || y >= rs->height) return;
    if (y < (int)ctx->top_clip || y > (int)ctx->bot_clip) return;

    int xl = (x_left < ctx->left_clip) ? ctx->left_clip : x_left;
    int xr = (x_right >= ctx->right_clip) ? ctx->right_clip - 1 : x_right;
    if (xl > xr) return;
#ifdef AB3D_AMIGA
    if(amiga_sky_collect_spans && renderer_amiga_collect_sky_span(y,xl,xr))return;
#endif


#if !RENDER_SKY
    {
        const uint32_t sky_px = RENDER_RGB_CLEAR_SKY_PIXEL;
        const uint16_t sky_cw = renderer_pixel_from_c12(0x0EEEu);
        int w = rs->width;
        size_t row = (size_t)y * (size_t)w;
        for (int x = xl; x <= xr; x++) {
            size_t p = row + (size_t)x;
            if (pick_graphic) pick_graphic[p] = UINT32_MAX;
            if (pick_zone) pick_zone[p] = RENDERER_PICK_ZONE_NONE;
            if (pick_player) pick_player[p] = 0;
            RENDER_TAG_STORE(buf[p], 0);
            if (g_renderer_rgb_raster_expand)
                rgb[p] = sky_px;
            renderer_cw_store_xy(cwbuf, x, y, w, rs->height, sky_cw);
        }
    }
#else
    {
        int w = rs->width;
        int h = rs->height;
        int16_t angpos = rs->sky_frame_angpos;
        const int32_t sky_pan_period_fp = SKY_PAN_WIDTH << 16;
        int32_t u0_fp = (int32_t)(((int64_t)(angpos & 8191) * ((int64_t)SKY_PAN_WIDTH << 16)) / 8192);
        int sky_h = h;
        int sky_view_cols;
        int center_x = g_renderer.view_center_x;
        if (center_x < 0 || center_x >= w)
            center_x = (w * 47) / 96;
        if (w != s_cached_sky_view_cols_w ||
            h != s_cached_sky_view_cols_h ||
            center_x != s_cached_sky_view_cols_center_x) {
            int left_px = center_x;
            int right_px = (w - 1) - center_x;
            sky_view_cols=math_sky_view_columns(left_px,right_px,64*renderer_proj_x_scale_px(),SKY_PAN_WIDTH);
            s_cached_sky_view_cols = sky_view_cols;
            s_cached_sky_view_cols_w = w;
            s_cached_sky_view_cols_h = h;
            s_cached_sky_view_cols_center_x = center_x;
        } else {
            sky_view_cols = s_cached_sky_view_cols;
        }

#if (defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)) || defined(AB3D_AMIGA)
        static RendererSkyStepCache step_cache;
        const int32_t sx_step_fp=renderer_sky_step_cached(&step_cache,sky_view_cols,w);
#else
        const int32_t sx_step_fp = (int32_t)(((int64_t)sky_view_cols << 16) / (int64_t)w);
#endif
        int32_t sx_fp = (int32_t)((int64_t)xl * (int64_t)sx_step_fp);

        size_t row = (size_t)y * (size_t)w;

#if (defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)) || defined(AB3D_AMIGA)
        if (s_sky_pixels && s_sky_mode == 0 && !g_pick_capture_active && !g_renderer_rgb_raster_expand) {
#ifdef AB3D_AMIGA
            static uint32_t native_offsets[RENDER_INTERNAL_MAX_DIM];
            static int g_dos_sky_offsets_valid;
            uint32_t *offsets=native_offsets;
            static const uint8_t *cached_sky;
#else
            uint32_t *offsets=g_dos_sky_offsets;
#endif
            static int cached_width, cached_step, cached_pan = -1, cached_tw, cached_stride;
            static uint32_t maximum_offset;
            int tw = s_sky_tex_w, th = s_sky_tex_h;
            int stride = s_sky_row_major ? 2 : s_sky_bytes_per_col;
            if (!g_dos_sky_offsets_valid || w != cached_width || sx_step_fp != cached_step || u0_fp != cached_pan ||
                tw != cached_tw || stride != cached_stride) {
                int32_t scale = (tw << 16) / SKY_PAN_WIDTH;
                maximum_offset=0;
                for (int x = 0; x < w; x++) {
                    int32_t pan = u0_fp + x * sx_step_fp;
                    if (pan >= sky_pan_period_fp) pan -= sky_pan_period_fp;
                    int c = (int)(((int64_t)(pan >> 16) * scale) >> 16);
                    if (c >= tw) c = tw - 1;
                    offsets[x] = (uint32_t)c * stride;
                    if(offsets[x]>maximum_offset)maximum_offset=offsets[x];
                }
                cached_width = w; cached_step = sx_step_fp; cached_pan = u0_fp;
                cached_tw = tw; cached_stride = stride;g_dos_sky_offsets_valid=1;
#ifdef AB3D_AMIGA
                memset(amiga_sky_row_valid,0,sizeof amiga_sky_row_valid);
#endif
            }
            int source_y = y * (th - 1) / (h > 1 ? h - 1 : 1);
            if (source_y < 0) source_y = 0;
            if (source_y >= th) source_y = th - 1;
            size_t base = (size_t)source_y * (s_sky_row_major ? tw * 2 : 2);
            RendererPixel *out = cwbuf + row;
            if(renderer_word_offsets_fit_u32(base,maximum_offset,s_sky_data_bytes)) {
                const uint8_t *source=s_sky_pixels+base;
#ifdef AB3D_AMIGA
                if(th<=256) {
                    if(amiga_sky_rows_width!=(unsigned)w || amiga_sky_rows_height!=(unsigned)th) {
                        ab3d_aligned_free(amiga_sky_rows);
                        amiga_sky_rows=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,(size_t)w*th*sizeof *amiga_sky_rows);
                        amiga_sky_rows_width=w;
                        amiga_sky_rows_height=th;
                        memset(amiga_sky_row_valid,0,sizeof amiga_sky_row_valid);
                    }
                    /* A row depends on the static sky asset and its
                     * horizontal sampling offsets, not player position. */
                    if(cached_sky!=s_sky_pixels) {
                        cached_sky=s_sky_pixels;
                        memset(amiga_sky_row_valid,0,sizeof amiga_sky_row_valid);
                    }
                    if(amiga_sky_rows) {
                        RendererPixel *cached_row=amiga_sky_rows+(size_t)source_y*w;
                        if(!amiga_sky_row_valid[source_y]) {
                            amiga_raster_sky_row(cached_row,source,offsets,w);
                            amiga_sky_row_valid[source_y]=1;
                        }
                        if(amiga_verify_floor_math)for(int x=xl;x<=xr;++x) {
                            if(cached_row[x]!=sky_read_word(source+offsets[x])) {
                                fprintf(stderr,"Native cached sky mismatch\n");exit(1);
                            }
                        }
                        amiga_raster_copy_frame(out+xl,cached_row+xl,xr-xl+1);
                        return;
                    }
                }
#endif
                for(int x=xl;x<=xr;x++)out[x]=sky_read_word(source+offsets[x]);
            } else {
                for (int x = xl; x <= xr; x++) {
                    size_t off = base + offsets[x];
                    if (off + 2 > s_sky_data_bytes) continue;
                    out[x] = sky_read_word(s_sky_pixels+off);
                }
            }
            return;
        }
#endif

        if (s_sky_pixels && s_sky_mode == 0) {
            int th = s_sky_tex_h;
            int tw = s_sky_tex_w;
            const int32_t tw_scale_fp = ((int32_t)tw << 16) / SKY_PAN_WIDTH;
            const int64_t r_den = (int64_t)(sky_h > 1 ? sky_h - 1 : 1);
            int bpc = s_sky_bytes_per_col;
            size_t row_stride = (size_t)tw * 2u;
            int rpix = (int)((int64_t)y * (th - 1) / r_den);
            if (rpix < 0) rpix = 0;
            if (rpix >= th) rpix = th - 1;
            const size_t sky_lim = s_sky_data_bytes;
            const uint8_t *sky_px = s_sky_pixels;
            if (s_sky_row_major) {
                const size_t rm_base = (size_t)rpix * row_stride;
                for (int x = xl; x <= xr; x++) {
                    int32_t pan_fp = u0_fp + sx_fp;
                    if (pan_fp >= sky_pan_period_fp) pan_fp -= sky_pan_period_fp;
                    int c = (int)(((int64_t)(pan_fp >> 16) * (int64_t)tw_scale_fp) >> 16);
                    if (c >= tw) c = tw - 1;
                    size_t off = rm_base + (size_t)c * 2u;
                    if (off + 2u > sky_lim) { sx_fp += sx_step_fp; continue; }
                    uint16_t cw12 = sky_read_word(sky_px+off);
                    size_t p = row + (size_t)x;
                    if (pick_graphic) pick_graphic[p] = UINT32_MAX;
            if (pick_zone) pick_zone[p] = RENDERER_PICK_ZONE_NONE;
                    if (pick_player) pick_player[p] = 0;
                    RENDER_TAG_STORE(buf[p], 0);
                    if (g_renderer_rgb_raster_expand)
                        rgb[p] = renderer_pixel_to_argb(cw12);
                    renderer_cw_store_xy(cwbuf, x, y, w, h, cw12);
                    sx_fp += sx_step_fp;
                }
            } else {
                const size_t cm_base = (size_t)rpix * 2u;
                for (int x = xl; x <= xr; x++) {
                    int32_t pan_fp = u0_fp + sx_fp;
                    if (pan_fp >= sky_pan_period_fp) pan_fp -= sky_pan_period_fp;
                    int c = (int)(((int64_t)(pan_fp >> 16) * (int64_t)tw_scale_fp) >> 16);
                    if (c >= tw) c = tw - 1;
                    size_t off = (size_t)c * (size_t)bpc + cm_base;
                    if (off + 2u > sky_lim) { sx_fp += sx_step_fp; continue; }
                    uint16_t cw12 = sky_read_word(sky_px+off);
                    size_t p = row + (size_t)x;
                    if (pick_graphic) pick_graphic[p] = UINT32_MAX;
            if (pick_zone) pick_zone[p] = RENDERER_PICK_ZONE_NONE;
                    if (pick_player) pick_player[p] = 0;
                    RENDER_TAG_STORE(buf[p], 0);
                    if (g_renderer_rgb_raster_expand)
                        rgb[p] = renderer_pixel_to_argb(cw12);
                    renderer_cw_store_xy(cwbuf, x, y, w, h, cw12);
                    sx_fp += sx_step_fp;
                }
            }
        } else if (s_sky_pixels && s_sky_mode == 1) {
            int th = s_sky_tex_h;
            int tw = s_sky_tex_w;
            const int32_t tw_scale_fp = ((int32_t)tw << 16) / SKY_PAN_WIDTH;
            const int64_t v_den = (int64_t)(sky_h > 1 ? sky_h - 1 : 1);
            int v = (int)((int64_t)y * (th - 1) / v_den);
            if (v < 0) v = 0;
            if (v >= th) v = th - 1;
            const size_t v_base = (size_t)v * (size_t)tw;
            const size_t sky1_lim = (size_t)tw * (size_t)th;
            const uint8_t *sky_px1 = s_sky_pixels;
            for (int x = xl; x <= xr; x++) {
                int32_t pan_fp = u0_fp + sx_fp;
                if (pan_fp >= sky_pan_period_fp) pan_fp -= sky_pan_period_fp;
                int tu = (int)(((int64_t)(pan_fp >> 16) * (int64_t)tw_scale_fp) >> 16);
                if (tu >= tw) tu = tw - 1;
                size_t toff = v_base + (size_t)tu;
                if (toff >= sky1_lim) {
                    sx_fp += sx_step_fp;
                    continue;
                }
                uint8_t idx = sky_px1[toff];
                size_t p = row + (size_t)x;
                if (pick_graphic) pick_graphic[p] = UINT32_MAX;
            if (pick_zone) pick_zone[p] = RENDERER_PICK_ZONE_NONE;
                if (pick_player) pick_player[p] = 0;
                RENDER_TAG_STORE(buf[p], 0);
                if (g_renderer_rgb_raster_expand)
                    rgb[p] = s_sky_argb[idx];
                renderer_cw_store_xy(cwbuf, x, y, w, h, s_sky_cw[idx]);
                sx_fp += sx_step_fp;
            }
        } else {
            const int32_t shade_u_scale_fp = ((int32_t)40 << 16) / SKY_PAN_WIDTH;
            int t = (y * 255) / (sky_h > 1 ? sky_h - 1 : 1);
            for (int x = xl; x <= xr; x++) {
                int32_t pan_fp = u0_fp + sx_fp;
                if (pan_fp >= sky_pan_period_fp) pan_fp -= sky_pan_period_fp;
                int u = (int)(pan_fp >> 16);
                int shade = t + (int)(((int64_t)u * (int64_t)shade_u_scale_fp) >> 16);
                if (shade > 255) shade = 255;
                int r = (shade * 40) / 255;
                int g = (shade * 90) / 255;
                int b = 30 + (shade * 200) / 255;
                uint32_t px = RENDER_RGB_RASTER_PIXEL(((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b);
                size_t p = row + (size_t)x;
                if (pick_graphic) pick_graphic[p] = UINT32_MAX;
            if (pick_zone) pick_zone[p] = RENDERER_PICK_ZONE_NONE;
                if (pick_player) pick_player[p] = 0;
                RENDER_TAG_STORE(buf[p], 0);
                if (g_renderer_rgb_raster_expand)
                    rgb[p] = px;
                renderer_cw_store_xy(cwbuf, x, y, w, h, argb_to_amiga12(px));
                sx_fp += sx_step_fp;
            }
        }
    }
#endif
}

/* -----------------------------------------------------------------------
 * Floor/ceiling span rendering
 *
 * Translated from BumpMap.s / AB3DI.s itsafloordraw.
 *
 * Draws a horizontal span of floor or ceiling at a given height.
 * ----------------------------------------------------------------------- */
#ifdef AB3D_AMIGA
static void renderer_amiga_floor_polygon(RenderSliceContext *ctx,const FloorDrawCommon *common,
    const AmigaFloorShade *shades,const int16_t *left,const int16_t *right,
    const int16_t *left_bright,const int16_t *right_bright,int first,int last,
    int brightness,bool gouraud)
{
    RendererState *rs=&g_renderer;
    int center=renderer_view_center_y();
    RendererPixel *pixels=renderer_active_cw();
    if(first<ctx->top_clip)first=ctx->top_clip;
    if(first<0)first=0;
    if(last>ctx->bot_clip)last=ctx->bot_clip;
    if(last>=rs->height)last=rs->height-1;
    uint64_t start=ctx->profile_collect_stats?SDL_GetPerformanceCounter():0;
    uint64_t raster_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
    unsigned spans=0,writes=0;
    for(int row=first;row<=last;row++) {
        int le=left[row],re=right[row];
        int xl=le<ctx->left_clip?ctx->left_clip:le;
        int xr=re>=ctx->right_clip?ctx->right_clip-1:re;
        if(xl>xr)continue;
        FloorRowMath math;
        renderer_floor_prepare_row_math(&math,rs,common,renderer_floor_row_dist_from_screen_y(row,center));
        unsigned count=xr-xl+1;
        uint32_t u=math.u_base+(uint32_t)xl*(uint32_t)math.u_step;
        uint32_t v=math.v_base+(uint32_t)xl*(uint32_t)math.v_step;
        RendererPixel *out=pixels+row*rs->width+xl;
        int level;
        if(gouraud) {
            level=(left_bright[row]+(math.dist>>7));
            level=level<0?0:level>>1;
            if(level>14)level=14;
            int end=(right_bright[row]+(math.dist>>7));
            end=end<0?0:end>>1;
            if(end>14)end=14;
            if(end!=level && re>le) {
                int32_t step=((end-level)*65536)/(re-le);
                renderer_amiga_floor_gouraud(out,count,shades,u,v,math.u_step,math.v_step,
                    level*65536+step*(xl-le),step);
                spans++;writes+=count;
                continue;
            }
        } else {
            level=brightness+5+(math.dist>>8);
            if(level<0)level=0;
            if(level>28)level=28;
            level=floor_bright_level_table[level];
        }
        renderer_amiga_floor_shaded(out,count,&shades[level],u,v,math.u_step,math.v_step);
        spans++;writes+=count;
    }
    if(ctx->profile_collect_stats) {
        ctx->workload_stats.floor_spans+=spans;
        ctx->workload_stats.floor_pixels+=writes;
        ctx->workload_stats.ticks_floor+=SDL_GetPerformanceCounter()-start;
    }
    if(raster_start)amiga_profile_stage(AMIGA_STAGE_FLOOR_RASTER,raster_start);
}
#endif

typedef struct {
    int first,second;
    unsigned fraction;
} WaterRefractionRows;

static inline WaterRefractionRows renderer_water_refraction_rows(int y,int height,int row_dist,int32_t dist)
{
    /* AB3DI texturedwater computes a vertical offset in its 80-line view.
     * The sine table here is half scale, so double it to match bigsine. */
    int sin_idx=((dist<<7)+(int32_t)g_water_wtan_draw)&8191;
    int32_t sine=(int32_t)sin_lookup((int16_t)sin_idx)*2;
    int32_t den=dist+300;
    int amiga_y=(y*80)/height;
    int disttobot=79-amiga_y;
    if(disttobot<1)disttobot=1;
#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
    if(!renderer_smooth_water) {
        /* Original texturedwater divides the sine by distance+300,
         * shifts the integer quotient by six, then clamps in the
         * 80-line view. Scale that whole-row offset to the RTG height
         * and sample one scanline, as the original copper renderer did. */
        int32_t lines=(den?sine/den:0)>>6;
        lines+=2;
        if(lines>=disttobot)lines=disttobot-1;
        int32_t scaled=lines*height;
        int offset=scaled>=0?(scaled+40)/80:(scaled-40)/80;
        if(row_dist<0)offset=-offset;
        int row=y+offset;
        if(row<0)row=0;
        if(row>=height)row=height-1;
        return (WaterRefractionRows){.first=row,.second=row,.fraction=0};
    }
#endif
    int32_t offset=0;
    if(den!=0) {
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
        offset=renderer_water_vertical_refraction(sine,dist);
#else
        offset=(int32_t)(((int64_t)sine<<8)/((int64_t)den<<6));
#endif
    }
    offset+=2<<8;
    if(offset>=(disttobot<<8))offset=(disttobot<<8)-1;
    if(row_dist<0)offset=-offset;
    if(height!=80) {
#ifdef AB3D_AMIGA
        /* The floor distance is positive, so the offset is bounded by
         * 2^11 and fits a signed 32-bit product at every native height. */
        int32_t scaled=offset*height/80;
        if(amiga_verify_native_water && scaled!=(int32_t)(((int64_t)offset*height)/80)) {
            fprintf(stderr,"Native water refraction scale mismatch\n");exit(1);
        }
        offset=scaled;
#else
        offset=(int32_t)(((int64_t)offset*height)/80);
#endif
    }
    int32_t refr_y_fp=(y<<8)+offset;
    WaterRefractionRows rows={.first=refr_y_fp>>8,.fraction=(unsigned)refr_y_fp&255};
    rows.second=rows.first+1;
    if(rows.first<0)rows.first=0;
    if(rows.first>=height)rows.first=height-1;
    if(rows.second<0)rows.second=0;
    if(rows.second>=height)rows.second=height-1;
    return rows;
}

#ifdef AB3D_AMIGA
typedef struct {
    int y,height,dist;
    uint16_t phase;
    bool ceiling,smooth,ready;
    WaterRefractionRows rows;
} AmigaWaterRefraction;
static AmigaWaterRefraction amiga_water_refraction_rows[512];

static WaterRefractionRows renderer_amiga_water_refraction(int y,int height,int row_dist,int32_t dist)
{
    /* Adjacent water polygons often share the same plane and scanlines.
     * Reuse their exact refraction coordinates, including the clamped
     * source rows and fractional blend, without another pair of divides. */
    AmigaWaterRefraction *entry=&amiga_water_refraction_rows[(unsigned)y&511];
    bool ceiling=row_dist<0;
    if(!entry->ready || entry->y!=y || entry->height!=height || entry->dist!=dist ||
       entry->phase!=g_water_wtan_draw || entry->ceiling!=ceiling || entry->smooth!=renderer_smooth_water) {
        *entry=(AmigaWaterRefraction){.y=y,.height=height,.dist=dist,
            .phase=g_water_wtan_draw,.ceiling=ceiling,.smooth=renderer_smooth_water,.ready=true,
            .rows=renderer_water_refraction_rows(y,height,row_dist,dist)};
    } else if(amiga_verify_native_water) {
        WaterRefractionRows reference=renderer_water_refraction_rows(y,height,row_dist,dist);
        if(reference.first!=entry->rows.first || reference.second!=entry->rows.second ||
           reference.fraction!=entry->rows.fraction) {
            fprintf(stderr,"Native water refraction cache mismatch\n");exit(1);
        }
    }
    return entry->rows;
}
#endif

#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
static inline bool renderer_native_water_ready(const RenderSliceContext *ctx)
{
    return !g_renderer_rgb_raster_expand && g_water_file && g_water_file_size>=65536u &&
        g_water_brighten_cw_lut_ready && g_water_file_level_max<=9u &&
        g_water_level_phase_lut_ready &&
#ifdef AB3D_AMIGA
        amiga12_blend_nibble_lut_ready &&
#endif
        (!ctx->active_floor_trace_stats || !ctx->active_floor_trace_stats->active);
}

/* The viewer's floor occluder is a column heightfield. Reuse its bounds
 * for all polygons, skipping entire blocks of columns above/below the
 * occluder instead of testing every pixel of every refracted span. */
enum { NATIVE_OCCLUDE_BLOCK=8, NATIVE_OCCLUDE_BLOCKS=(RENDER_INTERNAL_MAX_DIM+7)/8 };
static int16_t native_occlude_min[NATIVE_OCCLUDE_BLOCKS],native_occlude_max[NATIVE_OCCLUDE_BLOCKS];
static const int16_t *native_occlude_source;

static void renderer_native_prepare_occlude_blocks(const int16_t *top,int first,int end)
{
    native_occlude_source=top;
    if(!top)return;
    for(int x=first;x<end;) {
        unsigned block=(unsigned)x/NATIVE_OCCLUDE_BLOCK;
        int limit=(block+1)*NATIVE_OCCLUDE_BLOCK;
        if(limit>end)limit=end;
        int lo=INT16_MAX,hi=INT16_MIN;
        for(;x<limit;++x) {
            if(top[x]<lo)lo=top[x];
            if(top[x]>hi)hi=top[x];
        }
        native_occlude_min[block]=lo;
        native_occlude_max[block]=hi;
    }
}

static void renderer_native_occlude_bounds(RenderSliceContext *ctx)
{
    const int16_t *top=ctx->foreground_floor_occlude_top;
    if(!top || top!=native_occlude_source)return;
    int lo=INT16_MAX,hi=INT16_MIN;
    for(int x=ctx->left_clip;x<ctx->right_clip;) {
        int low,high;
        if(!(x&(NATIVE_OCCLUDE_BLOCK-1)) && x+NATIVE_OCCLUDE_BLOCK<=ctx->right_clip) {
            unsigned block=(unsigned)x/NATIVE_OCCLUDE_BLOCK;
            low=native_occlude_min[block];high=native_occlude_max[block];
            x+=NATIVE_OCCLUDE_BLOCK;
        } else {
            low=high=top[x++];
        }
        if(low<lo)lo=low;
        if(high>hi)hi=high;
    }
    ctx->foreground_floor_min_top=lo;
    ctx->foreground_floor_max_top=hi;
}

static inline bool renderer_native_next_visible_run(const int16_t *top,int y,int *first,int end,int *last)
{
    int x=*first;
    while(x<=end) {
        if(!(x&(NATIVE_OCCLUDE_BLOCK-1)) && x+NATIVE_OCCLUDE_BLOCK-1<=end &&
           native_occlude_max[(unsigned)x/NATIVE_OCCLUDE_BLOCK]<=y) {
            x+=NATIVE_OCCLUDE_BLOCK;
        } else if(top[x]<=y)++x;
        else break;
    }
    if(x>end)return false;
    *first=x;
    while(x<=end) {
        if(!(x&(NATIVE_OCCLUDE_BLOCK-1)) && x+NATIVE_OCCLUDE_BLOCK-1<=end &&
           native_occlude_min[(unsigned)x/NATIVE_OCCLUDE_BLOCK]>y) {
            x+=NATIVE_OCCLUDE_BLOCK;
        } else if(top[x]>y)++x;
        else break;
    }
    *last=x-1;
    return true;
}

static inline void renderer_native_draw_water_row(RenderSliceContext *ctx,const FloorDrawCommon *common,
    RendererPixel *pixels,int center,int y,int xl,int xr)
{
    const int16_t *occlude=ctx->foreground_floor_occlude_top;
    bool clipped=occlude && y>=ctx->foreground_floor_min_top;
    int first=xl,last=xr;
    if(clipped && (y>=ctx->foreground_floor_max_top ||
        !renderer_native_next_visible_run(occlude,y,&first,xr,&last)))return;

    RendererState *rs=&g_renderer;
    FloorRowMath math;
    int row_dist=renderer_floor_row_dist_from_screen_y(y,center);
    renderer_floor_prepare_row_math(&math,rs,common,row_dist);
#ifdef AB3D_AMIGA
    WaterRefractionRows refr=renderer_amiga_water_refraction(y,rs->height,row_dist,math.dist);
#else
    WaterRefractionRows refr=renderer_water_refraction_rows(y,rs->height,row_dist,math.dist);
    const uint8_t *phase=renderer_water_phase_data(g_water_src_phase&7u);
#endif
    unsigned shade=((uint32_t)math.dist&0xff00u)>>8;
    if(shade>12)shade=12;
    RendererPixel *out=pixels+(size_t)y*rs->width;
    const RendererPixel *row0=pixels+(size_t)refr.first*rs->width;
    const RendererPixel *row1=refr.fraction && refr.first!=refr.second
        ?pixels+(size_t)refr.second*rs->width:NULL;

    /* Clipping can split the scanline into several visible spans. All of
     * them share the same projection, shade and refracted source rows. */
    do {
        unsigned count=last-first+1;
        uint32_t u=math.u_base+(uint32_t)first*(uint32_t)math.u_step;
        uint32_t v=math.v_base+(uint32_t)first*(uint32_t)math.v_step;
        const RendererPixel *bg0=row0+first;
        const RendererPixel *bg1=row1?row1+first:NULL;
#ifdef AB3D_AMIGA
        amiga_water_drawn=true;
        if(amiga_coarse_profile) {
            ++amiga_water_spans;
            amiga_water_pixels+=count;
        }
        renderer_amiga_water_span(out+first,count,bg0,bg1,
            g_water_src_phase&7u,shade,g_water_off,refr.fraction,
            bg1?renderer_blend_lut(refr.fraction):NULL,u,v,math.u_step,math.v_step);
#else
#ifdef AB3D_NATIVE_RGB565
        if(g_water_source.prepared) {
            dos_raster_water_prepared(out+first,count,bg0,bg1,(const uint16_t *)phase,
                shade,g_water_off,refr.fraction,u,v,math.u_step,math.v_step);
        } else
#endif
        {
            dos_raster_water(out+first,count,bg0,bg1,phase,
                shade,g_water_off,refr.fraction,u,v,math.u_step,math.v_step);
        }
#endif
        if(ctx->profile_collect_stats) {
            ctx->workload_stats.floor_spans++;
            ctx->workload_stats.floor_pixels+=count;
            ctx->workload_stats.water_pixels+=count;
        }
        first=last+1;
    } while(clipped && renderer_native_next_visible_run(occlude,y,&first,xr,&last));
}

/* The normal native surface path already has its clipped polygon edges.
 * Walk those rows directly, in the original refraction order. */
static void renderer_native_water_polygon(RenderSliceContext *ctx,const FloorDrawCommon *common,
    const int16_t *left,const int16_t *right,int first,int last,bool ceiling)
{
    if(first<ctx->top_clip)first=ctx->top_clip;
    if(first<0)first=0;
    if(last>ctx->bot_clip)last=ctx->bot_clip;
    if(last>=g_renderer.height)last=g_renderer.height-1;
    if(first>last)return;
    RendererPixel *pixels=renderer_active_cw();
    int center=renderer_view_center_y();
    int row=ceiling?last:first;
    int step=ceiling?-1:1;
#ifdef AB3D_AMIGA
    uint64_t start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
#endif
    uint64_t profile_start=ctx->profile_collect_stats?SDL_GetPerformanceCounter():0;
    for(int count=last-first+1;count;--count,row+=step) {
        int xl=left[row]<ctx->left_clip?ctx->left_clip:left[row];
        int xr=right[row]>=ctx->right_clip?ctx->right_clip-1:right[row];
        if(xl<=xr)renderer_native_draw_water_row(ctx,common,pixels,center,row,xl,xr);
    }
#ifdef AB3D_AMIGA
    if(start)amiga_profile_stage(AMIGA_STAGE_WATER_SPANS,start);
#endif
    if(profile_start) {
        uint64_t ticks=SDL_GetPerformanceCounter()-profile_start;
        ctx->workload_stats.ticks_water+=ticks;
        ctx->workload_stats.ticks_floor+=ticks;
    }
}
#endif

static void renderer_draw_floor_span_ctx(RenderSliceContext *ctx,
                                         int16_t y, int16_t x_left, int16_t x_right,
                                         int16_t shade_x_left, int16_t shade_x_right,
                                         const FloorDrawCommon *floor_common, const uint8_t *texture, const uint8_t *floor_pal,
                                         int16_t brightness, int16_t left_brightness, int16_t right_brightness,
                                         int16_t use_gouraud,
                                         int is_water,
                                         int16_t water_rows_left)
{
    (void)water_rows_left;
    /* Translated from AB3DI.s pastfloorbright (line 6657).
     *
     * Key insight: The Amiga packs UV into d5.w = ((V & 63) << 8) | (U & 63)
     * and samples texture at index d5.w * 4 = V*1024 + U*4.
     * This means the 256-byte-wide texture is sampled at every 4th texel.
     *
     * Step computation (per-pixel):
     *   d1 = dist * cosval (U step across screen)
     *   d2 = -dist * sinval (V step across screen)
     *
     * Starting position involves centering with 3/4 factors plus camera pos.
     */
    RendererState *rs = &g_renderer;
    FloorRowMath row_math;
    uint8_t *buf = renderer_active_buf();
    uint32_t *rgb = renderer_active_rgb();
    RendererPixel *cwbuf = renderer_active_cw();
    if ((RENDER_TAGS_ENABLED && !buf) || !cwbuf || (g_renderer_rgb_raster_expand && !rgb)) return;
    if (y < 0 || y >= rs->height) return;
    /* Clip to active slice vertical band (full height for column-threaded workers). */
    if (y < (int)ctx->top_clip || y > (int)ctx->bot_clip) return;

    int xl = (x_left < ctx->left_clip) ? ctx->left_clip : x_left;
    int xr = (x_right >= ctx->right_clip) ? ctx->right_clip - 1 : x_right;
    if (xl > xr) return;

    if (ctx->foreground_floor_occlude_top
#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
        && y>=ctx->foreground_floor_min_top
#endif
    ) {
        const int16_t *foreground_floor_occlude_top = ctx->foreground_floor_occlude_top;
#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
        if(y>=ctx->foreground_floor_max_top)return;
        if(foreground_floor_occlude_top==native_occlude_source) {
            int first=xl,last;
            ctx->foreground_floor_occlude_top=NULL;
            while(renderer_native_next_visible_run(foreground_floor_occlude_top,y,&first,xr,&last)) {
                renderer_draw_floor_span_ctx(ctx,y,(int16_t)first,(int16_t)last,shade_x_left,shade_x_right,
                    floor_common,texture,floor_pal,brightness,left_brightness,right_brightness,use_gouraud,is_water,water_rows_left);
                first=last+1;
            }
            ctx->foreground_floor_occlude_top=foreground_floor_occlude_top;
            return;
        }
#endif
        int seg_start = -1;

        for (int x = xl; x <= xr + 1; x++) {
            int visible = 0;
            if (x <= xr) {
                int occ_top = (int)foreground_floor_occlude_top[x];
                visible = (y < occ_top);
            }

            if (visible) {
                if (seg_start < 0) seg_start = x;
            } else if (seg_start >= 0) {
                const int16_t *saved_occlude = ctx->foreground_floor_occlude_top;
                ctx->foreground_floor_occlude_top = NULL;
                renderer_draw_floor_span_ctx(ctx, y, (int16_t)seg_start, (int16_t)(x - 1),
                                             shade_x_left, shade_x_right,
                                             floor_common, texture, floor_pal,
                                             brightness, left_brightness, right_brightness,
                                             use_gouraud, is_water, water_rows_left);
                ctx->foreground_floor_occlude_top = saved_occlude;
                seg_start = -1;
            }
        }
        return;
    }

    renderer_pick_mark_row_span(ctx, y, xl, xr, renderer_pick_zone_encode(ctx->pick_zone_id));

#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
    if(is_water && renderer_native_water_ready(ctx)) {
        renderer_native_draw_water_row(ctx,floor_common,cwbuf,renderer_view_center_y(),y,xl,xr);
        return;
    }
#endif

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    /* pastfloorbright/GOURSEL with the already-native palette: keep water
     * state and desktop palette-cache scaffolding out of the 486 span. */
    const uint8_t *dos_pal = floor_pal ? floor_pal : rs->floor_pal;
#ifdef AB3D_DOS_INDEXED
    const RendererPixel (*indexed_floor_palettes)[256]=dos_raster_indexed_floor_palettes(dos_pal);
    if (!is_water && texture && dos_pal && indexed_floor_palettes && !g_debug_floor_gouraud_only && !g_renderer_rgb_raster_expand) {
#else
    if (!is_water && texture && dos_pal && !g_debug_floor_gouraud_only && !g_renderer_rgb_raster_expand) {
#endif
        renderer_floor_prepare_row_math(&row_math, rs, floor_common,
            renderer_floor_row_dist_from_screen_y(y, renderer_view_center_y()));
        unsigned count = xr - xl + 1;
        uint32_t u = row_math.u_base + (uint32_t)xl * (uint32_t)row_math.u_step;
        uint32_t v = row_math.v_base + (uint32_t)xl * (uint32_t)row_math.v_step;
        RendererPixel *out = cwbuf + y * rs->width + xl;
#ifdef AB3D_DOS_INDEXED
        const RendererPixel (*palettes)[256] = indexed_floor_palettes;
#else
        const RendererPixel (*palettes)[256] = (const void *)dos_pal;
#endif
#ifdef AB3D_AMIGA
        const AmigaFloorShade *shaded=amiga_floor_texture_lookup(texture,dos_pal);
#endif
        if (ctx->profile_collect_stats) {
            ctx->workload_stats.floor_spans++;
            ctx->workload_stats.floor_pixels += count;
        }
        if (use_gouraud) {
            int left = left_brightness + (row_math.dist >> 7);
            int right = right_brightness + (row_math.dist >> 7);
            left = left < 0 ? 0 : left >> 1;
            right = right < 0 ? 0 : right >> 1;
            if (left > 14) left = 14;
            if (right > 14) right = 14;
            int width = shade_x_right - shade_x_left;
            /* GOURSEL with equal endpoints is exactly the constant palette
             * span. Skip its division and the gradient-kernel wrapper. */
            if (left == right || width <= 0) {
#ifdef AB3D_AMIGA
                if(shaded)renderer_amiga_floor_shaded(out,count,&shaded[left],u,v,row_math.u_step,row_math.v_step);
                else amiga_raster_floor(out, count, texture, palettes[left], u, v, row_math.u_step, row_math.v_step);
#else
                dos_raster_floor_shaded(out, count, texture, palettes, left, u, v,
                                        row_math.u_step, row_math.v_step);
#endif
            } else {
                int32_t step = ((right - left) * 65536) / width;
                int32_t level = left * 65536 + step * (xl - shade_x_left);
#ifdef AB3D_AMIGA
                if(shaded)renderer_amiga_floor_gouraud(out,count,shaded,u,v,row_math.u_step,row_math.v_step,level,step);
                else amiga_raster_floor_gouraud(out, count, texture, palettes, u, v,
                                            row_math.u_step, row_math.v_step, level, step);
#else
                dos_raster_floor_gouraud(out, count, texture, palettes, u, v,
                                         row_math.u_step, row_math.v_step, level, step);
#endif
            }
        } else {
            int bright = brightness + 5 + (row_math.dist >> 8);
            if (bright < 0) bright = 0;
            if (bright > 28) bright = 28;
#ifdef AB3D_AMIGA
            if(shaded)renderer_amiga_floor_shaded(out,count,&shaded[floor_bright_level_table[bright]],
                                        u,v,row_math.u_step,row_math.v_step);
            else amiga_raster_floor(out, count, texture, palettes[floor_bright_level_table[bright]],
                                u, v, row_math.u_step, row_math.v_step);
#else
            dos_raster_floor_shaded(out, count, texture, palettes, floor_bright_level_table[bright],
                                    u, v, row_math.u_step, row_math.v_step);
#endif
        }
        return;
    }
#endif

    const int expand = g_renderer_rgb_raster_expand;

    int center = renderer_view_center_y();  /* Match wall/floor projection center */
    int row_dist = renderer_floor_row_dist_from_screen_y(y, center);
    const int use_gour = (use_gouraud != 0 && !is_water);
    /* Amiga floor distance attenuation uses 80-line screen-space row offsets (d0 around center=40). */
    int row80 = (int)((y * 80) / ((rs->height > 0) ? rs->height : 1));
    int row_dist80 = row80 - 40;
    if (row_dist80 == 0) row_dist80 = (y < center) ? -1 : 1;

    /* Fallback grayscale only (when no floor palette is loaded). */
    int zone_d6 = brightness * 2;

    renderer_floor_prepare_row_math(&row_math, rs, floor_common, row_dist);
    int32_t dist = row_math.dist;

    /* Amiga formula: d6 = (dist >> 7) + zone_bright. Higher d6 = darker. */
    int amiga_d6 = (dist >> 7) + zone_d6;
    if (amiga_d6 < 0) amiga_d6 = 0;
    if (amiga_d6 > 64) amiga_d6 = 64;
    int gray = (64 - amiga_d6) * 255 / 64;

    /* Step per pixel:
     * - At base render width, keep the original mapping.
     * - When supersampling increases internal width, scale step down so output FOV stays unchanged. */
    int w = floor_common->width;
    int32_t u_step = row_math.u_step;
    int32_t v_step = row_math.v_step;

    const uint8_t *pal_lut_src = floor_pal ? floor_pal : rs->floor_pal;
    int floor_pal_level = 0;
    if (pal_lut_src && !use_gour) {
        int bright_idx = brightness + 5 + (dist >> 8);
        if (bright_idx < 0) bright_idx = 0;
        if (bright_idx > 28) bright_idx = 28;
        floor_pal_level = floor_bright_level_table[bright_idx];
    }

    const RendererPixel *span_cw = NULL;
    const int use_span_lut = (texture != NULL && pal_lut_src != NULL && !is_water && !use_gour);
    if (use_span_lut) {
        floor_span_prepare_pal_cache(ctx, pal_lut_src, floor_pal_level, &span_cw);
    }

    /* UV accumulators: 32-bit wrapping is sufficient - we only need (fp>>16)&63 for tile coords.
     * The 64-bit start computation above already handles the large intermediate values;
     * truncating to 32 bits here halves the per-pixel addition cost. */
    uint32_t u_fp = row_math.u_base;
    uint32_t v_fp = row_math.v_base;
    if (xl > 0) {
        u_fp += (uint32_t)((int64_t)xl * (int64_t)u_step);
        v_fp += (uint32_t)((int64_t)xl * (int64_t)v_step);
    }

    const int span_len = xr - xl + 1;
#ifdef AB3D_AMIGA
    if(is_water)amiga_water_drawn=true;
#endif
    if (ctx && ctx->profile_collect_stats) {
        ctx->workload_stats.floor_spans++;
        ctx->workload_stats.floor_pixels += (uint64_t)span_len;
        if (is_water) {
            ctx->workload_stats.water_pixels += (uint64_t)span_len;
        }
    }
    uint8_t *row8 = RENDER_TAG_OFFSET(buf, (size_t)y * w + (size_t)xl);
    uint32_t *row32 = rgb ? rgb + (size_t)y * w + (size_t)xl : NULL;
    RendererPixel *row16 = cwbuf + (size_t)y * w + (size_t)xl;
    const int cw_col_major = AB3D_CW_COL_MAJOR;
    const int floor_cw_nt = (cw_col_major && !is_water);
    const size_t cw_step_x = renderer_cw_step_x(rs->height);
    size_t row16_idx = renderer_cw_index_xy(xl, y, w, rs->height);
#define FLOOR_CW_STORE_ROW(V_) \
    do { \
        if (!cw_col_major) { \
            *row16++ = (V_); \
        } else { \
            if (floor_cw_nt) AB3D_NT_STORE_PIXEL(&cwbuf[row16_idx], (V_)); \
            else cwbuf[row16_idx] = (V_); \
            row16_idx += cw_step_x; \
            row16++; \
        } \
    } while (0)
#define FLOOR_CW_STORE_P16(V_) \
    do { \
        if (!cw_col_major) { \
            *p16++ = (V_); \
        } else { \
            if (floor_cw_nt) AB3D_NT_STORE_PIXEL(&cwbuf[p16_idx], (V_)); \
            else cwbuf[p16_idx] = (V_); \
            p16_idx += cw_step_x; \
            p16++; \
        } \
    } while (0)
    size_t water_refr_base0 = 0;
    size_t water_refr_base1 = 0;
    size_t water_refr_cw_base0 = 0;
    size_t water_refr_cw_base1 = 0;
    int water_refr_frac = 0;
    int water_has_next_refr = 0;
    if (is_water) {
        WaterRefractionRows refr=renderer_water_refraction_rows(y,rs->height,row_dist,dist);
        int refr_y=refr.first,refr_y_next=refr.second;
        water_refr_frac=(int)refr.fraction;
        water_has_next_refr = (water_refr_frac > 0 && refr_y_next != refr_y);
        water_refr_base0 = (size_t)refr_y * (size_t)rs->width;
        water_refr_base1 = (size_t)refr_y_next * (size_t)rs->width;
        water_refr_cw_base0 = renderer_cw_index_xy(xl, refr_y, rs->width, rs->height);
        water_refr_cw_base1 = renderer_cw_index_xy(xl, refr_y_next, rs->width, rs->height);
    }

    /* Fast non-water textured path: no per-pixel branching. */
#ifdef AB3D_DOS
    if (use_span_lut) {
        dos_raster_floor(row16, span_len, texture, span_cw, u_fp, v_fp, u_step, v_step);
        return;
    }
#elif defined(AB3D_AMIGA)
    if (use_span_lut && span_cw) {
        amiga_raster_floor(row16, span_len, texture, span_cw, u_fp, v_fp, u_step, v_step);
        return;
    }
#endif
    if (use_span_lut && span_cw) {
        if (expand) {
            uint8_t *p8 = row8;
            uint32_t *p32 = row32;
            RendererPixel *p16 = row16;
            size_t p16_idx = row16_idx;
            const uint32_t *span_rgb = g_renderer_rgb_raster_expand?ctx->floor_span_rgb_cache[floor_pal_level]:NULL;
            uint32_t u_pf = u_fp + (uint32_t)u_step * 8u;
            uint32_t v_pf = v_fp + (uint32_t)v_step * 8u;
            int i = 0;
#if AB3D_HAVE_SSE2
            if (!cw_col_major) for (; i <= span_len - 4; i += 4) {
                if (i + 8 < span_len) {
                    AB3D_PREFETCH_READ(&texture[((u_pf >> 14) & 0xFCu) | ((v_pf >> 6) & 0xFC00u)]);
                }
                uint8_t t0 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                u_fp += (uint32_t)u_step;
                v_fp += (uint32_t)v_step;
                uint8_t t1 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                u_fp += (uint32_t)u_step;
                v_fp += (uint32_t)v_step;
                uint8_t t2 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                u_fp += (uint32_t)u_step;
                v_fp += (uint32_t)v_step;
                uint8_t t3 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                u_fp += (uint32_t)u_step;
                v_fp += (uint32_t)v_step;
                u_pf += (uint32_t)u_step * 4u;
                v_pf += (uint32_t)v_step * 4u;

                uint32_t px4[4] = {
                    span_rgb[t0], span_rgb[t1], span_rgb[t2], span_rgb[t3]
                };
                _mm_storeu_si128((__m128i *)(void *)p32,
                                   _mm_loadu_si128((const __m128i *)(const void *)px4));
                uint16_t c0 = span_cw[t0];
                uint16_t c1 = span_cw[t1];
                uint16_t c2 = span_cw[t2];
                uint16_t c3 = span_cw[t3];
                __m128i qcw = _mm_set_epi16(0, 0, 0, 0,
                    (int16_t)c3, (int16_t)c2, (int16_t)c1, (int16_t)c0);
                _mm_storel_epi64((__m128i *)(void *)p16, qcw);
                RENDER_TAG_STORE(*(uint32_t *)(void *)p8, 0x01010101u);
                RENDER_TAG_ADVANCE(p8, 4);
                if(p32)p32 += 4;
                p16 += 4;
            }
#endif
            if (cw_col_major) {
                for (; i <= span_len - 4; i += 4) {
                    if (i + 8 < span_len) {
                        AB3D_PREFETCH_READ(&texture[((u_pf >> 14) & 0xFCu) | ((v_pf >> 6) & 0xFC00u)]);
                    }
                    uint8_t t0 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step;
                    v_fp += (uint32_t)v_step;
                    uint8_t t1 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step;
                    v_fp += (uint32_t)v_step;
                    uint8_t t2 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step;
                    v_fp += (uint32_t)v_step;
                    uint8_t t3 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step;
                    v_fp += (uint32_t)v_step;
                    u_pf += (uint32_t)u_step * 4u;
                    v_pf += (uint32_t)v_step * 4u;

                    RENDER_TAG_STORE(*(uint32_t *)(void *)p8, 0x01010101u);
                    RENDER_TAG_ADVANCE(p8, 4);
                    p32[0] = span_rgb[t0];
                    p32[1] = span_rgb[t1];
                    p32[2] = span_rgb[t2];
                    p32[3] = span_rgb[t3];
                    if(p32)p32 += 4;

                    AB3D_NT_STORE_PIXEL(&cwbuf[p16_idx], span_cw[t0]); p16_idx += cw_step_x;
                    AB3D_NT_STORE_PIXEL(&cwbuf[p16_idx], span_cw[t1]); p16_idx += cw_step_x;
                    AB3D_NT_STORE_PIXEL(&cwbuf[p16_idx], span_cw[t2]); p16_idx += cw_step_x;
                    AB3D_NT_STORE_PIXEL(&cwbuf[p16_idx], span_cw[t3]); p16_idx += cw_step_x;
                    p16 += 4;
                }
            }
            for (; i < span_len; i++) {
                if (i + 8 < span_len) {
                    AB3D_PREFETCH_READ(&texture[((u_pf >> 14) & 0xFCu) | ((v_pf >> 6) & 0xFC00u)]);
                }
                uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                u_fp += (uint32_t)u_step;
                v_fp += (uint32_t)v_step;
                u_pf += (uint32_t)u_step;
                v_pf += (uint32_t)v_step;

                RENDER_TAG_STORE(*p8++, 1);
                *p32++ = span_rgb[texel];
                FLOOR_CW_STORE_P16(span_cw[texel]);
            }
        } else {
            uint8_t *p8 = row8;
            RendererPixel *p16 = row16;
            size_t p16_idx = row16_idx;
            uint32_t u_pf = u_fp + (uint32_t)u_step * 8u;
            uint32_t v_pf = v_fp + (uint32_t)v_step * 8u;
            int i = 0;
#if AB3D_HAVE_SSE2
            if (!cw_col_major) for (; i <= span_len - 4; i += 4) {
                if (i + 8 < span_len) {
                    AB3D_PREFETCH_READ(&texture[((u_pf >> 14) & 0xFCu) | ((v_pf >> 6) & 0xFC00u)]);
                }
                uint8_t t0 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                u_fp += (uint32_t)u_step;
                v_fp += (uint32_t)v_step;
                uint8_t t1 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                u_fp += (uint32_t)u_step;
                v_fp += (uint32_t)v_step;
                uint8_t t2 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                u_fp += (uint32_t)u_step;
                v_fp += (uint32_t)v_step;
                uint8_t t3 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                u_fp += (uint32_t)u_step;
                v_fp += (uint32_t)v_step;
                u_pf += (uint32_t)u_step * 4u;
                v_pf += (uint32_t)v_step * 4u;

                uint16_t c0 = span_cw[t0];
                uint16_t c1 = span_cw[t1];
                uint16_t c2 = span_cw[t2];
                uint16_t c3 = span_cw[t3];
                __m128i qcw = _mm_set_epi16(0, 0, 0, 0,
                    (int16_t)c3, (int16_t)c2, (int16_t)c1, (int16_t)c0);
                _mm_storel_epi64((__m128i *)(void *)p16, qcw);
                RENDER_TAG_STORE(*(uint32_t *)(void *)p8, 0x01010101u);
                RENDER_TAG_ADVANCE(p8, 4);
                p16 += 4;
            }
#endif
            if (cw_col_major) {
                for (; i <= span_len - 4; i += 4) {
                    if (i + 8 < span_len) {
                        AB3D_PREFETCH_READ(&texture[((u_pf >> 14) & 0xFCu) | ((v_pf >> 6) & 0xFC00u)]);
                    }
                    uint8_t t0 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step;
                    v_fp += (uint32_t)v_step;
                    uint8_t t1 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step;
                    v_fp += (uint32_t)v_step;
                    uint8_t t2 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step;
                    v_fp += (uint32_t)v_step;
                    uint8_t t3 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step;
                    v_fp += (uint32_t)v_step;
                    u_pf += (uint32_t)u_step * 4u;
                    v_pf += (uint32_t)v_step * 4u;

                    RENDER_TAG_STORE(*(uint32_t *)(void *)p8, 0x01010101u);
                    RENDER_TAG_ADVANCE(p8, 4);
                    AB3D_NT_STORE_PIXEL(&cwbuf[p16_idx], span_cw[t0]); p16_idx += cw_step_x;
                    AB3D_NT_STORE_PIXEL(&cwbuf[p16_idx], span_cw[t1]); p16_idx += cw_step_x;
                    AB3D_NT_STORE_PIXEL(&cwbuf[p16_idx], span_cw[t2]); p16_idx += cw_step_x;
                    AB3D_NT_STORE_PIXEL(&cwbuf[p16_idx], span_cw[t3]); p16_idx += cw_step_x;
                    p16 += 4;
                }
            }
            for (; i < span_len; i++) {
                if (i + 8 < span_len) {
                    AB3D_PREFETCH_READ(&texture[((u_pf >> 14) & 0xFCu) | ((v_pf >> 6) & 0xFC00u)]);
                }
                uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                u_fp += (uint32_t)u_step;
                v_fp += (uint32_t)v_step;
                u_pf += (uint32_t)u_step;
                v_pf += (uint32_t)v_step;

                RENDER_TAG_STORE(*p8++, 1);
                FLOOR_CW_STORE_P16(span_cw[texel]);
            }
        }
        return;
    }

    if (is_water) {
        RendererZoneTraceFloorStats *water_trace_stats = (ctx && ctx->active_floor_trace_stats &&
                                  ctx->active_floor_trace_stats->active &&
                                  ctx->active_floor_trace_stats->is_water)
            ? ctx->active_floor_trace_stats
            : NULL;
        uint8_t *p8 = row8;
        uint32_t *p32 = row32;
        RendererPixel *p16 = row16;
        size_t p16_idx = row16_idx;
        size_t bg_i0 = water_refr_base0 + (size_t)xl;
        size_t bg_i1 = water_refr_base1 + (size_t)xl;
        size_t bg_cw_i0 = water_refr_cw_base0;
        size_t bg_cw_i1 = water_refr_cw_base1;
        const int water_has_file = (g_water_file && g_water_file_size >= 65536u);
        const int water_has_brighten = (g_water_brighten && g_water_brighten_size >= 512u);
        const int water_has_brighten_cw_lut = (g_water_brighten_cw_lut_ready && g_water_file_level_max <= 9u);
        const uint8_t *water_phase_lut = g_water_level_phase_lut_ready
            ? renderer_water_phase_data(g_water_src_phase & 7u)
            : NULL;
#ifdef AB3D_DOS
        if (!expand && water_has_file && water_has_brighten_cw_lut && water_phase_lut &&
            !water_trace_stats) {
            unsigned shade = ((uint32_t)dist & 0xFF00u) >> 8;
            if (shade > 12) shade = 12;
#ifdef AB3D_NATIVE_RGB565
            if(g_water_source.prepared) {
                dos_raster_water_prepared(row16, span_len, cwbuf + bg_cw_i0,
                    water_has_next_refr ? cwbuf + bg_cw_i1 : NULL,
                    (const uint16_t *)water_phase_lut, shade, g_water_off, water_refr_frac,
                    u_fp, v_fp, (uint32_t)u_step, (uint32_t)v_step);
            } else
#endif
            {
                dos_raster_water(row16, span_len, cwbuf + bg_cw_i0,
                    water_has_next_refr ? cwbuf + bg_cw_i1 : NULL,
                    water_phase_lut, shade, g_water_off, water_refr_frac,
                    u_fp, v_fp, (uint32_t)u_step, (uint32_t)v_step);
            }
            return;
        }
#endif
        const uint8_t *water_blend_nibble_lut = amiga12_blend_nibble_lut_ready
            ? renderer_blend_lut(water_refr_frac & 0xFFu)
            : NULL;
#ifdef AB3D_AMIGA
        if(!expand && water_has_file && water_has_brighten_cw_lut && water_phase_lut &&
           !water_trace_stats && (!water_has_next_refr || water_blend_nibble_lut)) {
            unsigned shade=((uint32_t)dist&0xff00u)>>8;
            if(shade>12)shade=12;
            renderer_amiga_water_span(row16,span_len,cwbuf+bg_cw_i0,
                water_has_next_refr?cwbuf+bg_cw_i1:NULL,g_water_src_phase&7u,shade,
                (uint16_t)g_water_off,water_refr_frac,water_blend_nibble_lut,u_fp,v_fp,u_step,v_step);
            return;
        }
#endif
        uint32_t dist_off = (((uint32_t)dist) & 0xFF00u) << 1;
        if (dist_off > (uint32_t)(12 * 512)) dist_off = (uint32_t)(12 * 512);

        if (!expand && water_has_file && water_has_brighten) {
            size_t water_file_lookup_span = (size_t)g_water_src_off + 65536u;
            size_t water_brighten_lookup_span = (size_t)dist_off + ((size_t)g_water_file_level_max << 9) + 512u;
            if ((water_phase_lut || g_water_file_size >= water_file_lookup_span) &&
                (water_has_brighten_cw_lut || g_water_brighten_size >= water_brighten_lookup_span)) {
                const uint8_t *water_file = water_phase_lut ? NULL : g_water_file;
                const uint8_t *water_brighten = g_water_brighten + (size_t)dist_off;
                const int water_brighten_row_base = (int)(dist_off >> 9);
                const int sample0_needs_back_buffer = 0;
                const int sample1_needs_back_buffer = 0;
                renderer_zone_trace_floor_stats_note_water_span(water_trace_stats,
                                                                (uint64_t)span_len,
                                                                1,
                                                                water_has_next_refr);

                /* Common stock-data path: every WaterFile/Brighten lookup is in-range,
                 * so avoid the per-pixel bounds checks and RGB-side bookkeeping. */
                if (!water_has_next_refr) {
                    if (!sample0_needs_back_buffer) {
                        if (water_phase_lut && water_has_brighten_cw_lut) {
                            for (int i = 0; i < span_len; i++, bg_i0++, bg_i1++, bg_cw_i0 += cw_step_x, bg_cw_i1 += cw_step_x) {
                                uint8_t u8 = (uint8_t)((u_fp >> 16) & 0xFFu);
                                uint8_t v8 = (uint8_t)((v_fp >> 16) & 0xFFu);
                                u_fp += (uint32_t)u_step;
                                v_fp += (uint32_t)v_step;

                                uint16_t d5_word = (uint16_t)(((uint16_t)v8 << 8) | (uint16_t)u8);
                                uint16_t water_d5 = (uint16_t)(d5_word + (uint16_t)g_water_off);
                                water_d5 &= 0x3F3Fu;
                                uint16_t water_idx = (uint16_t)((((water_d5 >> 8) & 0x3Fu) << 6) | (water_d5 & 0x3Fu));
                                uint8_t water_level = renderer_water_phase_level(water_phase_lut,water_idx);
                                uint16_t out_cw = renderer_water_color(water_brighten_row_base+water_level,renderer_pixel_gb_index(cwbuf[bg_cw_i0]));

                                RENDER_TAG_STORE(*p8++, 4);
                                if(p32)p32++;
                                FLOOR_CW_STORE_P16(out_cw);
                            }
                        } else {
                            for (int i = 0; i < span_len; i++, bg_i0++, bg_i1++, bg_cw_i0 += cw_step_x, bg_cw_i1 += cw_step_x) {
                                uint8_t u8 = (uint8_t)((u_fp >> 16) & 0xFFu);
                                uint8_t v8 = (uint8_t)((v_fp >> 16) & 0xFFu);
                                u_fp += (uint32_t)u_step;
                                v_fp += (uint32_t)v_step;

                                uint16_t d5_word = (uint16_t)(((uint16_t)v8 << 8) | (uint16_t)u8);
                                uint16_t water_d5 = (uint16_t)(d5_word + (uint16_t)g_water_off);
                                water_d5 &= 0x3F3Fu;
                                uint16_t water_idx = (uint16_t)((((water_d5 >> 8) & 0x3Fu) << 6) | (water_d5 & 0x3Fu));
                                uint8_t water_level = water_phase_lut
                                    ? renderer_water_phase_level(water_phase_lut,water_idx)
                                    : renderer_water_source_byte(water_file,((size_t)water_d5 << 2)+(size_t)g_water_src_off);

                                uint16_t bg_cw0 = cwbuf[bg_cw_i0];
                                uint16_t out_cw;
                                if (water_has_brighten_cw_lut) {
                                    out_cw = renderer_water_color(water_brighten_row_base+water_level,renderer_pixel_gb_index(bg_cw0));
                                } else {
                                    size_t bi0 = ((size_t)water_level << 9) + (size_t)(renderer_pixel_gb_index(bg_cw0)) * 2u;
                                    out_cw = renderer_pixel_from_be(water_brighten+bi0);
                                }

                                RENDER_TAG_STORE(*p8++, 4);
                                if(p32)p32++;
                                FLOOR_CW_STORE_P16(out_cw);
                            }
                        }
                    } else {
                        for (int i = 0; i < span_len; i++, bg_i0++, bg_i1++, bg_cw_i0 += cw_step_x, bg_cw_i1 += cw_step_x) {
                            uint8_t u8 = (uint8_t)((u_fp >> 16) & 0xFFu);
                            uint8_t v8 = (uint8_t)((v_fp >> 16) & 0xFFu);
                            u_fp += (uint32_t)u_step;
                            v_fp += (uint32_t)v_step;

                            uint16_t d5_word = (uint16_t)(((uint16_t)v8 << 8) | (uint16_t)u8);
                            uint16_t water_d5 = (uint16_t)(d5_word + (uint16_t)g_water_off);
                            water_d5 &= 0x3F3Fu;
                            uint16_t water_idx = (uint16_t)((((water_d5 >> 8) & 0x3Fu) << 6) | (water_d5 & 0x3Fu));
                            uint8_t water_level = water_phase_lut
                                ? renderer_water_phase_level(water_phase_lut,water_idx)
                                : renderer_water_source_byte(water_file,((size_t)water_d5 << 2)+(size_t)g_water_src_off);

                            uint16_t bg_cw0 = cwbuf[bg_cw_i0];
                            int sample0_back_buffer = 0;
                            renderer_zone_trace_floor_stats_note_water_sample0(water_trace_stats, sample0_back_buffer);

                            uint16_t out_cw;
                            if (water_has_brighten_cw_lut) {
                                out_cw = renderer_water_color(water_brighten_row_base+water_level,renderer_pixel_gb_index(bg_cw0));
                            } else {
                                size_t bi0 = ((size_t)water_level << 9) + (size_t)(renderer_pixel_gb_index(bg_cw0)) * 2u;
                                out_cw = renderer_pixel_from_be(water_brighten+bi0);
                            }

                            RENDER_TAG_STORE(*p8++, 4);
                            if(p32)p32++;
                            FLOOR_CW_STORE_P16(out_cw);
                        }
                    }
                } else {
                    if (!sample0_needs_back_buffer && !sample1_needs_back_buffer) {
                        if (water_phase_lut && water_has_brighten_cw_lut && water_blend_nibble_lut) {
                            for (int i = 0; i < span_len; i++, bg_i0++, bg_i1++, bg_cw_i0 += cw_step_x, bg_cw_i1 += cw_step_x) {
                                uint8_t u8 = (uint8_t)((u_fp >> 16) & 0xFFu);
                                uint8_t v8 = (uint8_t)((v_fp >> 16) & 0xFFu);
                                u_fp += (uint32_t)u_step;
                                v_fp += (uint32_t)v_step;

                                uint16_t d5_word = (uint16_t)(((uint16_t)v8 << 8) | (uint16_t)u8);
                                uint16_t water_d5 = (uint16_t)(d5_word + (uint16_t)g_water_off);
                                water_d5 &= 0x3F3Fu;
                                uint16_t water_idx = (uint16_t)((((water_d5 >> 8) & 0x3Fu) << 6) | (water_d5 & 0x3Fu));
                                uint8_t water_level = renderer_water_phase_level(water_phase_lut,water_idx);
                                const unsigned brighten_row=water_brighten_row_base+water_level;
                                uint16_t out_cw0 = renderer_water_color(brighten_row,renderer_pixel_gb_index(cwbuf[bg_cw_i0]));
                                uint16_t out_cw1 = renderer_water_color(brighten_row,renderer_pixel_gb_index(cwbuf[bg_cw_i1]));
                                uint16_t r4 = water_blend_nibble_lut[((((uint32_t)renderer_pixel_to_c12(out_cw0) >> 8) & 0xFu) << 4) | (((uint32_t)renderer_pixel_to_c12(out_cw1) >> 8) & 0xFu)];
                                uint16_t g4 = water_blend_nibble_lut[((((uint32_t)renderer_pixel_to_c12(out_cw0) >> 4) & 0xFu) << 4) | (((uint32_t)renderer_pixel_to_c12(out_cw1) >> 4) & 0xFu)];
                                uint16_t b4 = water_blend_nibble_lut[(((uint32_t)renderer_pixel_to_c12(out_cw0) & 0xFu) << 4) | ((uint32_t)renderer_pixel_to_c12(out_cw1) & 0xFu)];

                                RENDER_TAG_STORE(*p8++, 4);
                                if(p32)p32++;
                                FLOOR_CW_STORE_P16(renderer_pixel_from_c12((uint16_t)((r4 << 8) | (g4 << 4) | b4)));
                            }
                        } else {
                            for (int i = 0; i < span_len; i++, bg_i0++, bg_i1++, bg_cw_i0 += cw_step_x, bg_cw_i1 += cw_step_x) {
                                uint8_t u8 = (uint8_t)((u_fp >> 16) & 0xFFu);
                                uint8_t v8 = (uint8_t)((v_fp >> 16) & 0xFFu);
                                u_fp += (uint32_t)u_step;
                                v_fp += (uint32_t)v_step;

                                uint16_t d5_word = (uint16_t)(((uint16_t)v8 << 8) | (uint16_t)u8);
                                uint16_t water_d5 = (uint16_t)(d5_word + (uint16_t)g_water_off);
                                water_d5 &= 0x3F3Fu;
                                uint16_t water_idx = (uint16_t)((((water_d5 >> 8) & 0x3Fu) << 6) | (water_d5 & 0x3Fu));
                                uint8_t water_level = water_phase_lut
                                    ? renderer_water_phase_level(water_phase_lut,water_idx)
                                    : renderer_water_source_byte(water_file,((size_t)water_d5 << 2)+(size_t)g_water_src_off);

                                uint16_t bg_cw0 = cwbuf[bg_cw_i0];
                                uint16_t bg_cw1 = cwbuf[bg_cw_i1];
                                uint16_t out_cw0;
                                uint16_t out_cw1;
                                if (water_has_brighten_cw_lut) {
                                    const unsigned brighten_row=water_brighten_row_base+water_level;
                                    out_cw0 = renderer_water_color(brighten_row,renderer_pixel_gb_index(bg_cw0));
                                    out_cw1 = renderer_water_color(brighten_row,renderer_pixel_gb_index(bg_cw1));
                                } else {
                                    size_t bi0 = ((size_t)water_level << 9) + (size_t)(renderer_pixel_gb_index(bg_cw0)) * 2u;
                                    size_t bi1 = ((size_t)water_level << 9) + (size_t)(renderer_pixel_gb_index(bg_cw1)) * 2u;
                                    out_cw0 = renderer_pixel_from_be(water_brighten+bi0);
                                    out_cw1 = renderer_pixel_from_be(water_brighten+bi1);
                                }

                                RENDER_TAG_STORE(*p8++, 4);
                                if(p32)p32++;
                                if (water_blend_nibble_lut) {
                                    uint16_t r4 = water_blend_nibble_lut[((((uint32_t)renderer_pixel_to_c12(out_cw0) >> 8) & 0xFu) << 4) | (((uint32_t)renderer_pixel_to_c12(out_cw1) >> 8) & 0xFu)];
                                    uint16_t g4 = water_blend_nibble_lut[((((uint32_t)renderer_pixel_to_c12(out_cw0) >> 4) & 0xFu) << 4) | (((uint32_t)renderer_pixel_to_c12(out_cw1) >> 4) & 0xFu)];
                                    uint16_t b4 = water_blend_nibble_lut[(((uint32_t)renderer_pixel_to_c12(out_cw0) & 0xFu) << 4) | ((uint32_t)renderer_pixel_to_c12(out_cw1) & 0xFu)];
                                    FLOOR_CW_STORE_P16(renderer_pixel_from_c12((uint16_t)((r4 << 8) | (g4 << 4) | b4)));
                                } else {
                                    FLOOR_CW_STORE_P16(blend_amiga12(out_cw0, out_cw1, (uint32_t)water_refr_frac));
                                }
                            }
                        }
                    } else {
                        for (int i = 0; i < span_len; i++, bg_i0++, bg_i1++, bg_cw_i0 += cw_step_x, bg_cw_i1 += cw_step_x) {
                            uint8_t u8 = (uint8_t)((u_fp >> 16) & 0xFFu);
                            uint8_t v8 = (uint8_t)((v_fp >> 16) & 0xFFu);
                            u_fp += (uint32_t)u_step;
                            v_fp += (uint32_t)v_step;

                            uint16_t d5_word = (uint16_t)(((uint16_t)v8 << 8) | (uint16_t)u8);
                            uint16_t water_d5 = (uint16_t)(d5_word + (uint16_t)g_water_off);
                            water_d5 &= 0x3F3Fu;
                            uint16_t water_idx = (uint16_t)((((water_d5 >> 8) & 0x3Fu) << 6) | (water_d5 & 0x3Fu));
                            uint8_t water_level = water_phase_lut
                                ? renderer_water_phase_level(water_phase_lut,water_idx)
                                : renderer_water_source_byte(water_file,((size_t)water_d5 << 2)+(size_t)g_water_src_off);

                            uint16_t bg_cw0 = cwbuf[bg_cw_i0];
                            int sample0_back_buffer = 0;
                            renderer_zone_trace_floor_stats_note_water_sample0(water_trace_stats, sample0_back_buffer);
                            uint16_t bg_cw1 = cwbuf[bg_cw_i1];
                            int sample1_back_buffer = 0;
                            renderer_zone_trace_floor_stats_note_water_sample1(water_trace_stats, sample1_back_buffer);

                            uint16_t out_cw0;
                            uint16_t out_cw1;
                            if (water_has_brighten_cw_lut) {
                                const unsigned brighten_row=water_brighten_row_base+water_level;
                                out_cw0 = renderer_water_color(brighten_row,renderer_pixel_gb_index(bg_cw0));
                                out_cw1 = renderer_water_color(brighten_row,renderer_pixel_gb_index(bg_cw1));
                            } else {
                                size_t bi0 = ((size_t)water_level << 9) + (size_t)(renderer_pixel_gb_index(bg_cw0)) * 2u;
                                size_t bi1 = ((size_t)water_level << 9) + (size_t)(renderer_pixel_gb_index(bg_cw1)) * 2u;
                                out_cw0 = renderer_pixel_from_be(water_brighten+bi0);
                                out_cw1 = renderer_pixel_from_be(water_brighten+bi1);
                            }

                            RENDER_TAG_STORE(*p8++, 4);
                            if(p32)p32++;
                            if (water_blend_nibble_lut) {
                                uint16_t r4 = water_blend_nibble_lut[((((uint32_t)renderer_pixel_to_c12(out_cw0) >> 8) & 0xFu) << 4) | (((uint32_t)renderer_pixel_to_c12(out_cw1) >> 8) & 0xFu)];
                                uint16_t g4 = water_blend_nibble_lut[((((uint32_t)renderer_pixel_to_c12(out_cw0) >> 4) & 0xFu) << 4) | (((uint32_t)renderer_pixel_to_c12(out_cw1) >> 4) & 0xFu)];
                                uint16_t b4 = water_blend_nibble_lut[(((uint32_t)renderer_pixel_to_c12(out_cw0) & 0xFu) << 4) | ((uint32_t)renderer_pixel_to_c12(out_cw1) & 0xFu)];
                                FLOOR_CW_STORE_P16(renderer_pixel_from_c12((uint16_t)((r4 << 8) | (g4 << 4) | b4)));
                            } else {
                                FLOOR_CW_STORE_P16(blend_amiga12(out_cw0, out_cw1, (uint32_t)water_refr_frac));
                            }
                        }
                    }
                }
                return;
            }
        }

        renderer_zone_trace_floor_stats_note_water_span(water_trace_stats,
                                                        (uint64_t)span_len,
                                                        0,
                                                        water_has_next_refr);

        for (int i = 0; i < span_len; i++, bg_i0++, bg_i1++, bg_cw_i0 += cw_step_x, bg_cw_i1 += cw_step_x) {
            uint8_t u8 = (uint8_t)((u_fp >> 16) & 0xFFu);
            uint8_t v8 = (uint8_t)((v_fp >> 16) & 0xFFu);
            u_fp += (uint32_t)u_step;
            v_fp += (uint32_t)v_step;

            /* Amiga-style textured water: refract existing pixels instead of drawing a solid color. */
            uint16_t d5_word = (uint16_t)(((uint16_t)v8 << 8) | (uint16_t)u8);
            uint16_t water_d5 = (uint16_t)(d5_word + (uint16_t)g_water_off);
            water_d5 &= 0x3F3Fu;
            uint16_t water_idx = (uint16_t)((((water_d5 >> 8) & 0x3Fu) << 6) | (water_d5 & 0x3Fu));
            uint8_t water_level = 0;

            if (water_has_file) {
                if (water_phase_lut) {
                    water_level = renderer_water_phase_level(water_phase_lut,water_idx);
                } else {
                    size_t wi = ((size_t)water_d5 << 2) + (size_t)g_water_src_off;
                    if (wi < g_water_file_size) {
                        water_level = renderer_water_source_byte(g_water_file,wi);
                    }
                }
            } else if (texture) {
                uint32_t tex_idx = (((uint32_t)v8 & 63u) << 10) | (((uint32_t)water_d5 & 63u) << 2);
                water_level = (uint8_t)(texture[tex_idx] >> 4);
            }

            uint16_t bg_cw0 = cwbuf[bg_cw_i0];
            uint32_t bg0 = 0;
            if (expand)
                bg0 = rgb[bg_i0];
            uint8_t bg_sample0 = (uint8_t)(renderer_pixel_gb_index(bg_cw0));

            uint32_t bg1 = bg0;
            uint16_t bg_cw1 = bg_cw0;
            uint8_t bg_sample1 = bg_sample0;
            if (water_has_next_refr) {
                bg_cw1 = cwbuf[bg_cw_i1];
                if (expand)
                    bg1 = rgb[bg_i1];
                bg_sample1 = (uint8_t)(renderer_pixel_gb_index(bg_cw1));
            }

            uint32_t out = 0;
            uint16_t out_cw;
            if (water_has_brighten) {
                /* Amiga texturedwater:
                 *   d0 = WaterFile word, then move.b sampled_pixel_lowbyte,d0,
                 *   output = brightentab[d0]. */
                size_t bi0 = (size_t)dist_off + ((size_t)water_level << 9) + (size_t)bg_sample0 * 2u;
                uint32_t out0 = 0;
                uint16_t out_cw0;
                if (bi0 + 1u < g_water_brighten_size) {
                    out_cw0 = renderer_pixel_from_be(g_water_brighten+bi0);
                    if (expand)
                        out0 = renderer_pixel_to_argb(out_cw0);
                } else {
                    out_cw0 = bg_cw0;
                    if (expand)
                        out0 = bg0;
                }

                if (water_has_next_refr) {
                    size_t bi1 = (size_t)dist_off + ((size_t)water_level << 9) + (size_t)bg_sample1 * 2u;
                    uint32_t out1 = 0;
                    uint16_t out_cw1;
                    if (bi1 + 1u < g_water_brighten_size) {
                        out_cw1 = renderer_pixel_from_be(g_water_brighten+bi1);
                        if (expand)
                            out1 = renderer_pixel_to_argb(out_cw1);
                    } else {
                        out_cw1 = bg_cw1;
                        if (expand)
                            out1 = bg1;
                    }
                    if (expand) {
                        out = blend_argb(out0, out1, (uint32_t)water_refr_frac);
                        out_cw = argb_to_amiga12(out);
                    } else {
                        out_cw = blend_amiga12(out_cw0, out_cw1, (uint32_t)water_refr_frac);
                    }
                } else {
                    if (expand)
                        out = out0;
                    out_cw = out_cw0;
                }
            } else {
                /* Fallback when brighten table is missing. */
                if (expand) {
                    uint32_t bg = water_has_next_refr ? blend_argb(bg0, bg1, (uint32_t)water_refr_frac) : bg0;
                    uint32_t br = (bg >> 16) & 0xFFu;
                    uint32_t bg_g = (bg >> 8) & 0xFFu;
                    uint32_t bb = bg & 0xFFu;
                    uint32_t shade = 160u + ((uint32_t)water_level * 6u);
                    uint32_t r = (br * ((shade > 96u) ? (shade - 96u) : 0u)) >> 8;
                    uint32_t g = (bg_g * shade) >> 8;
                    uint32_t b = (bb * (shade + 28u)) >> 8;
                    b += 10u;
                    if (r > 255u) r = 255u;
                    if (g > 255u) g = 255u;
                    if (b > 255u) b = 255u;
                    out = blend_argb(bg, RENDER_RGB_RASTER_PIXEL((r << 16) | (g << 8) | b), 120u);
                    out_cw = argb_to_amiga12(out);
                } else {
                    uint16_t bg_cw = water_has_next_refr
                        ? blend_amiga12(bg_cw0, bg_cw1, (uint32_t)water_refr_frac)
                        : bg_cw0;
                    uint16_t bg_c12=renderer_pixel_to_c12(bg_cw);
                    uint32_t br = (((uint32_t)bg_c12 >> 8) & 0xFu) * 0x11u;
                    uint32_t bg_g = (((uint32_t)bg_c12 >> 4) & 0xFu) * 0x11u;
                    uint32_t bb = ((uint32_t)bg_c12 & 0xFu) * 0x11u;
                    uint32_t shade = 160u + ((uint32_t)water_level * 6u);
                    uint32_t r = (br * ((shade > 96u) ? (shade - 96u) : 0u)) >> 8;
                    uint32_t g = (bg_g * shade) >> 8;
                    uint32_t b = (bb * (shade + 28u)) >> 8;
                    b += 10u;
                    if (r > 255u) r = 255u;
                    if (g > 255u) g = 255u;
                    if (b > 255u) b = 255u;
                    {
                        uint16_t tint_cw = (uint16_t)(((uint16_t)byte_to_nibble_lut[r] << 8)
                                                    | ((uint16_t)byte_to_nibble_lut[g] << 4)
                                                    |  (uint16_t)byte_to_nibble_lut[b]);
                        out_cw = blend_amiga12(bg_cw, renderer_pixel_from_c12(tint_cw), 120u);
                    }
                }
            }

            RENDER_TAG_STORE(*p8++, 4); /* Desktop water tracing tag. */
            if (expand)
                *p32++ = out;
            else
                if(p32)p32++;
            FLOOR_CW_STORE_P16(out_cw);
        }
        return;
    }

    /* Gouraud floor path (Amiga GOURSEL floor/roof): interpolate brightness levels across the span. */
    int32_t gour_level_fp = 0;
    int32_t gour_level_step = 0;
    int32_t gour_bright_fp = 0;
    int32_t gour_bright_step = 0;
#ifdef AB3D_DOS
    int gour_level_min = 0, gour_level_max = 0;
#endif
    const int dist_add = (dist >> 7);
    if (use_gour) {
        const int need_gour_bright = (g_debug_floor_gouraud_only || !(texture && pal_lut_src));
        /* Use the full original polygon span (x_left..x_right) for the gradient, then
         * advance to the clipped draw start xl.  Using the clipped width (xr-xl) here
         * was the column-strip shading artifact: strips with a clipped left edge would
         * start at the wrong brightness and step at the wrong rate. */
        int full_span_w = (int)shade_x_right - (int)shade_x_left;
        int left_level = left_brightness + dist_add;
        int right_level = right_brightness + dist_add;
        if (left_level < 0) left_level = 0;
        if (right_level < 0) right_level = 0;
        left_level >>= 1;
        right_level >>= 1;
        if (left_level > 14) left_level = 14;
        if (right_level > 14) right_level = 14;
#ifdef AB3D_DOS
        /* Clipping only shortens this gradient; every sampled level remains
         * between its original clamped endpoints, including reversed ramps. */
        gour_level_min = left_level < right_level ? left_level : right_level;
        gour_level_max = left_level > right_level ? left_level : right_level;
#endif
        gour_level_step  = (full_span_w > 0) ? (int32_t)(((int64_t)(right_level      - left_level)      << 16) / full_span_w) : 0;
        /* Advance from the polygon's left edge to the clipped draw start. */
        int clip_advance = xl - (int)shade_x_left;
        gour_level_fp  = ((int32_t)left_level      << 16) + (int32_t)((int64_t)gour_level_step  * clip_advance);
        if (need_gour_bright) {
            gour_bright_step = (full_span_w > 0) ? (int32_t)(((int64_t)(right_brightness - left_brightness) << 16) / full_span_w) : 0;
            gour_bright_fp = ((int32_t)left_brightness << 16) + (int32_t)((int64_t)gour_bright_step * clip_advance);
        }
    }

    if (g_debug_floor_gouraud_only && !is_water) {
        for (int i = 0; i < span_len; i++) {
            int g;
            if (use_gour) {
                int gour_bright = (int)(gour_bright_fp >> 16);
                gour_bright_fp += gour_bright_step;
                /* Raw Gouraud term only: map signed brightness around mid-gray. */
                g = 128 + gour_bright * 4;
                if (g < 0) g = 0;
                if (g > 255) g = 255;
            } else {
                g = 96;
            }
            uint32_t argb = RENDER_RGB_RASTER_PIXEL(((uint32_t)g << 16) | ((uint32_t)g << 8) | (uint32_t)g);
            RENDER_TAG_STORE(*row8++, 1);
            RASTER_PUT_PP(&row32, argb);
            FLOOR_CW_STORE_ROW(argb_to_amiga12(argb));
        }
        return;
    }

    if (texture && pal_lut_src) {
        uint8_t *p8 = row8;
        uint32_t *p32 = row32;
        RendererPixel *p16 = row16;
        size_t p16_idx = row16_idx;

        if (use_gour) {
#ifdef AB3D_DOS
            for (int level = gour_level_min; level <= gour_level_max; level++) {
                if (ctx->floor_pal_cache_src != pal_lut_src || !ctx->floor_pal_cache_valid[level]) {
                    const RendererPixel *prepared;
                    floor_span_prepare_pal_cache(ctx, pal_lut_src, level, &prepared);
                }
            }
#else
            floor_span_prepare_pal_cache_all_levels(ctx, pal_lut_src);
#endif
            const RendererPixel *const *gour_cw_levels = ctx->floor_pal_cw_levels;
            const uint32_t *const *gour_rgb_levels = ctx->floor_pal_rgb_levels;
#ifdef AB3D_DOS
            /* Keep the gradient loop's live state small on the 486. The desktop
             * four-pixel batches hold four levels and four texels at once. */
#ifdef AB3D_NATIVE_RGB565
            const RendererPixel (*dos_palettes)[256] = (const void *)pal_lut_src;
#else
            const RendererPixel (*dos_palettes)[256] = ctx->floor_span_cw_cache;
#endif
            if (gour_level_step != 0) {
                dos_raster_floor_gouraud(row16, span_len, texture, dos_palettes,
                                         u_fp, v_fp, u_step, v_step,
                                         gour_level_fp, gour_level_step);
                return;
            }
            dos_raster_floor(row16, span_len, texture, gour_cw_levels[gour_level_fp >> 16],
                             u_fp, v_fp, u_step, v_step);
            return;
#endif
            uint32_t u_pf = u_fp + (uint32_t)u_step * 8u;
            uint32_t v_pf = v_fp + (uint32_t)v_step * 8u;

            /* Exact fast lane: if Gouraud level does not change across the span,
             * run the same constant-level texture loop as non-Gouraud. */
            if (gour_level_step == 0) {
                int level = (int)(gour_level_fp >> 16);
                const RendererPixel *span_cw;
                const uint32_t *span_rgb;

                if (level < 0) level = 0;
                if (level >= FLOOR_PAL_LEVEL_COUNT) level = FLOOR_PAL_LEVEL_COUNT - 1;
                span_cw = gour_cw_levels[level];
                span_rgb = gour_rgb_levels[level];

                if (expand) {
                    int i = 0;
                    for (; i <= span_len - 4; i += 4) {
                        if (i + 8 < span_len) {
                            AB3D_PREFETCH_READ(&texture[((u_pf >> 14) & 0xFCu) | ((v_pf >> 6) & 0xFC00u)]);
                        }

                        uint8_t t0 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                        u_fp += (uint32_t)u_step; v_fp += (uint32_t)v_step;
                        uint8_t t1 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                        u_fp += (uint32_t)u_step; v_fp += (uint32_t)v_step;
                        uint8_t t2 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                        u_fp += (uint32_t)u_step; v_fp += (uint32_t)v_step;
                        uint8_t t3 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                        u_fp += (uint32_t)u_step; v_fp += (uint32_t)v_step;
                        u_pf += (uint32_t)u_step * 4u;
                        v_pf += (uint32_t)v_step * 4u;

                        RENDER_TAG_STORE(*p8++, 1); *p32++ = span_rgb[t0]; FLOOR_CW_STORE_P16(span_cw[t0]);
                        RENDER_TAG_STORE(*p8++, 1); *p32++ = span_rgb[t1]; FLOOR_CW_STORE_P16(span_cw[t1]);
                        RENDER_TAG_STORE(*p8++, 1); *p32++ = span_rgb[t2]; FLOOR_CW_STORE_P16(span_cw[t2]);
                        RENDER_TAG_STORE(*p8++, 1); *p32++ = span_rgb[t3]; FLOOR_CW_STORE_P16(span_cw[t3]);
                    }

                    for (; i < span_len; i++) {
                        if (i + 8 < span_len) {
                            AB3D_PREFETCH_READ(&texture[((u_pf >> 14) & 0xFCu) | ((v_pf >> 6) & 0xFC00u)]);
                        }

                        uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                        u_fp += (uint32_t)u_step;
                        v_fp += (uint32_t)v_step;
                        u_pf += (uint32_t)u_step;
                        v_pf += (uint32_t)v_step;

                        RENDER_TAG_STORE(*p8++, 1);
                        *p32++ = span_rgb[texel];
                        FLOOR_CW_STORE_P16(span_cw[texel]);
                    }
                } else {
                    int i = 0;
                    for (; i <= span_len - 4; i += 4) {
                        if (i + 8 < span_len) {
                            AB3D_PREFETCH_READ(&texture[((u_pf >> 14) & 0xFCu) | ((v_pf >> 6) & 0xFC00u)]);
                        }

                        uint8_t t0 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                        u_fp += (uint32_t)u_step; v_fp += (uint32_t)v_step;
                        uint8_t t1 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                        u_fp += (uint32_t)u_step; v_fp += (uint32_t)v_step;
                        uint8_t t2 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                        u_fp += (uint32_t)u_step; v_fp += (uint32_t)v_step;
                        uint8_t t3 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                        u_fp += (uint32_t)u_step; v_fp += (uint32_t)v_step;
                        u_pf += (uint32_t)u_step * 4u;
                        v_pf += (uint32_t)v_step * 4u;

                        RENDER_TAG_STORE(*p8++, 1); FLOOR_CW_STORE_P16(span_cw[t0]);
                        RENDER_TAG_STORE(*p8++, 1); FLOOR_CW_STORE_P16(span_cw[t1]);
                        RENDER_TAG_STORE(*p8++, 1); FLOOR_CW_STORE_P16(span_cw[t2]);
                        RENDER_TAG_STORE(*p8++, 1); FLOOR_CW_STORE_P16(span_cw[t3]);
                    }

                    for (; i < span_len; i++) {
                        if (i + 8 < span_len) {
                            AB3D_PREFETCH_READ(&texture[((u_pf >> 14) & 0xFCu) | ((v_pf >> 6) & 0xFC00u)]);
                        }

                        uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                        u_fp += (uint32_t)u_step;
                        v_fp += (uint32_t)v_step;
                        u_pf += (uint32_t)u_step;
                        v_pf += (uint32_t)v_step;

                        RENDER_TAG_STORE(*p8++, 1);
                        FLOOR_CW_STORE_P16(span_cw[texel]);
                    }
                }
                return;
            }

            if (expand) {
                int i = 0;
                for (; i <= span_len - 4; i += 4) {
                    if (i + 8 < span_len) {
                        AB3D_PREFETCH_READ(&texture[((u_pf >> 14) & 0xFCu) | ((v_pf >> 6) & 0xFC00u)]);
                    }

                    int g0 = (int)(gour_level_fp >> 16); gour_level_fp += gour_level_step;
                    int g1 = (int)(gour_level_fp >> 16); gour_level_fp += gour_level_step;
                    int g2 = (int)(gour_level_fp >> 16); gour_level_fp += gour_level_step;
                    int g3 = (int)(gour_level_fp >> 16); gour_level_fp += gour_level_step;
                    if (g0 < 0) g0 = 0; if (g0 >= FLOOR_PAL_LEVEL_COUNT) g0 = FLOOR_PAL_LEVEL_COUNT - 1;
                    if (g1 < 0) g1 = 0; if (g1 >= FLOOR_PAL_LEVEL_COUNT) g1 = FLOOR_PAL_LEVEL_COUNT - 1;
                    if (g2 < 0) g2 = 0; if (g2 >= FLOOR_PAL_LEVEL_COUNT) g2 = FLOOR_PAL_LEVEL_COUNT - 1;
                    if (g3 < 0) g3 = 0; if (g3 >= FLOOR_PAL_LEVEL_COUNT) g3 = FLOOR_PAL_LEVEL_COUNT - 1;

                    uint8_t t0 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step; v_fp += (uint32_t)v_step;
                    uint8_t t1 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step; v_fp += (uint32_t)v_step;
                    uint8_t t2 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step; v_fp += (uint32_t)v_step;
                    uint8_t t3 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step; v_fp += (uint32_t)v_step;
                    u_pf += (uint32_t)u_step * 4u;
                    v_pf += (uint32_t)v_step * 4u;

                    RENDER_TAG_STORE(*p8++, 1); *p32++ = gour_rgb_levels[g0][t0]; FLOOR_CW_STORE_P16(gour_cw_levels[g0][t0]);
                    RENDER_TAG_STORE(*p8++, 1); *p32++ = gour_rgb_levels[g1][t1]; FLOOR_CW_STORE_P16(gour_cw_levels[g1][t1]);
                    RENDER_TAG_STORE(*p8++, 1); *p32++ = gour_rgb_levels[g2][t2]; FLOOR_CW_STORE_P16(gour_cw_levels[g2][t2]);
                    RENDER_TAG_STORE(*p8++, 1); *p32++ = gour_rgb_levels[g3][t3]; FLOOR_CW_STORE_P16(gour_cw_levels[g3][t3]);
                }

                for (; i < span_len; i++) {
                    if (i + 8 < span_len) {
                        AB3D_PREFETCH_READ(&texture[((u_pf >> 14) & 0xFCu) | ((v_pf >> 6) & 0xFC00u)]);
                    }

                    int gour_level = (int)(gour_level_fp >> 16);
                    gour_level_fp += gour_level_step;
                    if (gour_level < 0) gour_level = 0;
                    if (gour_level >= FLOOR_PAL_LEVEL_COUNT) gour_level = FLOOR_PAL_LEVEL_COUNT - 1;

                    uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step;
                    v_fp += (uint32_t)v_step;
                    u_pf += (uint32_t)u_step;
                    v_pf += (uint32_t)v_step;

                    RENDER_TAG_STORE(*p8++, 1);
                    *p32++ = gour_rgb_levels[gour_level][texel];
                    FLOOR_CW_STORE_P16(gour_cw_levels[gour_level][texel]);
                }
            } else {
                int i = 0;
                for (; i <= span_len - 4; i += 4) {
                    if (i + 8 < span_len) {
                        AB3D_PREFETCH_READ(&texture[((u_pf >> 14) & 0xFCu) | ((v_pf >> 6) & 0xFC00u)]);
                    }

                    int g0 = (int)(gour_level_fp >> 16); gour_level_fp += gour_level_step;
                    int g1 = (int)(gour_level_fp >> 16); gour_level_fp += gour_level_step;
                    int g2 = (int)(gour_level_fp >> 16); gour_level_fp += gour_level_step;
                    int g3 = (int)(gour_level_fp >> 16); gour_level_fp += gour_level_step;
                    if (g0 < 0) g0 = 0; if (g0 >= FLOOR_PAL_LEVEL_COUNT) g0 = FLOOR_PAL_LEVEL_COUNT - 1;
                    if (g1 < 0) g1 = 0; if (g1 >= FLOOR_PAL_LEVEL_COUNT) g1 = FLOOR_PAL_LEVEL_COUNT - 1;
                    if (g2 < 0) g2 = 0; if (g2 >= FLOOR_PAL_LEVEL_COUNT) g2 = FLOOR_PAL_LEVEL_COUNT - 1;
                    if (g3 < 0) g3 = 0; if (g3 >= FLOOR_PAL_LEVEL_COUNT) g3 = FLOOR_PAL_LEVEL_COUNT - 1;

                    uint8_t t0 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step; v_fp += (uint32_t)v_step;
                    uint8_t t1 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step; v_fp += (uint32_t)v_step;
                    uint8_t t2 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step; v_fp += (uint32_t)v_step;
                    uint8_t t3 = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step; v_fp += (uint32_t)v_step;
                    u_pf += (uint32_t)u_step * 4u;
                    v_pf += (uint32_t)v_step * 4u;

                    RENDER_TAG_STORE(*p8++, 1); FLOOR_CW_STORE_P16(gour_cw_levels[g0][t0]);
                    RENDER_TAG_STORE(*p8++, 1); FLOOR_CW_STORE_P16(gour_cw_levels[g1][t1]);
                    RENDER_TAG_STORE(*p8++, 1); FLOOR_CW_STORE_P16(gour_cw_levels[g2][t2]);
                    RENDER_TAG_STORE(*p8++, 1); FLOOR_CW_STORE_P16(gour_cw_levels[g3][t3]);
                }

                for (; i < span_len; i++) {
                    if (i + 8 < span_len) {
                        AB3D_PREFETCH_READ(&texture[((u_pf >> 14) & 0xFCu) | ((v_pf >> 6) & 0xFC00u)]);
                    }

                    int gour_level = (int)(gour_level_fp >> 16);
                    gour_level_fp += gour_level_step;
                    if (gour_level < 0) gour_level = 0;
                    if (gour_level >= FLOOR_PAL_LEVEL_COUNT) gour_level = FLOOR_PAL_LEVEL_COUNT - 1;

                    uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step;
                    v_fp += (uint32_t)v_step;
                    u_pf += (uint32_t)u_step;
                    v_pf += (uint32_t)v_step;

                    RENDER_TAG_STORE(*p8++, 1);
                    FLOOR_CW_STORE_P16(gour_cw_levels[gour_level][texel]);
                }
            }
            return;
        }

        {
            const uint8_t *lut = pal_lut_src + floor_pal_level * 512;
            if (expand) {
                uint32_t u_pf = u_fp + (uint32_t)u_step * 8u;
                uint32_t v_pf = v_fp + (uint32_t)v_step * 8u;
                for (int i = 0; i < span_len; i++) {
                    if (i + 8 < span_len) {
                        AB3D_PREFETCH_READ(&texture[((u_pf >> 14) & 0xFCu) | ((v_pf >> 6) & 0xFC00u)]);
                    }
                    uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step;
                    v_fp += (uint32_t)v_step;
                    u_pf += (uint32_t)u_step;
                    v_pf += (uint32_t)v_step;
                    uint16_t out_cw = renderer_pixel_from_palette(lut+texel*2);

                    RENDER_TAG_STORE(*p8++, 1);
                    *p32++ = renderer_pixel_to_argb(out_cw);
                    FLOOR_CW_STORE_P16(out_cw);
                }
            } else {
                uint32_t u_pf = u_fp + (uint32_t)u_step * 8u;
                uint32_t v_pf = v_fp + (uint32_t)v_step * 8u;
                for (int i = 0; i < span_len; i++) {
                    if (i + 8 < span_len) {
                        AB3D_PREFETCH_READ(&texture[((u_pf >> 14) & 0xFCu) | ((v_pf >> 6) & 0xFC00u)]);
                    }
                    uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                    u_fp += (uint32_t)u_step;
                    v_fp += (uint32_t)v_step;
                    u_pf += (uint32_t)u_step;
                    v_pf += (uint32_t)v_step;
                    uint16_t out_cw = renderer_pixel_from_palette(lut+texel*2);

                    RENDER_TAG_STORE(*p8++, 1);
                    FLOOR_CW_STORE_P16(out_cw);
                }
            }
            return;
        }
    }

    if (texture) {
        uint8_t *p8 = row8;
        uint32_t *p32 = row32;
        RendererPixel *p16 = row16;
        size_t p16_idx = row16_idx;

        if (use_gour) {
            for (int i = 0; i < span_len; i++) {
                int gour_bright = (int)(gour_bright_fp >> 16);
                gour_bright_fp += gour_bright_step;
                int d6 = dist_add + (gour_bright * 2);
                if (d6 < 0) d6 = 0;
                if (d6 > 64) d6 = 64;
                int gour_gray = (64 - d6) * 255 / 64;

                uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                u_fp += (uint32_t)u_step;
                v_fp += (uint32_t)v_step;

                int lit = ((int)texel * gour_gray) >> 8;
                uint32_t argb = RENDER_RGB_RASTER_PIXEL(((uint32_t)lit << 16) | ((uint32_t)lit << 8) | (uint32_t)lit);
                RENDER_TAG_STORE(*p8++, 1);
                RASTER_PUT_PP(&p32, argb);
                FLOOR_CW_STORE_P16(argb_to_amiga12(argb));
            }
            return;
        }

        for (int i = 0; i < span_len; i++) {
            uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
            u_fp += (uint32_t)u_step;
            v_fp += (uint32_t)v_step;
            int lit = ((int)texel * gray) >> 8;
            uint32_t argb = RENDER_RGB_RASTER_PIXEL(((uint32_t)lit << 16) | ((uint32_t)lit << 8) | (uint32_t)lit);
            RENDER_TAG_STORE(*row8++, 1);
            RASTER_PUT_PP(&row32, argb);
            FLOOR_CW_STORE_ROW(argb_to_amiga12(argb));
        }
        return;
    }

    if (use_gour) {
        for (int i = 0; i < span_len; i++) {
            int gour_bright = (int)(gour_bright_fp >> 16);
            gour_bright_fp += gour_bright_step;
            int d6 = dist_add + (gour_bright * 2);
            if (d6 < 0) d6 = 0;
            if (d6 > 64) d6 = 64;
            int g = (64 - d6) * 255 / 64;
            uint32_t argb = RENDER_RGB_RASTER_PIXEL(((uint32_t)g << 16) | ((uint32_t)g << 8) | (uint32_t)g);
            RENDER_TAG_STORE(*row8++, 1);
            RASTER_PUT_PP(&row32, argb);
            FLOOR_CW_STORE_ROW(argb_to_amiga12(argb));
        }
    } else {
        uint32_t argb = RENDER_RGB_RASTER_PIXEL(((uint32_t)gray << 16) | ((uint32_t)gray << 8) | (uint32_t)gray);
        uint16_t out_cw = argb_to_amiga12(argb);
        for (int i = 0; i < span_len; i++) {
            RENDER_TAG_STORE(*row8++, 1);
            RASTER_PUT_PP(&row32, argb);
            FLOOR_CW_STORE_ROW(out_cw);
        }
    }

#undef FLOOR_CW_STORE_ROW
#undef FLOOR_CW_STORE_P16
}

void renderer_draw_floor_span(int16_t y, int16_t x_left, int16_t x_right,
                              int32_t floor_height, const uint8_t *texture, const uint8_t *floor_pal,
                              int16_t brightness, int16_t left_brightness, int16_t right_brightness,
                              int16_t use_gouraud,
                              int16_t scaleval, int is_water,
                              int16_t water_rows_left)
{
    FloorDrawCommon common;
    renderer_floor_prepare_common(&common, &g_renderer, floor_height, scaleval, false);
    RenderSliceContext ctx;
    render_slice_context_init(&ctx, g_renderer.left_clip, g_renderer.right_clip,
                              g_renderer.top_clip, g_renderer.bot_clip);
    renderer_draw_floor_span_ctx(&ctx, y, x_left, x_right, x_left, x_right, &common, texture, floor_pal,
                                 brightness, left_brightness, right_brightness, use_gouraud,
                                 is_water, water_rows_left);
}

typedef struct {
    int16_t le;
    int16_t re;
    int32_t u_step;
    int32_t v_step;
    uint32_t u_base;
    uint32_t v_base;
    int32_t bright_base_fp;
    int32_t bright_step_fp;
    int32_t bright_col_fp;
    int16_t bright_term;
    const RendererPixel *span_cw;
    const uint32_t *span_rgb;
    uint32_t u_col;
    uint32_t v_col;
    int16_t next_x;
} FloorRowFast;

static AB3D_THREAD_LOCAL FloorRowFast *g_floor_fast_rows_scratch = NULL;
static AB3D_THREAD_LOCAL int g_floor_fast_rows_capacity = 0;
static AB3D_THREAD_LOCAL int16_t *g_floor_fast_col_top_scratch = NULL;
static AB3D_THREAD_LOCAL int16_t *g_floor_fast_col_bot_scratch = NULL;
static AB3D_THREAD_LOCAL int *g_floor_fast_next_top_scratch = NULL;
static AB3D_THREAD_LOCAL int *g_floor_fast_next_bot_scratch = NULL;
static AB3D_THREAD_LOCAL int *g_floor_fast_cov_diff_scratch = NULL;
static AB3D_THREAD_LOCAL int g_floor_fast_col_capacity = 0;
static AB3D_THREAD_LOCAL int16_t *g_viewer_floor_occlude_scratch = NULL;
static AB3D_THREAD_LOCAL int g_viewer_floor_occlude_capacity = 0;

/* Thread-local scanline edge tables for floor/ceiling/sky polygon rasterization.
 * Shared by renderer_draw_zone_ctx, renderer_tessellate_sky_ceiling_ctx, and
 * renderer_build_viewer_split_floor_occluder — each caller finishes before the
 * next one starts, so a single set of buffers covers all three. */
static AB3D_THREAD_LOCAL int16_t *g_poly_edge_left_scratch    = NULL;
static AB3D_THREAD_LOCAL int16_t *g_poly_edge_right_scratch   = NULL;
static AB3D_THREAD_LOCAL int16_t *g_poly_bright_left_scratch  = NULL;
static AB3D_THREAD_LOCAL int16_t *g_poly_bright_right_scratch = NULL;
static AB3D_THREAD_LOCAL int      g_poly_edge_h_capacity      = 0;
static AB3D_THREAD_LOCAL int16_t *g_poly_col_top_scratch      = NULL;
static AB3D_THREAD_LOCAL int16_t *g_poly_col_bot_scratch      = NULL;
static AB3D_THREAD_LOCAL int      g_poly_col_w_capacity       = 0;

/* Ensure all four h-row edge/bright scratch buffers are at least h entries wide.
 * Returns 1 on success, 0 on allocation failure. */
static int renderer_poly_edge_ensure_h(int h)
{
    int16_t *p;
    int new_cap;
    if (h <= 0) return 0;
    if (g_poly_edge_left_scratch && h <= g_poly_edge_h_capacity) return 1;
    new_cap = (g_poly_edge_h_capacity > 0) ? g_poly_edge_h_capacity : 64;
    while (new_cap < h) {
        if (new_cap > INT_MAX / 2) { new_cap = h; break; }
        new_cap *= 2;
    }
    p = (int16_t *)realloc(g_poly_edge_left_scratch,    (size_t)new_cap * sizeof(*p));
    if (!p) return 0;
    g_poly_edge_left_scratch    = p;
    p = (int16_t *)realloc(g_poly_edge_right_scratch,   (size_t)new_cap * sizeof(*p));
    if (!p) return 0;
    g_poly_edge_right_scratch   = p;
    p = (int16_t *)realloc(g_poly_bright_left_scratch,  (size_t)new_cap * sizeof(*p));
    if (!p) return 0;
    g_poly_bright_left_scratch  = p;
    p = (int16_t *)realloc(g_poly_bright_right_scratch, (size_t)new_cap * sizeof(*p));
    if (!p) return 0;
    g_poly_bright_right_scratch = p;
    g_poly_edge_h_capacity = new_cap;
    return 1;
}

/* Ensure both w-column col-bounds scratch buffers are at least w entries wide.
 * Returns 1 on success, 0 on allocation failure. */
static int renderer_poly_col_ensure_w(int w)
{
    int16_t *p;
    int new_cap;
    if (w <= 0) return 0;
    if (g_poly_col_top_scratch && w <= g_poly_col_w_capacity) return 1;
    new_cap = (g_poly_col_w_capacity > 0) ? g_poly_col_w_capacity : 64;
    while (new_cap < w) {
        if (new_cap > INT_MAX / 2) { new_cap = w; break; }
        new_cap *= 2;
    }
    p = (int16_t *)realloc(g_poly_col_top_scratch, (size_t)new_cap * sizeof(*p));
    if (!p) return 0;
    g_poly_col_top_scratch = p;
    p = (int16_t *)realloc(g_poly_col_bot_scratch, (size_t)new_cap * sizeof(*p));
    if (!p) return 0;
    g_poly_col_bot_scratch = p;
    g_poly_col_w_capacity = new_cap;
    return 1;
}

static int16_t *renderer_viewer_floor_occlude_get_scratch(int width)
{
    int new_cap;
    int16_t *new_buf;

    if (width <= 0) return NULL;
    if (g_viewer_floor_occlude_scratch && width <= g_viewer_floor_occlude_capacity)
        return g_viewer_floor_occlude_scratch;

    new_cap = (g_viewer_floor_occlude_capacity > 0) ? g_viewer_floor_occlude_capacity : 128;
    while (new_cap < width) {
        if (new_cap > INT_MAX / 2) {
            new_cap = width;
            break;
        }
        new_cap *= 2;
    }

    new_buf = (int16_t *)realloc(g_viewer_floor_occlude_scratch,
                                 (size_t)new_cap * sizeof(*new_buf));
    if (!new_buf) return NULL;

    g_viewer_floor_occlude_scratch = new_buf;
    g_viewer_floor_occlude_capacity = new_cap;
    return new_buf;
}

static int renderer_floor_fast_ensure_rows_capacity(int row_count)
{
    int new_cap;
    FloorRowFast *new_rows;

    if (row_count <= 0) return 0;
    if (g_floor_fast_rows_scratch && row_count <= g_floor_fast_rows_capacity) return 1;

    new_cap = (g_floor_fast_rows_capacity > 0) ? g_floor_fast_rows_capacity : 64;
    while (new_cap < row_count) {
        if (new_cap > INT_MAX / 2) {
            new_cap = row_count;
            break;
        }
        new_cap *= 2;
    }

    new_rows = (FloorRowFast *)realloc(g_floor_fast_rows_scratch, (size_t)new_cap * sizeof(*new_rows));
    if (!new_rows) return 0;

    g_floor_fast_rows_scratch = new_rows;
    g_floor_fast_rows_capacity = new_cap;
    return 1;
}

static int renderer_floor_fast_ensure_cols_capacity(int col_count)
{
    int new_cap;

    if (col_count <= 0) return 0;
    if (g_floor_fast_col_top_scratch &&
        g_floor_fast_col_bot_scratch &&
        g_floor_fast_next_top_scratch &&
        g_floor_fast_next_bot_scratch &&
        g_floor_fast_cov_diff_scratch &&
        col_count <= g_floor_fast_col_capacity) {
        return 1;
    }

    new_cap = (g_floor_fast_col_capacity > 0) ? g_floor_fast_col_capacity : 64;
    while (new_cap < col_count) {
        if (new_cap > INT_MAX / 2) {
            new_cap = col_count;
            break;
        }
        new_cap *= 2;
    }

    {
        int16_t *new_top = (int16_t *)realloc(g_floor_fast_col_top_scratch, (size_t)new_cap * sizeof(*new_top));
        if (!new_top) return 0;
        g_floor_fast_col_top_scratch = new_top;
    }
    {
        int16_t *new_bot = (int16_t *)realloc(g_floor_fast_col_bot_scratch, (size_t)new_cap * sizeof(*new_bot));
        if (!new_bot) return 0;
        g_floor_fast_col_bot_scratch = new_bot;
    }
    {
        int *new_next_top = (int *)realloc(g_floor_fast_next_top_scratch, (size_t)(new_cap + 1) * sizeof(*new_next_top));
        if (!new_next_top) return 0;
        g_floor_fast_next_top_scratch = new_next_top;
    }
    {
        int *new_next_bot = (int *)realloc(g_floor_fast_next_bot_scratch, (size_t)(new_cap + 1) * sizeof(*new_next_bot));
        if (!new_next_bot) return 0;
        g_floor_fast_next_bot_scratch = new_next_bot;
    }
    {
        int *new_cov_diff = (int *)realloc(g_floor_fast_cov_diff_scratch, (size_t)(new_cap + 1) * sizeof(*new_cov_diff));
        if (!new_cov_diff) return 0;
        g_floor_fast_cov_diff_scratch = new_cov_diff;
    }

    g_floor_fast_col_capacity = new_cap;
    return 1;
}

static void renderer_floor_fast_release_scratch(void)
{
    free(g_floor_fast_rows_scratch);
    g_floor_fast_rows_scratch = NULL;
    g_floor_fast_rows_capacity = 0;

    free(g_floor_fast_col_top_scratch);
    g_floor_fast_col_top_scratch = NULL;
    free(g_floor_fast_col_bot_scratch);
    g_floor_fast_col_bot_scratch = NULL;
    free(g_floor_fast_next_top_scratch);
    g_floor_fast_next_top_scratch = NULL;
    free(g_floor_fast_next_bot_scratch);
    g_floor_fast_next_bot_scratch = NULL;
    free(g_floor_fast_cov_diff_scratch);
    g_floor_fast_cov_diff_scratch = NULL;
    g_floor_fast_col_capacity = 0;
}

static void renderer_floor_fast_seed_rows(FloorRowFast *rows,
                                          int row_count,
                                          int use_gour_floor)
{
    if (!rows || row_count <= 0) return;

    for (int row_idx = 0; row_idx < row_count; row_idx++) {
        FloorRowFast *row = &rows[row_idx];
        int x_seed;
        uint32_t x_u32;
        if (row->le > row->re) continue;
        x_seed = (int)row->le;
        x_u32 = (uint32_t)x_seed;
        row->u_col = row->u_base + x_u32 * (uint32_t)row->u_step;
        row->v_col = row->v_base + x_u32 * (uint32_t)row->v_step;
        if (use_gour_floor) {
            row->bright_col_fp = row->bright_base_fp;
        } else {
            row->bright_col_fp = 0;
        }
        row->next_x = (int16_t)x_seed;
    }
}

static uint64_t renderer_draw_floor_fast_column(const RenderSliceContext *ctx,
                                                FloorRowFast *rows,
                                                const RendererPixel *const *gour_cw_levels,
                                                const uint32_t *const *gour_rgb_levels,
                                                const uint8_t *texture,
                                                uint8_t *buf,
                                                uint32_t *rgb,
                                                RendererPixel *cwbuf,
                                                int w,
                                                int h,
                                                int y_base,
                                                int pick_capture_active,
                                                int assume_contiguous_coverage,
                                                int use_gour_floor,
                                                int expand,
                                                int x,
                                                int top,
                                                int bot)
{
    const int16_t *foreground_floor_occlude_top = ctx ? ctx->foreground_floor_occlude_top : NULL;
    uint64_t drawn_pixels = 0;
    int run_start = (pick_capture_active && !assume_contiguous_coverage) ? -1 : INT_MIN;
    const int x_next = x + 1;
    const int floor_pf_dist = 8;
    const size_t floor_pf_stride = (size_t)w * (size_t)floor_pf_dist;

    if (!ctx || !rows || !texture || (RENDER_TAGS_ENABLED && !buf) || !cwbuf) return 0;
    if (x < 0 || x >= w || top > bot) return 0;

    if (foreground_floor_occlude_top) {
        int occ_top = (int)foreground_floor_occlude_top[x];
        if (occ_top <= bot) {
            if (occ_top <= top) return 0;
            bot = occ_top - 1;
        }
    }
    if (top > bot) return 0;
    if (top < y_base) top = y_base;
    if (top > bot) return 0;

    {
        size_t cw_idx = renderer_cw_index_xy(x, top, w, h);
        size_t pix = (size_t)top * (size_t)w + (size_t)x;

        if (!use_gour_floor) {
            if (expand) {
                FloorRowFast *row = rows + (top - y_base);
                if (assume_contiguous_coverage) {
                    for (int y = top; y <= bot; y++, row++) {
                        if (row->next_x != x) {
                            int dx = x - row->next_x;
                            row->u_col += (uint32_t)dx * (uint32_t)row->u_step;
                            row->v_col += (uint32_t)dx * (uint32_t)row->v_step;
                        }
                        {
                            uint32_t u_fp = row->u_col;
                            uint32_t v_fp = row->v_col;
                            uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                            uint16_t out_cw = row->span_cw[texel];

                            RENDER_TAG_STORE(buf[pix], 1);
                            AB3D_NT_STORE_PIXEL(&cwbuf[cw_idx], out_cw);
                            rgb[pix] = row->span_rgb[texel];
                            drawn_pixels++;
                        }
                        row->u_col += (uint32_t)row->u_step;
                        row->v_col += (uint32_t)row->v_step;
                        row->next_x = (int16_t)x_next;

                        cw_idx += 1u;
                        pix += (size_t)w;
                    }
                } else {
                    for (int y = top; y <= bot; y++, row++) {
                        int draw_here = (x >= row->le && x <= row->re);

                        if (y + floor_pf_dist <= bot) {
                            RENDER_TAG_PREFETCH(&buf[pix + floor_pf_stride]);
                            if(rgb)AB3D_PREFETCH_WRITE(&rgb[pix + floor_pf_stride]);
                        }

                        if (draw_here) {
                            if (row->next_x != x) {
                                int dx = x - row->next_x;
                                row->u_col += (uint32_t)dx * (uint32_t)row->u_step;
                                row->v_col += (uint32_t)dx * (uint32_t)row->v_step;
                            }
                            uint32_t u_fp = row->u_col;
                            uint32_t v_fp = row->v_col;
                            uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                            uint16_t out_cw = row->span_cw[texel];

                            if (run_start == -1) run_start = y;
                            RENDER_TAG_STORE(buf[pix], 1);
                            AB3D_NT_STORE_PIXEL(&cwbuf[cw_idx], out_cw);
                            rgb[pix] = row->span_rgb[texel];
                            drawn_pixels++;
                            row->u_col += (uint32_t)row->u_step;
                            row->v_col += (uint32_t)row->v_step;
                            row->next_x = (int16_t)x_next;
                        } else if (run_start >= 0) {
                            renderer_pick_mark_wall_column(ctx, x, run_start, y - 1, 0, 0, 0, 0);
                            run_start = -1;
                        }

                        cw_idx += 1u;
                        pix += (size_t)w;
                    }
                }
            } else {
                FloorRowFast *row = rows + (top - y_base);
                if (assume_contiguous_coverage) {
                    for (int y = top; y <= bot; y++, row++) {
                        if (row->next_x != x) {
                            int dx = x - row->next_x;
                            row->u_col += (uint32_t)dx * (uint32_t)row->u_step;
                            row->v_col += (uint32_t)dx * (uint32_t)row->v_step;
                        }
                        {
                            uint32_t u_fp = row->u_col;
                            uint32_t v_fp = row->v_col;
                            uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                            uint16_t out_cw = row->span_cw[texel];

                            RENDER_TAG_STORE(buf[pix], 1);
                            AB3D_NT_STORE_PIXEL(&cwbuf[cw_idx], out_cw);
                            drawn_pixels++;
                        }
                        row->u_col += (uint32_t)row->u_step;
                        row->v_col += (uint32_t)row->v_step;
                        row->next_x = (int16_t)x_next;

                        cw_idx += 1u;
                        pix += (size_t)w;
                    }
                } else {
                    for (int y = top; y <= bot; y++, row++) {
                        int draw_here = (x >= row->le && x <= row->re);

                        if (y + floor_pf_dist <= bot) {
                            RENDER_TAG_PREFETCH(&buf[pix + floor_pf_stride]);
                        }

                        if (draw_here) {
                            if (row->next_x != x) {
                                int dx = x - row->next_x;
                                row->u_col += (uint32_t)dx * (uint32_t)row->u_step;
                                row->v_col += (uint32_t)dx * (uint32_t)row->v_step;
                            }
                            uint32_t u_fp = row->u_col;
                            uint32_t v_fp = row->v_col;
                            uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                            uint16_t out_cw = row->span_cw[texel];

                            if (run_start == -1) run_start = y;
                            RENDER_TAG_STORE(buf[pix], 1);
                            AB3D_NT_STORE_PIXEL(&cwbuf[cw_idx], out_cw);
                            drawn_pixels++;
                            row->u_col += (uint32_t)row->u_step;
                            row->v_col += (uint32_t)row->v_step;
                            row->next_x = (int16_t)x_next;
                        } else if (run_start >= 0) {
                            renderer_pick_mark_wall_column(ctx, x, run_start, y - 1, 0, 0, 0, 0);
                            run_start = -1;
                        }

                        cw_idx += 1u;
                        pix += (size_t)w;
                    }
                }
            }
        } else {
            if (expand) {
                FloorRowFast *row = rows + (top - y_base);
                if (assume_contiguous_coverage) {
                    for (int y = top; y <= bot; y++, row++) {
                        if (row->next_x != x) {
                            int dx = x - row->next_x;
                            row->u_col += (uint32_t)dx * (uint32_t)row->u_step;
                            row->v_col += (uint32_t)dx * (uint32_t)row->v_step;
                            row->bright_col_fp += (int32_t)(((int64_t)dx) * (int64_t)row->bright_step_fp);
                        }
                        {
                            uint32_t u_fp = row->u_col;
                            uint32_t v_fp = row->v_col;
                            uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                            int level = (int)(row->bright_col_fp >> 16);
                            uint16_t out_cw;
                            uint32_t out_rgb;

                            if (level < 0) level = 0;
                            if (level >= FLOOR_PAL_LEVEL_COUNT) level = FLOOR_PAL_LEVEL_COUNT - 1;
                            {
                                const RendererPixel *cw_level = gour_cw_levels[level];
                                const uint32_t *rgb_level = gour_rgb_levels[level];
                                out_cw = cw_level ? cw_level[texel] : row->span_cw ? row->span_cw[texel] : 0;
                                out_rgb = rgb_level ? rgb_level[texel] : row->span_rgb ? row->span_rgb[texel] : renderer_pixel_to_argb(out_cw);
                            }

                            RENDER_TAG_STORE(buf[pix], 1);
                            AB3D_NT_STORE_PIXEL(&cwbuf[cw_idx], out_cw);
                            rgb[pix] = out_rgb;
                            drawn_pixels++;
                        }
                        row->u_col += (uint32_t)row->u_step;
                        row->v_col += (uint32_t)row->v_step;
                        row->bright_col_fp += row->bright_step_fp;
                        row->next_x = (int16_t)x_next;

                        cw_idx += 1u;
                        pix += (size_t)w;
                    }
                } else {
                    for (int y = top; y <= bot; y++, row++) {
                        int draw_here = (x >= row->le && x <= row->re);

                        if (y + floor_pf_dist <= bot) {
                            RENDER_TAG_PREFETCH(&buf[pix + floor_pf_stride]);
                            if(rgb)AB3D_PREFETCH_WRITE(&rgb[pix + floor_pf_stride]);
                        }

                        if (draw_here) {
                            if (row->next_x != x) {
                                int dx = x - row->next_x;
                                row->u_col += (uint32_t)dx * (uint32_t)row->u_step;
                                row->v_col += (uint32_t)dx * (uint32_t)row->v_step;
                                row->bright_col_fp += (int32_t)(((int64_t)dx) * (int64_t)row->bright_step_fp);
                            }
                            uint32_t u_fp = row->u_col;
                            uint32_t v_fp = row->v_col;
                            uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                            int level = (int)(row->bright_col_fp >> 16);
                            uint16_t out_cw;
                            uint32_t out_rgb;

                            if (level < 0) level = 0;
                            if (level >= FLOOR_PAL_LEVEL_COUNT) level = FLOOR_PAL_LEVEL_COUNT - 1;
                            {
                                const RendererPixel *cw_level = gour_cw_levels[level];
                                const uint32_t *rgb_level = gour_rgb_levels[level];
                                out_cw = cw_level ? cw_level[texel] : row->span_cw ? row->span_cw[texel] : 0;
                                out_rgb = rgb_level ? rgb_level[texel] : row->span_rgb ? row->span_rgb[texel] : renderer_pixel_to_argb(out_cw);
                            }

                            if (run_start == -1) run_start = y;
                            RENDER_TAG_STORE(buf[pix], 1);
                            AB3D_NT_STORE_PIXEL(&cwbuf[cw_idx], out_cw);
                            rgb[pix] = out_rgb;
                            drawn_pixels++;
                            row->u_col += (uint32_t)row->u_step;
                            row->v_col += (uint32_t)row->v_step;
                            row->bright_col_fp += row->bright_step_fp;
                            row->next_x = (int16_t)x_next;
                        } else if (run_start >= 0) {
                            renderer_pick_mark_wall_column(ctx, x, run_start, y - 1, 0, 0, 0, 0);
                            run_start = -1;
                        }

                        cw_idx += 1u;
                        pix += (size_t)w;
                    }
                }
            } else {
                FloorRowFast *row = rows + (top - y_base);
                if (assume_contiguous_coverage) {
                    for (int y = top; y <= bot; y++, row++) {
                        if (row->next_x != x) {
                            int dx = x - row->next_x;
                            row->u_col += (uint32_t)dx * (uint32_t)row->u_step;
                            row->v_col += (uint32_t)dx * (uint32_t)row->v_step;
                            row->bright_col_fp += (int32_t)(((int64_t)dx) * (int64_t)row->bright_step_fp);
                        }
                        {
                            uint32_t u_fp = row->u_col;
                            uint32_t v_fp = row->v_col;
                            uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                            int level = (int)(row->bright_col_fp >> 16);
                            uint16_t out_cw;

                            if (level < 0) level = 0;
                            if (level >= FLOOR_PAL_LEVEL_COUNT) level = FLOOR_PAL_LEVEL_COUNT - 1;
                            {
                                const RendererPixel *cw_level = gour_cw_levels[level];
                                out_cw = cw_level ? cw_level[texel] : row->span_cw ? row->span_cw[texel] : 0;
                            }

                            RENDER_TAG_STORE(buf[pix], 1);
                            AB3D_NT_STORE_PIXEL(&cwbuf[cw_idx], out_cw);
                            drawn_pixels++;
                        }
                        row->u_col += (uint32_t)row->u_step;
                        row->v_col += (uint32_t)row->v_step;
                        row->bright_col_fp += row->bright_step_fp;
                        row->next_x = (int16_t)x_next;

                        cw_idx += 1u;
                        pix += (size_t)w;
                    }
                } else {
                    for (int y = top; y <= bot; y++, row++) {
                        int draw_here = (x >= row->le && x <= row->re);

                        if (y + floor_pf_dist <= bot) {
                            RENDER_TAG_PREFETCH(&buf[pix + floor_pf_stride]);
                        }

                        if (draw_here) {
                            if (row->next_x != x) {
                                int dx = x - row->next_x;
                                row->u_col += (uint32_t)dx * (uint32_t)row->u_step;
                                row->v_col += (uint32_t)dx * (uint32_t)row->v_step;
                                row->bright_col_fp += (int32_t)(((int64_t)dx) * (int64_t)row->bright_step_fp);
                            }
                            uint32_t u_fp = row->u_col;
                            uint32_t v_fp = row->v_col;
                            uint8_t texel = texture[((u_fp >> 14) & 0xFCu) | ((v_fp >> 6) & 0xFC00u)];
                            int level = (int)(row->bright_col_fp >> 16);
                            uint16_t out_cw;

                            if (level < 0) level = 0;
                            if (level >= FLOOR_PAL_LEVEL_COUNT) level = FLOOR_PAL_LEVEL_COUNT - 1;
                            {
                                const RendererPixel *cw_level = gour_cw_levels[level];
                                out_cw = cw_level ? cw_level[texel] : row->span_cw ? row->span_cw[texel] : 0;
                            }

                            if (run_start == -1) run_start = y;
                            RENDER_TAG_STORE(buf[pix], 1);
                            AB3D_NT_STORE_PIXEL(&cwbuf[cw_idx], out_cw);
                            drawn_pixels++;
                            row->u_col += (uint32_t)row->u_step;
                            row->v_col += (uint32_t)row->v_step;
                            row->bright_col_fp += row->bright_step_fp;
                            row->next_x = (int16_t)x_next;
                        } else if (run_start >= 0) {
                            renderer_pick_mark_wall_column(ctx, x, run_start, y - 1, 0, 0, 0, 0);
                            run_start = -1;
                        }

                        cw_idx += 1u;
                        pix += (size_t)w;
                    }
                }
            }
        }
    }

    if (run_start >= 0) {
        renderer_pick_mark_wall_column(ctx, x, run_start, bot, 0, 0, 0, 0);
    } else if (pick_capture_active && assume_contiguous_coverage && drawn_pixels > 0) {
        renderer_pick_mark_wall_column(ctx, x, top, bot, 0, 0, 0, 0);
    }

    return drawn_pixels;
}

static int renderer_draw_floor_columns_ctx_fast(RenderSliceContext *ctx,
                                                const int16_t *left_edge,
                                                const int16_t *right_edge_tab,
                                                const int16_t *col_top_tab,
                                                const int16_t *col_bot_tab,
                                                int col_x_min,
                                                int col_x_max,
                                                const int16_t *left_bright_tab,
                                                const int16_t *right_bright_tab,
                                                int poly_top, int poly_bot,
                                                int32_t floor_height,
                                                const uint8_t *texture,
                                                const uint8_t *floor_pal,
                                                int16_t brightness,
                                                int16_t use_gour_floor,
                                                int16_t scaleval)
{
#if !AB3D_CW_COL_MAJOR
    (void)ctx; (void)left_edge; (void)right_edge_tab; (void)col_top_tab; (void)col_bot_tab;
    (void)col_x_min; (void)col_x_max; (void)poly_top; (void)poly_bot;
    (void)left_bright_tab; (void)right_bright_tab;
    (void)floor_height; (void)texture; (void)floor_pal; (void)brightness;
    (void)use_gour_floor; (void)scaleval;
    return 0;
#else
    RendererState *rs = &g_renderer;
    FloorDrawCommon floor_common;
    uint8_t *buf = renderer_active_buf();
    uint32_t *rgb = renderer_active_rgb();
    RendererPixel *cwbuf = renderer_active_cw();
    if (!ctx || !left_edge || !right_edge_tab || !texture || !floor_pal) return 0;
    if ((RENDER_TAGS_ENABLED && !buf) || !cwbuf || (g_renderer_rgb_raster_expand && !rgb)) return 0;

    const int w = rs->width;
    const int h = rs->height;
    if (w < 1 || h < 1) return 0;

    int y0 = poly_top;
    int y1 = poly_bot;
    if (y0 < ctx->top_clip) y0 = ctx->top_clip;
    if (y1 > ctx->bot_clip) y1 = ctx->bot_clip;
    if (y0 < 0) y0 = 0;
    if (y1 >= h) y1 = h - 1;
    if (y0 > y1) return 0;
    {
        const int row_count = y1 - y0 + 1;
        FloorRowFast *rows;
        if (!renderer_floor_fast_ensure_rows_capacity(row_count)) return 0;
        rows = g_floor_fast_rows_scratch;
        for (int row_idx = 0; row_idx < row_count; row_idx++) {
            rows[row_idx].le = 1;
            rows[row_idx].re = 0;
        }

        const int expand = g_renderer_rgb_raster_expand;
        const int center = renderer_view_center_y();
        const int pick_capture_active = (g_pick_capture_active != 0);
        uint64_t drawn_px_count = 0;
        uint64_t drawn_col_count = 0;
        const RendererPixel *gour_cw_levels[FLOOR_PAL_LEVEL_COUNT];
        const uint32_t *gour_rgb_levels[FLOOR_PAL_LEVEL_COUNT];

        renderer_floor_prepare_common(&floor_common, rs, floor_height, scaleval, false);
        floor_span_prepare_pal_cache_all_levels(ctx, floor_pal);
        for (int level = 0; level < FLOOR_PAL_LEVEL_COUNT; level++) {
            gour_cw_levels[level] = ctx->floor_pal_cw_levels[level];
            gour_rgb_levels[level] = expand ? ctx->floor_pal_rgb_levels[level] : NULL;
        }

        if (use_gour_floor) {
            for (int y = y0; y <= y1; y++) {
                FloorRowFast *row = &rows[y - y0];
                int16_t raw_le = left_edge[y];
                int16_t raw_re = right_edge_tab[y];
                int16_t le = raw_le;
                int16_t re = raw_re;
                FloorRowMath row_math;
                int32_t bl_edge;
                int32_t br_edge;
                int32_t full_span_w;
                int32_t clip_advance;
                int32_t gour_level_step;
                int32_t gour_level_fp;
                int left_level;
                int right_level;
                int dist_add;

                if (le >= w || re < 0) continue;
                if (le < ctx->left_clip) le = ctx->left_clip;
                if (re >= ctx->right_clip) re = (int16_t)(ctx->right_clip - 1);
                if (le > re) continue;

                renderer_floor_prepare_row_math(&row_math,
                                                rs,
                                                &floor_common,
                                                renderer_floor_row_dist_from_screen_y(y, center));

                bl_edge = left_bright_tab ? left_bright_tab[y] : brightness;
                br_edge = right_bright_tab ? right_bright_tab[y] : brightness;
                full_span_w = (int32_t)raw_re - (int32_t)raw_le;
                clip_advance = (int32_t)le - (int32_t)raw_le;
                dist_add = row_math.dist >> 7;

                left_level = bl_edge + dist_add;
                right_level = br_edge + dist_add;
                if (left_level < 0) left_level = 0;
                if (right_level < 0) right_level = 0;
                left_level >>= 1;
                right_level >>= 1;
                if (left_level >= FLOOR_PAL_LEVEL_COUNT) left_level = FLOOR_PAL_LEVEL_COUNT - 1;
                if (right_level >= FLOOR_PAL_LEVEL_COUNT) right_level = FLOOR_PAL_LEVEL_COUNT - 1;

                gour_level_step = (full_span_w > 0)
                    ? (int32_t)(((int64_t)(right_level - left_level) << 16) / (int64_t)full_span_w)
                    : 0;
                gour_level_fp = ((int32_t)left_level << 16)
                    + (int32_t)((int64_t)gour_level_step * (int64_t)clip_advance);

                row->le = le;
                row->re = re;
                row->u_step = row_math.u_step;
                row->v_step = row_math.v_step;
                row->u_base = row_math.u_base;
                row->v_base = row_math.v_base;
                row->bright_term = 0;
                row->span_cw = NULL;
                row->span_rgb = NULL;
                row->bright_base_fp = gour_level_fp;
                row->bright_step_fp = gour_level_step;
            }
        } else {
            for (int y = y0; y <= y1; y++) {
                FloorRowFast *row = &rows[y - y0];
                int16_t le = left_edge[y];
                int16_t re = right_edge_tab[y];
                FloorRowMath row_math;
                int bright_idx;
                int floor_pal_level;

                if (le >= w || re < 0) continue;
                if (le < ctx->left_clip) le = ctx->left_clip;
                if (re >= ctx->right_clip) re = (int16_t)(ctx->right_clip - 1);
                if (le > re) continue;

                renderer_floor_prepare_row_math(&row_math,
                                                rs,
                                                &floor_common,
                                                renderer_floor_row_dist_from_screen_y(y, center));

                bright_idx = brightness + row_math.bright_term;
                if (bright_idx < 0) bright_idx = 0;
                if (bright_idx > 28) bright_idx = 28;
                floor_pal_level = floor_bright_level_table[bright_idx];

                row->le = le;
                row->re = re;
                row->u_step = row_math.u_step;
                row->v_step = row_math.v_step;
                row->u_base = row_math.u_base;
                row->v_base = row_math.v_base;
                row->span_cw = gour_cw_levels[floor_pal_level];
                row->span_rgb = expand ? gour_rgb_levels[floor_pal_level] : NULL;
            }
        }

        if (col_top_tab && col_bot_tab && col_x_min <= col_x_max) {
            renderer_floor_fast_seed_rows(rows, row_count, use_gour_floor);
            for (int x = col_x_min; x <= col_x_max; x++) {
                int top = col_top_tab[x];
                int bot = col_bot_tab[x];
                if (top > bot) continue;
                if (top < y0) top = y0;
                if (bot > y1) bot = y1;
                if (top > bot) continue;
                {
                    uint64_t col_pixels = renderer_draw_floor_fast_column(ctx,
                                                                          rows,
                                                                          gour_cw_levels,
                                                                          gour_rgb_levels,
                                                                          texture,
                                                                          buf,
                                                                          rgb,
                                                                          cwbuf,
                                                                          w,
                                                                          h,
                                                                          y0,
                                                                          pick_capture_active,
                                                                          0,
                                                                          use_gour_floor,
                                                                          expand,
                                                                          x,
                                                                          top,
                                                                          bot);
                    if (col_pixels > 0) {
                        drawn_px_count += col_pixels;
                        drawn_col_count++;
                    }
                }
            }
        } else {
            int x_min = w;
            int x_max = -1;
            for (int y = y0; y <= y1; y++) {
                const FloorRowFast *row = &rows[y - y0];
                if (row->le > row->re) continue;
                if (row->le < x_min) x_min = row->le;
                if (row->re > x_max) x_max = row->re;
            }
            if (x_min <= x_max) {
                const int col_count = x_max - x_min + 1;
                if (renderer_floor_fast_ensure_cols_capacity(col_count)) {
                    int16_t *col_top_exact = g_floor_fast_col_top_scratch;
                    int16_t *col_bot_exact = g_floor_fast_col_bot_scratch;
                    int *next_top = g_floor_fast_next_top_scratch;
                    int *next_bot = g_floor_fast_next_bot_scratch;
                    int *col_cov_diff = g_floor_fast_cov_diff_scratch;
                    for (int i = 0; i < col_count; i++) {
                        col_top_exact[i] = renderer_clamp_edge_y_i16(h);
                        col_bot_exact[i] = -1;
                    }
                    for (int i = 0; i <= col_count; i++) {
                        next_top[i] = i;
                        next_bot[i] = i;
                        col_cov_diff[i] = 0;
                    }

                    for (int y = y0; y <= y1; y++) {
                        const FloorRowFast *row = &rows[y - y0];
                        int xl = row->le;
                        int xr = row->re;
                        if (xl > xr) continue;
                        if (xl < x_min) xl = x_min;
                        if (xr > x_max) xr = x_max;
                        if (xl > xr) continue;

                        {
                            const int l_idx = xl - x_min;
                            const int r_idx = xr - x_min;
                            col_cov_diff[l_idx] += 1;
                            col_cov_diff[r_idx + 1] -= 1;

                            int idx = renderer_floor_col_bounds_find_next(next_top, xl - x_min);
                            const int end_idx = xr - x_min;
                            while (idx <= end_idx) {
                                col_top_exact[idx] = (int16_t)y;
                                next_top[idx] = renderer_floor_col_bounds_find_next(next_top, idx + 1);
                                idx = next_top[idx];
                            }
                        }
                    }

                    for (int y = y1; y >= y0; y--) {
                        const FloorRowFast *row = &rows[y - y0];
                        int xl = row->le;
                        int xr = row->re;
                        if (xl > xr) continue;
                        if (xl < x_min) xl = x_min;
                        if (xr > x_max) xr = x_max;
                        if (xl > xr) continue;

                        {
                            int idx = renderer_floor_col_bounds_find_next(next_bot, xl - x_min);
                            const int end_idx = xr - x_min;
                            while (idx <= end_idx) {
                                col_bot_exact[idx] = (int16_t)y;
                                next_bot[idx] = renderer_floor_col_bounds_find_next(next_bot, idx + 1);
                                idx = next_bot[idx];
                            }
                        }
                    }

                    renderer_floor_fast_seed_rows(rows, row_count, use_gour_floor);
                    {
                        int cov_count = 0;
                        for (int x = x_min; x <= x_max; x++) {
                            int idx = x - x_min;
                            int top;
                            int bot;
                            int assume_contiguous;

                            cov_count += col_cov_diff[idx];
                            top = (int)col_top_exact[idx];
                            bot = (int)col_bot_exact[idx];
                            if (top > bot) continue;
                            if (top < y0) top = y0;
                            if (bot > y1) bot = y1;
                            if (top > bot) continue;

                            assume_contiguous = (cov_count == (bot - top + 1)) ? 1 : 0;
                            {
                                uint64_t col_pixels = renderer_draw_floor_fast_column(ctx,
                                                                                      rows,
                                                                                      gour_cw_levels,
                                                                                      gour_rgb_levels,
                                                                                      texture,
                                                                                      buf,
                                                                                      rgb,
                                                                                      cwbuf,
                                                                                      w,
                                                                                      h,
                                                                                      y0,
                                                                                      pick_capture_active,
                                                                                      assume_contiguous,
                                                                                      use_gour_floor,
                                                                                      expand,
                                                                                      x,
                                                                                      top,
                                                                                      bot);
                                if (col_pixels > 0) {
                                    drawn_px_count += col_pixels;
                                    drawn_col_count++;
                                }
                            }
                        }
                    }
                } else {
                    renderer_floor_fast_seed_rows(rows, row_count, use_gour_floor);
                    for (int x = x_min; x <= x_max; x++) {
                        int top = y1 + 1;
                        int bot = y0 - 1;
                        for (int y = y0; y <= y1; y++) {
                            const FloorRowFast *row = &rows[y - y0];
                            if (row->le > row->re) continue;
                            if (x < row->le || x > row->re) continue;
                            if (y < top) top = y;
                            bot = y;
                        }
                        if (top > bot) continue;
                        {
                            uint64_t col_pixels = renderer_draw_floor_fast_column(ctx,
                                                                                  rows,
                                                                                  gour_cw_levels,
                                                                                  gour_rgb_levels,
                                                                                  texture,
                                                                                  buf,
                                                                                  rgb,
                                                                                  cwbuf,
                                                                                  w,
                                                                                  h,
                                                                                  y0,
                                                                                  pick_capture_active,
                                                                                  0,
                                                                                  use_gour_floor,
                                                                                  expand,
                                                                                  x,
                                                                                  top,
                                                                                  bot);
                            if (col_pixels > 0) {
                                drawn_px_count += col_pixels;
                                drawn_col_count++;
                            }
                        }
                    }
                }
            }
        }

        if (ctx->profile_collect_stats) {
            ctx->workload_stats.floor_spans += drawn_col_count;
            ctx->workload_stats.floor_pixels += drawn_px_count;
            ctx->workload_stats.floor_fast_spans += drawn_col_count;
            ctx->workload_stats.floor_fast_pixels += drawn_px_count;
        }
        return 1;
    }
#endif
}

/* -----------------------------------------------------------------------
 * Sprite rendering
 *
 * Translated from ObjDraw3.ChipRam.s BitMapObj.
 *
 * Amiga sprite WAD format: packed pixel data where each 16-bit word
 * encodes 3 five-bit pixels (bits 0-4, 5-9, 10-14).
 *
 * The .ptr file is a column pointer table: each column is 4 bytes:
 *   byte 0 = "third" (0, 1, or 2) = which 5-bit slice of each word
 *   bytes 1-3 = 24-bit offset into .wad data for this column
 *
 * The .pal file contains a brightness-graded palette:
 *   15 levels x 32 colors x 2 bytes (big-endian 12-bit Amiga color words).
 *   Level N starts at offset N * 64; color C at offset N * 64 + C * 2.
 *
 * Per-pixel decode (same as gun renderer):
 *   third 0: texel = low_byte & 0x1F
 *   third 1: texel = (word >> 5) & 0x1F
 *   third 2: texel = (high_byte >> 2) & 0x1F
 *
 * Uses painter's algorithm (drawn back-to-front by zone order).
 * ----------------------------------------------------------------------- */
static void renderer_draw_sprite_ctx(RenderSliceContext *ctx,
                                     int16_t screen_x, int16_t screen_y,
                                     int16_t width, int16_t height, int16_t z,
                                     const uint8_t *wad, size_t wad_size,
                                     const uint8_t *ptr_data, size_t ptr_size,
                                     const uint8_t *pal, size_t pal_size,
                                     uint32_t ptr_offset, uint16_t down_strip,
                                     int src_cols, int src_rows,
                                     int16_t brightness, int sprite_type,
                                     int16_t clip_left_sx, int16_t clip_right_sx,
                                     int32_t clip_top_world, int32_t clip_bot_world,
                                     int32_t clip_top_sy, int32_t clip_bot_sy,
                                     int is_spill,
                                     const LevelState *geom_clip_level,
                                     int16_t geom_clip_zone,
                                     int32_t billboard_world_x,
                                     int32_t billboard_world_z,
                                     int32_t billboard_world_w,
                                     int16_t billboard_view_right_x,
                                     int16_t billboard_view_right_z)
{
    (void)sprite_type;
    uint32_t *rgb = renderer_active_rgb();
    RendererPixel *cw = renderer_active_cw();
    if (!ctx) return;
    if (!cw || (g_renderer_rgb_raster_expand && !rgb)) return;
    if (z <= SPRITE_NEAR_CLIP_Z) return;
    if (!wad || !ptr_data) return;
    const int rw = g_renderer.width, rh = g_renderer.height;
    if (src_cols < 1) src_cols = 32;
    if (src_rows < 1) src_rows = 32;

    const int eff_cols = src_cols * 2;
    const int eff_rows = src_rows * 2;
    const uint32_t max_ptr_col = (uint32_t)((ptr_size > ptr_offset) ? (ptr_size - ptr_offset) / 4u : 0);
    if (max_ptr_col == 0) return;

    const int sx = screen_x - width / 2;
    const int sy = screen_y - height / 2;

    /* --- Horizontal span (thread slice + screen bounds) --- */
    int clip_left = (int)ctx->left_clip;
    int clip_right = (int)ctx->right_clip;
    if ((int)clip_left_sx > clip_left) clip_left = (int)clip_left_sx;
    if ((int)clip_right_sx < clip_right) clip_right = (int)clip_right_sx;
    if (clip_left < 0) clip_left = 0;
    if (clip_right > rw) clip_right = rw;

    int col_start = (sx > clip_left) ? sx : clip_left;
    if (col_start < 0) col_start = 0;
    const int dx_start = col_start - sx;
    int col_end = sx + width;
    if (col_end > clip_right) col_end = clip_right;
    if (col_end > rw) col_end = rw;
    int dx_end = col_end - sx;
    if (dx_end > width) dx_end = width;
    if (dx_end <= dx_start) return;

    /* --- Vertical clipping (invariant across columns) --- */
    int draw_top = sy;
    int draw_bot = sy + height - 1;
    /* A real room band can project to one row, or no rows after clipping.
     * World bounds distinguish that band from the public draw's unset clip. */
    const int have_plane_clip = (clip_top_world < clip_bot_world || clip_top_sy < clip_bot_sy);
    if (draw_top < 0) draw_top = 0;
    if (draw_bot >= rh) draw_bot = rh - 1;
    if (!have_plane_clip) {
        if (draw_top < (int)ctx->top_clip) draw_top = (int)ctx->top_clip;
        if (draw_bot > (int)ctx->bot_clip) draw_bot = (int)ctx->bot_clip;
    }
    if (have_plane_clip) {
        /* Split-zone object passes already have an exact per-sprite room-plane clip.
         * Reapplying the coarse pass band here can wrongly cull distant billboards
         * when the fixed split line does not match the sprite's true projection. */
        if (draw_top < (int)clip_top_sy) draw_top = (int)clip_top_sy;
        if (draw_bot > (int)clip_bot_sy) draw_bot = (int)clip_bot_sy;
    }
    if (draw_top > draw_bot) return;
    const int draw_row_count = draw_bot - draw_top + 1;
    if (draw_row_count <= 0 || draw_row_count > RENDER_INTERNAL_MAX_DIM) return;
    if (g_debug_spill_visualize) {
        int dbg_left = sx + dx_start;
        int dbg_right = sx + dx_end - 1;
        renderer_debug_spill_note_sprite_rect(dbg_left,
                                              draw_top,
                                              dbg_right,
                                              draw_bot,
                                              screen_x,
                                              is_spill);
    }
    const int profile_collect_stats = (ctx && ctx->profile_collect_stats);
    uint64_t sprite_visible_rows_total = 0;
    uint64_t sprite_wall_occluded_rows_total = 0;
    uint64_t sprite_spill_occluded_rows_total = 0;
    uint64_t sprite_opaque_writes_total = 0;
    if (profile_collect_stats) {
        ctx->workload_stats.sprite_calls++;
        ctx->workload_stats.sprite_columns += (uint64_t)(dx_end - dx_start);
    }

    /* --- Select/build 32-entry palette LUT for this brightness level ---
     * Replaces per-pixel palette byte reads, c12 construction, and
     * amiga12_to_argb conversion with a single indexed load. */
    int bright_idx = brightness;
    if (bright_idx < 0) bright_idx = 0;
    if (bright_idx > 61) bright_idx = 61;
    uint32_t pal_level_off = obj_scale_cols[bright_idx];
    if (pal && pal_size < 960) pal_level_off = 0;

    RendererPixel spr_cw_storage[32];
    const RendererPixel *spr_cw = spr_cw_storage;
    uint32_t spr_rgb[32];
    if (pal && pal_size >= 64) {
        uint32_t level_off = (pal_level_off + 64 <= pal_size) ? pal_level_off : 0;
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
        /* These original shade blocks are prepared at build time. */
        spr_cw = (const RendererPixel *)(const void *)(pal + level_off);
#else
#ifdef AB3D_AMIGA
        if((unsigned)sprite_type<MAX_SPRITE_TYPES &&
           pal==amiga_sprite_palette_sources[sprite_type] &&
           level_off+64<=amiga_sprite_palette_bytes[sprite_type]) {
            spr_cw=amiga_sprite_palette_colors[sprite_type]+level_off/2;
            if(amiga_verify_native_sprites)for(unsigned ti=1;ti<32;++ti) {
                if(spr_cw[ti]!=renderer_pixel_from_be(pal+level_off+ti*2)) {
                    fprintf(stderr,"Native sprite palette mismatch\n");exit(1);
                }
            }
            if(g_renderer_rgb_raster_expand)for(unsigned ti=1;ti<32;++ti)
                spr_rgb[ti]=amiga12_to_argb((uint16_t)((pal[level_off+ti*2]<<8)|pal[level_off+ti*2+1]));
        } else
#endif
        for (int ti = 1; ti < 32; ti++) {
            uint32_t ci = level_off + (uint32_t)ti * 2;
            if (ci + 1 < pal_size) {
                uint16_t c12 = (uint16_t)((pal[ci] << 8) | pal[ci + 1]);
                spr_cw_storage[ti] = renderer_pixel_from_c12(c12);
#ifdef AB3D_AMIGA
                if(g_renderer_rgb_raster_expand)
#endif
                    spr_rgb[ti] = amiga12_to_argb(c12);
            } else {
                spr_cw_storage[ti] = 0;
                spr_rgb[ti] = 0;
            }
        }
#endif
    } else {
        int gray = (bright_idx * 255) / 62;
        if (gray < 90) gray = 90;
        for (int ti = 1; ti < 32; ti++) {
            int shade = (gray * ti) / 31;
            uint32_t c = RENDER_RGB_RASTER_PIXEL(((uint32_t)shade << 16) | ((uint32_t)shade << 8) | (uint32_t)shade);
            spr_rgb[ti] = c;
            spr_cw_storage[ti] = argb_to_amiga12(c);
        }
    }

    /* --- Hoisted constants for the column/row loops --- */
    const int expand = g_renderer_rgb_raster_expand;
    const size_t rw_stride = (size_t)rw;
    const size_t cw_step_y = renderer_cw_step_y(rw);
    const int down_strip_i = (int)down_strip;
    /* Pitch-adjusted projection center; must match the center used when
     * clip_top_sy/clip_bot_sy were projected (renderer_project_zone_world_clip_y). */
    const int view_center_y_px = renderer_view_center_y();
    const int spill_visualize = (is_spill && g_debug_spill_visualize) ? 1 : 0;
    const uint16_t spill_vis_cw = renderer_pixel_from_c12(0x0F0Fu);
    const uint32_t spill_vis_rgb = renderer_pixel_to_argb(spill_vis_cw);
    uint16_t *pick_zone = renderer_active_pick_zone();
    uint8_t *pick_player = renderer_active_pick_player();
    uint32_t *pick_graphic = renderer_get_graphic_pick_target();
    const uint8_t pick_player_id = ctx->pick_player_id;
    const int have_pick = (pick_player && pick_player_id) ? 1 : 0;
    const int mark_sprite_pick_zone_none = (g_debug_spill_visualize && pick_zone) ? 1 : 0;
    const int fast_common_no_spill =
        (!have_pick) ? 1 : 0;
    const int have_geometric_zone_clip =
        (geom_clip_level && geom_clip_zone >= 0 &&
         billboard_world_w > 0 && width > 0) ? 1 : 0;
    int geom_dx_starts[RENDERER_GEOM_CLIP_MAX_SPANS];
    int geom_dx_ends[RENDERER_GEOM_CLIP_MAX_SPANS];
    int geom_dx_count = 1;
    int geom_dx_idx = 0;

    geom_dx_starts[0] = dx_start;
    geom_dx_ends[0] = dx_end;
    if (have_geometric_zone_clip) {
#ifdef AB3D_AMIGA
        uint64_t billboard_clip_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
#endif
        int32_t half_span_world = billboard_world_w / 2;
        int64_t off_x64;
        int64_t off_z64;
        int32_t seg_x0;
        int32_t seg_z0;
        int32_t seg_x1;
        int32_t seg_z1;

        if (half_span_world < 1) half_span_world = 1;
        off_x64 = ((int64_t)billboard_view_right_x * (int64_t)half_span_world) / 16384;
        off_z64 = ((int64_t)billboard_view_right_z * (int64_t)half_span_world) / 16384;
        if (off_x64 == 0 && off_z64 == 0) {
            if (billboard_view_right_x != 0) {
                off_x64 = (billboard_view_right_x > 0) ? 1 : -1;
            } else if (billboard_view_right_z != 0) {
                off_z64 = (billboard_view_right_z > 0) ? 1 : -1;
            } else {
                off_x64 = 1;
            }
        }

        seg_x0 = (int32_t)((int64_t)billboard_world_x - off_x64);
        seg_z0 = (int32_t)((int64_t)billboard_world_z - off_z64);
        seg_x1 = (int32_t)((int64_t)billboard_world_x + off_x64);
        seg_z1 = (int32_t)((int64_t)billboard_world_z + off_z64);

        geom_dx_count = renderer_zone_clip_segment_to_dx_ranges(geom_clip_level,
                                                                geom_clip_zone,
                                                                seg_x0, seg_z0,
                                                                seg_x1, seg_z1,
                                                                width,
                                                                0,
                                                                width,
                                                                geom_dx_starts,
                                                                geom_dx_ends,
                                                                NULL,
                                                                NULL,
                                                                RENDERER_GEOM_CLIP_MAX_SPANS);
#ifdef AB3D_AMIGA
        if(billboard_clip_start)amiga_profile_stage(AMIGA_STAGE_BILLBOARD_CLIP,billboard_clip_start);
#endif
        if (geom_dx_count <= 0) {
            if (profile_collect_stats) {
                ctx->workload_stats.sprite_pixels_wall_occluded +=
                    (uint64_t)(dx_end - dx_start) * (uint64_t)draw_row_count;
            }
            return;
        }

        /* Intersect geometric ranges with this worker slice after all geometric
         * adjustments so threaded and single-thread paths produce identical
         * ownership at slice boundaries. */
        {
            int sliced_count = 0;
            for (int gi = 0; gi < geom_dx_count; gi++) {
                int s = geom_dx_starts[gi];
                int e = geom_dx_ends[gi];
                if (s < dx_start) s = dx_start;
                if (e > dx_end) e = dx_end;
                if (e <= s) continue;

                if (sliced_count > 0 && s <= geom_dx_ends[sliced_count - 1]) {
                    if (e > geom_dx_ends[sliced_count - 1]) {
                        geom_dx_ends[sliced_count - 1] = e;
                    }
                } else {
                    geom_dx_starts[sliced_count] = s;
                    geom_dx_ends[sliced_count] = e;
                    sliced_count++;
                }
            }
            geom_dx_count = sliced_count;
            if (geom_dx_count <= 0) {
                if (profile_collect_stats) {
                    ctx->workload_stats.sprite_pixels_wall_occluded +=
                        (uint64_t)(dx_end - dx_start) * (uint64_t)draw_row_count;
                }
                return;
            }
        }
    }

    /* Fixed-point 16.16 DDA stepping (replaces per-pixel integer division). */
    const int32_t src_col_step = (width > 1)
        ? (int32_t)(((uint32_t)eff_cols << 16) / (uint32_t)width) : 0;
    const int32_t src_row_step = (height > 1)
        ? (int32_t)(((uint32_t)eff_rows << 16) / (uint32_t)height) : 0;
    const int prefer_col_texel_lut =
        (height >= (eff_rows << 1) && eff_rows <= (int)sizeof(g_sprite_col_texel_lut)) ? 1 : 0;

    int *row_src_lut = g_sprite_src_row_lut;

    int32_t src_col_fp = (int32_t)dx_start * src_col_step;

#if (defined(AB3D_DOS) || defined(AB3D_AMIGA)) && !AB3D_CW_COL_MAJOR
#ifdef AB3D_AMIGA
    RendererPixel *amiga_sprite_verify=NULL;
#endif
    if(!expand && !have_pick && !pick_graphic && !spill_visualize &&
       !mark_sprite_pick_zone_none && rw==320
#ifdef AB3D_AMIGA
       && (unsigned)(dx_end-dx_start)*(unsigned)draw_row_count>=512 &&
       (src_row_step<65536 || src_col_step<65536)
#endif
       ) {
        /* Geometric X masks are already disjoint rectangles. A spill can
         * use them directly when no wall-depth span changes its vertical clip. */
        int clear=1;
        const ColumnClip *cc=&g_renderer.clip;
        if(is_spill && cc->z && cc->top && cc->bot) {
            for(int gi=0;gi<geom_dx_count && clear;gi++)
                for(int dx=geom_dx_starts[gi];dx<geom_dx_ends[gi];dx++) {
                    int x=sx+dx;
                    if((cc->z[x]>0 && cc->z[x]<(int32_t)z && cc->top[x]<=cc->bot[x]) ||
                       (cc->z2 && cc->top2 && cc->bot2 && cc->z2[x]>0 &&
                        cc->z2[x]<(int32_t)z && cc->top2[x]<=cc->bot2[x])) {
                        clear=0;break;
                    }
                }
        }
        if(clear) {
            unsigned visible=0,drawn=0,columns=0;
            RendererPixel *target=cw;
#ifdef AB3D_AMIGA
            if(amiga_verify_native_sprites && !amiga_raster_sprite_batch_active()) {
                amiga_sprite_verify=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,(size_t)rw*rh*sizeof *cw);
                if(!amiga_sprite_verify){fprintf(stderr,"Native sprite verification allocation failed\n");exit(1);}
                for(int row=draw_top;row<=draw_bot;++row)
                    memcpy(amiga_sprite_verify+(size_t)row*rw+sx+dx_start,
                           cw+(size_t)row*rw+sx+dx_start,(dx_end-dx_start)*sizeof *cw);
                target=amiga_sprite_verify;
            }
#endif
            for(int gi=0;gi<geom_dx_count;gi++) {
                unsigned first=(unsigned)geom_dx_starts[gi];
                unsigned count=(unsigned)(geom_dx_ends[gi]-geom_dx_starts[gi]);
#ifdef AB3D_AMIGA
                AmigaSpriteRows sprite={wad,ptr_data,wad_size,ptr_size,spr_cw,
                    ptr_offset,first*(uint32_t)src_col_step,(uint32_t)src_col_step,
                    (uint32_t)(draw_top-sy)*(uint32_t)src_row_step,(uint32_t)src_row_step,
                    (unsigned)eff_cols,(unsigned)eff_rows,(unsigned)down_strip_i};
                AmigaSpriteCoverage part=amiga_raster_sprite_rows_320(
                    target+(size_t)draw_top*rw+(size_t)(sx+(int)first),
                    count,(unsigned)draw_row_count,&sprite);
#else
                DosSpriteRows sprite={wad,ptr_data,wad_size,ptr_size,spr_cw,NULL,
                                      ptr_offset,first*(uint32_t)src_col_step,(uint32_t)src_col_step,
                                      (unsigned)eff_cols,(unsigned)down_strip_i,
                                      (uint32_t)(draw_top-sy)*(uint32_t)src_row_step,
                                      (uint32_t)src_row_step,(unsigned)eff_rows-1u};
                DosSpriteCoverage part=dos_raster_sprite_rows(
                    target+(size_t)draw_top*rw+(size_t)(sx+(int)first),
                    count,(unsigned)draw_row_count,(unsigned)rw,&sprite);
#endif
                visible+=part.visible;drawn+=part.drawn;columns+=count;
            }
#ifdef AB3D_AMIGA
            if(!amiga_sprite_verify)
#endif
            {
                if(profile_collect_stats) {
                    ctx->workload_stats.sprite_pixels_visible+=visible;
                    ctx->workload_stats.sprite_pixels_tested+=visible;
                    ctx->workload_stats.sprite_pixels_drawn+=drawn;
                    ctx->workload_stats.sprite_pixels_wall_occluded+=
                        (uint64_t)((unsigned)(dx_end-dx_start)-columns)*(unsigned)draw_row_count;
                }
                return;
            }
        }
    }
#endif

    {
        int32_t row_fp_lut = (int32_t)(draw_top - sy) * src_row_step;
        for (int row_i = 0; row_i < draw_row_count; row_i++) {
            int src_row = row_fp_lut >> 16;
            row_fp_lut += src_row_step;
            if (src_row >= eff_rows) src_row = eff_rows - 1;
            row_src_lut[row_i] = src_row;
        }
    }

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
#ifdef AB3D_AMIGA
    uint64_t amiga_sprite_columns_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
    const uint8_t *prepared_columns=NULL;
    if(!amiga_verify_native_sprites || amiga_raster_sprite_batch_active()) {
        AmigaSpriteRows source={.wad=wad,.ptr=ptr_data,.wad_bytes=wad_size,.ptr_bytes=ptr_size,
            .ptr_offset=ptr_offset,.down_strip=down_strip,.columns=(unsigned)eff_cols,.rows=(unsigned)eff_rows};
        prepared_columns=amiga_raster_prepared_sprite_columns(&source);
    }
#endif
    int decoded_column=-1;
#endif
    /* --- Column loop ---
     * Spill geometry is a draw mask only; source columns still follow the
     * normal BitMapObj DDA across the full projected billboard. */
    for (int dx = dx_start; dx < dx_end; dx++) {
        const int screen_col = sx + dx;
        int src_col = src_col_fp >> 16;
        src_col_fp += src_col_step;

        if (have_geometric_zone_clip) {
            while (geom_dx_idx < geom_dx_count && dx >= geom_dx_ends[geom_dx_idx]) {
                geom_dx_idx++;
            }
            if (geom_dx_idx >= geom_dx_count || dx < geom_dx_starts[geom_dx_idx]) {
                if (profile_collect_stats) {
                    int total_rows = draw_bot - draw_top + 1;
                    if (total_rows > 0)
                        sprite_wall_occluded_rows_total += (uint64_t)total_rows;
                }
                continue;
            }
        }

        if (src_col >= eff_cols) src_col = eff_cols - 1;
        if ((uint32_t)src_col >= max_ptr_col) src_col = (int)(max_ptr_col - 1);

        uint32_t entry_off = ptr_offset + (uint32_t)src_col * 4;
        if (entry_off + 4 > ptr_size) continue;
        const uint8_t *entry = ptr_data + entry_off;
        const uint8_t mode = entry[0];
        const uint32_t wad_off = ((uint32_t)entry[1] << 16)
                               | ((uint32_t)entry[2] << 8)
                               | (uint32_t)entry[3];
        if (mode == 0 && wad_off == 0) continue;
        if (wad_off >= wad_size) continue;

        const uint8_t *src = wad + wad_off;

        /* Precompute texel shift from PTR mode (replaces per-pixel branch). */
        const int texel_shift = (mode == 0) ? 0 : (mode == 1) ? 5 : 10;

        /* Max valid row_idx for this column (replaces per-pixel bounds check).
         * Each row is 2 bytes; need (row_idx + 1) * 2 <= remaining WAD. */
        const int max_row_idx = (int)((wad_size - wad_off) / 2) - 1;
        if (max_row_idx < 0) continue;
        if (down_strip_i > max_row_idx) continue;

        const uint8_t *src_base = src + (size_t)down_strip_i * 2u;
        const int max_src_row_col = max_row_idx - down_strip_i;
        const int need_src_row_bounds = (max_src_row_col < (eff_rows - 1));
        const uint8_t *col_texel_lut = g_sprite_col_texel_lut;
        int use_col_texel_lut = 0;
#ifdef AB3D_AMIGA
        if(prepared_columns) {
            col_texel_lut=prepared_columns+(unsigned)src_col*(unsigned)eff_rows;
            use_col_texel_lut=1;
        } else
#endif
        if (prefer_col_texel_lut) {
            int decode_rows = max_src_row_col + 1;
            if (decode_rows > eff_rows) decode_rows = eff_rows;
            if (decode_rows > 0) {
                int decode_column = 1;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
                /* A magnified source column can cover several screen columns. */
                decode_column = decoded_column != src_col;
                decoded_column = src_col;
#endif
                if (decode_column) for (int rr = 0; rr < decode_rows; rr++) {
                    const int src_byte = rr << 1;
                    const uint16_t w = sprite_word_read(src_base+src_byte);
                    g_sprite_col_texel_lut[rr] = (uint8_t)((w >> texel_shift) & 0x1F);
                }
                use_col_texel_lut = 1;
            }
        }

        /* Per-column wall depth occlusion: spill sprites only.
         * Local sprites rely on painter's algorithm — spans from step-face walls
         * in other zones get merged (min-z), which incorrectly occludes local
         * sprites that are in front of the real wall. */
        int seg_top[3], seg_bot[3], seg_count;
        if (!is_spill) {
            seg_top[0] = draw_top;
            seg_bot[0] = draw_bot;
            seg_count = 1;
        } else {
            const ColumnClip *cc = &g_renderer.clip;
            int occ_top[2], occ_bot[2], occ_count = 0;
            int32_t occ_min_z = 0;

            if (cc->z && cc->top && cc->bot &&
                screen_col >= 0 && screen_col < rw) {
                if (cc->z[screen_col] > 0 &&
                    cc->top[screen_col] <= cc->bot[screen_col] &&
                    cc->z[screen_col] < (int32_t)z) {
                    occ_top[occ_count] = cc->top[screen_col];
                    occ_bot[occ_count] = cc->bot[screen_col];
                    occ_min_z = cc->z[screen_col];
                    occ_count++;
                }
                if (cc->z2 && cc->top2 && cc->bot2 &&
                    cc->z2[screen_col] > 0 &&
                    cc->top2[screen_col] <= cc->bot2[screen_col] &&
                    cc->z2[screen_col] < (int32_t)z) {
                    occ_top[occ_count] = cc->top2[screen_col];
                    occ_bot[occ_count] = cc->bot2[screen_col];
                    if (occ_min_z <= 0 || cc->z2[screen_col] < occ_min_z)
                        occ_min_z = cc->z2[screen_col];
                    occ_count++;
                }
            }

            if (occ_count == 0) {
                seg_top[0] = draw_top;
                seg_bot[0] = draw_bot;
                seg_count = 1;
            } else {
                /* Column-local bottom bound: draw_bot itself is invariant across
                 * the column loop; a per-column clamp must not leak into later
                 * columns (that made spill clipping depend on draw column order
                 * and worker slice boundaries). */
                int col_draw_bot = draw_bot;

                if (occ_count == 2 && occ_top[0] > occ_top[1]) {
                    int tt = occ_top[0]; occ_top[0] = occ_top[1]; occ_top[1] = tt;
                    int tb = occ_bot[0]; occ_bot[0] = occ_bot[1]; occ_bot[1] = tb;
                }
                if (occ_count == 2 && occ_top[1] <= occ_bot[0] + 1) {
                    if (occ_bot[1] > occ_bot[0]) occ_bot[0] = occ_bot[1];
                    occ_count = 1;
                }
                seg_count = 0;
                int cur = draw_top;

                /* For spill sprites the floor clip is projected at sprite Z, but
                 * the step-face wall separating the zones is at a shorter column Z.
                 * Re-project clip_bot_sy at the nearest occluding wall Z (around
                 * the pitch-adjusted view center used for the original projection)
                 * so the sprite cannot extend below the floor as seen from the
                 * step face. */
                if (have_plane_clip && occ_min_z > 0) {
                    int32_t C = (int32_t)clip_bot_sy - view_center_y_px;
                    int floor_sy = view_center_y_px +
                        (int)(((int64_t)C * (int32_t)z) / occ_min_z);
                    if (floor_sy < col_draw_bot) col_draw_bot = floor_sy;
                }

                /* Visible intervals = [draw_top, col_draw_bot] minus occluder
                 * spans. Segment bounds must stay clamped to col_draw_bot: an
                 * occluder whose top starts below the sprite bottom (step face
                 * under the sprite's feet) must not extend the draw past it —
                 * rows below draw_bot index past the filled row LUT and smear
                 * stale texture at the wrong scale. */
                for (int oi = 0; oi < occ_count; oi++) {
                    if (cur > col_draw_bot) break;
                    if (cur < occ_top[oi] && seg_count < 3) {
                        int sb = occ_top[oi] - 1;
                        if (sb > col_draw_bot) sb = col_draw_bot;
                        seg_top[seg_count] = cur;
                        seg_bot[seg_count] = sb;
                        seg_count++;
                    }
                    if (occ_bot[oi] >= cur)
                        cur = occ_bot[oi] + 1;
                }
                if (cur <= col_draw_bot && seg_count < 3) {
                    seg_top[seg_count] = cur;
                    seg_bot[seg_count] = col_draw_bot;
                    seg_count++;
                }
            }
        }
        if (profile_collect_stats) {
            int total_rows = draw_bot - draw_top + 1;
            int visible_rows = 0;
            if (total_rows < 0) total_rows = 0;
            for (int si = 0; si < seg_count; si++) {
                int run = seg_bot[si] - seg_top[si] + 1;
                if (run > 0) visible_rows += run;
            }
            if (visible_rows < 0) visible_rows = 0;
            if (visible_rows > total_rows) visible_rows = total_rows;
            sprite_visible_rows_total += (uint64_t)visible_rows;
            sprite_wall_occluded_rows_total += (uint64_t)(total_rows - visible_rows);
        }
        if (seg_count <= 0) continue;

        /* Rasterize all visible intervals for this column. */
        if (expand) {
            for (int si = 0; si < seg_count; si++) {
                int col_top = seg_top[si];
                int col_bot = seg_bot[si];
                if (col_top > col_bot) continue;
                int row_lut_idx = col_top - draw_top;
                size_t pix = (size_t)col_top * rw_stride + (size_t)screen_col;
                size_t pix_cw = renderer_cw_index_xy(screen_col, col_top, rw, rh);
                if (fast_common_no_spill) {
                    const int *row_src_ptr = row_src_lut + row_lut_idx;
                    if (!need_src_row_bounds) {
                        if (use_col_texel_lut) {
                            for (int screen_row = col_top; screen_row <= col_bot; screen_row++) {
                                const int src_row = *row_src_ptr++;
                                const uint8_t texel = col_texel_lut[src_row];
                                if (texel != 0) {
                                    if (profile_collect_stats) sprite_opaque_writes_total++;
                                    rgb[pix] = spr_rgb[texel];
                                    cw[pix_cw] = spr_cw[texel];
                                    if (pick_graphic) pick_graphic[pix] = ctx->pick_object;
                                    if (mark_sprite_pick_zone_none) pick_zone[pix] = RENDERER_PICK_ZONE_NONE;
                                }
                                pix += rw_stride;
                                pix_cw += cw_step_y;
                            }
                        } else {
                            for (int screen_row = col_top; screen_row <= col_bot; screen_row++) {
                                const int src_row = *row_src_ptr++;
                                const int src_byte = src_row << 1;
                                const uint16_t w = sprite_word_read(src_base+src_byte);
                                const uint8_t texel = (uint8_t)((w >> texel_shift) & 0x1F);
                                if (texel != 0) {
                                    if (profile_collect_stats) sprite_opaque_writes_total++;
                                    rgb[pix] = spr_rgb[texel];
                                    cw[pix_cw] = spr_cw[texel];
                                    if (pick_graphic) pick_graphic[pix] = ctx->pick_object;
                                    if (mark_sprite_pick_zone_none) pick_zone[pix] = RENDERER_PICK_ZONE_NONE;
                                }
                                pix += rw_stride;
                                pix_cw += cw_step_y;
                            }
                        }
                    } else {
                        if (use_col_texel_lut) {
                            for (int screen_row = col_top; screen_row <= col_bot; screen_row++) {
                                const int src_row = *row_src_ptr++;
                                if (src_row <= max_src_row_col) {
                                    const uint8_t texel = col_texel_lut[src_row];
                                    if (texel != 0) {
                                        if (profile_collect_stats) sprite_opaque_writes_total++;
                                        rgb[pix] = spr_rgb[texel];
                                        cw[pix_cw] = spr_cw[texel];
                                        if (pick_graphic) pick_graphic[pix] = ctx->pick_object;
                                    if (mark_sprite_pick_zone_none) pick_zone[pix] = RENDERER_PICK_ZONE_NONE;
                                    }
                                }
                                pix += rw_stride;
                                pix_cw += cw_step_y;
                            }
                        } else {
                            for (int screen_row = col_top; screen_row <= col_bot; screen_row++) {
                                const int src_row = *row_src_ptr++;
                                if (src_row <= max_src_row_col) {
                                    const int src_byte = src_row << 1;
                                    const uint16_t w = sprite_word_read(src_base+src_byte);
                                    const uint8_t texel = (uint8_t)((w >> texel_shift) & 0x1F);
                                    if (texel != 0) {
                                        if (profile_collect_stats) sprite_opaque_writes_total++;
                                        rgb[pix] = spr_rgb[texel];
                                        cw[pix_cw] = spr_cw[texel];
                                        if (pick_graphic) pick_graphic[pix] = ctx->pick_object;
                                    if (mark_sprite_pick_zone_none) pick_zone[pix] = RENDERER_PICK_ZONE_NONE;
                                    }
                                }
                                pix += rw_stride;
                                pix_cw += cw_step_y;
                            }
                        }
                    }
                } else {
                    for (int screen_row = col_top; screen_row <= col_bot; screen_row++) {
                        const int src_row = row_src_lut[row_lut_idx];
                        if (have_pick) pick_player[pix] = pick_player_id;
                        if (!need_src_row_bounds || src_row <= max_src_row_col) {
                            const int src_byte = src_row << 1;
                            const uint16_t w = sprite_word_read(src_base+src_byte);
                            const uint8_t texel = (uint8_t)((w >> texel_shift) & 0x1F);
                            if (texel != 0) {
                                if (profile_collect_stats) sprite_opaque_writes_total++;
                                if (spill_visualize) {
                                    rgb[pix] = spill_vis_rgb;
                                    cw[pix_cw] = spill_vis_cw;
                                } else {
                                    rgb[pix] = spr_rgb[texel];
                                    cw[pix_cw] = spr_cw[texel];
                                }
                                if (pick_graphic) pick_graphic[pix] = ctx->pick_object;
                                    if (mark_sprite_pick_zone_none) pick_zone[pix] = RENDERER_PICK_ZONE_NONE;
                            }
                        }
                        pix += rw_stride;
                        pix_cw += cw_step_y;
                        row_lut_idx++;
                    }
                }
            }
        } else {
            for (int si = 0; si < seg_count; si++) {
                int col_top = seg_top[si];
                int col_bot = seg_bot[si];
                if (col_top > col_bot) continue;
                int row_lut_idx = col_top - draw_top;
                size_t pix = (size_t)col_top * rw_stride + (size_t)screen_col;
                size_t pix_cw = renderer_cw_index_xy(screen_col, col_top, rw, rh);
#if defined(AB3D_DOS) && !AB3D_CW_COL_MAJOR
                if(!have_pick && !pick_graphic && !spill_visualize && !mark_sprite_pick_zone_none) {
                    unsigned count=(unsigned)(col_bot-col_top+1),drawn;
                    const int *rows=row_src_lut+row_lut_idx;
                    if(use_col_texel_lut) {
                        unsigned limit=(unsigned)max_src_row_col;
                        if(limit>=(unsigned)eff_rows)limit=(unsigned)eff_rows-1;
                        drawn=dos_raster_sprite_texel_column(cw+pix_cw,count,(unsigned)rw,
                            col_texel_lut,spr_cw,rows,limit);
                    } else {
                        drawn=dos_raster_sprite_column(cw+pix_cw,count,(unsigned)rw,
                            src_base,spr_cw,rows,(unsigned)max_src_row_col,(unsigned)texel_shift);
                    }
                    if(profile_collect_stats)sprite_opaque_writes_total+=drawn;
                    continue;
                }
#elif defined(AB3D_AMIGA) && !AB3D_CW_COL_MAJOR
                if((!amiga_verify_native_sprites || amiga_raster_sprite_batch_active()) && !have_pick && !pick_graphic &&
                   !spill_visualize && !mark_sprite_pick_zone_none) {
                    unsigned drawn=amiga_raster_sprite_column(cw+pix_cw,col_bot-col_top+1,rw,
                        use_col_texel_lut?col_texel_lut:src_base,spr_cw,row_src_lut+row_lut_idx,
                        (unsigned)max_src_row_col,(unsigned)texel_shift,use_col_texel_lut!=0);
                    if(profile_collect_stats)sprite_opaque_writes_total+=drawn;
                    continue;
                }
#endif
                if (fast_common_no_spill) {
                    const int *row_src_ptr = row_src_lut + row_lut_idx;
                    if (!need_src_row_bounds) {
                        if (use_col_texel_lut) {
                            for (int screen_row = col_top; screen_row <= col_bot; screen_row++) {
                                const int src_row = *row_src_ptr++;
                                const uint8_t texel = col_texel_lut[src_row];
                                if (texel != 0) {
                                    if (profile_collect_stats) sprite_opaque_writes_total++;
                                    cw[pix_cw] = spr_cw[texel];
                                    if (pick_graphic) pick_graphic[pix] = ctx->pick_object;
                                    if (mark_sprite_pick_zone_none) pick_zone[pix] = RENDERER_PICK_ZONE_NONE;
                                }
                                pix += rw_stride;
                                pix_cw += cw_step_y;
                            }
                        } else {
                            for (int screen_row = col_top; screen_row <= col_bot; screen_row++) {
                                const int src_row = *row_src_ptr++;
                                const int src_byte = src_row << 1;
                                const uint16_t w = sprite_word_read(src_base+src_byte);
                                const uint8_t texel = (uint8_t)((w >> texel_shift) & 0x1F);
                                if (texel != 0) {
                                    if (profile_collect_stats) sprite_opaque_writes_total++;
                                    cw[pix_cw] = spr_cw[texel];
                                    if (pick_graphic) pick_graphic[pix] = ctx->pick_object;
                                    if (mark_sprite_pick_zone_none) pick_zone[pix] = RENDERER_PICK_ZONE_NONE;
                                }
                                pix += rw_stride;
                                pix_cw += cw_step_y;
                            }
                        }
                    } else {
                        if (use_col_texel_lut) {
                            for (int screen_row = col_top; screen_row <= col_bot; screen_row++) {
                                const int src_row = *row_src_ptr++;
                                if (src_row <= max_src_row_col) {
                                    const uint8_t texel = col_texel_lut[src_row];
                                    if (texel != 0) {
                                        if (profile_collect_stats) sprite_opaque_writes_total++;
                                        cw[pix_cw] = spr_cw[texel];
                                        if (pick_graphic) pick_graphic[pix] = ctx->pick_object;
                                    if (mark_sprite_pick_zone_none) pick_zone[pix] = RENDERER_PICK_ZONE_NONE;
                                    }
                                }
                                pix += rw_stride;
                                pix_cw += cw_step_y;
                            }
                        } else {
                            for (int screen_row = col_top; screen_row <= col_bot; screen_row++) {
                                const int src_row = *row_src_ptr++;
                                if (src_row <= max_src_row_col) {
                                    const int src_byte = src_row << 1;
                                    const uint16_t w = sprite_word_read(src_base+src_byte);
                                    const uint8_t texel = (uint8_t)((w >> texel_shift) & 0x1F);
                                    if (texel != 0) {
                                        if (profile_collect_stats) sprite_opaque_writes_total++;
                                        cw[pix_cw] = spr_cw[texel];
                                        if (pick_graphic) pick_graphic[pix] = ctx->pick_object;
                                    if (mark_sprite_pick_zone_none) pick_zone[pix] = RENDERER_PICK_ZONE_NONE;
                                    }
                                }
                                pix += rw_stride;
                                pix_cw += cw_step_y;
                            }
                        }
                    }
                } else {
                    for (int screen_row = col_top; screen_row <= col_bot; screen_row++) {
                        const int src_row = row_src_lut[row_lut_idx];
                        if (have_pick) pick_player[pix] = pick_player_id;
                        if (!need_src_row_bounds || src_row <= max_src_row_col) {
                            const int src_byte = src_row << 1;
                            const uint16_t w = sprite_word_read(src_base+src_byte);
                            const uint8_t texel = (uint8_t)((w >> texel_shift) & 0x1F);
                            if (texel != 0) {
                                if (profile_collect_stats) sprite_opaque_writes_total++;
                                cw[pix_cw] = spill_visualize ? spill_vis_cw : spr_cw[texel];
                                if (pick_graphic) pick_graphic[pix] = ctx->pick_object;
                                    if (mark_sprite_pick_zone_none) pick_zone[pix] = RENDERER_PICK_ZONE_NONE;
                            }
                        }
                        pix += rw_stride;
                        pix_cw += cw_step_y;
                        row_lut_idx++;
                    }
                }
            }
        }
    }

#ifdef AB3D_AMIGA
    if(amiga_sprite_columns_start)amiga_profile_stage(AMIGA_STAGE_SPRITE_COLUMNS,amiga_sprite_columns_start);
    if(amiga_sprite_verify) {
        for(int row=draw_top;row<=draw_bot;++row)
            if(memcmp(amiga_sprite_verify+(size_t)row*rw+sx+dx_start,
                      cw+(size_t)row*rw+sx+dx_start,(dx_end-dx_start)*sizeof *cw)) {
                fprintf(stderr,"Native sprite pixel mismatch: row %d, columns %d-%d\n",row,sx+dx_start,sx+dx_end);
                exit(1);
            }
        ++amiga_native_sprites_verified;
        ab3d_aligned_free(amiga_sprite_verify);
    }
#endif
    if (profile_collect_stats) {
        uint64_t tested_pixels = sprite_visible_rows_total;
        ctx->workload_stats.sprite_pixels_visible += sprite_visible_rows_total;
        ctx->workload_stats.sprite_pixels_wall_occluded += sprite_wall_occluded_rows_total;
        ctx->workload_stats.sprite_pixels_spill_occluded += sprite_spill_occluded_rows_total;
        ctx->workload_stats.sprite_pixels_tested += tested_pixels;
        ctx->workload_stats.sprite_pixels_drawn += sprite_opaque_writes_total;
    }
}

void renderer_draw_sprite(int16_t screen_x, int16_t screen_y,
                          int16_t width, int16_t height, int16_t z,
                          const uint8_t *wad, size_t wad_size,
                          const uint8_t *ptr_data, size_t ptr_size,
                          const uint8_t *pal, size_t pal_size,
                          uint32_t ptr_offset, uint16_t down_strip,
                          int src_cols, int src_rows,
                          int16_t brightness, int sprite_type,
                          int32_t clip_top_sy, int32_t clip_bot_sy)
{
    RenderSliceContext ctx;
    render_slice_context_init(&ctx, g_renderer.left_clip, g_renderer.right_clip,
                              g_renderer.top_clip, g_renderer.bot_clip);
    ctx.pick_player_id = 0;
    renderer_draw_sprite_ctx(&ctx, screen_x, screen_y, width, height, z,
                             wad, wad_size, ptr_data, ptr_size, pal, pal_size,
                             ptr_offset, down_strip, src_cols, src_rows, brightness,
                             sprite_type, ctx.left_clip, ctx.right_clip,
                             INT32_MIN, INT32_MIN,
                             clip_top_sy, clip_bot_sy, 0,
                             NULL, -1,
                             0, 0, 0,
                             0, 0);
}

static void renderer_draw_sprite_ctx_timed(RenderSliceContext *ctx,
                                           int16_t screen_x, int16_t screen_y,
                                           int16_t width, int16_t height, int16_t z,
                                           const uint8_t *wad, size_t wad_size,
                                           const uint8_t *ptr_data, size_t ptr_size,
                                           const uint8_t *pal, size_t pal_size,
                                           uint32_t ptr_offset, uint16_t down_strip,
                                           int src_cols, int src_rows,
                                           int16_t brightness, int sprite_type,
                                           int16_t clip_left_sx, int16_t clip_right_sx,
                                           int32_t clip_top_world, int32_t clip_bot_world,
                                           int32_t clip_top_sy, int32_t clip_bot_sy,
                                           int is_spill,
                                           const LevelState *geom_clip_level,
                                           int16_t geom_clip_zone,
                                           int32_t billboard_world_x,
                                           int32_t billboard_world_z,
                                           int32_t billboard_world_w,
                                           int16_t billboard_view_right_x,
                                           int16_t billboard_view_right_z)
{
    if (!ctx) return;
#ifdef AB3D_AMIGA
    uint64_t billboard_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
#endif

    if (ctx->profile_collect_stats) {
        uint64_t sprite_t0 = SDL_GetPerformanceCounter();
        renderer_draw_sprite_ctx(ctx,
                                 screen_x, screen_y,
                                 width, height, z,
                                 wad, wad_size,
                                 ptr_data, ptr_size,
                                 pal, pal_size,
                                 ptr_offset, down_strip,
                                 src_cols, src_rows,
                                 brightness, sprite_type,
                                 clip_left_sx, clip_right_sx,
                                 clip_top_world, clip_bot_world,
                                 clip_top_sy, clip_bot_sy,
                                 is_spill,
                                 geom_clip_level,
                                 geom_clip_zone,
                                 billboard_world_x,
                                 billboard_world_z,
                                 billboard_world_w,
                                 billboard_view_right_x,
                                 billboard_view_right_z);
        ctx->workload_stats.ticks_sprite += SDL_GetPerformanceCounter() - sprite_t0;
    } else {
        renderer_draw_sprite_ctx(ctx,
                                 screen_x, screen_y,
                                 width, height, z,
                                 wad, wad_size,
                                 ptr_data, ptr_size,
                                 pal, pal_size,
                                 ptr_offset, down_strip,
                                 src_cols, src_rows,
                                 brightness, sprite_type,
                                 clip_left_sx, clip_right_sx,
                                 clip_top_world, clip_bot_world,
                                 clip_top_sy, clip_bot_sy,
                                 is_spill,
                                 geom_clip_level,
                                 geom_clip_zone,
                                 billboard_world_x,
                                 billboard_world_z,
                                 billboard_world_w,
                                 billboard_view_right_x,
                                 billboard_view_right_z);
    }
#ifdef AB3D_AMIGA
    if(billboard_start)amiga_profile_stage(AMIGA_STAGE_BILLBOARD,billboard_start);
#endif
}

/* -----------------------------------------------------------------------
 * Draw gun overlay
 *
 * Translated from AB3DI.s DrawInGun (lines 2426-2535).
 * Amiga: gun graphic from Objects+9, GUNYOFFS=20, 3 chunks x 32 = 96 wide,
 * 78-GUNYOFFS = 58 lines tall. If gun graphics are not loaded, nothing is drawn.
 * ----------------------------------------------------------------------- */
static void renderer_draw_gun_columns(GameState *state, int col_start, int col_end)
{
    uint8_t *buf = renderer_active_buf();
    uint32_t *rgb = renderer_active_rgb();
    RendererPixel *cw = renderer_active_cw();
    if ((RENDER_TAGS_ENABLED && !buf) || !cw || (g_renderer_rgb_raster_expand && !rgb)) return;
    if (!state) return;

    int rw = g_renderer.width, rh = g_renderer.height;
    if (col_start < 0) col_start = 0;
    if (col_end > rw) col_end = rw;
    if (col_start >= col_end) return;

    if (!state->cfg_weapon_draw) return;

    PlayerState *plr = (state->mode == MODE_SLAVE) ? &state->plr2 : &state->plr1;
    if (plr->gun_selected < 0) return;

    int gun_type = plr->gun_selected;
    if (gun_type < 0 || gun_type >= 8) gun_type = 0;

    /* Amiga source gun frame: 96x58. Keep one uniform scale so overlay aspect is stable. */
    const int gun_w_src = GUN_COLS;
    const int gun_h_src = GUN_LINES;

    /* Use fractional scale (not integer steps) so size changes smoothly with resize.
     * Base follows height like the original intent, then fit uniformly to screen bounds. */
    int64_t scale_fp = (((int64_t)RENDER_SCALE * (int64_t)rh) << 16) / RENDER_DEFAULT_HEIGHT;
    int64_t fit_fp_w = ((int64_t)rw << 16) / gun_w_src;
    int64_t fit_fp_h = ((int64_t)rh << 16) / gun_h_src;
    if (scale_fp > fit_fp_w) scale_fp = fit_fp_w;
    if (scale_fp > fit_fp_h) scale_fp = fit_fp_h;
    if (scale_fp < 1) scale_fp = 1;

    int gun_w_draw = (int)(((int64_t)gun_w_src * scale_fp + 0x7FFF) >> 16);
    int gun_h_draw = (int)(((int64_t)gun_h_src * scale_fp + 0x7FFF) >> 16);

    /* If display output is wider/taller than the internal render target (e.g.
     * width clamped at 2048), SDL stretches the final image. Pre-compensate
     * gun width so only the weapon overlay preserves aspect after that stretch. */
    int present_w = (g_renderer.present_width > 0) ? g_renderer.present_width : rw;
    int present_h = (g_renderer.present_height > 0) ? g_renderer.present_height : rh;
    int64_t post_aspect_fp = ((int64_t)present_h * (int64_t)rw << 16)
                           / ((int64_t)present_w * (int64_t)rh);
    if (post_aspect_fp > 0) {
        gun_w_draw = (int)(((int64_t)gun_w_draw * post_aspect_fp + 0x7FFF) >> 16);
    }

    if (gun_w_draw < 1) gun_w_draw = 1;
    if (gun_h_draw < 1) gun_h_draw = 1;
    if (gun_w_draw > rw) gun_w_draw = rw;
    if (gun_h_draw > rh) gun_h_draw = rh;

    /* Keep the weapon at the bottom of the view. */
    int gy = rh - gun_h_draw;
    if (gy < 0) gy = 0;
    int gx = (rw - gun_w_draw) / 2;
    if (gun_type == ROCKET_LAUNCHER_GUN_IDX) {
        /* Port quirk: rocket launcher overlay is anchored to the right edge. */
        gx = rw - gun_w_draw;
    }

    int gun_x1 = gx + gun_w_draw;
    int draw_x0 = col_start;
    if (draw_x0 < gx) draw_x0 = gx;
    int draw_x1 = col_end;
    if (draw_x1 > gun_x1) draw_x1 = gun_x1;
    if (draw_x0 >= draw_x1) return;

    /* Draw from loaded gun data (newgunsinhand.wad + .ptr + .pal) if present */
    const uint8_t *gun_wad = g_renderer.gun_wad;
    const uint8_t *gun_ptr = g_renderer.gun_ptr;
    const uint8_t *gun_pal = g_renderer.gun_pal;
    size_t gun_wad_size = g_renderer.gun_wad_size;

    if (gun_wad && gun_ptr && gun_pal && gun_wad_size > 0) {
#ifdef AB3D_NATIVE_RGB565
        static uint16_t native_gun_palette[32];
        static const uint8_t *native_gun_palette_source;
        if(native_gun_palette_source!=gun_pal) {
            for(int i=0;i<32;i++)native_gun_palette[i]=renderer_pixel_from_be(gun_pal+i*2);
            native_gun_palette_source=gun_pal;
        }
#endif
        const GunAnim *anim = &gun_anims[gun_type];
        int anim_frame = plr->gun_frame;
        if (anim_frame > anim->num_frames) anim_frame = 0;
        int graphic_frame = anim->frames[anim_frame];
        if (graphic_frame > 3) graphic_frame = 0;
        uint32_t frame_slot = (uint32_t)(gun_type * 4 + graphic_frame);
        if (frame_slot >= 32) frame_slot = 0;
        uint32_t ptr_off = gun_ptr_frame_offsets[frame_slot];

        if (ptr_off != 0 || (gun_type != 5 && gun_type != 6)) {
            /* Draw scaled: map screen pixel to source by (draw size / source size) ratio */
            int draw_sy0 = gy;
            int draw_sy1 = gy + gun_h_draw;
            if (draw_sy0 < 0) draw_sy0 = 0;
            if (draw_sy1 > rh) draw_sy1 = rh;
#ifdef AB3D_DOS
            /* The source column depends only on x. Avoid a software 64-bit
             * division for every weapon pixel on a 486; values fit in 32 bits. */
#ifdef AB3D_NATIVE_RGB565
            uint8_t *dos_gun_columns=g_dos_gun_columns;
#else
            static int dos_gun_columns[RENDER_INTERNAL_MAX_DIM];
#endif
            for(int sx=draw_x0;sx<draw_x1;sx++)
                dos_gun_columns[sx]=(sx-gx)*gun_w_src/gun_w_draw;
#endif
            for (int sy = draw_sy0; sy < draw_sy1; sy++) {
                if (sy < 0) continue;
                int src_row = (int)((int64_t)(sy - gy) * (int64_t)gun_h_src / gun_h_draw);
                if (src_row >= gun_h_src) continue;
                for (int sx = draw_x0; sx < draw_x1 && sx < rw; sx++) {
                    if (sx < 0) continue;
#ifdef AB3D_DOS
                    int src_col=dos_gun_columns[sx];
#else
                    int src_col = (int)((int64_t)(sx - gx) * (int64_t)gun_w_src / gun_w_draw);
#endif
                    if (src_col >= gun_w_src) continue;

                    const uint8_t *col_ptr = gun_ptr + ptr_off + (uint32_t)src_col * 4;
                    uint8_t mode = col_ptr[0];
                    uint32_t wad_off = ((uint32_t)col_ptr[1] << 16) | ((uint32_t)col_ptr[2] << 8) | (uint32_t)col_ptr[3];
                    /* Match sprite PTR semantics: skip only when whole entry is zero.
                     * mode!=0 with wad_off==0 is valid (column data at WAD start). */
                    if (mode == 0 && wad_off == 0) continue;
                    if (wad_off >= gun_wad_size) continue;

                    const uint8_t *src = gun_wad + wad_off;
                    if (wad_off + (size_t)(src_row + 1) * 2 > gun_wad_size) continue;
                    uint16_t w = sprite_word_read(src+src_row*2u);
                    uint32_t idx;
                    if (mode == 0) {
                        idx = (uint32_t)(w & 31u);
                    } else if (mode == 1) {
                        idx = (uint32_t)((w >> 5) & 31u);
                    } else {
                        idx = (uint32_t)((w >> 10) & 31u);
                    }
                    if (idx == 0) continue;

                    uint16_t c12 = (uint16_t)((gun_pal[idx * 2u] << 8) | gun_pal[idx * 2u + 1]);
                    RENDER_TAG_STORE(buf[sy * rw + sx], 15);
                    if (g_renderer_rgb_raster_expand)
                        rgb[sy * rw + sx] = amiga12_to_argb(c12);
#ifdef AB3D_NATIVE_RGB565
                    renderer_cw_store_xy(cw,sx,sy,rw,rh,native_gun_palette[idx]);
#else
                    renderer_cw_store_xy(cw, sx, sy, rw, rh, renderer_pixel_from_c12(c12));
#endif
                }
            }
            return;
        }
    }

    /* Do not draw placeholder gun when real gun data is missing or slot unused */
}

static int renderer_gun_scaled_size(int *out_w,int *out_h)
{
    int rw=g_renderer.width,rh=g_renderer.height;
    if(rw<1 || rh<1)return 0;
    int64_t scale_fp=(((int64_t)RENDER_SCALE*rh)<<16)/RENDER_DEFAULT_HEIGHT;
    int64_t fit_w=((int64_t)rw<<16)/GUN_COLS,fit_h=((int64_t)rh<<16)/GUN_LINES;
    if(scale_fp>fit_w)scale_fp=fit_w;
    if(scale_fp>fit_h)scale_fp=fit_h;
    if(scale_fp<1)scale_fp=1;
    int w=(int)(((int64_t)GUN_COLS*scale_fp+0x7fff)>>16);
    int h=(int)(((int64_t)GUN_LINES*scale_fp+0x7fff)>>16);
    if(w<1)w=1;if(h<1)h=1;
    if(w>rw)w=rw;if(h>rh)h=rh;
    *out_w=w;*out_h=h;return 1;
}

#if defined(AB3D_DOS) && (defined(AB3D_NATIVE_RGB565) || defined(AB3D_DOS_INDEXED))
/* Cache exact nearest-neighbor weapon samples once per animation frame/size.
 * One reusable source-index bitmap bounds the full-height view's live memory.
 * Copy its opaque samples directly to the native framebuffer. */
/* Original PTR column packing and palette, sampled without a temporary RGBA image. */
static unsigned renderer_dos_gun_source(int slot,int x,int y)
{
    const uint8_t *ptr=g_renderer.gun_ptr+gun_ptr_frame_offsets[slot]+x*4;
    unsigned mode=ptr[0],offset=((unsigned)ptr[1]<<16)|((unsigned)ptr[2]<<8)|ptr[3];
    if((!mode && !offset) || offset+(size_t)GUN_LINES*2>g_renderer.gun_wad_size)return 0;
    const uint8_t *p=g_renderer.gun_wad+offset+y*2;
    unsigned word=sprite_word_read(p);
    unsigned index=(word>>(mode==0?0:mode==1?5:10))&31;
    if(!index)return 0;
    p=g_renderer.gun_pal+index*2;
    return (index<<16)|0x1000u|((unsigned)p[0]<<8)|p[1];
}
void renderer_dos_prepare_gun_cache(void)
{
    int w,h;
    if(!renderer_gun_scaled_size(&w,&h) || !g_renderer.gun_ptr ||
       !g_renderer.gun_pal || !g_renderer.gun_wad)return;
    if(g_dos_gun_pixels && w==g_dos_gun_width && h==g_dos_gun_height)return;
    renderer_dos_invalidate_gun_cache();
    int edge_x[GUN_COLS+1],edge_y[GUN_LINES+1];
    for(int i=0;i<=GUN_COLS;i++)edge_x[i]=(i*w+GUN_COLS-1)/GUN_COLS;
    for(int i=0;i<=GUN_LINES;i++)edge_y[i]=(i*h+GUN_LINES-1)/GUN_LINES;
    memset(g_dos_gun_empty,1,sizeof(g_dos_gun_empty));
    unsigned char seen[32]={0};
    size_t capacity=0;
    for(int g=0;g<8;g++) {
        for(int f=0;f<=gun_anims[g].num_frames;f++) {
            int frame=gun_anims[g].frames[f];if(frame>3)frame=0;
            int slot=g*4+frame;
            if(seen[slot] || ((g==5 || g==6) && !gun_ptr_frame_offsets[slot]))continue;
            seen[slot]=1;
            int left=w,top=h,right=0,bottom=0;
            for(int sy=0;sy<GUN_LINES;sy++)for(int sx=0;sx<GUN_COLS;sx++)
                if(renderer_dos_gun_source(slot,sx,sy) && edge_x[sx+1]>edge_x[sx] && edge_y[sy+1]>edge_y[sy]) {
                    if(edge_x[sx]<left)left=edge_x[sx];if(edge_y[sy]<top)top=edge_y[sy];
                    if(edge_x[sx+1]>right)right=edge_x[sx+1];if(edge_y[sy+1]>bottom)bottom=edge_y[sy+1];
                }
            if(right<=left || bottom<=top)continue;
            SDL_Rect crop={left,top,right-left,bottom-top};
            g_dos_gun_crops[slot]=crop;g_dos_gun_empty[slot]=0;
            size_t bytes=((crop.w+3)&~3u)*(size_t)crop.h;
            if(bytes>capacity)capacity=bytes;
        }
    }
    /* Reserve the largest single frame before loading level data. Animation
     * changes reuse it instead of fragmenting the live 4 MB heap. */
    size_t needed=capacity?capacity:1;
    if(needed>g_dos_gun_capacity) {
        uint8_t *pixels=realloc(g_dos_gun_pixels,needed);
        if(!pixels)ab3d_out_of_memory("DOS weapon cache",needed);
        g_dos_gun_pixels=pixels;g_dos_gun_capacity=needed;
    }
#ifdef AB3D_NATIVE_RGB565
    for(unsigned i=0;i<32;i++)
        g_dos_gun_palette[i]=renderer_pixel_from_be(g_renderer.gun_pal+i*2);
#endif
    g_dos_gun_width=w;g_dos_gun_height=h;
    printf("[DOS VIDEO] weapon cache: %lu bytes, exact source indices\n",(unsigned long)capacity);
}
static void renderer_dos_draw_gun_cached(GameState *state)
{
    if(!state || !state->cfg_weapon_draw)return;
    int slot,x,y,w,h;
    if(!renderer_get_gun_draw_info(state,&slot,&x,&y,&w,&h))return;
    if(!g_dos_gun_pixels || w!=g_dos_gun_width || h!=g_dos_gun_height)
        renderer_dos_prepare_gun_cache();
    if(g_dos_gun_empty[slot])return;
    SDL_Rect crop=g_dos_gun_crops[slot];
    int pitch=(crop.w+3)&~3;
    if(slot!=g_dos_gun_cached_slot) {
        const int sw=GUN_COLS,sh=GUN_LINES;
        if(!g_renderer.gun_ptr || !g_renderer.gun_pal || !g_renderer.gun_wad) {
            ab3d_fatal("Cannot decode DOS weapon frame %d: weapon assets missing",slot);
        }
        int edge_x[GUN_COLS+1],edge_y[GUN_LINES+1];
        for(int i=0;i<=sw;i++)edge_x[i]=(i*w+sw-1)/sw;
        for(int i=0;i<=sh;i++)edge_y[i]=(i*h+sh-1)/sh;
        /* Retain every opaque sampled pixel, without storing empty margins. */
        memset(g_dos_gun_pixels,DOS_GUN_CACHE_KEY,(size_t)pitch*crop.h);
        for(int sy=0;sy<sh;sy++)for(int sx=0;sx<sw;sx++) {
            unsigned color=renderer_dos_gun_source(slot,sx,sy);
            if(!color || edge_x[sx+1]<=edge_x[sx] || edge_y[sy+1]<=edge_y[sy])continue;
#ifdef AB3D_NATIVE_RGB565
            Uint8 pixel=(Uint8)(color>>16);
#else
            Uint8 pixel=renderer_pixel_from_c12((uint16_t)(color&0xfff));
#endif
            for(int dy=edge_y[sy];dy<edge_y[sy+1];dy++) {
                Uint8 *out=g_dos_gun_pixels+(dy-crop.y)*pitch;
                for(int dx=edge_x[sx];dx<edge_x[sx+1];dx++)out[dx-crop.x]=pixel;
            }
        }
        g_dos_gun_cached_slot=slot;
    }
    /* Draw info fits the scaled weapon into the view, and crop is a subset
     * of that rectangle. No SDL surface or blit map is allocated here. */
    const uint8_t *in=g_dos_gun_pixels;
    RendererPixel *out=renderer_active_cw()+(y+crop.y)*g_renderer.width+x+crop.x;
    for(int row=0;row<crop.h;row++,in+=pitch,out+=g_renderer.width) {
        for(int col=0;col<crop.w;col++) {
            unsigned pixel=in[col];
            if(pixel==DOS_GUN_CACHE_KEY)continue;
#ifdef AB3D_NATIVE_RGB565
            out[col]=g_dos_gun_palette[pixel];
#else
            out[col]=(RendererPixel)pixel;
#endif
        }
    }
}
#endif

#ifdef AB3D_AMIGA
static void renderer_amiga_release_gun_frames(void)
{
    for(unsigned i=0;i<32;++i)ab3d_aligned_free(amiga_gun_frames[i].runs);
    memset(amiga_gun_frames,0,sizeof amiga_gun_frames);
    ab3d_aligned_free(amiga_gun_pixels);
    ab3d_aligned_free(amiga_gun_runs);
    amiga_gun_pixels=NULL;
    amiga_gun_runs=NULL;
    amiga_gun_slot=-1;
    amiga_gun_wad=NULL;
}

static bool renderer_amiga_prepare_gun_slot(int slot,int w,int h)
{
    if (amiga_gun_width != w || amiga_gun_height != h ||
        amiga_gun_wad != g_renderer.gun_wad) {
        renderer_amiga_release_gun_frames();
        amiga_gun_width=w;
        amiga_gun_height=h;
        amiga_gun_wad=g_renderer.gun_wad;
    }
    if(amiga_gun_frames[slot].runs)return true;
    if(!amiga_gun_pixels) {
        amiga_gun_pixels = ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE, (size_t)w * h * 2);
        amiga_gun_runs = ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,
                                            (size_t)h * ((GUN_COLS + 1) / 2) * sizeof *amiga_gun_runs);
        if (!amiga_gun_pixels || !amiga_gun_runs) {
            ab3d_out_of_memory("weapon overlay",!amiga_gun_pixels?(size_t)w*h*2:
                (size_t)h*((GUN_COLS+1)/2)*sizeof *amiga_gun_runs);
        }
    }
    if (slot != amiga_gun_slot) {
        uint32_t source[GUN_COLS * GUN_LINES];
        if (!renderer_decode_gun_frame_rgba(slot, source)) return false;
        uint16_t colors[GUN_COLS * GUN_LINES];
        /* Word 1 in component order cannot be an expanded 4-bit color. */
        const uint16_t transparent=amiga_rgb565_order(1);
        for (unsigned i = 0; i < GUN_COLS * GUN_LINES; i++) {
            uint32_t c = source[i];
            colors[i] = c ? renderer_pixel_from_c12(((c & 0xf0) << 4) | ((c >> 8) & 0xf0) | ((c >> 20) & 15)) : transparent;
        }
        uint8_t map[RENDER_INTERNAL_MAX_DIM];
        for (int col = 0; col < w; col++) map[col] = col * GUN_COLS / w;
        amiga_gun_run_count = 0;
        for (int row = 0; row < h; row++) {
            const uint16_t *src = colors + (row * GUN_LINES / h) * GUN_COLS;
            uint16_t *dest = amiga_gun_pixels + (size_t)row * w;
            for (int col = 0; col < w; col++) dest[col] = src[map[col]];
            for (int col = 0; col < w;) {
                while (col < w && dest[col] == transparent) col++;
                int first = col;
                while (col < w && dest[col] != transparent) col++;
                if (col > first)
                    amiga_gun_runs[amiga_gun_run_count++] = (AmigaGunRun){first,row,col-first};
            }
        }
        amiga_gun_slot = slot;
    }
    return true;
}

/* Prepare the actual animation slots before gameplay. Only the opaque
 * pixels and their exact scaled runs are retained in Fast RAM. Larger
 * modes and smaller memory configurations keep the existing one-frame
 * scratch path. */
void renderer_amiga_prepare_gun_frames(void)
{
    int w,h;
    if(amiga_verify_gun_cache)printf("[RTG] Weapon cache setup: %dx%d, assets=%d, Fast RAM=%lu KiB free/%lu KiB total\n",
        g_renderer.width,g_renderer.height,g_renderer.gun_wad!=NULL,
        (unsigned long)(AvailMem(MEMF_FAST)/1024),(unsigned long)(AvailMem(MEMF_FAST|MEMF_TOTAL)/1024));
    if(amiga_disable_gun_cache || g_renderer.width!=320 || g_renderer.height>256 ||
       !g_renderer.gun_wad || !renderer_gun_scaled_size(&w,&h) ||
       AvailMem(MEMF_FAST|MEMF_TOTAL)<32u*1024*1024 ||
       AvailMem(MEMF_FAST)<512u*1024)return;
    if(amiga_gun_width!=w || amiga_gun_height!=h || amiga_gun_wad!=g_renderer.gun_wad)
        renderer_amiga_release_gun_frames();
    unsigned prepared=0;
    size_t retained=0;
    bool complete=true;
    uint8_t seen[32]={0};
    for(int gun=0;gun<8;++gun) {
        for(int f=0;f<=gun_anims[gun].num_frames;++f) {
            int graphic=gun_anims[gun].frames[f];
            if(graphic>3)graphic=0;
            int slot=gun*4+graphic;
            if(seen[slot] || ((gun==5 || gun==6) && !gun_ptr_frame_offsets[slot]))continue;
            seen[slot]=1;
            if(amiga_gun_frames[slot].runs)continue;
            if(!renderer_amiga_prepare_gun_slot(slot,w,h)){complete=false;continue;}
            size_t words=0;
            for(unsigned i=0;i<amiga_gun_run_count;++i)words+=amiga_gun_runs[i].count;
            size_t bytes=amiga_gun_run_count*sizeof(AmigaGunRun)+words*sizeof(uint16_t);
            if(!bytes || AvailMem(MEMF_FAST)<bytes+512u*1024){complete=false;continue;}
            AmigaGunRun *runs=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,bytes);
            if(!runs){complete=false;continue;}
            memcpy(runs,amiga_gun_runs,amiga_gun_run_count*sizeof *runs);
            uint16_t *pixels=(uint16_t *)(runs+amiga_gun_run_count);
            for(unsigned i=0;i<amiga_gun_run_count;++i) {
                const AmigaGunRun *run=&runs[i];
                memcpy(pixels,amiga_gun_pixels+(size_t)run->y*w+run->x,
                       run->count*sizeof *pixels);
                pixels+=run->count;
            }
            amiga_gun_frames[slot]=(AmigaGunFrame){runs,amiga_gun_run_count};
            ++prepared;
            retained+=bytes;
        }
    }
    if(complete && prepared) {
        ab3d_aligned_free(amiga_gun_pixels);amiga_gun_pixels=NULL;
        ab3d_aligned_free(amiga_gun_runs);amiga_gun_runs=NULL;
        amiga_gun_slot=-1;
    }
    if(prepared)printf("[RTG] Prepared %u weapon frames, %lu bytes Fast RAM\n",prepared,(unsigned long)retained);
}

static void renderer_amiga_draw_gun(GameState *state)
{
    int slot,x,y,w,h;
    if(!state || !state->cfg_weapon_draw ||
       !renderer_get_gun_draw_info(state,&slot,&x,&y,&w,&h) ||
       !renderer_amiga_prepare_gun_slot(slot,w,h))return;
    uint16_t *dst = g_renderer.cw_buffer + (size_t)y * g_renderer.width + x;
    const AmigaGunFrame *frame=&amiga_gun_frames[slot];
    if(frame->runs) {
        const uint16_t *pixels=(const uint16_t *)(frame->runs+frame->count);
        for(unsigned i=0;i<frame->count;++i) {
            const AmigaGunRun *run=&frame->runs[i];
            amiga_raster_copy_words(dst+(size_t)run->y*g_renderer.width+run->x,pixels,run->count);
            pixels+=run->count;
        }
        return;
    }
    for (unsigned i = 0; i < amiga_gun_run_count; i++) {
        const AmigaGunRun *run = &amiga_gun_runs[i];
        memcpy(dst + (size_t)run->y * g_renderer.width + run->x,
               amiga_gun_pixels + (size_t)run->y * w + run->x, run->count * sizeof(uint16_t));
    }
}

bool renderer_amiga_verify_gun_frames(GameState *state)
{
    size_t count=(size_t)g_renderer.width*g_renderer.height;
    uint16_t *cw=g_renderer.cw_buffer;
    uint16_t *expected=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,count*sizeof *expected);
    if(!expected)return false;
    GameMode mode=state->mode;
    int gun=state->plr1.gun_selected,animation=state->plr1.gun_frame;
    bool draw=state->cfg_weapon_draw,pass=true;
    unsigned checked=0;
    uint8_t seen[32]={0};
    state->mode=MODE_SINGLE;
    state->cfg_weapon_draw=true;
    for(int g=0;g<8 && pass;++g)for(int f=0;f<=gun_anims[g].num_frames && pass;++f) {
        int slot,x,y,w,h;
        state->plr1.gun_selected=g;
        state->plr1.gun_frame=f;
        if(!renderer_get_gun_draw_info(state,&slot,&x,&y,&w,&h) || seen[slot])continue;
        seen[slot]=1;
        AmigaGunFrame frame=amiga_gun_frames[slot];
        if(!frame.runs){pass=false;break;}
        for(size_t i=0;i<count;++i)cw[i]=(uint16_t)(i*37u);
        renderer_amiga_draw_gun(state);
        memcpy(expected,cw,count*sizeof *cw);
        amiga_gun_frames[slot]=(AmigaGunFrame){0};
        for(size_t i=0;i<count;++i)cw[i]=(uint16_t)(i*37u);
        renderer_amiga_draw_gun(state);
        amiga_gun_frames[slot]=frame;
        pass=memcmp(expected,cw,count*sizeof *cw)==0;
        ++checked;
    }
    state->mode=mode;
    state->cfg_weapon_draw=draw;
    state->plr1.gun_selected=gun;
    state->plr1.gun_frame=animation;
    ab3d_aligned_free(expected);
    printf("[RTG] Weapon frame comparison: %u frames %s\n",checked,pass && checked?"PASS":"FAIL");
    return pass && checked;
}
#endif

void renderer_draw_gun(GameState *state)
{
#ifdef AB3D_AMIGA
    renderer_amiga_draw_gun(state);
    return;
#endif
#if defined(AB3D_DOS) && (defined(AB3D_NATIVE_RGB565) || defined(AB3D_DOS_INDEXED))
    if(!g_renderer_rgb_raster_expand) { renderer_dos_draw_gun_cached(state);return; }
#endif
    renderer_draw_gun_columns(state, 0, g_renderer.width);
}

#if defined(AB3D_DOS) && (defined(AB3D_NATIVE_RGB565) || defined(AB3D_DOS_INDEXED))
void renderer_dos_check_gun_frames(GameState *state, RendererPixel *expected, int pitch_pixels)
{
    size_t count=(size_t)g_renderer.width*g_renderer.height;
    /* This end-of-run diagnostic may overwrite the canvas and caller-owned
     * display scratch. Keep the original draw and cached draw independent. */
    RendererPixel *cw=renderer_active_cw();
    if(!expected || expected==cw || pitch_pixels<g_renderer.width) {
        fprintf(stderr,"DOS weapon comparison requires independent native scratch\n");exit(1);
    }
    GameMode mode=state->mode;state->mode=MODE_SINGLE;
    int gun=state->plr1.gun_selected,frame=state->plr1.gun_frame,checked=0;
    unsigned char seen[32]={0};
    for(int g=0;g<8;g++)for(int f=0;f<=gun_anims[g].num_frames;f++) {
        int slot,x,y,w,h;
        state->plr1.gun_selected=g;state->plr1.gun_frame=f;
        if(!renderer_get_gun_draw_info(state,&slot,&x,&y,&w,&h) || seen[slot])continue;
        seen[slot]=1;
        for(size_t i=0;i<count;i++){cw[i]=renderer_pixel_from_c12((uint16_t)((i*37)&4095));}
        renderer_draw_gun_columns(state,0,g_renderer.width);
        for(int row=0;row<g_renderer.height;row++)
            memcpy(expected+(size_t)row*pitch_pixels,cw+(size_t)row*g_renderer.width,
                   g_renderer.width*sizeof(RendererPixel));
        for(size_t i=0;i<count;i++){cw[i]=renderer_pixel_from_c12((uint16_t)((i*37)&4095));}
        renderer_dos_draw_gun_cached(state);
        for(int row=0;row<g_renderer.height;row++) {
            if(memcmp(expected+(size_t)row*pitch_pixels,cw+(size_t)row*g_renderer.width,
                      g_renderer.width*sizeof(RendererPixel))) {
                fprintf(stderr,"DOS cached weapon pixels differ: gun=%d animation=%d slot=%d row=%d\n",g,f,slot,row);exit(1);
            }
        }
        checked++;
    }
    state->mode=mode;state->plr1.gun_selected=gun;state->plr1.gun_frame=frame;
    printf("[DOSCHECK] %d scaled weapon frames: cached pixels match original draws\n",checked);
}
#endif

int renderer_get_gun_draw_info(const GameState *state, int *out_frame_slot,
                               int *out_ix, int *out_iy, int *out_iw, int *out_ih)
{
    if (!state) return 0;
    const PlayerState *plr = (state->mode == MODE_SLAVE) ? &state->plr2 : &state->plr1;
    if (plr->gun_selected < 0) return 0;

    int gun_type = plr->gun_selected;
    if (gun_type < 0 || gun_type >= 8) gun_type = 0;

    const GunAnim *anim = &gun_anims[gun_type];
    int anim_frame = plr->gun_frame;
    if (anim_frame > anim->num_frames) anim_frame = 0;
    int graphic_frame = anim->frames[anim_frame];
    if (graphic_frame > 3) graphic_frame = 0;
    int frame_slot = gun_type * 4 + graphic_frame;
    if (frame_slot >= 32) frame_slot = 0;

    /* Guns 5 and 6 have no data */
    if (gun_ptr_frame_offsets[frame_slot] == 0 && (gun_type == 5 || gun_type == 6)) return 0;

    /* Require gun assets to be loaded */
    if (!g_renderer.gun_wad || !g_renderer.gun_ptr || !g_renderer.gun_pal) return 0;

    int rw=g_renderer.width,rh=g_renderer.height,gun_w_draw,gun_h_draw;
    if(!renderer_gun_scaled_size(&gun_w_draw,&gun_h_draw))return 0;

    int gy = rh - gun_h_draw;
    if (gy < 0) gy = 0;
    int gx = (rw - gun_w_draw) / 2;
    if (gun_type == ROCKET_LAUNCHER_GUN_IDX)
        gx = rw - gun_w_draw;

    if (out_frame_slot) *out_frame_slot = frame_slot;
    if (out_ix) *out_ix = gx;
    if (out_iy) *out_iy = gy;
    if (out_iw) *out_iw = gun_w_draw;
    if (out_ih) *out_ih = gun_h_draw;
    return 1;
}

int renderer_gun_src_width(void)  { return GUN_COLS;  }
int renderer_gun_src_height(void) { return GUN_LINES; }

int renderer_decode_gun_frame_rgba(int frame_slot, uint32_t *out_rgba)
{
    if (frame_slot < 0 || frame_slot >= 32) return 0;
    if (!g_renderer.gun_wad || !g_renderer.gun_ptr || !g_renderer.gun_pal) return 0;

    int gun_type = frame_slot / 4;
    uint32_t ptr_off = gun_ptr_frame_offsets[frame_slot];
    if (ptr_off == 0 && (gun_type == 5 || gun_type == 6)) return 0;

    const uint8_t *gun_wad = g_renderer.gun_wad;
    const uint8_t *gun_ptr = g_renderer.gun_ptr;
    const uint8_t *gun_pal = g_renderer.gun_pal;
    size_t wad_size = g_renderer.gun_wad_size;

    /* Start with all pixels transparent */
    for (int i = 0; i < GUN_COLS * GUN_LINES; i++)
        out_rgba[i] = 0u;

    for (int src_col = 0; src_col < GUN_COLS; src_col++) {
        const uint8_t *col_ptr = gun_ptr + ptr_off + (uint32_t)src_col * 4;
        uint8_t mode = col_ptr[0];
        uint32_t wad_off = ((uint32_t)col_ptr[1] << 16) | ((uint32_t)col_ptr[2] << 8) | (uint32_t)col_ptr[3];
        if (mode == 0 && wad_off == 0) continue;
        if (wad_off + (size_t)GUN_LINES * 2 > wad_size) continue;

        const uint8_t *src = gun_wad + wad_off;
        for (int src_row = 0; src_row < GUN_LINES; src_row++) {
            uint16_t w = sprite_word_read(src+src_row*2u);
            uint32_t idx;
            if (mode == 0)      idx = (uint32_t)(w & 31u);
            else if (mode == 1) idx = (uint32_t)((w >> 5) & 31u);
            else                idx = (uint32_t)((w >> 10) & 31u);
            if (idx == 0) continue;

            uint16_t c12 = (uint16_t)((gun_pal[idx * 2u] << 8) | gun_pal[idx * 2u + 1]);
            uint32_t r8 = ((uint32_t)(c12 >> 8) & 0xFu) * 0x11u;
            uint32_t g8 = ((uint32_t)(c12 >> 4) & 0xFu) * 0x11u;
            uint32_t b8 = ((uint32_t) c12        & 0xFu) * 0x11u;
            /* GL_RGBA, GL_UNSIGNED_BYTE: byte order R,G,B,A */
            out_rgba[src_row * GUN_COLS + src_col] = r8 | (g8 << 8) | (b8 << 16) | 0xFF000000u;
        }
    }
    return 1;
}

/* -----------------------------------------------------------------------
 * Sprite FRAMES tables (from ObjDraw3.ChipRam.s).
 *
 * Each frame entry is {ptr_offset, down_strip}:
 *   ptr_offset = byte offset into .ptr table for the starting column
 *   down_strip = vertical row offset within each column's data
 *
 * The Amiga stores these as dc.w pairs; ptr_offset values are in bytes
 * (column_index * 4 since each PTR entry is 4 bytes).
 * ----------------------------------------------------------------------- */
typedef struct { uint16_t ptr_off; uint16_t down_strip; } SpriteFrame;

/* Type 0 - ALIEN2: 64 cols/frame, walking 0-15, exploding 16-31, dying 32-33 */
static const SpriteFrame frames_alien[] = {
    {0,0},{64*4,0},{64*4*2,0},{64*4*3,0},{64*4*4,0},{64*4*5,0},{64*4*6,0},{64*4*7,0},
    {64*4*8,0},{64*4*9,0},{64*4*10,0},{64*4*11,0},{64*4*12,0},{64*4*13,0},{64*4*14,0},{64*4*15,0},
    /* frames 16-19: gib set 1 (Explode1Anim: vect=0 frames 16-19) */
    {4*(64*16),0},{4*(64*16+16),0},{4*(64*16+32),0},{4*(64*16+48),0},
    /* frames 20-23: gib set 2 (Explode2Anim: vect=0 frames 20-23) */
    {4*(64*16),16},{4*(64*16+16),16},{4*(64*16+32),16},{4*(64*16+48),16},
    /* frames 24-27: gib set 3 (Explode3Anim: vect=0 frames 24-27) */
    {4*(64*16),32},{4*(64*16+16),32},{4*(64*16+32),32},{4*(64*16+48),32},
    /* frames 28-31: gib set 4 (Explode4Anim: vect=0 frames 28-31) */
    {4*(64*16),48},{4*(64*16+16),48},{4*(64*16+32),48},{4*(64*16+48),48},
    /* frames 32-33: death animation (alien body lying on floor) */
    {64*4*17,0},{64*4*18,0}
};

/* Type 1 - PICKUPS: variable layout */
static const SpriteFrame frames_pickups[] = {
    {0,0},                /* 0: medikit */
    {0,32},               /* 1: big gun */
    {64*4,32},            /* 2: bullet */
    {32*4,0},             /* 3: ammo */
    {64*4,0},             /* 4: battery */
    {192*4,0},            /* 5: rockets */
    {128*4,0},{(128+16)*4,0},{(128+32)*4,0},{(128+48)*4,0},   /* 6-9: gunpop */
    {128*4,16},{(128+16)*4,16},{(128+32)*4,16},{(128+48)*4,16}, /* 10-13 */
    {128*4,32},{(128+16)*4,32},{(128+32)*4,32},{(64+16)*4,32}, /* 14-17 */
    {64*4,48},{(64+16)*4,48},                                   /* 18-19 */
    {(64+32)*4,0},        /* 20: rocket launcher */
    {64*4,32},{(64+16)*4,32},{(64+16)*4,48},{64*4,48},          /* 21-24: grenade */
    {128*4,32},           /* 25: shotgun */
    {256*4,0},            /* 26: grenade launcher */
    {64*3*4,32},          /* 27: shotgun shells*4 */
    {(64*3+32)*4,0},      /* 28: shotgun shells*20 */
    {(64*3+32)*4,32}      /* 29: grenade clip */
};

/* Type 2 - BIGBULLET */
static const SpriteFrame frames_bigbullet[] = {
    {0,0},{0,32},{32*4,0},{32*4,32},{64*4,0},{64*4,32},{96*4,0},{96*4,32},
    {128*4,0},{128*4,32},{32*5*4,0},{32*5*4,32},{32*6*4,0},{32*6*4,32},
    {32*7*4,0},{32*7*4,32},{32*8*4,0},{32*8*4,32},{32*9*4,0},{32*9*4,32}
};

/* Type 4 - FLYINGMONSTER: 64 cols/frame, 21 frames */
static const SpriteFrame frames_flying[] = {
    {0,0},{64*4,0},{64*4*2,0},{64*4*3,0},{64*4*4,0},{64*4*5,0},{64*4*6,0},{64*4*7,0},
    {64*4*8,0},{64*4*9,0},{64*4*10,0},{64*4*11,0},{64*4*12,0},{64*4*13,0},{64*4*14,0},{64*4*15,0},
    {64*4*16,0},{64*4*17,0},{64*4*18,0},{64*4*19,0},{64*4*20,0}
};

/* Type 5 - KEYS: 4 frames */
static const SpriteFrame frames_keys[] = {
    {0,0},{0,32},{32*4,0},{32*4,32}
};

/* Type 6 - ROCKETS: 12 frames */
static const SpriteFrame frames_rockets[] = {
    {0,0},{32*4,0},{0,32},{32*4,32},
    {64*4,0},{(64+32)*4,0},{64*4,32},{(64+32)*4,32},
    {128*4,0},{(128+32)*4,0},{128*4,32},{(128+32)*4,32}
};

/* Type 7 - BARREL: 1 frame */
static const SpriteFrame frames_barrel[] = { {0,0} };

/* Type 8 - EXPLOSION: 9 frames (uses explosion.wad/ptr, not bigbullet) */
static const SpriteFrame frames_explosion[] = {
    {0,0},{64*4,0},{64*4*2,0},{64*4*3,0},{64*4*4,0},{64*4*5,0},{64*4*6,0},{64*4*7,0},{64*4*8,0}
};

#ifdef AB3D_AMIGA
static void renderer_amiga_prepare_explosion_frames(void)
{
    amiga_raster_clear_prepared_sprites();
    unsigned slot=0;
    for(unsigned i=0;i<sizeof frames_explosion/sizeof *frames_explosion;++i) {
        AmigaSpriteRows source={.wad=g_renderer.sprite_wad[8],.ptr=g_renderer.sprite_ptr[8],
            .wad_bytes=g_renderer.sprite_wad_size[8],.ptr_bytes=g_renderer.sprite_ptr_size[8],
            .ptr_offset=frames_explosion[i].ptr_off,.down_strip=frames_explosion[i].down_strip,
            .columns=64,.rows=64};
        amiga_raster_prepare_sprite_frame(slot++,&source);
    }
    AmigaSpriteRows barrel={.wad=g_renderer.sprite_wad[7],.ptr=g_renderer.sprite_ptr[7],
        .wad_bytes=g_renderer.sprite_wad_size[7],.ptr_bytes=g_renderer.sprite_ptr_size[7],
        .ptr_offset=frames_barrel[0].ptr_off,.down_strip=frames_barrel[0].down_strip,
        .columns=64,.rows=64};
    amiga_raster_prepare_sprite_frame(slot,&barrel);
}
#endif


/* Type 9 - GUNS (in-hand): handled by gun renderer, but provide frames */
static const SpriteFrame frames_guns[] = {
    {96*4*20,0},{96*4*21,0},{96*4*22,0},{96*4*23,0},
    {96*4*4,0},{96*4*5,0},{96*4*6,0},{96*4*7,0},
    {96*4*16,0},{96*4*17,0},{96*4*18,0},{96*4*19,0},
    {96*4*12,0},{96*4*13,0},{96*4*14,0},{96*4*15,0},
    {96*4*24,0},{96*4*25,0},{96*4*26,0},{96*4*27,0},
    {0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},
    {96*4*0,0},{96*4*1,0},{96*4*2,0},{96*4*3,0}
};

/* Type 10 - MARINE: 19 frames, 64 cols each */
static const SpriteFrame frames_marine[] = {
    {0,0},{64*4,0},{(64*2)*4,0},{(64*3)*4,0},{(64*4)*4,0},{(64*5)*4,0},
    {(64*6)*4,0},{(64*7)*4,0},{(64*8)*4,0},{(64*9)*4,0},{(64*10)*4,0},
    {(64*11)*4,0},{(64*12)*4,0},{(64*13)*4,0},{(64*14)*4,0},{(64*15)*4,0},
    {(64*16)*4,0},{(64*17)*4,0},{(64*18)*4,0}
};

/* Type 11 - BIGALIEN: 4 frames, 128 cols each */
static const SpriteFrame frames_bigalien[] = {
    {0,0},{128*4,0},{128*4*2,0},{128*4*3,0}
};

/* Type 12 - LAMPS: 1 frame */
static const SpriteFrame frames_lamps[] = { {0,0} };

/* Type 13 - WORM: 21 frames, 90 cols each */
static const SpriteFrame frames_worm[] = {
    {0,0},{90*4,0},{90*4*2,0},{90*4*3,0},{90*4*4,0},{90*4*5,0},{90*4*6,0},{90*4*7,0},
    {90*4*8,0},{90*4*9,0},{90*4*10,0},{90*4*11,0},{90*4*12,0},{90*4*13,0},{90*4*14,0},{90*4*15,0},
    {90*4*16,0},{90*4*17,0},{90*4*18,0},{90*4*19,0},{90*4*20,0}
};

/* Type 14 - BIGCLAWS: 18 frames, 128 cols each */
static const SpriteFrame frames_bigclaws[] = {
    {0,0},{128*4,0},{128*4*2,0},{128*4*3,0},{128*4*4,0},{128*4*5,0},{128*4*6,0},{128*4*7,0},
    {128*4*8,0},{128*4*9,0},{128*4*10,0},{128*4*11,0},{128*4*12,0},{128*4*13,0},{128*4*14,0},{128*4*15,0},
    {128*4*16,0},{128*4*17,0}
};

/* Type 15 - TREE: 22 frames, 64 cols each (with repeats) */
static const SpriteFrame frames_tree[] = {
    {0,0},{64*4,0},{64*2*4,0},{64*3*4,0},
    {0,0},{64*4,0},{64*2*4,0},{64*3*4,0},
    {0,0},{64*4,0},{64*2*4,0},{64*3*4,0},
    {0,0},{64*4,0},{64*2*4,0},{64*3*4,0},
    {0,0},{0,0},
    {32*8*4,0},{32*9*4,0},{32*10*4,0},{32*11*4,0}
};

/* Master lookup: frames table + count per sprite type */
static const struct {
    const SpriteFrame *frames;
    int count;
} sprite_frames_table[MAX_SPRITE_TYPES] = {
    { frames_alien,     sizeof(frames_alien)/sizeof(SpriteFrame) },       /* 0 */
    { frames_pickups,   sizeof(frames_pickups)/sizeof(SpriteFrame) },     /* 1 */
    { frames_bigbullet, sizeof(frames_bigbullet)/sizeof(SpriteFrame) },   /* 2 */
    { NULL, 0 },                                                          /* 3 ugly monster */
    { frames_flying,    sizeof(frames_flying)/sizeof(SpriteFrame) },      /* 4 */
    { frames_keys,      sizeof(frames_keys)/sizeof(SpriteFrame) },        /* 5 */
    { frames_rockets,   sizeof(frames_rockets)/sizeof(SpriteFrame) },     /* 6 */
    { frames_barrel,    sizeof(frames_barrel)/sizeof(SpriteFrame) },      /* 7 */
    { frames_explosion, sizeof(frames_explosion)/sizeof(SpriteFrame) },   /* 8 */
    { frames_guns,      sizeof(frames_guns)/sizeof(SpriteFrame) },        /* 9 */
    { frames_marine,    sizeof(frames_marine)/sizeof(SpriteFrame) },      /* 10 */
    { frames_bigalien,  sizeof(frames_bigalien)/sizeof(SpriteFrame) },    /* 11 */
    { frames_lamps,     sizeof(frames_lamps)/sizeof(SpriteFrame) },       /* 12 */
    { frames_worm,      sizeof(frames_worm)/sizeof(SpriteFrame) },        /* 13 */
    { frames_bigclaws,  sizeof(frames_bigclaws)/sizeof(SpriteFrame) },    /* 14 */
    { frames_tree,      sizeof(frames_tree)/sizeof(SpriteFrame) },        /* 15 */
    { frames_marine,    sizeof(frames_marine)/sizeof(SpriteFrame) },      /* 16 tough (same as 10) */
    { frames_marine,    sizeof(frames_marine)/sizeof(SpriteFrame) },      /* 17 flame (same as 10) */
    { NULL, 0 }, { NULL, 0 }
};

/* Map ObjNumber -> enemy_params index (shared with objects.c death handling). */
static int renderer_obj_type_to_enemy_index(int8_t obj_type)
{
    switch (obj_type) {
    case OBJ_NBR_ALIEN:           return 0;
    case OBJ_NBR_ROBOT:           return 1;
    case OBJ_NBR_HUGE_RED_THING:  return 2;
    case OBJ_NBR_WORM:            return 3;
    case OBJ_NBR_FLAME_MARINE:    return 4;
    case OBJ_NBR_TOUGH_MARINE:    return 5;
    case OBJ_NBR_MARINE:          return 6;  /* Mutant Marine */
    case OBJ_NBR_BIG_NASTY:       return 7;
    case OBJ_NBR_SMALL_RED_THING: return 8;  /* BigClaws */
    case OBJ_NBR_FLYING_NASTY:    return 9;
    case OBJ_NBR_EYEBALL:         return 9;  /* same as FlyingNasty */
    case OBJ_NBR_TREE:            return 10;
    default:                      return -1;
    }
}

/* Distinguish runtime corpses (ported dead-state format) from level-authored
 * decorative OBJ_NBR_DEAD entries. Decorative props must keep authored
 * obj[8]/obj[10] vect/frame, matching Amiga ObjDraw3 BitMapObj. */
static int renderer_dead_object_is_runtime_corpse(const uint8_t *obj)
{
    if (!obj) return 0;

    int8_t original_type = (int8_t)obj[19];
    int param_idx = renderer_obj_type_to_enemy_index(original_type);
    if (param_idx < 0 || param_idx >= num_enemy_types) return 0;

    int death_index = (int)(uint8_t)obj[18];
    if (death_index < 0 || death_index >= 30) return 0;

    int16_t expected_frame = enemy_params[param_idx].death_frames[death_index];
    if (expected_frame < 0) return 0;

    return rd16(obj + 8) == expected_frame;
}

static int16_t renderer_fallback_vect_for_obj_number(int8_t obj_number)
{
    switch ((ObjNumber)obj_number) {
    case OBJ_NBR_ALIEN:           return 0;
    case OBJ_NBR_MEDIKIT:         return 1;
    case OBJ_NBR_BULLET:          return 2;
    case OBJ_NBR_BIG_GUN:         return 9;
    case OBJ_NBR_KEY:             return 5;
    case OBJ_NBR_PLR1:
    case OBJ_NBR_PLR2:
    case OBJ_NBR_MARINE:          return 10;
    case OBJ_NBR_ROBOT:           return 10;
    case OBJ_NBR_BIG_NASTY:       return 11;
    case OBJ_NBR_FLYING_NASTY:    return 4;
    case OBJ_NBR_AMMO:            return 1;
    case OBJ_NBR_BARREL:          return 7;
    case OBJ_NBR_WORM:            return 13;
    case OBJ_NBR_HUGE_RED_THING:  return 14;
    case OBJ_NBR_SMALL_RED_THING: return 14;
    case OBJ_NBR_TREE:            return 15;
    case OBJ_NBR_EYEBALL:         return 0;
    case OBJ_NBR_TOUGH_MARINE:    return 16;
    case OBJ_NBR_FLAME_MARINE:    return 17;
    default:                      return 0;
    }
}

/* Keep spill sizing aligned with final billboard draw sizing so spill gating
 * uses the true on-screen footprint (worm override, fallback vect, pop/barrel
 * explosion billboard handling). */
static void renderer_resolve_billboard_world_size_for_spill(const uint8_t *obj,
                                                            int is_shot_entry,
                                                            int *out_world_w,
                                                            int *out_world_h)
{
    int world_w = 32;
    int world_h = 32;
    if (obj) {
        world_w = (int)obj[6];
        world_h = (int)obj[7];
    }
    if (world_w <= 0) world_w = 32;
    if (world_h <= 0) world_h = 32;

    if (obj) {
        int8_t obj_number = (int8_t)obj[16];
        int16_t vect_num = rd16(obj + 8);
        if (obj_number == OBJ_NBR_DEAD && renderer_dead_object_is_runtime_corpse(obj)) {
            int8_t original_type = (int8_t)obj[19];
            if (original_type >= 0 && original_type <= OBJ_NBR_GAS_PIPE) {
                obj_number = original_type;
            }
        }

        {
            int use_fallback = (vect_num < 0 || vect_num >= MAX_SPRITE_TYPES ||
                                !g_renderer.sprite_wad[vect_num] || !g_renderer.sprite_ptr[vect_num]);
            if (!use_fallback && vect_num == 0 && obj_number != OBJ_NBR_ALIEN &&
                obj_number >= OBJ_NBR_ROBOT && obj_number <= OBJ_NBR_FLAME_MARINE) {
                use_fallback = 1;
            }
            if (use_fallback) {
                vect_num = renderer_fallback_vect_for_obj_number(obj_number);
            }
        }

        if ((ObjNumber)obj_number == OBJ_NBR_WORM) {
            world_w = 90;
            world_h = 100;
        }

        if (vect_num == 8) {
            int explosion_billboard = 0;
            if ((ObjNumber)obj_number == OBJ_NBR_BARREL) {
                explosion_billboard = 1;
            } else if (is_shot_entry && (int8_t)obj[30] != 0) {
                explosion_billboard = 1;
            }
            if (explosion_billboard) {
                world_w *= EXPLOSION_SIZE_CORRECTION;
                world_h *= EXPLOSION_SIZE_CORRECTION;
                if (world_w < 1) world_w = 1;
                if (world_h < 1) world_h = 1;
            }
        }
    }

    if (out_world_w) *out_world_w = world_w;
    if (out_world_h) *out_world_h = world_h;
}

/* ObjDraw3.ChipRam.s BitMapObj scales both billboard axes from object bytes
 * with the same <<7 / z projection step before drawing the full extents.
 * Use the same runtime sprite scale for X and Y so billboards keep the original
 * proportions instead of inheriting wall/floor vertical projection scale. */
static inline int renderer_project_billboard_size(int world_size, int64_t sprite_scale_fp16, int z)
{
    int64_t projected;
    if (world_size < 1) world_size = 1;
    if (sprite_scale_fp16 < (1LL << 16)) sprite_scale_fp16 = (1LL << 16);
    if (z < 1) z = 1;
    projected = renderer_project_size_fp16(world_size,sprite_scale_fp16,z);
    if (projected < 1) projected = 1;
    if (projected > INT_MAX) projected = INT_MAX;
    return (int)projected;
}

static inline int renderer_project_billboard_wall_y_size(const RendererState *r, int world_size, int z)
{
    int64_t projected;
    int32_t py = r ? r->proj_y_scale : PROJ_Y_SCALE;
    if (world_size < 1) world_size = 1;
    if (py < 1) py = 1;
    if (z < 1) z = 1;
    projected = renderer_divide_i64_i32((int64_t)world_size * py * RENDER_SCALE,z);
    if (projected < 1) projected = 1;
    if (projected > INT_MAX) projected = INT_MAX;
    return (int)projected;
}

/* renderer_draw_sprite_ctx takes int16 position/size. Saturate instead of
 * letting the call-site casts wrap: a wrapped height/screen-y breaks sprite
 * scaling and placement for very close billboards at high internal
 * resolutions. Must be applied before spill clip narrowing so the geometric
 * column mask and the final draw agree on the projected rect. */
static inline int16_t renderer_sprite_param_i16(int v)
{
    if (v < INT16_MIN) return INT16_MIN;
    if (v > INT16_MAX) return INT16_MAX;
    return (int16_t)v;
}

static int renderer_world_span_overlaps_room(int32_t center_world_y,
                                             int32_t half_span_world,
                                             int32_t room_top_world,
                                             int32_t room_bot_world)
{
    int32_t y0;
    int32_t y1;
    int32_t t = room_top_world;
    int32_t b = room_bot_world;

    if (t > b) {
        int32_t tmp = t;
        t = b;
        b = tmp;
    }
    if (half_span_world < 0) half_span_world = 0;

    y0 = center_world_y - half_span_world;
    y1 = center_world_y + half_span_world;
    return !(y1 < t || y0 > b);
}

static inline int32_t renderer_billboard_half_height_world_fp(int world_h)
{
    if (world_h <= 0) world_h = 32;
    return (int32_t)world_h << (WORLD_Y_FRAC_BITS - 1);
}

#define RENDERER_ZONE_EXIT_LIST_OFF 32
#define RENDERER_FLINE_SIZE         16
#define RENDERER_FLINE_X_OFF        0
#define RENDERER_FLINE_Z_OFF        2
#define RENDERER_FLINE_XLEN_OFF     4
#define RENDERER_FLINE_ZLEN_OFF     6
#define RENDERER_FLINE_CONNECT_OFF  8
static int renderer_resolve_zone_section_world_bounds(const LevelState *level,
                                                      int16_t zone_id,
                                                      int level_filter,
                                                      int32_t *out_top_world,
                                                      int32_t *out_bot_world);
#ifdef AB3D_DOS
static int16_t g_dos_zone_order_indices[RENDERER_MAX_ZONE_ORDER];
static const GameState *g_dos_zone_order_state;

static void renderer_prepare_dos_zone_order(const GameState *state)
{
    memset(g_dos_zone_order_indices, 0xFF, sizeof(g_dos_zone_order_indices));
    int count = state->zone_order_count;
    if (count < 0) count = 0;
    if (count > RENDERER_MAX_ZONE_ORDER) count = RENDERER_MAX_ZONE_ORDER;
    for (int i = 0; i < count; i++) {
        unsigned zone = (uint16_t)state->zone_order_zones[i];
        if (zone < RENDERER_MAX_ZONE_ORDER && g_dos_zone_order_indices[zone] < 0)
            g_dos_zone_order_indices[zone] = (int16_t)i;
    }
    g_dos_zone_order_state = state;
}
#endif

static int renderer_zone_order_index(const GameState *state, int16_t zone_id)
{
    if (!state || zone_id < 0) return -1;
#ifdef AB3D_DOS
    if (state == g_dos_zone_order_state && (uint16_t)zone_id < RENDERER_MAX_ZONE_ORDER)
        return g_dos_zone_order_indices[(uint16_t)zone_id];
#endif
    int count = state->zone_order_count;
    if (count < 0) count = 0;
    if (count > RENDERER_MAX_ZONE_ORDER) count = RENDERER_MAX_ZONE_ORDER;
    for (int i = 0; i < count; i++) {
        if (state->zone_order_zones[i] == zone_id) return i;
    }
    return -1;
}

#ifdef AB3D_DOS
void renderer_dos_check_zone_order_cache(const GameState *live_state)
{
    GameState fixture = {0};
    int16_t saved_indices[RENDERER_MAX_ZONE_ORDER];
    const GameState *saved_state = g_dos_zone_order_state;
    memcpy(saved_indices, g_dos_zone_order_indices, sizeof(saved_indices));
    static const int counts[] = {-5, 0, 1, 2, 7, 64, 128, 255, 256, 257, INT_MAX};
    static const int16_t zones[] = {-1, 0, 1, 2, 16, 63, 127, 239, 254, 255, 256, 300, INT16_MAX};
    unsigned checked = 0;
    for (int pattern = 0; pattern < 3; pattern++) {
        for (int i = 0; i < RENDERER_MAX_ZONE_ORDER; i++)
            fixture.zone_order_zones[i] = pattern == 0 ? i % 17
                : pattern == 1 ? (i % 5 ? i - 16 : 300)
                : (i % 3 ? 255 - i : -1);
        for (unsigned c = 0; c < sizeof(counts) / sizeof(*counts); c++) {
            fixture.zone_order_count = counts[c];
            renderer_prepare_dos_zone_order(&fixture);
            for (unsigned z = 0; z < sizeof(zones) / sizeof(*zones); z++) {
                int cached = renderer_zone_order_index(&fixture, zones[z]);
                int repeated = renderer_zone_order_index(&fixture, zones[z]);
                int other_owner = renderer_zone_order_index(live_state, zones[z]);
                g_dos_zone_order_state = NULL;
                int expected = renderer_zone_order_index(&fixture, zones[z]);
                int expected_other = renderer_zone_order_index(live_state, zones[z]);
                g_dos_zone_order_state = &fixture;
                if (cached != expected || repeated != expected || other_owner != expected_other) {
                    fprintf(stderr, "DOS frame zone-order cache mismatch\n"); exit(1);
                }
                checked++;
            }
        }
    }
    memcpy(g_dos_zone_order_indices, saved_indices, sizeof(saved_indices));
    g_dos_zone_order_state = saved_state;
    printf("[DOSCHECK] %u frame zone-order cases match linear search, including duplicates, missing and inactive owners\n", checked);
}
#endif

static int renderer_collect_billboard_zones(const LevelState *level, int16_t source_zone,
                                            int32_t x, int32_t z, int width,
                                            int16_t right_x, int16_t right_z,
                                            int16_t *out_zones, int capacity);

static int renderer_spill_draw_still_valid(const GameState *state,
                                           int16_t source_zone,
                                           int16_t draw_zone,
                                           int32_t billboard_world_x,
                                           int32_t billboard_world_z,
                                           int32_t billboard_world_w,
                                           int16_t billboard_view_right_x,
                                           int16_t billboard_view_right_z,
                                           int16_t draw_clip_left,
                                           int16_t draw_clip_right,
                                           int32_t scr_x,
                                           int32_t sprite_w)
{
    int left = scr_x - sprite_w / 2;
    if (!state || draw_clip_left >= draw_clip_right || sprite_w <= 0 ||
        left + sprite_w <= draw_clip_left || left >= draw_clip_right) return 0;
    int16_t zones[RENDERER_MAX_ZONE_ORDER];
    int count = renderer_collect_billboard_zones(&state->level, source_zone,
                                                 billboard_world_x, billboard_world_z,
                                                 billboard_world_w,
                                                 billboard_view_right_x, billboard_view_right_z,
                                                 zones, RENDERER_MAX_ZONE_ORDER);
    for (int i = 0; i < count; i++) if (zones[i] == draw_zone) return 1;
    return 0;
}

static int renderer_compute_billboard_world_segment(int32_t world_x,
                                                    int32_t world_z,
                                                    int32_t world_w,
                                                    int16_t view_right_x,
                                                    int16_t view_right_z,
                                                    int32_t *out_x0,
                                                    int32_t *out_z0,
                                                    int32_t *out_x1,
                                                    int32_t *out_z1)
{
    int32_t half_span_world;
    int64_t off_x64;
    int64_t off_z64;

    if (!out_x0 || !out_z0 || !out_x1 || !out_z1) return 0;
    if (world_w <= 0) return 0;

    half_span_world = world_w / 2;
    if (half_span_world < 1) half_span_world = 1;

#ifdef AB3D_AMIGA
    if(half_span_world<=65535) {
        off_x64=((int32_t)view_right_x*half_span_world)/16384;
        off_z64=((int32_t)view_right_z*half_span_world)/16384;
    } else
#endif
    {
        off_x64 = ((int64_t)view_right_x * (int64_t)half_span_world) / 16384;
        off_z64 = ((int64_t)view_right_z * (int64_t)half_span_world) / 16384;
    }
    if (off_x64 == 0 && off_z64 == 0) {
        if (view_right_x != 0) {
            off_x64 = (view_right_x > 0) ? 1 : -1;
        } else if (view_right_z != 0) {
            off_z64 = (view_right_z > 0) ? 1 : -1;
        } else {
            off_x64 = 1;
        }
    }

    *out_x0 = (int32_t)((int64_t)world_x - off_x64);
    *out_z0 = (int32_t)((int64_t)world_z - off_z64);
    *out_x1 = (int32_t)((int64_t)world_x + off_x64);
    *out_z1 = (int32_t)((int64_t)world_z + off_z64);
    return 1;
}

/* Narrow spill draw clip bounds to the envelope of screen columns where the
 * billboard lateral segment overlaps the destination zone polygon. The exact
 * per-span mask is applied later in renderer_draw_sprite_ctx. Return the
 * number of surviving ranges so a single exact span need not be clipped twice. */
static int renderer_spill_narrow_clip_to_zone_geometry(
    const LevelState *level,
    int16_t draw_zone,
    int32_t billboard_world_x,
    int32_t billboard_world_z,
    int32_t billboard_world_w,
    int16_t billboard_view_right_x,
    int16_t billboard_view_right_z,
    int32_t sprite_w,
    int32_t scr_x,
    int16_t *io_clip_left,
    int16_t *io_clip_right)
{
    int32_t seg_x0, seg_z0, seg_x1, seg_z1;
    int spr_l;
    int clip_dx_start, clip_dx_end;
    int span_starts[RENDERER_GEOM_CLIP_MAX_SPANS];
    int span_ends[RENDERER_GEOM_CLIP_MAX_SPANS];
    int geom_span_count;
    int geom_left, geom_right;

    if (!level || !io_clip_left || !io_clip_right || sprite_w <= 0)
        return 0;
    if (*io_clip_left >= *io_clip_right)
        return 0;

    if (!renderer_compute_billboard_world_segment(billboard_world_x, billboard_world_z,
                                                   billboard_world_w,
                                                   billboard_view_right_x, billboard_view_right_z,
                                                   &seg_x0, &seg_z0, &seg_x1, &seg_z1)) return 0;

    spr_l = (int)scr_x - (int)sprite_w / 2;
    clip_dx_start = (int)*io_clip_left - spr_l;
    clip_dx_end = (int)*io_clip_right - spr_l;
    if (clip_dx_start < 0) clip_dx_start = 0;
    if (clip_dx_end > (int)sprite_w) clip_dx_end = (int)sprite_w;
    if (clip_dx_end <= clip_dx_start) {
        *io_clip_right = *io_clip_left;
        return 0;
    }

    geom_span_count = renderer_zone_clip_segment_to_dx_ranges(level,
                                                               draw_zone,
                                                               seg_x0, seg_z0,
                                                               seg_x1, seg_z1,
                                                               (int)sprite_w,
                                                               clip_dx_start,
                                                               clip_dx_end,
                                                               span_starts,
                                                               span_ends,
                                                               NULL, NULL,
                                                               RENDERER_GEOM_CLIP_MAX_SPANS);
    if (geom_span_count <= 0) {
        *io_clip_right = *io_clip_left;
        return 0;
    }

    geom_left = span_starts[0] + spr_l;
    geom_right = span_ends[geom_span_count - 1] + spr_l;

    if ((int16_t)geom_left > *io_clip_left)
        *io_clip_left = (int16_t)geom_left;
    if ((int16_t)geom_right < *io_clip_right)
        *io_clip_right = (int16_t)geom_right;
    return geom_span_count;
}

static int64_t renderer_orient2d_i64(int32_t ax, int32_t az,
                                     int32_t bx, int32_t bz,
                                     int32_t cx, int32_t cz)
{
    return ((int64_t)bx - (int64_t)ax) * ((int64_t)cz - (int64_t)az)
         - ((int64_t)bz - (int64_t)az) * ((int64_t)cx - (int64_t)ax);
}

static int renderer_on_segment_i64(int32_t ax, int32_t az,
                                   int32_t bx, int32_t bz,
                                   int32_t px, int32_t pz)
{
    int32_t minx = (ax < bx) ? ax : bx;
    int32_t maxx = (ax > bx) ? ax : bx;
    int32_t minz = (az < bz) ? az : bz;
    int32_t maxz = (az > bz) ? az : bz;
    return (px >= minx && px <= maxx && pz >= minz && pz <= maxz);
}

static int renderer_segments_intersect_i32(int32_t a1x, int32_t a1z,
                                           int32_t a2x, int32_t a2z,
                                           int32_t b1x, int32_t b1z,
                                           int32_t b2x, int32_t b2z)
{
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    /* Separated boxes cannot intersect. Keep touching bounds inclusive, then
     * retain the original wide orientation and endpoint tests. */
    int32_t amin = a1x < a2x ? a1x : a2x, amax = a1x > a2x ? a1x : a2x;
    int32_t bmin = b1x < b2x ? b1x : b2x, bmax = b1x > b2x ? b1x : b2x;
    if (amax < bmin || bmax < amin) return 0;
#ifdef AB3D_AMIGA
    uint32_t span_x=(uint32_t)(amax>bmax?amax:bmax)-(uint32_t)(amin<bmin?amin:bmin);
#endif
    amin = a1z < a2z ? a1z : a2z; amax = a1z > a2z ? a1z : a2z;
    bmin = b1z < b2z ? b1z : b2z; bmax = b1z > b2z ? b1z : b2z;
    if (amax < bmin || bmax < amin) return 0;
    /* For two axis-aligned segments, inclusive box overlap already proves
     * intersection, including collinear overlaps and zero-length points. */
    if ((a1x == a2x || a1z == a2z) && (b1x == b2x || b1z == b2z)) return 1;
#endif
    int64_t o1,o2,o3,o4;
#ifdef AB3D_AMIGA
    uint32_t span_z=(uint32_t)(amax>bmax?amax:bmax)-(uint32_t)(amin<bmin?amin:bmin);
    /* A combined box no larger than 32767 units on either axis bounds
     * every orientation product and its signed difference to 32 bits. */
    if(span_x<=32767 && span_z<=32767) {
        int32_t ax=a2x-a1x,az=a2z-a1z,bx=b2x-b1x,bz=b2z-b1z;
        o1=ax*(b1z-a1z)-az*(b1x-a1x);
        o2=ax*(b2z-a1z)-az*(b2x-a1x);
        o3=bx*(a1z-b1z)-bz*(a1x-b1x);
        o4=bx*(a2z-b1z)-bz*(a2x-b1x);
    } else
#endif
    {
        o1=renderer_orient2d_i64(a1x,a1z,a2x,a2z,b1x,b1z);
        o2=renderer_orient2d_i64(a1x,a1z,a2x,a2z,b2x,b2z);
        o3=renderer_orient2d_i64(b1x,b1z,b2x,b2z,a1x,a1z);
        o4=renderer_orient2d_i64(b1x,b1z,b2x,b2z,a2x,a2z);
    }

    if (((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) &&
        ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0))) {
        return 1;
    }

    if (o1 == 0 && renderer_on_segment_i64(a1x, a1z, a2x, a2z, b1x, b1z)) return 1;
    if (o2 == 0 && renderer_on_segment_i64(a1x, a1z, a2x, a2z, b2x, b2z)) return 1;
    if (o3 == 0 && renderer_on_segment_i64(b1x, b1z, b2x, b2z, a1x, a1z)) return 1;
    if (o4 == 0 && renderer_on_segment_i64(b1x, b1z, b2x, b2z, a2x, a2z)) return 1;

    return 0;
}

static int renderer_point_within_segment_radius_i32(int32_t px, int32_t pz,
                                                    int32_t x1, int32_t z1,
                                                    int32_t x2, int32_t z2,
                                                    int32_t radius)
{
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    /* Widen before inflating bounds; rejection needs no squared distance or
     * interior projection division, including for zero-length segments. */
    if (radius < 0) radius = 0;
    if ((int64_t)px + radius < (x1 < x2 ? x1 : x2) ||
        (int64_t)px - radius > (x1 > x2 ? x1 : x2) ||
        (int64_t)pz + radius < (z1 < z2 ? z1 : z2) ||
        (int64_t)pz - radius > (z1 > z2 ? z1 : z2))
        return 0;
#endif
    int64_t dx = (int64_t)x2 - (int64_t)x1;
    int64_t dz = (int64_t)z2 - (int64_t)z1;
    int64_t vx = (int64_t)px - (int64_t)x1;
    int64_t vz = (int64_t)pz - (int64_t)z1;
    int64_t seg_len2 = dx * dx + dz * dz;
    int64_t dist2;
    int64_t r2;

    if (radius < 0) radius = 0;

    if (seg_len2 <= 0) {
        dist2 = vx * vx + vz * vz;
    } else {
        int64_t t_num = vx * dx + vz * dz;
        if (t_num <= 0) {
            dist2 = vx * vx + vz * vz;
        } else if (t_num >= seg_len2) {
            int64_t wx = (int64_t)px - (int64_t)x2;
            int64_t wz = (int64_t)pz - (int64_t)z2;
            dist2 = wx * wx + wz * wz;
        } else {
            int64_t v2 = vx * vx + vz * vz;
            dist2 = v2 - (t_num * t_num) / seg_len2;
            if (dist2 < 0) dist2 = 0;
        }
    }

    r2 = (int64_t)radius * (int64_t)radius;
    return dist2 <= r2;
}

#define RENDERER_PORTAL_CROSS_LINE_CAP 64
#define RENDERER_PORTAL_LINE_CACHE_SIZE 128u

typedef struct {
    const LevelState *level;
    const uint8_t *data;
    const uint8_t *zone_adds;
    const uint8_t *floor_lines;
    int32_t num_floor_lines;
    int16_t zone_a;
    int16_t zone_b;
    uint8_t valid;
    uint8_t line_count;
    int16_t lines[RENDERER_PORTAL_CROSS_LINE_CAP];
} RendererPortalLineCacheEntry;

static AB3D_THREAD_LOCAL RendererPortalLineCacheEntry
    g_renderer_portal_line_cache[RENDERER_PORTAL_LINE_CACHE_SIZE];

static inline unsigned renderer_portal_line_cache_slot(const LevelState *level,
                                                       int16_t zone_a,
                                                       int16_t zone_b)
{
    uintptr_t k = (uintptr_t)level;
    k ^= (uintptr_t)((uint32_t)(uint16_t)zone_a * 0x9E3779B1u);
    k ^= (uintptr_t)((uint32_t)(uint16_t)zone_b * 0x85EBCA6Bu);
    k ^= (k >> 11);
    return (unsigned)(k & (RENDERER_PORTAL_LINE_CACHE_SIZE - 1u));
}

static int renderer_collect_shared_portal_lines_uncached(const LevelState *level,
                                                         int16_t zone_a,
                                                         int16_t zone_b,
                                                         int16_t *out_lines,
                                                         int max_lines)
{
    int line_count = 0;

    if (!level || !level->data || !level->zone_adds || !level->floor_lines ||
        !out_lines || max_lines <= 0) {
        return 0;
    }

    for (int pass = 0; pass < 2 && line_count < max_lines; pass++) {
        int16_t src_zone = (pass == 0) ? zone_a : zone_b;
        int16_t dst_zone = (pass == 0) ? zone_b : zone_a;
        int32_t zone_off = rd32(level->zone_adds + (size_t)(uint16_t)src_zone * 4u);

        if (zone_off < 0) continue;

        {
            int16_t list_rel = rd16(level->data + zone_off + RENDERER_ZONE_EXIT_LIST_OFF);
            int64_t list_abs = (int64_t)zone_off + (int64_t)list_rel;

            if (list_abs < 0) continue;
            if (level->data_byte_count != 0 && (size_t)list_abs + 2u > level->data_byte_count)
                continue;

            {
                const uint8_t *el = level->data + (size_t)list_abs;
                for (int i = 0; i < 128 && line_count < max_lines; i++) {
                    int16_t entry = rd16(el + (size_t)i * 2u);
                    if (entry < 0) break;
                    if ((int32_t)entry >= level->num_floor_lines) continue;

                    {
                        int dup = 0;
                        for (int j = 0; j < line_count; j++) {
                            if (out_lines[j] == entry) {
                                dup = 1;
                                break;
                            }
                        }
                        if (dup) continue;
                    }

                    {
                        const uint8_t *fl = level->floor_lines + (size_t)(uint16_t)entry * RENDERER_FLINE_SIZE;
                        int16_t connect = rd16(fl + RENDERER_FLINE_CONNECT_OFF);
                        if (level_connect_to_zone_index(level, connect) == (int)dst_zone)
                            out_lines[line_count++] = entry;
                    }
                }
            }
        }
    }

    return line_count;
}

static int renderer_get_shared_portal_lines(const LevelState *level,
                                            int16_t from_zone,
                                            int16_t to_zone,
                                            int16_t *out_lines,
                                            int max_lines)
{
    int16_t zone_a = from_zone;
    int16_t zone_b = to_zone;
    int line_count = 0;
    unsigned slot;
    RendererPortalLineCacheEntry *entry;

    if (!out_lines || max_lines <= 0) return 0;
    if (!level || !level->data || !level->zone_adds || !level->floor_lines) return 0;

    if (zone_a > zone_b) {
        int16_t t = zone_a;
        zone_a = zone_b;
        zone_b = t;
    }

    slot = renderer_portal_line_cache_slot(level, zone_a, zone_b);
    entry = &g_renderer_portal_line_cache[slot];

    if (entry->valid &&
        entry->level == level &&
        entry->data == level->data &&
        entry->zone_adds == level->zone_adds &&
        entry->floor_lines == level->floor_lines &&
        entry->num_floor_lines == level->num_floor_lines &&
        entry->zone_a == zone_a &&
        entry->zone_b == zone_b) {
        line_count = (int)entry->line_count;
    } else {
        line_count = renderer_collect_shared_portal_lines_uncached(level,
                                                                   zone_a,
                                                                   zone_b,
                                                                   entry->lines,
                                                                   RENDERER_PORTAL_CROSS_LINE_CAP);
        if (line_count < 0) line_count = 0;
        if (line_count > RENDERER_PORTAL_CROSS_LINE_CAP)
            line_count = RENDERER_PORTAL_CROSS_LINE_CAP;

        entry->level = level;
        entry->data = level->data;
        entry->zone_adds = level->zone_adds;
        entry->floor_lines = level->floor_lines;
        entry->num_floor_lines = level->num_floor_lines;
        entry->zone_a = zone_a;
        entry->zone_b = zone_b;
        entry->line_count = (uint8_t)line_count;
        entry->valid = 1;
    }

    if (line_count > max_lines) line_count = max_lines;
    if (line_count > 0)
        memcpy(out_lines, entry->lines, (size_t)line_count * sizeof(*out_lines));
    return line_count;
}

static const uint8_t *renderer_zone_exit_list_ptr(const LevelState *level, int16_t zone_id)
{
    int zone_slots;
    int32_t zone_off;
    int16_t list_off;
    int64_t list_abs;
    if (!level || !level->data || !level->zone_adds) return NULL;
    zone_slots = level_zone_slot_count(level);
    if (zone_slots <= 0 || zone_id < 0 || zone_id >= zone_slots) return NULL;

    zone_off = rd32(level->zone_adds + (size_t)(uint16_t)zone_id * 4u);
    if (zone_off < 0) return NULL;
    if (level->data_byte_count > 0 && (size_t)zone_off + 34u > level->data_byte_count) return NULL;

    list_off = rd16(level->data + zone_off + RENDERER_ZONE_EXIT_LIST_OFF);
    list_abs = (int64_t)zone_off + (int64_t)list_off;
    if (list_abs < 0) return NULL;
    if (level->data_byte_count > 0 && (size_t)list_abs + 2u > level->data_byte_count) return NULL;
    return level->data + (size_t)list_abs;
}

static int renderer_point_on_segment_i32(int32_t px, int32_t pz,
                                         int32_t x1, int32_t z1,
                                         int32_t x2, int32_t z2)
{
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    /* Most polygon edges cannot contain this point. Check bounds before the
     * wide cross product; the original inclusive ownership is unchanged. */
    if (px < ((x1 < x2) ? x1 : x2) || px > ((x1 > x2) ? x1 : x2)) return 0;
    if (pz < ((z1 < z2) ? z1 : z2) || pz > ((z1 > z2) ? z1 : z2)) return 0;
    if (x1 == x2 || z1 == z2) return 1;
#endif
    int64_t cross = (int64_t)(px - x1) * (int64_t)(z2 - z1) -
                    (int64_t)(pz - z1) * (int64_t)(x2 - x1);
    if (cross != 0) return 0;
    if (px < ((x1 < x2) ? x1 : x2) || px > ((x1 > x2) ? x1 : x2)) return 0;
    if (pz < ((z1 < z2) ? z1 : z2) || pz > ((z1 > z2) ? z1 : z2)) return 0;
    return 1;
}

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
#include "platform/dos/geometry_dos.inc"
#else
static int renderer_zone_contains_point(const LevelState *level, int16_t zone_id, double x, double z)
{
    if (!level || !level->data || !level->zone_adds || !level->floor_lines)
        return 0;

    {
        int zone_slots = level_zone_slot_count(level);
        if (zone_slots <= 0 || zone_id < 0 || zone_id >= zone_slots)
            return 0;
    }

    {
        const uint8_t *list = renderer_zone_exit_list_ptr(level, zone_id);
        size_t data_len = level->data_byte_count;
        int inside = 0;
        int edges = 0;

        if (!list) return 0;

        for (int i = 0; i < 256; i++) {
            if (data_len != 0) {
                size_t list_off = (size_t)(list - level->data) + (size_t)i * 2u;
                if (list_off + 2u > data_len)
                    break;
            }

            {
                int16_t entry = rd16(list + (size_t)i * 2u);
                /* ObjectMove.s checkwalls ends at the first negative word.
                 * The following checkotherwalls list contains neighboring
                 * collision edges, not edges of this room's polygon. */
                if (entry < 0) break;
                if ((int32_t)entry >= level->num_floor_lines)
                    continue;

                {
                    const uint8_t *fl = level->floor_lines + (size_t)(uint16_t)entry * RENDERER_FLINE_SIZE;
                    int32_t x1 = rd16(fl + RENDERER_FLINE_X_OFF);
                    int32_t z1 = rd16(fl + RENDERER_FLINE_Z_OFF);
                    int32_t x2 = x1 + rd16(fl + RENDERER_FLINE_XLEN_OFF);
                    int32_t z2 = z1 + rd16(fl + RENDERER_FLINE_ZLEN_OFF);
                    edges++;

                    double cross = (x - x1) * (z2 - z1) - (z - z1) * (x2 - x1);
                    if (fabs(cross) <= 1e-7 &&
                        x >= (x1 < x2 ? x1 : x2) && x <= (x1 > x2 ? x1 : x2) &&
                        z >= (z1 < z2 ? z1 : z2) && z <= (z1 > z2 ? z1 : z2)) return 1;

                    if ((z1 > z) != (z2 > z)) {
                        double dz = (double)z2 - z1;
                        double lhs = (x - x1) * dz;
                        double rhs = (x2 - x1) * (z - z1);
                        if ((dz > 0 && lhs < rhs) || (dz < 0 && lhs > rhs))
                            inside ^= 1;
                    }
                }
            }
        }

        if (edges == 0) return 0;
        return inside;
    }
}

static void renderer_geom_clip_add_t_unique(double *vals, int *io_count, int max_vals, double t)
{
    const double eps = 1e-9;
    int count;
    if (!vals || !io_count || max_vals <= 0) return;

    if (t < 0.0) t = 0.0;
    if (t > 1.0) t = 1.0;

    count = *io_count;
    if (count < 0) count = 0;
    if (count > max_vals) count = max_vals;

    for (int i = 0; i < count; i++) {
        if (fabs(vals[i] - t) <= eps) return;
    }

    if (count >= max_vals) return;
    vals[count] = t;
    *io_count = count + 1;
}

static int renderer_zone_clip_segment_to_dx_ranges(const LevelState *level,
                                                   int16_t zone_id,
                                                   int32_t seg_x0,
                                                   int32_t seg_z0,
                                                   int32_t seg_x1,
                                                   int32_t seg_z1,
                                                   int width,
                                                   int clip_dx_start,
                                                   int clip_dx_end,
                                                   int *out_dx_start,
                                                   int *out_dx_end,
                                                   double *out_t_start,
                                                   double *out_t_end,
                                                   int max_ranges)
{
    const double eps = 1e-9;
    const uint8_t *list;
    size_t data_len;
    double t_vals[RENDERER_GEOM_CLIP_MAX_T_VALUES];
    int t_count = 0;
    int out_count = 0;

    if (!level || !level->data || !level->zone_adds || !level->floor_lines) return 0;
    if (!out_dx_start || !out_dx_end || max_ranges <= 0) return 0;
    if (width <= 0 || clip_dx_end <= clip_dx_start) return 0;

    list = renderer_zone_exit_list_ptr(level, zone_id);
    if (!list) return 0;
    data_len = level->data_byte_count;

    renderer_geom_clip_add_t_unique(t_vals, &t_count, RENDERER_GEOM_CLIP_MAX_T_VALUES, 0.0);
    renderer_geom_clip_add_t_unique(t_vals, &t_count, RENDERER_GEOM_CLIP_MAX_T_VALUES, 1.0);

    for (int i = 0; i < 256; i++) {
        if (data_len != 0) {
            size_t list_off = (size_t)(list - level->data) + (size_t)i * 2u;
            if (list_off + 2u > data_len)
                break;
        }

        {
            int16_t entry = rd16(list + (size_t)i * 2u);
            if (entry < 0) break;
            if ((int32_t)entry >= level->num_floor_lines)
                continue;

            {
                const uint8_t *fl = level->floor_lines + (size_t)(uint16_t)entry * RENDERER_FLINE_SIZE;
                int32_t ex0 = rd16(fl + RENDERER_FLINE_X_OFF);
                int32_t ez0 = rd16(fl + RENDERER_FLINE_Z_OFF);
                int32_t ex1 = ex0 + rd16(fl + RENDERER_FLINE_XLEN_OFF);
                int32_t ez1 = ez0 + rd16(fl + RENDERER_FLINE_ZLEN_OFF);

                if (!renderer_segments_intersect_i32(seg_x0, seg_z0, seg_x1, seg_z1,
                                                     ex0, ez0, ex1, ez1)) {
                    continue;
                }

                {
                    double sdx = (double)seg_x1 - (double)seg_x0;
                    double sdz = (double)seg_z1 - (double)seg_z0;
                    double edx = (double)ex1 - (double)ex0;
                    double edz = (double)ez1 - (double)ez0;
                    double denom = sdx * edz - sdz * edx;

                    if (fabs(denom) > eps) {
                        double nx = (double)ex0 - (double)seg_x0;
                        double nz = (double)ez0 - (double)seg_z0;
                        double t = (nx * edz - nz * edx) / denom;
                        renderer_geom_clip_add_t_unique(t_vals, &t_count,
                                                        RENDERER_GEOM_CLIP_MAX_T_VALUES,
                                                        t);
                    } else {
                        int64_t o0 = renderer_orient2d_i64(seg_x0, seg_z0, seg_x1, seg_z1, ex0, ez0);
                        int64_t o1 = renderer_orient2d_i64(seg_x0, seg_z0, seg_x1, seg_z1, ex1, ez1);
                        if (o0 == 0 && o1 == 0) {
                            if (llabs((long long)seg_x1 - (long long)seg_x0) >=
                                llabs((long long)seg_z1 - (long long)seg_z0)) {
                                int64_t denom_i = (int64_t)seg_x1 - (int64_t)seg_x0;
                                if (denom_i != 0) {
                                    double t0 = ((double)ex0 - (double)seg_x0) / (double)denom_i;
                                    double t1 = ((double)ex1 - (double)seg_x0) / (double)denom_i;
                                    renderer_geom_clip_add_t_unique(t_vals, &t_count,
                                                                    RENDERER_GEOM_CLIP_MAX_T_VALUES,
                                                                    t0);
                                    renderer_geom_clip_add_t_unique(t_vals, &t_count,
                                                                    RENDERER_GEOM_CLIP_MAX_T_VALUES,
                                                                    t1);
                                }
                            } else {
                                int64_t denom_i = (int64_t)seg_z1 - (int64_t)seg_z0;
                                if (denom_i != 0) {
                                    double t0 = ((double)ez0 - (double)seg_z0) / (double)denom_i;
                                    double t1 = ((double)ez1 - (double)seg_z0) / (double)denom_i;
                                    renderer_geom_clip_add_t_unique(t_vals, &t_count,
                                                                    RENDERER_GEOM_CLIP_MAX_T_VALUES,
                                                                    t0);
                                    renderer_geom_clip_add_t_unique(t_vals, &t_count,
                                                                    RENDERER_GEOM_CLIP_MAX_T_VALUES,
                                                                    t1);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for (int i = 1; i < t_count; i++) {
        double v = t_vals[i];
        int j = i - 1;
        while (j >= 0 && t_vals[j] > v) {
            t_vals[j + 1] = t_vals[j];
            j--;
        }
        t_vals[j + 1] = v;
    }

    for (int i = 0; i + 1 < t_count; i++) {
        double a = t_vals[i];
        double b = t_vals[i + 1];
        double mid;
        double mx;
        double mz;
        int sx;
        int ex;

        if (b - a <= eps) continue;

        mid = (a + b) * 0.5;
        /* Rounding to integer world units can put an outside midpoint on an
         * edge and admit the entire wrong interval. */
        mx = (double)seg_x0 + ((double)seg_x1 - (double)seg_x0) * mid;
        mz = (double)seg_z0 + ((double)seg_z1 - (double)seg_z0) * mid;
        if (!renderer_zone_contains_point(level, zone_id, mx, mz)) continue;

        /* Assign columns by pixel-center ownership so adjacent zones do not
         * both claim the same edge columns at a shared boundary. */
        sx = (int)ceil(a * (double)width - 0.5);
        ex = (int)ceil(b * (double)width - 0.5);

        if (sx < 0) sx = 0;
        if (ex > width) ex = width;
        if (sx < clip_dx_start) sx = clip_dx_start;
        if (ex > clip_dx_end) ex = clip_dx_end;
        if (ex <= sx) continue;

        if (out_count > 0 && sx <= out_dx_end[out_count - 1]) {
            if (ex > out_dx_end[out_count - 1])
                out_dx_end[out_count - 1] = ex;
            if (out_t_end && b > out_t_end[out_count - 1])
                out_t_end[out_count - 1] = b;
            continue;
        }

        if (out_count >= max_ranges) {
            break;
        }
        out_dx_start[out_count] = sx;
        out_dx_end[out_count] = ex;
        if (out_t_start) out_t_start[out_count] = a;
        if (out_t_end) out_t_end[out_count] = b;
        out_count++;
    }

    return out_count;
}

#endif /* AB3D_DOS integer sprite clipping */

static int renderer_zone_list_contains(const int16_t *zones, int count, int16_t zone_id)
{
    if (!zones || count <= 0) return 0;
    for (int i = 0; i < count; i++) {
        if (zones[i] == zone_id) return 1;
    }
    return 0;
}

#ifdef AB3D_DOS
/* The common authored room IDs fit in eight words. Keep the full signed
 * zone domain by using the original list for IDs outside that mask. */
static int renderer_dos_adjacent_contains(const uint32_t mask[8],
                                           const int16_t *zones, int count,
                                           int16_t zone_id)
{
    unsigned zone = (uint16_t)zone_id;
    if (zone < 256) return (mask[zone >> 5] >> (zone & 31)) & 1u;
    return renderer_zone_list_contains(zones, count, zone_id);
}
#endif

#define RENDERER_CONNECTED_ZONE_CACHE_SIZE 128u

typedef struct {
    const LevelState *level;
    const uint8_t *data;
    const uint8_t *zone_adds;
    const uint8_t *floor_lines;
    int32_t num_floor_lines;
    int16_t zone_id;
    uint8_t valid;
    uint8_t count;
    int16_t zones[RENDERER_SPILL_SEARCH_MAX_NEIGHBORS];
} RendererConnectedZoneCacheEntry;

static AB3D_THREAD_LOCAL RendererConnectedZoneCacheEntry
    g_renderer_connected_zone_cache[RENDERER_CONNECTED_ZONE_CACHE_SIZE];

static inline unsigned renderer_connected_zone_cache_slot(const LevelState *level,
                                                          int16_t zone_id)
{
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    /* Visible authored room IDs cluster. Direct slots avoid systematic
     * pointer-hash collisions; the full entry identity is still checked. */
    (void)level;
    return (uint16_t)zone_id & (RENDERER_CONNECTED_ZONE_CACHE_SIZE - 1u);
#else
    uintptr_t k = (uintptr_t)level;
    k ^= (uintptr_t)((uint32_t)(uint16_t)zone_id * 0x9E3779B1u);
    k ^= (k >> 9);
    return (unsigned)(k & (RENDERER_CONNECTED_ZONE_CACHE_SIZE - 1u));
#endif
}

static int renderer_collect_connected_zones_fast(const LevelState *level,
                                                 int16_t zone_id,
                                                 int16_t *out_zones,
                                                 int max_zones)
{
    const uint8_t *exit_list;
    int zone_slots;
    int out_count = 0;
    int cacheable;
    unsigned cache_slot = 0;
    RendererConnectedZoneCacheEntry *cache_entry = NULL;

    if (!level || !out_zones || max_zones <= 0 || !level->floor_lines) return 0;

    cacheable = (max_zones == RENDERER_SPILL_SEARCH_MAX_NEIGHBORS) ? 1 : 0;
    if (cacheable) {
        cache_slot = renderer_connected_zone_cache_slot(level, zone_id);
        cache_entry = &g_renderer_connected_zone_cache[cache_slot];

        if (cache_entry->valid &&
            cache_entry->level == level &&
            cache_entry->data == level->data &&
            cache_entry->zone_adds == level->zone_adds &&
            cache_entry->floor_lines == level->floor_lines &&
            cache_entry->num_floor_lines == level->num_floor_lines &&
            cache_entry->zone_id == zone_id) {
            out_count = (int)cache_entry->count;
            if (out_count > max_zones) out_count = max_zones;
            if (out_count > 0)
                memcpy(out_zones, cache_entry->zones, (size_t)out_count * sizeof(*out_zones));
            return out_count;
        }
    }

    zone_slots = level_zone_slot_count(level);
    if (zone_slots <= 0 || zone_id < 0 || zone_id >= zone_slots) return 0;

    exit_list = renderer_zone_exit_list_ptr(level, zone_id);
    if (!exit_list) return 0;

    for (int i = 0; i < 128 && out_count < max_zones; i++) {
        int16_t entry = rd16(exit_list + (size_t)i * 2u);
        if (entry < 0) break;
        if ((int32_t)entry >= level->num_floor_lines) continue;

        {
            const uint8_t *fl = level->floor_lines + (size_t)(uint16_t)entry * RENDERER_FLINE_SIZE;
            int16_t connect = rd16(fl + RENDERER_FLINE_CONNECT_OFF);
            int connect_zone = level_connect_to_zone_index(level, connect);
            if (connect_zone < 0 || connect_zone >= zone_slots || connect_zone == zone_id) continue;
            if (renderer_zone_list_contains(out_zones, out_count, (int16_t)connect_zone)) continue;
            out_zones[out_count++] = (int16_t)connect_zone;
        }
    }

    /* Include reverse links as well so one-way or asymmetrical connect data
     * does not block spill propagation. */
    for (int src_zone = 0; src_zone < zone_slots && out_count < max_zones; src_zone++) {
        const uint8_t *src_list;
        int points_to_zone = 0;

        if (src_zone == zone_id) continue;
        if (renderer_zone_list_contains(out_zones, out_count, (int16_t)src_zone)) continue;

        src_list = renderer_zone_exit_list_ptr(level, (int16_t)src_zone);
        if (!src_list) continue;

        for (int e = 0; e < 128; e++) {
            int16_t entry = rd16(src_list + (size_t)e * 2u);
            if (entry < 0) break;
            if ((int32_t)entry >= level->num_floor_lines) continue;

            {
                const uint8_t *fl = level->floor_lines + (size_t)(uint16_t)entry * RENDERER_FLINE_SIZE;
                int16_t connect = rd16(fl + RENDERER_FLINE_CONNECT_OFF);
                int connect_zone = level_connect_to_zone_index(level, connect);
                if (connect_zone == zone_id) {
                    points_to_zone = 1;
                    break;
                }
            }
        }

        if (!points_to_zone) continue;
        out_zones[out_count++] = (int16_t)src_zone;
    }

    if (cacheable && cache_entry) {
        int cached_count = out_count;
        if (cached_count < 0) cached_count = 0;
        if (cached_count > RENDERER_SPILL_SEARCH_MAX_NEIGHBORS)
            cached_count = RENDERER_SPILL_SEARCH_MAX_NEIGHBORS;

        if (cached_count > 0)
            memcpy(cache_entry->zones, out_zones, (size_t)cached_count * sizeof(*cache_entry->zones));
        cache_entry->level = level;
        cache_entry->data = level->data;
        cache_entry->zone_adds = level->zone_adds;
        cache_entry->floor_lines = level->floor_lines;
        cache_entry->num_floor_lines = level->num_floor_lines;
        cache_entry->zone_id = zone_id;
        cache_entry->count = (uint8_t)cached_count;
        cache_entry->valid = 1;
    }

    return out_count;
}

/* Follow every portal touched by the displayed billboard plane. A destination
 * need not share a boundary with the object's home zone: a wide billboard may
 * cross several narrow cells. Never use zone painter order as connectivity. */
static int renderer_collect_segment_zones(const LevelState *level, int16_t source_zone,
                                          int32_t x0, int32_t z0, int32_t x1, int32_t z1,
                                          int16_t *out_zones, int capacity)
{
    int slots = level_zone_slot_count(level);
    int16_t queue[RENDERER_MAX_ZONE_ORDER];
    uint32_t visited[RENDERER_MAX_ZONE_ORDER / 32] = {0};
    int count = 0, output = 0;
    if (!out_zones || capacity <= 0 || source_zone < 0 || source_zone >= slots ||
        source_zone >= RENDERER_MAX_ZONE_ORDER) return 0;
    queue[count++] = source_zone;
    visited[(unsigned)source_zone >> 5] |= 1u << (source_zone & 31);
    for (int head = 0; head < count; head++) {
        int16_t current = queue[head];
        int16_t adjacent[RENDERER_MAX_ZONE_ORDER];
        int neighbors = renderer_collect_connected_zones_fast(level, current, adjacent,
                                                               RENDERER_SPILL_SEARCH_MAX_NEIGHBORS);
        /* A full small cache entry may have truncated a high-degree room. */
        if (neighbors == RENDERER_SPILL_SEARCH_MAX_NEIGHBORS)
            neighbors = renderer_collect_connected_zones_fast(level, current, adjacent,
                                                               RENDERER_MAX_ZONE_ORDER);
        if (output < capacity) out_zones[output++] = current;
        for (int i = 0; i < neighbors; i++) {
            unsigned next = (uint16_t)adjacent[i];
            if (next >= (unsigned)slots || next >= RENDERER_MAX_ZONE_ORDER ||
                (visited[next >> 5] & (1u << (next & 31)))) continue;
            int16_t lines[RENDERER_PORTAL_CROSS_LINE_CAP];
            int line_count = renderer_get_shared_portal_lines(level, current, (int16_t)next,
                                                                lines, RENDERER_PORTAL_CROSS_LINE_CAP);
            int crosses = 0;
            for (int li = 0; li < line_count && !crosses; li++) {
                const uint8_t *line = level->floor_lines + (size_t)(uint16_t)lines[li] * RENDERER_FLINE_SIZE;
                int32_t ax = rd16(line), az = rd16(line + 2);
                crosses = renderer_segments_intersect_i32(x0, z0, x1, z1,
                                                           ax, az, ax + rd16(line + 4), az + rd16(line + 6));
            }
            if (!crosses) continue;
            visited[next >> 5] |= 1u << (next & 31);
            queue[count++] = (int16_t)next;
        }
    }
    return output;
}

static int renderer_collect_billboard_zones(const LevelState *level, int16_t source_zone,
                                            int32_t x, int32_t z, int width,
                                            int16_t right_x, int16_t right_z,
                                            int16_t *out_zones, int capacity)
{
    int32_t x0, z0, x1, z1;
    if (!renderer_compute_billboard_world_segment(x, z, width, right_x, right_z,
                                                   &x0, &z0, &x1, &z1)) return 0;
    return renderer_collect_segment_zones(level, source_zone, x0, z0, x1, z1, out_zones, capacity);
}

static int renderer_resolve_zone_section_world_bounds(const LevelState *level,
                                                      int16_t zone_id,
                                                      int level_filter,
                                                      int32_t *out_top_world,
                                                      int32_t *out_bot_world)
{
    const uint8_t *zone_data;
    int zone_slots;
    int32_t zone_off;
    int32_t zone_top;
    int32_t zone_bot;

    if (!level || !level->data || !level->zone_adds || !out_top_world || !out_bot_world)
        return 0;

    zone_slots = level_zone_slot_count(level);
    if (zone_slots <= 0 || zone_id < 0 || zone_id >= zone_slots) return 0;

    zone_off = rd32(level->zone_adds + (size_t)(uint16_t)zone_id * 4u);
    if (zone_off < 0) return 0;
    if (level->data_byte_count > 0 && (size_t)zone_off + 48u > level->data_byte_count)
        return 0;

    zone_data = level->data + (size_t)zone_off;

    if (level_filter == 1) {
        int32_t upper_gfx_off;
        int has_upper_stream = 0;

        if (!level->zone_graph_adds) return 0;

        upper_gfx_off = rd32(level->zone_graph_adds + (size_t)(uint16_t)zone_id * 8u + 4u);
        has_upper_stream = (upper_gfx_off > 0) &&
                           (level->graphics_byte_count == 0 ||
                            ((size_t)upper_gfx_off + 2u <= level->graphics_byte_count));
        if (has_upper_stream) {
            zone_top = rd32(zone_data + ZONE_OFF_UPPER_ROOF);
            zone_bot = rd32(zone_data + ZONE_OFF_UPPER_FLOOR);
        } else {
            /* Spill from an upper pass into a single-level destination should
             * still draw; fall back to lower section bounds instead of dropping
             * the spill candidate entirely. */
            zone_top = rd32(zone_data + ZONE_OFF_ROOF);
            zone_bot = rd32(zone_data + ZONE_OFF_FLOOR);
        }
    } else {
        zone_top = rd32(zone_data + ZONE_OFF_ROOF);
        zone_bot = rd32(zone_data + ZONE_OFF_FLOOR);
    }

    if (zone_top > zone_bot) {
        int32_t t = zone_top;
        zone_top = zone_bot;
        zone_bot = t;
    }

    *out_top_world = zone_top;
    *out_bot_world = zone_bot;
    return 1;
}

static int renderer_f2_zone_list_add_unique(int16_t *zones,
                                            int max_zones,
                                            uint8_t *io_count,
                                            int16_t zone_id)
{
    if (!zones || !io_count || max_zones <= 0 || zone_id < 0) return 0;

    int count = (int)(*io_count);
    if (count < 0) count = 0;
    if (count > max_zones) count = max_zones;
    for (int i = 0; i < count; i++) {
        if (zones[i] == zone_id) {
            return 0;
        }
    }
    if (count >= max_zones) {
        return 0;
    }

    zones[count] = zone_id;
    *io_count = (uint8_t)(count + 1);
    return 1;
}

static int renderer_collect_adjacent_zones_for_f2(const LevelState *level,
                                                  int16_t zone_id,
                                                  int16_t *out_zones,
                                                  int max_zones)
{
    if (!level || !out_zones || max_zones <= 0 || !level->floor_lines)
        return 0;

    int zone_slots = level_zone_slot_count(level);
    if (zone_slots <= 0 || zone_id < 0 || zone_id >= zone_slots)
        return 0;
    if (zone_slots > 256)
        zone_slots = 256;

    int out_count = 0;
    uint8_t seen[256];
    memset(seen, 0, sizeof(seen));

    {
        const uint8_t *cur_list = renderer_zone_exit_list_ptr(level, zone_id);
        if (cur_list) {
            for (int i = 0; i < 128; i++) {
                int16_t entry = rd16(cur_list + (size_t)i * 2u);
                if (entry < 0) break;
                if (entry < 0 || (int32_t)entry >= level->num_floor_lines) continue;

                const uint8_t *fl = level->floor_lines + (size_t)(uint16_t)entry * RENDERER_FLINE_SIZE;
                int16_t connect = rd16(fl + RENDERER_FLINE_CONNECT_OFF);
                int connect_zone = level_connect_to_zone_index(level, connect);
                if (connect_zone < 0 || connect_zone >= zone_slots || connect_zone == zone_id)
                    continue;
                if (connect_zone >= 256)
                    continue;
                if (seen[(uint8_t)connect_zone])
                    continue;

                seen[(uint8_t)connect_zone] = 1;
                if (out_count < max_zones) {
                    out_zones[out_count] = (int16_t)connect_zone;
                }
                out_count++;
            }
        }
    }

    for (int src_zone = 0; src_zone < zone_slots; src_zone++) {
        if (src_zone == zone_id) continue;
        if (seen[(uint8_t)src_zone]) continue;

        const uint8_t *src_list = renderer_zone_exit_list_ptr(level, (int16_t)src_zone);
        if (!src_list) continue;

        int points_to_zone = 0;
        for (int e = 0; e < 128; e++) {
            int16_t entry = rd16(src_list + (size_t)e * 2u);
            if (entry < 0) break;
            if (entry < 0 || (int32_t)entry >= level->num_floor_lines) continue;

            const uint8_t *fl = level->floor_lines + (size_t)(uint16_t)entry * RENDERER_FLINE_SIZE;
            int16_t connect = rd16(fl + RENDERER_FLINE_CONNECT_OFF);
            int connect_zone = level_connect_to_zone_index(level, connect);
            if (connect_zone == zone_id) {
                points_to_zone = 1;
                break;
            }
        }
        if (!points_to_zone)
            continue;

        seen[(uint8_t)src_zone] = 1;
        if (out_count < max_zones) {
            out_zones[out_count] = (int16_t)src_zone;
        }
        out_count++;
    }

    if (out_count > max_zones)
        out_count = max_zones;
    return out_count;
}

static RendererF2SpriteSpillEntry *renderer_f2_pick_find_or_add_sprite_entry(const LevelState *level,
                                                                              int source_type,
                                                                              int source_slot,
                                                                              int16_t source_zone)
{
    RendererF2PickSnapshot *snap = g_renderer_f2_pick_snapshot;
    if(!snap)return NULL;
    int16_t source_slot16;

    if (source_slot < -32768) source_slot = -32768;
    if (source_slot > 32767) source_slot = 32767;
    source_slot16 = (int16_t)source_slot;

    for (int i = 0; i < snap->sprite_spill_count; i++) {
        RendererF2SpriteSpillEntry *entry = &snap->sprite_spill_entries[i];
        if (entry->source_type == (uint8_t)source_type &&
            entry->source_slot == source_slot16) {
            return entry;
        }
    }

    if (snap->sprite_spill_count >= RENDERER_F2_MAX_SPRITE_LOG_ENTRIES) {
        snap->sprite_spill_overflow = 1;
        return NULL;
    }

    RendererF2SpriteSpillEntry *entry = &snap->sprite_spill_entries[snap->sprite_spill_count++];
    memset(entry, 0, sizeof(*entry));
    entry->source_type = (uint8_t)source_type;
    entry->source_slot = source_slot16;
    entry->zone_id = source_zone;
    if (level && source_zone >= 0) {
        int adj_count = renderer_collect_adjacent_zones_for_f2(level,
                                                               source_zone,
                                                               entry->adjacent_zones,
                                                               RENDERER_F2_MAX_ZONE_LIST);
        if (adj_count < 0) adj_count = 0;
        if (adj_count > RENDERER_F2_MAX_ZONE_LIST) adj_count = RENDERER_F2_MAX_ZONE_LIST;
        entry->adjacent_count = (uint8_t)adj_count;
    }
    return entry;
}

static void renderer_f2_pick_note_sprite_draw(const LevelState *level,
                                              int source_type,
                                              int source_slot,
                                              int16_t source_zone,
                                              int16_t draw_zone,
                                              int is_spill)
{
    if (!g_pick_capture_active) return;

    RendererF2SpriteSpillEntry *entry =
        renderer_f2_pick_find_or_add_sprite_entry(level, source_type, source_slot, source_zone);
    if (!entry) return;

    if (entry->draw_count < 65535u)
        entry->draw_count++;

    if (is_spill) {
        if (entry->spill_draw_count < 65535u)
            entry->spill_draw_count++;
        renderer_f2_zone_list_add_unique(entry->spill_zones,
                                         RENDERER_F2_MAX_ZONE_LIST,
                                         &entry->spill_zone_count,
                                         draw_zone);
    }
}

static void renderer_f2_pick_note_sprite_local_suppressed(const LevelState *level,
                                                          int source_type,
                                                          int source_slot,
                                                          int16_t source_zone)
{
    if (!g_pick_capture_active) return;

    RendererF2SpriteSpillEntry *entry =
        renderer_f2_pick_find_or_add_sprite_entry(level, source_type, source_slot, source_zone);
    if (!entry) return;

    if (entry->local_suppressed_count < 65535u)
        entry->local_suppressed_count++;
}

static int renderer_resolve_sprite_zone_draw_clip(const RenderSliceContext *ctx,
                                                  GameState *state,
                                                  int16_t zone_id,
                                                  int32_t section_top_world,
                                                  int32_t section_bot_world,
                                                  int ignore_sky_top_clip,
                                                  int16_t *out_left,
                                                  int16_t *out_right,
                                                  int32_t *out_top_world,
                                                  int32_t *out_bot_world,
                                                  int *out_ignore_top)
{
    if (!ctx || !state || !out_left || !out_right || !out_top_world || !out_bot_world || !out_ignore_top)
        return 0;

    LevelState *level = &state->level;
    int zone_slots = level_zone_slot_count(level);
    if (!level->data || !level->zone_adds || zone_slots <= 0 || zone_id < 0 || zone_id >= zone_slots)
        return 0;

    int16_t draw_left = ctx->left_clip;
    int16_t draw_right = ctx->right_clip;
    if (draw_left >= draw_right) return 0;

    int32_t zone_roof = section_top_world;
    int32_t zone_floor = section_bot_world;
    if (zone_roof > zone_floor) {
        int32_t t = zone_roof;
        zone_roof = zone_floor;
        zone_floor = t;
    }

    *out_left = draw_left;
    *out_right = draw_right;
    *out_top_world = zone_roof;
    *out_bot_world = zone_floor;
    *out_ignore_top = ignore_sky_top_clip ? 1 : 0;
    return 1;
}

static void renderer_get_explosion_frame_and_world_size(const GameState *state,
                                                        int explosion_index,
                                                        int *out_frame_num,
                                                        int *out_world_w,
                                                        int *out_world_h)
{
    int frame_num = 0;
    int expl_w = 100;
    int expl_h = 100;
    int scale = 100;
    int ft_count = sprite_frames_table[8].count;
    if (ft_count < 1) ft_count = 1;

    if (state && explosion_index >= 0 && explosion_index < state->num_explosions) {
        scale = (int)state->explosions[explosion_index].size_scale;
        if (scale <= 0) scale = 100;

        frame_num = (int)state->explosions[explosion_index].frame;
        if (frame_num < 0) frame_num = 0;
        if (frame_num >= ft_count) frame_num = ft_count - 1;

        if (bullet_pop_tables[2]) {
            const BulletAnimFrame *pf = &bullet_pop_tables[2][frame_num];
            if (pf->width > 0 && pf->height > 0) {
                expl_w = pf->width;
                expl_h = pf->height;
            }
        }
    }

    expl_w = (expl_w * scale) / 100;
    expl_h = (expl_h * scale) / 100;
    if (expl_w < 1) expl_w = 1;
    if (expl_h < 1) expl_h = 1;

    if (out_frame_num) *out_frame_num = frame_num;
    if (out_world_w) *out_world_w = expl_w;
    if (out_world_h) *out_world_h = expl_h;
}

static void renderer_project_zone_world_clip_y(const RendererState *r,
                                               int32_t zone_top_world,
                                               int32_t zone_bot_world,
                                               int32_t y_off,
                                               int32_t z_fp,
                                               int ignore_top_clip,
                                               int32_t *out_top_y,
                                               int32_t *out_bot_y)
{
    int32_t z = (z_fp > 0) ? z_fp : 1;
    int center_y = renderer_view_center_y();
    if (ignore_top_clip) {
        *out_top_y = INT32_MIN;
    } else {
        *out_top_y = (int)renderer_divide_i64_i32(
            (int64_t)((zone_top_world - y_off) >> WORLD_Y_FRAC_BITS) *
            r->proj_y_scale * RENDER_SCALE << ROT_Z_FRAC_BITS,z) + center_y;
    }
    *out_bot_y = (int)renderer_divide_i64_i32(
        (int64_t)((zone_bot_world - y_off) >> WORLD_Y_FRAC_BITS) *
        r->proj_y_scale * RENDER_SCALE << ROT_Z_FRAC_BITS,z) + center_y;
}

/* -----------------------------------------------------------------------
 * Draw objects in the current zone
 *
 * Translated from ObjDraw3.ChipRam.s ObjDraw (lines 38-137).
 *
 * Iterates all objects in ObjectData, finds those in the current zone,
 * sorts by depth, and draws them back-to-front.
 * ----------------------------------------------------------------------- */
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
static int g_dos_draw_objects_active;

/* ObjDraw may visit a billboard in several connected rooms. Its authored
 * dimensions and camera projection stay fixed throughout that frame; only
 * the room's clip bounds change. Keep this small cache scoped to that frame. */
typedef struct {
    int world_w, world_h;
    int screen_x, estimated_width;
#ifdef AB3D_AMIGA
    int draw_y,draw_width,draw_height;
#endif
} DosBillboardGeometry;
enum { DOS_BILLBOARD_SLOTS = 256 + NASTY_SHOT_SLOT_COUNT + PLAYER_SHOT_SLOT_COUNT };
static DosBillboardGeometry g_dos_billboard_geometry[DOS_BILLBOARD_SLOTS];
static uint8_t g_dos_billboard_geometry_valid[DOS_BILLBOARD_SLOTS];

static DosBillboardGeometry *renderer_dos_billboard_world_size(int slot, const uint8_t *obj,
                                                               int is_shot,
                                                               int *world_w, int *world_h)
{
    DosBillboardGeometry *geometry = &g_dos_billboard_geometry[slot];
    if (!(g_dos_billboard_geometry_valid[slot] & 1)) {
        renderer_resolve_billboard_world_size_for_spill(obj, is_shot,
                                                       &geometry->world_w, &geometry->world_h);
        g_dos_billboard_geometry_valid[slot] = 1;
    }
    *world_w = geometry->world_w;
    *world_h = geometry->world_h;
    return geometry;
}

static void renderer_dos_billboard_project(int slot, const ObjRotatedPoint *point,
                                           int64_t scale)
{
    if (!(g_dos_billboard_geometry_valid[slot] & 2)) {
        DosBillboardGeometry *geometry = &g_dos_billboard_geometry[slot];
        int z = ROT_Z_INT(point->z);
        if (z < 1) z = 1;
        geometry->estimated_width = renderer_project_billboard_size(geometry->world_w, scale, z) * SPRITE_SIZE_MULTIPLIER;
        if (geometry->estimated_width < 1) geometry->estimated_width = 1;
        geometry->screen_x = project_x_to_pixels(point->x_fine, point->z);
        g_dos_billboard_geometry_valid[slot] |= 2;
    }
}
#endif

/* One immutable membership index is shared by all room passes and workers.
 * Its storage also retains DOS's original stable-slot candidate optimization. */
static const GameState *g_renderer_object_index_state;

#ifdef AB3D_AMIGA
/* Portal membership depends on the integer endpoints of the displayed
 * billboard and its source room. Horizontal portal geometry is static
 * within a loaded level, including vertically moving doors and lifts. */
enum { AMIGA_BILLBOARD_CACHE_ROOMS=8 };
typedef struct {
    int32_t x0,z0,x1,z1;
    int16_t source;
    uint8_t count;
    int16_t rooms[AMIGA_BILLBOARD_CACHE_ROOMS];
} AmigaBillboardRooms;
static AmigaBillboardRooms amiga_billboard_rooms[RENDERER_OBJECT_SLOTS];
static unsigned amiga_billboard_room_hits,amiga_billboard_room_misses,amiga_billboard_room_verified;

static void renderer_amiga_reset_billboard_rooms(void)
{
    memset(amiga_billboard_rooms,0,sizeof amiga_billboard_rooms);
    amiga_billboard_room_hits=amiga_billboard_room_misses=amiga_billboard_room_verified=0;
}
#endif

static void renderer_index_billboard_rooms(GameState *state, unsigned slot,
                                           int16_t source, int32_t x, int32_t z, int width)
{
    int16_t rooms[RENDERER_MAX_ZONE_ORDER];
    int count;
#ifdef AB3D_AMIGA
    int32_t x0,z0,x1,z1;
    if(!renderer_compute_billboard_world_segment(x,z,width,(int16_t)(g_renderer.cosval/2),
        (int16_t)(-g_renderer.sinval/2),&x0,&z0,&x1,&z1))return;
    AmigaBillboardRooms *cached=&amiga_billboard_rooms[slot];
    if(cached->count && cached->source==source && cached->x0==x0 &&
       cached->z0==z0 && cached->x1==x1 && cached->z1==z1) {
        ++amiga_billboard_room_hits;
        if(amiga_verify_native_sprites) {
            count=renderer_collect_segment_zones(&state->level,source,x0,z0,x1,z1,
                                                  rooms,RENDERER_MAX_ZONE_ORDER);
            if(count!=cached->count || memcmp(rooms,cached->rooms,count*sizeof *rooms)) {
                fprintf(stderr,"Native billboard room cache mismatch\n");exit(1);
            }
            ++amiga_billboard_room_verified;
        }
        for(unsigned i=0;i<cached->count;++i)renderer_objects_add_room(&state->level,cached->rooms[i],slot);
        return;
    }
    ++amiga_billboard_room_misses;
    count=renderer_collect_segment_zones(&state->level,source,x0,z0,x1,z1,
                                          rooms,RENDERER_MAX_ZONE_ORDER);
    cached->count=0;
    if(count>0 && count<=AMIGA_BILLBOARD_CACHE_ROOMS) {
        cached->x0=x0;cached->z0=z0;cached->x1=x1;cached->z1=z1;
        cached->source=source;cached->count=(uint8_t)count;
        memcpy(cached->rooms,rooms,count*sizeof *rooms);
    }
#else
    count=renderer_collect_billboard_zones(&state->level,source,x,z,width,
        (int16_t)(g_renderer.cosval/2),(int16_t)(-g_renderer.sinval/2),rooms,RENDERER_MAX_ZONE_ORDER);
#endif
    for(int i=0;i<count;++i)renderer_objects_add_room(&state->level,rooms[i],slot);
}

static int renderer_billboard_on_screen(int64_t scale, unsigned slot, int point, int width)
{
    const ObjRotatedPoint *rotated = &g_renderer.obj_rotated[point];
#ifdef AB3D_AMIGA
    if(ROT_Z_INT(rotated->z)<1)return 0;
#endif
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    (void)width;
    renderer_dos_billboard_project((int)slot, rotated, scale);
    int pixels = g_dos_billboard_geometry[slot].estimated_width;
    int center = g_dos_billboard_geometry[slot].screen_x;
#else
    (void)slot;
    int z = ROT_Z_INT(rotated->z);
    if (z < 1) return 0;
    int pixels = renderer_project_billboard_size(width,
                          scale, z);
    int center = project_x_to_pixels(rotated->x_fine, rotated->z);
#endif
    return center + pixels - pixels / 2 > 0 && center - pixels / 2 < g_renderer.width;
}

static int16_t renderer_billboard_display_zone(const GameState *state, int point,
                                                int16_t source, int32_t x, int32_t z)
{
    const LevelState *level = &state->level;
    const uint8_t *current = level->object_points + (size_t)point * 8u;
    int32_t current_x = rd16(current), current_z = rd16(current + 4);
    if (current_x == x && current_z == z) return source;
    if (renderer_zone_contains_point(level, source, x, z)) return source;
    int16_t zones[RENDERER_MAX_ZONE_ORDER];
    int count = renderer_collect_segment_zones(level, source, current_x, current_z, x, z,
                                                zones, RENDERER_MAX_ZONE_ORDER);
    for (int i = 0; i < count; i++)
        if (renderer_zone_contains_point(level, zones[i], x, z)) return zones[i];
    return source;
}

static void renderer_prepare_object_rooms(GameState *state)
{
    LevelState *level = &state->level;
    renderer_objects_prepare(level, g_renderer.obj_rotated, ROT_Z_FROM_INT(SPRITE_NEAR_CLIP_Z));
    g_renderer_object_index_state = state;
    if (!state->cfg_billboard_sprite_rendering_enhancement) return;
    int64_t scale=renderer_sprite_scale_x_fp16_for_state(&g_renderer,state);
    uint8_t objects[256];
    unsigned count = renderer_objects_for_room(level, -1, NULL, 0, objects);
    for (unsigned i = 0; i < count; i++) {
        unsigned slot = objects[i];
        const uint8_t *obj = level->object_data + slot * OBJECT_SIZE;
        if (obj[6] == OBJ_3D_SPRITE) continue;
        int width, height; int32_t x, z;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
        renderer_dos_billboard_world_size((int)slot, obj, 0, &width, &height);
#else
        renderer_resolve_billboard_world_size_for_spill(obj, 0, &width, &height);
#endif
        if (!renderer_billboard_on_screen(scale, slot, rd16(obj), width)) continue;
        renderer_object_world_position(state, rd16(obj), &x, &z);
        int16_t display_zone = renderer_billboard_display_zone(state, rd16(obj), rd16(obj + 12), x, z);
        renderer_index_billboard_rooms(state, slot, display_zone, x, z, width);
    }
    for (unsigned pool = 0; pool < 2; pool++) {
        const uint8_t *shots = renderer_objects_shots(pool, &count);
        const uint8_t *data = pool ? level->player_shot_data : level->nasty_shot_data;
        for (unsigned i = 0; i < count; i++) {
            const uint8_t *obj = data + (unsigned)shots[i] * OBJECT_SIZE;
            if (obj[6] == OBJ_3D_SPRITE) continue;
            unsigned slot = RENDERER_OBJECT_SHOTS + shots[i] + (pool ? NASTY_SHOT_SLOT_COUNT : 0);
            int width, height; int32_t x, z;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
            int geometry_slot = RENDERER_OBJECT_SHOTS + shots[i] + (pool ? NASTY_SHOT_SLOT_COUNT : 0);
            renderer_dos_billboard_world_size(geometry_slot, obj, 1, &width, &height);
#else
            renderer_resolve_billboard_world_size_for_spill(obj, 1, &width, &height);
#endif
            if (!renderer_billboard_on_screen(scale, slot, rd16(obj), width)) continue;
            renderer_object_world_position(state, rd16(obj), &x, &z);
            int16_t display_zone = renderer_billboard_display_zone(state, rd16(obj), rd16(obj + 12), x, z);
            renderer_index_billboard_rooms(state, slot, display_zone, x, z, width);
        }
    }
    for (int i = 0; i < state->num_explosions && i < MAX_EXPLOSIONS; i++) {
        if (state->explosions[i].zone < 0 || state->explosions[i].start_delay > 0 ||
            state->explosions[i].frame >= 9) continue;
        int width;
        renderer_get_explosion_frame_and_world_size(state, i, NULL, &width, NULL);
        renderer_index_billboard_rooms(state, RENDERER_OBJECT_EXPLOSIONS + i,
                                        state->explosions[i].zone, state->explosions[i].x,
                                        state->explosions[i].z, width * EXPLOSION_SIZE_CORRECTION);
    }
}

/* level_filter: -1 = draw all (single-level zone), 0 = lower floor only, 1 = upper floor only (multi-floor). */
#ifdef AB3D_AMIGA
static bool amiga_sprite_batch_reference;
static unsigned amiga_sprite_batches_verified;

static bool renderer_amiga_batch_hidden(int x,int y,int w,int h,int clip_left,int clip_right,
                                        int32_t clip_top,int32_t clip_bot)
{
    int left=x-w/2,top=y-h/2,right=left+w,bottom=top+h;
    if(left<clip_left)left=clip_left;
    if(right>clip_right)right=clip_right;
    if(top<clip_top)top=clip_top;
    if(bottom-1>clip_bot)bottom=clip_bot+1;
    return amiga_raster_sprite_batch_rect_hidden(left,top,right,bottom);
}

#endif
static void draw_zone_objects_impl(RenderSliceContext *ctx, GameState *state, int16_t zone_id,
                                  int32_t top_of_room, int32_t bot_of_room,
                                  int level_filter,
                                  int ignore_sky_top_clip)
{
    RendererState *r = &g_renderer;
    LevelState *level = &state->level;
    if (!level->object_data || !level->object_points) return;

    int32_t y_off = r->yoff;
    const int64_t sprite_scale_x_for_estimate = renderer_sprite_scale_x_fp16_for_state(r, state);
    const int64_t explosion_sprite_scale_x_for_estimate = sprite_scale_x_for_estimate;
    const int16_t billboard_view_right_x = (int16_t)(r->cosval / 2);
    const int16_t billboard_view_right_z = (int16_t)(-r->sinval / 2);
    /* Build one depth-sorted list for objects and particles so painter order is consistent. */
    enum {
        DRAW_SRC_OBJECT = RENDERER_F2_SPRITE_SOURCE_OBJECT,
        DRAW_SRC_SHOT = RENDERER_F2_SPRITE_SOURCE_SHOT,
        DRAW_SRC_EXPLOSION = RENDERER_F2_SPRITE_SOURCE_EXPLOSION
    };
    typedef struct {
        int src;
        int idx;
        int16_t source_zone;
        int32_t z;  /* Amiga ObjDraw depthtable key: rotated Z word. */
        int16_t clip_left;
        int16_t clip_right;
        int32_t zone_top_world;
        int32_t zone_bot_world;
        uint8_t ignore_top_clip;
    } ObjEntry;
#ifdef AB3D_DOS
    _Static_assert(sizeof(ObjEntry)==32,"DOS object entry scratch layout");
#endif
    enum {
        /* Level object table is CID-terminated but physically 256 slots in level data.
         * Keep draw-list capacity aligned with all potential contributors. */
        RENDERER_OBJECT_SLOT_SCAN_CAP = 256
    };
    ObjEntry objs[RENDERER_OBJECT_SLOT_SCAN_CAP +
                  NASTY_SHOT_SLOT_COUNT +
                  PLAYER_SHOT_SLOT_COUNT +
                  MAX_EXPLOSIONS];
    const int max_draw_entries = (int)(sizeof(objs) / sizeof(objs[0]));
    int obj_count = 0;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    int batch_candidates = 0, batch_has_polygon = 0;
    unsigned batch_area = 0;
#if defined(AB3D_DOS_INDEXED)
    const unsigned sprite_batch_height=200;
#elif defined(AB3D_DOS)
    const unsigned sprite_batch_height=240;
#else
    const unsigned sprite_batch_height=(unsigned)r->height;
#endif
#endif

    int num_pts = level->num_object_points;
    if (num_pts > MAX_OBJ_POINTS) num_pts = MAX_OBJ_POINTS;

    uint64_t select_start = ctx->profile_collect_stats ? SDL_GetPerformanceCounter() : 0;
#ifdef AB3D_AMIGA
    uint64_t amiga_object_select_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
#endif
    /* Clip ownership is constant for this room/section pass. Resolve it once
     * before considering any of its objects, shots or explosions. */
    int16_t room_clip_left, room_clip_right;
    int32_t room_clip_top, room_clip_bot;
    int room_ignore_top;
    if (!renderer_resolve_sprite_zone_draw_clip(ctx, state, zone_id,
                                                top_of_room, bot_of_room,
                                                ignore_sky_top_clip,
                                                &room_clip_left, &room_clip_right,
                                                &room_clip_top, &room_clip_bot,
                                                &room_ignore_top)) return;
    const int indexed_objects = (g_renderer_object_index_state == state);
    const int exact_room_index = indexed_objects && renderer_objects_room_is_exact(level, zone_id);
    /* Object/shot layout keeps the logical upper/lower section flag at byte 63.
     * For sprites in their own zone, prefer that stable gameplay-side section state
     * over a renderer-estimated vertical overlap test; overlap remains useful for
     * adjacent spill across stair/split boundaries. */
    const int obj_off_in_top = 63;

    /* Iterate by object index; each object has point number at offset 0 (ObjDraw: move.w (a0)+,d0).
     * Use that to look up ObjRotated[pt_num] so keys and other pickups use correct position/z. */
    uint8_t room_objects[256];
    int scan_count = indexed_objects ? (int)renderer_objects_for_room(level, zone_id, NULL, 0, room_objects)
                                     : RENDERER_OBJECT_SLOT_SCAN_CAP;
    for (int scan = 0; scan < scan_count && obj_count < max_draw_entries; scan++) {
        int obj_idx = indexed_objects ? room_objects[scan] : scan;
        const uint8_t *obj = level->object_data + obj_idx * OBJECT_SIZE;
        int16_t pt_num = rd16(obj);
        if (pt_num < 0) break; /* End of object list */

        if ((unsigned)pt_num >= (unsigned)num_pts) continue; /* invalid point number */
        ObjRotatedPoint *orp = &r->obj_rotated[pt_num];
        int is_poly_object = ((uint8_t)obj[6] == (uint8_t)OBJ_3D_SPRITE);

        /* Basic spill mode is only for bitmap billboards. ObjDraw3 inserts
         * objects whose GraphicRoom matches currzone, then PolygonObj draws
         * from that owned-zone pass; it has no adjacent-zone redraw path. */
        int16_t obj_zone = rd16(obj + 12);
        int in_this_zone = level_same_draw_room(level, obj_zone, zone_id);
        int obj_on_upper = (obj[obj_off_in_top] != 0);
        if (obj_zone < 0) continue;
        if (!in_this_zone) {
            if (is_poly_object) continue;
            if (!state->cfg_billboard_sprite_rendering_enhancement) continue;
        }

        if (level_filter >= 0 && in_this_zone) {
            if ((level_filter == 1 && !obj_on_upper) ||
                (level_filter == 0 && obj_on_upper))
                continue;
        }

        /* ObjDraw's ownership and near rejects do not need billboard sizing.
         * Avoid resolving every off-zone/behind-camera object for each room. */
        int32_t near_clip_z = is_poly_object ? 0 : ROT_Z_FROM_INT(SPRITE_NEAR_CLIP_Z);
        if (orp->z <= near_clip_z) continue;
        int spill_world_w, spill_world_h;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
        DosBillboardGeometry *geometry = NULL;
        if (g_dos_draw_objects_active)
            geometry = renderer_dos_billboard_world_size(obj_idx, obj, 0, &spill_world_w, &spill_world_h);
        else
#endif
        renderer_resolve_billboard_world_size_for_spill(obj, 0, &spill_world_w, &spill_world_h);

        int16_t draw_clip_left = room_clip_left, draw_clip_right = room_clip_right;
        int32_t draw_zone_top = room_clip_top, draw_zone_bot = room_clip_bot;
        int draw_ignore_top = room_ignore_top;
        if (!in_this_zone && level_filter == 0 && obj_on_upper) {
            draw_ignore_top = 1;
        }
        if (!in_this_zone) {
            /* Clamp spill vertical clip to source zone so the sprite never
             * extends below its home floor or above its home ceiling when
             * drawn in an adjacent zone at a different height. */
            int32_t src_top = 0, src_bot = 0;
            int src_filter = obj_on_upper ? 1 : 0;
            if (renderer_resolve_zone_section_world_bounds(level, obj_zone, src_filter, &src_top, &src_bot)) {
                if (src_top > draw_zone_top) draw_zone_top = src_top;
                if (src_bot < draw_zone_bot) draw_zone_bot = src_bot;
                if (draw_zone_top >= draw_zone_bot) continue;
            }
        }
        /* BitMapObj cull: skip early when a billboard cannot affect this
         * column strip. PolygonObj clips its projected polygons directly. */
        if (!is_poly_object) {
            int sprite_w_est, scr_x_est;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
            if (geometry) {
                renderer_dos_billboard_project(obj_idx, orp, sprite_scale_x_for_estimate);
                sprite_w_est = geometry->estimated_width;
                scr_x_est = geometry->screen_x;
            } else
#endif
            {
                int z_for_size = ROT_Z_INT(orp->z);
                if (z_for_size < 1) z_for_size = 1;
                sprite_w_est = renderer_project_billboard_size(spill_world_w, sprite_scale_x_for_estimate, z_for_size) * SPRITE_SIZE_MULTIPLIER;
                if (sprite_w_est < 1) sprite_w_est = 1;
                scr_x_est = project_x_to_pixels(orp->x_fine, orp->z);
            }
            int spr_l = scr_x_est - sprite_w_est / 2;
            int spr_r = spr_l + sprite_w_est;
            if (spr_r <= (int)draw_clip_left || spr_l >= (int)draw_clip_right) continue;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
            unsigned batch_width = (unsigned)(sprite_w_est > 320 ? 320 : sprite_w_est);
            batch_candidates++;
            batch_area += batch_width * (batch_width > sprite_batch_height ? sprite_batch_height : batch_width);
#endif
        }
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
        else { batch_candidates++; batch_has_polygon = 1; }
#endif

        objs[obj_count].src = DRAW_SRC_OBJECT;
        objs[obj_count].idx = obj_idx;
        objs[obj_count].source_zone = obj_zone;
        objs[obj_count].z = ROT_Z_INT(orp->z);
        objs[obj_count].clip_left = draw_clip_left;
        objs[obj_count].clip_right = draw_clip_right;
        objs[obj_count].zone_top_world = draw_zone_top;
        objs[obj_count].zone_bot_world = draw_zone_bot;
        objs[obj_count].ignore_top_clip = (uint8_t)(draw_ignore_top ? 1 : 0);
        obj_count++;
    }

    /* Add bullets, gibs, and blast particles from both shot pools. Spill into
     * adjacent zones uses the same geometry-clipped path as level billboards. */
    uint8_t room_shots[NASTY_SHOT_SLOT_COUNT + PLAYER_SHOT_SLOT_COUNT];
    unsigned room_shot_count[2];
    if (indexed_objects)
        renderer_objects_shots_for_room(level, zone_id, NULL, 0, room_shot_count, room_shots);
    int shot_pool_slots[2] = { NASTY_SHOT_SLOT_COUNT, PLAYER_SHOT_SLOT_COUNT };
    for (int pool = 0; pool < 2 && obj_count < max_draw_entries; pool++) {
        const uint8_t *shots = (pool == 0) ? level->nasty_shot_data : level->player_shot_data;
        int slots = shot_pool_slots[pool];
        if (!shots) continue;
        const uint8_t *shot_indices = NULL;
        if (indexed_objects) {
            shot_indices = room_shots + (pool ? room_shot_count[0] : 0);
            slots = room_shot_count[pool];
        }
        for (int scan = 0; scan < slots && obj_count < max_draw_entries; scan++) {
            int slot = scan;
            if (shot_indices) slot = shot_indices[scan];
            const uint8_t *obj = shots + slot * OBJECT_SIZE;
            int16_t shot_zone = rd16(obj + 12);
            if (shot_zone < 0) continue; /* OBJ_ZONE */
            if ((int8_t)obj[16] != OBJ_NBR_BULLET) continue;
            int16_t pt_num = rd16(obj);
            if (pt_num < 0 || (unsigned)pt_num >= (unsigned)num_pts) continue;
            int in_this_zone = level_same_draw_room(level, shot_zone, zone_id);
            int shot_on_upper = (obj[obj_off_in_top] != 0);
            if (!in_this_zone) {
                if (!state->cfg_billboard_sprite_rendering_enhancement) continue;
            }
            if (level_filter >= 0 && in_this_zone) {
                if ((level_filter == 1 && !shot_on_upper) ||
                    (level_filter == 0 && shot_on_upper))
                    continue;
            }

            /* ObjDraw room/section and near rejection do not need sprite
             * dimensions. Defer sizing until a shot survives those checks. */
            ObjRotatedPoint *orp = &r->obj_rotated[pt_num];
            if (orp->z <= ROT_Z_FROM_INT(SPRITE_NEAR_CLIP_Z)) continue;
            int spill_world_w = 32, spill_world_h = 32;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
            int geometry_slot = 256 + slot + (pool ? NASTY_SHOT_SLOT_COUNT : 0);
            DosBillboardGeometry *geometry = NULL;
            if (g_dos_draw_objects_active)
                geometry = renderer_dos_billboard_world_size(geometry_slot, obj, 1, &spill_world_w, &spill_world_h);
            else
#endif
            renderer_resolve_billboard_world_size_for_spill(obj, 1, &spill_world_w, &spill_world_h);

            int16_t draw_clip_left = room_clip_left, draw_clip_right = room_clip_right;
            int32_t draw_zone_top = room_clip_top, draw_zone_bot = room_clip_bot;
            int draw_ignore_top = room_ignore_top;
            if (!in_this_zone && level_filter == 0 && shot_on_upper) {
                draw_ignore_top = 1;
            }
            if (!in_this_zone) {
                int32_t src_top = 0, src_bot = 0;
                int src_filter = shot_on_upper ? 1 : 0;
                if (renderer_resolve_zone_section_world_bounds(level, shot_zone, src_filter, &src_top, &src_bot)) {
                    if (src_top > draw_zone_top) draw_zone_top = src_top;
                    if (src_bot < draw_zone_bot) draw_zone_bot = src_bot;
                    if (draw_zone_top >= draw_zone_bot) continue;
                }
            }
            {
                int sprite_w_est, scr_x_est;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
                if (geometry) {
                    renderer_dos_billboard_project(geometry_slot, orp, sprite_scale_x_for_estimate);
                    sprite_w_est = geometry->estimated_width;
                    scr_x_est = geometry->screen_x;
                } else
#endif
                {
                    int z_for_size = ROT_Z_INT(orp->z);
                    if (z_for_size < 1) z_for_size = 1;
                    sprite_w_est = renderer_project_billboard_size(spill_world_w, sprite_scale_x_for_estimate, z_for_size) * SPRITE_SIZE_MULTIPLIER;
                    if (sprite_w_est < 1) sprite_w_est = 1;
                    scr_x_est = project_x_to_pixels(orp->x_fine, orp->z);
                }
                int spr_l = scr_x_est - sprite_w_est / 2;
                int spr_r = spr_l + sprite_w_est;
                if (spr_r <= (int)draw_clip_left || spr_l >= (int)draw_clip_right) continue;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
                unsigned batch_width = (unsigned)(sprite_w_est > 320 ? 320 : sprite_w_est);
                batch_candidates++;
                batch_area += batch_width * (batch_width > sprite_batch_height ? sprite_batch_height : batch_width);
                if ((uint8_t)obj[6] == (uint8_t)OBJ_3D_SPRITE) batch_has_polygon = 1;
#endif
            }
            objs[obj_count].src = DRAW_SRC_SHOT;
            objs[obj_count].idx = slot + ((pool == 0) ? 0 : NASTY_SHOT_SLOT_COUNT);
            objs[obj_count].source_zone = shot_zone;
            objs[obj_count].z = ROT_Z_INT(orp->z);
            objs[obj_count].clip_left = draw_clip_left;
            objs[obj_count].clip_right = draw_clip_right;
            objs[obj_count].zone_top_world = draw_zone_top;
            objs[obj_count].zone_bot_world = draw_zone_bot;
            objs[obj_count].ignore_top_clip = (uint8_t)(draw_ignore_top ? 1 : 0);
            obj_count++;
        }
    }

    /* Add explosion sprites into the same sorted list so particles and billboards interleave by depth. */
    if (state->num_explosions > 0 && obj_count < max_draw_entries &&
        r->sprite_wad[8] && r->sprite_ptr[8]) {
        int16_t sin_v = r->sinval;
        int16_t cos_v = r->cosval;
        int16_t cam_x = r->xoff;
        int16_t cam_z = r->zoff;

        for (int ei = 0; ei < state->num_explosions && obj_count < max_draw_entries; ei++) {
            int16_t expl_zone = state->explosions[ei].zone;
            int in_this_zone = level_same_draw_room(level, expl_zone, zone_id);
            int expl_on_upper = (state->explosions[ei].in_top != 0);
            int expl_h_est = 100;
            if (state->explosions[ei].start_delay > 0) continue;
            if ((int)state->explosions[ei].frame >= 9) continue;
            renderer_get_explosion_frame_and_world_size(state, ei, NULL, NULL, &expl_h_est);
            if (!in_this_zone) {
                if (!state->cfg_billboard_sprite_rendering_enhancement) continue;
                if (indexed_objects && !renderer_objects_in_room(level, zone_id,
                                                RENDERER_OBJECT_EXPLOSIONS + (unsigned)ei)) continue;
            }
            if (level_filter >= 0 && in_this_zone) {
                if ((level_filter == 1 && !expl_on_upper) ||
                    (level_filter == 0 && expl_on_upper))
                    continue;
            }

            int16_t draw_clip_left = room_clip_left, draw_clip_right = room_clip_right;
            int32_t draw_zone_top = room_clip_top, draw_zone_bot = room_clip_bot;
            int draw_ignore_top = room_ignore_top;
            if (!in_this_zone && level_filter == 0 && expl_on_upper) {
                draw_ignore_top = 1;
            }
            if (!in_this_zone) {
                int32_t src_top = 0, src_bot = 0;
                int src_filter = expl_on_upper ? 1 : 0;
                if (renderer_resolve_zone_section_world_bounds(level, expl_zone, src_filter, &src_top, &src_bot)) {
                    if (src_top > draw_zone_top) draw_zone_top = src_top;
                    if (src_bot < draw_zone_bot) draw_zone_bot = src_bot;
                    if (draw_zone_top >= draw_zone_bot) continue;
                }
            }
            int16_t dx = (int16_t)(state->explosions[ei].x - cam_x);
            int16_t dz = (int16_t)(state->explosions[ei].z - cam_z);
            int32_t vz = (int32_t)dx * sin_v + (int32_t)dz * cos_v;
            vz <<= 2;
            int32_t orp_z = vz >> (16 - ROT_Z_FRAC_BITS);
            if (orp_z <= ROT_Z_FROM_INT(SPRITE_NEAR_CLIP_Z)) continue;

            {
                int z_for_size = ROT_Z_INT(orp_z);
                if (z_for_size < 1) z_for_size = 1;
                int expl_w_est = 100;
                renderer_get_explosion_frame_and_world_size(state, ei, NULL, &expl_w_est, NULL);
                int world_w = expl_w_est * EXPLOSION_SIZE_CORRECTION;
                if (world_w < 1) world_w = 1;
                int sprite_w_est = renderer_project_billboard_size(world_w, explosion_sprite_scale_x_for_estimate, z_for_size) * SPRITE_SIZE_MULTIPLIER;
                if (sprite_w_est < 1) sprite_w_est = 1;
                int32_t vx = (int32_t)dx * cos_v - (int32_t)dz * sin_v;
                vx <<= 1;
                int32_t vx_fine = (vx >> 9) + r->xwobble;
                int scr_x_est = project_x_to_pixels(vx_fine, orp_z);
                int spr_l = scr_x_est - sprite_w_est / 2;
                int spr_r = spr_l + sprite_w_est;
                if (spr_r <= (int)draw_clip_left || spr_l >= (int)draw_clip_right) continue;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
                unsigned batch_width = (unsigned)(sprite_w_est > 320 ? 320 : sprite_w_est);
                batch_candidates++;
                batch_area += batch_width * (batch_width > sprite_batch_height ? sprite_batch_height : batch_width);
#endif
            }

            objs[obj_count].src = DRAW_SRC_EXPLOSION;
            objs[obj_count].idx = ei;
            objs[obj_count].source_zone = expl_zone;
            objs[obj_count].z = ROT_Z_INT(orp_z);
            objs[obj_count].clip_left = draw_clip_left;
            objs[obj_count].clip_right = draw_clip_right;
            objs[obj_count].zone_top_world = draw_zone_top;
            objs[obj_count].zone_bot_world = draw_zone_bot;
            objs[obj_count].ignore_top_clip = (uint8_t)(draw_ignore_top ? 1 : 0);
            obj_count++;
        }
    }

    /* Insertion sort by integer Z descending (farthest first). ObjDraw's
     * cmp/blt loop inserts equal-depth objects ahead of older entries. */
    for (int i = 1; i < obj_count; i++) {
        ObjEntry key = objs[i];
        int j = i - 1;
        while (j >= 0 && objs[j].z <= key.z) {
            objs[j + 1] = objs[j];
            j--;
        }
        objs[j + 1] = key;
    }

    /* Draw each object (back-to-front, painter's algorithm)
     * Translated from ObjDraw3.ChipRam.s BitMapObj (lines 527-626).
     *
     * For each object, the data layout (from Defs.i):
     *   Offset 0:  object type (word)
     *   Offset 2:  brightness (objVectBright, word)
     *   Offset 4:  Y position (word, in ObjectPoints offset 2)
     *   Offset 6:  world width (byte), offset 7: world height (byte)
     *   Offset 8:  vector number (objVectNumber, word)
     *   Offset 10: frame number (objVectFrameNumber, word)
     *   Offset 14: source columns (byte), offset 15: source rows (byte)
     *   Offset 26: GraphicRoom (word)
     */
    const int expl_vect = 8;
    const SpriteFrame *expl_ft = sprite_frames_table[expl_vect].frames;
    const int expl_ft_count = sprite_frames_table[expl_vect].count;
    const int64_t explosion_sprite_scale_x = sprite_scale_x_for_estimate;
    if (ctx->profile_collect_stats)
        ctx->workload_stats.ticks_object_select += SDL_GetPerformanceCounter() - select_start;
#ifdef AB3D_AMIGA
    if(amiga_object_select_start)amiga_profile_stage(AMIGA_STAGE_OBJECT_SELECT,amiga_object_select_start);
#endif
    int reverse_billboards=0;
#if defined(AB3D_DOS) && !AB3D_CW_COL_MAJOR
    DosSpriteBatch batch_scratch; /* Reuses the already reserved DOS stack. */
    DosSpriteHistory history_scratch;
    /* Reversing an opaque billboard-only painter pass is exact when the
     * first covered pixel wins. Polygon objects and picking retain their
     * original draw traversal. Small lists avoid the mask setup cost. */
    /* Preserve the original batch decision from the unfiltered candidates.
     * Early spill rejection must not turn a dense pass into a slower painter pass. */
    if(obj_count>0 && batch_candidates>=4 && r->width==320 && r->height==sprite_batch_height &&
       !g_renderer_rgb_raster_expand && !g_debug_spill_visualize && !g_pick_capture_active &&
       !renderer_active_pick_player() && !renderer_get_graphic_pick_target()) {
        /* A few large explosions can overlap as much as a dense particle
         * list. Short lists need a four-screen area estimate to repay mask
         * setup. Width is already projected by the existing visibility
         * rejection. */
        unsigned min_area=320u*sprite_batch_height*(batch_candidates>=16?1u:4u);
        reverse_billboards=!batch_has_polygon && batch_area>=min_area;
        if(reverse_billboards) {
            dos_raster_sprite_batch_begin(renderer_active_cw(),&batch_scratch);
            dos_raster_sprite_batch_history_begin(&history_scratch);
        }
    }
#elif defined(AB3D_AMIGA) && !AB3D_CW_COL_MAJOR
    RendererPixel *batch_reference=NULL;
    size_t batch_bytes=(size_t)r->width*r->height*sizeof(RendererPixel);
    if(!amiga_sprite_batch_reference && obj_count>=2 && batch_candidates>=2 &&
       !batch_has_polygon && r->width==320 && (r->height==240 || r->height==256) &&
       batch_area>=320u*sprite_batch_height/2u &&
       !g_renderer_rgb_raster_expand && !g_debug_spill_visualize && !g_pick_capture_active &&
       !renderer_active_pick_player() && !renderer_get_graphic_pick_target()) {
        reverse_billboards=1;
        if(amiga_verify_native_sprites) {
            RendererPixel *target=r->cw_buffer;
            batch_reference=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,batch_bytes);
            if(!batch_reference){fprintf(stderr,"Native sprite batch verification allocation failed\n");exit(1);}
            memcpy(batch_reference,target,batch_bytes);
            RenderSliceContext reference_ctx=*ctx;
            r->cw_buffer=batch_reference;
            amiga_sprite_batch_reference=true;
            draw_zone_objects_impl(&reference_ctx,state,zone_id,top_of_room,bot_of_room,level_filter,ignore_sky_top_clip);
            amiga_sprite_batch_reference=false;
            r->cw_buffer=target;
        }
        amiga_raster_sprite_batch_begin(renderer_active_cw(),(unsigned)r->height);
    }
#endif
    for (int step = 0; step < obj_count; step++) {
        int oi=reverse_billboards?obj_count-1-step:step;
        const ObjEntry *entry = &objs[oi];
        int entry_src = entry->src;
        int16_t draw_clip_left = entry->clip_left;
        int16_t draw_clip_right = entry->clip_right;
        if (draw_clip_left >= draw_clip_right) continue;

        if (entry_src == DRAW_SRC_EXPLOSION) {
            int ei = entry->idx;
            int16_t sin_v = r->sinval;
            int16_t cos_v = r->cosval;
            int16_t cam_x = r->xoff;
            int16_t cam_z = r->zoff;
            int frame_num = 0;
            int expl_w = 100;
            int expl_h = 100;
            renderer_get_explosion_frame_and_world_size(state, ei, &frame_num, &expl_w, &expl_h);
            if (frame_num >= expl_ft_count) frame_num = expl_ft_count - 1;
            if (frame_num < 0) continue;

            int16_t dx = (int16_t)(state->explosions[ei].x - cam_x);
            int16_t dz = (int16_t)(state->explosions[ei].z - cam_z);
            int32_t vx = (int32_t)dx * cos_v - (int32_t)dz * sin_v;
            vx <<= 1;
            int32_t vz = (int32_t)dx * sin_v + (int32_t)dz * cos_v;
            vz <<= 2;
            int32_t vx_fine = (vx >> 9) + r->xwobble;
            int32_t orp_z = vz >> (16 - ROT_Z_FRAC_BITS);
            if (orp_z <= ROT_Z_FROM_INT(SPRITE_NEAR_CLIP_Z)) continue;

            int scr_x = project_x_to_pixels(vx_fine, orp_z);
            int32_t rel_y_8 = (state->explosions[ei].y_floor - y_off) >> WORLD_Y_FRAC_BITS;
            int center_y = renderer_view_center_y();
            int scr_y = (int)renderer_divide_i64_i32((int64_t)rel_y_8 * (int64_t)r->proj_y_scale * (int64_t)RENDER_SCALE << ROT_Z_FRAC_BITS,orp_z) + center_y;
            int z_for_size = ROT_Z_INT(orp_z);
            if (z_for_size < 1) z_for_size = 1;
            int anchor_h = renderer_project_billboard_wall_y_size(r, expl_h, z_for_size) * SPRITE_SIZE_MULTIPLIER;
            int sprite_w = renderer_project_billboard_size(expl_w, explosion_sprite_scale_x, z_for_size) * SPRITE_SIZE_MULTIPLIER;
            int sprite_h = renderer_project_billboard_size(expl_h, explosion_sprite_scale_x, z_for_size) * SPRITE_SIZE_MULTIPLIER;
            sprite_w *= EXPLOSION_SIZE_CORRECTION;
            sprite_h *= EXPLOSION_SIZE_CORRECTION;
            anchor_h *= EXPLOSION_SIZE_CORRECTION;
            if (sprite_w < 1) sprite_w = 1;
            if (sprite_h < 1) sprite_h = 1;
            scr_y += (anchor_h - sprite_h) / 2;

            uint32_t ptr_off = 0;
            uint16_t down_strip = 0;
            if (expl_ft && frame_num < expl_ft_count) {
                ptr_off = expl_ft[frame_num].ptr_off;
                down_strip = expl_ft[frame_num].down_strip;
            }

            int32_t clip_top_y = 0, clip_bot_y = 0;
            renderer_project_zone_world_clip_y(r,
                                               entry->zone_top_world,
                                               entry->zone_bot_world,
                                               y_off,
                                               orp_z,
                                               (int)entry->ignore_top_clip,
                                               &clip_top_y,
                                               &clip_bot_y);
            if (clip_top_y >= clip_bot_y) continue;
            int bright = (ROT_Z_INT(orp_z) >> 7);
            const uint8_t *obj_pal = r->sprite_pal_data[expl_vect];
            size_t obj_pal_size = r->sprite_pal_size[expl_vect];
            int32_t expl_world_w = expl_w * EXPLOSION_SIZE_CORRECTION;
            const int entry_is_spill = !level_same_draw_room(level, entry->source_zone, zone_id);
            const LevelState *raster_clip_level = state->cfg_billboard_sprite_rendering_enhancement ? level : NULL;
            if (expl_world_w < 1) expl_world_w = 1;
            scr_x = renderer_sprite_param_i16(scr_x);
            scr_y = renderer_sprite_param_i16(scr_y);
            sprite_w = renderer_sprite_param_i16(sprite_w);
            sprite_h = renderer_sprite_param_i16(sprite_h);
#ifdef AB3D_AMIGA
            if(reverse_billboards && renderer_amiga_batch_hidden(scr_x,scr_y,sprite_w,sprite_h,
                    draw_clip_left,draw_clip_right,clip_top_y,clip_bot_y))continue;
#endif
            if (entry_is_spill || state->cfg_billboard_sprite_rendering_enhancement) {
                if (entry_is_spill && !exact_room_index && !renderer_spill_draw_still_valid(state,
                                                     entry->source_zone,
                                                     zone_id,
                                                     (int32_t)state->explosions[ei].x,
                                                     (int32_t)state->explosions[ei].z,
                                                     expl_world_w,
                                                     billboard_view_right_x,
                                                     billboard_view_right_z,
                                                     draw_clip_left,
                                                     draw_clip_right,
                                                     scr_x,
                                                     sprite_w)) {
                    continue;
                }
#ifdef AB3D_AMIGA
                uint64_t narrow_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
#endif
                int narrowed_spans = renderer_spill_narrow_clip_to_zone_geometry(
                    level, zone_id,
                    (int32_t)state->explosions[ei].x,
                    (int32_t)state->explosions[ei].z,
                    expl_world_w,
                    billboard_view_right_x,
                    billboard_view_right_z,
                    sprite_w, scr_x,
                    &draw_clip_left, &draw_clip_right);
#ifdef AB3D_AMIGA
                if(narrow_start)amiga_profile_stage(AMIGA_STAGE_BILLBOARD_NARROW,narrow_start);
#endif
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
                if (narrowed_spans == 1) raster_clip_level = NULL;
#else
                (void)narrowed_spans;
#endif
                if (draw_clip_left >= draw_clip_right) continue;
            }
            {
                int32_t orp_z_i16 = ROT_Z_INT(orp_z);
                if (orp_z_i16 > 32767) orp_z_i16 = 32767;
                ctx->pick_player_id = 0;
                ctx->pick_object = UINT32_MAX;

                renderer_f2_pick_note_sprite_draw(level,
                                                  DRAW_SRC_EXPLOSION,
                                                  ei,
                                                  entry->source_zone,
                                                  zone_id,
                                                  entry_is_spill);

                renderer_draw_sprite_ctx_timed(ctx,
                                               (int16_t)scr_x, (int16_t)scr_y,
                                               (int16_t)sprite_w, (int16_t)sprite_h,
                                               (int16_t)orp_z_i16,
                                               r->sprite_wad[expl_vect], r->sprite_wad_size[expl_vect],
                                               r->sprite_ptr[expl_vect], r->sprite_ptr_size[expl_vect],
                                               obj_pal, obj_pal_size,
                                               ptr_off, down_strip,
                                               32, 32,
                                               (int16_t)bright, expl_vect,
                                               draw_clip_left, draw_clip_right,
                                               entry->zone_top_world, entry->zone_bot_world,
                                               clip_top_y, clip_bot_y,
                                               entry_is_spill,
                                               raster_clip_level,
                                               zone_id,
                                               (int32_t)state->explosions[ei].x,
                                               (int32_t)state->explosions[ei].z,
                                               expl_world_w,
                                               billboard_view_right_x,
                                               billboard_view_right_z);
            }
            continue;
        }

        int obj_idx = entry->idx;
        const uint8_t *obj = NULL;
        if (entry_src == DRAW_SRC_OBJECT) {
            obj = level->object_data + obj_idx * OBJECT_SIZE;
        } else {
            if (obj_idx < NASTY_SHOT_SLOT_COUNT) {
                if (!level->nasty_shot_data) continue;
                obj = level->nasty_shot_data + obj_idx * OBJECT_SIZE;
            } else {
                if (!level->player_shot_data) continue;
                obj = level->player_shot_data + (obj_idx - NASTY_SHOT_SLOT_COUNT) * OBJECT_SIZE;
            }
        }
        ctx->pick_object = entry_src == DRAW_SRC_OBJECT ? renderer_encode_object_pick(obj_idx) : UINT32_MAX;
        /* ObjDraw3: cmp.b #$ff,6(a0); bne BitMapObj; bsr PolygonObj.
         * When obj[6]==OBJ_3D_SPRITE the object is a 3D polygon mesh drawn via
         * the PolygonObj pipeline (renderer_3dobj.c). */
        if ((uint8_t)obj[6] == (uint8_t)OBJ_3D_SPRITE) {
            ObjRotatedPoint *orp3d = &r->obj_rotated[rd16(obj)];
#ifdef AB3D_AMIGA
            uint64_t polygon_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
#endif
            draw_3d_vector_object(obj, orp3d, state,
                                  (int)draw_clip_left, (int)draw_clip_right - 1,
                                  (int)ctx->top_clip, (int)ctx->bot_clip, ctx->pick_object);
#ifdef AB3D_AMIGA
            if(polygon_start)amiga_profile_stage(AMIGA_STAGE_POLYGON,polygon_start);
#endif
            continue;
        }

        int16_t pt_num = rd16(obj);
        if ((unsigned)pt_num >= (unsigned)num_pts) continue;
        ObjRotatedPoint *orp = &r->obj_rotated[pt_num];

        /* Use actual view Z for size so sprites scale at all distances. Guard only vs div-by-zero. */
        int32_t z_for_size = ROT_Z_INT(orp->z);
        if (z_for_size < 1) z_for_size = 1;

        /* Project Y boundaries from room top/bottom (same PROJ_Y_SCALE as walls).
         * orp->z is 24.8 fixed-point; shift numerator to compensate. */
        int32_t clip_top_y = 0, clip_bot_y = 0;
        renderer_project_zone_world_clip_y(r,
                                           entry->zone_top_world,
                                           entry->zone_bot_world,
                                           y_off,
                                           orp->z,
                                           (int)entry->ignore_top_clip,
                                           &clip_top_y,
                                           &clip_bot_y);
        if (clip_top_y >= clip_bot_y) continue;

        /* Project to screen X (PROJ_X_SCALE/2 = horizontal focal length). */
        int32_t obj_vx_fine = orp->x_fine;
        int scr_x;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
        int geometry_slot = entry_src == DRAW_SRC_OBJECT ? entry->idx : 256 + entry->idx;
        DosBillboardGeometry *geometry = g_dos_draw_objects_active &&
            (g_dos_billboard_geometry_valid[geometry_slot] & 2) ? &g_dos_billboard_geometry[geometry_slot] : NULL;
        if (geometry) scr_x = geometry->screen_x;
        else
#endif
        scr_x = project_x_to_pixels(obj_vx_fine, orp->z);

        /* Get brightness + distance attenuation (uses integer Z) */
        int16_t obj_bright = rd16(obj + 2);
        int bright = (ROT_Z_INT(orp->z) >> 7) + obj_bright;
        if (bright < 0) bright = 0;

        int8_t obj_number = (int8_t)obj[16];
        int16_t vect_num, frame_num;
        int drawing_dead = 0;
        if (obj_number == OBJ_NBR_DEAD &&
            renderer_dead_object_is_runtime_corpse(obj)) {
            /* Death animation: original type in type_data[1]; death frame number in OBJ_DEADH (raw+8) */
            int8_t original_type = (int8_t)obj[19];
            if (original_type < 0 || original_type > 20) continue;
            drawing_dead = 1;
            obj_number = original_type;  /* for fallback and barrel check below */
            vect_num = -1;               /* force fallback to get vect from type */
            frame_num = rd16(obj + 8);   /* OBJ_DEADH = death animation frame */
        } else {
            vect_num = rd16(obj + 8);
            frame_num = rd16(obj + 10);
        }

        /* Resolve sprite graphic (vect_num). Fallback by obj_number when vect missing/invalid
         * or when level left vect 0 for a non-alien (so all enemies don't draw as alien). */
        int use_fallback = (vect_num < 0 || vect_num >= MAX_SPRITE_TYPES ||
                            !r->sprite_wad[vect_num] || !r->sprite_ptr[vect_num]);
        if (!use_fallback && vect_num == 0 && obj_number != OBJ_NBR_ALIEN &&
            obj_number >= OBJ_NBR_ROBOT && obj_number <= OBJ_NBR_FLAME_MARINE)
            use_fallback = 1;
        if (use_fallback) {
            vect_num = renderer_fallback_vect_for_obj_number(obj_number);
            if (!drawing_dead) frame_num = 0;
        }
        if (vect_num < 0 || vect_num >= MAX_SPRITE_TYPES) continue;

        int world_w = 32;
        int world_h = 32;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
        if (geometry) {
            world_w = geometry->world_w;
            world_h = geometry->world_h;
        } else
#endif
        renderer_resolve_billboard_world_size_for_spill(obj,
                                                        (entry_src == DRAW_SRC_SHOT) ? 1 : 0,
                                                        &world_w, &world_h);

        /* Screen size: ObjDraw3 BitMapObj uses the same byte*128/z scale for width and height. */
        int explosion_billboard = 0;
        if (vect_num == 8) {
            if (obj_number == OBJ_NBR_BARREL) {
                explosion_billboard = 1;
            } else if (entry_src == DRAW_SRC_SHOT && (int8_t)obj[30] != 0) {
                /* Popping shot using explosion sheet (e.g. RockPop/FlamePop). */
                explosion_billboard = 1;
            }
        }

        int64_t sprite_scale_x = sprite_scale_x_for_estimate;
        if (explosion_billboard) {
            sprite_scale_x = explosion_sprite_scale_x;
        }
        int anchor_h=0,sprite_w,sprite_h;
#ifdef AB3D_AMIGA
        bool projection_cached=geometry && (g_dos_billboard_geometry_valid[geometry_slot]&4);
        if(projection_cached) {
            sprite_w=geometry->draw_width;
            sprite_h=geometry->draw_height;
        } else
#endif
        {
            anchor_h=renderer_project_billboard_wall_y_size(r, world_h, z_for_size)*SPRITE_SIZE_MULTIPLIER;
            sprite_w=renderer_project_billboard_size(world_w,sprite_scale_x,z_for_size)*SPRITE_SIZE_MULTIPLIER;
            sprite_h=renderer_project_billboard_size(world_h,sprite_scale_x,z_for_size)*SPRITE_SIZE_MULTIPLIER;
            if(explosion_billboard) {
                sprite_w*=EXPLOSION_SIZE_CORRECTION;
                sprite_h*=EXPLOSION_SIZE_CORRECTION;
                anchor_h*=EXPLOSION_SIZE_CORRECTION;
            }
            if(sprite_w<1)sprite_w=1;
            if(sprite_h<1)sprite_h=1;
        }

        /* Source dimensions: columns and rows from object data offsets 14, 15. */
        int src_cols = (int)obj[14];
        int src_rows = (int)obj[15];
        if (src_cols < 1) src_cols = 32;
        if (src_rows < 1) src_rows = 32;

        /* Some enemy classes use non-32 source decode dimensions in the
         * original code path (writes to object bytes 14/15). Enforce those
         * here as a safety net so first-frame or stale-object states don't
         * decode wide sheets as 32x32 strips. */
        switch ((ObjNumber)obj_number) {
        case OBJ_NBR_WORM:
            src_cols = 45; src_rows = 50;
            break;
        case OBJ_NBR_HUGE_RED_THING:
            src_cols = 63; src_rows = 63;
            break;
        case OBJ_NBR_SMALL_RED_THING:
            src_cols = 64; src_rows = 64;
            break;
        case OBJ_NBR_EYEBALL:
            src_cols = 15; src_rows = 31;
            break;
        default:
            break;
        }

        /* BIGSCARYALIEN (vect 11) uses 128-column frames in the PTR table.
         * With the renderer's eff_cols = src_cols*2 mapping, src_cols/src_rows
         * below 64 decode only a quarter/half of the sprite. */
        if (vect_num == 11) {
            if (src_cols < 64) src_cols = 64;
            if (src_rows < 64) src_rows = 64;
        }


        /* Look up frame info from FRAMES table (Amiga: 2(a0) indexes frame; frame gives DOWN_STRIP for strip offset). */
        uint32_t ptr_off = 0;
        uint16_t down_strip = 0;
        const SpriteFrame *ft = sprite_frames_table[vect_num].frames;
        int ft_count = sprite_frames_table[vect_num].count;
        if (ft && frame_num >= 0 && frame_num < ft_count) {
            ptr_off = ft[frame_num].ptr_off;
            down_strip = ft[frame_num].down_strip;
        }

        /* ObjDraw3 projects object Y directly from obj[4] (no floor reconstruction). */
        int scr_y;
#ifdef AB3D_AMIGA
        if(projection_cached)scr_y=geometry->draw_y;
        else
#endif
        {
            int16_t obj_y=rd16(obj+4);
            int32_t rel_y=(((int32_t)obj_y)<<7)-y_off;
            int32_t rel_y_8=rel_y>>WORLD_Y_FRAC_BITS;
            int center_y=renderer_view_center_y();
            scr_y=(int)renderer_divide_i64_i32((int64_t)rel_y_8*g_renderer.proj_y_scale*RENDER_SCALE<<ROT_Z_FRAC_BITS,orp->z)+center_y;
            /* Keep the BitMapObj bottom edge anchored to the wall/floor projection. */
            scr_y+=(anchor_h-sprite_h)/2;
#ifdef AB3D_AMIGA
            if(geometry) {
                geometry->draw_width=sprite_w;geometry->draw_height=sprite_h;
                geometry->draw_y=scr_y;
                g_dos_billboard_geometry_valid[geometry_slot]|=4;
            }
#endif
        }

        const uint8_t *obj_pal = r->sprite_pal_data[vect_num];
        size_t obj_pal_size = r->sprite_pal_size[vect_num];
        {
            uint8_t pick_player_id = 0;
            if (entry_src == DRAW_SRC_OBJECT) {
                if (obj_number == OBJ_NBR_PLR1) pick_player_id = 1;
                else if (obj_number == OBJ_NBR_PLR2) pick_player_id = 2;
            }
            ctx->pick_player_id = pick_player_id;
        }

        {
            int32_t orp_z_int = ROT_Z_INT(orp->z);
            int source_type = (entry_src == DRAW_SRC_OBJECT) ? DRAW_SRC_OBJECT : DRAW_SRC_SHOT;
            int32_t billboard_world_x = 0;
            int32_t billboard_world_z = 0;
            const int entry_is_spill = !level_same_draw_room(level, entry->source_zone, zone_id);
            const LevelState *raster_clip_level = state->cfg_billboard_sprite_rendering_enhancement ? level : NULL;

            if (orp_z_int > 32767) orp_z_int = 32767;
            scr_x = renderer_sprite_param_i16(scr_x);
            scr_y = renderer_sprite_param_i16(scr_y);
            sprite_w = renderer_sprite_param_i16(sprite_w);
            sprite_h = renderer_sprite_param_i16(sprite_h);

#ifdef AB3D_AMIGA
            if(reverse_billboards && renderer_amiga_batch_hidden(scr_x,scr_y,sprite_w,sprite_h,
                    draw_clip_left,draw_clip_right,clip_top_y,clip_bot_y))continue;
#endif
            if (level->object_points && pt_num >= 0 && pt_num < num_pts) {
                renderer_object_world_position(state, pt_num,
                                                 &billboard_world_x, &billboard_world_z);
            }

            if (entry_is_spill || state->cfg_billboard_sprite_rendering_enhancement) {
                if (entry_is_spill && !exact_room_index && !renderer_spill_draw_still_valid(state,
                                                     entry->source_zone,
                                                     zone_id,
                                                     billboard_world_x,
                                                     billboard_world_z,
                                                     world_w,
                                                     billboard_view_right_x,
                                                     billboard_view_right_z,
                                                     draw_clip_left,
                                                     draw_clip_right,
                                                     scr_x,
                                                     sprite_w)) {
                    continue;
                }
#ifdef AB3D_AMIGA
                uint64_t narrow_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
#endif
                int narrowed_spans = renderer_spill_narrow_clip_to_zone_geometry(
                    level, zone_id,
                    billboard_world_x,
                    billboard_world_z,
                    world_w,
                    billboard_view_right_x,
                    billboard_view_right_z,
                    sprite_w, scr_x,
                    &draw_clip_left, &draw_clip_right);
#ifdef AB3D_AMIGA
                if(narrow_start)amiga_profile_stage(AMIGA_STAGE_BILLBOARD_NARROW,narrow_start);
#endif
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
                /* Narrowing already applied the complete mask for one span.
                 * Keep spill wall-depth clipping while avoiding a second walk. */
                if (narrowed_spans == 1) raster_clip_level = NULL;
#else
                (void)narrowed_spans;
#endif
                if (draw_clip_left >= draw_clip_right) continue;
            }

            renderer_f2_pick_note_sprite_draw(level,
                                              source_type,
                                              obj_idx,
                                              entry->source_zone,
                                              zone_id,
                                              entry_is_spill);

            renderer_draw_sprite_ctx_timed(ctx,
                                           (int16_t)scr_x, (int16_t)scr_y,
                                           (int16_t)sprite_w, (int16_t)sprite_h,
                                           (int16_t)orp_z_int,
                                           r->sprite_wad[vect_num], r->sprite_wad_size[vect_num],
                                           r->sprite_ptr[vect_num], r->sprite_ptr_size[vect_num],
                                           obj_pal, obj_pal_size,
                                           ptr_off, down_strip,
                                           src_cols, src_rows,
                                           (int16_t)bright, vect_num,
                                           draw_clip_left, draw_clip_right,
                                           entry->zone_top_world, entry->zone_bot_world,
                                           clip_top_y, clip_bot_y,
                                           entry_is_spill,
                                           raster_clip_level,
                                           zone_id,
                                           billboard_world_x,
                                           billboard_world_z,
                                           world_w,
                                           billboard_view_right_x,
                                           billboard_view_right_z);
        }
    }
#if defined(AB3D_DOS) && !AB3D_CW_COL_MAJOR
    if(reverse_billboards)dos_raster_sprite_batch_end();
#elif defined(AB3D_AMIGA) && !AB3D_CW_COL_MAJOR
    if(reverse_billboards)amiga_raster_sprite_batch_end();
    if(batch_reference) {
        if(memcmp(batch_reference,r->cw_buffer,batch_bytes)) {
            fprintf(stderr,"Native sprite batch pixel mismatch in zone %d\n",(int)zone_id);
            exit(1);
        }
        ++amiga_sprite_batches_verified;
        ab3d_aligned_free(batch_reference);
    }
#endif
}

static void draw_zone_objects_ctx(RenderSliceContext *ctx, GameState *state, int16_t zone_id,
                                  int32_t top_of_room, int32_t bot_of_room,
                                  int level_filter, int ignore_sky_top_clip)
{
    uint64_t start = ctx->profile_collect_stats ? SDL_GetPerformanceCounter() : 0;
    draw_zone_objects_impl(ctx, state, zone_id, top_of_room, bot_of_room,
                           level_filter, ignore_sky_top_clip);
    if (ctx->profile_collect_stats)
        ctx->workload_stats.ticks_objects += SDL_GetPerformanceCounter() - start;
}

/* -----------------------------------------------------------------------
 * Draw a single zone
 *
 * Translated from AB3DI.s DoThisRoom (lines 3814-3925) and polyloop.
 *
 * The zone graphics data (from LEVELGRAPHICS) is a stream of entries:
 *   - First word: zone number (consumed before polyloop)
 *   - Then type words followed by type-specific data
 *
 * Type dispatch (from polyloop, lines 3828-3852):
 *   0  = wall        -> itsawalldraw (26 bytes of data after type)
 *   1  = floor       -> itsafloordraw (variable: ypos + sides + points + extra)
 *   2  = roof        -> itsafloordraw (same format)
 *   3  = clip setter -> no data (clipping done separately via ListOfGraphRooms)
 *   4  = object      -> ObjDraw (1 word: draw mode)
 *   5  = arc         -> CurveDraw (variable)
 *   6  = light beam  -> LightDraw (variable)
 *   7  = water       -> itsafloordraw (same as floor)
 *   8  = chunky floor-> itsafloordraw
 *   9  = bumpy floor -> itsafloordraw
 *  12  = backdrop    -> putinbackdrop (no extra data)
 *  13  = see-wall    -> itsawalldraw (same 26 bytes)
 *  <0  = end of list
 *
 * Wall entry (26 bytes after type word):
 *   +0: point1 (word)       - index into Points/Rotated array
 *   +2: point2 (word)       - index into Points/Rotated array
 *   +4: strip_start (word)  - leftend texture column
 *   +6: strip_end (word)    - rightend texture column
 *   +8: texture_tile (word) - tile offset (*16)
 *  +10: totalyoff (word)    - vertical texture offset
 *  +12: texture_id (word)   - index into walltiles[] array
 *  +14: VALAND (byte)       - vertical texture AND mask
 *  +15: VALSHIFT (byte)     - vertical texture shift
 *  +16: HORAND (word)       - horizontal texture AND mask
 *  +18: topofwall (long)    - wall top height (world coords)
 *  +22: botofwall (long)    - wall bottom height (world coords)
 *  +26: wallbrightoff (word)- brightness offset
 *  Total: 28 bytes after type word
 *
 * Floor/Roof entry (variable bytes after type word):
 *   +0: ypos (word)        - floor/ceiling height (>>6 for world)
 *   +2: num_sides-1 (word) - polygon sides minus 1
 *   +4: point indices (2 bytes * (sides))
 *   +4+2*sides: 4 bytes padding + 6 bytes extra data = 10 bytes
 *  Total: 2+2+2*sides+10 bytes after type word
 *
 * Object entry (2 bytes after type word):
 *   +0: draw_mode (word) - 0=before water, 1=after water, 2=full room
 * ----------------------------------------------------------------------- */
#define MAX_DOOR_ENTRIES 256
#define MAX_LIFT_ENTRIES 256
#define LIFT_ENTRY_SIZE  20
#define DOOR_ENTRY_SIZE  22

static int zone_has_door(const uint8_t *door_data, int16_t zone_id)
{
    if (!door_data) return 0;
    for (int i = 0; i < MAX_DOOR_ENTRIES; i++) {
        int16_t d_zone = rd16(door_data);
        if (d_zone < 0) return 0;  /* End of list */
        if (d_zone == zone_id) return 1;
        door_data += 22;
    }
    return 0;  /* Safety: avoid reading past buffer if format is wrong */
}

/* Zones are "tagged" as lift zones by appearing in the lift table (first word = zone_id). */
static int zone_has_lift(const uint8_t *lift_data, int16_t zone_id)
{
    if (!lift_data) return 0;
    for (int i = 0; i < MAX_LIFT_ENTRIES; i++) {
        int16_t l_zone = rd16(lift_data);
        if (l_zone < 0) return 0;
        if (l_zone == zone_id) return 1;
        lift_data += LIFT_ENTRY_SIZE;
    }
    return 0;
}

static int16_t renderer_wall_texture_period_height(uint8_t valshift)
{
    if (valshift >= 15)
        return INT16_MAX;
    return (int16_t)(1 << valshift);
}

static int16_t renderer_scaled_dynamic_wall_texture_height(int16_t live_height,
                                                           int16_t authored_height,
                                                           uint8_t valshift)
{
    int32_t live = live_height;
    int32_t authored = authored_height;
    int32_t period = renderer_wall_texture_period_height(valshift);
    int64_t scaled;

    if (live < 1) live = 1;
    if (authored < 1) authored = live;
    if (period < 1) period = live;

    scaled = ((int64_t)live * (int64_t)period + authored / 2) / authored;
    if (scaled < 1) scaled = 1;
    if (scaled > INT16_MAX) scaled = INT16_MAX;
    return (int16_t)scaled;
}

static int renderer_dynamic_span_height(int32_t top, int32_t bot, int16_t *out_height)
{
    int32_t h = (bot - top) >> 8;
    if (out_height) *out_height = 0;
    if (!out_height || h < 1 || h > INT16_MAX)
        return 0;
    *out_height = (int16_t)h;
    return 1;
}

#ifdef AB3D_AMIGA
static const uint8_t *amiga_motion_zone_door_data,*amiga_motion_zone_lift_data;
static uint8_t amiga_motion_door_zones[256],amiga_motion_lift_zones[256];
static void renderer_amiga_prepare_motion_zones(const LevelState *level)
{
    if(amiga_motion_zone_door_data==level->door_data && amiga_motion_zone_lift_data==level->lift_data)return;
    amiga_motion_zone_door_data=level->door_data;
    amiga_motion_zone_lift_data=level->lift_data;
    memset(amiga_motion_door_zones,0,sizeof amiga_motion_door_zones);
    memset(amiga_motion_lift_zones,0,sizeof amiga_motion_lift_zones);
    if(level->door_data)for(int i=0;i<level->num_doors;++i) {
        int zone=rd16(level->door_data+i*DOOR_ENTRY_SIZE);
        if(zone>=0 && zone<256)amiga_motion_door_zones[zone]=1;
    }
    if(level->lift_data)for(int i=0;i<level->num_lifts;++i) {
        int zone=rd16(level->lift_data+i*LIFT_ENTRY_SIZE);
        if(zone>=0 && zone<256)amiga_motion_lift_zones[zone]=1;
    }
}
#endif

static int renderer_door_zone_wall_height_for_bounds(const LevelState *level,
                                                     int16_t zone_id,
                                                     int32_t wall_top,
                                                     int32_t wall_bot,
                                                     int16_t *out_motion_height)
{
    if (out_motion_height) *out_motion_height = 0;
    if (!level || !out_motion_height || !level->door_data || level->num_doors <= 0)
        return 0;

#ifdef AB3D_AMIGA
    if(amiga_motion_zone_door_data==level->door_data && zone_id>=0 && zone_id<256 && !amiga_motion_door_zones[zone_id])return 0;
#endif
    const uint8_t *door = level->door_data;
    for (int di = 0; di < level->num_doors; di++, door += 22u) {
        if (rd16(door + 0u) != zone_id)
            continue;

        int32_t top = rd32(door + 10u);
        int32_t bot = rd32(door + 14u);
        if (wall_top == top && wall_bot == bot)
            return renderer_dynamic_span_height(top, bot, out_motion_height);
    }
    return 0;
}

static int renderer_lift_zone_wall_height_for_bounds(const LevelState *level,
                                                     int16_t zone_id,
                                                     int32_t wall_top,
                                                     int32_t wall_bot,
                                                     int32_t zone_roof,
                                                     int16_t *out_motion_height)
{
    if (out_motion_height) *out_motion_height = 0;
    if (!level || !out_motion_height || !level->lift_data || level->num_lifts <= 0)
        return 0;
    if (wall_top != zone_roof)
        return 0;
#ifdef AB3D_AMIGA
    if(amiga_motion_zone_lift_data==level->lift_data && zone_id>=0 && zone_id<256 && !amiga_motion_lift_zones[zone_id])return 0;
#endif
    const uint8_t *lift = level->lift_data;
    for (int li = 0; li < level->num_lifts; li++, lift += LIFT_ENTRY_SIZE) {
        if (rd16(lift + 0u) != zone_id)
            continue;

        int32_t top = rd32(lift + 10u);
        int32_t bot = rd32(lift + 14u);
        if (wall_bot == top || wall_bot == bot)
            return renderer_dynamic_span_height(top, bot, out_motion_height);
    }
    return 0;
}

/* DoorRoutine/LiftRoutine keep wall-list identity fixed while patching
 * the live graphic record. The search result can be reused across frames;
 * phase, texture height and the moving bounds are still read live. */
#ifdef AB3D_AMIGA
enum { AMIGA_DYNAMIC_WALL_CACHE=1024 };
typedef struct {
    const uint8_t *list;
    uint32_t gfx_off;
    uint32_t entry;
    int owner;
} AmigaDynamicWallMatch;
static AmigaDynamicWallMatch amiga_door_wall_matches[AMIGA_DYNAMIC_WALL_CACHE];
static AmigaDynamicWallMatch amiga_lift_wall_matches[AMIGA_DYNAMIC_WALL_CACHE];
#endif

static int renderer_find_dynamic_wall(const uint8_t *list,const uint32_t *offsets,
    int count,const DoorWallTextureInfo *door_textures,uint32_t gfx_off,uint32_t *entry)
{
#ifdef AB3D_AMIGA
    unsigned slot=((gfx_off>>1)^(gfx_off>>12))&(AMIGA_DYNAMIC_WALL_CACHE-1);
    AmigaDynamicWallMatch *cache=door_textures?amiga_door_wall_matches:amiga_lift_wall_matches;
    AmigaDynamicWallMatch *match=&cache[slot];
    if(match->list==list && match->gfx_off==gfx_off) {
        *entry=match->entry;
        return match->owner;
    }
#endif
    int owner=-1;
    uint32_t result=0;
    for(int i=0;i<count;i++) {
        uint32_t start=offsets[i],end=offsets[i+1];
        for(uint32_t j=start;j<end;j++) {
            if((uint32_t)rd32(list+(size_t)j*10u+2)!=gfx_off)continue;
            if(door_textures && door_textures[j].height<=0)continue;
            owner=i;
            result=j;
            break;
        }
        if(owner>=0)break;
    }
#ifdef AB3D_AMIGA
    *match=(AmigaDynamicWallMatch){list,gfx_off,result,owner};
#endif
    *entry=result;
    return owner;
}

static int renderer_door_wall_texture_info_for_gfx_off(const LevelState *level,
                                                       uint32_t gfx_off, uint8_t valshift,
                                                       int32_t *out_span_fp, int32_t *out_phase_fp,
                                                       int16_t *out_fromtile)
{
    if (out_span_fp) *out_span_fp = 0;
    if (out_phase_fp) *out_phase_fp = 0;
    if (!level || !out_span_fp || !out_phase_fp || !level->graphics || !level->door_data ||
        !level->door_wall_list || !level->door_wall_list_offsets ||
        !level->door_wall_textures || level->num_doors <= 0) {
        return 0;
    }
    uint32_t j;
    int di=renderer_find_dynamic_wall(level->door_wall_list,level->door_wall_list_offsets,
        level->num_doors,level->door_wall_textures,gfx_off,&j);
    if(di<0)return 0;
    int16_t h=level->door_wall_textures[j].height;
    /* Anims.s stores an absolute world-height phase. Anchor the UVs to
     * the moving lower edge and retain the authored closed panel scale. */
    const uint8_t *wall=level->graphics+gfx_off;
    int32_t bottom=rd32(wall+24);
    int32_t top=rd32(wall+20);
    int32_t closed=rd32(level->door_data+di*DOOR_ENTRY_SIZE+14);
    int32_t full_height=(int32_t)h*256;
    int64_t period_fp=(int64_t)renderer_wall_texture_period_height(valshift)*65536;
    int64_t span=renderer_divide_i64_i32(((int64_t)bottom-top)*period_fp,full_height);
    uint32_t base=level_door_wall_texture_base(level,j);
    int64_t base_phase=(base&0x0fffu)*65536LL;
    int64_t phase=base_phase+renderer_divide_i64_i32(((int64_t)closed-bottom)*period_fp,full_height);
    if(span>INT32_MAX)span=INT32_MAX;
    *out_span_fp=span>0?(int32_t)span:0;
    *out_phase_fp=(int32_t)(phase%period_fp);
    if(out_fromtile)*out_fromtile=(int16_t)((int32_t)(int16_t)(base>>12)*16);
    return 1;
}

static int renderer_lift_wall_texture_info_for_gfx_off(const LevelState *level,
                                                       uint32_t gfx_off,
                                                       int16_t authored_tile,
                                                       int16_t authored_row,
                                                       int16_t *out_totalyoff,
                                                       int16_t *out_fromtile,
                                                       int16_t *out_wall_height_for_tex)
{
    if (out_totalyoff) *out_totalyoff=0;
    if (out_fromtile) *out_fromtile=0;
    if (out_wall_height_for_tex) *out_wall_height_for_tex=0;
    if (!level || !out_totalyoff || !out_fromtile ||
        !level->lift_wall_list || !level->lift_wall_list_offsets || !level->lift_data ||
        level->num_lifts<=0)return 0;

    /* LiftRoutine in Anims.s patches the moving edge. Retain the wall-list
     * base phase while using its authored texture height. */
    uint32_t j;
    if(renderer_find_dynamic_wall(level->lift_wall_list,level->lift_wall_list_offsets,
        level->num_lifts,NULL,gfx_off,&j)<0)return 0;
    const uint8_t *ent=level->lift_wall_list+(size_t)j*10u;
    uint32_t packed=(uint32_t)rd32(ent+6);
    int16_t tile=(int16_t)(packed>>16);
    int16_t row=(int16_t)packed;
    /* The original AMOS compiler writes tile*4096 for lifts and doors.
     * Existing HD editor exports can use a packed tile/row pair for lifts.
     * Lift movement retains the authored graphic tile, which identifies
     * the legacy byte-base encoding. A matching row also identifies the
     * legacy phase when a nonzero graphic tile has been edited. */
    int32_t legacy_tile = (int32_t)packed >> 12;
    int16_t legacy_row = (int16_t)(packed & 0x0fffu);
    if (legacy_tile == authored_tile || legacy_tile == (uint16_t)authored_tile ||
        (authored_tile && authored_tile != tile && authored_row == legacy_row)) {
        tile = (int16_t)legacy_tile;
        row = legacy_row;
    }
    /* The graphic retains the initial lift alignment throughout movement.
     * An explicit wall shift takes precedence over a stale controller,
     * while controller-only offsets remain available for unshifted words. */
    if (authored_tile) tile = authored_tile;
    if (authored_row) row = authored_row;
    *out_fromtile=(int16_t)((int32_t)tile*16);
    *out_totalyoff=row;
    if(out_wall_height_for_tex && level->lift_wall_texture_heights) {
        int16_t h=level->lift_wall_texture_heights[j];
        if(h>0)*out_wall_height_for_tex=h;
    }
    return 1;
}

static void renderer_reset_level_sky_cache_internal(void)
{
#ifdef AB3D_AMIGA
    renderer_amiga_reset_billboard_rooms();
    amiga_rotation_valid=false;
    amiga_lgr_source=amiga_lgr_level=NULL;
    memset(amiga_automap_commits,0,sizeof amiga_automap_commits);
    memset(amiga_point_reciprocal_frame,0,sizeof amiga_point_reciprocal_frame);
    renderer_amiga_scene_reset();
    ab3d_aligned_free(amiga_wall_verify);amiga_wall_verify=NULL;amiga_wall_verify_bytes=0;
    free(amiga_water_verify_pixels);amiga_water_verify_pixels=NULL;
    amiga_water_verify_capacity=amiga_water_verified=0;
    ab3d_aligned_free(amiga_water_blends);amiga_water_blends=NULL;
    ab3d_aligned_free(amiga_water_single_lookup);amiga_water_single_lookup=NULL;
    amiga_water_drawn=false;
    amiga_motion_zone_door_data=amiga_motion_zone_lift_data=NULL;
    memset(amiga_motion_door_zones,0,sizeof amiga_motion_door_zones);
    memset(amiga_motion_lift_zones,0,sizeof amiga_motion_lift_zones);
    memset(amiga_door_wall_matches,0,sizeof amiga_door_wall_matches);
    memset(amiga_lift_wall_matches,0,sizeof amiga_lift_wall_matches);
    ab3d_aligned_free(amiga_sky_rows);
    amiga_sky_rows=NULL;
    amiga_sky_rows_width=amiga_sky_rows_height=0;
    memset(amiga_sky_row_valid,0,sizeof amiga_sky_row_valid);
#endif
    free(g_level_sky_cache_polys);
    g_level_sky_cache_polys = NULL;
    g_level_sky_cache_poly_count = 0;
    g_level_sky_cache_poly_cap = 0;

    free(g_level_sky_cache_buckets);
    g_level_sky_cache_buckets = NULL;
    g_level_sky_cache_zone_slots = 0;
}

void renderer_reset_level_sky_cache(void)
{
    /* Full loads/quickloads may reuse the same allocation addresses. */
    memset(g_renderer_connected_zone_cache, 0, sizeof(g_renderer_connected_zone_cache));
    memset(g_renderer_portal_line_cache, 0, sizeof(g_renderer_portal_line_cache));
    renderer_reset_level_sky_cache_internal();
}

static int renderer_level_sky_cache_ensure_poly_cap(uint32_t want)
{
    if (want <= g_level_sky_cache_poly_cap) return 1;

    #ifdef AB3D_DOS
    uint32_t new_cap = g_level_sky_cache_poly_cap?g_level_sky_cache_poly_cap:16u;
#else
    uint32_t new_cap = (g_level_sky_cache_poly_cap > 0) ? g_level_sky_cache_poly_cap : 256u;
#endif
    while (new_cap < want) {
        if (new_cap > UINT32_MAX / 2u) {
            new_cap = want;
            break;
        }
        new_cap *= 2u;
    }

    RendererSkyCachePoly *np =
        (RendererSkyCachePoly *)realloc(g_level_sky_cache_polys, (size_t)new_cap * sizeof(RendererSkyCachePoly));
    if (!np) return 0;
    g_level_sky_cache_polys = np;
    g_level_sky_cache_poly_cap = new_cap;
    return 1;
}

static int renderer_level_sky_cache_push_poly(const int16_t *pt_indices, int sides,
                                              int32_t plane_y, int roofed)
{
    if (!pt_indices) return 0;
    if (sides < 3 || sides > 100) return 0;
    if (!renderer_level_sky_cache_ensure_poly_cap(g_level_sky_cache_poly_count + 1u)) return 0;

    RendererSkyCachePoly *dst = &g_level_sky_cache_polys[g_level_sky_cache_poly_count++];
    dst->plane_y = plane_y;
    dst->roofed = roofed != 0;
    dst->sides = (int16_t)sides;
    memcpy(dst->pt_indices, pt_indices, (size_t)sides * sizeof(int16_t));
    return 1;
}

/* Bytes of payload after the type word (for forward-scanning the zone graphics stream). */
static size_t zone_gfx_entry_data_skip(int16_t entry_type, const uint8_t *data)
{
    switch (entry_type) {
    case 0:
    case 13: return 28;
    case 3:
    case 12: return 0;
    case 4: return 2;
    case 5: return 28;
    case 6: return 4;
    case 1:
    case 2:
    case 7:
    case 8:
    case 9:
    case 10:
    case 11:
    {
        int16_t num_sides_m1 = rd16(data + 2);
        int sides = (int)num_sides_m1 + 1;
        if (sides < 0) sides = 0;
        if (sides > 100) sides = 100;
        /* Payload layout after type:
         *   ypos(2) + sides_m1(2) + point_indices(2*sides) + extra(8) */
        return (size_t)(4 + 2 * sides + 8);
    }
    default:
        return 0;
    }
}

#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
/* A polygon is visited in increasing screen Y. Once a column has a
 * coverage value from that polygon, all later rows can only be farther
 * down the screen. Skip those columns on the remaining scanlines. */
static uint16_t native_occlude_next[RENDER_INTERNAL_MAX_DIM+1];
static inline int renderer_native_uncovered_column(int x)
{
    while(native_occlude_next[x]!=x) {
        native_occlude_next[x]=native_occlude_next[native_occlude_next[x]];
        x=native_occlude_next[x];
    }
    return x;
}
#endif

static int renderer_build_viewer_split_floor_occluder(const GameState *state,
                                                      int16_t viewer_zone,
                                                      int16_t col_start,
                                                      int16_t col_end,
                                                      int16_t *out_top)
{
    const LevelState *level;
    const uint8_t *zone_data;
    const uint8_t *zgraph;
    const uint8_t *gfx_data;
    const RendererState *r = &g_renderer;
    int32_t zone_off;
    int32_t gfx_off;
    int32_t zone_floor;
    int32_t zone_roof;
    int32_t zone_water;
    int32_t y_off;
    int w;
    int h;
    int center_y;
    int active = 0;
    int16_t *left_edge = NULL;
    int16_t *right_edge = NULL;

    if (!state || !out_top) return 0;
    level = &state->level;
    if (!level->data || !level->zone_adds || !level->zone_graph_adds || !level->graphics) return 0;

    w = g_renderer.width;
    h = g_renderer.height;
    if (w <= 0 || h <= 0) return 0;

    if (col_start < 0) col_start = 0;
    if (col_end > w) col_end = (int16_t)w;
    if (col_start >= col_end) return 0;
    for (int x = col_start; x < col_end; x++) out_top[x] = (int16_t)h;

    if (viewer_zone < 0 || viewer_zone >= level_zone_slot_count(level)) return 0;
    if (level->num_zone_graph_entries > 0 && viewer_zone >= level->num_zone_graph_entries) return 0;

    zone_off = rd32(level->zone_adds + viewer_zone * 4);
    if (zone_off < 0) return 0;
    if (level->data_byte_count > 0 && ((size_t)zone_off + 48u > level->data_byte_count)) return 0;
    zone_data = level->data + zone_off;

    zone_floor = rd32(zone_data + 2);
    zone_roof = rd32(zone_data + 6);
    zone_water = rd32(zone_data + 18);
    if (!(zone_water > zone_roof && zone_water < zone_floor)) return 0;

    zgraph = level->zone_graph_adds + viewer_zone * 8;
    gfx_off = rd32(zgraph);
    if (gfx_off <= 0) return 0;
    if (level->graphics_byte_count > 0 && ((size_t)gfx_off + 2u > level->graphics_byte_count)) return 0;
    gfx_data = level->graphics + (size_t)gfx_off;

    y_off = r->yoff;
    center_y = renderer_view_center_y();

    if (!renderer_poly_edge_ensure_h(h)) return 0;
    left_edge  = g_poly_edge_left_scratch;
    right_edge = g_poly_edge_right_scratch;

    {
        const uint8_t *ptr = gfx_data + 2;
        int max_iter = AB3D_ZONE_GRAPHICS_RECORD_LIMIT;

        while (max_iter-- > 0) {
            int16_t entry_type = rd16(ptr);
            ptr += 2;
            if (entry_type < 0) break;

            if (entry_type != 1) {
                size_t skip = zone_gfx_entry_data_skip(entry_type, ptr);
                if (skip == 0) {
                    if (entry_type != 3 && entry_type != 12) break;
                } else {
                    ptr += skip;
                }
                continue;
            }

            int16_t ypos = rd16(ptr);
            (void)ypos;
            ptr += 2;
            int16_t num_sides_m1 = rd16(ptr);
            ptr += 2;
            int sides = num_sides_m1 + 1;
            int16_t pt_indices[100];
            if (sides < 0) sides = 0;
            if (sides > 100) sides = 100;
            for (int s = 0; s < sides; s++) {
                pt_indices[s] = rd16(ptr);
                ptr += 2;
            }
            ptr += 8;

            {
                int32_t draw_h_world = zone_floor;
                int32_t floor_y_dist = draw_h_world - y_off;
                int poly_top = h;
                int poly_bot = -1;
                int y_min_clamp = center_y;
                int y_max_clamp = h - 1;

                if (draw_h_world < zone_roof || draw_h_world > zone_floor) continue;
                if (floor_y_dist <= 0) continue;

#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
                raster_floor_edges_init(left_edge+y_min_clamp,right_edge+y_min_clamp,
                    y_max_clamp-y_min_clamp+1,renderer_clamp_edge_x_i16(w));
#else
                for (int row = 0; row < h; row++) {
                    left_edge[row] = renderer_clamp_edge_x_i16(w);
                    right_edge[row] = -1;
                }
#endif

                const int32_t rel_h = draw_h_world - y_off;
                const int32_t FLOOR_NEAR = ROT_Z_FROM_INT(1);
                for (int s = 0; s < sides; s++) {
                    int next = s + 1 < sides ? s + 1 : 0;
                    int i1 = pt_indices[s];
                    int i2 = pt_indices[next];
                    if (i1 < 0 || i1 >= MAX_POINTS || i2 < 0 || i2 >= MAX_POINTS) continue;

                    int32_t z1 = r->rotated[i1].z;
                    int32_t z2 = r->rotated[i2].z;
                    int32_t rx1 = r->rotated[i1].x;
                    int32_t rx2 = r->rotated[i2].x;

                    if (z1 < FLOOR_NEAR && z2 < FLOOR_NEAR) continue;

                    int32_t ez1 = z1, ez2 = z2;
                    int32_t ex1 = rx1, ex2 = rx2;
                    if (ez1 < FLOOR_NEAR) {
                        int32_t dz = ez2 - ez1;
                        if (dz != 0) {
                            int32_t t = (int32_t)((int64_t)(FLOOR_NEAR - ez1) * 65536 / dz);
                            ex1 = rx1 + (int32_t)((int64_t)(rx2 - rx1) * t / 65536);
                        } else {
                            ex1 = (rx1 + rx2) / 2;
                        }
                        ez1 = FLOOR_NEAR;
                    }
                    if (ez2 < FLOOR_NEAR) {
                        int32_t dz = ez1 - ez2;
                        if (dz != 0) {
                            int32_t t = (int32_t)((int64_t)(FLOOR_NEAR - ez2) * 65536 / dz);
                            ex2 = rx2 + (int32_t)((int64_t)(rx1 - rx2) * t / 65536);
                        } else {
                            ex2 = (rx1 + rx2) / 2;
                        }
                        ez2 = FLOOR_NEAR;
                    }

                    int sx1 = ez1 == z1 ? (int)project_level_point_x_wide(i1) : project_x_to_pixels(ex1, ez1);
                    int sx2 = ez2 == z2 ? (int)project_level_point_x_wide(i2) : project_x_to_pixels(ex2, ez2);
                    int32_t rel_h_8 = rel_h >> WORLD_Y_FRAC_BITS;
                    int sy1_raw = project_y_to_pixels_round(rel_h_8, ez1, r->proj_y_scale, center_y);
                    int sy2_raw = project_y_to_pixels_round(rel_h_8, ez2, r->proj_y_scale, center_y);

                    int sy1 = sy1_raw;
                    int sy2 = sy2_raw;
                    if (sy1 < y_min_clamp) sy1 = y_min_clamp;
                    if (sy1 > y_max_clamp) sy1 = y_max_clamp;
                    if (sy2 < y_min_clamp) sy2 = y_min_clamp;
                    if (sy2 > y_max_clamp) sy2 = y_max_clamp;

                    int dy_raw = sy2_raw - sy1_raw;
                    if (dy_raw == 0) {
                        int row = sy1;
                        if (row >= y_min_clamp && row <= y_max_clamp) {
                            int lo = sx1 < sx2 ? sx1 : sx2;
                            int hi = sx1 > sx2 ? sx1 : sx2;
                            if (lo < left_edge[row]) left_edge[row] = renderer_clamp_edge_x_i16(lo);
                            if (hi > right_edge[row]) right_edge[row] = renderer_clamp_edge_x_i16(hi);
                            if (row < poly_top) poly_top = row;
                            if (row > poly_bot) poly_bot = row;
                        }
                        continue;
                    }

                    int row_start = (sy1_raw < sy2_raw) ? sy1_raw : sy2_raw;
                    int row_end = (sy1_raw > sy2_raw) ? sy1_raw : sy2_raw;
                    if (row_start < y_min_clamp) row_start = y_min_clamp;
                    if (row_end > y_max_clamp) row_end = y_max_clamp;

#ifdef AB3D_AMIGA
                    if(row_start>row_end)continue;
                    if(renderer_amiga_floor_edge_narrow(sx1,sx2,sy1_raw,sy2_raw,dy_raw,row_start,row_end,h,
                        0,0,left_edge,right_edge,NULL,NULL)) {
                        if(row_start<poly_top)poly_top=row_start;
                        if(row_end>poly_bot)poly_bot=row_end;
                        continue;
                    }
#endif

                    int64_t x_fp = (int64_t)sx1 << 16;
#ifdef AB3D_AMIGA
                    int64_t dx_fp = renderer_divide_i64_i32(((int64_t)sx2-sx1)*65536,dy_raw);
#else
                    int64_t dx_fp = ((int64_t)(sx2 - sx1) << 16) / dy_raw;
#endif

                    if (sy1_raw < sy2_raw) {
                        x_fp += dx_fp * (row_start - sy1_raw);
                    } else {
                        x_fp = (int64_t)sx2 << 16;
#ifndef AB3D_AMIGA
                        dx_fp = ((int64_t)(sx1 - sx2) << 16) / (-dy_raw);
#endif
                        x_fp += dx_fp * (row_start - sy2_raw);
                    }

                    for (int row = row_start; row <= row_end; row++) {
                        if (row < 0 || row >= h) {
                            x_fp += dx_fp;
                            continue;
                        }
                        int left_x = renderer_fp16_x_floor_px(x_fp);
                        int right_x = renderer_fp16_x_ceil_px(x_fp);
                        if (left_x < left_edge[row]) left_edge[row] = renderer_clamp_edge_x_i16(left_x);
                        if (right_x > right_edge[row]) right_edge[row] = renderer_clamp_edge_x_i16(right_x);
                        if (row < poly_top) poly_top = row;
                        if (row > poly_bot) poly_bot = row;
                        x_fp += dx_fp;
                    }
                }

                if (poly_top < y_min_clamp) poly_top = y_min_clamp;
                if (poly_top >= h) poly_top = h - 1;
                if (poly_bot > y_max_clamp) poly_bot = y_max_clamp;
                if (poly_bot >= h) poly_bot = h - 1;
                if (poly_bot < 0) continue;

#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
                for(int x=col_start;x<=col_end;++x)native_occlude_next[x]=(uint16_t)x;
#endif
                for (int row = poly_top; row <= poly_bot; row++) {
                    int cle = left_edge[row];
                    int cre = right_edge[row];
                    if (cle >= w || cre < 0) continue;
                    if (cle < col_start) cle = col_start;
                    if (cre >= col_end) cre = col_end - 1;
                    if (cle > cre) continue;
#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
                    for(int x=renderer_native_uncovered_column(cle);x<=cre;) {
                        if(row<out_top[x])out_top[x]=(int16_t)row;
                        int next=renderer_native_uncovered_column(x+1);
                        native_occlude_next[x]=(uint16_t)next;
                        x=next;
                    }
#else
                    for (int x = cle; x <= cre; x++) {
                        if (row < out_top[x]) out_top[x] = (int16_t)row;
                    }
#endif
                    active = 1;
                }
            }
        }
    }

    return active;
}

static void zone_poly_sort_indices(int16_t *vals, int count)
{
    for (int i = 1; i < count; i++) {
        int16_t key = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] > key) {
            vals[j + 1] = vals[j];
            j--;
        }
        vals[j + 1] = key;
    }
}

static int zone_poly_contains_vertex(const int16_t *vals, int count, int16_t v)
{
    for (int i = 0; i < count; i++) {
        if (vals[i] == v) return 1;
    }
    return 0;
}

/* Canonicalize polygon vertex ids for matching:
 * - remove consecutive duplicate ids
 * - remove closing duplicate (last == first)
 * - unique + sort (winding/start independent) */
static int zone_poly_canonicalize_vertices(const int16_t *in, int in_count, int16_t *out_vals)
{
    if (!in || !out_vals) return 0;
    if (in_count <= 0) return 0;
    if (in_count > 100) in_count = 100;

    int tmp_n = 0;
    for (int i = 0; i < in_count; i++) {
        int16_t v = in[i];
        if (tmp_n > 0 && v == out_vals[tmp_n - 1]) continue;
        out_vals[tmp_n++] = v;
    }
    if (tmp_n >= 2 && out_vals[0] == out_vals[tmp_n - 1]) tmp_n--;

    int uniq_n = 0;
    for (int i = 0; i < tmp_n; i++) {
        int16_t v = out_vals[i];
        if (!zone_poly_contains_vertex(out_vals, uniq_n, v)) {
            out_vals[uniq_n++] = v;
        }
    }
    if (uniq_n < 3) return 0;

    zone_poly_sort_indices(out_vals, uniq_n);
    return uniq_n;
}

/* Roof/floor polygons can be authored with:
 * - different winding/start vertex
 * - redundant points in one stream and not the other
 * Treat exact set and strict subset/superset as a match to avoid false hole detection. */
static int zone_poly_roof_floor_match(const int16_t *a, int a_count,
                                      const int16_t *b, int b_count)
{
    int16_t ca[100];
    int16_t cb[100];
    int na = zone_poly_canonicalize_vertices(a, a_count, ca);
    int nb = zone_poly_canonicalize_vertices(b, b_count, cb);
    if (na <= 0 || nb <= 0) return 0;

    if (na == nb) {
        int same = 1;
        for (int i = 0; i < na; i++) {
            if (ca[i] != cb[i]) { same = 0; break; }
        }
        if (same) return 1;
    }

    int a_in_b = 1;
    for (int i = 0; i < na; i++) {
        if (!zone_poly_contains_vertex(cb, nb, ca[i])) { a_in_b = 0; break; }
    }
    if (a_in_b) return 1;

    int b_in_a = 1;
    for (int i = 0; i < nb; i++) {
        if (!zone_poly_contains_vertex(ca, na, cb[i])) { b_in_a = 0; break; }
    }
    return b_in_a;
}

/* Returns 1 if this stream has a type-2 roof polygon matching floor footprint. */
static int zone_stream_has_matching_roof_polygon(const uint8_t *gfx_data,
                                                 const int16_t *floor_pts, int floor_sides)
{
    if (!gfx_data || !floor_pts) return 0;
    if (floor_sides <= 0 || floor_sides > 100) return 0;

    const uint8_t *scan = gfx_data + 2; /* skip gfx zone id word */
    int scan_iter = AB3D_ZONE_GRAPHICS_RECORD_LIMIT;
    while (scan_iter-- > 0) {
        int16_t t = rd16(scan);
        scan += 2;
        if (t < 0) break;

        if (t == 2) {
            int poly_sides = (int)rd16(scan + 2) + 1;
            if (poly_sides < 0) poly_sides = 0;
            if (poly_sides > 100) poly_sides = 100;
            if (poly_sides >= 3) {
                int16_t roof_pts[100];
                const uint8_t *pp = scan + 4;
                for (int i = 0; i < poly_sides; i++) {
                    roof_pts[i] = rd16(pp);
                    pp += 2;
                }
                if (zone_poly_roof_floor_match(floor_pts, floor_sides, roof_pts, poly_sides)) {
                    return 1;
                }
            }
        }

        {
            size_t skip = zone_gfx_entry_data_skip(t, scan);
            if (skip == 0) {
                if (t != 3 && t != 12) break;
                continue;
            }
            scan += skip;
        }
    }
    return 0;
}

/* Returns 1 if this stream has at least one authored type-2 roof polygon. */
static AB3D_ATTR_UNUSED int zone_stream_has_explicit_roof_polygon(const uint8_t *gfx_data)
{
    if (!gfx_data) return 0;

    const uint8_t *scan = gfx_data + 2; /* skip gfx zone id word */
    int scan_iter = AB3D_ZONE_GRAPHICS_RECORD_LIMIT;
    while (scan_iter-- > 0) {
        int16_t t = rd16(scan);
        scan += 2;
        if (t < 0) break;
        if (t == 2) return 1;

        {
            size_t skip = zone_gfx_entry_data_skip(t, scan);
            if (skip == 0) {
                if (t != 3 && t != 12) break;
                continue;
            }
            scan += skip;
        }
    }
    return 0;
}

#define ZONE_STREAM_ENTRY_TYPE_CACHE_SIZE 256u

typedef struct {
    const uint8_t *gfx_data;
    int16_t want_type;
    uint16_t sig0;
    uint16_t sig1;
    uint8_t valid;
    uint8_t result;
} ZoneStreamEntryTypeCacheEntry;

/* Per-thread cache: this lookup runs in hot zone loops (including worker threads). */
static AB3D_THREAD_LOCAL ZoneStreamEntryTypeCacheEntry
    g_zone_stream_entry_type_cache[ZONE_STREAM_ENTRY_TYPE_CACHE_SIZE];

static inline unsigned zone_stream_entry_type_cache_slot(const uint8_t *gfx_data, int16_t want_type)
{
    uintptr_t k = (uintptr_t)gfx_data;
    k ^= (uintptr_t)((uint32_t)(uint16_t)want_type * 0x9E3779B1u);
    k ^= (k >> 11);
    return (unsigned)(k & (ZONE_STREAM_ENTRY_TYPE_CACHE_SIZE - 1u));
}

static int zone_stream_has_entry_type(const uint8_t *gfx_data, int16_t want_type)
{
    unsigned slot;
    uint16_t sig0;
    uint16_t sig1;

    if (!gfx_data) return 0;

    /* Small signature guards against stale cache hits if allocator reuses an address. */
    sig0 = (uint16_t)rd16(gfx_data + 0);
    sig1 = (uint16_t)rd16(gfx_data + 2);
    slot = zone_stream_entry_type_cache_slot(gfx_data, want_type);
    {
        ZoneStreamEntryTypeCacheEntry *ce = &g_zone_stream_entry_type_cache[slot];
        if (ce->valid && ce->gfx_data == gfx_data &&
            ce->want_type == want_type && ce->sig0 == sig0 && ce->sig1 == sig1) {
            return ce->result ? 1 : 0;
        }
    }

    const uint8_t *scan = gfx_data + 2;
    int scan_iter = AB3D_ZONE_GRAPHICS_RECORD_LIMIT;
    int found = 0;
    while (scan_iter-- > 0) {
        int16_t t = rd16(scan);
        scan += 2;
        if (t < 0) break;
        if (t == want_type) {
            found = 1;
            break;
        }

        {
            size_t skip = zone_gfx_entry_data_skip(t, scan);
            if (skip == 0) {
                if (t != 3 && t != 12) break;
                continue;
            }
            scan += skip;
        }
    }

    {
        ZoneStreamEntryTypeCacheEntry *ce = &g_zone_stream_entry_type_cache[slot];
        ce->gfx_data = gfx_data;
        ce->want_type = want_type;
        ce->sig0 = sig0;
        ce->sig1 = sig1;
        ce->valid = 1;
        ce->result = (uint8_t)(found ? 1 : 0);
    }

    return found;
}

/* Rasterize a floor-outline polygon at zone_roof height as a backdrop ceiling.
 * pt_indices/sides come directly from the type-1 (floor) polygon already read. */
static void renderer_tessellate_sky_ceiling_ctx(RenderSliceContext *ctx,
                                                const int16_t *pt_indices, int sides,
                                                int32_t zone_roof, int32_t y_off)
{
    RendererState *r = &g_renderer;
    int h = r->height;
    int center = renderer_view_center_y();

    int32_t rel_h = zone_roof - y_off;
    if (rel_h >= 0) return; /* ceiling must be above camera eye */

    if (!renderer_poly_edge_ensure_h(h)) return;
    int16_t *left_edge  = g_poly_edge_left_scratch;
    int16_t *right_edge = g_poly_edge_right_scratch;

#if !defined(AB3D_DOS) && !defined(AB3D_AMIGA)
    for (int i = 0; i < h; i++) {
        left_edge[i]  = renderer_clamp_edge_x_i16(r->width);
        right_edge[i] = -1;
    }
#endif
    int poly_top = h;
    int poly_bot = -1;

    /* Ceiling: rows 0 .. center-1, further clamped to ctx clip band */
    int y_min = ctx->top_clip;
    int y_max = center - 1;
    if (y_max > ctx->bot_clip) y_max = ctx->bot_clip;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    if (y_min < 0) y_min = 0;
    if (y_max >= h) y_max = h - 1;
    if (y_min > y_max) return;
    raster_floor_edges_init(left_edge + y_min, right_edge + y_min,
                                 y_max - y_min + 1, renderer_clamp_edge_x_i16(r->width));
#endif

    const int32_t NEAR = ROT_Z_FROM_INT(1);
    int32_t rel_h_8 = rel_h >> WORLD_Y_FRAC_BITS;

    for (int s = 0; s < sides; s++) {
        int next = s + 1 < sides ? s + 1 : 0;
        int i1 = pt_indices[s];
        int i2 = pt_indices[next];
        if (i1 < 0 || i1 >= MAX_POINTS || i2 < 0 || i2 >= MAX_POINTS) continue;

        int32_t z1 = r->rotated[i1].z, z2 = r->rotated[i2].z;
        int32_t x1 = r->rotated[i1].x, x2 = r->rotated[i2].x;

        if (z1 < NEAR && z2 < NEAR) continue;

        int32_t ez1 = z1, ez2 = z2, ex1 = x1, ex2 = x2;
        if (ez1 < NEAR) {
            int32_t dz = ez2 - ez1;
            ex1 = dz ? (x1 + (int32_t)renderer_divide_i64_i32((int64_t)(x2-x1) * (NEAR-ez1), dz)) : (x1+x2)/2;
            ez1 = NEAR;
        }
        if (ez2 < NEAR) {
            int32_t dz = ez1 - ez2;
            ex2 = dz ? (x2 + (int32_t)renderer_divide_i64_i32((int64_t)(x1-x2) * (NEAR-ez2), dz)) : (x1+x2)/2;
            ez2 = NEAR;
        }

        int sx1 = ez1 == z1 ? (int)project_level_point_x_wide(i1) : project_x_to_pixels(ex1, ez1);
        int sx2 = ez2 == z2 ? (int)project_level_point_x_wide(i2) : project_x_to_pixels(ex2, ez2);
        int sy1_raw = project_y_to_pixels_round(rel_h_8, ez1, r->proj_y_scale, center);
        int sy2_raw = project_y_to_pixels_round(rel_h_8, ez2, r->proj_y_scale, center);

        int dy_raw = sy2_raw - sy1_raw;
        if (dy_raw == 0) {
            int row = sy1_raw;
            if (row < y_min || row > y_max) continue;
            int lo = sx1 < sx2 ? sx1 : sx2;
            int hi = sx1 > sx2 ? sx1 : sx2;
            if (lo < left_edge[row])  left_edge[row]  = renderer_clamp_edge_x_i16(lo);
            if (hi > right_edge[row]) right_edge[row] = renderer_clamp_edge_x_i16(hi);
            if (row < poly_top) poly_top = row;
            if (row > poly_bot) poly_bot = row;
            continue;
        }

        int row_start = sy1_raw < sy2_raw ? sy1_raw : sy2_raw;
        int row_end   = sy1_raw > sy2_raw ? sy1_raw : sy2_raw;
        if (row_start < y_min) row_start = y_min;
        if (row_end   > y_max) row_end   = y_max;
        if (row_start > row_end) continue;

#ifdef AB3D_AMIGA
        if(renderer_amiga_floor_edge_narrow(sx1,sx2,sy1_raw,sy2_raw,dy_raw,row_start,row_end,h,
                                            0,0,left_edge,right_edge,NULL,NULL)) {
            if(row_start<poly_top)poly_top=row_start;
            if(row_end>poly_bot)poly_bot=row_end;
            continue;
        }
#endif
        int64_t x_fp = (int64_t)sx1 << 16;
        int64_t dx_fp = renderer_divide_i64_i32((int64_t)(sx2 - sx1) * 65536, dy_raw);
        if (sy1_raw < sy2_raw) {
            x_fp += dx_fp * (row_start - sy1_raw);
        } else {
            x_fp = (int64_t)sx2 << 16;
            x_fp += dx_fp * (row_start - sy2_raw);
        }

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
        int64_t last_x_fp = x_fp + dx_fp * (row_end - row_start);
        if (x_fp >= INT32_MIN && x_fp <= INT32_MAX &&
            last_x_fp >= INT32_MIN && last_x_fp <= INT32_MAX &&
            dx_fp >= INT32_MIN && dx_fp <= INT32_MAX) {
            raster_floor_edge(left_edge + row_start, right_edge + row_start, NULL, NULL,
                                   row_end - row_start + 1, (uint32_t)x_fp, (uint32_t)dx_fp, 0, 0);
            if (row_start < poly_top) poly_top = row_start;
            if (row_end > poly_bot) poly_bot = row_end;
            continue;
        }
#endif
        for (int row = row_start; row <= row_end; row++) {
            if (row < 0 || row >= h) { x_fp += dx_fp; continue; }
            int lx = renderer_fp16_x_floor_px(x_fp);
            int rx = renderer_fp16_x_ceil_px(x_fp);
            if (lx < left_edge[row])  left_edge[row]  = renderer_clamp_edge_x_i16(lx);
            if (rx > right_edge[row]) right_edge[row] = renderer_clamp_edge_x_i16(rx);
            if (row < poly_top) poly_top = row;
            if (row > poly_bot) poly_bot = row;
            x_fp += dx_fp;
        }
    }

    if (poly_top < y_min) poly_top = y_min;
    if (poly_bot > y_max) poly_bot = y_max;

    for (int row = poly_top; row <= poly_bot; row++) {
        if (row < 0 || row >= h) continue;
        int16_t le = left_edge[row];
        int16_t re = right_edge[row];
        if (le >= r->width || re < 0) continue;
        {
            int16_t cle = le < (int16_t)ctx->left_clip ? (int16_t)ctx->left_clip : le;
            int16_t cre = re >= (int16_t)ctx->right_clip ? (int16_t)(ctx->right_clip-1) : re;
            if (cle > cre) continue;
        }
        renderer_draw_sky_ceiling_span_ctx(ctx, (int16_t)row, le, re);
    }

}

static void renderer_build_zone_stream_backdrop_sky_cache(int use_upper,
                                                          const uint8_t *lower_stream_gfx_data,
                                                          const uint8_t *upper_stream_gfx_data,
                                                          int32_t plane_y,
                                                          RendererSkyBuildDebug *dbg)
{
    const uint8_t *floor_stream_gfx_data = use_upper ? upper_stream_gfx_data : lower_stream_gfx_data;
    if (!floor_stream_gfx_data) return;
    const uint8_t *roof_stream_primary = floor_stream_gfx_data;
    const uint8_t *roof_stream_secondary = use_upper ? NULL : upper_stream_gfx_data;

    const uint8_t *scan = floor_stream_gfx_data + 2; /* skip gfx zone id word */
    int scan_iter = AB3D_ZONE_GRAPHICS_RECORD_LIMIT;
    while (scan_iter-- > 0) {
        int16_t t = rd16(scan);
        scan += 2;
        if (t < 0) break;

        if (t == 1) { /* floor */
            int16_t num_sides_m1 = rd16(scan + 2);
            int sides = (int)num_sides_m1 + 1;
            if (sides < 0) sides = 0;
            if (sides > 100) sides = 100;
            if (sides >= 3) {
                int16_t pt_indices[100];
                const uint8_t *pp = scan + 4;
                for (int i = 0; i < sides; i++) {
                    pt_indices[i] = rd16(pp);
                    pp += 2;
                }
                if (dbg) dbg->floor_polys_seen++;

                int has_matching_roof =
                    zone_stream_has_matching_roof_polygon(roof_stream_primary, pt_indices, sides);
                if (!has_matching_roof && roof_stream_secondary) {
                    has_matching_roof =
                        zone_stream_has_matching_roof_polygon(roof_stream_secondary, pt_indices, sides);
                }
                if (has_matching_roof) {
                    if (dbg) dbg->floor_polys_with_matching_roof++;
                }
                /* A real roof occludes the background at its own height, but
                 * need not reach the surrounding outdoor sky plane. Keep its
                 * footprint until the connected sky heights are resolved. */
                if (renderer_level_sky_cache_push_poly(pt_indices, sides, plane_y, has_matching_roof)) {
                    if (!has_matching_roof) {
                        if (dbg) {
                            dbg->floor_polys_sky_added++;
                            dbg->sky_added_missing_matching_roof++;
                        }
                    }
                } else if (dbg) {
                    dbg->sky_push_failed++;
                }
            }
        }

        {
            size_t skip = zone_gfx_entry_data_skip(t, scan);
            if (skip == 0) {
                if (t != 3 && t != 12) break;
                continue;
            }
            scan += skip;
        }
    }
}

/* Find the nearest connected exterior sky surface above this real roof.
 * Only unroofed floor footprints are sources; generated extensions must not
 * spread their heights to unrelated rooms. Portal connectivity and plane
 * heights both come from the loaded level. */
static int renderer_connected_sky_plane(const LevelState *level, int start,
                                         int use_upper, int32_t roof, int32_t *out_plane)
{
    int slots = level_zone_slot_count(level);
    if (slots > RENDERER_MAX_ZONE_ORDER || !level->floor_lines) return 0;
    uint8_t visited[RENDERER_MAX_ZONE_ORDER] = {0};
    int16_t queue[RENDERER_MAX_ZONE_ORDER];
    int head = 0, tail = 1;
    queue[0] = (int16_t)start;
    visited[start] = 1;
    while (head < tail) {
        int end = tail;
        int32_t plane = INT32_MAX;
        while (head < end) {
            int zone = queue[head++];
            RendererSkyCacheBucket bucket = g_level_sky_cache_buckets[zone * 2 + use_upper];
            for (uint32_t i = bucket.start; i < bucket.start + bucket.count; i++) {
                const RendererSkyCachePoly *poly = &g_level_sky_cache_polys[i];
                if (!poly->roofed && poly->plane_y < roof && poly->plane_y < plane)
                    plane = poly->plane_y;
            }
            const uint8_t *room = level_get_zone_data_ptr(level, (int16_t)zone);
            if (!room) continue;
            int exit_off = rd16(room + ZONE_OFF_EXIT_LIST);
            if (exit_off == 0) continue;
            const uint8_t *exits = room + exit_off;
            for (int i = 0; i < level->num_floor_lines; i++) {
                if (level->data_byte_count && (size_t)(exits - level->data) + 2 > level->data_byte_count) break;
                int line = rd16(exits); exits += 2;
                if (line < 0) break;
                if (line >= level->num_floor_lines) continue;
                int next = level_connect_to_zone_index(level, rd16(level->floor_lines + line * 16 + 8));
                if (next < 0 || next >= slots || visited[next]) continue;
                const uint8_t *next_room = level_get_zone_data_ptr(level, (int16_t)next);
                if (!next_room || (rd16(next_room + ZONE_OFF_BACK) == 0 &&
                    g_level_sky_cache_buckets[next * 2 + use_upper].count == 0)) continue;
                visited[next] = 1;
                queue[tail++] = (int16_t)next;
            }
        }
        if (plane != INT32_MAX) { *out_plane = plane; return 1; }
    }
    return 0;
}

void renderer_build_level_sky_cache(const LevelState *level)
{
    renderer_reset_level_sky_cache();
    if (!level || !level->data || !level->graphics || !level->zone_adds || !level->zone_graph_adds) return;

    int zone_slots = level_zone_slot_count(level);
    if (zone_slots <= 0) return;

    g_level_sky_cache_buckets = (RendererSkyCacheBucket *)calloc((size_t)zone_slots * 2u,
                                                                  sizeof(RendererSkyCacheBucket));
    if (!g_level_sky_cache_buckets) return;
    g_level_sky_cache_zone_slots = zone_slots;

    int zone_limit = zone_slots;
    if (level->num_zone_graph_entries > 0 && level->num_zone_graph_entries < zone_limit)
        zone_limit = level->num_zone_graph_entries;
    /* Do not clamp by num_zones: some real levels use extra zone_adds slots
     * (num_zone_slots > num_zones), and those slots can be valid runtime zones. */

    for (int zone_id = 0; zone_id < zone_limit; zone_id++) {
        int32_t zone_off = rd32(level->zone_adds + (size_t)zone_id * 4u);
        if (zone_off < 0) continue;
        if (level->data_byte_count > 0 && (size_t)zone_off + 20u > level->data_byte_count) continue;
        const uint8_t *zone_data = level->data + zone_off;

        const uint8_t *zgraph = level->zone_graph_adds + (size_t)zone_id * 8u;
        int32_t lower_gfx_off = rd32(zgraph);
        int32_t upper_gfx_off = rd32(zgraph + 4);
        const uint8_t *lower_gfx_data = NULL;
        const uint8_t *upper_gfx_data = NULL;
        int zone_backdrop_flag = (rd16(zone_data + ZONE_OFF_BACK) != 0);

        if (lower_gfx_off > 0 &&
            (level->graphics_byte_count == 0 || ((size_t)lower_gfx_off + 2u) <= level->graphics_byte_count)) {
            lower_gfx_data = level->graphics + lower_gfx_off;
        }
        if (upper_gfx_off > 0 &&
            (level->graphics_byte_count == 0 || ((size_t)upper_gfx_off + 2u) <= level->graphics_byte_count)) {
            upper_gfx_data = level->graphics + upper_gfx_off;
        }

        for (int use_upper = 0; use_upper <= 1; use_upper++) {
            int bucket_idx = zone_id * 2 + use_upper;
            uint32_t start = g_level_sky_cache_poly_count;
            g_level_sky_cache_buckets[bucket_idx].start = start;
            g_level_sky_cache_buckets[bucket_idx].count = 0;

            const uint8_t *gfx_data = use_upper ? upper_gfx_data : lower_gfx_data;
            if (!gfx_data) continue;

            int stream_has_backdrop_marker = 0;
            {
                const uint8_t *scan = gfx_data + 2;
                int scan_iter = AB3D_ZONE_GRAPHICS_RECORD_LIMIT;
                while (scan_iter-- > 0) {
                    int16_t t = rd16(scan);
                    scan += 2;
                    if (t < 0) break;
                    if (t == 12) stream_has_backdrop_marker = 1;

                    {
                        size_t skip = zone_gfx_entry_data_skip(t, scan);
                        if (skip == 0) {
                            if (t != 3 && t != 12) break;
                            continue;
                        }
                        scan += skip;
                    }
                }
            }

            int synth_enabled =
                (zone_backdrop_flag || stream_has_backdrop_marker) ? 1 : 0;
            RendererSkyBuildDebug dbg = {0};

            if (synth_enabled) {
                renderer_build_zone_stream_backdrop_sky_cache(use_upper,
                                                              lower_gfx_data,
                                                              upper_gfx_data,
                                                              rd32(zone_data + (use_upper ? ZONE_OFF_UPPER_ROOF : ZONE_OFF_ROOF)),
                                                              &dbg);
            }
            uint32_t added = g_level_sky_cache_poly_count - start;
            g_level_sky_cache_buckets[bucket_idx].count = added;

        }
    }

    /* Fill missing background footprints above roofed outdoor rooms. The
     * real roofs remain in their graphics streams and draw over this sky. */
    for (int zone = 0; zone < zone_limit; zone++) for (int upper = 0; upper < 2; upper++) {
        RendererSkyCacheBucket bucket = g_level_sky_cache_buckets[zone * 2 + upper];
        int32_t plane = INT32_MAX;
        int resolved = 0;
        for (uint32_t i = bucket.start; i < bucket.start + bucket.count; i++) {
            RendererSkyCachePoly *poly = &g_level_sky_cache_polys[i];
            if (!poly->roofed) continue;
            if (!resolved) {
                renderer_connected_sky_plane(level, zone, upper, poly->plane_y, &plane);
                resolved = 1;
            }
            poly->plane_y = plane;
        }
    }
    uint32_t kept = 0;
    for (int zone = 0; zone < zone_limit; zone++) for (int upper = 0; upper < 2; upper++) {
        RendererSkyCacheBucket *bucket = &g_level_sky_cache_buckets[zone * 2 + upper];
        uint32_t start = bucket->start, end = start + bucket->count;
        bucket->start = kept;
        for (uint32_t i = start; i < end; i++) {
            if (g_level_sky_cache_polys[i].plane_y != INT32_MAX)
                g_level_sky_cache_polys[kept++] = g_level_sky_cache_polys[i];
        }
        bucket->count = kept - bucket->start;
    }
    g_level_sky_cache_poly_count = kept;
    if (g_level_sky_cache_poly_count > 0) {
        printf("[RENDERER] Sky cache: %u synthesized polygons\n",
               (unsigned)g_level_sky_cache_poly_count);
    }
}

static void renderer_draw_zone_backdrop_sky_ctx(RenderSliceContext *ctx,
                                                int16_t zone_id, int use_upper,
                                                int32_t zone_roof, int32_t y_off)
{
    if (!ctx || !g_level_sky_cache_buckets || !g_level_sky_cache_polys) return;
    if (zone_id < 0 || zone_id >= g_level_sky_cache_zone_slots) return;

    int bucket_idx = zone_id * 2 + (use_upper ? 1 : 0);
    RendererSkyCacheBucket b = g_level_sky_cache_buckets[bucket_idx];
    uint32_t end = b.start + b.count;
    if (end > g_level_sky_cache_poly_count) end = g_level_sky_cache_poly_count;

    for (uint32_t i = b.start; i < end; i++) {
        const RendererSkyCachePoly *poly = &g_level_sky_cache_polys[i];
        int32_t plane_y = poly->roofed ? poly->plane_y : zone_roof;
        renderer_tessellate_sky_ceiling_ctx(ctx, poly->pt_indices, poly->sides, plane_y, y_off);
    }
}

static void renderer_draw_zone_backdrop_section_ctx(RenderSliceContext *ctx,
                                                    GameState *state,
                                                    int16_t zone_id,
                                                    int use_upper)
{
    if (!ctx || !state) return;

    RendererState *r = &g_renderer;
    LevelState *level = &state->level;
    if (!level->data || !level->zone_adds || !level->zone_graph_adds) return;
    {
        int zone_slots = level_zone_slot_count(level);
        if (zone_id < 0 || zone_id >= zone_slots) return;
        if (level->num_zone_graph_entries > 0 && zone_id >= level->num_zone_graph_entries)
            return;
    }

    int32_t zone_off = rd32(level->zone_adds + zone_id * 4);
    const uint8_t *zone_data = level->data + zone_off;
    int32_t zone_roof = use_upper
        ? rd32(zone_data + ZONE_OFF_UPPER_ROOF)
        : rd32(zone_data + 6);

    uint64_t start = ctx->profile_collect_stats ? SDL_GetPerformanceCounter() : 0;
    renderer_draw_zone_backdrop_sky_ctx(ctx, zone_id, use_upper, zone_roof, r->yoff);
    if (ctx->profile_collect_stats)
        ctx->workload_stats.ticks_backdrop += SDL_GetPerformanceCounter() - start;
}

#ifdef AB3D_AMIGA
static inline int16_t renderer_amiga_point_brightness(const LevelState *level,int count,int point,int upper)
{
    if(point<0 || point>=count)return 0;
    int16_t encoded=rd16(level->point_brights+point*4+upper*2);
    int8_t base=(int8_t)encoded;
    if(!level_blast_light_active(level) && (base<0 || !(encoded&0x0f00)))return base;
    return level_get_point_brightness(level,point,upper);
}
#include "amiga_scene_cache.inc"
#endif

static void renderer_draw_zone_ctx(RenderSliceContext *ctx, GameState *state, int16_t zone_id, int use_upper)
{
    if (!ctx || !state) return;
    RendererState *r = &g_renderer;
    LevelState *level = &state->level;
    ctx->pick_zone_id = zone_id;
    ctx->pick_player_id = 0;

    if (!level->data || !level->zone_adds || !level->zone_graph_adds) return;
    {
        int zone_slots = level_zone_slot_count(level);
        if (zone_id < 0 || zone_id >= zone_slots) return;
        if (level->num_zone_graph_entries > 0 && zone_id >= level->num_zone_graph_entries)
            return;
    }

    /* Get zone data (same level->data that door_routine/lift_routine write to each frame). */
    int32_t zone_off = rd32(level->zone_adds + zone_id * 4);
    const uint8_t *zone_data = level->data + zone_off;

    /* Zone heights: upper room uses its own floor/roof stored at offsets +10/+14.
     * For lower room, ZD_FLOOR (2) and ZD_ROOF (6) are written each frame by door_routine and
     * lift_routine; re-read them when this zone is tagged as door or lift so we see the sine/lift. */
    int32_t zone_floor, zone_roof;
    if (use_upper) {
        /* Match Amiga DoThisRoom upper pass: use ToUpperFloor/ToUpperRoof directly. */
        zone_floor = rd32(zone_data + ZONE_OFF_UPPER_FLOOR);
        zone_roof  = rd32(zone_data + ZONE_OFF_UPPER_ROOF);
    } else {
        zone_floor = rd32(zone_data + 2);   /* ZD_FLOOR (ToZoneFloor) */
        zone_roof  = rd32(zone_data + 6);   /* ZD_ROOF  (ToZoneRoof)  */
    }

    /* Get zone graphics data (the polygon list for this zone).
     * zone_graph_adds: 8 bytes per zone = lower gfx offset (long) + upper gfx offset (long). */
    const uint8_t *zgraph = level->zone_graph_adds + zone_id * 8;
    int32_t gfx_off = use_upper ? rd32(zgraph + 4) : rd32(zgraph);
    int32_t other_gfx_off = use_upper ? rd32(zgraph) : rd32(zgraph + 4);
    if (gfx_off <= 0 || !level->graphics) return;
    if (level->graphics_byte_count > 0 &&
        ((size_t)gfx_off + 2u > level->graphics_byte_count)) return;

    const uint8_t *gfx_data = level->graphics + (size_t)gfx_off;
    const uint8_t *other_gfx_data = NULL;
    if (other_gfx_off > 0 && level->graphics &&
        (level->graphics_byte_count == 0 || ((size_t)other_gfx_off + 2u <= level->graphics_byte_count))) {
        other_gfx_data = level->graphics + (size_t)other_gfx_off;
    }
    int32_t zone_water = rd32(zone_data + 18);  /* ToZoneWater */

    int32_t y_off = r->yoff;
    PlayerState *viewer = (state->mode == MODE_SLAVE) ? &state->plr2 : &state->plr1;
    int16_t viewer_zone = viewer->zone;
    int trace_floor_zone = (g_renderer_zone_trace_active && !use_upper && zone_id == viewer_zone) ? 1 : 0;
    int view_center_y = renderer_view_center_y();

    int has_split_water = (zone_water > zone_roof && zone_water < zone_floor);

    /* ObjDraw beforewat/afterwat clip bounds (ObjDraw3.ChipRam.s BEFOREWAT and AFTERWAT labels).
     * Bounds swap depending on whether the viewer is above or below the water plane.
     * In dry/non-split rooms, keep both passes as full-room so authored clip mode 0/1
     * cannot collapse to a zero-height band. */
    int32_t before_wat_top, before_wat_bot, after_wat_top, after_wat_bot;
    if (has_split_water) {
        if (zone_water < y_off) {
            before_wat_top = zone_roof;
            before_wat_bot = zone_water;
            after_wat_top = zone_water;
            after_wat_bot = zone_floor;
        } else {
            before_wat_top = zone_water;
            before_wat_bot = zone_floor;
            after_wat_top = zone_roof;
            after_wat_bot = zone_water;
        }
    } else {
        before_wat_top = zone_roof;
        before_wat_bot = zone_floor;
        after_wat_top = zone_roof;
        after_wat_bot = zone_floor;
    }

    int has_door_wall_list = (level->door_wall_list && level->door_wall_list_offsets && level->num_doors > 0);
    int has_lift_wall_list = (level->lift_wall_list && level->lift_wall_list_offsets && level->num_lifts > 0);
    int zone_has_door_flag = has_door_wall_list ? 0 : zone_has_door(level->door_data, zone_id);
    int zone_has_lift_flag = has_lift_wall_list ? 0 : zone_has_lift(level->lift_data, zone_id);
    int current_stream_has_object_entries = zone_stream_has_entry_type(gfx_data, 4);
    int zone_backdrop_flag = (rd16(zone_data + ZONE_OFF_BACK) != 0);
    int stream_has_backdrop_marker = zone_stream_has_entry_type(gfx_data, 12);
    if (!stream_has_backdrop_marker && other_gfx_data) {
        stream_has_backdrop_marker = zone_stream_has_entry_type(other_gfx_data, 12);
    }
    int zone_open_sky = ((zone_roof < 0) && (zone_backdrop_flag || stream_has_backdrop_marker)) ? 1 : 0;
    int is_multi_floor_zone = (other_gfx_data != NULL);
    int fallback_object_pass = (!current_stream_has_object_entries && !has_split_water) ? 1 : 0;

    /* Read zone number from graphics data (consumed before polyloop) */
    const uint8_t *ptr = gfx_data;
    /* int16_t gfx_zone = rd16(ptr); */
    ptr += 2;

    /* Wall column clip spans are only needed for object/sprite occlusion.
     * If this zone stream has no object entry at all, skip clip bookkeeping
     * for every wall in this zone to reduce per-column overhead. */
    {
        int8_t prev_update_column_clip = ctx->update_column_clip;
        if (prev_update_column_clip) {
            if (!current_stream_has_object_entries && !fallback_object_pass) {
                ctx->update_column_clip = 0;
            }
        }

#ifdef AB3D_AMIGA
    int point_count=level_point_count(level);
#endif
    /* Zone brightness from level data (no table); anim applied via level_get_zone_brightness. */
    int16_t zone_bright = 0;
    if (zone_id >= 0 && zone_id < level_zone_slot_count(level))
        zone_bright = level_get_zone_brightness(level, zone_id, use_upper ? 1 : 0);

    /* Amiga: draw walls and arcs in stream order (no deferral). */

    int max_iter = AB3D_ZONE_GRAPHICS_RECORD_LIMIT;
    int stream_entry_index = 0;
#ifdef AB3D_AMIGA
    AmigaSceneCapture scene_capture={0};
    const uint8_t *scene_skip_until=ptr;
#endif
        while (max_iter-- > 0) {
#ifdef AB3D_AMIGA
        if(scene_capture.entry && ptr>=scene_capture.end)amiga_scene_finish(ctx,&scene_capture);
        if(amiga_scene_active && !scene_capture.entry && ptr>=scene_skip_until) {
            unsigned replayed=amiga_scene_begin(ctx,level,ptr,zone_id,use_upper,zone_floor,zone_roof,zone_bright,
                max_iter+1,&scene_capture,&scene_skip_until);
            if(replayed) {
                ptr=scene_skip_until;
                stream_entry_index+=replayed;
                max_iter-=(int)replayed-1;
                continue;
            }
        }
#endif
        int16_t entry_type = rd16(ptr);
        ptr += 2; /* Consume type word (matches ASM (a0)+) */
        ctx->pick_graphic = ((uint32_t)(ptr - 2 - level->graphics) << 1) | (use_upper ? 1u : 0u);

        if (entry_type < 0) break; /* End of list */
#ifdef AB3D_AMIGA
        uint64_t amiga_entry_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
#endif
        switch (entry_type) {
        case 0:  /* Wall */
        case 13: /* See-through wall */
        {
            /* Wall entry: 28 bytes of data
             * Translated from WallRoutine3.ChipMem.s itsawalldraw (line 1761).
             * Amiga: draw immediately in stream order (polyloop calls itsawalldraw per wall). */
            int16_t p1       = rd16(ptr + 0);   /* point1 index */
            int16_t p2       = rd16(ptr + 2);   /* point2 index */
            int16_t leftend  = rd16(ptr + 4);   /* strip start */
            int16_t rightend = rd16(ptr + 6);   /* strip end */
            /* ASM line 1770-1772: fromtile = (ptr+8) << 4 */
            int16_t tile_word = rd16(ptr + 8);
            int16_t fromtile = (int16_t)((int32_t)tile_word * 16); /* horiz texture offset */
            int16_t totalyoff = rd16(ptr + 10); /* vertical texture offset */
            uint8_t  valand    = ptr[14];             /* vert AND mask */
            uint8_t  valshift  = ptr[15];             /* vert shift */
            int16_t  horand    = rd16(ptr + 16);      /* horiz AND mask */
            int32_t topwall  = rd32(ptr + 18);  /* wall top height */
            int32_t botwall  = rd32(ptr + 22);  /* wall bottom height */
            int16_t wallbrightoff = rd16(ptr + 26);  /* ASM: move.w (a0)+,wallbrightoff */

            /* Subtract camera Y (ASM: sub.l d6,topofwall / sub.l d6,botofwall) */
            topwall -= y_off;
            botwall -= y_off;

            int16_t tex_id = rd16(ptr + 12);
            if (p1 >= 0 && p1 < MAX_POINTS && p2 >= 0 && p2 < MAX_POINTS)
            {
                uint32_t wall_gfx_off = (level->graphics != NULL)
                                            ? (uint32_t)((ptr - 2) - level->graphics)
                                            : 0u;
                int32_t rx1 = r->rotated[p1].x;
                int32_t rz1 = r->rotated[p1].z;
                int32_t rx2 = r->rotated[p2].x;
                int32_t rz2 = r->rotated[p2].z;
                const uint8_t *wall_tex = (tex_id >= 0 && tex_id < MAX_WALL_TILES) ? r->walltiles[tex_id] : NULL;
                /* Prefer level-authored VALAND/VALSHIFT. Some textures have ambiguous raw sizes
                 * (e.g. 64 vs 128 rows), and inferred file dimensions can misalign specific doors.
                 * Only fall back to loaded-file dimensions when level data is missing/zero. */
                uint8_t use_valand = valand, use_valshift = valshift;
                if ((use_valand == 0 || use_valshift == 0) &&
                           tex_id >= 0 && tex_id < MAX_WALL_TILES && r->wall_valshift[tex_id] != 0) {
                    use_valand = r->wall_valand[tex_id];
                    use_valshift = r->wall_valshift[tex_id];
                }

                /* Amiga wall brightness uses per-point brightness (pointBrightsPtr), then adds wallbrightoff.
                 * If point brightness data is unavailable, fall back to zone brightness. */
                int16_t point_bright_l = zone_bright;
                int16_t point_bright_r = zone_bright;
                if (level->point_brights) {
#ifdef AB3D_AMIGA
                    point_bright_l=renderer_amiga_point_brightness(level,point_count,p1,use_upper?1:0);
                    point_bright_r=renderer_amiga_point_brightness(level,point_count,p2,use_upper?1:0);
#else
                    point_bright_l = level_get_point_brightness(level, p1, use_upper ? 1 : 0);
                    point_bright_r = level_get_point_brightness(level, p2, use_upper ? 1 : 0);
#endif
                }
                int16_t wall_bright_l = (int16_t)(point_bright_l + wallbrightoff);
                int16_t wall_bright_r = (int16_t)(point_bright_r + wallbrightoff);

                int16_t wall_top = (int16_t)(topwall >> 8);
                int16_t wall_bot = (int16_t)(botwall >> 8);
                /* Live wall height for texture step. DoorRoutine/LiftRoutine patch the moving edge;
                 * the texture phase comes from totalyoff, as in WallRoutine3.ChipMem.s. */
                int16_t wall_height_for_tex = (int16_t)((botwall - topwall) >> 8);
                if (wall_height_for_tex < 1) wall_height_for_tex = 1;
                int32_t door_yoff_add = 0;
                int skip_this_wall = 0;
                int has_door_texture_mapping = 0;
                int32_t door_span_fp = 0, door_phase_fp = 0;

                /* Lift zone: clip all walls to current zone floor/roof so we don't draw wall below the platform. */
                if (!has_lift_wall_list && zone_has_lift_flag && tex_id != SWITCHES_WALL_TEX_ID) {
                    int32_t live_zone_roof = rd32(zone_data + 6);
                    int32_t live_zone_floor = rd32(zone_data + 2);
                    int32_t zone_roof_rel = live_zone_roof - y_off;
                    int32_t zone_floor_rel = live_zone_floor - y_off;
                    int32_t draw_top = topwall > zone_roof_rel ? topwall : zone_roof_rel;
                    int32_t draw_bot = botwall < zone_floor_rel ? botwall : zone_floor_rel;
                    if (draw_bot <= draw_top) {
                        skip_this_wall = 1;
                    } else {
                        wall_top = (int16_t)(draw_top >> 8);
                        wall_bot = (int16_t)(draw_bot >> 8);
                        int32_t wall_full_h = botwall - topwall;
                        if (wall_full_h > 0) {
                            int rows = 1 << use_valshift;
                            door_yoff_add = (int32_t)((int64_t)(draw_top - topwall) * rows / wall_full_h);
                        }
                        /* Use clipped height for texture so the visible segment doesn't stretch. */
                        wall_height_for_tex = (int16_t)((draw_bot - draw_top) >> 8);
                        if (wall_height_for_tex < 1) wall_height_for_tex = 1;
                    }
                }
                /* Fallback when wall list data is unavailable: old heuristic for door zones only. */
                else if (!has_door_wall_list && zone_has_door_flag && tex_id != SWITCHES_WALL_TEX_ID) {
                    int32_t live_zone_roof = rd32(zone_data + 6);
                    int32_t live_zone_floor = rd32(zone_data + 2);
                    int32_t zone_roof_rel = live_zone_roof - y_off;
                    int32_t zone_floor_rel = live_zone_floor - y_off;
                    int32_t top_abs = topwall + y_off, bot_abs = botwall + y_off;
                    const int32_t zone_match_margin = 512;
                    if (top_abs >= live_zone_roof - zone_match_margin &&
                        bot_abs <= live_zone_floor + zone_match_margin) {
                        wall_top = (int16_t)(zone_roof_rel >> 8);
                        wall_bot = (int16_t)(zone_floor_rel >> 8);
                        int32_t wall_full_h = botwall - topwall;
                        if (wall_full_h > 0) {
                            int32_t door_top_offset = live_zone_roof - topwall - y_off;
                            int rows = 1 << use_valshift;
                            door_yoff_add = (int32_t)((int64_t)door_top_offset * rows / wall_full_h);
                        }
                        /* Use clipped height for texture so the door panel doesn't stretch. */
                        wall_height_for_tex = (int16_t)((zone_floor_rel - zone_roof_rel) >> 8);
                        if (wall_height_for_tex < 1) wall_height_for_tex = 1;
                    }
                }
                else if (has_door_wall_list && tex_id != SWITCHES_WALL_TEX_ID) {
                    if (renderer_door_wall_texture_info_for_gfx_off(level, wall_gfx_off,
                                                                    use_valshift,
                                                                    &door_span_fp, &door_phase_fp, &fromtile)) {
                        has_door_texture_mapping = 1;
                        if (door_span_fp <= 0) skip_this_wall = 1;
                    } else if (!use_upper) {
                        int16_t door_zone_height_for_tex = 0;
                        int32_t abs_topwall = topwall + y_off;
                        int32_t abs_botwall = botwall + y_off;
                        if (renderer_door_zone_wall_height_for_bounds(level, zone_id,
                                                                      abs_topwall, abs_botwall,
                                                                      &door_zone_height_for_tex)) {
                            wall_height_for_tex =
                                renderer_scaled_dynamic_wall_texture_height(wall_height_for_tex,
                                                                            door_zone_height_for_tex,
                                                                            use_valshift);
                        }
                    }
                }

                /* Switch walls (tex_id 11): same texture has on/off states.
                 * State is in wall first word bit 1 (p1 & 2): set = on, clear = off.
                 * Texture layout: off = left half (fromtile), on = right half (fromtile + 32).
                 * Use V offset 0 for switches so full texture maps consistently. */
                int16_t eff_totalyoff = (tex_id == SWITCHES_WALL_TEX_ID) ? 0 : (int16_t)(totalyoff + door_yoff_add);
                int16_t eff_fromtile   = fromtile;
                if (has_lift_wall_list && tex_id != SWITCHES_WALL_TEX_ID) {
                    int16_t lift_totalyoff = 0;
                    int16_t lift_fromtile = 0;
                    int16_t lift_wall_height_for_tex = 0;
                    if (renderer_lift_wall_texture_info_for_gfx_off(level, wall_gfx_off, tile_word,totalyoff,
                                                                     &lift_totalyoff,
                                                                     &lift_fromtile,
                                                                     &lift_wall_height_for_tex)) {
                        has_door_texture_mapping = 0;
                        eff_totalyoff = lift_totalyoff;
                        eff_fromtile = lift_fromtile;
                        if (lift_wall_height_for_tex > 0)
                            wall_height_for_tex =
                                renderer_scaled_dynamic_wall_texture_height(wall_height_for_tex,
                                                                            lift_wall_height_for_tex,
                                                                            use_valshift);
                    } else if (!use_upper) {
                        int16_t lift_zone_height_for_tex = 0;
                        int32_t abs_topwall = topwall + y_off;
                        int32_t abs_botwall = botwall + y_off;
                        int32_t live_zone_roof = rd32(zone_data + 6);
                        if (renderer_lift_zone_wall_height_for_bounds(level, zone_id,
                                                                      abs_topwall, abs_botwall,
                                                                      live_zone_roof,
                                                                      &lift_zone_height_for_tex)) {
                            wall_height_for_tex =
                                renderer_scaled_dynamic_wall_texture_height(wall_height_for_tex,
                                                                            lift_zone_height_for_tex,
                                                                            use_valshift);
                        }
                    }
                }

                if (tex_id >= 0 && tex_id < MAX_WALL_TILES)
                    ctx->cur_wall_pal = r->wall_palettes[tex_id];
                else
                    ctx->cur_wall_pal = NULL;
                /* Amiga seethru path (type 13) clamps d6 to 32; normal walls clamp to 64. */
                int16_t wall_d6_max = (entry_type == 13) ? 32 : 64;
                if (!skip_this_wall) {
                    /* Automap: stage this wall as visible; main thread commits after world pass. */
                    if (level->points && level->graphics) {
                        /* door_wall_list gfx_off points to the wall record starting at the type word. */
                        int16_t wx1 = rd16(level->points + (size_t)p1 * 4u + 0u);
                        int16_t wz1 = rd16(level->points + (size_t)p1 * 4u + 2u);
                        int16_t wx2 = rd16(level->points + (size_t)p2 * 4u + 0u);
                        int16_t wz2 = rd16(level->points + (size_t)p2 * 4u + 2u);
                        automap_stage_seen_wall((int)ctx->automap_stage_slot,
                                                wall_gfx_off, zone_id,
                                                wx1, wz1, wx2, wz2);
                    }
                    {
                        /* See-through/sky wall polys should not occlude billboards. */
                        int8_t prev_wall_update_column_clip = ctx->update_column_clip;
                        uint8_t prev_transparent_wall = ctx->transparent_wall;
                        ctx->transparent_wall = entry_type == 13;
                        if (entry_type == 13) ctx->update_column_clip = 0;
                        renderer_draw_wall_ctx(ctx, rx1, rz1, rx2, rz2,p1,p2,
                                               wall_top, wall_bot,
                                               wall_tex, leftend, rightend,
                                               wall_bright_l, wall_bright_r,
                                               use_valand, use_valshift, horand,
                                               has_door_texture_mapping ? door_phase_fp :
                                                   (int32_t)((uint32_t)(uint16_t)eff_totalyoff << 16),
                                               eff_fromtile, tex_id,
                                               has_door_texture_mapping ? door_span_fp :
                                                   (int32_t)wall_height_for_tex * 65536,
                                               wall_d6_max);
                        ctx->update_column_clip = prev_wall_update_column_clip;
                        ctx->transparent_wall = prev_transparent_wall;
                    }
                }
            }
            ptr += 28;
            break;
        }

        case 1:  /* Floor */
        case 2:  /* Roof */
        case 7:  /* Water */
        case 8:  /* Chunky floor */
        case 9:  /* Bumpy floor */
        case 10: /* Bumpy floor variant */
        case 11: /* Bumpy floor variant */
        {
            uint64_t geometry_start = ctx->profile_collect_stats ? SDL_GetPerformanceCounter() : 0;
            /* Floor/Roof/Water polygon entry (variable size)
             * Translated from AB3DI.s itsafloordraw (line 5066).
             *
             * Format after type word:
             *   ypos (word): floor height
             *   num_sides-1 (word): number of polygon sides minus 1
             *   point_indices (word * (sides)): vertex indices
             *   extra_data (8 bytes): skip over
             */
            int16_t ypos = rd16(ptr);
            ptr += 2;
            int16_t num_sides_m1 = rd16(ptr);
            ptr += 2;

            /* Skip point indices (2 bytes each) */
            int sides = num_sides_m1 + 1;
            if (sides < 0) sides = 0;
            if (sides > 100) sides = 100; /* safety */

            /* We need these point indices for proper polygon rendering.
             * For now, collect them for the fill algorithm. */
            int16_t pt_indices[100];
            for (int s = 0; s < sides; s++) {
                pt_indices[s] = rd16(ptr);
                ptr += 2;
            }
            int use_gour_floor = ((entry_type == 1 || entry_type == 2) && level->point_brights != NULL);
            int16_t pt_brights[100];
            if (use_gour_floor) {
                for (int s = 0; s < sides; s++) {
                    int16_t pidx = pt_indices[s];
                    if (pidx >= 0 && pidx < MAX_POINTS) {
#ifdef AB3D_AMIGA
                        pt_brights[s]=renderer_amiga_point_brightness(level,point_count,pidx,use_upper?1:0);
#else
                        pt_brights[s] = level_get_point_brightness(level, pidx, use_upper ? 1 : 0);
#endif
                    } else {
                        pt_brights[s] = 0;
                    }
                }
            }

            /* Extra data after point indices (ASM: pastsides, line 5891):
             *   +0: padding (2 bytes, consumed by sideloop peek + addq #2)
             *   +2: scaleval (word) - texture scale shift
             *   +4: whichtile (word) - byte offset into floortile sheet
             *   +6: brightness offset (word) - added to ZoneBright
             * Total: 8 bytes.  Note: dontdrawreturn uses lea 4+6(a0),a0
             * which skips past the last point index (2) + these 8 = 10. */
            ptr += 2; /* padding */
            int16_t scaleval = rd16(ptr); ptr += 2;
            int16_t whichtile = rd16(ptr); ptr += 2;
            int16_t floor_bright_off = rd16(ptr); ptr += 2;

            /* Polygon height in world coords (same scale as y_off: *256). */
            int32_t poly_h_world = (int32_t)ypos << 6; /* ASM: asl.l #6,d7 */
            /* Keep floor/roof tied to live zone values so moving lifts/doors update each frame. */
            int32_t draw_h_world = poly_h_world;
            if (entry_type == 1)
                draw_h_world = zone_floor;
            else if (entry_type == 2)
                draw_h_world = zone_roof;
            /* AB3DI itsafloordraw early reject:
             *   if (ypos_world < TOPOFROOM) skip (water path uses checkforwater)
             *   if (ypos_world > BOTOFROOM) skip */
            if (draw_h_world < zone_roof || draw_h_world > zone_floor) {
                if (entry_type == 7 && !use_upper && zone_id == viewer_zone &&
                    poly_h_world < zone_roof) {
                    ctx->fill_screen_water = 0x0F;
                }
                continue;
            }
            int32_t rel_h = draw_h_world - y_off; /* Relative to camera */

            /* Amiga fillscrnwater flag: mark underwater/half-submerged when drawing water in viewer zone. */
            if (entry_type == 7 && !use_upper && zone_id == viewer_zone) {
                int32_t rel_water = draw_h_world - y_off;
                if (rel_water < 0) {
                    ctx->fill_screen_water = 0x0F; /* strong underwater tint */
                } else if (rel_water == 0 && ctx->fill_screen_water == 0) {
                    ctx->fill_screen_water = (int8_t)-1; /* at surface (also used by audio) */
                }
            }

            /* Sign decides which half of screen (floor vs ceiling).
             * Keep water in world-space like rel_h so near-surface behavior
             * stays aligned with fillscrnwater tint thresholds. */
            int32_t floor_y_dist;
            if (entry_type == 1 || entry_type == 2 || entry_type == 7) {
                floor_y_dist = draw_h_world - y_off;
            } else {
                floor_y_dist = ((int32_t)ypos - (int32_t)r->flooryoff);
            }

            /* AB3DI itsafloordraw skips a coplanar surface and substitutes a
             * bottom-half fillscrnwater mask. Draw its above-water limit instead:
             * water beneath the eye still covers rays below the horizon.
             * Only the polygon containing the eye can cover that half-screen. */
            int water_at_eye = entry_type == 7 && rel_h == 0 &&
                renderer_water_contains_eye(level, pt_indices, sides);
            if (water_at_eye) floor_y_dist = 1;
            if (floor_y_dist == 0) {
                /* At eye level - skip */
                continue;
            }

            /* ---- Polygon scanline rasterization ----
             * Translated from AB3DI.s sideloop (line 5208).
             *
             * Build left/right edge tables from polygon edges,
             * then fill between the edges for each row.
             *
             * Screen Y at each vertex: sy = rel_h / z + center
             * Screen X from on_screen[] (already projected).
             */
            int h = g_renderer.height;
            int center = view_center_y;  /* Match wall projection center */
            const int allow_floor_col_fast =
                (AB3D_ENABLE_FLOOR_COL_FAST && AB3D_CW_COL_MAJOR);
            const int allow_floor_col_fast_poly =
                (allow_floor_col_fast && entry_type != 7 &&
                 (floor_y_dist > 0 || AB3D_FLOOR_COL_FAST_INCLUDE_CEILING));
            const int build_floor_col_bounds =
                (allow_floor_col_fast_poly && AB3D_FLOOR_FAST_USE_EDGE_BOUNDS);
            if (!renderer_poly_edge_ensure_h(h)) break;
            int16_t *left_edge      = g_poly_edge_left_scratch;
            int16_t *right_edge_tab = g_poly_edge_right_scratch;
            int16_t *left_bright_tab  = use_gour_floor ? g_poly_bright_left_scratch  : NULL;
            int16_t *right_bright_tab = use_gour_floor ? g_poly_bright_right_scratch : NULL;
            int16_t *col_top_tab = NULL;
            int16_t *col_bot_tab = NULL;
            int col_x_min = g_renderer.width;
            int col_x_max = -1;
            if (build_floor_col_bounds) {
                if (!renderer_poly_col_ensure_w(g_renderer.width)) break;
                col_top_tab = g_poly_col_top_scratch;
                col_bot_tab = g_poly_col_bot_scratch;
            }
#if !defined(AB3D_DOS) && !defined(AB3D_AMIGA)
            for (int i = 0; i < h; i++) {
                left_edge[i] = renderer_clamp_edge_x_i16(g_renderer.width);
                right_edge_tab[i] = -1;
                if (use_gour_floor) {
                    left_bright_tab[i] = 0;
                    right_bright_tab[i] = 0;
                }
            }
#endif
            if (build_floor_col_bounds) {
                for (int i = 0; i < g_renderer.width; i++) {
                    col_top_tab[i] = renderer_clamp_edge_y_i16(h);
                    col_bot_tab[i] = -1;
                }
            }
            int poly_top = h;
            int poly_bot = -1;

            /* Clamp Y range for floor vs ceiling. Multi-floor: also clamp to zone top_clip/bot_clip
             * so lower room does not draw above the split and upper room does not draw below it. */
            int y_min_clamp, y_max_clamp;
            int top_clip_for_poly = ctx->top_clip;
            if (entry_type == 8 || entry_type == 9) {
                top_clip_for_poly -= CHUNKY_TOPCLIP_BIAS;
            }
            if (floor_y_dist > 0) {
                y_min_clamp = center;       /* floor: center to bottom */
                y_max_clamp = h - 1;
            } else {
                y_min_clamp = 0;            /* ceiling: top to center */
                y_max_clamp = center - 1;
            }
            if (y_min_clamp < top_clip_for_poly) y_min_clamp = top_clip_for_poly;
            if (y_max_clamp > ctx->bot_clip) y_max_clamp = ctx->bot_clip;
            if (y_min_clamp > y_max_clamp) continue;

            /* Water uses one fractional depth unit at the near plane. */
            const int32_t FLOOR_NEAR = entry_type == 7 ? 1 : ROT_Z_FROM_INT(1);
#ifdef AB3D_AMIGA
            /* Every uncut vertex belongs to two edges. Project it once and
             * use the polygon's real bounds to reject off-screen geometry
             * and clear only the scanlines it can cover. Near-clipped
             * endpoints retain the original interpolation below. */
            int64_t projected_x[100];
            int projected_y[100];
            int64_t y_numerator=(int64_t)(entry_type==7?rel_h:rel_h>>WORLD_Y_FRAC_BITS)*
                r->proj_y_scale*RENDER_SCALE;
            if(entry_type!=7)y_numerator*=ROT_Z_ONE;
            if(!water_at_eye) {
                bool all_front=sides>0;
                int64_t min_x=INT64_MAX,max_x=INT64_MIN;
                int min_y=INT_MAX,max_y=INT_MIN;
                for(int s=0;s<sides;++s) {
                    int pt=pt_indices[s];
                    if(pt<0 || pt>=MAX_POINTS || r->rotated[pt].z<FLOOR_NEAR) {
                        all_front=false;
                        continue;
                    }
                    int64_t x=project_level_point_x_wide(pt);
                    int y=renderer_amiga_project_y(y_numerator,r->rotated[pt].z)+center;
                    projected_x[s]=x;
                    projected_y[s]=y;
                    if(x<min_x)min_x=x;
                    if(x>max_x)max_x=x;
                    if(y<min_y)min_y=y;
                    if(y>max_y)max_y=y;
                }
                if(all_front && !build_floor_col_bounds) {
                    if(max_x<(int64_t)ctx->left_clip-1 || min_x>(int64_t)ctx->right_clip) {
                        if(amiga_coarse_profile)++amiga_floor_poly_rejects;
                        continue;
                    }
                    if(min_y>y_min_clamp)y_min_clamp=min_y>y_max_clamp?y_max_clamp:min_y;
                    if(max_y<y_max_clamp)y_max_clamp=max_y<y_min_clamp?y_min_clamp:max_y;
                }
            }
#endif

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
            /* sideloop and the span pass only touch this clamped row band. */
            raster_floor_edges_init(left_edge + y_min_clamp, right_edge_tab + y_min_clamp,
                                         y_max_clamp - y_min_clamp + 1,
                                         renderer_clamp_edge_x_i16(g_renderer.width));
#endif

            /* Walk each polygon edge and rasterize into edge tables (floor and ceiling/roof).
             * Near-plane clip edges so vertices behind the camera get proper
             * screen X values (otherwise on_screen[].screen_x is garbage and
             * the edge table doesn't reach the screen sides). */
            /* One fractional Z unit for water: a whole-world-unit near plane
             * cuts away the foreground as the eye approaches the surface. */
            if (water_at_eye) {
                poly_top = y_min_clamp;
                poly_bot = y_max_clamp;
                for (int row = poly_top; row <= poly_bot; row++) {
                    left_edge[row] = ctx->left_clip;
                    right_edge_tab[row] = ctx->right_clip - 1;
                }
            }
            for (int s = 0; !water_at_eye && s < sides; s++) {
                int next = s + 1 < sides ? s + 1 : 0;
                int i1 = pt_indices[s];
                int i2 = pt_indices[next];
                if (i1 < 0 || i1 >= MAX_POINTS || i2 < 0 || i2 >= MAX_POINTS) continue;

                int32_t z1 = r->rotated[i1].z;
                int32_t z2 = r->rotated[i2].z;
                int32_t rx1 = r->rotated[i1].x;
                int32_t rx2 = r->rotated[i2].x;

                /* Skip edge entirely when both vertices are behind the near plane.
                 * Otherwise we would rasterize a fabricated edge at z=FLOOR_NEAR and extend the polygon incorrectly. */
                if (z1 < FLOOR_NEAR && z2 < FLOOR_NEAR)
                    continue;

                /* Near-plane clip: interpolate X at FLOOR_NEAR when vertex is behind camera.
                 * Clipped (ex,ez) are used for projection so we never divide by z < FLOOR_NEAR. */
                int32_t ez1 = z1, ez2 = z2;
                int32_t ex1 = rx1, ex2 = rx2;
                int32_t eb1 = 0, eb2 = 0;
                if (use_gour_floor) {
                    eb1 = pt_brights[s];
                    eb2 = pt_brights[next];
                }
                if (ez1 < FLOOR_NEAR) {
                    int32_t dz = ez2 - ez1;
                    if (dz != 0) {
                        int32_t t = (int32_t)((int64_t)(FLOOR_NEAR - ez1) * 65536 / dz);
                        ex1 = rx1 + (int32_t)((int64_t)(rx2 - rx1) * t / 65536);
                        if (use_gour_floor) {
                            eb1 = eb1 + (int32_t)((int64_t)(eb2 - eb1) * t / 65536);
                        }
                    } else {
                        ex1 = (rx1 + rx2) / 2;
                        if (use_gour_floor) eb1 = (eb1 + eb2) / 2;
                    }
                    ez1 = FLOOR_NEAR;
                }
                if (ez2 < FLOOR_NEAR) {
                    int32_t dz = ez1 - ez2;
                    if (dz != 0) {
                        int32_t t = (int32_t)((int64_t)(FLOOR_NEAR - ez2) * 65536 / dz);
                        ex2 = rx2 + (int32_t)((int64_t)(rx1 - rx2) * t / 65536);
                        if (use_gour_floor) {
                            eb2 = eb2 + (int32_t)((int64_t)(eb1 - eb2) * t / 65536);
                        }
                    } else {
                        ex2 = (rx1 + rx2) / 2;
                        if (use_gour_floor) eb2 = (eb1 + eb2) / 2;
                    }
                    ez2 = FLOOR_NEAR;
                }
                /* Project X from clipped (ex,ez) so values are consistent and safe (no division by zero or negative z). */
#ifdef AB3D_AMIGA
                int64_t sx1=ez1==z1?projected_x[s]:project_x_to_pixels_wide(ex1,ez1);
                int64_t sx2=ez2==z2?projected_x[next]:project_x_to_pixels_wide(ex2,ez2);
                int sy1_raw=ez1==z1?projected_y[s]:renderer_amiga_project_y(y_numerator,ez1)+center;
                int sy2_raw=ez2==z2?projected_y[next]:renderer_amiga_project_y(y_numerator,ez2)+center;
#else
                int64_t sx1 = ez1 == z1 ? project_level_point_x_wide(i1) : project_x_to_pixels_wide(ex1, ez1);
                int64_t sx2 = ez2 == z2 ? project_level_point_x_wide(i2) : project_x_to_pixels_wide(ex2, ez2);

                /* Project Y: same rule so X and Y stay consistent (no jump when z crosses FLOOR_NEAR). */
                int32_t rel_h_8 = rel_h >> WORLD_Y_FRAC_BITS;
                int sy1_raw = entry_type == 7
                    ? project_water_y_to_pixels(rel_h, ez1, r->proj_y_scale, center)
                    : project_y_to_pixels_round(rel_h_8, ez1, r->proj_y_scale, center);
                int sy2_raw = entry_type == 7
                    ? project_water_y_to_pixels(rel_h, ez2, r->proj_y_scale, center)
                    : project_y_to_pixels_round(rel_h_8, ez2, r->proj_y_scale, center);
#endif

                if (build_floor_col_bounds) {
                    renderer_floor_column_bounds_add_edge(col_top_tab,
                                                          col_bot_tab,
                                                          ctx->left_clip,
                                                          ctx->right_clip - 1,
                                                          y_min_clamp,
                                                          y_max_clamp,
                                                          (int)sx1,
                                                          sy1_raw,
                                                          (int)sx2,
                                                          sy2_raw,
                                                          &col_x_min,
                                                          &col_x_max);
                }

                /* Clamp for horizontal edge check */
                int sy1 = sy1_raw;
                int sy2 = sy2_raw;
                if (sy1 < y_min_clamp) sy1 = y_min_clamp;
                if (sy1 > y_max_clamp) sy1 = y_max_clamp;
                if (sy2 < y_min_clamp) sy2 = y_min_clamp;
                if (sy2 > y_max_clamp) sy2 = y_max_clamp;

                /* DDA edge walk - use raw Y values to properly interpolate X
                 * across visible rows even when endpoints project off-screen */
                int dy_raw = sy2_raw - sy1_raw;
                if (dy_raw == 0) {
                    /* Truly horizontal edge in world space */
                    int row = sy1;
                    if (row >= y_min_clamp && row <= y_max_clamp) {
                        int64_t lo = sx1 < sx2 ? sx1 : sx2;
                        int64_t hi = sx1 > sx2 ? sx1 : sx2;
                        int32_t lo_b = (sx1 <= sx2) ? eb1 : eb2;
                        int32_t hi_b = (sx1 <= sx2) ? eb2 : eb1;
                        if (lo < left_edge[row]) {
                            left_edge[row] = renderer_clamp_edge_x_i16(lo);
                            if (use_gour_floor) left_bright_tab[row] = (int16_t)lo_b;
                        }
                        if (hi > right_edge_tab[row]) {
                            right_edge_tab[row] = renderer_clamp_edge_x_i16(hi);
                            if (use_gour_floor) right_bright_tab[row] = (int16_t)hi_b;
                        }
                        if (row < poly_top) poly_top = row;
                        if (row > poly_bot) poly_bot = row;
                    }
                    continue;
                }

                /* Walk visible rows, interpolating X using raw Y values */
                int row_start = (sy1_raw < sy2_raw) ? sy1_raw : sy2_raw;
                int row_end = (sy1_raw > sy2_raw) ? sy1_raw : sy2_raw;
                if (row_start < y_min_clamp) row_start = y_min_clamp;
                if (row_end > y_max_clamp) row_end = y_max_clamp;
                if (row_start > row_end) continue;

#ifdef AB3D_AMIGA
                if(renderer_amiga_floor_edge_narrow(sx1,sx2,sy1_raw,sy2_raw,dy_raw,row_start,row_end,h,
                    eb1,eb2,left_edge,right_edge_tab,left_bright_tab,right_bright_tab)) {
                    if(row_start<poly_top)poly_top=row_start;
                    if(row_end>poly_bot)poly_bot=row_end;
                    continue;
                }
#endif
                /* Use fixed-point for better precision */
                int64_t x_fp = sx1 * 65536;
                int64_t dx_fp = renderer_divide_i64_i32((sx2 - sx1) * 65536, dy_raw);
                int64_t b_fp = (int64_t)eb1 << 16;
                int64_t db_fp = renderer_divide_i64_i32((int64_t)(eb2 - eb1) * 65536, dy_raw);
                
                /* Adjust starting position if row_start is clamped */
                if (sy1_raw < sy2_raw) {
                    x_fp += dx_fp * (row_start - sy1_raw);
                    b_fp += db_fp * (row_start - sy1_raw);
                } else {
                    x_fp = sx2 * 65536;
                    x_fp += dx_fp * (row_start - sy2_raw);
                    b_fp = (int64_t)eb2 << 16;
                    b_fp += db_fp * (row_start - sy2_raw);
                }
                
                /* The usual visible edge fits signed 16.16. Keep genuinely
                 * wide near-plane projections on the existing 64-bit walk. */
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
                int64_t last_x_fp = x_fp + dx_fp * (row_end - row_start);
                if (row_start >= 0 && row_end < h && row_start <= row_end &&
                    x_fp >= INT32_MIN && x_fp <= INT32_MAX &&
                    last_x_fp >= INT32_MIN && last_x_fp <= INT32_MAX &&
                    dx_fp >= INT32_MIN && dx_fp <= INT32_MAX) {
                    raster_floor_edge(left_edge + row_start, right_edge_tab + row_start,
                                           left_bright_tab ? left_bright_tab + row_start : NULL,
                                           right_bright_tab ? right_bright_tab + row_start : NULL,
                                           row_end - row_start + 1, (uint32_t)x_fp, (uint32_t)dx_fp,
                                           (uint32_t)b_fp, (uint32_t)db_fp);
                    if (row_start < poly_top) poly_top = row_start;
                    if (row_end > poly_bot) poly_bot = row_end;
                    continue;
                }
#endif
#ifdef AB3D_AMIGA
                if(amiga_coarse_profile && entry_type==7)amiga_water_wide_rows+=row_end-row_start+1;
#endif
                for (int row = row_start; row <= row_end; row++) {
                    if (row < 0 || row >= h) { x_fp += dx_fp; b_fp += db_fp; continue; }
                    int32_t edge_bright = (int32_t)(b_fp >> 16);
                    int64_t left_x = x_fp >> 16;
                    int64_t right_x = x_fp <= 0 ? left_x : (x_fp + 65535) >> 16;
                    if (left_x < left_edge[row]) {
                        left_edge[row] = renderer_clamp_edge_x_i16(left_x);
                        if (use_gour_floor) left_bright_tab[row] = (int16_t)edge_bright;
                    }
                    if (right_x > right_edge_tab[row]) {
                        right_edge_tab[row] = renderer_clamp_edge_x_i16(right_x);
                        if (use_gour_floor) right_bright_tab[row] = (int16_t)edge_bright;
                    }
                    if (row < poly_top) poly_top = row;
                    if (row > poly_bot) poly_bot = row;
                    x_fp += dx_fp;
                    b_fp += db_fp;
                }
            }

            /* The numerical near plane must not cut holes in water between
             * the eye and that plane. With a wide vertical FOV even one
             * fractional Z unit can project inside the screen. Those closer
             * rays are covered when the eye is inside the water footprint. */
            if (entry_type == 7 && !water_at_eye) {
                int64_t near_y = center + (int64_t)rel_h * r->proj_y_scale * RENDER_SCALE;
                int first = y_min_clamp, last = y_max_clamp;
                if (rel_h > 0) {
                    if (near_y >= last) first = last + 1;
                    else if (near_y >= first) first = (int)near_y + 1;
                } else {
                    if (near_y <= first) last = first - 1;
                    else if (near_y <= last) last = (int)near_y - 1;
                }
                if (first <= last && renderer_water_contains_eye(level, pt_indices, sides)) {
                    for (int row = first; row <= last; row++) {
                        left_edge[row] = ctx->left_clip;
                        right_edge_tab[row] = ctx->right_clip - 1;
                    }
                    if (first < poly_top) poly_top = first;
                    if (last > poly_bot) poly_bot = last;
                }
            }

            /* Clamp polygon bounds so row is always in [0, h-1] */
            if (poly_top < y_min_clamp) poly_top = y_min_clamp;
            if (poly_top >= h) poly_top = h - 1;
            if (poly_bot > y_max_clamp) poly_bot = y_max_clamp;
            if (poly_bot >= h) poly_bot = h - 1;
            if (poly_bot < 0) poly_bot = -1;


            /* Resolve floor texture/palette source.
             * Amiga uses separate paths for:
             *   1/2/7  -> FloorLine (floortile + FloorPalScaled)
             *   8/9    -> BumpLine chunky (BumpTile + BumpPalScaled)
             *   10/11  -> BumpLine smooth (SmoothBumpTile + SmoothBumpPalScaled) */
            const uint8_t *floor_tex = NULL;
            const uint8_t *floor_pal = r->floor_pal;
            if (entry_type == 8 || entry_type == 9) {
                if (r->bump_tile)
                    floor_tex = r->bump_tile + (uint16_t)whichtile;
                floor_pal = r->bump_pal ? r->bump_pal : r->floor_pal;
            } else if (entry_type == 10 || entry_type == 11) {
                floor_tex = r->smooth_bump_tile ? r->smooth_bump_tile : r->bump_tile;
                floor_pal = r->smooth_bump_pal ? r->smooth_bump_pal :
                            (r->bump_pal ? r->bump_pal : r->floor_pal);
            } else {
                if (r->floor_tile)
                    floor_tex = r->floor_tile + (uint16_t)whichtile;
            }

            /* Brightness: zone_bright + floor entry's brightness offset
             * ASM: move.w (a0)+,d6 / add.w ZoneBright,d6 */
            int16_t bright = zone_bright + floor_bright_off;
            RendererZoneTraceFloorStats floor_trace_stats;
            RendererZoneTraceFloorStats *saved_floor_trace_stats = ctx->active_floor_trace_stats;
            renderer_zone_trace_floor_stats_init(&floor_trace_stats,
                                                 trace_floor_zone && floor_y_dist > 0,
                                                 zone_id,
                                                 stream_entry_index,
                                                 entry_type,
                                                 (entry_type == 7) ? 1 : 0);
            renderer_zone_trace_floor_stats_accumulate_edges(&floor_trace_stats,
                                                             ctx,
                                                             left_edge,
                                                             right_edge_tab,
                                                             poly_top,
                                                             poly_bot);
            ctx->active_floor_trace_stats = floor_trace_stats.active ? &floor_trace_stats : NULL;

            if (ctx->profile_collect_stats)
                ctx->workload_stats.ticks_floor_geometry += SDL_GetPerformanceCounter() - geometry_start;
            int run_floor_col_fast_poly = allow_floor_col_fast_poly;
            if (run_floor_col_fast_poly && use_gour_floor &&
                left_bright_tab && right_bright_tab &&
                poly_top >= 0 && poly_top <= poly_bot) {
                int gour_flat = 1;
                for (int row = poly_top; row <= poly_bot; row++) {
                    if (left_edge[row] > right_edge_tab[row]) continue;
                    if (left_bright_tab[row] != right_bright_tab[row]) {
                        gour_flat = 0;
                        break;
                    }
                }
                run_floor_col_fast_poly = gour_flat;
            }

            if (run_floor_col_fast_poly && floor_tex && floor_pal) {
                if (ctx->profile_collect_stats) {
                    uint64_t floor_t0 = SDL_GetPerformanceCounter();
                    renderer_draw_floor_columns_ctx_fast(ctx, left_edge, right_edge_tab,
                                                         col_top_tab, col_bot_tab,
                                                         col_x_min, col_x_max,
                                                         left_bright_tab, right_bright_tab,
                                                         poly_top, poly_bot,
                                                         rel_h, floor_tex, floor_pal,
                                                         bright, use_gour_floor,
                                                         scaleval);
                    {
                        uint64_t floor_ticks = SDL_GetPerformanceCounter() - floor_t0;
                        ctx->workload_stats.ticks_floor += floor_ticks;
                    }
                } else {
                    renderer_draw_floor_columns_ctx_fast(ctx, left_edge, right_edge_tab,
                                                         col_top_tab, col_bot_tab,
                                                         col_x_min, col_x_max,
                                                         left_bright_tab, right_bright_tab,
                                                         poly_top, poly_bot,
                                                         rel_h, floor_tex, floor_pal,
                                                         bright, use_gour_floor,
                                                         scaleval);
                }
                renderer_zone_trace_floor_stats_finalize(&floor_trace_stats,
                                                         ctx,
                                                         left_edge,
                                                         right_edge_tab,
                                                         poly_top,
                                                         poly_bot);
                ctx->active_floor_trace_stats = saved_floor_trace_stats;
                renderer_zone_trace_floor_stats_log(&floor_trace_stats);
                break;
            }

            /* AB3DI.s pastfloorbright: projection/camera setup is constant
             * across this polygon, including spans split by foreground clipping. */
            FloorDrawCommon span_common;
            renderer_floor_prepare_common(&span_common, r, rel_h, scaleval, entry_type==7);

#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
            if(entry_type==7 && !g_pick_capture_active &&
               (!ctx->foreground_floor_occlude_top || ctx->foreground_floor_occlude_top==native_occlude_source) &&
               renderer_native_water_ready(ctx)) {
                renderer_native_water_polygon(ctx,&span_common,left_edge,right_edge_tab,
                    poly_top,poly_bot,floor_y_dist<0);
                ctx->active_floor_trace_stats=saved_floor_trace_stats;
                break;
            }
#endif
#ifdef AB3D_AMIGA
            bool unobscured=!ctx->foreground_floor_occlude_top || poly_bot<ctx->foreground_floor_min_top;
            if(entry_type!=7 && floor_tex && floor_pal && !g_debug_floor_gouraud_only &&
               !g_renderer_rgb_raster_expand && !g_pick_capture_active &&
               unobscured && !floor_trace_stats.active) {
                const AmigaFloorShade *shades=amiga_floor_texture_lookup(floor_tex,floor_pal);
                if(shades) {
                    renderer_amiga_floor_polygon(ctx,&span_common,shades,left_edge,right_edge_tab,
                        left_bright_tab,right_bright_tab,poly_top,poly_bot,bright,use_gour_floor);
                    ctx->active_floor_trace_stats=saved_floor_trace_stats;
                    break;
                }
            }
#endif
            /* Fill between edges for each row (floor and ceiling/roof). Clamp to zone clip. */
            int row_start = poly_top;
            int row_end = poly_bot;
            int row_step = 1;
            if (entry_type == 7) {
                /* Water refraction samples offset rows:
                 * - floor half (row_dist>0): samples below -> draw top->bottom
                 * - ceiling half (row_dist<0): samples above -> draw bottom->top
                 * so we avoid sampling freshly written water rows in both cases. */
                if (floor_y_dist < 0) {
                    row_start = poly_bot;
                    row_end = poly_top;
                    row_step = -1;
                }
            }
#ifdef AB3D_AMIGA
            uint64_t water_span_start=entry_type==7 && amiga_coarse_profile?SDL_GetPerformanceCounter():0;
#endif
            for (int row = row_start;
                 (row_step > 0) ? (row <= row_end) : (row >= row_end);
                 row += row_step) {
                if (row < 0 || row >= h) continue;
                if (row < ctx->top_clip || row > ctx->bot_clip) continue;  /* multi-floor: stay in zone band */
                int16_t le = left_edge[row];
                int16_t re = right_edge_tab[row];
                if (le >= g_renderer.width || re < 0) continue;
                /* Check whether any of this span falls within the column strip. */
                {
                    int16_t cle = (le < (int16_t)ctx->left_clip)  ? (int16_t)ctx->left_clip      : le;
                    int16_t cre = (re >= (int16_t)ctx->right_clip) ? (int16_t)(ctx->right_clip-1) : re;
                    if (cle > cre) continue;
                }
                /* le/re intentionally passed unclipped: renderer_draw_floor_span_ctx clips
                 * internally and needs the full polygon span width for correct Gouraud shading. */
                /* Water (entry_type 7) and floor drawn inline in stream order (Amiga itsafloordraw). */
                int16_t water_rows_left = 0;
                if (entry_type == 7) {
                    int bound = row_end;
                    if (bound < (int)ctx->top_clip) bound = (int)ctx->top_clip;
                    if (bound > (int)ctx->bot_clip) bound = (int)ctx->bot_clip;
                    int rows_left = (row_step > 0) ? (bound - row + 1) : (row - bound + 1);
                    if (rows_left < 0) rows_left = 0;
                    if (rows_left > 32767) rows_left = 32767;
                    water_rows_left = (int16_t)rows_left;
                }
                int16_t row_bright_l = bright;
                int16_t row_bright_r = bright;
                int16_t row_use_gour = 0;
                if (use_gour_floor) {
                    row_bright_l = left_bright_tab[row];
                    row_bright_r = right_bright_tab[row];
                    row_use_gour = 1;
                }
                if (ctx->profile_collect_stats) {
                    uint64_t floor_t0 = SDL_GetPerformanceCounter();
                    renderer_draw_floor_span_ctx(ctx, (int16_t)row, le, re,
                                                 le, re,
                                                 &span_common, floor_tex, floor_pal,
                                                 bright, row_bright_l, row_bright_r, row_use_gour,
                                                 (entry_type == 7) ? 1 : 0,
                                                 water_rows_left);
                    {
                        uint64_t floor_ticks = SDL_GetPerformanceCounter() - floor_t0;
                        ctx->workload_stats.ticks_floor += floor_ticks;
                        if (entry_type == 7) ctx->workload_stats.ticks_water += floor_ticks;
                    }
                } else {
                    renderer_draw_floor_span_ctx(ctx, (int16_t)row, le, re,
                                                 le, re,
                                                 &span_common, floor_tex, floor_pal,
                                                 bright, row_bright_l, row_bright_r, row_use_gour,
                                                 (entry_type == 7) ? 1 : 0,
                                                 water_rows_left);
                }
            }
#ifdef AB3D_AMIGA
            if(water_span_start)amiga_profile_stage(AMIGA_STAGE_WATER_SPANS,water_span_start);
#endif
            renderer_zone_trace_floor_stats_finalize(&floor_trace_stats,
                                                     ctx,
                                                     left_edge,
                                                     right_edge_tab,
                                                     poly_top,
                                                     poly_bot);
            ctx->active_floor_trace_stats = saved_floor_trace_stats;
            renderer_zone_trace_floor_stats_log(&floor_trace_stats);
            break;
        }

        case 3: /* Clip setter */
            /* No additional data consumed in polyloop
             * (clipping is done from ListOfGraphRooms, not here) */
            break;

        case 4: /* Object (sprite) */
        {
            /* Amiga ObjDraw clip mode:
             *   <1 = before water, ==1 = after water, >1 = full room. */
            int16_t obj_clip_mode = rd16(ptr);
            ptr += 2;

            int32_t obj_top = zone_roof;
            int32_t obj_bot = zone_floor;
            if (obj_clip_mode < 1) {
                obj_top = before_wat_top;
                obj_bot = before_wat_bot;
            } else if (obj_clip_mode == 1) {
                obj_top = after_wat_top;
                obj_bot = after_wat_bot;
            }
            if (obj_top > obj_bot) {
                int32_t t = obj_top;
                obj_top = obj_bot;
                obj_bot = t;
            }
            int32_t zone_upper_gfx = rd32(level->zone_graph_adds + zone_id * 8 + 4);
            int is_multi_floor = (zone_upper_gfx > 0) &&
                                 (level->graphics_byte_count == 0 ||
                                  ((size_t)zone_upper_gfx + 2u <= level->graphics_byte_count));
            int ignore_sky_top_clip = (zone_open_sky && obj_top == zone_roof) ? 1 : 0;
            draw_zone_objects_ctx(ctx, state, zone_id, obj_top, obj_bot,
                                  is_multi_floor ? use_upper : -1,
                                  ignore_sky_top_clip);
            break;
        }

        case 5: /* Arc (curved wall) */
        {
            /* Arc entry: 28 bytes of data after type word.
             * Translated from WallRoutine3.ChipMem.s CurveDraw (lines 498-538):
             *   center_pt(2) + edge_pt(2) + bitmap_start(2) + bitmap_end(2) +
             *   angle(2) + subdivide_idx(2) + walltiles_offset(4) +
             *   basebright(2) + brightmult(2) + topofwall(4) + botofwall(4) = 28
             */
            int16_t center_pt = rd16(ptr + 0);
            int16_t edge_pt   = rd16(ptr + 2);
            int16_t bmp_start = rd16(ptr + 4);
            int16_t bmp_end   = rd16(ptr + 6);
            /* int16_t arc_angle = rd16(ptr + 8); */
            int16_t subdiv_idx = rd16(ptr + 10);
            int32_t tex_offset = rd32(ptr + 12);
            int16_t base_bright = rd16(ptr + 16);
            /* int16_t bright_mult = rd16(ptr + 18); */
            int32_t topwall = rd32(ptr + 20);
            int32_t botwall = rd32(ptr + 24);
            
            topwall -= y_off;
            botwall -= y_off;
            
            /* Subdivide lookup: index -> (shift, count) */
            static const int subdiv_counts[] = { 4, 8, 16, 32, 64 };
            int num_segments = 4;
            if (subdiv_idx >= 0 && subdiv_idx < 5) {
                num_segments = subdiv_counts[subdiv_idx];
            }
            
            /* Get center and edge in rotated space */
            if (center_pt >= 0 && center_pt < MAX_POINTS &&
                edge_pt >= 0 && edge_pt < MAX_POINTS)
            {
                int32_t cx = r->rotated[center_pt].x;
                int32_t cz = r->rotated[center_pt].z;
                int32_t ex = r->rotated[edge_pt].x;
                int32_t ez = r->rotated[edge_pt].z;
                
                /* Compute radius vector from center to edge */
                int32_t dx = ex - cx;
                int32_t dz = ez - cz;
                
                /* Get texture - tex_offset is byte offset into walltiles array */
                int16_t tex_id = (int16_t)(tex_offset / 4096); /* Approximate: each texture is 4K */
                const uint8_t *arc_tex = (tex_id >= 0 && tex_id < MAX_WALL_TILES) ? r->walltiles[tex_id] : NULL;
                
                /* Draw arc as series of wall segments */
                int32_t prev_x = ex;
                int32_t prev_z = ez;
                int32_t prev_t = bmp_start;
                
                for (int seg = 1; seg <= num_segments; seg++) {
                    /* Compute angle for this segment (0 to 2*PI over num_segments) */
                    int angle = (seg * 1024) / num_segments; /* 0-1024 represents 0-360 degrees */

                    /* Use game sine table (4096 entries, byte-indexed 0-8191 for 360 deg).
                     * Map 0-1024 arc steps to 0-8192 byte-index: multiply by 8.
                     * Divide table value (range approx -32767..32767) by 128 to get -256..255 scale. */
                    int byte_angle = angle << 3;
                    int32_t s = sin_lookup(byte_angle) >> 7;
                    int32_t c = cos_lookup(byte_angle) >> 7;

                    /* Rotate radius vector by angle */
                    int32_t rx = (dx * c - dz * s) / 256;
                    int32_t rz = (dx * s + dz * c) / 256;
                    
                    int32_t new_x = (cx + rx);
                    int32_t new_z = cz + rz;
                    int32_t new_t = bmp_start + ((bmp_end - bmp_start) * seg / num_segments);
                    
                    /* Amiga stream order: draw arc segment immediately */
                    if (new_z > 0 && prev_z > 0) {
                        int16_t wall_ht = (int16_t)((botwall - topwall) >> 8);
                        if (wall_ht < 1) wall_ht = 1;
                        if (tex_id >= 0 && tex_id < MAX_WALL_TILES)
                            ctx->cur_wall_pal = r->wall_palettes[tex_id];
                        else
                            ctx->cur_wall_pal = NULL;
                        renderer_draw_wall_ctx(ctx, prev_x, prev_z,
                                               new_x, new_z,-1,-1,
                                               (int16_t)(topwall >> 8), (int16_t)(botwall >> 8),
                                               arc_tex, (int16_t)prev_t, (int16_t)new_t,
                                               base_bright, base_bright, 63, 6, 255,
                                               0, 0, tex_id, (int32_t)wall_ht * 65536, 64);
                    }
                    
                    prev_x = new_x;
                    prev_z = new_z;
                    prev_t = new_t;
                }
            }
            
            ptr += 28;
            break;
        }

        case 6: /* Light beam */
        {
            /* Light beams: 4 bytes of data after type word.
             * Translated from AB3DI.s LightDraw (lines 4364-4365):
             *   point1(2) + point2(2) = 4 bytes */
            ptr += 4;
            break;
        }

        case 12: /* Backdrop */
        {
            /* putinbackdrop - no extra stream data.
             * Sky synthesis is geometry-driven: add only where floor polygons have no matching roof. */
            break;
        }

        default:
            /* Unknown type - skip nothing (type word already consumed) */
            break;
        }
#ifdef AB3D_AMIGA
        if(amiga_entry_start) {
            if(entry_type==0 || entry_type==13 || entry_type==5 || entry_type==6)
                amiga_profile_stage(AMIGA_STAGE_WALL,amiga_entry_start);
            else if(entry_type==4)amiga_profile_stage(AMIGA_STAGE_OBJECT,amiga_entry_start);
            else if(entry_type==1 || entry_type==2 || (entry_type>=7 && entry_type<=11))
                amiga_profile_stage(AMIGA_STAGE_FLOOR,amiga_entry_start);
            if(entry_type==7)amiga_profile_stage(AMIGA_STAGE_WATER,amiga_entry_start);
        }
#endif
        stream_entry_index++;
        }

#ifdef AB3D_AMIGA
        if(scene_capture.entry)amiga_scene_finish(ctx,&scene_capture);
#endif
        if (fallback_object_pass) {
            int ignore_sky_top_clip = zone_open_sky;
            draw_zone_objects_ctx(ctx, state, zone_id, zone_roof, zone_floor,
                                  is_multi_floor_zone ? (use_upper ? 1 : 0) : -1,
                                  ignore_sky_top_clip);
        }

        ctx->update_column_clip = prev_update_column_clip;
    }
}

void renderer_draw_zone(GameState *state, int16_t zone_id, int use_upper)
{
    RenderSliceContext ctx;
    render_slice_context_init(&ctx, g_renderer.left_clip, g_renderer.right_clip,
                              g_renderer.top_clip, g_renderer.bot_clip);
    ctx.wall_top_clip = g_renderer.wall_top_clip;
    ctx.wall_bot_clip = g_renderer.wall_bot_clip;
    renderer_draw_zone_backdrop_section_ctx(&ctx, state, zone_id, use_upper);
    renderer_draw_zone_ctx(&ctx, state, zone_id, use_upper);
}

static int renderer_compute_zone_clip_span(GameState *state, int16_t zone_id,
                                           uint32_t frame_idx, int trace_clip,
                                           int16_t *out_left_px, int16_t *out_right_px)
{
    const uint8_t *lgr_entry = renderer_find_lgr_entry_for_zone(state, zone_id, NULL, NULL);

    return renderer_compute_zone_clip_span_from_lgr_entry(state, zone_id, lgr_entry,
                                                          frame_idx, trace_clip,
                                                          out_left_px, out_right_px);
}

#ifdef AB3D_AMIGA
static int32_t amiga_portal_bounds[2][MAX_POINTS];
static uint32_t amiga_portal_stamp[2][MAX_POINTS];
static uint32_t amiga_portal_generation=1;

static int renderer_amiga_portal_bound(GameState *state, int pt, int right,
                                      int num_points,const uint8_t *connect)
{
    if(amiga_portal_stamp[right][pt]==amiga_portal_generation)return amiga_portal_bounds[right][pt];
    RendererState *r=&g_renderer;
    int bound=right?r->width:0;
    if(renderer_ensure_level_point_rotated(state,pt)) {
        const RotatedPoint *point=&r->rotated[pt];
        int cpt=connect?rd16(connect+pt*4+(right?0:2)):-1;
        bool connected=cpt>=0 && cpt<num_points;
        if(point->z>0) {
            int sx=project_level_point_x_wide(pt);
            if(!connected ||
               (renderer_ensure_level_point_rotated(state,cpt) &&
                (right?project_level_point_x_wide(cpt)>=sx:project_level_point_x_wide(cpt)<=sx)))
                bound=sx+right;
        } else if(connected && renderer_ensure_level_point_rotated(state,cpt)) {
            const RotatedPoint *other=&r->rotated[cpt];
            int32_t dz=other->z-point->z;
            if(other->z>0 && dz>0) {
                int32_t clip_x=point->x+(int32_t)renderer_divide_i64_i32(
                    (int64_t)(other->x-point->x)*(ROT_Z_FROM_INT(1)-point->z),dz);
                bound=project_x_to_pixels(clip_x,ROT_Z_FROM_INT(1))+right;
            }
        }
    }
    amiga_portal_bounds[right][pt]=bound;
    amiga_portal_stamp[right][pt]=amiga_portal_generation;
    return bound;
}
#endif

static int renderer_compute_zone_clip_span_from_lgr_entry(GameState *state, int16_t zone_id,
                                                          const uint8_t *lgr_entry,
                                                          uint32_t frame_idx, int trace_clip,
                                                          int16_t *out_left_px, int16_t *out_right_px)
{
    RendererState *r = &g_renderer;
    if (!state || !out_left_px || !out_right_px) return 0;

    if (!state->level.clips) return 0;

    if (!lgr_entry) {
        if (trace_clip) {
            printf("[CLIP][frame %u] zone=%d SKIP not_in_lgr\n",
                   (unsigned)frame_idx, (int)zone_id);
        }
        return 0;
    }

    int left_clip_px = 0;
    int right_clip_px = g_renderer.width;
    int num_level_points = level_point_count(&state->level);
    if (num_level_points > MAX_POINTS) num_level_points = MAX_POINTS;
    size_t clip_word_count = 0;
    if (state->level.clips && state->level.connect_table &&
        state->level.connect_table >= state->level.clips) {
        clip_word_count = (size_t)(state->level.connect_table - state->level.clips) / 2u;
    }
    int16_t clip_off = rd16(lgr_entry + 2);
    if (trace_clip) {
        printf("[CLIP][frame %u] zone=%d clip_off=%d\n",
               (unsigned)frame_idx, (int)zone_id, (int)clip_off);
    }

    if (clip_off >= 0) {
        const uint8_t *connect_table = state->level.connect_table;
        if (clip_word_count > 0 && (size_t)clip_off >= clip_word_count) {
            if (trace_clip) {
                printf("[CLIP][frame %u] zone=%d clip_off=%d out_of_range max=%zu\n",
                       (unsigned)frame_idx, (int)zone_id, (int)clip_off, clip_word_count);
            }
            clip_off = -1;
        }
        const uint8_t *clip_ptr = (clip_off >= 0) ? (state->level.clips + clip_off * 2) : NULL;

        int invalid_clip = 0;
        int guard = 0;

        /* --- Left clip boundary points --- */
        while (clip_ptr && rd16(clip_ptr) >= 0) {
            if (++guard > 1024) { invalid_clip = 1; break; }
            if (clip_word_count > 0) {
                size_t clip_idx = (size_t)(clip_ptr - state->level.clips) / 2u;
                if (clip_idx >= clip_word_count) { invalid_clip = 1; break; }
            }
            int16_t pt = rd16(clip_ptr);
            clip_ptr += 2;
            if (pt < 0 || pt >= num_level_points) continue;
#ifdef AB3D_AMIGA
            if(!trace_clip && g_dos_level_projection_active) {
                int bound=renderer_amiga_portal_bound(state,pt,0,num_level_points,connect_table);
                if(bound>left_clip_px)left_clip_px=bound;
                continue;
            }
#endif
            if (!renderer_ensure_level_point_rotated(state, pt)) {
                if (trace_clip) {
                    printf("[CLIP][frame %u] zone=%d left pt=%d rotate_failed\n",
                           (unsigned)frame_idx, (int)zone_id, (int)pt);
                }
                continue;
            }
            int32_t pz = r->rotated[pt].z;
            if (pz > 0) {
                int sxpx = (int)project_level_point_x_wide(pt);
                int allow = 1;
                if (connect_table) {
                    int16_t cpt = rd16(connect_table + (size_t)pt * 4u + 2u);
                    if (cpt >= 0 && cpt < num_level_points) {
                        if (!renderer_ensure_level_point_rotated(state, cpt)) {
                            if (trace_clip) {
                                printf("[CLIP][frame %u] zone=%d left pt=%d cpt=%d rotate_failed\n",
                                       (unsigned)frame_idx, (int)zone_id, (int)pt, (int)cpt);
                            }
                            allow = 0;
                        }
                    }
                    if (allow && cpt >= 0 && cpt < num_level_points) {
                        int csxpx = (int)project_level_point_x_wide(cpt);
                        if (csxpx > sxpx) allow = 0;
                    } else if (trace_clip) {
                        printf("[CLIP][frame %u] zone=%d left pt=%d bad cpt=%d\n",
                               (unsigned)frame_idx, (int)zone_id, (int)pt, (int)cpt);
                    }
                }
                if (allow && sxpx > left_clip_px) {
                    left_clip_px = sxpx;
                }
            } else if (connect_table) {
                /* Portal vertex behind camera — clip edge to near plane for a tighter bound. */
                int16_t cpt = rd16(connect_table + (size_t)pt * 4u + 2u);
                if (cpt >= 0 && cpt < num_level_points &&
                    renderer_ensure_level_point_rotated(state, cpt)) {
                    int32_t cz = r->rotated[cpt].z;
                    if (cz > 0) {
                        int32_t dz = cz - pz;
                        if (dz > 0) {
                            int32_t clip_x = r->rotated[pt].x +
                                (int32_t)((int64_t)(r->rotated[cpt].x - r->rotated[pt].x) * (ROT_Z_FROM_INT(1) - pz) / dz);
                            int sxpx = project_x_to_pixels(clip_x, ROT_Z_FROM_INT(1));
                            if (sxpx > left_clip_px)
                                left_clip_px = sxpx;
                        }
                    }
                }
            }
        }
        if (invalid_clip) {
            if (trace_clip) {
                printf("[CLIP][frame %u] zone=%d invalid left clip sequence; fallback full span\n",
                       (unsigned)frame_idx, (int)zone_id);
            }
            left_clip_px = 0;
            right_clip_px = g_renderer.width;
            clip_ptr = NULL;
        } else if (clip_ptr) {
            clip_ptr += 2;
        }

        /* --- Right clip boundary points --- */
        while (clip_ptr && rd16(clip_ptr) >= 0) {
            if (++guard > 2048) { invalid_clip = 1; break; }
            if (clip_word_count > 0) {
                size_t clip_idx = (size_t)(clip_ptr - state->level.clips) / 2u;
                if (clip_idx >= clip_word_count) { invalid_clip = 1; break; }
            }
            int16_t pt = rd16(clip_ptr);
            clip_ptr += 2;
            if (pt < 0 || pt >= num_level_points) continue;
#ifdef AB3D_AMIGA
            if(!trace_clip && g_dos_level_projection_active) {
                int bound=renderer_amiga_portal_bound(state,pt,1,num_level_points,connect_table);
                if(bound<right_clip_px)right_clip_px=bound;
                continue;
            }
#endif
            if (!renderer_ensure_level_point_rotated(state, pt)) {
                if (trace_clip) {
                    printf("[CLIP][frame %u] zone=%d right pt=%d rotate_failed\n",
                           (unsigned)frame_idx, (int)zone_id, (int)pt);
                }
                continue;
            }
            int32_t pz = r->rotated[pt].z;
            if (pz > 0) {
                int sxpx = (int)project_level_point_x_wide(pt);
                int allow = 1;
                if (connect_table) {
                    int16_t cpt = rd16(connect_table + (size_t)pt * 4u);
                    if (cpt >= 0 && cpt < num_level_points) {
                        if (!renderer_ensure_level_point_rotated(state, cpt)) {
                            if (trace_clip) {
                                printf("[CLIP][frame %u] zone=%d right pt=%d cpt=%d rotate_failed\n",
                                       (unsigned)frame_idx, (int)zone_id, (int)pt, (int)cpt);
                            }
                            allow = 0;
                        }
                    }
                    if (allow && cpt >= 0 && cpt < num_level_points) {
                        int csxpx = (int)project_level_point_x_wide(cpt);
                        if (csxpx < sxpx) allow = 0;
                    } else if (trace_clip) {
                        printf("[CLIP][frame %u] zone=%d right pt=%d bad cpt=%d\n",
                               (unsigned)frame_idx, (int)zone_id, (int)pt, (int)cpt);
                    }
                }
                if (allow && sxpx < right_clip_px) {
                    /* Bounds are already in render pixels; keep right edge as a 1px-exclusive bound. */
                    right_clip_px = sxpx + 1;
                }
            } else if (connect_table) {
                /* Portal vertex behind camera — clip edge to near plane for a tighter bound. */
                int16_t cpt = rd16(connect_table + (size_t)pt * 4u);
                if (cpt >= 0 && cpt < num_level_points &&
                    renderer_ensure_level_point_rotated(state, cpt)) {
                    int32_t cz = r->rotated[cpt].z;
                    if (cz > 0) {
                        int32_t dz = cz - pz;
                        if (dz > 0) {
                            int32_t clip_x = r->rotated[pt].x +
                                (int32_t)((int64_t)(r->rotated[cpt].x - r->rotated[pt].x) * (ROT_Z_FROM_INT(1) - pz) / dz);
                            int sxpx = project_x_to_pixels(clip_x, ROT_Z_FROM_INT(1));
                            int sxpx_r = sxpx + 1;
                            if (sxpx_r < right_clip_px)
                                right_clip_px = sxpx_r;
                        }
                    }
                }
            }
        }
        if (invalid_clip && trace_clip) {
            printf("[CLIP][frame %u] zone=%d invalid right clip sequence; fallback full span\n",
                   (unsigned)frame_idx, (int)zone_id);
        }
        if (invalid_clip) {
            left_clip_px = 0;
            right_clip_px = g_renderer.width;
        }
    }

    if (left_clip_px >= g_renderer.width || right_clip_px <= 0 || left_clip_px >= right_clip_px) {
        if (trace_clip) {
            printf("[CLIP][frame %u] zone=%d SKIP invalid lpx=%d rpx=%d\n",
                   (unsigned)frame_idx, (int)zone_id, left_clip_px, right_clip_px);
        }
        return 0;
    }

    if (left_clip_px < 0) left_clip_px = 0;
    if (right_clip_px > g_renderer.width) right_clip_px = g_renderer.width;

    *out_left_px = (int16_t)left_clip_px;
    *out_right_px = (int16_t)right_clip_px;

    if (trace_clip) {
        printf("[CLIP][frame %u] zone=%d prepass_clip_px=[%d,%d)\n",
               (unsigned)frame_idx, (int)zone_id, left_clip_px, right_clip_px);
    }
    return 1;
}

static void renderer_build_world_zone_prepass(GameState *state, uint32_t frame_idx,
                                              int trace_clip, RendererWorldZonePrepass *out)
{
    if (!out) return;
#ifdef AB3D_AMIGA
    out->count=0;
    /* Debug traces include invalid-room fields, so keep their zero values.
     * Ordinary drawing only reads rooms whose valid bit was set below. */
    if(trace_clip || g_renderer_zone_trace_active)memset(out,0,sizeof *out);
#else
    memset(out, 0, sizeof(*out));
#endif
    memset(out->index_by_zone_id, 0xFF, sizeof(out->index_by_zone_id));
    if (!state) return;

    PlayerState *view_plr = (state->mode == MODE_SLAVE) ? &state->plr2 : &state->plr1;
#ifdef AB3D_AMIGA
    const uint8_t **lgr_entry_by_zone=amiga_lgr_entries;
    if(!state->view_list_of_graph_rooms || amiga_lgr_source!=state->view_list_of_graph_rooms || amiga_lgr_level!=state->level.data) {
        renderer_build_lgr_first_entry_lookup(state,lgr_entry_by_zone);
        amiga_lgr_source=state->view_list_of_graph_rooms;amiga_lgr_level=state->level.data;
    }
#else
    const uint8_t *lgr_entry_by_zone[RENDERER_MAX_ZONE_ORDER];
    renderer_build_lgr_first_entry_lookup(state, lgr_entry_by_zone);
#endif

    int count = state->zone_order_count;
    if (count < 0) count = 0;
    if (count > RENDERER_MAX_ZONE_ORDER) count = RENDERER_MAX_ZONE_ORDER;
    out->count = count;
#ifdef AB3D_AMIGA
    memset(out->valid,0,count*sizeof out->valid[0]);
#endif

    for (int i = 0; i < count; i++) {
        int16_t zone_id = state->zone_order_zones[i];
        out->zone_ids[i] = zone_id;
        if (zone_id < 0) continue;

        int16_t left_px = 0;
        int16_t right_px = (int16_t)g_renderer.width;
        const uint8_t *lgr_entry = NULL;
        int have_clip = 0;
        if ((uint16_t)zone_id < RENDERER_MAX_ZONE_ORDER) {
            lgr_entry = lgr_entry_by_zone[(uint16_t)zone_id];
        }
        if (lgr_entry) {
            have_clip = renderer_compute_zone_clip_span_from_lgr_entry(state, zone_id, lgr_entry,
                                                                       frame_idx, trace_clip,
                                                                       &left_px, &right_px);
        } else {
            have_clip = renderer_compute_zone_clip_span(state, zone_id, frame_idx, trace_clip,
                                                        &left_px, &right_px);
        }
        if (have_clip) {
            RendererZoneSectionClip lower_clip;
            RendererZoneSectionClip upper_clip;
            RendererZoneSectionClip full_clip = renderer_make_zone_section_clip_full(g_renderer.height);
            uint8_t draw_upper_first = 0;
            renderer_build_zone_section_clips(state, zone_id,
                                              &lower_clip, &upper_clip,
                                              &draw_upper_first);

            {
                int clip_width = (int)right_px - (int)left_px;
                int disable_flat_section_clip = 0;
                if (level_same_draw_room(&state->level, zone_id, view_plr->zone)) {
                    disable_flat_section_clip = 1;
                } else if (clip_width > ((g_renderer.width * 3) / 4)) {
                    disable_flat_section_clip = 1;
                }
                if (disable_flat_section_clip) {
                    if (lower_clip.valid) lower_clip = full_clip;
                    if (upper_clip.valid) upper_clip = full_clip;
                }
            }

            out->lower_clip[i] = lower_clip;
            out->upper_clip[i] = upper_clip;
            out->draw_upper_first[i] = draw_upper_first;
            if (lower_clip.valid || upper_clip.valid) {
                out->valid[i] = 1;
                out->left_px[i] = left_px;
                out->right_px[i] = right_px;
                if ((uint16_t)zone_id < RENDERER_MAX_ZONE_ORDER &&
                    out->index_by_zone_id[(uint16_t)zone_id] < 0) {
                    out->index_by_zone_id[(uint16_t)zone_id] = (int16_t)i;
                }
            }
        }
    }
}

static void renderer_draw_world_slice(GameState *state,
                                      const RendererWorldZonePrepass *zone_prepass,
                                      int16_t col_start, int16_t col_end,
                                      uint32_t frame_idx, int trace_clip,
                                      int automap_stage_slot,
                                      int8_t *out_fill_screen_water,
                                      RendererWorkloadStats *out_workload_stats)
{
    RenderSliceContext frame_ctx;
    int16_t *viewer_floor_occlude_top = NULL;
    int have_viewer_floor_occlude = 0;
    if (out_workload_stats) renderer_workload_stats_reset(out_workload_stats);
    if (!state || !zone_prepass || col_start >= col_end) {
        if (out_fill_screen_water) *out_fill_screen_water = 0;
        return;
    }

    int w = g_renderer.width;
    int h = g_renderer.height;
    if (w <= 0 || h <= 0) {
        if (out_fill_screen_water) *out_fill_screen_water = 0;
        return;
    }

    int cs = (int)col_start;
    int ce = (int)col_end;
    if (cs < 0) cs = 0;
    if (ce > w) ce = w;
    if (cs >= ce) {
        if (out_fill_screen_water) *out_fill_screen_water = 0;
        return;
    }

    int16_t strip_top = 0;
    int16_t strip_bot = (int16_t)(h - 1);

    render_slice_context_init(&frame_ctx, (int16_t)cs, (int16_t)ce, strip_top, strip_bot);
    frame_ctx.automap_stage_slot = (int16_t)automap_stage_slot;
    frame_ctx.zone_prepass = zone_prepass;
    /* Column strips assign disjoint x ranges to workers; single-threaded full-width is one worker. */
    frame_ctx.update_column_clip = 1;
    PlayerState *plr = (state->mode == MODE_SLAVE) ? &state->plr2 : &state->plr1;
    const int trace_zone = (g_renderer_zone_trace_active && cs == 0 && ce == w) ? 1 : 0;

    uint64_t occlude_start = frame_ctx.profile_collect_stats ? SDL_GetPerformanceCounter() : 0;
#ifdef AB3D_AMIGA
    uint64_t amiga_occlude_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
#endif
    viewer_floor_occlude_top = renderer_viewer_floor_occlude_get_scratch(w);
    if (viewer_floor_occlude_top) {
        have_viewer_floor_occlude = renderer_build_viewer_split_floor_occluder(state, plr->zone,
                                                                               (int16_t)cs, (int16_t)ce,
                                                                               viewer_floor_occlude_top);
    }
#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
    renderer_native_prepare_occlude_blocks(have_viewer_floor_occlude?viewer_floor_occlude_top:NULL,cs,ce);
#endif
#ifdef AB3D_AMIGA
    if(amiga_occlude_start)amiga_profile_stage(AMIGA_STAGE_OCCLUDER,amiga_occlude_start);
#endif

    if (frame_ctx.profile_collect_stats)
        frame_ctx.workload_stats.ticks_occluder += SDL_GetPerformanceCounter() - occlude_start;
    int zone_count = zone_prepass->count;
    if (zone_count < 0) zone_count = 0;
    if (zone_count > RENDERER_MAX_ZONE_ORDER) zone_count = RENDERER_MAX_ZONE_ORDER;

#ifdef AB3D_AMIGA
    renderer_amiga_prepare_motion_zones(&state->level);
    renderer_amiga_scene_frame();
    uint64_t amiga_backdrop_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
    amiga_sky_collect_spans=w==320 && h<=256 && s_sky_pixels && s_sky_mode==0 &&
        !g_pick_capture_active && !g_renderer_rgb_raster_expand && !RENDER_TAGS_ENABLED;
    if(amiga_sky_collect_spans)memset(amiga_sky_span_counts,0,h);
#endif
    for (int i = zone_count - 1; i >= 0; i--) {
        int16_t zone_id = zone_prepass->zone_ids[i];
        if (zone_id < 0 || !zone_prepass->valid[i]) continue;
        {
            int zs = level_zone_slot_count(&state->level);
            if (zone_id >= zs) continue;
            if (state->level.num_zone_graph_entries > 0 && zone_id >= state->level.num_zone_graph_entries)
                continue;
        }

        int left_clip_px = (int)zone_prepass->left_px[i];
        int right_clip_px = (int)zone_prepass->right_px[i];
        if (left_clip_px < 0) left_clip_px = 0;
        if (right_clip_px > w) right_clip_px = w;
        if (left_clip_px < cs) left_clip_px = cs;
        if (right_clip_px > ce) right_clip_px = ce;
        if (left_clip_px >= right_clip_px) {
            continue;
        }

        render_slice_context_reset(&frame_ctx, (int16_t)left_clip_px, (int16_t)right_clip_px,
                                   strip_top, strip_bot);
        frame_ctx.left_clip = (int16_t)left_clip_px;
        frame_ctx.right_clip = (int16_t)right_clip_px;

        {
            const RendererZoneSectionClip *lower_clip = &zone_prepass->lower_clip[i];
            const RendererZoneSectionClip *upper_clip = &zone_prepass->upper_clip[i];
            int zone_upper_first = zone_prepass->draw_upper_first[i] ? 1 : 0;

            if (zone_upper_first) {
                if (upper_clip->valid) {
                    renderer_apply_zone_section_clip(&frame_ctx, upper_clip);
                    renderer_draw_zone_backdrop_section_ctx(&frame_ctx, state, zone_id, 1);
                }
                if (lower_clip->valid) {
                    renderer_apply_zone_section_clip(&frame_ctx, lower_clip);
                    renderer_draw_zone_backdrop_section_ctx(&frame_ctx, state, zone_id, 0);
                }
            } else {
                if (lower_clip->valid) {
                    renderer_apply_zone_section_clip(&frame_ctx, lower_clip);
                    renderer_draw_zone_backdrop_section_ctx(&frame_ctx, state, zone_id, 0);
                }
                if (upper_clip->valid) {
                    renderer_apply_zone_section_clip(&frame_ctx, upper_clip);
                    renderer_draw_zone_backdrop_section_ctx(&frame_ctx, state, zone_id, 1);
                }
            }
        }
    }

#ifdef AB3D_AMIGA
    if(amiga_sky_collect_spans) {
        amiga_sky_collect_spans=false;
        render_slice_context_reset(&frame_ctx,cs,ce,strip_top,strip_bot);
        uint64_t flush_start=frame_ctx.profile_collect_stats?SDL_GetPerformanceCounter():0;
        for(int y=0;y<h;++y)for(unsigned i=0;i<amiga_sky_span_counts[y];++i) {
            const AmigaSkySpan *span=&amiga_sky_spans[y][i];
            renderer_draw_sky_ceiling_span_ctx(&frame_ctx,y,span->left,span->right);
        }
        if(flush_start)frame_ctx.workload_stats.ticks_backdrop+=SDL_GetPerformanceCounter()-flush_start;
    }
    if(amiga_backdrop_start)amiga_profile_stage(AMIGA_STAGE_BACKDROP,amiga_backdrop_start);
#endif
    for (int i = zone_count - 1; i >= 0; i--) {
        int16_t zone_id = zone_prepass->zone_ids[i];
        if (zone_id < 0 || !zone_prepass->valid[i]) continue;
        {
            int zs = level_zone_slot_count(&state->level);
            if (zone_id >= zs) continue;
            if (state->level.num_zone_graph_entries > 0 && zone_id >= state->level.num_zone_graph_entries)
                continue;
        }

        int left_clip_px = (int)zone_prepass->left_px[i];
        int right_clip_px = (int)zone_prepass->right_px[i];
        if (left_clip_px < 0) left_clip_px = 0;
        if (right_clip_px > w) right_clip_px = w;
        if (left_clip_px < cs) left_clip_px = cs;
        if (right_clip_px > ce) right_clip_px = ce;
        if (left_clip_px >= right_clip_px) {
            continue;
        }

        render_slice_context_reset(&frame_ctx, (int16_t)left_clip_px, (int16_t)right_clip_px,
                                   strip_top, strip_bot);

        frame_ctx.left_clip = (int16_t)left_clip_px;
        frame_ctx.right_clip = (int16_t)right_clip_px;
        frame_ctx.foreground_floor_occlude_top =
            (have_viewer_floor_occlude && !level_same_draw_room(&state->level, zone_id, plr->zone)) ? viewer_floor_occlude_top : NULL;
#if defined(AB3D_AMIGA) || defined(AB3D_DOS)
        renderer_native_occlude_bounds(&frame_ctx);
#endif
        if (trace_clip) {
            printf("[CLIP][frame %u] zone=%d slice_clip_px=[%d,%d)\n",
                   (unsigned)frame_idx, (int)zone_id, left_clip_px, right_clip_px);
        }

        RendererWorkloadStats zone_before_stats;
        RendererWorkloadStats zone_delta_stats;
        uint64_t zone_t0 = 0;
        int zone_drew_upper = 0;
        int zone_drew_lower = 0;
        int zone_upper_first = 0;
        if (trace_zone) {
            zone_before_stats = frame_ctx.workload_stats;
            zone_t0 = SDL_GetPerformanceCounter();
        }

        {
            const RendererZoneSectionClip *lower_clip = &zone_prepass->lower_clip[i];
            const RendererZoneSectionClip *upper_clip = &zone_prepass->upper_clip[i];
            zone_upper_first = zone_prepass->draw_upper_first[i] ? 1 : 0;

            if (zone_upper_first) {
                if (upper_clip->valid) {
                    renderer_apply_zone_section_clip(&frame_ctx, upper_clip);
                    renderer_draw_zone_ctx(&frame_ctx, state, zone_id, 1);
                    zone_drew_upper = 1;
                }
                if (lower_clip->valid) {
                    renderer_apply_zone_section_clip(&frame_ctx, lower_clip);
                    renderer_draw_zone_ctx(&frame_ctx, state, zone_id, 0);
                    zone_drew_lower = 1;
                }
            } else {
                if (lower_clip->valid) {
                    renderer_apply_zone_section_clip(&frame_ctx, lower_clip);
                    renderer_draw_zone_ctx(&frame_ctx, state, zone_id, 0);
                    zone_drew_lower = 1;
                }
                if (upper_clip->valid) {
                    renderer_apply_zone_section_clip(&frame_ctx, upper_clip);
                    renderer_draw_zone_ctx(&frame_ctx, state, zone_id, 1);
                    zone_drew_upper = 1;
                }
            }
        }
#ifdef AB3D_DOS
        audio_dos_pump();
#endif
        if (!zone_drew_lower && !zone_drew_upper) {
            continue;
        }
        if (trace_zone) {
            renderer_workload_stats_diff(&zone_delta_stats, &frame_ctx.workload_stats, &zone_before_stats);
            renderer_log_world_zone_draw(frame_idx, i, zone_id,
                                         left_clip_px, right_clip_px,
                                         zone_drew_lower, zone_drew_upper, zone_upper_first,
                                         SDL_GetPerformanceCounter() - zone_t0,
                                         &zone_delta_stats);
        }
    }

    if (trace_zone) fflush(stdout);

    if (out_fill_screen_water) *out_fill_screen_water = frame_ctx.fill_screen_water;
    if (out_workload_stats) *out_workload_stats = frame_ctx.workload_stats;
}

static void renderer_apply_underwater_tint_slice(int8_t fill_screen_water,
                                                  int16_t row_start, int16_t row_end,
                                                  int16_t col_start, int16_t col_end,
                                                  const uint32_t *src_rgb, const RendererPixel *src_cw,
                                                  uint32_t *dst_rgb, RendererPixel *dst_cw)
{
    if (fill_screen_water <= 0) return;
    if (!src_cw || !dst_cw || (g_renderer_rgb_raster_expand && (!src_rgb || !dst_rgb))) return;

    const int w = g_renderer.width;
    const int h = g_renderer.height;
    if (w <= 0 || h <= 0) return;

    int x0 = (int)col_start;
    int x1 = (int)col_end;
    if (x0 < 0) x0 = 0;
    if (x1 > w) x1 = w;
    if (x0 >= x1) return;

    int y0 = row_start;
    int y1 = row_end;
    if (y0 < 0) y0 = 0;
    if (y1 > h) y1 = h;
    if (y0 >= y1) return;

    /* AB3DI fillscrnwater: AND #$00FF on underwater copper color words.
     * At eye height the surface itself is now drawn; the original substitute
     * bottom-half mask would add a second tint for just one bob frame. */
#ifdef AB3D_AMIGA
    if(!g_renderer_rgb_raster_expand && src_cw==dst_cw) {
        /* RGB565PC stores the red mask in the low byte. Two adjacent native
         * pixels can be masked with one longword operation. */
        const uint32_t mask=UINT32_C(0xff07ff07);
        for(int y=y0;y<y1;++y) {
            uint16_t *out=dst_cw+(size_t)y*w+x0;
            unsigned count=x1-x0;
            if((uintptr_t)out&2) { *out++ &= 0xff07; --count; }
            unsigned groups=count/16;
            if(groups) {
                --groups;
                __asm__ volatile("1: and.l %[mask],(%[out])+\n\t"
                    "and.l %[mask],(%[out])+\n\tand.l %[mask],(%[out])+\n\t"
                    "and.l %[mask],(%[out])+\n\tand.l %[mask],(%[out])+\n\t"
                    "and.l %[mask],(%[out])+\n\tand.l %[mask],(%[out])+\n\t"
                    "and.l %[mask],(%[out])+\n\tdbra %[groups],1b"
                    : [out] "+&a"(out),[groups] "+&d"(groups):[mask] "d"(mask):"cc","memory");
            }
            for(unsigned tail=count&15;tail;--tail)*out++ &= 0xff07;
        }
        return;
    }
#elif defined(AB3D_DOS)
    if(!g_renderer_rgb_raster_expand && src_cw==dst_cw) {
#ifdef AB3D_DOS_INDEXED
        RendererPixel tint[256];
        for(unsigned i=0;i<256;++i)tint[i]=renderer_pixel_without_red(i);
        for(int y=y0;y<y1;++y) {
            RendererPixel *out=dst_cw+(size_t)y*w+x0;
            for(int x=x0;x<x1;++x,++out)*out=tint[*out];
        }
#else
        /* The native red mask is identical in both halves of a dword. */
        for(int y=y0;y<y1;++y) {
            RendererPixel *out=dst_cw+(size_t)y*w+x0;
            unsigned count=x1-x0;
            if((uintptr_t)out&2) { *out++ &= 0x07ff; --count; }
            unsigned groups=count/8;
            if(groups) {
                __asm__ volatile("1: andl $0x07ff07ff,(%[out])\n\t"
                    "andl $0x07ff07ff,4(%[out])\n\t"
                    "andl $0x07ff07ff,8(%[out])\n\t"
                    "andl $0x07ff07ff,12(%[out])\n\t"
                    "addl $16,%[out]\n\tdecl %[groups]\n\tjnz 1b"
                    : [out] "+&r"(out),[groups] "+&r"(groups)::"cc","memory");
            }
            for(unsigned tail=count&7;tail;--tail)*out++ &= 0x07ff;
        }
#endif
        return;
    }
#endif


    for (int y = y0; y < y1; y++) {
        size_t row = (size_t)y * (size_t)w;
        for (int x = x0; x < x1; x++) {
            size_t i = row + (size_t)x;
            uint16_t c12 = renderer_pixel_without_red(renderer_cw_load_xy(src_cw, x, y, w, h));
            renderer_cw_store_xy(dst_cw, x, y, w, h, c12);
            if (g_renderer_rgb_raster_expand)
                dst_rgb[i] = renderer_pixel_to_argb(c12);
        }
    }
}

static void renderer_apply_underwater_tint(int8_t fill_screen_water)
{
    if (!g_renderer.cw_buffer || (g_renderer_rgb_raster_expand && !g_renderer.rgb_buffer)) return;
    renderer_apply_underwater_tint_slice(fill_screen_water,
                                         0, (int16_t)g_renderer.height,
                                         0, (int16_t)g_renderer.width,
                                         g_renderer.rgb_buffer, g_renderer.cw_buffer,
                                         g_renderer.rgb_buffer, g_renderer.cw_buffer);
}

/* -----------------------------------------------------------------------
 * DrawDisplay - Main rendering entry point
 *
 * Translated from AB3DI.s DrawDisplay (lines 3395-3693).
 *
 * This is called once per frame to render the entire 3D scene.
 * ----------------------------------------------------------------------- */
static void renderer_draw_display_impl(GameState *state)
{
    RendererState *r = &g_renderer;
    int pick_this_frame = (g_pick_capture_armed || g_debug_spill_visualize) ? 1 : 0;
    int zone_trace = 0;
    int trace_clip = 0;
    g_pick_capture_armed = 0;
    g_pick_capture_active = pick_this_frame;
    if (pick_this_frame) {
        if(!g_renderer_f2_pick_snapshot) {
            g_renderer_f2_pick_snapshot=malloc(sizeof(*g_renderer_f2_pick_snapshot));
            if(!g_renderer_f2_pick_snapshot){fprintf(stderr,"Cannot allocate picking diagnostic snapshot\n");exit(1);}
        }
        renderer_f2_pick_snapshot_clear(g_renderer_f2_pick_snapshot);
    }
    if (!r->cw_buffer) {
        g_renderer_zone_trace_active = 0;
        g_renderer_profile_collect_stats = 0;
        return;
    }
    if (!state) {
        g_renderer_zone_trace_active = 0;
        g_renderer_profile_collect_stats = 0;
        return;
    }
#ifdef AB3D_DOS_INDEXED
    /* Frontend/menu draws select their own palette. Establish world palette
     * ownership here as well as at level load, including returning from menus. */
    dos_palette_load(state->current_level);
#endif
#ifdef AB3D_AMIGA
    uint64_t amiga_setup_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
#endif
    int prof_on = renderer_profile_env_enabled() ? renderer_profile_enabled() : 0;
    uint64_t frame_perf_freq = 0;
    uint64_t t0 = 0;
    uint64_t t_after_setup = 0;
    uint64_t t_after_world = 0;
    uint64_t t_after_gun = 0;
    uint64_t t_after_tint = 0;
    uint64_t t_after_swap = 0;
    int world_workers = 0;
    int tint_workers = 0;
    int prepass_total_zones = 0;
    int prepass_valid_zones = 0;
    int prepass_clip_pixels = 0;
    int prepass_draw_zones = 0;
    int prepass_draw_lower = 0;
    int prepass_draw_upper = 0;
    int prepass_draw_order_count = 0;
    int16_t prepass_draw_order[RENDERER_MAX_ZONE_ORDER];
    RendererWorkloadStats world_workload_stats;
    renderer_workload_stats_reset(&world_workload_stats);
    if (prof_on || pick_this_frame) {
        frame_perf_freq = SDL_GetPerformanceFrequency();
        if (frame_perf_freq == 0) frame_perf_freq = 1;
        t0 = SDL_GetPerformanceCounter();
    }
    uint32_t frame_idx = g_render_frame_counter++;
    g_renderer_zone_trace_active = 0;
    g_renderer_profile_collect_stats = (prof_on || pick_this_frame) ? 1 : 0;
    automap_refresh_key_mask_cache_for_frame(&state->level, frame_idx);
    if (!automap_door_lookup_matches_level(&state->level)) {
        automap_door_lookup_ensure_for_level(&state->level);
    }

    /* 1. Projection setup.
     * Horizontal projection is height-relative to preserve the Amiga large-screen
     * source shape; wider targets add side view without stretching it. */
    int w = (r->width  > 0) ? r->width  : 1;
    int h = (r->height > 0) ? r->height : 1;
    if (state) g_proj_base_width = renderer_proj_effective_base_width_from_state(state);
    else g_proj_base_width = renderer_clamp_base_width(RENDER_DEFAULT_WIDTH);
#ifndef AB3D_NO_THREADS
    if (state) {
        int n = (int)state->cfg_render_threads_max;
        if (n < 0) n = 0;
        if (n > RENDERER_MAX_THREADS) n = RENDERER_MAX_THREADS;
        g_renderer_thread_max_workers = n;
    } else {
        g_renderer_thread_max_workers = 0;
    }
#endif

    /* Vertical scale per frame: same as (float)base / (640/h) but integer-only (avoid float
     * rounding that could make 100% vs 150% collapse to the same proj_y_scale after multiply). */
    {
        int32_t base_py = (int32_t)((int64_t)PROJ_Y_NUMERATOR / (int64_t)PROJ_Y_DENOM);
        r->proj_y_scale = (int32_t)(((int64_t)base_py * (int64_t)h) / 640);
        if (r->proj_y_scale < 1)
            r->proj_y_scale = 1;
    }

    /* ab3d.ini y_proj_scale: percent of computed proj_y_scale (100 = unchanged).
     * Floor/ceiling UV clamps must scale the same way: raw dist grows with proj_y_scale,
     * but pastfloorbright used fixed 30000/32000 caps tuned for 100% — without scaling
     * those caps, values over 100% saturate dist and break floor/ceiling perspective. */
    {
        int ypct = 100;
        if (state) {
            ypct = (int)state->cfg_y_proj_scale;
            if (ypct < 1) ypct = 1;
            r->proj_y_scale = (int32_t)(((int64_t)r->proj_y_scale * (int64_t)ypct + 50) / 100);
            if (r->proj_y_scale < 1)
                r->proj_y_scale = 1;
        }
        r->floor_uv_dist_max = (int32_t)(((int64_t)30000 * (int64_t)ypct + 50) / 100);
        r->floor_uv_dist_near = (int32_t)(((int64_t)32000 * (int64_t)ypct + 50) / 100);
    }
    renderer_floor_prepare_row_recip_table(h);

    /* 2. Setup view transform (from AB3DI.s DrawDisplay lines 3399-3438) */
    PlayerState *plr = (state->mode == MODE_SLAVE) ? &state->plr2 : &state->plr1;
    RendererInterpAlpha view_alpha = renderer_clamp_interp_alpha(state->obj_interp_alpha);
    int32_t view_xoff = renderer_interp_i32(plr->oldxoff, plr->xoff, view_alpha);
    int32_t view_zoff = renderer_interp_i32(plr->oldzoff, plr->zoff, view_alpha);
    int32_t view_yoff = renderer_interp_i32(plr->oldyoff, plr->yoff, view_alpha);
    int32_t view_look_y = state->cfg_mouse_look
        ? renderer_interp_i32((int32_t)plr->oldlook_y, (int32_t)plr->look_y, view_alpha)
        : 0;
    int16_t ang = renderer_interp_angle(plr->oldangpos, plr->angpos, view_alpha);
    int16_t sky_angpos = ang;
    r->sky_frame_angpos = sky_angpos;
    r->view_center_x = state->cfg_mouse_look ? (w / 2) : ((w * 47) / 96);
    {
        int64_t scaled = (int64_t)view_look_y * (int64_t)h;
        int look_px = (int)((scaled >= 0)
            ? ((scaled + RENDER_DEFAULT_HEIGHT / 2) / RENDER_DEFAULT_HEIGHT)
            : ((scaled - RENDER_DEFAULT_HEIGHT / 2) / RENDER_DEFAULT_HEIGHT));
        int center_y = h / 2 - look_px;
        if (center_y < 0) center_y = 0;
        if (center_y > h) center_y = h;
        r->view_center_y = center_y;
    }

    r->view_angpos = ang;
    r->sinval = sin_lookup(ang);
    r->cosval = cos_lookup(ang);

    /* Extract integer part of 16.16 fixed-point position for rendering.
     * On Amiga: .w operations on big-endian 32-bit values read the high word. */
    r->xoff = (int16_t)(view_xoff >> 16);
    r->zoff = (int16_t)(view_zoff >> 16);
    r->yoff = view_yoff;

    /* wallyoff = (yoff >> 8) + 224, masked to 0-255 */
    int32_t y_shifted = r->yoff >> 8;
    r->wallyoff = (int16_t)((y_shifted + 256 - 32) & 255);
    r->flooryoff = (int16_t)(y_shifted << 2);

    /* xoff34 = xoff * 3/4, zoff34 = zoff * 3/4 */
    r->xoff34 = (int16_t)((r->xoff * 3) >> 2);
    r->zoff34 = (int16_t)((r->zoff * 3) >> 2);

    /* xwobble from head bob */
    r->xwobble = 0; /* Would be set from plr->bob_frame */

    /* 3. Initialize column clipping (per-column top/bot/z for floor and sprite clipping) */
    {
        int16_t invalid_top = (int16_t)h;
        int16_t invalid_bot = -1;
        if (r->clip.top && r->clip.bot && r->clip.top2 && r->clip.bot2) {
            for (int i = 0; i < w; i++) {
                r->clip.top[i] = invalid_top;
                r->clip.bot[i] = invalid_bot;
                r->clip.top2[i] = invalid_top;
                r->clip.bot2[i] = invalid_bot;
            }
        }
        if (r->clip.z) memset(r->clip.z, 0, (size_t)w * sizeof(int32_t));
        if (r->clip.z2) memset(r->clip.z2, 0, (size_t)w * sizeof(int32_t));
    }
    if (pick_this_frame) {
        renderer_pick_clear_active_buffers();
    }
    if (g_debug_spill_visualize) {
        renderer_debug_spill_reset_sprite_rects();
    }

    {
        const int have_zone_state = (state && (state->zone_order_count > 0 || state->view_list_of_graph_rooms != NULL)) ? 1 : 0;
        const int have_zone_trace_state = (state && state->zone_order_count > 0 && state->view_list_of_graph_rooms != NULL) ? 1 : 0;
        const int trace_filters_match = have_zone_state ? renderer_trace_filters_match(state) : 0;
        if (have_zone_trace_state && g_renderer_zone_trace_requested) {
            zone_trace = 1;
            g_renderer_zone_trace_requested = 0;
            g_renderer_zone_trace_active = 1;
            g_renderer_zone_trace_frame_idx = frame_idx;
        } else if (have_zone_trace_state && trace_filters_match && renderer_peek_zone_trace_slot()) {
            zone_trace = 1;
            renderer_consume_zone_trace_slot();
            g_renderer_zone_trace_active = 1;
            g_renderer_zone_trace_frame_idx = frame_idx;
        }
        if (have_zone_trace_state && trace_filters_match && renderer_peek_clip_trace_slot()) {
            trace_clip = 1;
            renderer_consume_clip_trace_slot();
        }
        g_renderer_profile_collect_stats = (prof_on || zone_trace || pick_this_frame) ? 1 : 0;
        if (trace_clip) {
            printf("[CLIP][frame %u] begin\n", (unsigned)frame_idx);
        }
    }

#if !defined(AB3D_DOS) && !defined(AB3D_AMIGA)
    g_render_tags_active = g_pick_capture_active || g_renderer_profile_collect_stats ||
                           g_debug_floor_gouraud_only || g_debug_spill_visualize;
#endif

    /* 4. Rotate geometry */
    renderer_rotate_level_pts(state);
#ifdef AB3D_AMIGA
    if(!pick_this_frame && !g_debug_spill_visualize)renderer_amiga_rotate_live_objects(state);
    else renderer_rotate_object_pts(state);
#else
    renderer_rotate_object_pts(state);
#endif
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    memset(g_dos_billboard_geometry_valid, 0, sizeof(g_dos_billboard_geometry_valid));
#endif
#ifdef AB3D_AMIGA
    uint64_t billboard_index_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
#endif
    renderer_prepare_object_rooms(state);
#ifdef AB3D_AMIGA
    if(billboard_index_start)amiga_profile_stage(AMIGA_STAGE_BILLBOARD_INDEX,billboard_index_start);
#endif
#ifdef AB3D_DOS
    /* ObjDraw's camera/point rejects are shared by every room this frame.
     * Keep original object-slot order for equal-depth insertion ordering. */
    g_dos_draw_objects_active = 1;
    g_dos_level_projection_active = 1;
#elif defined(AB3D_AMIGA)
    g_dos_draw_objects_active = 1;
    g_dos_level_projection_active = 1;
    static int32_t floor_cache_height,floor_cache_width,floor_cache_scale;
    static int32_t floor_cache_near,floor_cache_max,floor_cache_cos,floor_cache_sin,
        floor_cache_center_x,floor_cache_base_width;
    if(!amiga_rotation_reused && ++amiga_portal_generation==0) {
        amiga_portal_generation=1;memset(amiga_portal_stamp,0,sizeof amiga_portal_stamp);
    }
    if(floor_cache_cos!=r->cosval || floor_cache_sin!=r->sinval ||
       floor_cache_center_x!=r->view_center_x || floor_cache_base_width!=g_proj_base_width ||
       floor_cache_height!=r->height || floor_cache_width!=r->width ||
       floor_cache_scale!=r->proj_y_scale ||
       floor_cache_near!=r->floor_uv_dist_near || floor_cache_max!=r->floor_uv_dist_max) {
        if(++amiga_floor_row_generation==0) {
            amiga_floor_row_generation=1;
            renderer_amiga_release_floor_rows();
        }
        floor_cache_height=r->height;
        floor_cache_width=r->width;
        floor_cache_scale=r->proj_y_scale;
        floor_cache_near=r->floor_uv_dist_near;
        floor_cache_max=r->floor_uv_dist_max;
        floor_cache_cos=r->cosval;floor_cache_sin=r->sinval;
        floor_cache_center_x=r->view_center_x;floor_cache_base_width=g_proj_base_width;
    }
    /* The per-plane key already includes the relative quantized Y
     * distance, and each scanline is indexed relative to the horizon.
     * Only rotation/projection changes invalidate its cached UV math.
     * Track usage separately so changed planes can still replace slots. */
    if(++amiga_floor_use_frame==0) {
        amiga_floor_use_frame=1;
        for(unsigned i=0;i<amiga_floor_row_slots;++i)amiga_floor_rows[i].last_used=0;
    }
    renderer_amiga_prepare_floor_rows(r->height);
    amiga_floor_cache_active=amiga_floor_row_storage!=NULL;
#endif
    RendererWorldZonePrepass world_zone_prepass;
    renderer_build_world_zone_prepass(state, frame_idx, trace_clip, &world_zone_prepass);
#ifdef AB3D_AMIGA
    if(prof_on || zone_trace || pick_this_frame) {
#endif
    prepass_total_zones = world_zone_prepass.count;
    if (prepass_total_zones < 0) prepass_total_zones = 0;
    if (prepass_total_zones > RENDERER_MAX_ZONE_ORDER) prepass_total_zones = RENDERER_MAX_ZONE_ORDER;
    for (int i = 0; i < prepass_total_zones; i++) {
        if (!world_zone_prepass.valid[i]) continue;
        prepass_valid_zones++;
        if (world_zone_prepass.lower_clip[i].valid) prepass_draw_lower++;
        if (world_zone_prepass.upper_clip[i].valid) prepass_draw_upper++;
        if (world_zone_prepass.lower_clip[i].valid || world_zone_prepass.upper_clip[i].valid) {
            prepass_draw_zones++;
            if (prepass_draw_order_count < RENDERER_MAX_ZONE_ORDER) {
                prepass_draw_order[prepass_draw_order_count++] = world_zone_prepass.zone_ids[i];
            }
        }
        {
            int wclip = (int)world_zone_prepass.right_px[i] - (int)world_zone_prepass.left_px[i];
            if (wclip > 0) prepass_clip_pixels += wclip;
        }
    }
#ifdef AB3D_AMIGA
    }
#endif
    if (zone_trace) {
        renderer_log_world_zone_prepass(state, &world_zone_prepass, frame_idx);
    }
    if (prof_on) t_after_setup = SDL_GetPerformanceCounter();
#ifdef AB3D_AMIGA
    if(amiga_setup_start)amiga_profile_stage(AMIGA_STAGE_SETUP,amiga_setup_start);
    uint64_t amiga_world_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
#endif

    automap_stage_reset_frame();

    int8_t fill_screen_water = 0;
    int used_threaded_world = 0;
#ifndef AB3D_NO_THREADS
    if (state->cfg_render_threads && !zone_trace && !pick_this_frame) {
        used_threaded_world = renderer_dispatch_threaded_world(state, &world_zone_prepass,
                                                               frame_idx, trace_clip,
                                                               &fill_screen_water,
                                                               &world_workload_stats);
        if (!used_threaded_world) {
            static int s_thread_unavailable_logged = 0;
            if (!s_thread_unavailable_logged) {
                printf("[RENDERER] threading requested but unavailable (cpu_count=%d, workers=%d)\n",
                       g_renderer_thread_pool.cpu_count, g_renderer_thread_pool.worker_count);
                s_thread_unavailable_logged = 1;
            }
        }
    }
#endif
    if (used_threaded_world) {
#ifndef AB3D_NO_THREADS
        world_workers = (g_prof_last_world_workers > 0) ? g_prof_last_world_workers : 0;
#endif
    }
    if (!used_threaded_world) {
        renderer_prefill_color_columns(0, g_renderer.width);
        renderer_clear(0);
        renderer_draw_world_slice(state, &world_zone_prepass,
                                  0, (int16_t)g_renderer.width,
                                  frame_idx, trace_clip,
                                  RENDERER_AUTOMAP_STAGE_MAIN_SLOT,
                                  &fill_screen_water, &world_workload_stats);
        world_workers = 1;
    }
    automap_commit_staged_walls(&state->level);
#ifdef AB3D_DOS
    g_dos_draw_objects_active = 0;
    g_dos_zone_order_state = NULL;
    g_dos_level_projection_active = 0;
#elif defined(AB3D_AMIGA)
    g_dos_draw_objects_active = 0;
    g_dos_level_projection_active = 0;
    amiga_floor_cache_active=false;
#endif
    g_renderer_object_index_state = NULL;
    if (prof_on) t_after_world = SDL_GetPerformanceCounter();
#ifdef AB3D_AMIGA
    if(amiga_world_start)amiga_profile_stage(AMIGA_STAGE_WORLD,amiga_world_start);
#endif

    int8_t tint_water = fill_screen_water;
    if (state && !state->cfg_post_tint)
        tint_water = 0;

    /* Keep the water state independent of cfg_post_tint: display and audio
     * both consume it; visual tint enablement is handled by each draw path. */
    g_renderer.last_fill_screen_water = fill_screen_water;

    if (g_debug_spill_visualize) {
        renderer_apply_spill_visualize_debug_overlay(&world_zone_prepass, frame_idx);
    }

    /* AB3DI.s DrawDisplay: DrawInGun precedes fillscrnwater's AND #$00FF.
     * Workers already drew their gun columns; GL owns its deferred weapon. */
    if (!used_threaded_world && state->cfg_weapon_draw && !s_weapon_post_gl_active) {
        renderer_draw_gun(state);
    }
    if (prof_on) t_after_gun = SDL_GetPerformanceCounter();

    /* Tint the completed world and weapon, or let GL apply the same mask. */
    int used_threaded_tint = 0;
    if (!s_weapon_post_gl_active && !s_gl_water_tint_post_active) {
#ifndef AB3D_NO_THREADS
        if (state->cfg_render_threads) {
            used_threaded_tint = renderer_dispatch_threaded_underwater_tint(tint_water);
        }
#endif
        if (!used_threaded_tint) {
#ifdef AB3D_AMIGA
            uint64_t water_tint_start=tint_water>0 && amiga_profile_active()?SDL_GetPerformanceCounter():0;
#endif
            renderer_apply_underwater_tint(tint_water);
#ifdef AB3D_AMIGA
            if(water_tint_start)amiga_profile_stage(AMIGA_STAGE_WATER_TINT,water_tint_start);
#endif
            tint_workers = (tint_water > 0) ? 1 : 0;
        } else {
#ifndef AB3D_NO_THREADS
            tint_workers = (g_prof_last_tint_workers > 0) ? g_prof_last_tint_workers : 0;
#endif
        }
    }
    if (prof_on) t_after_tint = SDL_GetPerformanceCounter();

    /* 8. Swap buffers (the just-drawn buffer becomes the display buffer) */
    /* Flush non-temporal store write-combine buffers before the display path reads cw_buffer. */
    AB3D_NT_STORE_FENCE();
    renderer_swap();
    g_pick_last_frame_valid = pick_this_frame;
    g_pick_capture_active = 0;

    uint64_t frame_end_counter = 0;
    double frame_ms = 0.0;
    if (prof_on || pick_this_frame) {
        frame_end_counter = SDL_GetPerformanceCounter();
        if (t0 > 0 && frame_end_counter >= t0) {
            frame_ms = ((double)(frame_end_counter - t0) * 1000.0) / (double)frame_perf_freq;
        }
    }

    if (pick_this_frame) {
        g_renderer_f2_pick_snapshot->valid = 1;
        g_renderer_f2_pick_snapshot->frame_idx = frame_idx;
        g_renderer_f2_pick_snapshot->width = w;
        g_renderer_f2_pick_snapshot->height = h;
        g_renderer_f2_pick_snapshot->frame_ms = frame_ms;
        g_renderer_f2_pick_snapshot->prepass_total_zones = prepass_total_zones;
        g_renderer_f2_pick_snapshot->prepass_valid_zones = prepass_valid_zones;
        g_renderer_f2_pick_snapshot->zones_drawn = prepass_draw_zones;
        g_renderer_f2_pick_snapshot->zones_drawn_lower = prepass_draw_lower;
        g_renderer_f2_pick_snapshot->zones_drawn_upper = prepass_draw_upper;
        g_renderer_f2_pick_snapshot->zone_draw_order_count = prepass_draw_order_count;
        if (prepass_draw_order_count > 0) {
            memcpy(g_renderer_f2_pick_snapshot->zone_draw_order,
                   prepass_draw_order,
                   (size_t)prepass_draw_order_count * sizeof(int16_t));
        }
        g_renderer_f2_pick_snapshot->workload = world_workload_stats;
    }

    /* Automap is drawn via SDL in display.c after the frame is composited. */
    if (prof_on) {
        RendererProfileState *ps = &g_renderer_profile;
        t_after_swap = frame_end_counter ? frame_end_counter : SDL_GetPerformanceCounter();
        ps->frames++;
        if (used_threaded_world) ps->threaded_world_frames++;
        if (used_threaded_tint) ps->threaded_tint_frames++;
        if (world_workers > 0) {
            ps->world_workers_total += (uint64_t)world_workers;
            ps->world_workers_samples++;
        }
        if (tint_workers > 0) {
            ps->tint_workers_total += (uint64_t)tint_workers;
            ps->tint_workers_samples++;
        }
        ps->ticks_total += (t_after_swap - t0);
        ps->ticks_setup_prepass += (t_after_setup - t0);
        ps->ticks_world += (t_after_world - t_after_setup);
        ps->ticks_gun += (t_after_gun - t_after_world);
        ps->ticks_tint += (t_after_tint - t_after_gun);
        ps->ticks_swap += (t_after_swap - t_after_tint);
        ps->prepass_zone_total += (uint64_t)prepass_total_zones;
        ps->prepass_zone_valid_total += (uint64_t)prepass_valid_zones;
        ps->prepass_clip_pixels_total += (uint64_t)prepass_clip_pixels;
        if (fill_screen_water > 0) ps->fill_water_strong_frames++;
        else if (fill_screen_water < 0) ps->fill_water_weak_frames++;
        ps->screen_pixels_total += (uint64_t)w * (uint64_t)h;
        renderer_workload_stats_add(&ps->workload_totals, &world_workload_stats);

        {
            double frame_ms = ((double)(t_after_swap - t0) * 1000.0) / (double)ps->perf_freq;
            if (ps->slow_threshold_ms > 0.0 && frame_ms >= ps->slow_threshold_ms) {
                ps->slow_frames++;
            }
            if (frame_ms > ps->worst_total_ms) {
                ps->worst_total_ms = frame_ms;
                ps->worst_frame_idx = frame_idx;
                ps->worst_setup_ms = ((double)(t_after_setup - t0) * 1000.0) / (double)ps->perf_freq;
                ps->worst_world_ms = ((double)(t_after_world - t_after_setup) * 1000.0) / (double)ps->perf_freq;
                ps->worst_gun_ms = ((double)(t_after_gun - t_after_world) * 1000.0) / (double)ps->perf_freq;
                ps->worst_tint_ms = ((double)(t_after_tint - t_after_gun) * 1000.0) / (double)ps->perf_freq;
                ps->worst_swap_ms = ((double)(t_after_swap - t_after_tint) * 1000.0) / (double)ps->perf_freq;
                ps->worst_prepass_total = prepass_total_zones;
                ps->worst_prepass_valid = prepass_valid_zones;
                ps->worst_prepass_clip_pixels = prepass_clip_pixels;
                ps->worst_world_workers = world_workers;
                ps->worst_tint_workers = tint_workers;
                ps->worst_fill_screen_water = fill_screen_water;
                ps->worst_screen_pixels = (uint64_t)w * (uint64_t)h;
                ps->worst_workload = world_workload_stats;
            }
        }
        renderer_profile_maybe_report(t_after_swap);
    }
    g_renderer_profile_collect_stats = 0;
    g_renderer_zone_trace_active = 0;
#if !defined(AB3D_DOS) && !defined(AB3D_AMIGA)
    g_render_tags_active = 1;
#endif
}

void renderer_draw_display(GameState *state) {
#ifdef AB3D_AMIGA
    amiga_water_drawn=false;
#endif
#ifdef AB3D_DOS
    dos_profile_begin(DOS_RENDER);
#endif
    renderer_draw_display_impl(state);
#ifdef AB3D_DOS
    dos_profile_end();
#endif
}

#ifdef AB3D_DOS_INDEXED
void renderer_palette_changed(void)
{
    renderer_indexed_wall_palettes_changed();
    dos_raster_indexed_floor_palette_changed();
    renderer_dos_invalidate_gun_cache();
    s_clear_rows_inited=0;
    renderer_build_water_brighten_cw_lut(g_water_brighten,g_water_brighten_size);
    for(int i=0;i<256;i++)s_sky_cw[i]=argb_to_amiga12(s_sky_argb[i]);
    renderer_clear_frame_history();
}

void renderer_dos_check_indexed_pixels(GameState *state)
{
    dos_palette_load(state->current_level);
    uint16_t original_palette[256];
    memcpy(original_palette,dos_index_to_c12,sizeof(original_palette));
    dos_palette_load(-1);
    dos_palette_load(state->current_level);
    if(memcmp(original_palette,dos_index_to_c12,sizeof(original_palette))) {
        fprintf(stderr,"DOS palette roundtrip mismatch\n");exit(1);
    }
    for(unsigned slot=0;slot<MAX_WALL_TILES;slot++) {
        const uint8_t *source=g_renderer.wall_palettes[slot];
        if(!source) {
            if(indexed_wall_palettes[slot]){fprintf(stderr,"DOS stale wall palette owner\n");exit(1);}
            continue;
        }
        if(!indexed_wall_palettes[slot]){fprintf(stderr,"DOS indexed wall palette missing\n");exit(1);}
        for(unsigned c=0;c<1024;c++)if(indexed_wall_palettes[slot][c]!=renderer_pixel_from_be(source+c*2)) {
            fprintf(stderr,"DOS stale indexed wall palette\n");exit(1);
        }
    }
    printf("[DOSCHECK] all indexed wall shades survive level/UI palette changes\n");
    if(!g_water_brighten_cw_lut_ready) {
        fprintf(stderr,"DOS indexed water table missing\n");exit(1);
    }
    for(unsigned i=0;i<255;i++) {
        unsigned gb=dos_index_to_c12[i]&255;
        if(renderer_pixel_gb_index(i)!=gb ||
           renderer_pixel_without_red(i)!=dos_c12_to_index[gb]) {
            fprintf(stderr,"DOS indexed water/tint sample mismatch\n");exit(1);
        }
        for(unsigned row=0;row<WATER_BRIGHTEN_ROW_COUNT;row++) {
            const uint8_t *src=g_water_brighten+row*WATER_BRIGHTEN_ROW_BYTES+gb*2;
            if(renderer_water_color(row,gb)!=renderer_pixel_from_be(src)) {
                fprintf(stderr,"DOS stale indexed water palette\n");exit(1);
            }
        }
    }
    printf("[DOSCHECK] indexed palette roundtrip and 255 water/tint samples passed\n");
}
#endif
