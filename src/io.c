/*
 * Alien Breed 3D I - PC Port
 * io.c - File I/O + level loading helpers
 *
 * Loads game data from executable-local data/ paths.
 */

#include "io.h"
#include "level.h"
#ifdef AB3D_AMIGA
#include "amiga_platform.h"
#endif
#ifdef AB3D_DOS
#include "platform_dos.h"
#define shared_texture_alloc dos_shared_asset_alloc
#define shared_texture_free dos_shared_asset_free
#else
#define shared_texture_alloc malloc
#define shared_texture_free free
#endif
#include "sb_decompress.h"
#include "renderer.h"
#include "renderer_3dobj.h"
#include "game_types.h"
#include "sprite_palettes.h"
#include "sprite_format.h"
#include "water_format.h"
#include <SDL.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include "logging.h"
#ifdef AB3D_AMIGA
#include "amiga_raster.h"
#endif
#if defined(AB3D_DOS) && (defined(AB3D_NATIVE_RGB565) || defined(AB3D_DOS_INDEXED))
#include "raster_dos.h"
#endif
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
#include "sprite_alpha_dos.h"
#endif
#define printf ab3d_log_printf
#if defined(_WIN32) || defined(_WIN64)
#include <direct.h>
#define MKDIR(path) _mkdir(path)
#else
#include <sys/stat.h>
#include <sys/types.h>
#define MKDIR(path) mkdir(path, 0755)
#endif

#if defined(__GNUC__) || defined(__clang__)
#define AB3D_IO_UNUSED_STATIC __attribute__((unused))
#else
#define AB3D_IO_UNUSED_STATIC
#endif

/* -----------------------------------------------------------------------
 * Data path resolution
 *
 * Game data must be present beside the executable under data/.
 * ----------------------------------------------------------------------- */
static char g_exe_base[512] = "";
static char g_data_base[512] = "";

static const char *exe_base_path(void)
{
    if (g_exe_base[0]) return g_exe_base;

    char *base = SDL_GetBasePath();
    if (!base) {
        fprintf(stderr, "[IO] FATAL: SDL_GetBasePath failed; cannot resolve executable base path\n");
        exit(1);
    }

    if (snprintf(g_exe_base, sizeof(g_exe_base), "%s", base) >= (int)sizeof(g_exe_base)) {
        SDL_free(base);
        fprintf(stderr, "[IO] FATAL: executable base path too long\n");
        exit(1);
    }
    SDL_free(base);
    return g_exe_base;
}

static const char *data_base_path(void)
{
    if (g_data_base[0]) return g_data_base;
    if (snprintf(g_data_base, sizeof(g_data_base), "%sdata/", exe_base_path()) >= (int)sizeof(g_data_base)) {
        fprintf(stderr, "[IO] FATAL: executable-local data path too long\n");
        exit(1);
    }
    return g_data_base;
}

static void make_data_path(char *buf, size_t bufsize, const char *subpath)
{
#ifdef AB3D_DOS
    char logical[512];
    snprintf(logical,sizeof(logical),"data/%s",subpath);
    snprintf(buf,bufsize,"%s%s",exe_base_path(),dos_asset_alias(logical));
#else
    snprintf(buf, bufsize, "%s%s", data_base_path(), subpath);
#endif
}

void io_make_data_path(char *buf, size_t bufsize, const char *subpath)
{
    make_data_path(buf,bufsize,subpath);
}

void io_make_exe_path(char *buf, size_t bufsize, const char *subpath)
{
#ifdef AB3D_DOS
    subpath=dos_asset_alias(subpath);
#endif
    snprintf(buf, bufsize, "%s%s", exe_base_path(), subpath);
}

_Noreturn static void io_fatal_missing(const char *what, const char *path)
{
    if (path && path[0]) {
        fprintf(stderr, "[IO] FATAL: missing required %s: %s\n", what, path);
    } else {
        fprintf(stderr, "[IO] FATAL: missing required %s\n", what);
    }
    exit(1);
}

/* -----------------------------------------------------------------------
 * Big-endian write helpers (level data is Amiga format)
 * ----------------------------------------------------------------------- */
static inline void wr16(uint8_t *p, int16_t v) {
    p[0] = (uint8_t)(v >> 8);
    p[1] = (uint8_t)(v);
}
static inline void wr32(uint8_t *p, int32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)(v);
}

/* -----------------------------------------------------------------------
 * Procedural test level
 *
 * Creates a small multi-room level with walls, floor, and ceiling
 * so we can test the renderer and navigation.
 *
 * Layout: 4 rooms in a 2x2 grid, connected by doorways
 *
 *   Room 0 (NW)  |  Room 1 (NE)
 *  ──────────────┼──────────────
 *   Room 2 (SW)  |  Room 3 (SE)
 *
 * Each room is 512x512 units, total level is 1024x1024.
 * Floor at y=0 (world), ceiling at y=4096 (64<<6).
 * Player starts in room 0 at (256, 256).
 * ----------------------------------------------------------------------- */

/* Zone data offsets -- matching includes/Defs.i and C code expectations.
 * The C code in movement.c/visibility.c reads WallList/ExitList as be32.
 * We write them as 32-bit absolute offsets so the C code works. */
#define ZD_ZONE_NUM       0    /* word */
#define ZD_FLOOR          2    /* long */
#define ZD_ROOF           6    /* long */
#define ZD_UPPER_FLOOR   10    /* long */
#define ZD_UPPER_ROOF    14    /* long */
#define ZD_WATER         18    /* long */
#define ZD_BRIGHTNESS    22    /* word */
#define ZD_UPPER_BRIGHT  24    /* word */
#define ZD_CPT           26    /* word */
#define ZD_WALL_LIST     28    /* word: RELATIVE offset from zone data to wall list (movement.c read_be16) */
#define ZD_EXIT_LIST     32    /* word: RELATIVE offset from zone data to exit list (movement.c read_be16) */
/* renderer.c reads byte 34 as a WORD relative offset (ToZonePts).
 * We write it as a word at byte 34 relative to zone start. */
#define ZD_PTS_REL       34    /* word: RELATIVE offset from zone data to pts list */
#define ZD_BACK          36    /* word */
#define ZD_TEL_ZONE      38    /* word: teleport destination zone (-1 = none) */
#define ZD_TEL_X         40    /* word */
#define ZD_TEL_Z         42    /* word */
/* List of graph rooms (ToListOfGraph) at 48: 8 bytes per entry (zone_id, clip_off, workspace long), -1 terminator */
#define ZD_LIST_OF_GRAPH 48
#define ZD_LIST_ENTRY_SIZE 8
#define ZD_SIZE          (ZD_LIST_OF_GRAPH + (NUM_ZONES + 1) * ZD_LIST_ENTRY_SIZE)  /* room for list + terminator */

/* Floor line data */
#define FL_X              0    /* word */
#define FL_Z              2    /* word */
#define FL_XLEN           4    /* word */
#define FL_ZLEN           6    /* word */
#define FL_CONNECT        8    /* word: connected zone or -1 */
#define FL_AWAY          10    /* byte: push-away shift */
#define FL_SIZE          16    /* bytes per floor line (must match movement.c/visibility.c) */

#define NUM_ZONES         4
#define ROOM_SIZE       512
#define FLOOR_H           0                /* floor at y=0 */
#define ROOF_H        (-(24 * 1024))      /* ceiling at -24576 (above camera in Y-down convention) */

/* Points: corners of the 4 rooms */
/*
 *   0─────1─────2
 *   │  0  │  1  │
 *   3─────4─────5
 *   │  2  │  3  │
 *   6─────7─────8
 */
#define NUM_POINTS 9

AB3D_IO_UNUSED_STATIC
static void build_test_level_data(LevelState *level)
{
    /* Calculate buffer sizes */
    int hdr_size = 54;                      /* Level header */
    int zone_table_size = NUM_ZONES * 4;    /* Zone offset table */
    int zone_data_size = NUM_ZONES * ZD_SIZE;
    int points_size = NUM_POINTS * 4;       /* x,z pairs as words */
    /* Floor lines: 4 walls per room (16) + 4 doorways = 20 lines */
    #define NUM_FLINES 20
    int flines_size = NUM_FLINES * FL_SIZE;
    /* Combined exit+wall lists per zone (Amiga format: exits, -1, walls, -2)
     * Max 4 lines + 2 sentinels = 6 words = 12 bytes per zone */
    int combined_lists_size = NUM_ZONES * 12;
    /* Points-to-rotate list */
    int ptr_list_size = (NUM_POINTS + 1) * 2; /* indices + sentinel */
    /* Object data: just 2 player objects */
    int obj_data_size = 3 * OBJECT_SIZE; /* 2 players + 1 terminator */
    /* Object points: 2 for players + nasty shot slots. */
    int num_obj_pts = NASTY_SHOT_SLOT_COUNT + 2;
    int plr1_cid = NASTY_SHOT_SLOT_COUNT;
    int plr2_cid = NASTY_SHOT_SLOT_COUNT + 1;
    int obj_points_size = num_obj_pts * 8;

    int total = hdr_size + zone_table_size + zone_data_size + points_size +
                flines_size + combined_lists_size + ptr_list_size +
                obj_data_size + obj_points_size + 256; /* padding */

    uint8_t *buf = (uint8_t *)calloc(1, (size_t)total);
    if (!buf) return;

    /* Point coordinates (grid corners) */
    static const int16_t pt_coords[NUM_POINTS][2] = {
        {   0,    0}, { 512,    0}, {1024,    0},  /* top row */
        {   0,  512}, { 512,  512}, {1024,  512},  /* middle row */
        {   0, 1024}, { 512, 1024}, {1024, 1024},  /* bottom row */
    };

    /* ---- Offsets ---- */
    int off_zone_table = hdr_size;
    int off_zones = off_zone_table + zone_table_size;
    int off_points = off_zones + zone_data_size;
    int off_flines = off_points + points_size;
    int off_combined = off_flines + flines_size;
    int off_ptr_list = off_combined + combined_lists_size;
    int off_obj_data = off_ptr_list + ptr_list_size;
    int off_obj_points = off_obj_data + obj_data_size;

    /* ---- Header (matches level.c parser) ---- */
    uint8_t *hdr = buf;
    wr16(hdr + 0,  256);        /* PLR1 start X */
    wr16(hdr + 2,  256);        /* PLR1 start Z */
    wr16(hdr + 4,  0);          /* PLR1 start zone */
    wr16(hdr + 6,  256);        /* PLR1 start angle */
    wr16(hdr + 8,  768);        /* PLR2 start X */
    wr16(hdr + 10, 768);        /* PLR2 start Z */
    wr16(hdr + 12, 3);          /* PLR2 start zone */
    wr16(hdr + 14, 0);          /* PLR2 start angle */
    wr16(hdr + 16, 0);          /* num control points (unused) */
    wr16(hdr + 18, NUM_POINTS); /* num points */
    wr16(hdr + 20, NUM_ZONES);  /* num zones */
    wr16(hdr + 22, NUM_FLINES); /* num floor lines */
    wr16(hdr + 24, (int16_t)num_obj_pts);  /* num object points (players + nasty shot slots) */
    wr32(hdr + 26, off_points); /* offset to points */
    wr32(hdr + 30, off_flines); /* offset to floor lines */
    wr32(hdr + 34, off_obj_data);    /* offset to object data */
    wr32(hdr + 38, 0);               /* offset to player shot data */
    wr32(hdr + 42, 0);               /* offset to nasty shot data */
    wr32(hdr + 46, off_obj_points);  /* offset to object points */
    wr32(hdr + 50, off_obj_data);    /* offset to PLR1 obj */

    /* ---- Zone offset table ---- */
    for (int z = 0; z < NUM_ZONES; z++) {
        wr32(buf + off_zone_table + z * 4, off_zones + z * ZD_SIZE);
    }

    /* ---- Zone data ---- */
    for (int z = 0; z < NUM_ZONES; z++) {
        uint8_t *zd = buf + off_zones + z * ZD_SIZE;
        wr16(zd + ZD_ZONE_NUM, (int16_t)z);
        wr32(zd + ZD_FLOOR, FLOOR_H);
        wr32(zd + ZD_ROOF, ROOF_H);
        wr32(zd + ZD_UPPER_FLOOR, 0);
        wr32(zd + ZD_UPPER_ROOF, 0);
        wr32(zd + ZD_WATER, 0);
        wr16(zd + ZD_BRIGHTNESS, 8);        /* lower floor brightness */
        wr16(zd + ZD_UPPER_BRIGHT, 8);      /* upper floor brightness */
        wr16(zd + ZD_CPT, -1);              /* no connect point */
        wr16(zd + ZD_WALL_LIST, 0);  /* unused by MoveObject (Amiga never reads it) */
        wr16(zd + ZD_EXIT_LIST, (int16_t)((off_combined + z * 12) - (off_zones + z * ZD_SIZE)));
        /* ToZonePts: relative offset from zone data to points list.
         * renderer.c reads room+34 as be16, treats as relative offset. */
        wr16(zd + ZD_PTS_REL, (int16_t)(off_ptr_list - (off_zones + z * ZD_SIZE)));
        wr16(zd + ZD_BACK, 0);
        wr16(zd + ZD_TEL_ZONE, -1);         /* no teleport */
        wr16(zd + ZD_TEL_X, 0);
        wr16(zd + ZD_TEL_Z, 0);
        /* List of graph rooms at offset 48 (Amiga ToListOfGraph). Stub: same list for all zones.
         * Real levels: list comes from level data at zone_data+48. */
        {
            uint8_t *lgr = zd + ZD_LIST_OF_GRAPH;
            for (int g = 0; g < NUM_ZONES; g++) {
                wr16(lgr + 0, (int16_t)g);
                wr16(lgr + 2, -1);
                wr32(lgr + 4, 0);
                lgr += ZD_LIST_ENTRY_SIZE;
            }
            wr16(lgr + 0, -1);
        }
    }

    /* ---- Points ---- */
    for (int i = 0; i < NUM_POINTS; i++) {
        wr16(buf + off_points + i * 4, pt_coords[i][0]);
        wr16(buf + off_points + i * 4 + 2, pt_coords[i][1]);
    }

    /* ---- Floor lines (must match rendered walls exactly)
     * Use the same room_pts and pt_coords as build_test_level_graphics so
     * collision lines are the same edges the renderer draws. */
    static const int room_pts[4][4] = {
        {0,1,4,3}, {1,2,5,4}, {3,4,7,6}, {4,5,8,7}
    };
    /* connect[zone][wall]: -1 = solid, else zone index for exit */
    static const int8_t wall_connect[4][4] = {
        {-1, 1,-1, 2}, {-1,-1,-1, 0}, { 0, 3,-1,-1}, {-1,-1,-1, 2}
    };
    int line_idx = 0;
    for (int z = 0; z < NUM_ZONES && line_idx < NUM_FLINES; z++) {
        for (int w = 0; w < 4 && line_idx < NUM_FLINES; w++) {
            int p1 = room_pts[z][w];
            int p2 = room_pts[z][(w + 1) % 4];
            int16_t x1 = (int16_t)pt_coords[p1][0];
            int16_t z1 = (int16_t)pt_coords[p1][1];
            int16_t xlen = (int16_t)(pt_coords[p2][0] - pt_coords[p1][0]);
            int16_t zlen = (int16_t)(pt_coords[p2][1] - pt_coords[p1][1]);
            int16_t connect = (int16_t)wall_connect[z][w];
            uint8_t *fl = buf + off_flines + line_idx * FL_SIZE;
            wr16(fl + FL_X, x1);
            wr16(fl + FL_Z, z1);
            wr16(fl + FL_XLEN, xlen);
            wr16(fl + FL_ZLEN, zlen);
            wr16(fl + FL_CONNECT, connect);
            fl[FL_AWAY] = 4;
            line_idx++;
        }
    }
    /* Extra exit lines (reverse direction: from_z -> to_z) */
    static const int16_t exit_pairs[4][2] = {
        {1,0}, {0,2}, {3,2}, {3,1}
    };
    for (int i = 0; i < 4 && line_idx < NUM_FLINES; i++) {
        int from_z = exit_pairs[i][0];
        int to_z   = exit_pairs[i][1];
        int w = 0;
        while (w < 4 && wall_connect[from_z][w] != to_z) w++;
        if (w < 4) {
            int p1 = room_pts[from_z][(w + 1) % 4];
            int p2 = room_pts[from_z][w];
            int16_t x1 = (int16_t)pt_coords[p1][0];
            int16_t z1 = (int16_t)pt_coords[p1][1];
            int16_t xlen = (int16_t)(pt_coords[p2][0] - pt_coords[p1][0]);
            int16_t zlen = (int16_t)(pt_coords[p2][1] - pt_coords[p1][1]);
            uint8_t *fl = buf + off_flines + line_idx * FL_SIZE;
            wr16(fl + FL_X, x1);
            wr16(fl + FL_Z, z1);
            wr16(fl + FL_XLEN, xlen);
            wr16(fl + FL_ZLEN, zlen);
            wr16(fl + FL_CONNECT, (int16_t)to_z);
            fl[FL_AWAY] = 4;
            line_idx++;
        }
    }

    /* ---- Combined exit+wall lists per zone (Amiga format) ----
     * Format: [line_indices..., -1, -2]
     * MoveObject walks this list: >= 0 → check line, -1 → skip, -2 → stop.
     * The connect field of each floor line determines exit vs wall behavior. */
    int16_t cl0[] = {0, 1, 2, 3, -1, -2};
    int16_t cl1[] = {4, 5, 6, 7, -1, -2};
    int16_t cl2[] = {8, 9, 10, 11, -1, -2};
    int16_t cl3[] = {12, 13, 14, 15, -1, -2};
    int16_t *clists[] = {cl0, cl1, cl2, cl3};

    for (int z = 0; z < NUM_ZONES; z++) {
        uint8_t *cl = buf + off_combined + z * 12;
        for (int j = 0; j < 6; j++) {
            wr16(cl + j * 2, clists[z][j]);
        }
    }

    /* ---- Points-to-rotate list ---- */
    {
        uint8_t *ptl = buf + off_ptr_list;
        for (int i = 0; i < NUM_POINTS; i++) {
            wr16(ptl + i * 2, (int16_t)i);
        }
        wr16(ptl + NUM_POINTS * 2, -1); /* sentinel */
    }

    /* ---- Object data (2 player objects + terminator) ---- */
    memset(buf + off_obj_data, 0, (size_t)obj_data_size);
    /* PLR1/PLR2 use point indices after the nasty shot range. */
    /* PLR1 object */
    wr16(buf + off_obj_data + 0, (int16_t)plr1_cid);    /* collision_id = point index for PLR1 */
    wr16(buf + off_obj_data + 12, 0);    /* zone = 0 */
    /* PLR2 object */
    wr16(buf + off_obj_data + OBJECT_SIZE + 0, (int16_t)plr2_cid);  /* collision_id = point index for PLR2 */
    wr16(buf + off_obj_data + OBJECT_SIZE + 12, 3);   /* zone = 3 */
    /* Terminator object: collision_id = -1 ends the list */
    wr16(buf + off_obj_data + 2 * OBJECT_SIZE + 0, -1);
    wr16(buf + off_obj_data + 2 * OBJECT_SIZE + 12, -1); /* zone = -1 (inactive) */

    /* ---- Object points: 0..NASTY_SHOT_SLOT_COUNT-1 for nasty shots/gibs, then players ---- */
    wr16(buf + off_obj_points + plr1_cid * 8 + 0, 256);   /* PLR1 x */
    wr16(buf + off_obj_points + plr1_cid * 8 + 4, 256);   /* PLR1 z */
    wr16(buf + off_obj_points + plr2_cid * 8 + 0, 768);   /* PLR2 x */
    wr16(buf + off_obj_points + plr2_cid * 8 + 4, 768);   /* PLR2 z */

    /* Store in level state - set pointers directly (bypass level_parse
     * since our test data isn't in the exact original header format) */
    level->data = buf;
    level->data_byte_count = (size_t)total;
    level->zone_adds = buf + off_zone_table;
    level->points = buf + off_points;
    level->floor_lines = buf + off_flines;
    level->object_data = buf + off_obj_data;
    level->object_points = buf + off_obj_points;
    level->plr1_obj = buf + off_obj_data;
    level->plr2_obj = buf + off_obj_data + OBJECT_SIZE;
    level->num_object_points = (int16_t)num_obj_pts;
    level->num_zones = NUM_ZONES;
    level->num_zone_slots = (int16_t)NUM_ZONES;
    level->num_floor_lines = NUM_FLINES;
    level->point_brights = NULL; /* No per-point brightness for test level */

    /* Allocate player shot data (20 bullet slots for projectile weapons).
     * Each slot is OBJECT_SIZE bytes.  zone < 0 means the slot is free. */
    {
        int shot_slots = PLAYER_SHOT_SLOT_COUNT;
        int shot_buf_size = shot_slots * OBJECT_SIZE;
        uint8_t *shot_buf = (uint8_t *)calloc(1, (size_t)shot_buf_size);
        if (shot_buf) {
            /* Mark all slots as free (zone = -1) */
            for (int i = 0; i < shot_slots; i++) {
                wr16(shot_buf + i * OBJECT_SIZE + 12, -1); /* obj.zone = -1 */
            }
            level->player_shot_data = shot_buf;
        }
    }

    /* Allocate nasty shot data (100 enemy bullet/gib slots + per-slot scratch). */
    {
        int nasty_shots = NASTY_SHOT_SLOT_COUNT;
        int nasty_buf_size = nasty_shots * OBJECT_SIZE + 64 * nasty_shots;
        uint8_t *nasty_buf = (uint8_t *)calloc(1, (size_t)nasty_buf_size);
        if (nasty_buf) {
            for (int i = 0; i < nasty_shots; i++) {
                wr16(nasty_buf + i * OBJECT_SIZE + 0, (int16_t)i);
                wr16(nasty_buf + i * OBJECT_SIZE + 12, -1);
            }
            level->nasty_shot_data = nasty_buf;
            level->other_nasty_data = nasty_buf + nasty_shots * OBJECT_SIZE;
        }
    }

    level->connect_table = NULL;
    level->water_list = NULL;

    printf("[IO] Test level: %d zones, %d points, %d lines, %d bytes\n",
           NUM_ZONES, NUM_POINTS, NUM_FLINES, total);
}

AB3D_IO_UNUSED_STATIC
static void build_test_level_graphics(LevelState *level)
{
    /* Graphics data layout:
     *   [zone_graph_adds: NUM_ZONES * 8 bytes]  (lower gfx offset, upper gfx offset)
     *   [list_of_graph_rooms: (NUM_ZONES+1) * 8 bytes]  (zone_id, clip_off, flags, pad)
     *   [per-zone graphics: N * per_zone bytes]
     *   [reserved: 2*NUM_ZONES int16_t - was zone_bright_table; brightness now from zone data]
     */

    /* per_zone: zone_num(2) + 4 walls(4*30) + floor entry(24) + roof entry(24) + sentinel(2) */
    int per_zone = 2 + (4 * 30) + 24 + 24 + 2;
    int graph_adds_size = NUM_ZONES * 8;
    int lgr_size = (NUM_ZONES + 1) * 8; /* +1 for -1 terminator */
    int bright_table_size = 2 * NUM_ZONES * (int)sizeof(int16_t);
    int total = graph_adds_size + lgr_size + NUM_ZONES * per_zone + bright_table_size + 256;

    uint8_t *buf = (uint8_t *)calloc(1, (size_t)total);
    if (!buf) return;

    int off_lgr = graph_adds_size;
    int off_gfx_data = off_lgr + lgr_size;
    int off_bright = off_gfx_data + NUM_ZONES * per_zone;

    /* ---- Zone graph adds (8 bytes per zone: lower gfx offset, upper gfx offset) ---- */
    for (int z = 0; z < NUM_ZONES; z++) {
        int zone_gfx_off = off_gfx_data + z * per_zone;
        wr32(buf + z * 8, zone_gfx_off);       /* lower room graphics */
        wr32(buf + z * 8 + 4, 0);              /* no upper room */
    }

    /* ---- ListOfGraphRooms (8 bytes each: zone_id, clip_off, flags, pad) ---- */
    for (int z = 0; z < NUM_ZONES; z++) {
        uint8_t *lgr = buf + off_lgr + z * 8;
        wr16(lgr + 0, (int16_t)z);    /* zone id */
        wr16(lgr + 2, -1);            /* clip_offset = -1 (no clipping) */
        wr16(lgr + 4, 0);             /* flags */
        wr16(lgr + 6, 0);             /* pad */
    }
    /* Terminator */
    wr16(buf + off_lgr + NUM_ZONES * 8, -1);

    /* Room corner point indices:
     * Room 0: 0,1,4,3   Room 1: 1,2,5,4
     * Room 2: 3,4,7,6   Room 3: 4,5,8,7 */
    static const int room_pts[4][4] = {
        {0,1,4,3}, {1,2,5,4}, {3,4,7,6}, {4,5,8,7}
    };

    /* ---- Per-zone graphics (wall polygon data) ---- */
    for (int z = 0; z < NUM_ZONES; z++) {
        uint8_t *gfx = buf + off_gfx_data + z * per_zone;
        int p = 0;

        /* Zone number */
        wr16(gfx + p, (int16_t)z); p += 2;

        /* 4 walls: type 0 (wall), 28 bytes data each */
        for (int w = 0; w < 4; w++) {
            int p1 = room_pts[z][w];
            int p2 = room_pts[z][(w + 1) % 4];

            wr16(gfx + p, 0);          p += 2; /* type = wall */
            wr16(gfx + p, (int16_t)p1);p += 2; /* point1 */
            wr16(gfx + p, (int16_t)p2);p += 2; /* point2 */
            wr16(gfx + p, 0);          p += 2; /* strip_start */
            wr16(gfx + p, 127);        p += 2; /* strip_end */
            wr16(gfx + p, 0);          p += 2; /* texture_tile */
            wr16(gfx + p, 0);          p += 2; /* totalyoff */
            wr16(gfx + p, 0);          p += 2; /* texture_id */
            gfx[p++] = 63;                     /* VALAND */
            gfx[p++] = 0;                      /* VALSHIFT */
            wr16(gfx + p, 127);        p += 2; /* HORAND */
            wr32(gfx + p, ROOF_H);     p += 4; /* topofwall */
            wr32(gfx + p, FLOOR_H);    p += 4; /* botofwall */
            wr16(gfx + p, (int16_t)(w + z * 2)); p += 2; /* brightness */
        }

        /* Floor polygon (type 1): 2+2+2+8+10 = 24 bytes after type word
         * ypos = FLOOR_H >> 6, 4-sided polygon using room corner points */
        wr16(gfx + p, 1);          p += 2; /* type = floor */
        wr16(gfx + p, (int16_t)(FLOOR_H >> 6)); p += 2; /* ypos */
        wr16(gfx + p, 3);          p += 2; /* num_sides - 1 = 3 (4 sides) */
        for (int s = 0; s < 4; s++) {
            wr16(gfx + p, (int16_t)room_pts[z][s]); p += 2;
        }
        memset(gfx + p, 0, 10);    p += 10; /* 4 bytes padding + 6 bytes extra */

        /* Roof polygon (type 2): same format as floor */
        wr16(gfx + p, 2);          p += 2; /* type = roof */
        wr16(gfx + p, (int16_t)(ROOF_H >> 6)); p += 2; /* ypos */
        wr16(gfx + p, 3);          p += 2; /* num_sides - 1 = 3 (4 sides) */
        for (int s = 0; s < 4; s++) {
            wr16(gfx + p, (int16_t)room_pts[z][s]); p += 2;
        }
        memset(gfx + p, 0, 10);    p += 10; /* 4 bytes padding + 6 bytes extra */

        /* End sentinel */
        wr16(gfx + p, -1);
    }

    /* ---- Zone brightness table (16-bit per zone) - in buffer for layout, then our own copy ---- */
    {
        int16_t *bt = (int16_t *)(buf + off_bright);
        for (int z = 0; z < NUM_ZONES; z++) {
            bt[z] = 8;                         /* Lower floor brightness */
            bt[z + NUM_ZONES] = 8;             /* Upper floor brightness */
        }
    }

    level->graphics = buf;
    level->graphics_byte_count = (size_t)total;
    level->zone_graph_adds = buf;              /* graph adds at start of buffer */
    level->list_of_graph_rooms = buf + off_lgr;

    /* Door table for test level: one door in zone 0 (wall between room 0 and 1).
     * Same format as lift: 22 bytes per entry, pos/top/bot (*256). Terminator zone_id -1. */
    {
        uint8_t *door_buf = (uint8_t *)malloc(44);
        if (door_buf) {
            int32_t closed_y = 96 * 256;  /* closed position (matches ROOF_H magnitude) */
            wr16(door_buf + 0, 0);             /* zone_id = 0 */
            wr16(door_buf + 2, 0);             /* door_type = 0 (space/switch) */
            wr32(door_buf + 4, closed_y);     /* pos = closed */
            wr16(door_buf + 8, 0);             /* door_vel = 0 */
            wr32(door_buf + 10, 0);            /* top = open position */
            wr32(door_buf + 14, closed_y);     /* bot = closed position */
            wr16(door_buf + 18, 0);            /* timer */
            wr16(door_buf + 20, 0);            /* door_flags */
            wr16(door_buf + 22, -1);          /* terminator */
            level->door_data = door_buf;
        }
    }

    printf("[IO] Graphics: zone_graph_adds@0, lgr@%d, gfx_data@%d, bright@%d\n",
           off_lgr, off_gfx_data, off_bright);
}

AB3D_IO_UNUSED_STATIC
static void build_test_level_clips(LevelState *level)
{
    /* Minimal clips: just an empty clip list */
    int total = 256;
    uint8_t *buf = (uint8_t *)calloc(1, (size_t)total);
    if (!buf) return;
    /* Fill with -1 sentinels */
    for (int i = 0; i < total; i += 2) {
        wr16(buf + i, -1);
    }
    level->clips = buf;
    level->clips_byte_count = (size_t)total;
}

/* -----------------------------------------------------------------------
 * Public API
 * ----------------------------------------------------------------------- */

/* Storage for loaded wall texture data (forward declaration for io_shutdown) */
static uint8_t *g_wall_data[MAX_WALL_TILES];
/* Storage for loaded .vec file data (forward declaration for io_shutdown) */
static uint8_t *g_vec_data[POLY_OBJECTS_COUNT];
static void io_release_gun_graphics(void);
enum {SCENE_SKY,SCENE_GUN_WAD,SCENE_GUN_PTR,SCENE_GUN_PAL};
static void *io_scene_alloc(unsigned slot,size_t size)
{
#ifdef AB3D_DOS
    return dos_scene_asset_alloc(slot,size);
#else
    (void)slot;return malloc(size);
#endif
}
static void io_scene_free(void *ptr)
{
#ifdef AB3D_DOS
    dos_scene_asset_free(ptr);
#else
    free(ptr);
#endif
}
/* Storage for 3D polygon texture assets (TextureMaps / OldTexturePalScaled). */
static uint8_t *g_poly_tex_maps_data;
static size_t   g_poly_tex_maps_size;
static uint8_t *g_poly_tex_pal_data;
static size_t   g_poly_tex_pal_size;
static uint8_t *g_water_file_data;
static size_t   g_water_file_size;
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
static WaterSourceView g_water_source_view;
#endif
static uint8_t *g_water_brighten_data;
static size_t   g_water_brighten_size;
static uint8_t *g_floor_tile_data;
static uint8_t *g_floor_pal_data;
static uint8_t *g_bump_tile_data;
static uint8_t *g_smooth_bump_tile_data;
static uint8_t *g_bump_pal_data;
static uint8_t *g_smooth_bump_pal_data;
static uint8_t *g_sky_file_data;
/* Actual loaded size per wall (total file size) so dump can use correct pixel dimensions */
static size_t g_wall_loaded_size[MAX_WALL_TILES];

static void wall_texture_dims_from_size(int index, int pixel_size, int *out_rows, int *out_valshift);

void io_init(void)
{
    printf("[IO] init\n");
    memset(g_wall_data, 0, sizeof(g_wall_data));
    memset(g_wall_loaded_size, 0, sizeof(g_wall_loaded_size));
    memset(g_vec_data, 0, sizeof(g_vec_data));
    g_poly_tex_maps_data = NULL;
    g_poly_tex_maps_size = 0;
    g_poly_tex_pal_data = NULL;
    g_poly_tex_pal_size = 0;
    g_water_file_data = NULL;
    g_water_file_size = 0;
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    g_water_source_view=(WaterSourceView){0};
#endif
    g_water_brighten_data = NULL;
    g_water_brighten_size = 0;
    g_floor_tile_data = NULL;
    g_floor_pal_data = NULL;
    g_bump_tile_data = NULL;
    g_smooth_bump_tile_data = NULL;
    g_bump_pal_data = NULL;
    g_smooth_bump_pal_data = NULL;
    g_sky_file_data = NULL;
    poly_obj_set_texture_assets(NULL, 0, NULL, 0);
}

void io_shutdown(void)
{
#ifdef AB3D_DOS
    for(unsigned i=0;i<3;i++)dos_raster_prepare_floor(i,NULL,NULL);
#elif defined(AB3D_AMIGA)
    for(unsigned i=0;i<3;i++)amiga_prepare_floor_texture(i,NULL,NULL,0);
#endif
    /* Free wall texture data */
    for (int i = 0; i < MAX_WALL_TILES; i++) {
#ifdef AB3D_DOS_INDEXED
        g_renderer.wall_palettes[i]=NULL;
#endif
#ifdef AB3D_AMIGA
        amiga_prepare_wall_texture(i,NULL,0);
#endif
        free(g_wall_data[i]);
        g_wall_data[i] = NULL;
        g_wall_loaded_size[i] = 0;
    }
#ifdef AB3D_DOS_INDEXED
    renderer_indexed_wall_palettes_changed();
#endif
    /* Free vec object data */
    for (int i = 0; i < POLY_OBJECTS_COUNT; i++) {
        free(g_vec_data[i]);
        g_vec_data[i] = NULL;
    }
    free(g_poly_tex_maps_data);
    g_poly_tex_maps_data = NULL;
    g_poly_tex_maps_size = 0;
    free(g_poly_tex_pal_data);
    g_poly_tex_pal_data = NULL;
    g_poly_tex_pal_size = 0;
    shared_texture_free(g_water_file_data);
    g_water_file_data = NULL;
    g_water_file_size = 0;
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    g_water_source_view=(WaterSourceView){0};
#endif
    free(g_water_brighten_data);
    g_water_brighten_data = NULL;
    g_water_brighten_size = 0;
    shared_texture_free(g_floor_tile_data);
    g_floor_tile_data = NULL;
    free(g_floor_pal_data);
    g_floor_pal_data = NULL;
    shared_texture_free(g_bump_tile_data);
    g_bump_tile_data = NULL;
    shared_texture_free(g_smooth_bump_tile_data);
    g_smooth_bump_tile_data = NULL;
    free(g_bump_pal_data);
    g_bump_pal_data = NULL;
    free(g_smooth_bump_pal_data);
    g_smooth_bump_pal_data = NULL;
    io_scene_free(g_sky_file_data);
    g_sky_file_data = NULL;
    renderer_set_sky_assets(NULL, 0, 0, 0, NULL);
    g_renderer.floor_tile = NULL;
    g_renderer.floor_pal = NULL;
    g_renderer.bump_tile = NULL;
    g_renderer.smooth_bump_tile = NULL;
    g_renderer.bump_pal = NULL;
    g_renderer.smooth_bump_pal = NULL;
    renderer_set_water_assets(NULL, 0, NULL, 0);
    io_release_gun_graphics();
    poly_obj_set_texture_assets(NULL, 0, NULL, 0);
    printf("[IO] shutdown\n");
}

/* Optional port-only setup, never embedded in the Amiga geometry files.
 * ABEX, BE version 1 exit; version 2 also carries authored draw-room owners.
 * A missing file retains original behavior; malformed/present files are fatal
 * instead of silently changing how the authored level completes. */
int16_t io_load_level_exit_zone(LevelState *level, int level_num, int16_t original_exit)
{
    level->draw_group_count = 0;
    char subpath[256], path[512];
    snprintf(subpath, sizeof(subpath), "levels/level_%c/twolev.cfg", 'a' + level_num);
    make_data_path(path, sizeof(path), subpath);
    FILE *file = fopen(path, "rb");
    if (!file && errno == ENOENT) return original_exit;
    if (!file) {
        fprintf(stderr, "[IO] FATAL: cannot read level setup: %s (%s)\n", path, strerror(errno));
        exit(1);
    }
    uint8_t bytes[523]; /* maximum v2 body plus one byte to reject trailing data */
    size_t length = fread(bytes, 1, sizeof(bytes), file);
    int failed = ferror(file);
    fclose(file);
    int16_t zone;
    if (failed || level_apply_setup(level, bytes, length, original_exit, &zone)) {
        fprintf(stderr, "[IO] FATAL: invalid level setup header/size: %s\n", path);
        exit(1);
    }
    return zone;
}

int io_load_level_data(LevelState *level, int level_num)
{
    char subpath[256], path[512];
    snprintf(subpath, sizeof(subpath),
             "levels/level_%c/twolev.bin", 'a' + level_num);
    make_data_path(path, sizeof(path), subpath);

    uint8_t *data = NULL;
    size_t size = 0;
    if (sb_load_file(path, &data, &size) == 0 && data) {
        level->data = data;
        level->data_byte_count = size;
        printf("[IO] Loaded level data: %s (%zu bytes)\n", path, size);
        return 0;
    }

    io_fatal_missing("level data", path);
}

int io_load_level_graphics(LevelState *level, int level_num)
{
    char subpath[256], path[512];
    snprintf(subpath, sizeof(subpath),
             "levels/level_%c/twolev.graph.bin", 'a' + level_num);
    make_data_path(path, sizeof(path), subpath);

    uint8_t *data = NULL;
    size_t size = 0;
    if (sb_load_file(path, &data, &size) == 0 && data) {
        level->graphics = data;
        level->graphics_byte_count = size;
        printf("[IO] Loaded level graphics: %s (%zu bytes)\n", path, size);
        return 0;
    }

    io_fatal_missing("level graphics", path);
}

int io_load_level_clips(LevelState *level, int level_num)
{
    char subpath[256], path[512];
    snprintf(subpath, sizeof(subpath),
             "levels/level_%c/twolev.clips", 'a' + level_num);
    make_data_path(path, sizeof(path), subpath);

    uint8_t *data = NULL;
    size_t size = 0;
    if (sb_load_file(path, &data, &size) == 0 && data) {
        level->clips = data;
        level->clips_byte_count = size;
        printf("[IO] Loaded level clips: %s (%zu bytes)\n", path, size);
        return 0;
    }

    io_fatal_missing("level clips", path);
}

static int io_pointer_in_level_data(const LevelState *level,const void *pointer)
{
    /* Real files and generated levels have an exact byte count. Preserve the
     * existing unknown-size convention only for older caller-supplied data. */
    size_t extent=level->data_byte_count?level->data_byte_count:1024u*1024u;
    return level->data && (uintptr_t)pointer-(uintptr_t)level->data<extent;
}
void io_release_level_memory(LevelState *level)
{
    renderer_reset_level_sky_cache();
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    renderer_invalidate_key_mapping();
#endif

    /* Automap runtime state */
    renderer_automap_lock();
    free(level->automap_seen_walls);
    level->automap_seen_walls = NULL;
    level->automap_seen_count = 0;
    level->automap_seen_cap = 0;
    free(level->automap_seen_hash);
    level->automap_seen_hash = NULL;
    level->automap_seen_hash_cap = 0;
    renderer_automap_unlock();

    free(level->zone_index_by_data_offset);
    level->zone_index_by_data_offset = NULL;
    level->zone_index_by_data_offset_len = 0;

    /* player_shot_data and nasty_shot_data point into the data buffer
     * when loaded from real files (level_parse resolves them as offsets
     * into level->data). Only free them if they DON'T point into data. */
    if(level->player_shot_data && !io_pointer_in_level_data(level,level->player_shot_data))
        free(level->player_shot_data);
    level->player_shot_data=NULL;
    if(level->nasty_shot_data && !io_pointer_in_level_data(level,level->nasty_shot_data))
        free(level->nasty_shot_data);
    level->nasty_shot_data=NULL;level->other_nasty_data=NULL;
    if(level->object_points && !io_pointer_in_level_data(level,level->object_points))
        free(level->object_points);
    level->object_points=NULL;

    /* prev_object_points is always a separately-allocated snapshot buffer */
    free(level->prev_object_points);
    level->prev_object_points = NULL;

    free(level->workspace);         level->workspace = NULL;

    /* list_of_graph_rooms now points into level->data (zone_data + 48),
     * so it must NOT be freed separately. Just NULL it. */
    level->list_of_graph_rooms = NULL;

    /* Free door/switch/zone_adds tables if we allocated them (LE→BE conversion); do before freeing graphics */
    if (level->door_data_owned && level->door_data) {
        free(level->door_data);
    }
    level->door_data = NULL;
    level->door_data_owned = false;
    if (level->door_wall_list_owned) {
        free(level->door_wall_list);
        free(level->door_wall_list_offsets);
    }
    free(level->door_wall_texture_heights);
    level->door_wall_list = NULL;
    level->door_wall_list_offsets = NULL;
    level->door_wall_texture_heights = NULL;
    level->door_wall_list_owned = false;
    level->num_doors = 0;
    if (level->lift_wall_list_owned) {
        free(level->lift_wall_list);
        free(level->lift_wall_list_offsets);
    }
    free(level->lift_wall_texture_heights);
    free(level->lift_initial_positions);
    level->lift_wall_list = NULL;
    level->lift_wall_list_offsets = NULL;
    level->lift_wall_texture_heights = NULL;
    level->lift_initial_positions = NULL;
    level->lift_wall_list_owned = false;
    level->num_lifts = 0;
    if (level->switch_data_owned && level->switch_data) {
        free(level->switch_data);
    }
    level->switch_data = NULL;
    level->switch_data_owned = false;
    if (level->lift_data_owned && level->lift_data) {
        free(level->lift_data);
    }
    level->lift_data = NULL;
    level->lift_data_owned = false;
    if (level->zone_adds_owned && level->zone_adds) {
        free(level->zone_adds);
    }
    level->zone_adds = NULL;
    level->zone_adds_owned = false;
    level->num_zone_slots = 0;
    free(level->data);              level->data = NULL;
    level->data_byte_count = 0;
    free(level->graphics);          level->graphics = NULL;
    level->graphics_byte_count = 0;
    level->num_zone_graph_entries = 0;
    free(level->clips);             level->clips = NULL;
    level->clips_byte_count = 0;

    /* Clear remaining pointers (they pointed into the freed buffers) */
    level->lift_data = NULL;
    level->zone_graph_adds = NULL;
    level->zone_adds = NULL;
    level->points = NULL;
    level->point_brights = NULL;
    level->floor_lines = NULL;
    level->num_floor_lines = 0;
    level->object_data = NULL;
    level->object_points = NULL;
    level->plr1_obj = NULL;
    level->plr2_obj = NULL;
    level->connect_table = NULL;
    level->water_list = NULL;
}

/* Wall texture table - matches WallChunk.s wallchunkdata ordering.
 * Each entry: { filename (under includes/walls/), unpacked_size }
 * The order matches the walltiles[] index used by level graphics data. */
static const struct {
    const char *name;
    int unpacked_size;
} wall_texture_table[] = {
    { "GreenMechanic.wad",  18560 },
    { "BlueGreyMetal.wad",  13056 },
    { "TechnoDetail.wad",   13056 },
    { "BlueStone.wad",       4864 },
    { "RedAlert.wad",        7552 },
    { "rock.wad",           10368 },
    { "scummy.wad",         13056 },
    { "stairfronts.wad",     2400 },
    { "BIGDOOR.wad",        13056 },
    { "RedRock.wad",        13056 },
    { "dirt.wad",           24064 },
    { "switches.wad",        3456 },
    { "shinymetal.wad",     24064 },
    { "bluemechanic.wad",   15744 },
    { NULL, 0 }
};

void io_load_walls(void)
{
    printf("[IO] Loading wall textures...\n");

    /* Access the global renderer state to set walltiles pointers */
    extern RendererState g_renderer;

    for (int i = 0; i < MAX_WALL_TILES; i++) {
#ifdef AB3D_DOS_INDEXED
        g_renderer.wall_palettes[i]=NULL;
#endif
#ifdef AB3D_AMIGA
        amiga_prepare_wall_texture(i,NULL,0);
#endif
        free(g_wall_data[i]);
        g_wall_data[i] = NULL;
        g_wall_loaded_size[i] = 0;
        g_renderer.walltiles[i] = NULL;
        g_renderer.wall_palettes[i] = NULL;
        g_renderer.wall_valand[i] = 0;
        g_renderer.wall_valshift[i] = 0;
    }

    for (int i = 0; wall_texture_table[i].name; i++) {
        if (i >= MAX_WALL_TILES) break;

        char subpath[256], path[512];
        snprintf(subpath, sizeof(subpath), "includes/walls/%s",
                 wall_texture_table[i].name);
        make_data_path(path, sizeof(path), subpath);

        uint8_t *data = NULL;
        size_t size = 0;
        if (sb_load_file(path, &data, &size) == 0 && data) {
            uint8_t *palette=data;
#if defined(AB3D_DOS) && (defined(AB3D_NATIVE_RGB565) || defined(AB3D_DOS_INDEXED))
            palette = dos_load_wall(data, size, &size);
#elif defined(AB3D_AMIGA)
            renderer_pixel_prepare_palette(data, size < 2048 ? size : 2048);
#endif
            g_wall_data[i] = data;
            g_wall_loaded_size[i] = size;
            /* wall_palettes points to the 2048-byte brightness LUT at the
             * START of the .wad data (ASM: PaletteAddr = walltiles[id]).
             * walltiles points past the LUT to the chunky pixel data
             * (ASM: ChunkAddr = walltiles[id] + 64*32). */
            g_renderer.wall_palettes[i] = palette;
#if defined(AB3D_DOS) && (defined(AB3D_NATIVE_RGB565) || defined(AB3D_DOS_INDEXED))
            g_renderer.walltiles[i] = palette + DOS_WALL_HEADER_BYTES;
#else
            g_renderer.walltiles[i] = (size > 2048) ? data + 2048 : data;
#endif
            if (size > 2048) {
#ifdef AB3D_AMIGA
                amiga_prepare_wall_texture(i,g_renderer.walltiles[i],size-2048);
#endif
                int pixel_size = (int)(size - 2048);
                int rows, valshift;
                wall_texture_dims_from_size(i, pixel_size, &rows, &valshift);
                g_renderer.wall_valand[i] = (uint8_t)(rows - 1);
                g_renderer.wall_valshift[i] = (uint8_t)valshift;
            }
            printf("[IO] Wall %2d: %s (%zu bytes)\n", i,
                   wall_texture_table[i].name, size);
        } else {
            io_fatal_missing("wall texture", path);
        }
    }
#ifdef AB3D_DOS_INDEXED
    renderer_indexed_wall_palettes_changed();
#endif
}

void io_load_floor(void)
{
#ifdef AB3D_DOS
    for(unsigned i=0;i<3;i++)dos_raster_prepare_floor(i,NULL,NULL);
#elif defined(AB3D_AMIGA)
    for(unsigned i=0;i<3;i++)amiga_prepare_floor_texture(i,NULL,NULL,0);
#endif
    printf("[IO] Loading floor texture...\n");

    extern RendererState g_renderer;

    char path[512];
    FILE *f = NULL;

#ifdef AB3D_AMIGA
    size_t floor_bytes=0,bump_bytes=0,smooth_bytes=0;
    size_t floor_pal_bytes=0,bump_pal_bytes=0,smooth_pal_bytes=0;
#endif
    /* Reload-safe: free prior allocations and clear renderer pointers. */
    shared_texture_free(g_floor_tile_data);       g_floor_tile_data = NULL;
    free(g_floor_pal_data);        g_floor_pal_data = NULL;
    shared_texture_free(g_bump_tile_data);        g_bump_tile_data = NULL;
    shared_texture_free(g_smooth_bump_tile_data); g_smooth_bump_tile_data = NULL;
    free(g_bump_pal_data);         g_bump_pal_data = NULL;
    free(g_smooth_bump_pal_data);  g_smooth_bump_pal_data = NULL;

    g_renderer.floor_tile = NULL;
    g_renderer.floor_pal = NULL;
    g_renderer.bump_tile = NULL;
    g_renderer.smooth_bump_tile = NULL;
    g_renderer.bump_pal = NULL;
    g_renderer.smooth_bump_pal = NULL;

    /* Load floor tile texture (256x256 raw 8-bit texels) */
    make_data_path(path, sizeof(path), "includes/floortile");
    printf("[IO] Trying floor tile path: %s\n", path);
    f = fopen(path, "rb");
    if (f) {
        fseek(f, 0, SEEK_END);
        long len = ftell(f);
        fseek(f, 0, SEEK_SET);

        g_floor_tile_data = (uint8_t *)shared_texture_alloc((size_t)len);
#ifdef AB3D_AMIGA
                if(!g_floor_tile_data)amiga_report_fast_memory_failure("floor texture",(size_t)len);
#endif
        if (g_floor_tile_data) {
#ifdef AB3D_AMIGA
            floor_bytes=fread(g_floor_tile_data, 1, (size_t)len, f);
#else
            fread(g_floor_tile_data, 1, (size_t)len, f);
#endif
            printf("[IO] Floor tile: %ld bytes from %s\n", len, path);
            g_renderer.floor_tile = g_floor_tile_data;
        }
        fclose(f);
    } else {
        io_fatal_missing("floor tile", path);
    }

    /* Load floor brightness palette (FloorPalScaled)
     * Try binary first, then fall back to parsing assembly .s file */
    make_data_path(path, sizeof(path), "includes/FloorPalScaled");
    printf("[IO] Trying palette path: %s\n", path);
    f = fopen(path, "rb");
    if (!f) {
        /* Try assembly source inside data/pal. */
        make_data_path(path, sizeof(path), "pal/FloorPalScaled.s");
        printf("[IO] Trying palette path: %s\n", path);
        f = fopen(path, "rb");
    }
    if (f) {
        fseek(f, 0, SEEK_END);
        long len = ftell(f);
        fseek(f, 0, SEEK_SET);

        char *src = (char *)malloc((size_t)len + 1);
        if (src) {
            fread(src, 1, (size_t)len, f);
            src[len] = '\0';

            /* Check if it's assembly source (contains "dc.b") */
            if (strstr(src, "dc.b")) {
                /* Parse assembly: each line is " dc.b $XX,$YY" = 2 bytes */
                int capacity = 8192;
                g_floor_pal_data = (uint8_t *)malloc((size_t)capacity);
#ifdef AB3D_AMIGA
                if(!g_floor_pal_data)amiga_report_fast_memory_failure("floor palette",(size_t)capacity);
#endif
                if (g_floor_pal_data) {
                    int idx = 0;
                    char *p = src;
                    while ((p = strstr(p, "dc.b")) != NULL) {
                        p += 4; /* skip "dc.b" */
                        unsigned int b1 = 0, b2 = 0;
                        if (sscanf(p, " $%x,$%x", &b1, &b2) == 2) {
                            if (idx + 2 <= capacity) {
                                g_floor_pal_data[idx++] = (uint8_t)b1;
                                g_floor_pal_data[idx++] = (uint8_t)b2;
                            }
                        }
                    }
                    printf("[IO] FloorPalScaled: parsed %d bytes from %s\n", idx, path);
                    renderer_pixel_prepare_palette(g_floor_pal_data, idx);
                    g_renderer.floor_pal = g_floor_pal_data;
#ifdef AB3D_AMIGA
                    floor_pal_bytes=idx;
#endif
                }
            } else {
                /* Binary file - use directly */
                g_floor_pal_data = (uint8_t *)malloc((size_t)len);
#ifdef AB3D_AMIGA
                if(!g_floor_pal_data)amiga_report_fast_memory_failure("floor palette",(size_t)len);
#endif
                if (g_floor_pal_data) {
                    memcpy(g_floor_pal_data, src, (size_t)len);
                    renderer_pixel_prepare_palette(g_floor_pal_data, (size_t)len);
                    printf("[IO] FloorPalScaled: %ld bytes from %s\n", len, path);
                    g_renderer.floor_pal = g_floor_pal_data;
#ifdef AB3D_AMIGA
                    floor_pal_bytes=len;
#endif
                }
            }
            free(src);
        }
        fclose(f);
    } else {
        io_fatal_missing("floor palette (FloorPalScaled)", path);
    }

    /* BumpTile (types 8/9) */
    {
        make_data_path(path, sizeof(path), "gfx/BumpTile");
        f = fopen(path, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            long len = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (len > 0) {
                g_bump_tile_data = (uint8_t *)shared_texture_alloc((size_t)len);
#ifdef AB3D_AMIGA
                if(!g_bump_tile_data)amiga_report_fast_memory_failure("bump texture",(size_t)len);
#endif
                if (g_bump_tile_data && fread(g_bump_tile_data, 1, (size_t)len, f) == (size_t)len) {
                    g_renderer.bump_tile = g_bump_tile_data;
#ifdef AB3D_AMIGA
                    bump_bytes=len;
#endif
                    printf("[IO] BumpTile: %ld bytes from %s\n", len, path);
                } else {
                    shared_texture_free(g_bump_tile_data);
                    g_bump_tile_data = NULL;
                }
            }
            fclose(f);
        } else {
            io_fatal_missing("BumpTile", path);
        }
    }

    /* SmoothBumpTile (types 10/11) */
    {
        make_data_path(path, sizeof(path), "gfx/SmoothBumpTile");
        f = fopen(path, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            long len = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (len > 0) {
                g_smooth_bump_tile_data = (uint8_t *)shared_texture_alloc((size_t)len);
#ifdef AB3D_AMIGA
                if(!g_smooth_bump_tile_data)amiga_report_fast_memory_failure("smooth bump texture",(size_t)len);
#endif
                if (g_smooth_bump_tile_data &&
                    fread(g_smooth_bump_tile_data, 1, (size_t)len, f) == (size_t)len) {
                    g_renderer.smooth_bump_tile = g_smooth_bump_tile_data;
#ifdef AB3D_AMIGA
                    smooth_bytes=len;
#endif
                    printf("[IO] SmoothBumpTile: %ld bytes from %s\n", len, path);
                } else {
                    shared_texture_free(g_smooth_bump_tile_data);
                    g_smooth_bump_tile_data = NULL;
                }
            }
            fclose(f);
        } else {
            io_fatal_missing("SmoothBumpTile", path);
        }
    }

    /* BumpPalScaled */
    {
        make_data_path(path, sizeof(path), "pal/BumpPalScaled");
        f = fopen(path, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            long len = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (len > 0) {
                g_bump_pal_data = (uint8_t *)malloc((size_t)len);
#ifdef AB3D_AMIGA
                if(!g_bump_pal_data)amiga_report_fast_memory_failure("bump palette",(size_t)len);
#endif
                if (g_bump_pal_data && fread(g_bump_pal_data, 1, (size_t)len, f) == (size_t)len) {
                    g_renderer.bump_pal = g_bump_pal_data;
#ifdef AB3D_AMIGA
                    bump_pal_bytes=len;
#endif
                    renderer_pixel_prepare_palette(g_bump_pal_data, (size_t)len);
                    printf("[IO] BumpPalScaled: %ld bytes from %s\n", len, path);
                } else {
                    free(g_bump_pal_data);
                    g_bump_pal_data = NULL;
                }
            }
            fclose(f);
        } else {
            io_fatal_missing("BumpPalScaled", path);
        }
    }

    /* SmoothBumpPalScaled */
    {
        make_data_path(path, sizeof(path), "pal/SmoothBumpPalScaled");
        f = fopen(path, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            long len = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (len > 0) {
                g_smooth_bump_pal_data = (uint8_t *)malloc((size_t)len);
#ifdef AB3D_AMIGA
                if(!g_smooth_bump_pal_data)amiga_report_fast_memory_failure("smooth bump palette",(size_t)len);
#endif
                if (g_smooth_bump_pal_data &&
                    fread(g_smooth_bump_pal_data, 1, (size_t)len, f) == (size_t)len) {
                    g_renderer.smooth_bump_pal = g_smooth_bump_pal_data;
#ifdef AB3D_AMIGA
                    smooth_pal_bytes=len;
#endif
                    renderer_pixel_prepare_palette(g_smooth_bump_pal_data, (size_t)len);
                    printf("[IO] SmoothBumpPalScaled: %ld bytes from %s\n", len, path);
                } else {
                    free(g_smooth_bump_pal_data);
                    g_smooth_bump_pal_data = NULL;
                }
            }
            fclose(f);
        } else {
            io_fatal_missing("SmoothBumpPalScaled", path);
        }
    }

#ifdef AB3D_DOS
    dos_raster_prepare_floor(0,g_renderer.floor_tile,g_renderer.floor_pal);
    dos_raster_prepare_floor(1,g_renderer.bump_tile,
        g_renderer.bump_pal?g_renderer.bump_pal:g_renderer.floor_pal);
    dos_raster_prepare_floor(2,g_renderer.smooth_bump_tile?g_renderer.smooth_bump_tile:g_renderer.bump_tile,
        g_renderer.smooth_bump_pal?g_renderer.smooth_bump_pal:
        (g_renderer.bump_pal?g_renderer.bump_pal:g_renderer.floor_pal));
#elif defined(AB3D_AMIGA)
    if(floor_bytes>=65536 && floor_pal_bytes>=7680)
        amiga_prepare_floor_texture(0,g_renderer.floor_tile,g_renderer.floor_pal,16);
    const uint8_t *bump_pal=g_renderer.bump_pal?g_renderer.bump_pal:g_renderer.floor_pal;
    size_t bump_palette_bytes=g_renderer.bump_pal?bump_pal_bytes:floor_pal_bytes;
    if(bump_bytes>=65536 && bump_palette_bytes>=7680)
        amiga_prepare_floor_texture(1,g_renderer.bump_tile,bump_pal,16);
    const uint8_t *smooth_tile=g_renderer.smooth_bump_tile?g_renderer.smooth_bump_tile:g_renderer.bump_tile;
    const uint8_t *smooth_pal=g_renderer.smooth_bump_pal?g_renderer.smooth_bump_pal:bump_pal;
    if((g_renderer.smooth_bump_tile?smooth_bytes:bump_bytes)>=65536 &&
       (g_renderer.smooth_bump_pal?smooth_pal_bytes:bump_palette_bytes)>=7680)
        amiga_prepare_floor_texture(2,smooth_tile,smooth_pal,1);
#endif

    /* Optional Amiga water assets (used for textured water + underwater tint parity). */
    shared_texture_free(g_water_file_data);
    g_water_file_data = NULL;
    g_water_file_size = 0;
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    g_water_source_view=(WaterSourceView){0};
#endif
    free(g_water_brighten_data);
    g_water_brighten_data = NULL;
    g_water_brighten_size = 0;

    {
        make_data_path(path, sizeof(path), "includes/WaterFile");
        f = fopen(path, "rb");
        if (!f) {
            make_data_path(path, sizeof(path), "helper/WaterFile");
            f = fopen(path, "rb");
        }
        if (f) {
            fseek(f, 0, SEEK_END);
            long len = ftell(f);
            fseek(f, 0, SEEK_SET);
#ifdef AB3D_DOS
            /* Consume the transport header before taking a resident bank. */
            uint8_t header[WATER_NATIVE_HEADER_BYTES];
            if(len<0 || fread(header,1,sizeof(header),f)!=sizeof(header) ||
               !water_native_payload_size(header,(size_t)len)) {
                fprintf(stderr,"[IO] Invalid ABW1 water header/length: %s; rebuild the DOS asset package\n",path);exit(1);
            }
            len=WATER_FILE_BYTES;
#endif
            if (len > 0) {
                g_water_file_data = (uint8_t *)shared_texture_alloc((size_t)len);
#ifdef AB3D_AMIGA
                if(!g_water_file_data)amiga_report_fast_memory_failure("water texture",(size_t)len);
#endif
                if (g_water_file_data && fread(g_water_file_data, 1, (size_t)len, f) == (size_t)len) {
                    g_water_file_size = (size_t)len;
                    printf("[IO] WaterFile: %ld bytes from %s\n", len, path);
                } else {
                    shared_texture_free(g_water_file_data);
                    g_water_file_data = NULL;
                    g_water_file_size = 0;
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
                    g_water_source_view=(WaterSourceView){0};
#endif
                }
            }
            fclose(f);
        } else {
            io_fatal_missing("WaterFile", path);
        }
    }

    {
        make_data_path(path, sizeof(path), "helper/OldBrightenFile");
        f = fopen(path, "rb");
        if (!f) {
            make_data_path(path, sizeof(path), "includes/OldBrightenFile");
            f = fopen(path, "rb");
        }
        if (f) {
            fseek(f, 0, SEEK_END);
            long len = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (len > 0) {
                g_water_brighten_data = (uint8_t *)malloc((size_t)len);
#ifdef AB3D_AMIGA
                if(!g_water_brighten_data)amiga_report_fast_memory_failure("water palette",(size_t)len);
#endif
                if (g_water_brighten_data &&
                    fread(g_water_brighten_data, 1, (size_t)len, f) == (size_t)len) {
                    g_water_brighten_size = (size_t)len;
                    printf("[IO] OldBrightenFile: %ld bytes from %s\n", len, path);
                } else {
                    free(g_water_brighten_data);
                    g_water_brighten_data = NULL;
                    g_water_brighten_size = 0;
                }
            }
            fclose(f);
        } else {
            io_fatal_missing("OldBrightenFile", path);
        }
    }

    if (!g_floor_tile_data)         io_fatal_missing("floor tile", "");
    if (!g_floor_pal_data)          io_fatal_missing("FloorPalScaled", "");
    if (!g_bump_tile_data)          io_fatal_missing("BumpTile", "");
    if (!g_smooth_bump_tile_data)   io_fatal_missing("SmoothBumpTile", "");
    if (!g_bump_pal_data)           io_fatal_missing("BumpPalScaled", "");
    if (!g_smooth_bump_pal_data)    io_fatal_missing("SmoothBumpPalScaled", "");
    if (!g_water_file_data)         io_fatal_missing("WaterFile", "");
    if (!g_water_brighten_data)     io_fatal_missing("OldBrightenFile", "");

#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    water_source_prepare(&g_water_source_view,g_water_file_data,g_water_file_size);
    renderer_set_prepared_water_assets(&g_water_source_view,g_water_brighten_data,g_water_brighten_size);
#else
    renderer_set_water_assets(g_water_file_data, g_water_file_size,
                              g_water_brighten_data, g_water_brighten_size);
#endif
}

/* Lowercase the filename segment only (MEMFS / Linux are case-sensitive; Amiga dumps use mixed case). */
static void io_path_filename_to_lower(char *path)
{
    char *p = strrchr(path, '/');
    char *b = strrchr(path, '\\');
    if (b && (!p || b > p)) p = b;
    if (p) p++; else p = path;
    for (; *p; p++) *p = (char)tolower((unsigned char)*p);
}

/* Amiga AB3DI.s BackPicture: incbin "data/gfx/backfile" — 16-bit BE color words, 432x38, column-major
 * (32832 bytes). Palette is in the pixels; copper chunky uses the same 0x0RGB words (no backpal file). */
void io_load_sky(void)
{
    printf("[IO] Loading sky backdrop...\n");
    io_scene_free(g_sky_file_data);
    g_sky_file_data = NULL;

    char path[512];
    char sky_path[512];
    FILE *f = NULL;
    /* Repo ships Amiga-style names (e.g. BackFile); try those after canonical lowercase paths. */
    static const char *sky_data[] = {
        "gfx/backfile",
        "gfx/BackFile",
        NULL
    };
    sky_path[0] = '\0';
    for (int i = 0; sky_data[i] && !f; i++) {
        make_data_path(path, sizeof(path), sky_data[i]);
        snprintf(sky_path, sizeof(sky_path), "%s", path);
        f = fopen(path, "rb");
        if (!f) {
            char alt[512];
            snprintf(alt, sizeof(alt), "%s", path);
            io_path_filename_to_lower(alt);
            if (strcmp(alt, path) != 0) {
                f = fopen(alt, "rb");
                if (f) snprintf(sky_path, sizeof(sky_path), "%s", alt);
            }
        }
    }

    static uint8_t sky_pal[768];
    const uint8_t *pal_ptr = NULL;
    {
        FILE *pf = NULL;
        char palpath[512];
        static const char *pal_data[] = {
            "gfx/backpal",
            "gfx/BackPal",
            NULL
        };
        for (int i = 0; pal_data[i] && !pf; i++) {
            make_data_path(palpath, sizeof(palpath), pal_data[i]);
            pf = fopen(palpath, "rb");
            if (!pf) {
                char alt[512];
                snprintf(alt, sizeof(alt), "%s", palpath);
                io_path_filename_to_lower(alt);
                if (strcmp(alt, palpath) != 0)
                    pf = fopen(alt, "rb");
            }
        }
        if (pf) {
            if (fread(sky_pal, 1, 768, pf) == 768)
                pal_ptr = sky_pal;
            fclose(pf);
        }
    }

    if (!f) {
        io_fatal_missing("sky backfile", sky_path[0] ? sky_path : path);
    }

    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (len <= 0) {
        fclose(f);
        io_fatal_missing("sky backfile (invalid length)", path);
    }

    g_sky_file_data = (uint8_t *)io_scene_alloc(SCENE_SKY,(size_t)len);
#ifdef AB3D_AMIGA
    if(!g_sky_file_data)amiga_report_fast_memory_failure("sky texture",(size_t)len);
#endif
    if (!g_sky_file_data || fread(g_sky_file_data, 1, (size_t)len, f) != (size_t)len) {
        io_scene_free(g_sky_file_data);
        g_sky_file_data = NULL;
        fclose(f);
        io_fatal_missing("sky backfile (read failed)", path);
    }
    fclose(f);

    int tw = 432;
    int th = 38;
    /* Classic backfile: 432 cols x 38 rows x 2 bytes, column-major (76 bytes/column). */
    if (len == 32832) {
        tw = 432;
        th = 38;
    } else if (len % 432 == 0 && (len / 432) % 2 == 0) {
        tw = 432;
        th = (int)((len / 432) / 2);
        if (th < 1) th = 1;
    } else if (len % 256 == 0) {
        tw = 256;
        th = (int)(len / 256);
        if (th < 1) th = 1;
    } else {
        tw = 256;
        th = (int)(len / 256);
        if (th < 1) th = 1;
    }

    printf("[IO] Sky: %dx%d (%ld bytes)%s\n", tw, th, len,
           pal_ptr ? ", + index palette" : " (Amiga 12-bit words)");
    renderer_set_sky_assets(g_sky_file_data, tw, th, (size_t)len, pal_ptr);
}

/* Try opening a file from executable-local data/ via subpath. */
static FILE *open_gun_file(const char *subpath, const char *filename, char *path_out, size_t path_size)
{
    FILE *f = NULL;
    if (filename && filename[0]) {
        char replacement_subpath[256];
        snprintf(replacement_subpath, sizeof(replacement_subpath), "replacements/weapons/%s", filename);
        make_data_path(path_out, path_size, replacement_subpath);
        f = fopen(path_out, "rb");
        if (f) return f;
    }
    make_data_path(path_out, path_size, subpath);
    f = fopen(path_out, "rb");
    if (f) return f;
    {
        char alt[512];
        snprintf(alt, sizeof(alt), "%s", path_out);
        io_path_filename_to_lower(alt);
        if (strcmp(alt, path_out) != 0) {
            f = fopen(alt, "rb");
            if (f) {
                snprintf(path_out, path_size, "%s", alt);
                return f;
            }
        }
    }
    /* MEMFS is case-sensitive; Amiga / Windows trees may use NewGunsInHand.* */
    if (filename && strcmp(filename, "newgunsinhand.pal") == 0) {
        static const char *pal_alts[] = {
            "pal/NewGunsInHand.pal",
            "includes/NewGunsInHand.pal",
        };
        for (size_t i = 0; i < sizeof(pal_alts) / sizeof(pal_alts[0]); i++) {
            make_data_path(path_out, path_size, pal_alts[i]);
            f = fopen(path_out, "rb");
            if (f) return f;
        }
    } else if (filename && strcmp(filename, "newgunsinhand.wad") == 0) {
        make_data_path(path_out, path_size, "includes/NewGunsInHand.wad");
        f = fopen(path_out, "rb");
        if (f) return f;
    } else if (filename && strcmp(filename, "newgunsinhand.ptr") == 0) {
        make_data_path(path_out, path_size, "includes/NewGunsInHand.ptr");
        f = fopen(path_out, "rb");
        if (f) return f;
    }
    return NULL;
}

/* -----------------------------------------------------------------------
 * Gun overlay (newgunsinhand.wad + .ptr + .pal)
 * Required for drawing the in-hand gun; if missing, no gun is drawn.
 * ----------------------------------------------------------------------- */
#define GUN_PTR_FRAME_SIZE (96 * 4)
#define GUN_PTR_MIN_SIZE   (GUN_PTR_FRAME_SIZE * 28)

static void io_release_gun_graphics(void)
{
#if defined(AB3D_DOS) && (defined(AB3D_NATIVE_RGB565) || defined(AB3D_DOS_INDEXED))
    /* The cache depends on shared gun assets, view size, weapon and palette,
     * not level geometry. Keep it across quickloads; invalidate at its owner. */
    renderer_dos_release_gun_frames();
#endif
    io_scene_free((void *)g_renderer.gun_wad);io_scene_free((void *)g_renderer.gun_ptr);io_scene_free((void *)g_renderer.gun_pal);
    g_renderer.gun_wad=g_renderer.gun_ptr=g_renderer.gun_pal=NULL;
    g_renderer.gun_wad_size=g_renderer.gun_ptr_size=0;
}

#ifdef AB3D_DOS
/* ABS1 is the mandatory DOS sprite transport format. Read its header before
 * allocating so only the original word payload occupies the resident banks. */
static size_t io_dos_sprite_begin(FILE *file,const char *path)
{
    uint8_t header[SPRITE_NATIVE_HEADER_BYTES];
    if (fseek(file,0,SEEK_END)) {
        fprintf(stderr,"[IO] Cannot seek native sprite: %s\n",path);exit(1);
    }
    long bytes=ftell(file);
    if (bytes<SPRITE_NATIVE_HEADER_BYTES || fseek(file,0,SEEK_SET) ||
        fread(header,1,sizeof(header),file)!=sizeof(header)) {
        fprintf(stderr,"[IO] Cannot read native sprite header: %s\n",path);exit(1);
    }
    size_t payload=sprite_native_payload_size(header,(size_t)bytes);
    if (!payload) {
        fprintf(stderr,"[IO] Invalid ABS1 sprite header/length: %s; rebuild the DOS asset package\n",path);exit(1);
    }
    return payload;
}

static int io_load_dos_sprite(const char *path,uint8_t **out_data,size_t *out_size)
{
    FILE *file=fopen(path,"rb");
    if (!file) return 0;
    size_t bytes=io_dos_sprite_begin(file,path);
    uint8_t *data=malloc(bytes);
    if (!data) {
        fprintf(stderr,"[IO] Out of memory loading native sprite %s (%lu bytes)\n",path,(unsigned long)bytes);
        dos_memory_report("sprite allocation failed");exit(1);
    }
    if (fread(data,1,bytes,file)!=bytes) {
        fprintf(stderr,"[IO] Native sprite read failed: %s\n",path);exit(1);
    }
    fclose(file);*out_data=data;*out_size=bytes;
    return 1;
}
#endif

void io_load_gun_graphics(void)
{
    printf("[IO] Loading gun graphics...\n");
    extern RendererState g_renderer;
    io_release_gun_graphics();

    g_renderer.gun_wad = NULL;
    g_renderer.gun_ptr = NULL;
    g_renderer.gun_pal = NULL;
    g_renderer.gun_wad_size = 0;

    char path[512];
    FILE *f;

    f = open_gun_file("includes/newgunsinhand.wad", "newgunsinhand.wad", path, sizeof(path));
    if (f) {
#ifdef AB3D_DOS
        long len=(long)io_dos_sprite_begin(f,path);
#else
        fseek(f, 0, SEEK_END);
        long len = ftell(f);
        fseek(f, 0, SEEK_SET);
#endif
        uint8_t *data = (uint8_t *)io_scene_alloc(SCENE_GUN_WAD,(size_t)len);
        if (data) {
            if (fread(data, 1, (size_t)len, f) == (size_t)len) {
                g_renderer.gun_wad = data;
                g_renderer.gun_wad_size = (size_t)len;
                printf("[IO] Gun WAD: %ld bytes from %s\n", len, path);
            } else {
                io_scene_free(data);
            }
        }
        fclose(f);
    } else {
        io_fatal_missing("gun WAD", path);
    }

    f = open_gun_file("includes/newgunsinhand.ptr", "newgunsinhand.ptr", path, sizeof(path));
    if (f) {
        fseek(f, 0, SEEK_END);
        long len = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (len >= (long)GUN_PTR_MIN_SIZE) {
            uint8_t *data = (uint8_t *)io_scene_alloc(SCENE_GUN_PTR,(size_t)len);
            if (data && fread(data, 1, (size_t)len, f) == (size_t)len) {
                g_renderer.gun_ptr = data;
                g_renderer.gun_ptr_size = (size_t)len;
                printf("[IO] Gun PTR: %ld bytes from %s\n", len, path);
            } else if (data) {
                io_scene_free(data);
            }
        } else {
            io_fatal_missing("gun PTR (too small)", path);
        }
        fclose(f);
    } else {
        io_fatal_missing("gun PTR", path);
    }

    f = open_gun_file("pal/newgunsinhand.pal", "newgunsinhand.pal", path, sizeof(path));
    if (!f) {
        f = open_gun_file("includes/newgunsinhand.pal", "newgunsinhand.pal", path, sizeof(path));
    }
    if (f) {
        uint8_t *data = (uint8_t *)io_scene_alloc(SCENE_GUN_PAL,64);
        if (data && fread(data, 1, 64, f) == 64) {
            g_renderer.gun_pal = data;
            printf("[IO] Gun PAL: 64 bytes from %s\n", path);
        } else if (data) {
            io_scene_free(data);
        }
        fclose(f);
    } else {
        io_fatal_missing("gun PAL", path);
    }

    if (g_renderer.gun_wad && g_renderer.gun_ptr && g_renderer.gun_pal) {
#if defined(AB3D_DOS) && (defined(AB3D_NATIVE_RGB565) || defined(AB3D_DOS_INDEXED))
        renderer_dos_prepare_gun_cache();
#endif
        printf("[IO] Gun graphics loaded successfully\n");
    } else {
        if (!g_renderer.gun_wad) io_fatal_missing("gun WAD", "data/includes/newgunsinhand.wad");
        if (!g_renderer.gun_ptr) io_fatal_missing("gun PTR", "data/includes/newgunsinhand.ptr");
        if (!g_renderer.gun_pal) io_fatal_missing("gun PAL", "data/pal/newgunsinhand.pal");
    }
}

/* -----------------------------------------------------------------------
 * Texture dump: write all loaded textures as BMP files into textures/
 *
 * Wall textures: 2048-byte LUT + packed pixel data (3×5-bit texels per
 * 16-bit word, vertical strips). Decoded at middle brightness to 32bpp ARGB.
 * Floor: 256×256 8-bit with 4-way interleaving, using floor_pal if loaded.
 * ----------------------------------------------------------------------- */
/* Override dimensions for textures that infer wrong (e.g. multiple exact fits). -1 = use inferred. */
static const struct { int index; int cols; int rows; } wall_dump_dim_override[] = {
    {  6, 195,  64 },  /* rock.wad: 64 rows, 65 strips (8320 bytes; inference ambiguous with 32 rows) */
    {  8, 126, 128 },  /* BIGDOOR.wad: 128 rows, 42 strips */
    { 10, 258, 128 },  /* dirt.wad: 128 rows, 86 strips (22016 bytes; inference picks 64) */
    { 11,  66,  32 },  /* switches.wad: 32 rows, 22 strips (not 33x64) */
    { 12, 258, 128 },  /* shinymetal.wad: 128 rows, 86 strips */
    { -1, 0, 0 }
};

/* Compute wall texture rows and valshift from pixel size (and overrides). Used by load and dump. */
static void wall_texture_dims_from_size(int index, int pixel_size, int *out_rows, int *out_valshift)
{
    for (int o = 0; wall_dump_dim_override[o].index >= 0; o++) {
        if (wall_dump_dim_override[o].index == index) {
            *out_rows = wall_dump_dim_override[o].rows;
            *out_valshift = (*out_rows == 128) ? 7 : (*out_rows == 64) ? 6 : (*out_rows == 32) ? 5 : (*out_rows == 16) ? 4 : 6;
            return;
        }
    }
    int valshift = -1;
    for (int vs = 6; vs >= 3; vs--) {
        int bps = (1 << vs) * 2;
        if (pixel_size % bps == 0) {
            valshift = vs;
            break;
        }
    }
    if (valshift < 0) {
        int best_strips = 0;
        for (int vs = 6; vs >= 3; vs--) {
            int bps = (1 << vs) * 2;
            int s = pixel_size / bps;
            if (s > best_strips) {
                best_strips = s;
                valshift = vs;
            }
        }
    }
    if (valshift < 0) valshift = 6;
    *out_valshift = valshift;
    *out_rows = 1 << valshift;
}

static uint32_t amiga12_to_argb(uint16_t w)
{
    uint32_t r4 = (w >> 8) & 0xF;
    uint32_t g4 = (w >> 4) & 0xF;
    uint32_t b4 = w & 0xF;
    return 0xFF000000u | (r4 * 0x11u << 16) | (g4 * 0x11u << 8) | (b4 * 0x11u);
}

static int write_bmp(const char *path, int width, int height, const uint32_t *argb)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;

    int row_bytes = width * 4;
    int pad = (4 - (row_bytes & 3)) & 3;
    int row_stride = row_bytes + pad;
    int image_size = row_stride * height;
    int file_size = 14 + 40 + image_size;

    /* BMP file header (14 bytes) */
    uint8_t fh[14] = {
        'B', 'M',
        (uint8_t)(file_size), (uint8_t)(file_size >> 8), (uint8_t)(file_size >> 16), (uint8_t)(file_size >> 24),
        0, 0, 0, 0,
        54, 0, 0, 0  /* pixel data offset */
    };
    fwrite(fh, 1, 14, f);

    /* DIB header (40 bytes) */
    uint8_t ih[40] = { 0 };
    ih[0] = 40;  /* header size */
    *(int32_t*)(ih + 4) = width;
    *(int32_t*)(ih + 8) = height;
    ih[12] = 1; ih[13] = 0;  /* planes */
    ih[14] = 32; ih[15] = 0; /* bits per pixel */
    *(int32_t*)(ih + 16) = 0;  /* compression */
    *(int32_t*)(ih + 20) = image_size;
    fwrite(ih, 1, 40, f);

    /* Pixels: BMP is bottom-up, 32bpp stored as BGRA */
    uint8_t pad_buf[4] = { 0, 0, 0, 0 };
    for (int y = height - 1; y >= 0; y--) {
        const uint32_t *row = argb + (size_t)y * width;
        for (int x = 0; x < width; x++) {
            uint32_t c = row[x];
            uint8_t b = (uint8_t)(c);
            uint8_t g = (uint8_t)(c >> 8);
            uint8_t r = (uint8_t)(c >> 16);
            uint8_t a = (uint8_t)(c >> 24);
            fputc(b, f); fputc(g, f); fputc(r, f); fputc(a, f);
        }
        fwrite(pad_buf, 1, pad, f);
    }

    fclose(f);
    return 0;
}

void io_dump_textures(void)
{
    extern RendererState g_renderer;
    MKDIR("textures");

    const int lut_brightness = 16;  /* middle brightness block */
    const int lut_block_off = lut_brightness * 64;

    for (int i = 0; wall_texture_table[i].name != NULL && i < MAX_WALL_TILES; i++) {
        const uint8_t *pal = g_renderer.wall_palettes[i];
        const uint8_t *tex = g_renderer.walltiles[i];
        if (!pal || !tex) continue;

        /* Use actual loaded size when available so dimensions match the real data. */
        int pixel_size;
        if (g_wall_loaded_size[i] > 2048)
            pixel_size = (int)(g_wall_loaded_size[i] - 2048);
        else
            pixel_size = wall_texture_table[i].unpacked_size - 2048;
        if (pixel_size <= 0) continue;

        int rows, valshift;
        wall_texture_dims_from_size(i, pixel_size, &rows, &valshift);
        int bytes_per_strip = (1 << valshift) * 2;
        int strips = pixel_size / bytes_per_strip;
        int cols = strips * 3;

        uint32_t *argb = (uint32_t *)malloc((size_t)cols * rows * sizeof(uint32_t));
        if (!argb) continue;

        for (int tex_col = 0; tex_col < cols; tex_col++) {
            int strip_index = tex_col / 3;
            int pack_mode = tex_col % 3;
            int strip_offset = strip_index << (valshift + 1);

            for (int ty = 0; ty < rows; ty++) {
                int byte_off = strip_offset + ty * 2;
                if (byte_off + 2 > pixel_size) break;

                uint8_t texel5;
#if defined(AB3D_DOS) && (defined(AB3D_NATIVE_RGB565) || defined(AB3D_DOS_INDEXED))
                texel5 = dos_wall_column(tex,tex_col,rows)[ty];
#else
                uint16_t word = ((uint16_t)tex[byte_off] << 8) | (uint16_t)tex[byte_off + 1];
                switch (pack_mode) {
                case 0:  texel5 = (uint8_t)(word & 31);         break;
                case 1:  texel5 = (uint8_t)((word >> 5) & 31);  break;
                default: texel5 = (uint8_t)((word >> 10) & 31); break;
                }
#endif

                int lut_off = lut_block_off + texel5 * 2;
                uint16_t color_word = renderer_pixel_to_c12(renderer_pixel_from_palette(pal + lut_off));
                argb[ty * cols + tex_col] = amiga12_to_argb(color_word);
            }
        }

        char path[256];
        snprintf(path, sizeof(path), "textures/wall_%02d.bmp", i);
        if (write_bmp(path, cols, rows, argb) == 0) {
            printf("[IO] Dumped %s (%dx%d)\n", path, cols, rows);
        }
        free(argb);
    }

    /* Floor texture: 64×64 per tile (game uses U,V & 63), index = ((tv<<8)|tu)*4 */
    if (g_renderer.floor_tile) {
        const uint8_t *tex = g_renderer.floor_tile;
        const uint8_t *pal = g_renderer.floor_pal;
        int pal_level = 7;
        if (pal_level > 14) pal_level = 14;
        const uint8_t *lut = pal ? pal + pal_level * 512 : NULL;

        uint32_t *argb = (uint32_t *)malloc(64 * 64 * sizeof(uint32_t));
        if (argb) {
            for (int v = 0; v < 64; v++) {
                for (int u = 0; u < 64; u++) {
                    int idx = ((v << 8) | u) * 4;
                    uint8_t texel = tex[idx];
                    uint32_t c;
                    if (lut) {
                        uint16_t cw = renderer_pixel_to_c12(renderer_pixel_from_palette(lut + texel * 2));
                        c = amiga12_to_argb(cw);
                    } else {
                        uint32_t g = (uint32_t)texel * 0x010101u;
                        c = 0xFF000000u | g;
                    }
                    argb[v * 64 + u] = c;
                }
            }
            if (write_bmp("textures/floor.bmp", 64, 64, argb) == 0) {
                printf("[IO] Dumped textures/floor.bmp (64x64)\n");
            }
            free(argb);
        }
    }

    printf("[IO] Texture dump complete. Check the textures/ folder.\n");
}

/* Object sprite files (ObjDraw3.ChipRam.s Objects, LoadFromDisk.s OBJ_NAMES).
 * Index = objVectNumber (object data offset 8). NULL = no file / use placeholder.
 *
 * Amiga format: each object type has 3 files:
 *   .wad = packed pixel data (3 five-bit pixels per 16-bit word)
 *   .ptr = column pointer table (4 bytes per column)
 *   .pal = brightness-graded palette (15 levels * 32 colors * 2 bytes) */
static const char *sprite_wad_names[MAX_SPRITE_TYPES] = {
    "ALIEN2.wad",           /* 0 */
    "PICKUPS.wad",          /* 1 */
    "bigbullet.wad",        /* 2 */
    NULL,                   /* 3 ugly monster (missing) */
    "flyingalien.wad",      /* 4 */
    "keys.wad",             /* 5 */
    "rockets.wad",          /* 6 */
    "barrel.wad",           /* 7 */
    "explosion.wad",        /* 8 */
    "newgunsinhand.wad",    /* 9 */
    "newmarine.wad",        /* 10 */
    "BIGSCARYALIEN.wad",    /* 11 */
    "lamps.wad",            /* 12 */
    "worm.wad",             /* 13 */
    "bigclaws.wad",         /* 14 */
    "tree.wad",             /* 15 */
    "newmarine.wad",        /* 16 tough marine (shared with 10) */
    "newmarine.wad",        /* 17 flame marine (shared with 10) */
    NULL, NULL
};

static const char *sprite_ptr_names[MAX_SPRITE_TYPES] = {
    "ALIEN2.ptr",           /* 0 */
    "PICKUPS.ptr",          /* 1 */
    "bigbullet.ptr",        /* 2 */
    NULL,                   /* 3 */
    "flyingalien.ptr",      /* 4 */
    "keys.ptr",             /* 5 */
    "rockets.ptr",          /* 6 */
    "barrel.ptr",           /* 7 */
    "explosion.ptr",        /* 8 */
    "newgunsinhand.ptr",    /* 9 */
    "newmarine.ptr",        /* 10 */
    "BIGSCARYALIEN.ptr",    /* 11 */
    "lamps.ptr",            /* 12 */
    "worm.ptr",             /* 13 */
    "bigclaws.ptr",         /* 14 */
    "tree.ptr",             /* 15 */
    "newmarine.ptr",        /* 16 */
    "newmarine.ptr",        /* 17 */
    NULL, NULL
};

static const char *sprite_pal_names[MAX_SPRITE_TYPES] = {
    "alien2.pal",           /* 0 */
    "PICKUPS.PAL",          /* 1 */
    "bigbullet.pal",        /* 2 */
    NULL,                   /* 3 */
    "FLYINGalien.pal",      /* 4 */
    "keys.pal",             /* 5 */
    "ROCKETS.pal",          /* 6 */
    "BARREL.pal",           /* 7 */
    "explosion.pal",        /* 8 */
    "newgunsinhand.pal",    /* 9 */
    "newmarine.pal",        /* 10 */
    "BIGSCARYALIEN.pal",    /* 11 */
    "LAMPS.pal",            /* 12 */
    "worm.pal",             /* 13 */
    "bigclaws.pal",         /* 14 */
    "tree.pal",             /* 15 */
    "toughmutant.pal",      /* 16 */
    "flamemutant.pal",      /* 17 */
    NULL, NULL
};

static uint8_t *g_sprite_data[MAX_SPRITE_TYPES];
static uint8_t *g_sprite_ptr_data[MAX_SPRITE_TYPES];
static uint8_t *g_sprite_pal_store[MAX_SPRITE_TYPES];

static void io_sprite_clear_texel(uint8_t *wad, size_t wad_size,
                                  const uint8_t *ptr_data, size_t ptr_size,
                                  uint32_t ptr_offset, int row)
{
    if (!wad || !ptr_data || row < 0) return;
    if (ptr_offset + 4u > ptr_size) return;

    const uint8_t *entry = ptr_data + ptr_offset;
    uint32_t mode = (uint32_t)entry[0];
    uint32_t wad_off = ((uint32_t)entry[1] << 16)
                     | ((uint32_t)entry[2] << 8)
                     | (uint32_t)entry[3];
    if (mode > 2u) return;

    wad_off += (uint32_t)row * 2u;
    if (wad_off + 1u >= wad_size) return;

    uint16_t word = sprite_word_read(wad+wad_off);
    word = (uint16_t)(word & (uint16_t)~(0x1Fu << (mode * 5u)));
    sprite_word_write(wad+wad_off,word);
}

static void io_apply_sprite_asset_fixes(int slot, uint8_t *wad, size_t wad_size,
                                        const uint8_t *ptr_data, size_t ptr_size)
{
    if (!wad || !ptr_data) return;

    if (slot == 0) {
        /* ALIEN2 gib subframes (16..31) are sampled as 16x16 cells using frame-table
         * ptr offsets + down_strip. Clear tiny detached texels that can appear as
         * distant floating red dots. */
        io_sprite_clear_texel(wad, wad_size, ptr_data, ptr_size,
                              (uint32_t)(4 * (64 * 16) + 0 * 4), 2);      /* frame 16, (0,2) */
        io_sprite_clear_texel(wad, wad_size, ptr_data, ptr_size,
                              (uint32_t)(4 * (64 * 16 + 48) + 1 * 4), 0); /* frame 19, (1,0) */
        io_sprite_clear_texel(wad, wad_size, ptr_data, ptr_size,
                              (uint32_t)(4 * (64 * 16 + 48) + 0 * 4), 1); /* frame 19, (0,1) */

        /* ALIEN2 frame 32 (death pose) has three detached single-pixel artifacts. */
        io_sprite_clear_texel(wad, wad_size, ptr_data, ptr_size,
                              (uint32_t)(4 * (64 * 17) + 0 * 4), 3);      /* frame 32, (0,3) */
        io_sprite_clear_texel(wad, wad_size, ptr_data, ptr_size,
                              (uint32_t)(4 * (64 * 17) + 0 * 4), 7);      /* frame 32, (0,7) */
        io_sprite_clear_texel(wad, wad_size, ptr_data, ptr_size,
                              (uint32_t)(4 * (64 * 17) + 63 * 4), 50);    /* frame 32, (63,50) */
    }

    if (slot == 14) {
        /* BigClaws death frame 3 has a detached texel at frame origin. */
        io_sprite_clear_texel(wad, wad_size, ptr_data, ptr_size,
                              (uint32_t)(3 * 128 * 4), 0);
    }
}

/* Some legacy sprite slots are referenced by code paths but have no standalone
 * WAD/PTR assets in this data set. Keep them non-fatal in strict mode. */
static int sprite_slot_required(int slot)
{
    return (slot != 11); /* BIGSCARYALIEN */
}

/* Try loading a file from includes/ or pal/ directories. */
static int load_sprite_file(const char *name, const char *prefix,
                            uint8_t **out_data, size_t *out_size)
{
    char subpath[256], path[512];
    char stem[256], ext[32];
    *out_data = NULL;
    *out_size = 0;

    /* Try includes/<name> */
    snprintf(subpath, sizeof(subpath), "includes/%s", name);
    make_data_path(path, sizeof(path), subpath);
#ifdef AB3D_DOS
    const char *extension=strrchr(name,'.');
    if (extension && !strcmp(extension,".wad"))
        return io_load_dos_sprite(path,out_data,out_size);
#endif
    if (sb_load_file(path, out_data, out_size) == 0 && *out_data && *out_size > 0)
        return 1;
    {
        char alt[512];
        snprintf(alt, sizeof(alt), "%s", path);
        io_path_filename_to_lower(alt);
        if (strcmp(alt, path) != 0) {
            if (sb_load_file(alt, out_data, out_size) == 0 && *out_data && *out_size > 0)
                return 1;
        }
    }
    /* MEMFS: try UPPERCASE stem (e.g. includes/ROCKETS.wad) */
    if (sscanf(name, "%255[^.].%31s", stem, ext) == 2) {
        for (char *s = stem; *s; s++)
            *s = (char)toupper((unsigned char)*s);
        snprintf(subpath, sizeof(subpath), "includes/%s.%s", stem, ext);
        make_data_path(path, sizeof(path), subpath);
        if (sb_load_file(path, out_data, out_size) == 0 && *out_data && *out_size > 0)
            return 1;
    }

    /* Try <prefix>/<name> (e.g. pal/alien2.pal) */
    if (prefix) {
        snprintf(subpath, sizeof(subpath), "%s/%s", prefix, name);
        make_data_path(path, sizeof(path), subpath);
        if (sb_load_file(path, out_data, out_size) == 0 && *out_data && *out_size > 0)
            return 1;
        {
            char alt[512];
            snprintf(alt, sizeof(alt), "%s", path);
            io_path_filename_to_lower(alt);
            if (strcmp(alt, path) != 0) {
                if (sb_load_file(alt, out_data, out_size) == 0 && *out_data && *out_size > 0)
                    return 1;
            }
        }
        if (sscanf(name, "%255[^.].%31s", stem, ext) == 2) {
            for (char *s = stem; *s; s++)
                *s = (char)toupper((unsigned char)*s);
            snprintf(subpath, sizeof(subpath), "%s/%s.%s", prefix, stem, ext);
            make_data_path(path, sizeof(path), subpath);
            if (sb_load_file(path, out_data, out_size) == 0 && *out_data && *out_size > 0)
                return 1;
        }
    }

    return 0;
}

void io_load_objects(void)
{
    printf("[IO] Loading object sprites...\n");
    extern RendererState g_renderer;

#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
    dos_sprite_alpha_reset();
#endif

    for (int i = 0; i < MAX_SPRITE_TYPES; i++) {
        free(g_sprite_data[i]);       g_sprite_data[i] = NULL;
        free(g_sprite_ptr_data[i]);   g_sprite_ptr_data[i] = NULL;
        free(g_sprite_pal_store[i]);  g_sprite_pal_store[i] = NULL;
        g_renderer.sprite_wad[i] = NULL;  g_renderer.sprite_wad_size[i] = 0;
        g_renderer.sprite_ptr[i] = NULL;  g_renderer.sprite_ptr_size[i] = 0;
        g_renderer.sprite_pal_data[i] = NULL; g_renderer.sprite_pal_size[i] = 0;
    }

    for (int i = 0; i < MAX_SPRITE_TYPES; i++) {
        /* Load .wad (packed pixel data) */
#ifdef AB3D_DOS
        /* ObjDraw3.ChipRam.s Objects shares the marine graphics across its
         * three palettes. Sprite slot 9 also uses the in-hand gun's same files.
         * Only g_sprite_data/ptr_data own allocations; renderer aliases do not. */
        if(i==9) {
            g_renderer.sprite_wad[i]=g_renderer.gun_wad;
            g_renderer.sprite_wad_size[i]=g_renderer.gun_wad_size;
            g_renderer.sprite_ptr[i]=g_renderer.gun_ptr;
            g_renderer.sprite_ptr_size[i]=g_renderer.gun_ptr_size;
        }
        for(int j=0;j<i;j++) {
            if(sprite_wad_names[i] && sprite_wad_names[j] &&
               !strcmp(sprite_wad_names[i],sprite_wad_names[j])) {
                g_renderer.sprite_wad[i]=g_renderer.sprite_wad[j];
                g_renderer.sprite_wad_size[i]=g_renderer.sprite_wad_size[j];
            }
            if(sprite_ptr_names[i] && sprite_ptr_names[j] &&
               !strcmp(sprite_ptr_names[i],sprite_ptr_names[j])) {
                g_renderer.sprite_ptr[i]=g_renderer.sprite_ptr[j];
                g_renderer.sprite_ptr_size[i]=g_renderer.sprite_ptr_size[j];
            }
        }
#endif
        if (sprite_wad_names[i] && !g_renderer.sprite_wad[i]) {
            uint8_t *data = NULL; size_t sz = 0;
            if (load_sprite_file(sprite_wad_names[i], NULL, &data, &sz)) {
                g_sprite_data[i] = data;
                g_renderer.sprite_wad[i] = data;
                g_renderer.sprite_wad_size[i] = sz;
                printf("[IO] Sprite %2d WAD: %s (%zu bytes)\n", i, sprite_wad_names[i], sz);
            } else {
                if (sprite_slot_required(i)) {
                    char path[512];
                    snprintf(path, sizeof(path), "includes/%s", sprite_wad_names[i]);
                    io_fatal_missing("sprite WAD", path);
                }
            }
        }

        /* Load .ptr (column pointer table) */
        if (sprite_ptr_names[i] && !g_renderer.sprite_ptr[i]) {
            uint8_t *data = NULL; size_t sz = 0;
            if (load_sprite_file(sprite_ptr_names[i], NULL, &data, &sz)) {
                g_sprite_ptr_data[i] = data;
                g_renderer.sprite_ptr[i] = data;
                g_renderer.sprite_ptr_size[i] = sz;
                printf("[IO] Sprite %2d PTR: %s (%zu bytes)\n", i, sprite_ptr_names[i], sz);
            } else {
                if (sprite_slot_required(i)) {
                    char path[512];
                    snprintf(path, sizeof(path), "includes/%s", sprite_ptr_names[i]);
                    io_fatal_missing("sprite PTR", path);
                }
            }
        }

        if (g_sprite_data[i] && g_sprite_ptr_data[i]) {
            io_apply_sprite_asset_fixes(i,
                                        g_sprite_data[i], g_renderer.sprite_wad_size[i],
                                        g_sprite_ptr_data[i], g_renderer.sprite_ptr_size[i]);
        }
#if defined(AB3D_DOS) && defined(AB3D_NATIVE_RGB565)
        dos_sprite_alpha_bind((unsigned)i,g_renderer.sprite_wad[i],g_renderer.sprite_wad_size[i],
                               g_renderer.sprite_ptr[i],g_renderer.sprite_ptr_size[i]);
#endif

        /* .pal: embedded tables only (from data/pal via sprite_palettes_data.h). No runtime load. */
        if (sprite_pal_names[i]) {
            if (sprite_pal_embedded_size[i] > 0 && sprite_pal_embedded[i] != NULL) {
                g_renderer.sprite_pal_data[i] = sprite_pal_embedded[i];
                g_renderer.sprite_pal_size[i] = sprite_pal_embedded_size[i];
                printf("[IO] Sprite %2d PAL: table (%zu bytes)\n", i, sprite_pal_embedded_size[i]);
            } else {
                io_fatal_missing("sprite PAL table", sprite_pal_names[i]);
            }
        }
    }
}

static int load_first_existing_file(const char *const *candidates,
                                    uint8_t **out_data, size_t *out_size,
                                    char *picked_path, size_t picked_path_size)
{
    if (!candidates || !out_data || !out_size) return 0;
    *out_data = NULL;
    *out_size = 0;
    if (picked_path && picked_path_size) picked_path[0] = '\0';

    for (int i = 0; candidates[i]; i++) {
        uint8_t *data = NULL;
        size_t sz = 0;
        if (sb_load_file(candidates[i], &data, &sz) == 0 && data && sz > 0) {
            *out_data = data;
            *out_size = sz;
            if (picked_path && picked_path_size)
                snprintf(picked_path, picked_path_size, "%s", candidates[i]);
            return 1;
        }
    }
    return 0;
}

static void io_load_poly_texture_assets(void)
{
    free(g_poly_tex_maps_data);
    g_poly_tex_maps_data = NULL;
    g_poly_tex_maps_size = 0;
    free(g_poly_tex_pal_data);
    g_poly_tex_pal_data = NULL;
    g_poly_tex_pal_size = 0;
    poly_obj_set_texture_assets(NULL, 0, NULL, 0);

    char d_texmaps[512], d_texmaps_inc[512], d_texmaps_disk[512];
    char d_texpal[512], d_texpal_inc[512], d_texpal_disk[512];
    make_data_path(d_texmaps, sizeof(d_texmaps), "texturemaps/TextureMaps");
    make_data_path(d_texmaps_inc, sizeof(d_texmaps_inc), "includes/TextureMaps");
    make_data_path(d_texmaps_disk, sizeof(d_texmaps_disk), "disk/includes/TextureMaps");
    make_data_path(d_texpal, sizeof(d_texpal), "texturemaps/OldTexturePalScaled");
    make_data_path(d_texpal_inc, sizeof(d_texpal_inc), "includes/OldTexturePalScaled");
    make_data_path(d_texpal_disk, sizeof(d_texpal_disk), "disk/includes/OldTexturePalScaled");

    const char *maps_candidates[] = {
        d_texmaps, d_texmaps_inc, d_texmaps_disk,
        NULL
    };
    const char *pal_candidates[] = {
        d_texpal, d_texpal_inc, d_texpal_disk,
        NULL
    };

    char picked_maps[512], picked_pal[512];
    int got_maps = load_first_existing_file(maps_candidates, &g_poly_tex_maps_data,
                                            &g_poly_tex_maps_size,
                                            picked_maps, sizeof(picked_maps));
    int got_pal = load_first_existing_file(pal_candidates, &g_poly_tex_pal_data,
                                           &g_poly_tex_pal_size,
                                           picked_pal, sizeof(picked_pal));

    if (!got_maps || !got_pal) {
        if (g_poly_tex_maps_data) { free(g_poly_tex_maps_data); g_poly_tex_maps_data = NULL; }
        if (g_poly_tex_pal_data)  { free(g_poly_tex_pal_data);  g_poly_tex_pal_data = NULL; }
        g_poly_tex_maps_size = 0;
        g_poly_tex_pal_size = 0;
        io_fatal_missing("3D poly textures (TextureMaps/OldTexturePalScaled)", "");
    }

    printf("[IO] 3D poly TextureMaps: %zu bytes from %s\n", g_poly_tex_maps_size, picked_maps);
    printf("[IO] 3D poly TexturePal : %zu bytes from %s\n", g_poly_tex_pal_size, picked_pal);
    /* DOS owns this palette. Use its storage directly instead of retaining a
     * second 7,680-byte native copy in the polygon renderer. */
    renderer_pixel_prepare_palette(g_poly_tex_pal_data, g_poly_tex_pal_size);
    poly_obj_set_texture_assets(g_poly_tex_maps_data, g_poly_tex_maps_size,
                                g_poly_tex_pal_data, g_poly_tex_pal_size);
}

/* -----------------------------------------------------------------------
 * io_load_vec_objects: load .vec files from data/vectorobjects/ into the
 * POLYOBJECTS table used by draw_3d_vector_object.
 *
 * POLYOBJECTS order (from ObjDraw3.ChipRam.s):
 *   0 = robot      (robot.vec)
 *   1 = medipac    (medipac.vec)
 *   2 = exitsign   (exitsign.vec)
 *   3 = crate      (crate.vec)
 *   4 = terminal   (terminal.vec)
 *   5 = blueind    (blueind.vec)
 *   6 = greenind   (Greenind.vec)
 *   7 = redind     (Redind.vec)
 *   8 = yellowind  (YellowInd.vec  – assembled from YellowInd.vec.s)
 *   9 = gaspipe    (gaspipe.vec)
 * ----------------------------------------------------------------------- */
static const char *g_vec_names[POLY_OBJECTS_COUNT] = {
    "Robot.vec",
    "MediPac.vec",
    "ExitSign.vec",
    "Crate.vec",
    "Terminal.vec",
    "BlueInd.vec",
    "GreenInd.vec",
    "RedInd.vec",
    "YellowInd.vec",
    "GasPipe.vec",
};

void io_load_vec_objects(void)
{
    printf("[IO] Loading 3D vector objects...\n");
    io_load_poly_texture_assets();

    for (int i = 0; i < POLY_OBJECTS_COUNT; i++) {
        free(g_vec_data[i]);
        g_vec_data[i] = NULL;

        char subpath[256], path[512];
        snprintf(subpath, sizeof(subpath), "vectorobjects/%s", g_vec_names[i]);
        make_data_path(path, sizeof(path), subpath);
        FILE *f = fopen(path, "rb");
        if (!f) {
            io_fatal_missing("vector object", path);
        }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz <= 0 || sz > 65536) {
            fclose(f);
            io_fatal_missing("vector object (invalid size)", path);
        }

        g_vec_data[i] = (uint8_t *)malloc((size_t)sz);
        if (!g_vec_data[i]) {
#ifdef AB3D_AMIGA
            amiga_report_fast_memory_failure("3D object data",(size_t)sz);
#endif
            fclose(f);
            io_fatal_missing("vector object (out of memory)", path);
        }

        if (fread(g_vec_data[i], 1, (size_t)sz, f) != (size_t)sz) {
            free(g_vec_data[i]); g_vec_data[i] = NULL; fclose(f);
            io_fatal_missing("vector object (read failed)", path);
        }
        fclose(f);

        if (poly_obj_load(i, g_vec_data[i], (size_t)sz)) {
            printf("[IO] VecObj %d: %s (%ld bytes)\n", i, path, sz);
        } else {
            free(g_vec_data[i]); g_vec_data[i] = NULL;
            io_fatal_missing("vector object (parse failed)", path);
        }
    }
}

void io_load_sfx(void)
{
    /* audio_init() owns the modern SFX bank load; keep the original setup call site. */
}

void io_load_panel(void)
{
    /* HUD/panel resources are owned by the display layer. */
}

void io_load_prefs(char *prefs_buf, int buf_size)
{
    (void)prefs_buf; (void)buf_size;
}
void io_save_prefs(const char *prefs_buf, int buf_size)
{
    (void)prefs_buf; (void)buf_size;
}
void io_load_passwords(void) { }
void io_save_passwords(void) { }
