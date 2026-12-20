/*
 * Alien Breed 3D I - PC Port
 * game_state.h - Global game state (translated from AB3DI.s / LevelData2.s globals)
 *
 * In the original Amiga code, all game state lives in global variables
 * scattered across multiple .s files. We consolidate them here into
 * structured groups while preserving the original naming for traceability.
 */

#ifndef GAME_STATE_H
#define GAME_STATE_H

#include <stddef.h>

#include "game_types.h"

#define MAX_OBJECTS 250
#define PLAYER_SHOT_SLOT_COUNT 20
#define NASTY_SHOT_SLOT_COUNT  100
#define RUN_SPEED_PERCENT_MIN 50
#define RUN_SPEED_PERCENT_MAX 200
#define RUN_SPEED_PERCENT_DEFAULT 130
#define RUN_SPEED_PERCENT_STEP 10
#define MOUSE_SENSITIVITY_PERCENT_MIN 10
#define MOUSE_SENSITIVITY_PERCENT_MAX 400
#define MOUSE_SENSITIVITY_PERCENT_DEFAULT 100
#define MOUSE_SENSITIVITY_PERCENT_STEP 10

/* -----------------------------------------------------------------------
 * Player state
 *
 * The original code has two sets of player variables:
 *   PLR1_xxx / PLR2_xxx  - "actual" positions used by rendering/collision
 *   PLR1s_xxx / PLR2s_xxx - "simulation" positions used by player control
 *   p1_xxx / p2_xxx      - "per-frame" snapshot copied before control
 * ----------------------------------------------------------------------- */
typedef struct {
    /* Rendering / actual position (PLRn_xxx) */
    int16_t  energy;
    int16_t  gun_selected;     /* index into GunData */
    int16_t  cosval;
    int16_t  sinval;
    int16_t  angpos;
    int16_t  angspd;
    int32_t  xoff;
    int32_t  yoff;
    int32_t  yvel;
    int32_t  zoff;
    int32_t  tyoff;            /* target y offset */
    int16_t  look_y;           /* AB3D2-style STOPOFFSET view look offset, reference pixels */
    int32_t  xspdval;
    int32_t  zspdval;
    int16_t  zone;
    int32_t  roompt;           /* offset into level data (was pointer) */
    int32_t  old_roompt;
    int32_t  no_transition_back_roompt;  /* if >= 0: next frame don't transition to this room (stairs) */
    int32_t  points_to_rotate_ptr;
    int32_t  list_of_graph_rooms;
    int32_t  oldxoff;
    int32_t  oldzoff;
    int32_t  oldyoff;
    int16_t  oldangpos;
    int16_t  oldlook_y;         /* AB3D2-style STOPOFFSET view look offset, reference pixels */
    int8_t   stood_in_top;
    int32_t  height;

    /* Simulation position (PLRns_xxx) */
    int16_t  s_cosval;
    int16_t  s_sinval;
    int16_t  s_angpos;
    int16_t  s_angspd;
    int32_t  s_xoff;
    int32_t  s_yoff;
    int32_t  s_yvel;
    int32_t  s_zoff;
    int32_t  s_tyoff;
    int32_t  s_xspdval;
    int32_t  s_zspdval;
    int16_t  s_zone;
    int32_t  s_roompt;
    int32_t  s_old_roompt;
    int32_t  s_points_to_rotate_ptr;
    int32_t  s_list_of_graph_rooms;
    int32_t  s_oldxoff;
    int32_t  s_oldzoff;
    int32_t  s_height;
    int32_t  s_targheight;
    int16_t  s_look_y;          /* Simulation view look offset, reference pixels */

    /* Per-frame snapshot (pn_xxx) */
    int32_t  p_xoff;
    int32_t  p_zoff;
    int32_t  p_yoff;
    int32_t  p_height;
    int16_t  p_angpos;
    int16_t  p_look_y;
    int16_t  p_bobble;
    int8_t   p_clicked;
    int8_t   p_spctap;
    int8_t   p_ducked;
    int8_t   p_gunselected;
    int8_t   p_fire;
    int16_t  p_holddown;

    /* Misc */
    int16_t  bobble;
    int8_t   clicked;
    int8_t   fire;
    int8_t   spctap;
    int8_t   ducked;

    /* Gun data (8 guns x 32 bytes each) */
    GunEntry gun_data[MAX_GUNS];

    /* Push values (from ObjectMove.s) */
    int32_t  pushx;
    int32_t  pushz;
    int32_t  opushx;
    int32_t  opushz;

    /* Shooting */
    int16_t  time_to_shoot;
    int8_t   stood_on_lift;

    /* Object distances */
    int16_t  obj_dists[250];

    /* Animation */
    int16_t  bob_frame;          /* walk bobble animation frame */
    int16_t  gun_frame;          /* gun animation countdown (counts down each frame) */
} PlayerState;

/* -----------------------------------------------------------------------
 * Automap runtime state
 *
 * We store "seen" wall segments by their wall record offset inside the
 * LEVELGRAPHICS buffer (gfx_off). That is stable for a given level file and
 * compact to serialize.
 * ----------------------------------------------------------------------- */
typedef struct {
    uint32_t gfx_off;      /* offset into level->graphics for the wall record data */
    int16_t  x1, z1;       /* world endpoints */
    int16_t  x2, z2;
    uint8_t  is_door;      /* 1 if this wall is a door panel */
    uint8_t  door_key_id;  /* key bit id (usually one-bit) used for coloring; 0 = none/unknown */
    uint16_t reserved;
} AutomapSeenWall;

/* -----------------------------------------------------------------------
 * Level data pointers (from LevelData2.s)
 * In the original code these are absolute Amiga memory pointers.
 * Here they are byte offsets or C pointers into allocated buffers.
 * ----------------------------------------------------------------------- */
/* Anims.s Flash adds to the current zone and point brightness tables.
 * Two 50 Hz ticks retain the original approximate 25 Hz draw duration
 * even when the renderer can present intervening interpolated frames. */
enum { BLAST_LIGHT_ZONES=300, BLAST_LIGHT_POINTS=2048 };
typedef struct {
    int16_t zones[BLAST_LIGHT_ZONES];
    int16_t points[BLAST_LIGHT_POINTS];
    bool active;
} BlastLighting;

/* Authored door span and initial alignment derived at level load. A saved
 * animation entry can be matched against its original graphic and base. */
typedef struct {
    uint32_t graphic;
    uint32_t source_base;
    uint32_t aligned_base;
    int16_t height;
} DoorWallTextureInfo;

typedef struct {
    uint8_t *data;               /* LEVELDATA - raw level data buffer */
    size_t   data_byte_count;    /* size of data buffer when loaded from file; 0 = unknown */
    uint8_t *graphics;           /* LEVELGRAPHICS */
    size_t   graphics_byte_count;/* size of graphics buffer when loaded from file; 0 = unknown */
    uint8_t *clips;              /* LEVELCLIPS */
    size_t   clips_byte_count;   /* size of clips buffer when loaded from file; 0 = unknown */
    /* Optional authored draw-room identity, independent of collision cells. */
    uint16_t draw_group_count;
    int16_t  draw_groups[256];

    /* Parsed pointers (offsets resolved at level load time) */
    uint8_t *door_data;
    uint8_t *lift_data;
    uint8_t *switch_data;
    uint8_t *zone_graph_adds;
    uint8_t *zone_adds;
    uint8_t *points;
    uint8_t *point_brights;
    uint8_t *floor_lines;
    uint8_t *object_data;
    uint8_t *player_shot_data;
    uint8_t *nasty_shot_data;
    uint8_t *other_nasty_data;
    uint8_t *object_points;
    uint8_t *prev_object_points;  /* copy of object_points snapshotted before each 50Hz logic tick (for render interpolation) */
    uint8_t *plr1_obj;           /* pointer to player 1 object in object data */
    uint8_t *plr2_obj;           /* pointer to player 2 object in object data */
    uint8_t *connect_table;
    uint8_t *water_list;          /* WaterList - water zones + oscillation data */
    int16_t bright_anim_values[3];    /* Amiga brightAnimTable: current value for anim 1,2,3 (pulse,flicker,fire) */
    unsigned int bright_anim_indices[3]; /* Current index into pulse_anim / flicker_anim / fire_flicker_anim */
    BlastLighting blast_light[2];
    unsigned blast_light_slot;
    uint8_t *workspace;           /* WorkSpace bitmask for zone visibility */
    uint8_t *list_of_graph_rooms; /* ListOfGraphRooms - rooms visible from current */
    uint8_t *floor_tile;          /* floortile - 256x256 floor texture sheet */

    /* When true, door_data / switch_data / lift_data / zone_adds were allocated by level_parse and must be freed */
    bool door_data_owned;
    bool switch_data_owned;
    bool lift_data_owned;
    bool zone_adds_owned;
    bool door_wall_list_owned;

    /* Amiga door wall list: per-door wall patch entries.
     * packed per entry: fline(be16) + ptr_to_wall_rec(be32) + gfx_base(be32).
     * door_wall_list_offsets[i] = first entry index for door i. */
    uint8_t         *door_wall_list;
    uint32_t        *door_wall_list_offsets; /* [num_doors+1]: start index per door (offsets[i+1]-offsets[i] = count) */
    DoorWallTextureInfo *door_wall_textures; /* [door_wall_list_offsets[num_doors]]; the existing texture-height pointer slot */
    int              num_doors;            /* number of door entries in door_data */

    /* Amiga lift wall list: same 10-byte entry layout as door wall list. */
    uint8_t         *lift_wall_list;
    uint32_t        *lift_wall_list_offsets; /* [num_lifts+1] */
    int16_t         *lift_wall_texture_heights; /* [lift_wall_list_offsets[num_lifts]], authored wall span in texels */
    int32_t         *lift_initial_positions;  /* [num_lifts], original curr position (*64) */
    int              num_lifts;
    bool             lift_wall_list_owned;

    /* When true, zone data words (e.g. brightness at ZONE_OFF_BRIGHTNESS) are little-endian in level->data */
    bool zone_brightness_le;

    int16_t  num_object_points;
    int16_t  num_zones;           /* Number of zones in the level */
    int16_t  num_zone_slots;      /* Number of entries in zone_adds table (can be num_zones+1 on Amiga data) */
    int16_t  num_zone_graph_entries; /* 8-byte rows at zone_graph_adds until next graphics section; 0 = unknown */
    int32_t  num_floor_lines;    /* Number of floor/wall line segments (for brute-force collision) */

    /* O(1) byte offset into level->data -> zone_adds slot index (LOS / visibility). Built in level_parse. */
    /* DOS: sorted [offset lo, offset hi, slot] triples, with entry count below. */
    int16_t *zone_index_by_data_offset;
    size_t   zone_index_by_data_offset_len;

    /* Automap: seen wall list + lookup set.
     * Updated from renderer wall draw; guarded by renderer automap mutex when threading is on. */
    AutomapSeenWall *automap_seen_walls;
    uint32_t         automap_seen_count;
    uint32_t         automap_seen_cap;
    uint32_t        *automap_seen_hash;     /* open-addressing table storing wall index+1, 0 = empty */
    uint32_t         automap_seen_hash_cap; /* power-of-two */

} LevelState;

/* -----------------------------------------------------------------------
 * Full game state
 * ----------------------------------------------------------------------- */
typedef struct {
    /* Game mode */
    GameMode        mode;               /* mors: 'n','m','s','q' */
    int16_t         mp_mode;            /* 0=versus, 1=coop */

    /* Players */
    PlayerState     plr1;
    PlayerState     plr2;

    /* Control modes */
    ControlMode     plr1_control;
    ControlMode     plr2_control;

    /* Level */
    LevelState      level;
    int16_t         current_level;      /* PLOPT */
    int16_t         max_level;          /* MAXLEVEL */
    int8_t          finished_level;     /* FINISHEDLEVEL */

    /* ab3d.ini (see settings.c): -1 = start_level=0, New Game starts level 1 */
    int16_t         cfg_start_level;
    bool            infinite_health;
    bool            infinite_ammo;
    bool            cfg_all_weapons;    /* 1 = all guns visible + full ammo (plr1/plr2) */
    bool            cfg_all_keys;       /* 1 = OR in key condition bits from level key objects (doors/lifts) */
    bool            cfg_mouse_look;     /* 1 = mouse Y shifts AB3D2-style view center in mouse+kbd mode */
    bool            cfg_mouse_look_invert_y; /* 1 = invert mouse-look Y direction */
    int16_t         cfg_gamepad_look_speed; /* ab3d.ini: gamepad right-stick look/turn speed percent */
    bool            cfg_quicksave_load; /* 1 = enable PC F5 save / F9 load shortcut */

    /* ab3d.ini: display mode (-1=auto by build, 0=windowed, 1=desktop-sized window — same SDL flags as 0, no mode switch) */
    int8_t          cfg_display_mode;

    /* ab3d.ini: internal software render resolution (window is scaled to fit, letterboxed) */
    int16_t         cfg_render_width;
    int16_t         cfg_render_height;
    int16_t         cfg_supersampling; /* internal render multiplier (recommended: 1, 2, 4) */
    bool            cfg_render_threads; /* 1 = enable threaded renderer path (if compiled in) */
    int16_t         cfg_render_threads_max; /* 0 = max available worker strips, otherwise cap to (1..64) */
    int16_t         cfg_volume;           /* ab3d.ini: master audio volume 0..100 (percent) */
    int16_t         cfg_audio_buffer_samples; /* ab3d.ini: SDL callback buffer size in sample frames (0 = backend default) */
    int16_t         cfg_y_proj_scale;     /* ab3d.ini: vertical projection scale 25..1000 (100 = default proj_y_scale) */
    bool            cfg_billboard_sprite_rendering_enhancement; /* 1 = enhanced cross-zone billboard spill gating */

    /* Frame timing */
    int16_t         frames_to_draw;     /* FramesToDraw */
    int16_t         temp_frames;        /* TempFrames */
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    uint32_t        obj_interp_alpha;   /* unsigned 0.32; same binary32 tick phases as desktop */
#else
    float           obj_interp_alpha;   /* 0..1: how far into the current 50Hz tick we are (for render interpolation) */
#endif

    /* Game flags */
    bool            do_anything;        /* doAnything */
    bool            nasty;              /* NASTY - enemies active */
    bool            read_controls;      /* READCONTROLS */
    bool            automap_visible;    /* PC: Tab toggles overlay; default off */
    bool            restart_game_requested; /* PC: in-game menu requested a fresh game */

    /* F9 save: load different level from file, then apply positions */
    bool            debug_f9_need_level_reload;
    bool            f9_pending_apply_save;

    /* Multiplayer quit flags */
    bool            master_quitting;
    bool            slave_quitting;
    bool            master_pause;
    bool            slave_pause;

    /* Hit flash */
    int16_t         hitcol;
    int16_t         hitcol2;

    /* Energy/ammo display */
    int16_t         energy;
    int16_t         ammo;

    /* Zone draw order (output of order_zones, used by worry flags) */
    int16_t         zone_order_zones[256];
    int             zone_order_count;

    /* List used this frame for ordering; renderer uses it for portal clip lookup.
     * Set from viewer's current zone (zone_data + 48) or level list. */
    const uint8_t  *view_list_of_graph_rooms;

    /* End zones per level */
    int16_t         end_zones[16];

    /* Keyboard map (128 keys) */
    uint8_t         key_map[128];
    uint8_t         last_pressed;

    /* Prefs file content */
    char            prefs_file[50];

    /* Running flag */
    bool            running;

    /* Position deltas (for enemy lead prediction) */
    int16_t         xdiff1, zdiff1;
    int16_t         xdiff2, zdiff2;

    /* Cheat */
    int16_t         cheat_num;

    /* Password storage (16 levels * 17 bytes each) */
    char            password_storage[PASSWORD_STORAGE_SIZE];

    /* Current time in ms (set each frame by game loop; used for delayed splash damage) */
    uint32_t current_ticks_ms;

#define MAX_EXPLOSIONS 48
    /* Active explosion animations (barrel, rocket/grenade impact, explode_into_bits). */
    struct {
        int16_t  x, z;
        int16_t  zone;
        int8_t   in_top;    /* floor flag: 0 lower, non-zero upper */
        int32_t  y_floor;   /* world Y for sprite placement (same scale as obj_floor) */
        int8_t   frame;     /* animation frame 0..8 */
        int8_t   start_delay; /* ticks before animation starts (variation) */
        int8_t   size_scale;  /* 100 = normal; barrel uses larger (e.g. 150) */
        int8_t   anim_rate;   /* 100 = normal sprite cadence; 75 = 25% slower */
        int16_t  frame_frac;  /* fractional sprite cadence accumulator for anim_rate */
    } explosions[MAX_EXPLOSIONS];
    int num_explosions;

#define MAX_PENDING_BLASTS 8
    /* Delayed blast damage (e.g. barrel: short delay before splash). Frame-rate independent. */
    struct {
        int32_t  x, z, y;
        int16_t  radius;
        int16_t  power;
        uint32_t trigger_time_ms;
    } pending_blasts[MAX_PENDING_BLASTS];
    int num_pending_blasts;

    /* ab3d.ini + runtime (appended for save compatibility — older saves fail size check) */
    bool            cfg_show_fps;       /* 1 = draw rounded FPS (ammo digits) top-left; updates ~4/s */
    uint16_t        fps_display;        /* rounded Hz (game_loop updates ~4/s) */
    bool            cfg_weapon_draw;      /* 1 = first-person weapon overlay after world */
    bool            cfg_post_tint;        /* 1 = underwater fillscrnwater software post-pass */
    bool            cfg_weapon_post_gl;   /* 1 = draw weapon + underwater tint via pre-baked GL textures */

    /* AB3D2 mouse-look projectile aim speed. Kept here so v5/v6 full saves
     * still map the earlier raw GameState bytes onto the same fields. */
    int16_t         plr1_aim_speed;
    int16_t         plr1_s_aim_speed;
    int16_t         plr1_p_aim_speed;
    int16_t         plr2_aim_speed;
    int16_t         plr2_s_aim_speed;
    int16_t         plr2_p_aim_speed;

    uint8_t         cfg_crosshair_colour; /* TKG Draw_Crosshair colour slot: 0=off, 1..7 */
    bool            cfg_run_default;      /* 1 = run by default; held run key walks */

    int16_t         plr1_clumptime;       /* PLR1_clumptime footstep accumulator */
    int16_t         plr2_clumptime;       /* PLR2_clumptime footstep accumulator */
    bool            cfg_footsteps_water_only; /* 1 = suppress non-water footstep samples */
    bool            cfg_marine_hitscan_projectiles; /* 1 = mutant marine hitscan attacks fire orange projectiles */
    bool            cfg_flamethrower_weapon; /* 1 = add PC flamethrower gun 3 as key-6 weapon */
    int16_t         plr1_flamethrower_recharge_delay;
    int16_t         plr1_flamethrower_recharge_accum;
    int16_t         plr2_flamethrower_recharge_delay;
    int16_t         plr2_flamethrower_recharge_accum;
    int16_t         enemy_burn_time_left[MAX_OBJECTS];
    int16_t         enemy_burn_damage_accum[MAX_OBJECTS];
    int16_t         enemy_burn_particle_timer[MAX_OBJECTS];

    bool            cfg_hud_bars; /* Options HUD: bars (default) or previous numbers. */
    /* Append preferences so earlier full-save GameState fields keep their offsets. */
    int16_t         cfg_run_speed; /* Percentage of original Amiga running speed. */
    int16_t         cfg_dos_screen_size; /* DOS 3D view percentage; HUD stays native. */
    int16_t         cfg_mouse_sensitivity; /* Relative mouse movement percentage. */

} GameState;

/* -----------------------------------------------------------------------
 * Global game state instance
 * ----------------------------------------------------------------------- */
extern GameState g_state;

/* -----------------------------------------------------------------------
 * Initialization
 * ----------------------------------------------------------------------- */
void game_state_init(GameState *state);
void game_state_init_player(PlayerState *plr);
void game_state_setup_default(GameState *state);
void game_state_setup_two_player(GameState *state);
void game_state_reset_enemy_burning(GameState *state);

#endif /* GAME_STATE_H */
