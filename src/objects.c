/*
 * Alien Breed 3D I - PC Port
 * objects.c - Object system (full implementation)
 *
 * Translated from: Anims.s, ObjectMove.s, AI.s, NormalAlien.s,
 *                  Robot.s, BigRedThing.s, HalfWorm.s, FlameMarine.s,
 *                  ToughMarine.s, MutantMarine.s, BigUglyAlien.s,
 *                  BigClaws.s, FlyingScalyBall.s, Tree.s
 *
 * The main entry point is objects_update(), called once per frame.
 */

#include "objects.h"
#include "ai.h"
#include "game_data.h"
#include "game_types.h"
#include "level.h"
#include "movement.h"
#include "math_tables.h"
#include "audio.h"
#include "visibility.h"
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
#include "renderer.h"
#endif
#ifdef AB3D_AMIGA
#include "amiga_platform.h"
#endif
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define LIFT_ENTRY_SIZE 20

/* Big claws (small red): minimum distance before they stop rushing in (CalcDist-style units). */
#define SMALL_RED_STANDOFF_DIST 128
/* Hard minimum spacing from players for red enemy families. */
#define RED_ALIEN_MIN_PLAYER_DIST      112
#define HUGE_RED_MIN_PLAYER_DIST       224
#define SMALL_RED_THING_MIN_PLAYER_DIST 160
#define PLAYER_PAIN_NOISEVOL           800
#define ENEMY_BURN_MIN_TICKS           (10 * 50)
#define ENEMY_BURN_RANDOM_TICKS        (6 * 50)
#define ENEMY_BURN_DAMAGE_TICKS        20
#define ENEMY_BURN_PARTICLE_TICKS      7
#define ENEMY_BURN_SCREAM_NOISEVOL     200
#define ENEMY_BURN_PARTICLE_MAX_ACTIVE 48
#define ENEMY_BURN_PARTICLE_LIFETIME_TICKS 28
#define ENEMY_BURN_WANDER_TIMER_BASE   10
#define ENEMY_BURN_WANDER_TIMER_MASK   15
#define SHOT_FLAG_VISUAL_ONLY          0x4000

/* Big-endian read/write helpers (Amiga data is big-endian) */
static inline int16_t be16(const uint8_t *p) {
    return (int16_t)((p[0] << 8) | p[1]);
}
static inline int32_t be32(const uint8_t *p) {
    return (int32_t)(((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
                     ((uint32_t)p[2] << 8) | (uint32_t)p[3]);
}
static inline void write_be16(uint8_t *p, int16_t w) {
    p[0] = (uint8_t)((unsigned)w >> 8);
    p[1] = (uint8_t)(unsigned)w;
}
static inline void wbe16(uint8_t *p, int16_t v) {
    p[0] = (uint8_t)((uint16_t)v >> 8); p[1] = (uint8_t)v;
}
static inline void wbe32(uint8_t *p, int32_t v) {
    p[0] = (uint8_t)((uint32_t)v >> 24); p[1] = (uint8_t)((uint32_t)v >> 16);
    p[2] = (uint8_t)((uint32_t)v >> 8);  p[3] = (uint8_t)v;
}

/* -----------------------------------------------------------------------
 * Visibility arrays (from AB3DI.s CalcPLR1InLine, CalcPLR2InLine)
 * ----------------------------------------------------------------------- */
int8_t  plr1_obs_in_line[MAX_OBJECTS];
int8_t  plr2_obs_in_line[MAX_OBJECTS];
int16_t plr1_obj_dists[MAX_OBJECTS];
int16_t plr2_obj_dists[MAX_OBJECTS];
static uint8_t explosion_damage_flag[MAX_OBJECTS];
static inline uint8_t damage_accumulate_u8(uint8_t current, int32_t add);

/* Animation timer (from Anims.s) */
static int16_t anim_timer = 2;

/* Walk-cycle counter (Amiga: alan[] table / alanptr, advances each game tick).
 * Range 0-31 (wraps at 32). Each frame step spans 8 ticks → step = counter >> 3, range 0-3.
 * Amiga: alan[] has 8 copies of each value 0-3 → 32 entries, cycles at game tick rate. */
static uint8_t walk_cycle = 0;
/* Robot.s ROBFRAME global animation cursor (shared across robot updates). */
static int16_t robot_frame_counter = 0;

/* Keep sub-tile enemy motion deterministic at 50Hz.
 * The original Amiga loop often fed TempFrames=2..3 into a single ObjMoveAnim pass,
 * so small diagonal moves survived integer truncation. With a true 50Hz tick,
 * TempFrames is usually 1 and those same per-tick divisions can collapse to zero,
 * leaving enemies snagged until a debug stall produces a larger TempFrames lump.
 * Carry per-slot X/Z motion forward in fixed-point world units so total movement
 * over time matches the coarse Amiga cadence without giving up 50Hz simulation or
 * render interpolation. This carry is only for fractional rounding; wall/object
 * collision losses are not fed back because the original enemy scripts make one
 * MoveObject call and do not store blocked movement pressure. */
#define ENEMY_MOTION_FP_SCALE 16384
/* Keep carry bounded so long wall pressure cannot build a large release jump. */
#define ENEMY_MOTION_PENDING_MAX_UNITS 64
#define ENEMY_MOTION_PENDING_MAX_FP ((int32_t)(ENEMY_MOTION_PENDING_MAX_UNITS * ENEMY_MOTION_FP_SCALE))
static const uint8_t *g_enemy_motion_slots_base = NULL;
static int32_t g_enemy_motion_fp_x[MAX_OBJECTS];
static int32_t g_enemy_motion_fp_z[MAX_OBJECTS];
static uint32_t g_enemy_motion_stamp[MAX_OBJECTS];

/* Switch-controlled lifts with top mode=auto-lower and bottom mode=manual-up
 * should hold at top after an upward ride until re-armed by conditions dropping.
 * This matches expected gameplay behavior for call-down lifts in later levels. */
#define MAX_TRACKED_LIFTS 512
static uint8_t lift_top_hold_latch[MAX_TRACKED_LIFTS];
static uint16_t lift_top_hold_cond_snapshot[MAX_TRACKED_LIFTS];
static int16_t lift_top_hold_level = -1;
static int32_t lift_top_hold_count = -1;

static void lift_top_hold_sync(const GameState *state)
{
    int16_t level_id = state ? state->current_level : (int16_t)-1;
    int32_t lift_count = (state ? state->level.num_lifts : 0);
    if (lift_count < 0) lift_count = 0;

    if (lift_top_hold_level != level_id || lift_top_hold_count != lift_count) {
        memset(lift_top_hold_latch, 0, sizeof(lift_top_hold_latch));
        memset(lift_top_hold_cond_snapshot, 0, sizeof(lift_top_hold_cond_snapshot));
        lift_top_hold_level = level_id;
        lift_top_hold_count = lift_count;
    }
}

enum {
    ENEMY_OBJ_TIMER_OFF    = 16, /* ObjTimer   (raw+34) */
    ENEMY_SEC_TIMER_OFF    = 18, /* SecTimer   (raw+36) */
    ENEMY_OBJ_YVEL_OFF     = 30, /* objyvel    (raw+48) */
    ENEMY_TURN_SPEED_OFF   = 32, /* TurnSpeed  (raw+50) */
    ENEMY_THIRD_TIMER_OFF  = 34, /* ThirdTimer (raw+52) */
    ENEMY_FOURTH_TIMER_OFF = 36  /* FourthTimer(raw+54) */
};

/* Amiga sprite animation cadence in logic-vblank units.
 * Anims.s ItsABullet and ItsABarrel advance sprite frames once per ObjMoveAnim
 * call. The modern loop uses two VBlanks per authored frame to preserve
 * the typical 25 Hz Amiga cadence at different display frame rates.
 * Movement/lifetimes still use TempFrames; rendering/interpolation never
 * advances an animation. */
#define SPRITE_ANIM_FRAME_STEP_VBLANKS 2

static int32_t enemy_move_y_for_context(const GameObject *obj,
                                        const EnemyParams *params,
                                        const GameState *state,
                                        int zone_slots);
static void enemy_update_flying_vertical(GameObject *obj, const GameState *state);
static void enemy_apply_step_limits(const GameObject *obj,
                                    const EnemyParams *params,
                                    MoveContext *ctx);
static int obj_type_to_enemy_index(int8_t obj_type);
static int object_floor_render_offset_units(const GameObject *obj, int8_t obj_type);
static bool enemy_check_damage(GameObject *obj, const EnemyParams *params, GameState *state);
static int enemy_corpse_original_type(const GameObject *obj);
static void enemy_gib_corpse(GameObject *obj, GameState *state, int original_type,
                             int32_t blast_damage);
static bool enemy_tick_burning(GameObject *obj, GameState *state, int obj_index,
                               const EnemyParams *params);

static void enemy_motion_sync_slots(const GameState *state)
{
    const uint8_t *object_data = (state && state->level.object_data)
        ? state->level.object_data : NULL;
    if (g_enemy_motion_slots_base == object_data)
        return;

    memset(g_enemy_motion_fp_x, 0, sizeof(g_enemy_motion_fp_x));
    memset(g_enemy_motion_fp_z, 0, sizeof(g_enemy_motion_fp_z));
    memset(g_enemy_motion_stamp, 0, sizeof(g_enemy_motion_stamp));
    g_enemy_motion_slots_base = object_data;
}

static int enemy_motion_slot_index(const GameState *state, const GameObject *obj)
{
    ptrdiff_t diff;
    int slot;
    uint32_t stamp;

    if (!state || !state->level.object_data || !obj)
        return -1;

    enemy_motion_sync_slots(state);

    diff = (const uint8_t *)obj - state->level.object_data;
    if (diff < 0 || (diff % OBJECT_SIZE) != 0)
        return -1;

    slot = (int)(diff / OBJECT_SIZE);
    if (slot < 0 || slot >= MAX_OBJECTS)
        return -1;

    stamp = ((uint32_t)(uint8_t)obj->obj.number << 16) |
            (uint32_t)(uint16_t)OBJ_CID((GameObject *)obj);
    if (g_enemy_motion_stamp[slot] != stamp) {
        g_enemy_motion_fp_x[slot] = 0;
        g_enemy_motion_fp_z[slot] = 0;
        g_enemy_motion_stamp[slot] = stamp;
    }

    return slot;
}

static void enemy_motion_zero_slot(int slot)
{
    if (slot < 0 || slot >= MAX_OBJECTS)
        return;
    g_enemy_motion_fp_x[slot] = 0;
    g_enemy_motion_fp_z[slot] = 0;
}

static void enemy_motion_clamp_pending_slot(int slot)
{
    if (slot < 0 || slot >= MAX_OBJECTS)
        return;

    if (g_enemy_motion_fp_x[slot] > ENEMY_MOTION_PENDING_MAX_FP)
        g_enemy_motion_fp_x[slot] = ENEMY_MOTION_PENDING_MAX_FP;
    else if (g_enemy_motion_fp_x[slot] < -ENEMY_MOTION_PENDING_MAX_FP)
        g_enemy_motion_fp_x[slot] = -ENEMY_MOTION_PENDING_MAX_FP;

    if (g_enemy_motion_fp_z[slot] > ENEMY_MOTION_PENDING_MAX_FP)
        g_enemy_motion_fp_z[slot] = ENEMY_MOTION_PENDING_MAX_FP;
    else if (g_enemy_motion_fp_z[slot] < -ENEMY_MOTION_PENDING_MAX_FP)
        g_enemy_motion_fp_z[slot] = -ENEMY_MOTION_PENDING_MAX_FP;
}

static void enemy_motion_align_pending(int slot,
                                       int64_t desired_x_fp,
                                       int64_t desired_z_fp)
{
    int64_t pending_x;
    int64_t pending_z;
    int64_t dot;

    if (slot < 0 || slot >= MAX_OBJECTS)
        return;
    if ((desired_x_fp == 0) && (desired_z_fp == 0))
        return;

    pending_x = g_enemy_motion_fp_x[slot];
    pending_z = g_enemy_motion_fp_z[slot];
    if ((pending_x == 0) && (pending_z == 0))
        return;

    dot = pending_x * desired_x_fp + pending_z * desired_z_fp;
    if (dot <= 0) {
        enemy_motion_zero_slot(slot);
        return;
    }

    if ((pending_x < 0 && desired_x_fp > 0) ||
        (pending_x > 0 && desired_x_fp < 0)) {
        g_enemy_motion_fp_x[slot] = 0;
    }
    if ((pending_z < 0 && desired_z_fp > 0) ||
        (pending_z > 0 && desired_z_fp < 0)) {
        g_enemy_motion_fp_z[slot] = 0;
    }
}

static int32_t enemy_motion_apply_axis_fp(int slot, int axis, int64_t delta_fp)
{
    int64_t accum;
    int32_t delta;
    int32_t *pending_fp;

    if (slot < 0 || slot >= MAX_OBJECTS)
        return (int32_t)(delta_fp / ENEMY_MOTION_FP_SCALE);

    pending_fp = (axis == 0) ? &g_enemy_motion_fp_x[slot] : &g_enemy_motion_fp_z[slot];
    accum = (int64_t)(*pending_fp) + delta_fp;
    delta = (int32_t)(accum / ENEMY_MOTION_FP_SCALE);
    *pending_fp = (int32_t)(accum - (int64_t)delta * ENEMY_MOTION_FP_SCALE);
    enemy_motion_clamp_pending_slot(slot);
    return delta;
}

static int32_t enemy_motion_distance(int32_t dx, int32_t dz)
{
    return math_distance_floor(dx,dz);
}

static void enemy_motion_turn_towards_target(int16_t *facing,
                                             int32_t target_x,
                                             int32_t target_z,
                                             int32_t origin_x,
                                             int32_t origin_z,
                                             int16_t turn_speed)
{
    int32_t dx;
    int32_t dz;
    int16_t target_angle;
    int16_t current;
    int16_t diff;

    if (!facing)
        return;

    dx = target_x - origin_x;
    dz = target_z - origin_z;
    if ((dx == 0 && dz == 0) || turn_speed <= 0)
        return;

    target_angle = math_angle_to_target(dx,dz);

    current = *facing;
    diff = target_angle - current;

    while (diff > 4096) diff -= 8192;
    while (diff < -4096) diff += 8192;

    if (diff > turn_speed) diff = turn_speed;
    if (diff < -turn_speed) diff = -turn_speed;

    *facing = (int16_t)((current + diff) & ANGLE_MASK);
}

static void enemy_motion_step_in_facing(const GameObject *obj,
                                        const GameState *state,
                                        MoveContext *ctx,
                                        int16_t angle,
                                        int32_t speed_units)
{
    int slot = enemy_motion_slot_index(state, obj);
    int16_t s = sin_lookup(angle);
    int16_t c = cos_lookup(angle);
    int64_t step_x_fp = -((int64_t)s * speed_units);
    int64_t step_z_fp = -((int64_t)c * speed_units);

    enemy_motion_align_pending(slot, step_x_fp, step_z_fp);

    ctx->newx = ctx->oldx + enemy_motion_apply_axis_fp(slot, 0, step_x_fp);
    ctx->newz = ctx->oldz + enemy_motion_apply_axis_fp(slot, 1, step_z_fp);
}

static void enemy_motion_step_towards_point(const GameObject *obj,
                                            const GameState *state,
                                            MoveContext *ctx,
                                            int32_t target_x,
                                            int32_t target_z,
                                            int32_t speed_units)
{
    int slot = enemy_motion_slot_index(state, obj);
    int32_t dx = target_x - ctx->oldx;
    int32_t dz = target_z - ctx->oldz;
    int32_t dist = enemy_motion_distance(dx, dz);
    int64_t step_x_fp;
    int64_t step_z_fp;

    if (dist <= 0) {
        ctx->newx = ctx->oldx;
        ctx->newz = ctx->oldz;
        enemy_motion_zero_slot(slot);
        return;
    }

    if (speed_units < 0)
        speed_units = -speed_units;

    if (speed_units >= dist) {
        ctx->newx = target_x;
        ctx->newz = target_z;
        enemy_motion_zero_slot(slot);
        return;
    }

    step_x_fp = ((int64_t)dx * speed_units * ENEMY_MOTION_FP_SCALE) / dist;
    step_z_fp = ((int64_t)dz * speed_units * ENEMY_MOTION_FP_SCALE) / dist;

    enemy_motion_align_pending(slot, step_x_fp, step_z_fp);

    ctx->newx = ctx->oldx + enemy_motion_apply_axis_fp(slot, 0, step_x_fp);
    ctx->newz = ctx->oldz + enemy_motion_apply_axis_fp(slot, 1, step_z_fp);
}

static void enemy_motion_step_towards_angle(const GameObject *obj,
                                            const GameState *state,
                                            MoveContext *ctx,
                                            int16_t *facing,
                                            int32_t target_x,
                                            int32_t target_z,
                                            int32_t speed_units,
                                            int16_t turn_speed)
{
    int slot = enemy_motion_slot_index(state, obj);
    int32_t dx = target_x - ctx->oldx;
    int32_t dz = target_z - ctx->oldz;
    int32_t dist = enemy_motion_distance(dx, dz);
    int32_t move_dist = speed_units;

    if (move_dist < 0)
        move_dist = -move_dist;

    if (dist <= 0) {
        ctx->newx = ctx->oldx;
        ctx->newz = ctx->oldz;
        enemy_motion_zero_slot(slot);
        return;
    }
    if (move_dist > dist)
        move_dist = dist;

    enemy_motion_turn_towards_target(facing, target_x, target_z,
                                     ctx->oldx, ctx->oldz, turn_speed);
    enemy_motion_step_in_facing(obj, state, ctx, *facing, move_dist);
}

static int object_resolve_zone_index(const LevelState *level, int16_t zone_word)
{
    int zone_slots;
    int zi;

    if (!level || !level->zone_adds || !level->data || zone_word < 0)
        return -1;

    zone_slots = level_zone_slot_count(level);
    zi = level_connect_to_zone_index(level, zone_word);
    if (zi < 0 && zone_word < zone_slots)
        zi = zone_word;
    if (zi < 0 || zi >= zone_slots)
        return -1;
    return zi;
}

static int object_zone_use_upper(const LevelState *level, int zone_index, int8_t in_top)
{
    if (!level || !in_top || zone_index < 0)
        return 0;
    return level_zone_has_upper_layer(level, (int16_t)zone_index) ? 1 : 0;
}

static int enemy_zone_from_ctx_room_or_obj(const GameState *state,
                                           const MoveContext *ctx,
                                           const GameObject *obj)
{
    int zone_slots;
    int zone = -1;

    if (!state || !ctx || !obj) return -1;
    zone_slots = level_zone_slot_count(&state->level);
    if (zone_slots <= 0) return -1;

    if (ctx->objroom && state->level.data) {
        zone = level_zone_index_from_room_ptr(&state->level, ctx->objroom);
        if (zone < 0) {
            int16_t room_zone_word = (int16_t)((ctx->objroom[0] << 8) | ctx->objroom[1]);
            zone = level_connect_to_zone_index(&state->level, room_zone_word);
        }
    }

    if (zone < 0) {
        int16_t obj_zone = OBJ_ZONE(obj);
        zone = level_connect_to_zone_index(&state->level, obj_zone);
        if (zone < 0 && obj_zone >= 0 && obj_zone < zone_slots)
            zone = obj_zone;
    }

    if (zone < 0 || zone >= zone_slots) return -1;
    return zone;
}

static bool enemy_set_ctx_room_from_zone(GameState *state, MoveContext *ctx,
                                         int zone_index)
{
    int zone_slots;
    int32_t zone_off;

    if (!state || !ctx || !state->level.zone_adds || !state->level.data)
        return false;

    zone_slots = level_zone_slot_count(&state->level);
    if (zone_index < 0 || zone_index >= zone_slots)
        return false;

    zone_off = (int32_t)be32(state->level.zone_adds + (uint32_t)zone_index * 4u);
    if (zone_off < 0)
        return false;

    ctx->objroom = (uint8_t *)(state->level.data + zone_off);
    return true;
}

static int enemy_zone_index_from_room(const GameState *state, const uint8_t *room)
{
    int zone;

    if (!state || !room)
        return -1;

    zone = level_zone_index_from_room_ptr(&state->level, room);
    if (zone < 0) {
        int16_t zone_word = (int16_t)((room[0] << 8) | room[1]);
        zone = level_connect_to_zone_index(&state->level, zone_word);
    }
    return zone;
}

static int enemy_type_uses_floor_y(int8_t obj_type)
{
    return obj_type_to_enemy_index(obj_type) >= 0 &&
           obj_type != OBJ_NBR_FLYING_NASTY &&
           obj_type != OBJ_NBR_EYEBALL;
}

static void enemy_sync_floor_y_from_zone(GameObject *obj, const GameState *state,
                                         int zone_index, int8_t in_top)
{
    int32_t zone_off;
    const uint8_t *room;
    int32_t floor_h;
    int render_offset;

    if (!obj || !state || !state->level.zone_adds || !state->level.data)
        return;
    if (!enemy_type_uses_floor_y(obj->obj.number))
        return;
    if (zone_index < 0 || zone_index >= level_zone_slot_count(&state->level))
        return;

    zone_off = (int32_t)be32(state->level.zone_adds + (uint32_t)zone_index * 4u);
    if (zone_off < 0)
        return;

    room = state->level.data + zone_off;
    floor_h = be32(room + ZONE_OFF_FLOOR);
    if (object_zone_use_upper(&state->level, zone_index, in_top))
        floor_h = be32(room + ZONE_OFF_UPPER_FLOOR);

    render_offset = object_floor_render_offset_units(obj, obj->obj.number);
    obj_sw(obj->raw + 4, (int16_t)((floor_h >> 7) - render_offset));
}

static void enemy_commit_move_context(GameObject *obj, GameState *state,
                                      MoveContext *ctx)
{
    int cid;
    int zone_slots;
    int old_zone;
    int8_t old_in_top;
    int ctx_zone = -1;
    int final_zone;
    int8_t final_in_top;
    bool cancelled_to_old;

    if (!obj || !state || !ctx)
        return;

    zone_slots = level_zone_slot_count(&state->level);
    old_zone = object_resolve_zone_index(&state->level, OBJ_ZONE(obj));
    old_in_top = obj->obj.in_top;
    if (ctx->objroom) {
        ctx_zone = enemy_zone_index_from_room(state, ctx->objroom);
    }
    cancelled_to_old = (ctx->newx == ctx->oldx && ctx->newz == ctx->oldz);

    /* Amiga enemy scripts commit objZone from objroom after MoveObject/CheckTeleport
     * and then store newx/newz; containment decisions belong inside ObjectMove.s. */
    final_zone = cancelled_to_old ? old_zone : ctx_zone;
    final_in_top = cancelled_to_old ? old_in_top : ctx->stood_in_top;

    if (final_zone >= 0 && final_zone < zone_slots) {
        if (!object_zone_use_upper(&state->level, final_zone, final_in_top))
            final_in_top = 0;

        enemy_set_ctx_room_from_zone(state, ctx, final_zone);
        OBJ_SET_ZONE(obj, (int16_t)final_zone);
        obj->obj.in_top = final_in_top;
        enemy_sync_floor_y_from_zone(obj, state, final_zone, final_in_top);
    }

    cid = (int)OBJ_CID(obj);
    if (state->level.object_points && cid >= 0 &&
        cid < (int)state->level.num_object_points) {
        uint8_t *pts = state->level.object_points + (size_t)cid * 8u;
        obj_sw(pts, (int16_t)ctx->newx);
        obj_sw(pts + 4, (int16_t)ctx->newz);
    }
}

static bool enemy_try_zone_teleport(GameObject *obj, GameState *state, MoveContext *ctx)
{
    int zone_for_teleport;
    if (!obj || !state || !ctx) return false;

    zone_for_teleport = enemy_zone_from_ctx_room_or_obj(state, ctx, obj);
    if (zone_for_teleport < 0) return false;

    /* Players already run teleports in player_control; enemies need this explicit pass. */
    return check_teleport(ctx, &state->level, (int16_t)zone_for_teleport, TELEPORT_ENEMY);
}

/* -----------------------------------------------------------------------
 * enemy_viewpoint - Amiga AlienControl.s ViewpointToDraw
 * Returns 0=towards, 1=right, 2=away, 3=left based on angle between
 * enemy facing direction and enemy-to-player direction vector.
 *
 * Exact translation of Amiga assembly:
 *   d0 = dx*sin + dz*cos  (forward: > 0 means player is ahead)
 *   d4 = dx*cos - dz*sin  (lateral: > 0 means player is to enemy's right)
 * ----------------------------------------------------------------------- */
static int enemy_viewpoint(GameObject *obj, int16_t plr_x, int16_t plr_z,
                            const LevelState *level)
{
    int cid = (int)OBJ_CID(obj);
    int16_t ox = 0, oz = 0;
    if (level->object_points && cid >= 0 && cid < level->num_object_points) {
        const uint8_t *p = level->object_points + cid * 8;
        ox = be16(p);
        oz = be16(p + 4);
    }

    /* dx, dz = direction from enemy toward player (as in HeadTowards) */
    int32_t dx = (int32_t)plr_x - ox;
    int32_t dz = (int32_t)plr_z - oz;

    int16_t facing = NASTY_FACING(*obj);
    int32_t sf = sin_lookup(facing);  /* Amiga: d2 = SineTable[facing] */
    int32_t cf = cos_lookup(facing);  /* Amiga: d3 = SineTable[facing+1024] */

    /* Amiga: d0 = dx*sin + dz*cos (forward), d4 = dx*cos - dz*sin (lateral) */
    int32_t fwd  = dx * sf + dz * cf;   /* positive = player ahead of enemy */
    int32_t lat  = dx * cf - dz * sf;   /* positive = player to enemy's right */

    /* Amiga quadrant logic (tst/cmp/bgt chain):
     *   FacingTowardsPlayer (fwd > 0):
     *     lat > 0 && lat > fwd  → RIGHT(1)
     *     lat > 0 && lat <= fwd → TOWARDS(0)
     *     lat <= 0 && -lat > fwd → LEFT(3)
     *     lat <= 0 && -lat <= fwd → TOWARDS(0)
     *   FacingAway (fwd <= 0):
     *     lat > 0 && lat > -fwd → RIGHT(1)
     *     lat > 0 && lat <= -fwd → AWAY(2)
     *     lat <= 0 && -lat > -fwd → LEFT(3)
     *     lat <= 0 && -lat <= -fwd → AWAY(2)
     */
    int q;
    if (fwd > 0) {
        if (lat > 0)
            q = (lat > fwd)  ? 1 : 0;  /* RIGHT or TOWARDS */
        else
            q = (-lat > fwd) ? 3 : 0;  /* LEFT  or TOWARDS */
    } else {
        int32_t afwd = -fwd;
        if (lat > 0)
            q = (lat > afwd)  ? 1 : 2; /* RIGHT or AWAY */
        else
            q = (-lat > afwd) ? 3 : 2; /* LEFT  or AWAY */
    }

    /* Sprite directional groups are rotated 180 degrees relative to the
     * Amiga quadrant constants in this port's frame tables. */
    return (q + 2) & 3;
}

/* Update only the facing quadrant in the frame index and preserve the
 * low 2-bit walk/attack sub-frame (Amiga layout: frame = angle*4 + step). */
static void enemy_update_display_facing_frame(GameObject *obj, const GameState *state,
                                              int16_t view_x, int16_t view_z)
{
    int16_t old_frame = OBJ_DEADL(obj);
    /* Flying variants use special attack/hit frames (16+) that are not angle*4+step.
     * Preserve those until logic code assigns a new frame. */
    if ((obj->obj.number == OBJ_NBR_FLYING_NASTY || obj->obj.number == OBJ_NBR_EYEBALL) &&
        old_frame >= 16) {
        return;
    }
    int16_t step = (int16_t)(old_frame & 3);
    int16_t angle = (int16_t)(enemy_viewpoint(obj, view_x, view_z, &state->level) & 3);
    OBJ_SET_DEADL(obj, (int16_t)((angle << 2) | step));
}

/* -----------------------------------------------------------------------
 * enemy_update_anim - set raw[8..11] (OBJ_DEADH|OBJ_DEADL) each tick.
 * Translates Amiga: asl.l #2,d0; add.l alframe,d0 [; add.l #vectnum_high,d0]; move.l d0,8(a0)
 * vect_num is the sprite WAD index for this enemy type (high word of 8(a0)).
 * frame = angle*4 + walk_step (0-15, low word of 8(a0)).
 * ----------------------------------------------------------------------- */
static void enemy_update_anim_with_step(GameObject *obj, GameState *state,
                                        int16_t vect_num, int walk_step);
static int marine_pick_target_player(GameObject *obj, GameState *state);
static int32_t enemy_track_target_with_turn(GameObject *obj, const EnemyParams *params,
                                            GameState *state, int player_num,
                                            bool apply_translation, int16_t turn_speed);
static int32_t robot_track_target(GameObject *obj, const EnemyParams *params,
                                  GameState *state, int player_num,
                                  bool *out_can_shootgun);
static void robot_wander(GameObject *obj, const EnemyParams *params, GameState *state);
static int32_t marine_track_target(GameObject *obj, const EnemyParams *params,
                                   GameState *state, int player_num,
                                   bool apply_translation);

/* Keep sprite source decode dimensions in sync with the original per-enemy
 * setup writes to 14(a0). Without this, wide/tall enemy sheets (e.g. worm)
 * can decode as 32x32 and appear as sliced/cropped frames. */
static void enemy_apply_sprite_source_dims(GameObject *obj)
{
    if (!obj) return;

    switch (obj->obj.number) {
    case OBJ_NBR_WORM:
        obj->raw[14] = 45;
        obj->raw[15] = 50;
        break;
    case OBJ_NBR_HUGE_RED_THING:
        obj->raw[14] = 63;
        obj->raw[15] = 63;
        break;
    case OBJ_NBR_SMALL_RED_THING:
        obj->raw[14] = 64;
        obj->raw[15] = 64;
        break;
    case OBJ_NBR_EYEBALL:
        obj->raw[14] = 15;
        obj->raw[15] = 31;
        break;
    case OBJ_NBR_ALIEN:
    case OBJ_NBR_MARINE:
    case OBJ_NBR_TOUGH_MARINE:
        obj->raw[14] = 31;
        obj->raw[15] = 31;
        break;
    case OBJ_NBR_TREE:
        obj->raw[14] = 32;
        obj->raw[15] = 32;
        break;
    default:
        break;
    }
}

static void enemy_update_anim(GameObject *obj, GameState *state, int16_t vect_num)
{
    enemy_update_anim_with_step(obj, state, vect_num, (walk_cycle >> 3) & 3);
}

/* Marine attack stance uses the same facing frame logic but with a fixed
 * walk sub-frame (alframe disabled) while firing. */
static void enemy_update_anim_with_step(GameObject *obj, GameState *state,
                                        int16_t vect_num, int walk_step)
{
    enemy_apply_sprite_source_dims(obj);

    if (walk_step < 0) walk_step = 0;
    if (walk_step > 3) walk_step = 3;

    /* Which player to use for viewpoint (use player 1, or 2 if 1 has invalid zone) */
    int16_t plr_x, plr_z;
    if (state->plr1.zone >= 0) {
        plr_x = (int16_t)state->plr1.p_xoff;
        plr_z = (int16_t)state->plr1.p_zoff;
    } else {
        plr_x = (int16_t)state->plr2.p_xoff;
        plr_z = (int16_t)state->plr2.p_zoff;
    }

    int angle = enemy_viewpoint(obj, plr_x, plr_z, &state->level);
    int16_t frame = (int16_t)(angle * 4 + walk_step);

    /* Store as big-endian long at raw[8..11]:
     * raw[8..9] = vect_num (high word), raw[10..11] = frame (low word) */
    wbe16(obj->raw + 8,  vect_num);
    wbe16(obj->raw + 10, frame);
}

/* -----------------------------------------------------------------------
 * Set world width/height in each object record from type defaults when unset (Amiga: each type sets 6(a0)).
 * ----------------------------------------------------------------------- */
void object_init_world_sizes_from_types(LevelState *level)
{
    if (!level->object_data) return;
    /* Object table is CID-terminated; do not use num_object_points (different pool size). */
    for (int i = 0; i < 256; i++) {
        uint8_t *raw = level->object_data + i * OBJECT_SIZE;
        int16_t cid = be16(raw);
        if (cid < 0) break;
        int t = (int8_t)raw[16];
        if (t < 0 || t > 20) continue;
        if (raw[6] == 0 || raw[7] == 0) {
            raw[6] = (uint8_t)default_object_world_size[t].w;
            raw[7] = (uint8_t)default_object_world_size[t].h;
        }
    }
}

/* -----------------------------------------------------------------------
 * Object iteration helpers
 * ----------------------------------------------------------------------- */
static GameObject *get_object(LevelState *level, int index)
{
    if (!level->object_data) return NULL;
    return (GameObject *)(level->object_data + index * OBJECT_SIZE);
}

/* Get object X/Z position from ObjectPoints array (big-endian) */
static void get_object_pos(const LevelState *level, int index,
                           int16_t *x, int16_t *z)
{
    if (level->object_points) {
        const uint8_t *p = level->object_points + index * 8;
        *x = obj_w(p);
        *z = obj_w(p + 4);
    } else {
        *x = 0;
        *z = 0;
    }
}

static GameObject *find_free_shot_slot_in_pool(uint8_t *shots, int shot_count,
                                               int16_t *saved_cid)
{
    if (!shots) return NULL;
    for (int i = 0; i < shot_count; i++) {
        GameObject *candidate = (GameObject *)(shots + i * OBJECT_SIZE);
        if (OBJ_ZONE(candidate) < 0) {
            if (saved_cid) *saved_cid = OBJ_CID(candidate);
            return candidate;
        }
    }
    return NULL;
}

static GameObject *find_free_shot_slot(uint8_t *shots, int16_t *saved_cid)
{
    return find_free_shot_slot_in_pool(shots, PLAYER_SHOT_SLOT_COUNT, saved_cid);
}

static GameObject *find_free_burn_flame_slot(GameState *state, int16_t *saved_cid)
{
    GameObject *first_free = NULL;
    int16_t first_free_cid = -1;
    int active = 0;

    if (!state || !state->level.nasty_shot_data)
        return NULL;

    uint8_t *shots = state->level.nasty_shot_data;
    for (int i = 0; i < NASTY_SHOT_SLOT_COUNT; i++) {
        GameObject *candidate = (GameObject *)(shots + i * OBJECT_SIZE);
        if (OBJ_ZONE(candidate) >= 0) {
            if (candidate->obj.number == OBJ_NBR_BULLET &&
                SHOT_SIZE(*candidate) == AB3D_GUN_FLAMETHROWER &&
                (SHOT_FLAGS(*candidate) & SHOT_FLAG_VISUAL_ONLY)) {
                active++;
                if (active >= ENEMY_BURN_PARTICLE_MAX_ACTIVE)
                    return NULL;
            }
            continue;
        }

        if (!first_free) {
            first_free = candidate;
            first_free_cid = OBJ_CID(candidate);
        }
    }

    if (saved_cid) *saved_cid = first_free_cid;
    return first_free;
}

/* Legacy gain conversion for local player pain. World emitters must use
 * object_play_noise so Noisevol controls distance falloff, not a fixed gain. */
static inline int amiga_noisevol_to_pc(int noisevol)
{
    if (noisevol < 1) noisevol = 1;
    int v = (noisevol * 255 + 400) / 800;
    if (v > 255) v = 255;
    return v;
}

/* Enemy handlers and Anims.s world effects pass the emitter's ObjRotated
 * position and Noisevol to SoundPlayer.s MakeSomeNoise. */
static void object_play_noise(const GameObject *obj, const GameState *state,
                              int sample, int noisevol)
{
    int16_t x, z;
    int cid = OBJ_CID(obj);
    if (!state->level.object_points || cid < 0 ||
        cid >= state->level.num_object_points) return;
    const PlayerState *listener = state->mode == MODE_SLAVE
        ? &state->plr2 : &state->plr1;
    get_object_pos(&state->level, cid, &x, &z);
    int16_t dx = (int16_t)(x - (listener->xoff >> 16));
    int16_t dz = (int16_t)(z - (listener->zoff >> 16));
    int volume = audio_world_volume(noisevol, dx, dz,
                                    listener->sinval, listener->cosval);
    audio_play_sfx(sample, volume, cid);
}

static inline bool enemy_is_human_marine(int8_t obj_type)
{
    return obj_type == OBJ_NBR_FLAME_MARINE
        || obj_type == OBJ_NBR_TOUGH_MARINE
        || obj_type == OBJ_NBR_MARINE;
}

/* Amiga ExplodeIntoBits call sites usually pass d2 derived from the
 * killing blow; marine/alien/worm classes shift it down before spawning bits. */
static int16_t enemy_gib_level_from_damage(const GameObject *obj,
                                           const EnemyParams *params,
                                           int32_t damage)
{
    int32_t d2 = damage;
    if (params &&
        (params->damage_audio_class == ENEMY_DMG_AUDIO_ALIEN ||
         params->damage_audio_class == ENEMY_DMG_AUDIO_WORM ||
         enemy_is_human_marine(obj->obj.number))) {
        d2 >>= 2;
    }
    if (d2 < 1) d2 = 1;
    return (int16_t)d2;
}

/* Queue player damage through damagetaken (raw[19]) so USEPLR1/2 apply
 * hit flash + pain audio exactly like the Amiga path. */
static void player_add_damage(GameState *state, int player_num, int damage)
{
    if (damage <= 0) return;
    if (player_num != 1 && player_num != 2) return;

    GameObject *plr_obj = (player_num == 1)
        ? (GameObject *)state->level.plr1_obj
        : (GameObject *)state->level.plr2_obj;

    if (!plr_obj) {
        PlayerState *plr = (player_num == 1) ? &state->plr1 : &state->plr2;
        plr->energy -= (int16_t)damage;
        if (player_num == 1) state->hitcol = 0xF00;
        else state->hitcol2 = 0xF00;
        audio_play_sample(19, amiga_noisevol_to_pc(PLAYER_PAIN_NOISEVOL));
        return;
    }

    int cur = NASTY_DAMAGE(*plr_obj);
    if (cur < 0) cur = 0;
    int next = cur + damage;
    if (next > 127) next = 127;
    NASTY_SET_DAMAGE(plr_obj, next);
}

static void enemy_apply_death_outcome(GameObject *obj, const EnemyParams *params, bool instant_kill)
{
    if (!instant_kill && params->death_frames[0] >= 0) {
        int8_t original_type = obj->obj.number;
        obj->obj.type_data[0] = 0;
        obj->obj.type_data[1] = original_type;
        OBJ_SET_DEADH(obj, params->death_frames[0]);
        OBJ_SET_DEADL(obj, 0);
        obj->obj.number = OBJ_NBR_DEAD;
    } else {
        OBJ_SET_ZONE(obj, -1);
    }
}

/* FlyingScalyBall soft death:
 * keep the corpse in-world and settle it toward floor height, advancing
 * frame 18->19 while falling, then resting at frame 20.
 * EyeBall.s does not use this dead-state settle path. */
static void enemy_update_flying_soft_dead(GameObject *obj,
                                          const EnemyParams *params,
                                          GameState *state)
{
    if (!obj || !params || !state) return;
    if (OBJ_ZONE(obj) < 0) return;

    NASTY_LIVES(*obj) = 0;
    NASTY_DAMAGE(*obj) = 0;

    int zone_idx = object_resolve_zone_index(&state->level, OBJ_ZONE(obj));
    int use_upper = 0;
    if (zone_idx < 0 || !state->level.zone_adds || !state->level.data) {
        return;
    }

    int32_t zoff = (int32_t)be32(state->level.zone_adds + (uint32_t)zone_idx * 4u);
    const uint8_t *zd = state->level.data + zoff;
    use_upper = object_zone_use_upper(&state->level, zone_idx, obj->obj.in_top);
    if (!use_upper) obj->obj.in_top = 0;
    int32_t floor_h = be32(zd + (use_upper ? ZONE_OFF_UPPER_FLOOR : ZONE_OFF_FLOOR));
    int16_t floor_y = (int16_t)((floor_h >> 7) - params->nas_height);

    int16_t y = obj_w(obj->raw + 4);
    if (y < floor_y) {
        int16_t dy = (int16_t)(state->temp_frames << 4);
        y = (int16_t)(y + dy);
        if (y > floor_y) y = floor_y;
        obj_sw(obj->raw + 4, y);

        int16_t fourth = OBJ_TD_W(obj, ENEMY_FOURTH_TIMER_OFF);
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, (int16_t)(fourth + dy));

        int16_t third = OBJ_TD_W(obj, ENEMY_THIRD_TIMER_OFF);
        third = (int16_t)(third - state->temp_frames);
        if (third < 0) {
            third = 20;
            int16_t frame = OBJ_DEADL(obj);
            if (frame < 19) OBJ_SET_DEADL(obj, (int16_t)(frame + 1));
        }
        OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, third);
    } else {
        obj_sw(obj->raw + 4, floor_y);
        /* Amiga FlyingScalyBall soft death: on first floor contact, burst into bits,
         * then switch to final floor-corpse frame (20). */
        if (OBJ_DEADL(obj) < 20) {
            int splatv = (params->gib_splat_noisevol > 0) ? params->gib_splat_noisevol : 400;
            int16_t gib_level = (int16_t)((OBJ_TD_W(obj, ENEMY_FOURTH_TIMER_OFF) >> 4) + 1);
            object_play_noise(obj, state, 14, splatv);
            explode_into_bits(obj, state, false, gib_level);
            OBJ_SET_DEADL(obj, 20);
        }
    }
}

/* NormalAlien.s / FlameMarine.s: splat #14@400 if damage>1, scream if death anim, instant if huge hit. */
static void enemy_death_marine_like(GameObject *obj, const EnemyParams *params,
                                    GameState *state, int32_t damage,
                                    bool instant_kill, int scream_sample,
                                    bool explosion_damage)
{
    if (damage > 1 || explosion_damage) {
        int16_t gib_level = enemy_gib_level_from_damage(obj, params, damage);
        object_play_noise(obj, state, 14, 400);
        explode_into_bits(obj, state, explosion_damage, gib_level);
    }
    if ((!instant_kill || explosion_damage) && params->death_frames[0] >= 0) {
        object_play_noise(obj, state, scream_sample, 200);
    }
    enemy_apply_death_outcome(obj, params, instant_kill);
}

static int enemy_index_from_object_ptr(const GameState *state, const GameObject *obj)
{
    ptrdiff_t diff;
    int idx;

    if (!state || !state->level.object_data || !obj)
        return -1;

    diff = (const uint8_t *)obj - state->level.object_data;
    if (diff < 0 || (diff % OBJECT_SIZE) != 0)
        return -1;

    idx = (int)(diff / OBJECT_SIZE);
    if (idx < 0 || idx >= MAX_OBJECTS)
        return -1;
    return idx;
}

static void enemy_clear_burning(GameState *state, int obj_index)
{
    if (!state || obj_index < 0 || obj_index >= MAX_OBJECTS)
        return;

    state->enemy_burn_time_left[obj_index] = 0;
    state->enemy_burn_damage_accum[obj_index] = 0;
    state->enemy_burn_particle_timer[obj_index] = 0;
}

static bool enemy_object_is_3d(const GameObject *obj)
{
    return obj && (uint8_t)obj->raw[6] == (uint8_t)OBJ_3D_SPRITE;
}

static bool enemy_can_burn_object(const GameObject *obj)
{
    return obj &&
           obj_type_to_enemy_index(obj->obj.number) >= 0 &&
           !enemy_object_is_3d(obj);
}

static bool enemy_is_burning_index(const GameState *state, int obj_index)
{
    return state &&
           obj_index >= 0 && obj_index < MAX_OBJECTS &&
           state->enemy_burn_time_left[obj_index] > 0;
}

static bool enemy_is_burning_object(const GameState *state, const GameObject *obj)
{
    return enemy_is_burning_index(state, enemy_index_from_object_ptr(state, obj));
}

static int8_t enemy_burn_raw_damage_for_one_life(const EnemyParams *params)
{
    int raw_damage = 1;
    int shift = params ? params->damage_shift : 0;

    if (shift < 0) shift = 0;
    if (shift > 6) shift = 6;
    raw_damage <<= shift;
    if (raw_damage > 127) raw_damage = 127;
    return (int8_t)raw_damage;
}

static int16_t enemy_burn_new_duration(void)
{
    return (int16_t)(ENEMY_BURN_MIN_TICKS +
                     (rand() % (ENEMY_BURN_RANDOM_TICKS + 1)));
}

static void enemy_spawn_burn_flame_particle(GameObject *obj, GameState *state,
                                            int obj_index)
{
    int16_t saved_cid = -1;
    GameObject *part;
    int16_t obj_x, obj_z;
    int16_t obj_y;
    int8_t obj_type;
    int spread;
    int height;
    int world_w = 0;
    int world_h = 0;
    int16_t px, pz, py;
    const BulletAnimFrame *f;

    if (!obj || !state || !state->level.nasty_shot_data ||
        !state->level.object_points)
        return;
    if (!bullet_anim_tables[AB3D_GUN_FLAMETHROWER])
        return;
    if (obj_index < 0 || obj_index >= MAX_OBJECTS)
        return;

    part = find_free_burn_flame_slot(state, &saved_cid);
    if (!part || saved_cid < 0 ||
        saved_cid >= state->level.num_object_points)
        return;

    get_object_pos(&state->level, (int)OBJ_CID(obj), &obj_x, &obj_z);
    obj_type = obj->obj.number;
    if (!enemy_object_is_3d(obj)) {
        world_w = (int)(uint8_t)obj->raw[6];
        world_h = (int)(uint8_t)obj->raw[7];
    }
    if (obj_type >= 0 && obj_type <= OBJ_NBR_GAS_PIPE) {
        if (world_w == 0) world_w = (int)(uint8_t)default_object_world_size[obj_type].w;
        if (world_h == 0) world_h = (int)(uint8_t)default_object_world_size[obj_type].h;
        spread = col_box_table[obj_type].width;
        if (world_w / 2 > spread) spread = world_w / 2;
        height = col_box_table[obj_type].full_height;
        if (world_h > height) height = world_h;
    } else {
        spread = (world_w > 0) ? world_w / 2 : 8;
        height = (world_h > 0) ? world_h : 24;
    }
    if (spread < 4) spread = 4;
    if (height < 12) height = 12;

    obj_y = obj_w(obj->raw + 4);
    px = (int16_t)(obj_x + ((rand() % (spread * 2 + 1)) - spread));
    pz = (int16_t)(obj_z + ((rand() % (spread * 2 + 1)) - spread));
    py = (int16_t)(obj_y + ((rand() % (height + 1)) - (height / 2)));

    memset(part, 0, OBJECT_SIZE);
    OBJ_SET_CID(part, saved_cid);
    OBJ_SET_ZONE(part, OBJ_ZONE(obj));
    part->obj.number = OBJ_NBR_BULLET;
    part->obj.in_top = obj->obj.in_top;
    part->obj.worry = 127;

    SHOT_SIZE(*part) = AB3D_GUN_FLAMETHROWER;
    SHOT_POWER(*part) = 0;
    SHOT_STATUS(*part) = 0;
    SHOT_ANIM(*part) = (uint8_t)(rand() % 6);
    SHOT_SET_ANIM_ACCUM(*part, 0);
    SHOT_SET_LIFE(*part, (int16_t)(rand() % 8));
    SHOT_SET_ACCYPOS(*part, (int32_t)py << 7);
    SHOT_SET_YVEL(*part, (int16_t)(-48 - (rand() % 48)));
    SHOT_SET_GRAV(*part, 0);
    SHOT_SET_FLAGS(*part, SHOT_FLAG_VISUAL_ONLY);
    SHOT_SET_XVEL(*part, (int32_t)(((rand() & 3) - 1) << 16));
    SHOT_SET_ZVEL(*part, (int32_t)(((rand() & 3) - 1) << 16));
    NASTY_SET_EFLAGS(*part, 0);

    f = &bullet_anim_tables[AB3D_GUN_FLAMETHROWER][SHOT_ANIM(*part)];
    if (f->width < 0)
        f = &bullet_anim_tables[AB3D_GUN_FLAMETHROWER][0];
    part->raw[6] = (uint8_t)f->width;
    part->raw[7] = (uint8_t)f->height;
    obj_sw(part->raw + 8, f->vect_num);
    obj_sw(part->raw + 10, f->frame_num);
    part->raw[14] = bullet_fly_src_cols[AB3D_GUN_FLAMETHROWER];
    part->raw[15] = bullet_fly_src_rows[AB3D_GUN_FLAMETHROWER];
    obj_sw(part->raw + 4, py);

    {
        uint8_t *pt = state->level.object_points + (uint32_t)saved_cid * 8u;
        obj_sl(pt, (int32_t)px << 16);
        obj_sl(pt + 4, (int32_t)pz << 16);
        if (state->level.prev_object_points) {
            uint8_t *prev_pt =
                state->level.prev_object_points + (uint32_t)saved_cid * 8u;
            obj_sl(prev_pt, (int32_t)px << 16);
            obj_sl(prev_pt + 4, (int32_t)pz << 16);
        }
    }
}

static void enemy_ignite_burning(GameObject *obj, GameState *state, int obj_index)
{
    int16_t duration;
    bool was_burning;

    if (!obj || !state || obj_index < 0 || obj_index >= MAX_OBJECTS)
        return;
    if (!enemy_can_burn_object(obj))
        return;
    if (NASTY_LIVES(*obj) <= 0)
        return;

    was_burning = state->enemy_burn_time_left[obj_index] > 0;
    duration = enemy_burn_new_duration();
    if (state->enemy_burn_time_left[obj_index] < duration)
        state->enemy_burn_time_left[obj_index] = duration;
    state->enemy_burn_damage_accum[obj_index] = 0;
    if (state->enemy_burn_particle_timer[obj_index] <= 0)
        state->enemy_burn_particle_timer[obj_index] = 1;
    if (!was_burning)
        NASTY_SET_TIMER(*obj, 1);
    obj->obj.worry = 127;
}

static bool enemy_tick_burning(GameObject *obj, GameState *state, int obj_index,
                               const EnemyParams *params)
{
    int16_t frames;
    int32_t time_left;
    int32_t damage_accum;
    int32_t particle_timer;

    if (!obj || !state || obj_index < 0 || obj_index >= MAX_OBJECTS || !params)
        return false;
    if (state->enemy_burn_time_left[obj_index] <= 0)
        return false;

    if (OBJ_ZONE(obj) < 0 || !enemy_can_burn_object(obj) ||
        NASTY_LIVES(*obj) <= 0) {
        enemy_clear_burning(state, obj_index);
        return false;
    }

    frames = state->temp_frames;
    if (frames < 1) frames = 1;
    obj->obj.worry = 127;

    time_left = (int32_t)state->enemy_burn_time_left[obj_index] - frames;
    if (time_left <= 0) {
        enemy_clear_burning(state, obj_index);
        return false;
    }
    state->enemy_burn_time_left[obj_index] = (int16_t)time_left;

    particle_timer = (int32_t)state->enemy_burn_particle_timer[obj_index] - frames;
    if (particle_timer <= 0) {
        enemy_spawn_burn_flame_particle(obj, state, obj_index);
        particle_timer = ENEMY_BURN_PARTICLE_TICKS + (rand() & 3);
    }
    state->enemy_burn_particle_timer[obj_index] = (int16_t)particle_timer;

    damage_accum = (int32_t)state->enemy_burn_damage_accum[obj_index] + frames;
    while (damage_accum >= ENEMY_BURN_DAMAGE_TICKS) {
        damage_accum -= ENEMY_BURN_DAMAGE_TICKS;
        obj->raw[19] = damage_accumulate_u8(
            obj->raw[19],
            (int32_t)(uint8_t)enemy_burn_raw_damage_for_one_life(params));
        if (enemy_check_damage(obj, params, state)) {
            enemy_clear_burning(state, obj_index);
            return true;
        }
        if (NASTY_LIVES(*obj) <= 0 || OBJ_ZONE(obj) < 0) {
            enemy_clear_burning(state, obj_index);
            return true;
        }
    }
    state->enemy_burn_damage_accum[obj_index] = (int16_t)damage_accum;

    if (params->scream_sound >= 0 && (rand() & 31) == 0) {
        object_play_noise(obj, state, params->scream_sound, ENEMY_BURN_SCREAM_NOISEVOL);
    }

    return false;
}

/* Shared boss/mech outcome: turn the defeated enemy into the blue key pickup. */
static void enemy_convert_to_blue_key(GameObject *obj, GameState *state)
{
    if (!obj) return;

    enemy_clear_burning(state, enemy_index_from_object_ptr(state, obj));

    NASTY_LIVES(*obj) = 0;
    NASTY_DAMAGE(*obj) = 0;
    obj->obj.worry = 0;

    obj->obj.number = OBJ_NBR_KEY;
    obj->obj.can_see = (int8_t)0x08; /* blue key condition bit */

    obj_sw(obj->raw + 8, 5);     /* key vect */
    obj_sw(obj->raw + 10, 3);    /* key frame */
    obj->raw[6] = 0x20;          /* world width */
    obj->raw[7] = 0x20;          /* world height */
    obj->raw[14] = 0x10;         /* src cols */
    obj->raw[15] = 0x10;         /* src rows */
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    renderer_invalidate_key_mapping();
#endif

    /* Snap key to the local floor immediately so it does not remain at enemy height. */
    if (state && state->level.zone_adds && state->level.data) {
        int src_zone = object_resolve_zone_index(&state->level, OBJ_ZONE(obj));
        if (src_zone >= 0) {
            int32_t zo = be32(state->level.zone_adds + (uint32_t)src_zone * 4u);
            if (zo > 0) {
                const uint8_t *zd = state->level.data + zo;
                int32_t floor_h = be32(zd + ZONE_OFF_FLOOR);
                int use_upper = object_zone_use_upper(&state->level, src_zone, obj->obj.in_top);
                if (use_upper) floor_h = be32(zd + ZONE_OFF_UPPER_FLOOR);
                else obj->obj.in_top = 0;
                obj_sw(obj->raw + 4, (int16_t)((floor_h >> 7) - 32));
            }
        }
    }
}

/* -----------------------------------------------------------------------
 * Enemy common: check damage and handle death
 *
 * Returns true when damage removed the object or started its death state.
 * ----------------------------------------------------------------------- */
static bool enemy_check_damage_with_robot_blast(GameObject *obj, const EnemyParams *params,
                                                GameState *state, int16_t robot_blast_damage)
{
    int obj_idx = enemy_index_from_object_ptr(state, obj);
    int corpse_type = enemy_corpse_original_type(obj);
    if (corpse_type >= 0) {
        /* Dead floaters retain their enemy type. Never replay living pain or
         * death logic; queued blast damage uses the same silent corpse path. */
        if (obj_idx >= 0 && explosion_damage_flag[obj_idx]) {
            enemy_gib_corpse(obj, state, corpse_type, (uint8_t)obj->raw[19]);
            return true;
        }
        if (obj->obj.number != OBJ_NBR_DEAD) obj->raw[19] = 0;
        return false;
    }
    int8_t raw_damage = (int8_t)obj->raw[19];
    if (raw_damage == 0) return false;

    obj->raw[19] = 0;
    int8_t damage_b = raw_damage;
    int32_t damage = (int32_t)damage_b;

    bool explosion_damage = false;
    if (obj_idx >= 0 && obj_idx < MAX_OBJECTS) {
        explosion_damage = explosion_damage_flag[obj_idx];
        explosion_damage_flag[obj_idx] = 0;
    }

    /* Amiga damage path is byte-based (move.b/asr.b/sub.b):
     * preserve signed 8-bit behavior (including wrap/negative outcomes). */
    if (params->damage_shift > 0) {
        int shift = (int)params->damage_shift;
        if (shift < 0) shift = 0;
        if (shift > 7) shift = 7;
        while (shift-- > 0) {
            damage_b = (int8_t)(damage_b >> 1);
        }
        if (damage_b == 0) {
            if (!params->min_damage_after_shift) {
                return false; /* Amiga beq .noscream path after asr.b. */
            }
            damage_b = 1; /* Amiga variants that force minimum 1 on zero result. */
        }
        damage = (int32_t)damage_b;
    }

    {
        int8_t lives_b = NASTY_LIVES(*obj);
        lives_b = (int8_t)(lives_b - damage_b); /* sub.b semantics */
        NASTY_LIVES(*obj) = lives_b;
        if (lives_b > 0) {
            if (params->scream_sound >= 0) {
                object_play_noise(obj, state, params->scream_sound, 200);
            }
            return false;
        }
    }

    /* Instant-kill parity:
     * - Flying/Eyeball compare raw blow directly (> 40).
     * - NormalAlien + human marines + HalfWorm compare AFTER an extra asr #2
     *   in their kill branches, so the effective threshold is much higher. */
    bool instant_kill = false;
    if (params->explode_threshold > 0) {
        int32_t instant_cmp = damage;

        if (params->damage_audio_class == ENEMY_DMG_AUDIO_ALIEN ||
            params->damage_audio_class == ENEMY_DMG_AUDIO_WORM ||
            enemy_is_human_marine(obj->obj.number)) {
            instant_cmp >>= 2;
        }

        if (params->damage_audio_class == ENEMY_DMG_AUDIO_FLYING) {
            instant_kill = (instant_cmp > params->explode_threshold);
        } else {
            instant_kill = (instant_cmp >= params->explode_threshold);
        }
    }

    /* Human marines: FlameMarine.s / ToughMarine.s / MutantMarine.s */
    if (enemy_is_human_marine(obj->obj.number)) {
        enemy_death_marine_like(obj, params, state, damage, instant_kill, 0, explosion_damage);
        return true;
    }

    switch (params->damage_audio_class) {
    case ENEMY_DMG_AUDIO_ALIEN:
        enemy_death_marine_like(obj, params, state, damage, instant_kill, 0, explosion_damage);
        return true;

    case ENEMY_DMG_AUDIO_ROBOT:
        /* Amiga Robot.s death:
         * - trigger blast + robot death sound
         * - convert robot object into a key pickup (bit 0x08, key frame 3). */
        {
            int16_t bx = 0, bz = 0;
            get_object_pos(&state->level, (int)OBJ_CID(obj), &bx, &bz);
            object_play_noise(obj, state, 15, 400);
            compute_blast(state, bx, bz, ((int32_t)obj_w(obj->raw + 4)) << 7,
                          robot_blast_damage, OBJ_ZONE(obj), obj->obj.in_top);
            enemy_convert_to_blue_key(obj, state);
        }
        return true;

    case ENEMY_DMG_AUDIO_BIG_GIB:
        /* BigRedThing.s / BigClaws.s / Tree.s: #14@400 + gibs, no screamsound on kill */
        object_play_noise(obj, state, 14, 400);
        explode_into_bits(obj, state, explosion_damage, 7);
        if (obj->obj.number == OBJ_NBR_HUGE_RED_THING) {
            /* Final boss should drop the blue key on death. */
            enemy_convert_to_blue_key(obj, state);
        } else {
            enemy_apply_death_outcome(obj, params, instant_kill);
        }
        return true;

    case ENEMY_DMG_AUDIO_WORM: {
        /* HalfWorm.s: splat #14 @300 if damage>1; scream #27@200 for anim; instant if damage>=80 */
        int splatv = (params->gib_splat_noisevol > 0) ? params->gib_splat_noisevol : 400;
        if (damage > 1 || explosion_damage) {
            int16_t gib_level = enemy_gib_level_from_damage(obj, params, damage);
            object_play_noise(obj, state, 14, splatv);
            explode_into_bits(obj, state, explosion_damage, gib_level);
        }
        if ((!instant_kill || explosion_damage) && params->death_frames[0] >= 0) {
            object_play_noise(obj, state, params->scream_sound, 200);
        }
        enemy_apply_death_outcome(obj, params, instant_kill);
        return true;
    }

    case ENEMY_DMG_AUDIO_FLYING:
        /* EyeBall.s: kill path always gibs/removes (sample #14 @ 400). */
        if (obj->obj.number == OBJ_NBR_EYEBALL) {
            object_play_noise(obj, state, 14, 400);
            explode_into_bits(obj, state, explosion_damage, 9);
            OBJ_SET_ZONE(obj, -1);
            return true;
        }

        /* FlyingScalyBall.s: killing blow >40 -> #14@400+gib; else #8@200 + soft death. */
        if (instant_kill) {
            object_play_noise(obj, state, 14, 400);
            explode_into_bits(obj, state, explosion_damage, 9);
            if (explosion_damage && params->scream_sound >= 0)
                object_play_noise(obj, state, params->scream_sound, 200);
            OBJ_SET_ZONE(obj, -1);
        } else {
            if (params->scream_sound >= 0)
                object_play_noise(obj, state, params->scream_sound, 200);
            NASTY_LIVES(*obj) = 0;
            OBJ_SET_DEADL(obj, 18);
            OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, 30);
            OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, 0);
        }
        return true;

    case ENEMY_DMG_AUDIO_BIGUGLY:
        /* BigUglyAlien.s: lowscream #8 @200 only, no gibs on kill */
        if (params->scream_sound >= 0)
            object_play_noise(obj, state, params->scream_sound, 200);
        enemy_apply_death_outcome(obj, params, instant_kill);
        return true;

    case ENEMY_DMG_AUDIO_GENERIC:
    default:
        if (params->death_sound >= 0) {
            object_play_noise(obj, state, params->death_sound, 200);
        }
        if (damage > 1 || explosion_damage) {
            int16_t gib_level = enemy_gib_level_from_damage(obj, params, damage);
            explode_into_bits(obj, state, explosion_damage, gib_level);
        }
        enemy_apply_death_outcome(obj, params, instant_kill);
        return true;
    }
}

static bool enemy_check_damage(GameObject *obj, const EnemyParams *params, GameState *state)
{
    return enemy_check_damage_with_robot_blast(obj, params, state, 120);
}

static int16_t enemy_min_player_separation_for_type(int8_t obj_type)
{
    switch (obj_type) {
    case OBJ_NBR_ALIEN:
        return RED_ALIEN_MIN_PLAYER_DIST;
    case OBJ_NBR_HUGE_RED_THING:
        return HUGE_RED_MIN_PLAYER_DIST;
    case OBJ_NBR_SMALL_RED_THING:
        return SMALL_RED_THING_MIN_PLAYER_DIST;
    default:
        return 0;
    }
}

static int16_t enemy_base_player_collision_separation(int8_t enemy_type, int8_t player_type)
{
    if (enemy_type < 0 || enemy_type > 20) return 0;
    if (player_type < 0 || player_type > 20) return 0;
    return (int16_t)(col_box_table[enemy_type].width + col_box_table[player_type].width);
}

static bool enemy_player_vertical_overlap(const GameObject *obj,
                                          const PlayerState *plr,
                                          int8_t player_type)
{
    if (!obj || !plr) return false;
    if (obj->obj.number < 0 || obj->obj.number > 20) return false;
    if (player_type < 0 || player_type > 20) return false;

    {
        int16_t enemy_y = obj_w(obj->raw + 4);
        int16_t plr_y = (int16_t)((plr->yoff + plr->s_height / 2) >> 7);
        int16_t enemy_bot = (int16_t)(enemy_y - col_box_table[obj->obj.number].half_height);
        int16_t enemy_top = (int16_t)(enemy_y + col_box_table[obj->obj.number].half_height);
        int16_t plr_bot = (int16_t)(plr_y - col_box_table[player_type].half_height);
        int16_t plr_top = (int16_t)(plr_y + col_box_table[player_type].half_height);
        return !(enemy_top < plr_bot || enemy_bot > plr_top);
    }
}

static int32_t enemy_player_overlap_depth_at(const GameObject *obj,
                                             const PlayerState *plr,
                                             int8_t player_type,
                                             int16_t x, int16_t z,
                                             int16_t min_dist)
{
    if (!obj || !plr || min_dist <= 0) return -1;
    if (!enemy_player_vertical_overlap(obj, plr, player_type)) return -1;

    {
        int32_t dx = (int32_t)x - (int32_t)(plr->xoff >> 16);
        int32_t dz = (int32_t)z - (int32_t)(plr->zoff >> 16);
        int32_t adx = (dx < 0) ? -dx : dx;
        int32_t adz = (dz < 0) ? -dz : dz;
        if (adx > min_dist || adz > min_dist) return -1;
        return (int32_t)(min_dist - adx) + (int32_t)(min_dist - adz);
    }
}

static void enemy_prevent_deeper_player_overlap(const GameObject *obj, const GameState *state,
                                                int16_t oldx, int16_t oldz,
                                                int16_t *x, int16_t *z)
{
    if (!obj || !state || !x || !z) return;
    if (obj->obj.number < 0 || obj->obj.number > 20) return;

    {
        int16_t extra_dist = enemy_min_player_separation_for_type(obj->obj.number);

        if (state->plr1.zone >= 0) {
            int16_t min_dist = enemy_base_player_collision_separation(obj->obj.number, OBJ_NBR_PLR1);
            int32_t old_depth, new_depth;
            if (extra_dist > min_dist) min_dist = extra_dist;
            old_depth = enemy_player_overlap_depth_at(obj, &state->plr1, OBJ_NBR_PLR1, oldx, oldz, min_dist);
            new_depth = enemy_player_overlap_depth_at(obj, &state->plr1, OBJ_NBR_PLR1, *x, *z, min_dist);
            if (new_depth >= 0 && (old_depth < 0 || new_depth > old_depth)) {
                *x = oldx;
                *z = oldz;
                return;
            }
        }

        if (state->mode != MODE_SINGLE && state->plr2.zone >= 0) {
            int16_t min_dist = enemy_base_player_collision_separation(obj->obj.number, OBJ_NBR_PLR2);
            int32_t old_depth, new_depth;
            if (extra_dist > min_dist) min_dist = extra_dist;
            old_depth = enemy_player_overlap_depth_at(obj, &state->plr2, OBJ_NBR_PLR2, oldx, oldz, min_dist);
            new_depth = enemy_player_overlap_depth_at(obj, &state->plr2, OBJ_NBR_PLR2, *x, *z, min_dist);
            if (new_depth >= 0 && (old_depth < 0 || new_depth > old_depth)) {
                *x = oldx;
                *z = oldz;
                return;
            }
        }
    }
}

/* General enemy step behavior:
 * - Ground enemies need robust cross-zone traversal on authored stair links.
 * - Keep per-enemy step_up as authored, but enforce a minimum practical
 *   step-up and a bounded step-down so down-steps work without making
 *   enemies walk off high platforms too aggressively.
 */
#define ENEMY_STEP_UP_MIN_DEFAULT     (40 * 256)
#define ENEMY_STEP_DOWN_MIN_DEFAULT   (40 * 256)

static void enemy_apply_step_limits(const GameObject *obj,
                                    const EnemyParams *params,
                                    MoveContext *ctx)
{
    int32_t step_up_min = ENEMY_STEP_UP_MIN_DEFAULT;
    int32_t step_up = params ? params->step_up : step_up_min;
    int32_t step_down_min = ENEMY_STEP_DOWN_MIN_DEFAULT;
    int32_t step_down = params ? params->step_down : step_down_min;
    bool flying = false;

    if (!ctx) return;
    if (step_up < 0) step_up = 0;
    if (step_down < 0) step_down = 0;

    if (obj) {
        if (obj->obj.number == OBJ_NBR_SMALL_RED_THING) {
            /* BigClaws.s writes StepUpVal/StepDownVal directly every tick. */
            ctx->step_up_val = params ? params->step_up : (20 * 256);
            ctx->step_down_val = params ? params->step_down : (20 * 256);
            return;
        }
        flying = (obj->obj.number == OBJ_NBR_FLYING_NASTY ||
                  obj->obj.number == OBJ_NBR_EYEBALL);
    }

    if (!flying) {
        if (step_up < step_up_min) step_up = step_up_min;
        if (step_down < step_down_min) step_down = step_down_min;
    }

    ctx->step_up_val = step_up;
    ctx->step_down_val = step_down;
}

/* -----------------------------------------------------------------------
 * Enemy common: wander behavior using Amiga-style ObjTimer ranges.
 * ----------------------------------------------------------------------- */
static void enemy_wander_with_timer_mode(GameObject *obj, const EnemyParams *params,
                                         GameState *state, int16_t timer_base,
                                         int16_t timer_mask,
                                         bool force_random_facing)
{
    bool flying_hover = (obj->obj.number == OBJ_NBR_FLYING_NASTY ||
                         obj->obj.number == OBJ_NBR_EYEBALL);
    int16_t timer = NASTY_TIMER(*obj);
    timer -= state->temp_frames;

    if (timer <= 0) {
        timer = timer_base;
        if (timer_mask > 0) {
            timer = (int16_t)(timer + (rand() & timer_mask));
        }

        if (!flying_hover || force_random_facing) {
            int16_t new_facing = (int16_t)(rand() & 8190);
            NASTY_SET_FACING(*obj, new_facing);
        }

        if (flying_hover) {
            /* Amiga EyeBall/FlyingScalyBall: ObjTimer rollover updates
             * TurnSpeed + objyvel (not an immediate random Facing snap). */
            int16_t turn_speed = (int16_t)(((rand() >> 4) & 255) - 128);
            turn_speed = (int16_t)(turn_speed * 2);
            OBJ_SET_TD_W(obj, ENEMY_TURN_SPEED_OFF, turn_speed);

            int16_t yv = (int16_t)(((rand() >> 4) & 7) - 3);
            yv = (int16_t)(yv - ((rand() >> 5) & 1));
            OBJ_SET_TD_W(obj, ENEMY_OBJ_YVEL_OFF, yv);
        }
    }

    NASTY_SET_TIMER(*obj, timer);

    int16_t facing = NASTY_FACING(*obj);
    int16_t speed = NASTY_MAXSPD(*obj);
    if (speed == 0) speed = 4;
    /* Shared enemy movement helpers use -sin/-cos translation. Robot.s uses
     * GoInDirection (+sin/+cos), so use a 180-degree phase shift here to
     * preserve Amiga-facing semantics for the robot. */
    int16_t move_facing = facing;
    if (obj->obj.number == OBJ_NBR_ROBOT) {
        move_facing = (int16_t)((move_facing + ANGLE_180) & ANGLE_MASK);
    }
    int16_t obj_x, obj_z;
    int cid = (int)OBJ_CID(obj);
    if (cid < 0) return;
    get_object_pos(&state->level, cid, &obj_x, &obj_z);

    /* Amiga enemy scripts use type-specific object-collision masks and
     * some types skip pre-move Collision entirely. */
    uint32_t collide_mask = 0x3FDE1;
    bool use_pre_collision = true;
    switch (obj->obj.number) {
    case OBJ_NBR_ALIEN:
        collide_mask = 0x3FDE1;
        break;
    case OBJ_NBR_WORM:
        collide_mask = 0x7FDE1;
        break;
    case OBJ_NBR_TREE:
        collide_mask = 0xDFDE1;
        break;
    case OBJ_NBR_HUGE_RED_THING:
        collide_mask = 0x0DE1;
        break;
    case OBJ_NBR_SMALL_RED_THING:
    case OBJ_NBR_FLAME_MARINE:
    case OBJ_NBR_TOUGH_MARINE:
    case OBJ_NBR_MARINE:
    case OBJ_NBR_FLYING_NASTY:
    case OBJ_NBR_EYEBALL:
        collide_mask = 0xFFDE1;
        break;
    case OBJ_NBR_ROBOT:
    case OBJ_NBR_BIG_NASTY:
        use_pre_collision = false;
        break;
    default:
        break;
    }

    MoveContext ctx;
    move_context_init(&ctx);
    ctx.oldx = obj_x;
    ctx.oldz = obj_z;
    enemy_motion_step_in_facing(obj, state, &ctx, move_facing,
                                (int32_t)speed * (int32_t)state->temp_frames);
    ctx.thing_height = params->thing_height;
    int zone_slots = level_zone_slot_count(&state->level);
    {
        int32_t move_y = enemy_move_y_for_context(obj, params, state, zone_slots);
        ctx.oldy = move_y;
        ctx.newy = move_y;
    }
    enemy_apply_step_limits(obj, params, &ctx);
    ctx.extlen = params->extlen;
    ctx.awayfromwall = params->awayfromwall;
    ctx.collide_flags = collide_mask;
    ctx.coll_id = OBJ_CID(obj);
    ctx.pos_shift = 0;
    ctx.stood_in_top = obj->obj.in_top;
    if (OBJ_ZONE(obj) >= 0 && state->level.zone_adds && state->level.data) {
        int src_zone = level_connect_to_zone_index(&state->level, OBJ_ZONE(obj));
        if (src_zone < 0 && OBJ_ZONE(obj) < zone_slots)
            src_zone = OBJ_ZONE(obj);
        if (src_zone >= 0 && src_zone < zone_slots) {
            int32_t zo = (int32_t)be32(state->level.zone_adds + (uint32_t)src_zone * 4u);
            ctx.objroom = (uint8_t *)(state->level.data + zo);
        }
    }

    /* Amiga enemy flow checks zone teleports before directional movement. */
    if (!enemy_try_zone_teleport(obj, state, &ctx)) {
        /* Amiga enemy flow: many types do object Collision first; some (Robot/BigUgly) don't. */
        if (use_pre_collision) {
            collision_check(&ctx, &state->level);
        }
        if (ctx.hitwall) {
            ctx.newx = ctx.oldx;
            ctx.newz = ctx.oldz;
        } else {
            /* Amiga enemy scripts make one MoveObject call per movement tick. */
            move_object(&ctx, &state->level);
        }

        /* Robot.s does not run the extra anti-overlap guard; keeping it disabled
         * here avoids mech stalls at close range in parity-critical battles. */
        if (obj->obj.number != OBJ_NBR_ROBOT && !flying_hover) {
            int16_t contact_x = (int16_t)ctx.newx;
            int16_t contact_z = (int16_t)ctx.newz;
            enemy_prevent_deeper_player_overlap(obj, state, (int16_t)ctx.oldx, (int16_t)ctx.oldz,
                                                &contact_x, &contact_z);
            ctx.newx = contact_x;
            ctx.newz = contact_z;
        }

    }

    enemy_commit_move_context(obj, state, &ctx);

    if (ctx.hitwall) {
        /* FlyingScalyBall.s / EyeBall.s keep ObjTimer unchanged on wall hit
         * (the move.w #-1,ObjTimer(a0) line is commented out there). */
        if (!flying_hover) {
            NASTY_SET_TIMER(*obj, -1);
        }
    }
}

static void enemy_wander_with_timer(GameObject *obj, const EnemyParams *params,
                                    GameState *state, int16_t timer_base,
                                    int16_t timer_mask)
{
    enemy_wander_with_timer_mode(obj, params, state, timer_base, timer_mask, false);
}

static void enemy_burn_wander(GameObject *obj, const EnemyParams *params,
                              GameState *state)
{
    int16_t timer;
    int16_t max_timer;

    if (!obj || !params || !state)
        return;

    timer = NASTY_TIMER(*obj);
    max_timer = ENEMY_BURN_WANDER_TIMER_BASE + ENEMY_BURN_WANDER_TIMER_MASK;
    if (timer > max_timer)
        NASTY_SET_TIMER(*obj, 1);

    enemy_wander_with_timer_mode(obj, params, state,
                                 ENEMY_BURN_WANDER_TIMER_BASE,
                                 ENEMY_BURN_WANDER_TIMER_MASK,
                                 true);
}

/* -----------------------------------------------------------------------
 * Map ObjNumber -> enemy_params index
 * ----------------------------------------------------------------------- */
static int obj_type_to_enemy_index(int8_t obj_type)
{
    switch (obj_type) {
    case OBJ_NBR_ALIEN:          return 0;
    case OBJ_NBR_ROBOT:          return 1;
    case OBJ_NBR_HUGE_RED_THING: return 2;
    case OBJ_NBR_WORM:           return 3;
    case OBJ_NBR_FLAME_MARINE:   return 4;
    case OBJ_NBR_TOUGH_MARINE:   return 5;
    case OBJ_NBR_MARINE:         return 6;  /* Mutant Marine */
    case OBJ_NBR_BIG_NASTY:      return 7;
    case OBJ_NBR_SMALL_RED_THING:return 8;  /* BigClaws uses same slot */
    case OBJ_NBR_FLYING_NASTY:   return 9;
    case OBJ_NBR_EYEBALL:        return 9;  /* same params as FlyingNasty */
    case OBJ_NBR_TREE:           return 10;
    default:                     return -1;
    }
}

/* Decorative billboard props in level data can use obj.number == -1, same as
 * runtime enemy corpses. Distinguish true corpses by validating the dead-state
 * tuple written by enemy_apply_death_outcome: type_data[1]=original type,
 * type_data[0]=death index, OBJ_DEADH=death frame. */
static bool dead_object_is_runtime_corpse(const GameObject *obj)
{
    if (!obj) return false;

    int8_t original_type = obj->obj.type_data[1];
    int param_idx = obj_type_to_enemy_index(original_type);
    if (param_idx < 0 || param_idx >= num_enemy_types) return false;

    int death_index = (int)(uint8_t)obj->obj.type_data[0];
    if (death_index < 0 || death_index >= 30) return false;

    int16_t expected_frame = enemy_params[param_idx].death_frames[death_index];
    if (expected_frame < 0) return false;

    return OBJ_DEADH(obj) == expected_frame;
}

static void enemy_update_corpse_animation(GameObject *obj, int16_t frames)
{
    /* Negative object numbers also identify authored vector/billboard props. */
    if ((uint8_t)obj->raw[6] == (uint8_t)OBJ_3D_SPRITE ||
        !dead_object_is_runtime_corpse(obj))
        return;

    int param_idx = obj_type_to_enemy_index(obj->obj.type_data[1]);
    const EnemyParams *params = &enemy_params[param_idx];
    int8_t death_index = obj->obj.type_data[0];
    int16_t dead_l = OBJ_DEADL(obj);
    dead_l += frames;
    if (dead_l >= 1) {
        int advances = 1;
        /* NormalAlien.s, HalfWorm.s and the three Marine.s .stillalive
         * death paths subtract the full TempFrames from ThirdTimer. Our
         * reversed tables therefore advance by elapsed vblanks, including
         * when a slow display frame latches several of them at once.
         * BigRedThing.s / BigClaws.s instead add #1 per call. */
        switch (obj->obj.type_data[1]) {
        case OBJ_NBR_ALIEN:
        case OBJ_NBR_WORM:
        case OBJ_NBR_MARINE:
        case OBJ_NBR_TOUGH_MARINE:
        case OBJ_NBR_FLAME_MARINE:
            advances = dead_l;
            break;
        }
        dead_l = 0;
        while (advances-- > 0 && death_index + 1 < 30 &&
               params->death_frames[death_index + 1] >= 0) {
            death_index++;
            obj->obj.type_data[0] = death_index;
            OBJ_SET_DEADH(obj, params->death_frames[death_index]);
        }
    }
    OBJ_SET_DEADL(obj, dead_l);
}

/* Both dead-state formats remain blast targets: animated OBJ_NBR_DEAD
 * records store their original type in raw[19], while soft-dead floaters
 * retain their enemy type and have zero lives. Decorative props are not
 * corpses, even when they use the same negative object number. */
static int enemy_corpse_original_type(const GameObject *obj)
{
    if (!obj || OBJ_ZONE(obj) < 0) return -1;
    if (obj->obj.number == OBJ_NBR_DEAD) {
        if ((uint8_t)obj->raw[6] == (uint8_t)OBJ_3D_SPRITE ||
            !dead_object_is_runtime_corpse(obj)) return -1;
        return obj->obj.type_data[1];
    }
    /* Other enemy types finish dying by converting to OBJ_NBR_DEAD, a
     * pickup, or a removed object. Zero lives alone can also mean an enemy
     * is still inside its first death handler (not yet a corpse). */
    if (obj->obj.number == OBJ_NBR_FLYING_NASTY && NASTY_LIVES(*obj) <= 0)
        return obj->obj.number;
    return -1;
}

/* Requested behavior beyond the original death handlers: a blasted corpse
 * produces only the existing Anims.s ExplodeIntoBits debris, without pain,
 * death audio, loot or a repeated death blast. Copy before reusing raw[19],
 * which is the original-type tag on animated corpses, not a damage byte. */
static void enemy_gib_corpse(GameObject *obj, GameState *state, int original_type,
                             int32_t blast_damage)
{
    GameObject corpse = *obj;
    corpse.obj.number = (int8_t)original_type;
    const EnemyParams *params = &enemy_params[obj_type_to_enemy_index(corpse.obj.number)];
    int16_t gib_level = enemy_gib_level_from_damage(&corpse, params, blast_damage);
    explode_into_bits(&corpse, state, true, gib_level);
    int index = enemy_index_from_object_ptr(state, obj);
    if (index >= 0) {
        explosion_damage_flag[index] = 0;
        enemy_clear_burning(state, index);
    }
    NASTY_LIVES(*obj) = 0;
    obj->raw[19] = 0;
    OBJ_SET_ZONE(obj, -1);
}

/* -----------------------------------------------------------------------
 * Update obj->obj.can_see via CanItBeSeen for both players.
 * Bit 0 = can see player 1, bit 1 = can see player 2.
 * Called by every enemy handler each tick (Amiga: each NormalAlien / MutantMarine
 * calls CanItBeSeen itself in its prowl/attack routine).
 * ----------------------------------------------------------------------- */
static void enemy_update_can_see(GameObject *obj, GameState *state)
{
    int enemy_zone = object_resolve_zone_index(&state->level, OBJ_ZONE(obj));
    if (enemy_zone < 0) return;
    if (obj->obj.in_top && !object_zone_use_upper(&state->level, enemy_zone, 1))
        obj->obj.in_top = 0;
    const uint8_t *from_room = level_get_zone_data_ptr(&state->level, (int16_t)enemy_zone);
    if (!from_room) return;

    int enemy_cid = (int)OBJ_CID(obj);
    int16_t enemy_x = 0, enemy_z = 0;
    get_object_pos(&state->level, enemy_cid, &enemy_x, &enemy_z);
    int16_t viewer_y = (int16_t)obj_w(obj->raw + 4);

    obj->obj.can_see = 0;

    /* Player 1 -> bit 0 */
    {
        int plr_zone = object_resolve_zone_index(&state->level, state->plr1.zone);
        const uint8_t *to_room = (plr_zone >= 0)
            ? level_get_zone_data_ptr(&state->level, (int16_t)plr_zone)
            : NULL;
        if (to_room) {
            int16_t plr_zone_word = be16(to_room + 0);
            int16_t plr_x    = (int16_t)state->plr1.p_xoff;
            int16_t plr_z    = (int16_t)state->plr1.p_zoff;
            int16_t target_y = (int16_t)(state->plr1.p_yoff >> 7);
            uint8_t vis = can_it_be_seen(&state->level,
                                         from_room, to_room, plr_zone_word,
                                         enemy_x, enemy_z, viewer_y,
                                         plr_x, plr_z, target_y,
                                         obj->obj.in_top,
                                         state->plr1.stood_in_top, 0);
            if (vis) obj->obj.can_see |= 0x01;
        }
    }
    /* Player 2 -> bit 1 */
    {
        int plr_zone = object_resolve_zone_index(&state->level, state->plr2.zone);
        const uint8_t *to_room = (plr_zone >= 0)
            ? level_get_zone_data_ptr(&state->level, (int16_t)plr_zone)
            : NULL;
        if (to_room) {
            int16_t plr_zone_word = be16(to_room + 0);
            int16_t plr_x    = (int16_t)state->plr2.p_xoff;
            int16_t plr_z    = (int16_t)state->plr2.p_zoff;
            int16_t target_y = (int16_t)(state->plr2.p_yoff >> 7);
            uint8_t vis = can_it_be_seen(&state->level,
                                         from_room, to_room, plr_zone_word,
                                         enemy_x, enemy_z, viewer_y,
                                         plr_x, plr_z, target_y,
                                         obj->obj.in_top,
                                         state->plr2.stood_in_top, 0);
            if (vis) obj->obj.can_see |= 0x02;
        }
    }
}

/* -----------------------------------------------------------------------
 * Enemy helper timers and class-specific support
 * ----------------------------------------------------------------------- */
static int16_t enemy_tick_third_timer(GameObject *obj, GameState *state,
                                      int can_see, int16_t no_los_base,
                                      int16_t no_los_mask)
{
    int16_t third_timer = OBJ_TD_W(obj, ENEMY_THIRD_TIMER_OFF);
    if (can_see) {
        third_timer -= state->temp_frames;
        if (third_timer < 0) third_timer = 0;
    } else {
        third_timer = no_los_base;
        if (no_los_mask > 0) {
            third_timer = (int16_t)(third_timer + (rand() & no_los_mask));
        }
    }
    OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, third_timer);
    return third_timer;
}

/* Amiga SecTimer: occasional howl/hiss (NormalAlien.s lines 278–303, 582–608;
 * FlyingScalyBall.s 352–374, 662–684). Sample = howl1/howl2 (17–18) or newhiss (16). */
static void enemy_tick_sec_timer_vocal(GameObject *obj, GameState *state,
                                       const EnemyParams *params, int attacking)
{
    if (params->periodic_vocal1 < 0)
        return;
    if (params->hiss_timer_min <= 0 && params->hiss_timer_range <= 0)
        return;

    int16_t sec = OBJ_TD_W(obj, ENEMY_SEC_TIMER_OFF);
    sec = (int16_t)(sec - state->temp_frames);
    if (sec < 0) {
        int samp = params->periodic_vocal1;
        if (params->periodic_vocal2 >= params->periodic_vocal1) {
            int vspan = params->periodic_vocal2 - params->periodic_vocal1 + 1;
            samp = params->periodic_vocal1 + (int)(rand() % vspan);
        }
        int noisevol = attacking ? params->periodic_vol_attack : params->periodic_vol_idle;
        object_play_noise(obj, state, samp, noisevol);

        int tspan = (int)params->hiss_timer_range + 1;
        if (tspan < 1) tspan = 1;
        sec = (int16_t)(params->hiss_timer_min + (rand() % tspan));
    }
    OBJ_SET_TD_W(obj, ENEMY_SEC_TIMER_OFF, sec);
}

/* Amiga ObjectDataHandler gates *all* ItsA* handlers on objWorry != 0 (Anims.s Objectloop).
 * AB3DI.s then does: for each object in a zone whose bit is set in WorkSpace (built from the
 * player's visible room graph), or.b #127,objWorry — so off-screen / non-visible-zone objects
 * do not run (including gas pipes: ItsAGasPipe clears worry each tick). */
static bool object_type_uses_worry_gate(int8_t obj_type)
{
    switch (obj_type) {
    case OBJ_NBR_ALIEN:
    case OBJ_NBR_ROBOT:
    case OBJ_NBR_BIG_NASTY:
    case OBJ_NBR_FLYING_NASTY:
    case OBJ_NBR_EYEBALL:
    case OBJ_NBR_MARINE:
    case OBJ_NBR_WORM:
    case OBJ_NBR_HUGE_RED_THING:
    case OBJ_NBR_SMALL_RED_THING:
    case OBJ_NBR_TREE:
    case OBJ_NBR_TOUGH_MARINE:
    case OBJ_NBR_FLAME_MARINE:
    case OBJ_NBR_GAS_PIPE:
        return true;
    default:
        return false;
    }
}

/* Amiga handlers set objY (4(a0)) from floor using per-type constants for most enemies,
 * not raw object height byte 7(a0). Matching these offsets avoids "floating" enemies. */
static int object_floor_render_offset_units(const GameObject *obj, int8_t obj_type)
{
    switch (obj_type) {
    case OBJ_NBR_ALIEN:           return 40;   /* NormalAlien.s: sub.w #40,d0 */
    case OBJ_NBR_ROBOT:           return 120;  /* Robot.s: sub.w #120,d0 */
    case OBJ_NBR_BIG_NASTY:       return 70;   /* BigUglyAlien.s: sub.w #70,d0 */
    case OBJ_NBR_MARINE:
    case OBJ_NBR_TOUGH_MARINE:
    case OBJ_NBR_FLAME_MARINE:    return 64;   /* *Marine.s: sub.w #64,d0 */
    case OBJ_NBR_WORM:            return 100;  /* HalfWorm.s: sub.w #100,d0 */
    case OBJ_NBR_HUGE_RED_THING:  return 256;  /* BigRedThing.s: asr.l #7 floor; sub.w #256,d0 */
    case OBJ_NBR_SMALL_RED_THING: return 128;  /* BigClaws.s:    asr.l #7 floor; sub.w #128,d0 */
    case OBJ_NBR_TREE:            return 100;  /* Tree.s: sub.w #100,d0 */
    default: {
        int world_h = (int)(uint8_t)obj->raw[7];
        if (world_h == 0) world_h = 32;
        return world_h;
    }
    }
}

/* Amiga handlers (most enemies): decay low 7 bits, preserve bit 7 latch. */
static void enemy_decay_worry_latched(GameObject *obj)
{
    uint8_t w = (uint8_t)obj->obj.worry;
    uint8_t hi = (uint8_t)(w & 0x80u);
    uint8_t lo = (uint8_t)(w & 0x7Fu);
    if (lo > 0)
        lo--;
    obj->obj.worry = (int8_t)(hi | lo);
}

/* Amiga Robot.s uses "sub.b #1,objWorry(a0)" (full byte decay). */
static void enemy_decay_worry_full_byte(GameObject *obj)
{
    uint8_t w = (uint8_t)obj->obj.worry;
    w = (uint8_t)(w - 1u);
    obj->obj.worry = (int8_t)w;
}

static bool enemy_type_slot_reusable_for_tree_spawn(int8_t obj_type)
{
    switch (obj_type) {
    case OBJ_NBR_DEAD:
    case OBJ_NBR_ALIEN:
    case OBJ_NBR_ROBOT:
    case OBJ_NBR_BIG_NASTY:
    case OBJ_NBR_FLYING_NASTY:
    case OBJ_NBR_MARINE:
    case OBJ_NBR_WORM:
    case OBJ_NBR_HUGE_RED_THING:
    case OBJ_NBR_SMALL_RED_THING:
    case OBJ_NBR_TREE:
    case OBJ_NBR_EYEBALL:
    case OBJ_NBR_TOUGH_MARINE:
    case OBJ_NBR_FLAME_MARINE:
    case OBJ_NBR_GAS_PIPE:
        return true;
    default:
        return false;
    }
}

static bool enemy_spawn_tree_eyeball(GameObject *tree, GameState *state)
{
    if (!state->level.object_data || !state->level.object_points) return false;

    int16_t tree_x = 0, tree_z = 0;
    get_object_pos(&state->level, (int)OBJ_CID(tree), &tree_x, &tree_z);

    int obj_index = 0;
    while (1) {
        GameObject *obj = get_object(&state->level, obj_index);
        if (!obj) break;
        if (OBJ_CID(obj) < 0) break;
        if (obj == tree) {
            obj_index++;
            continue;
        }
        if (OBJ_ZONE(obj) >= 0) {
            obj_index++;
            continue;
        }
        if (!enemy_type_slot_reusable_for_tree_spawn(obj->obj.number)) {
            obj_index++;
            continue;
        }

        {
            int16_t spawn_cid = OBJ_CID(obj);
            memset(obj->raw + 2, 0, OBJECT_SIZE - 2);
            OBJ_SET_CID(obj, spawn_cid);
        }

        obj->obj.number = OBJ_NBR_EYEBALL;
        obj->obj.can_see = 0;
        obj->obj.worry = 1;
        obj->obj.in_top = tree->obj.in_top;
        OBJ_SET_ZONE(obj, OBJ_ZONE(tree));
        OBJ_SET_GROOM(obj, OBJ_GROOM(tree));
        obj_sw(obj->raw + 4, obj_w(tree->raw + 4));
        obj->raw[6] = (uint8_t)default_object_world_size[OBJ_NBR_EYEBALL].w;
        obj->raw[7] = (uint8_t)default_object_world_size[OBJ_NBR_EYEBALL].h;

        NASTY_LIVES(*obj) = 10;
        NASTY_DAMAGE(*obj) = 0;
        NASTY_SET_MAXSPD(*obj, 5);
        NASTY_SET_CURRSPD(*obj, 0);
        NASTY_SET_FACING(*obj, NASTY_FACING(*tree));
        {
            int16_t turn_speed = (int16_t)(((rand() >> 4) & 255) - 128);
            turn_speed = (int16_t)(turn_speed * 2);
            OBJ_SET_TD_W(obj, ENEMY_TURN_SPEED_OFF, turn_speed);

            int16_t yv = (int16_t)(((rand() >> 4) & 7) - 3);
            yv = (int16_t)(yv - ((rand() >> 5) & 1));
            OBJ_SET_TD_W(obj, ENEMY_OBJ_YVEL_OFF, yv);
        }
        NASTY_SET_TIMER(*obj, 100);
        OBJ_SET_TD_W(obj, ENEMY_SEC_TIMER_OFF, 100);
        OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, 100);
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, 100);
        OBJ_SET_DEADH(obj, 0);
        OBJ_SET_DEADL(obj, 0);

        {
            int cid = (int)OBJ_CID(obj);
            if (cid >= 0 && cid < state->level.num_object_points) {
                uint8_t *pt = state->level.object_points + cid * 8;
                obj_sw(pt, tree_x);
                obj_sw(pt + 4, tree_z);
            }
        }
        return true;
    }

    return false;
}

static int16_t enemy_anim_vect_for_type(int8_t obj_type)
{
    switch (obj_type) {
    case OBJ_NBR_ALIEN:           return 0;
    case OBJ_NBR_ROBOT:           return 5;
    case OBJ_NBR_BIG_NASTY:       return 3;
    case OBJ_NBR_FLYING_NASTY:    return 4;
    case OBJ_NBR_EYEBALL:         return 15;
    case OBJ_NBR_MARINE:          return 10;
    case OBJ_NBR_WORM:            return 13;
    case OBJ_NBR_HUGE_RED_THING:
    case OBJ_NBR_SMALL_RED_THING: return 14;
    case OBJ_NBR_TREE:            return 15;
    case OBJ_NBR_TOUGH_MARINE:    return 16;
    case OBJ_NBR_FLAME_MARINE:    return 17;
    default:                      return -1;
    }
}

static int32_t enemy_move_y_for_context(const GameObject *obj,
                                        const EnemyParams *params,
                                        const GameState *state,
                                        int zone_slots)
{
    /* Default Amiga pattern in handlers:
     *   move.w 4(a0),d0
     *   sub.w #(thingheight>>8),d0
     *   asl.l #7,d0 -> newy
     */
    int32_t move_y = (((int32_t)obj_w(obj->raw + 4) -
                       (int32_t)(params->thing_height >> 8)) << 7);

    if (OBJ_ZONE(obj) >= 0 && state->level.zone_adds && state->level.data) {
        int src_zone = object_resolve_zone_index(&state->level, OBJ_ZONE(obj));
        if (src_zone >= 0 && src_zone < zone_slots) {
            int32_t zo = (int32_t)be32(state->level.zone_adds + (uint32_t)src_zone * 4u);
            const uint8_t *zd = state->level.data + zo;
            int use_upper = object_zone_use_upper(&state->level, src_zone, obj->obj.in_top);
            int32_t floor_h = be32(zd + (use_upper ? ZONE_OFF_UPPER_FLOOR : ZONE_OFF_FLOOR));

            /* Most ground enemies effectively use floor-thingheight for MoveObject.
             * Big Ugly is a documented outlier in BigUglyAlien.s:
             * newy = (objY<<7), while objY is maintained as floor>>7 - 70. */
            switch (obj->obj.number) {
            case OBJ_NBR_FLYING_NASTY:
            case OBJ_NBR_EYEBALL:
                /* Keep floating variants on their scripted objY-based path. */
                break;
            case OBJ_NBR_BIG_NASTY:
                move_y = floor_h - (70 * 128);
                break;
            default:
                move_y = floor_h - params->thing_height;
                break;
            }
        }
    }
    return move_y;
}

/* Amiga EyeBall.s / FlyingScalyBall.s vertical bob:
 * add objyvel to objY, then clamp between floor/roof bands and flip direction. */
static void enemy_update_flying_vertical(GameObject *obj, const GameState *state)
{
    if (!state || !state->level.zone_adds || !state->level.data) return;

    int src_zone = object_resolve_zone_index(&state->level, OBJ_ZONE(obj));
    int use_upper = 0;
    if (src_zone < 0) return;

    int32_t zo = (int32_t)be32(state->level.zone_adds + (uint32_t)src_zone * 4u);
    if (zo <= 0) return;
    const uint8_t *room = state->level.data + zo;

    int32_t floor_h = be32(room + ZONE_OFF_FLOOR);
    int32_t roof_h  = be32(room + ZONE_OFF_ROOF);
    use_upper = object_zone_use_upper(&state->level, src_zone, obj->obj.in_top);
    if (use_upper) {
        floor_h = be32(room + ZONE_OFF_UPPER_FLOOR);
        roof_h  = be32(room + ZONE_OFF_UPPER_ROOF);
    } else {
        obj->obj.in_top = 0;
    }

    int16_t yvel = OBJ_TD_W(obj, ENEMY_OBJ_YVEL_OFF);
    int16_t y = obj_w(obj->raw + 4);
    y = (int16_t)(y + yvel);

    {
        int32_t y_fp = ((int32_t)y) << 7;
        int32_t d2 = y_fp + (48 * 256);
        int32_t d3 = y_fp - (48 * 256);

        if (d2 >= floor_h) {
            d2 = floor_h;
            d3 = d2;
            yvel = (int16_t)-yvel;
            d3 -= (96 * 256);
        }

        if (d3 <= roof_h) {
            d3 = roof_h;
            yvel = (int16_t)-yvel;
        }

        d3 += (48 * 256);
        y = (int16_t)(d3 >> 7);
    }

    OBJ_SET_TD_W(obj, ENEMY_OBJ_YVEL_OFF, yvel);
    obj_sw(obj->raw + 4, y);
}

/* ab3d.ini all_keys: OR key bits from every key object slot (same as object_handle_key pickup). */
static void game_apply_all_keys_from_level(const GameState *state)
{
    if (!state->cfg_all_keys || !state->level.object_data)
        return;
    const uint8_t *obj = state->level.object_data;
    for (int i = 0; i < MAX_OBJECTS; i++) {
        if ((int8_t)obj[16] == OBJ_NBR_KEY)
            game_conditions = (int16_t)((uint16_t)game_conditions | (uint16_t)(uint8_t)obj[17]);
        obj += OBJECT_SIZE;
    }
}

/* -----------------------------------------------------------------------
 * objects_update - Main per-frame object processing
 *
 * Translated from Anims.s ObjMoveAnim.
 * ----------------------------------------------------------------------- */
void objects_update(GameState *state)
{
    const int zone_slots = level_zone_slot_count(&state->level);

    /* 1. Update player zones (from room pointer if available) */
    /* Zone is already maintained by player_full_control -> MoveObject */

    /* 2. Player shooting - called from game_loop */

    /* 3. Level mechanics */
    game_apply_all_keys_from_level(state);
    switch_routine(state);
    door_routine(state);

    /* Set stood_on_lift from current zone and Y (same frame: use zone floor from previous frame). */
    if (state->level.lift_data && state->level.zone_adds && state->level.data) {
        for (int p = 0; p < 2; p++) {
            PlayerState *plr = (p == 0) ? &state->plr1 : &state->plr2;
            plr->stood_on_lift = 0;
            int16_t zid = plr->zone;
            if (zid < 0 || zid >= zone_slots) continue;
            int32_t zone_off = (int32_t)be32(state->level.zone_adds + (uint32_t)zid * 4u);
            if (zone_off < 0) continue;
            const uint8_t *zd = state->level.data + zone_off;
            int32_t zone_floor = be32(zd + ZONE_OFF_FLOOR);
            int32_t floor_y = zone_floor - plr->s_height;
            int32_t tol = 512;
            if (plr->s_yoff >= floor_y - tol && plr->s_yoff <= floor_y + tol) {
                const uint8_t *lift = state->level.lift_data;
                while (1) {
                    int16_t lz = be16(lift);
                    if (lz < 0) break;
                    if (lz == zid) {
                        plr->stood_on_lift = 1;
                        break;
                    }
                    lift += LIFT_ENTRY_SIZE;
                }
            }
        }
    }

    lift_routine(state);

    /* Water animations */
    do_water_anims(state);

    /* 4. Iterate all objects */
    if (!state->level.object_data) {
        return;
    }

    /* Animation timer */
    anim_timer -= state->temp_frames;
    if (anim_timer <= 0) {
        anim_timer = 2;
        /* Swap RipTear/otherrip buffers (for rendering) */
    }

    /* Advance walk-cycle counter (Amiga: alanptr steps through alan[] table each game tick).
     * walk_cycle 0-31 wraps; walk_step = walk_cycle >> 3 gives 0-3 (8 ticks per step). */
    walk_cycle = (uint8_t)((walk_cycle + (uint8_t)state->temp_frames) & 31u);

    int obj_index = 0;
    while (1) {
        GameObject *obj = get_object(&state->level, obj_index);
        if (!obj) break;
        if (OBJ_CID(obj) < 0) break;
        if (OBJ_ZONE(obj) < 0) {
            obj_index++;
            continue;
        }

        /* Dispatch by object type (needed before Y refresh — Amiga gates on objNumber). */
        int8_t obj_type = obj->obj.number;
        int obj_zone_index = object_resolve_zone_index(&state->level, OBJ_ZONE(obj));
        if (obj_zone_index >= 0 &&
            obj->obj.in_top && !object_zone_use_upper(&state->level, obj_zone_index, 1))
            obj->obj.in_top = 0;

        /* Update rendering Y from live zone floor (lift_routine / doors write ToZoneFloor each tick).
         * ObjectDataHandler (Anims.s): objNumber < 0 skips ItsA* — we still skip for decorative 3D
         * (obj[6]==OBJ_3D_SPRITE) so level-authored obj[4] is preserved (e.g. exit sign).
         * Gas pipes: Amiga ItsAGasPipe never writes objY (4(a0)); height/orientation come from the
         * level for floor- and ceiling-mounted variants — do not derive Y from zone floor here.
         * Billboard corpses (OBJ_NBR_DEAD, not 3D) must refresh like pickups or they stay fixed
         * while a moving lift changes the floor under them. */
        {
            int corpse_on_floor = (obj_type == OBJ_NBR_DEAD &&
                                   (uint8_t)obj->raw[6] != (uint8_t)OBJ_3D_SPRITE &&
                                   dead_object_is_runtime_corpse(obj));
            int flying_hover = (obj_type == OBJ_NBR_FLYING_NASTY ||
                                obj_type == OBJ_NBR_EYEBALL);
            /* Players: USEPLR* already wrote objY from live physics; floor-based Y is for
             * enemies/pickups. Overwriting PLR1/PLR2 here leaves feet-level Y and breaks
             * bullet vs player height tests (ItsABullet vs ColBox half_height). */
            if ((obj_type >= 0 || corpse_on_floor) && !flying_hover &&
                obj_type != OBJ_NBR_PLR1 && obj_type != OBJ_NBR_PLR2 &&
                obj_type != OBJ_NBR_GAS_PIPE) {
                if (obj_zone_index >= 0 && state->level.zone_adds && state->level.data) {
                    int32_t zo = be32(state->level.zone_adds + (size_t)obj_zone_index * 4u);
                    if (zo > 0) {
                        const uint8_t *zd = state->level.data + zo;
                        int32_t floor_h = be32(zd + 2);  /* ToZoneFloor */
                        if (object_zone_use_upper(&state->level, obj_zone_index, obj->obj.in_top))
                            floor_h = be32(zd + 10);

                        int world_h = object_floor_render_offset_units(obj, obj_type);

                        /* Amiga ItsA* handlers refresh ground object Y directly:
                         *   move.l ToZoneFloor/ToUpperFloor,d0
                         *   asr.l #7,d0
                         *   sub.w #nasheight,d0
                         *   move.w d0,4(a0)
                         * Flying enemies keep their scripted objyvel bob and are
                         * excluded above. */
                        obj_sw(obj->raw + 4, (int16_t)((floor_h >> 7) - world_h));
                    }
                }
            }
        }

        int param_idx;
        param_idx = obj_type_to_enemy_index(obj_type);
        if (param_idx >= 0 && param_idx < num_enemy_types) {
            if (enemy_tick_burning(obj, state, obj_index, &enemy_params[param_idx])) {
                obj_index++;
                continue;
            }
        } else {
            enemy_clear_burning(state, obj_index);
        }

        /* Match Amiga wake behavior: dormant enemies (worry==0) do not run AI. */
        if (object_type_uses_worry_gate(obj_type) && obj->obj.worry == 0) {
            obj_index++;
            continue;
        }

        switch (obj_type) {
        case OBJ_NBR_ALIEN:
            object_handle_alien(obj, state);
            break;
        case OBJ_NBR_MEDIKIT:
            object_handle_medikit(obj, state);
            break;
        case OBJ_NBR_BULLET:
            object_handle_bullet(obj, state);
            break;
        case OBJ_NBR_BIG_GUN:
            object_handle_big_gun(obj, state);
            break;
        case OBJ_NBR_KEY:
            object_handle_key(obj, state);
            break;
        case OBJ_NBR_PLR1:
        case OBJ_NBR_PLR2:
            break;
        case OBJ_NBR_ROBOT:
            object_handle_robot(obj, state);
            break;
        case OBJ_NBR_BIG_NASTY:
            object_handle_big_nasty(obj, state);
            break;
        case OBJ_NBR_FLYING_NASTY:
        case OBJ_NBR_EYEBALL:
            object_handle_flying_nasty(obj, state);
            break;
        case OBJ_NBR_AMMO:
            object_handle_ammo(obj, state);
            break;
        case OBJ_NBR_BARREL:
            object_handle_barrel(obj, state);
            break;
        case OBJ_NBR_MARINE:
        case OBJ_NBR_TOUGH_MARINE:
        case OBJ_NBR_FLAME_MARINE:
            object_handle_marine(obj, state);
            break;
        case OBJ_NBR_WORM:
            object_handle_worm(obj, state);
            break;
        case OBJ_NBR_HUGE_RED_THING:
        case OBJ_NBR_SMALL_RED_THING:
            object_handle_huge_red(obj, state);
            break;
        case OBJ_NBR_TREE:
            object_handle_tree(obj, state);
            break;
        case OBJ_NBR_GAS_PIPE:
            object_handle_gas_pipe(obj, state);
            break;
        case OBJ_NBR_DEAD:
            enemy_update_corpse_animation(obj, state->temp_frames);
            break;
        default:
            break;
        }

        /* Refresh display-facing for the current camera while preserving the
         * walk/attack sub-frame in the low 2 bits (Amiga: frame=angle*4+step). */
        if (NASTY_LIVES(*obj) > 0) {
            switch (obj_type) {
            case OBJ_NBR_ALIEN: case OBJ_NBR_ROBOT: case OBJ_NBR_BIG_NASTY:
            case OBJ_NBR_FLYING_NASTY: case OBJ_NBR_EYEBALL:
            case OBJ_NBR_MARINE: case OBJ_NBR_TOUGH_MARINE: case OBJ_NBR_FLAME_MARINE:
            case OBJ_NBR_WORM: case OBJ_NBR_HUGE_RED_THING: case OBJ_NBR_SMALL_RED_THING:
            case OBJ_NBR_TREE:
                {
                    if (obj_type == OBJ_NBR_ROBOT &&
                        (uint8_t)obj->raw[6] == (uint8_t)OBJ_3D_SPRITE) {
                        break; /* keep Robot.s ROBFRAME frame in raw+10 */
                    }
                    const PlayerState *view_plr = (state->mode == MODE_SLAVE)
                        ? &state->plr2 : &state->plr1;
                    int16_t view_x = (int16_t)(view_plr->xoff >> 16);
                    int16_t view_z = (int16_t)(view_plr->zoff >> 16);
                    enemy_update_display_facing_frame(obj, state, view_x, view_z);
                }
                break;
            default:
                break;
            }
        }

        obj_index++;
    }

    /* Process nasty_shot_data bullets and gibs (not in object_data list) */
    if (state->level.nasty_shot_data) {
        uint8_t *shots = state->level.nasty_shot_data;
        for (int j = 0; j < NASTY_SHOT_SLOT_COUNT; j++) {
            GameObject *bullet = (GameObject *)(shots + j * OBJECT_SIZE);
            if (OBJ_ZONE(bullet) < 0) continue;
            if (bullet->obj.number != OBJ_NBR_BULLET) continue;
            object_handle_bullet(bullet, state);
        }
    }
    if (state->level.player_shot_data) {
        uint8_t *shots = state->level.player_shot_data;
        for (int j = 0; j < PLAYER_SHOT_SLOT_COUNT; j++) {
            GameObject *bullet = (GameObject *)(shots + j * OBJECT_SIZE);
            if (OBJ_ZONE(bullet) < 0) continue;
            if (bullet->obj.number != OBJ_NBR_BULLET) continue;
            object_handle_bullet(bullet, state);
        }
    }
}

/* -----------------------------------------------------------------------
 * Update sprite rotation frames for visible enemies (call every display frame).
 * ----------------------------------------------------------------------- */
void objects_update_sprite_frames(GameState *state)
{
    if (!state->level.object_data || !state->level.zone_adds) return;

    uint8_t vis_zones[256];
    memset(vis_zones, 0, sizeof(vis_zones));
    if (state->zone_order_count > 0) {
        for (int i = 0; i < state->zone_order_count && i < 256; i++) {
            int16_t z = state->zone_order_zones[i];
            if (z >= 0 && z < 256) vis_zones[z] = 1;
        }
    } else {
        for (int z = 0; z < 256; z++) vis_zones[z] = 1;
    }

    const PlayerState *view_plr = (state->mode == MODE_SLAVE)
        ? &state->plr2 : &state->plr1;
    int16_t view_x = (int16_t)(view_plr->xoff >> 16);
    int16_t view_z = (int16_t)(view_plr->zoff >> 16);

    int obj_index = 0;
    while (1) {
        GameObject *obj = get_object(&state->level, obj_index);
        if (!obj) break;
        if (OBJ_CID(obj) < 0) break;
        int16_t obj_zone = OBJ_ZONE(obj);
        if (obj_zone < 0 || obj_zone >= 256 || !vis_zones[obj_zone]) {
            obj_index++;
            continue;
        }
        if (NASTY_LIVES(*obj) <= 0) {
            obj_index++;
            continue;
        }

        int8_t obj_type = obj->obj.number;
        switch (obj_type) {
        case OBJ_NBR_ALIEN: case OBJ_NBR_ROBOT: case OBJ_NBR_BIG_NASTY:
        case OBJ_NBR_FLYING_NASTY: case OBJ_NBR_EYEBALL:
        case OBJ_NBR_MARINE: case OBJ_NBR_TOUGH_MARINE: case OBJ_NBR_FLAME_MARINE:
        case OBJ_NBR_WORM: case OBJ_NBR_HUGE_RED_THING: case OBJ_NBR_SMALL_RED_THING:
        case OBJ_NBR_TREE:
            {
                if (obj_type == OBJ_NBR_ROBOT &&
                    (uint8_t)obj->raw[6] == (uint8_t)OBJ_3D_SPRITE) {
                    break; /* keep Robot.s ROBFRAME frame in raw+10 */
                }
                enemy_update_display_facing_frame(obj, state, view_x, view_z);
            }
            break;
        default:
            break;
        }
        obj_index++;
    }
}

/* -----------------------------------------------------------------------
 * Enemy handlers (per-class state loops)
 * ----------------------------------------------------------------------- */

static void enemy_handle_big_red_variant(GameObject *obj, GameState *state, bool big_claws)
{
    if (!state->nasty) return;
    enemy_decay_worry_latched(obj);

    /* Amiga handlers force world size every tick:
     * BigRedThing.s -> #$fefe, BigClaws.s -> #$8080. */
    if (big_claws) {
        obj->raw[6] = 0x80;
        obj->raw[7] = 0x80;
    } else {
        obj->raw[6] = 0xFE;
        obj->raw[7] = 0xFE;
    }

    int param_idx = big_claws ? 8 : 2;
    const EnemyParams *params = &enemy_params[param_idx];
    if (enemy_check_damage(obj, params, state)) return;
    if (NASTY_LIVES(*obj) <= 0) return;

    enemy_update_can_see(obj, state);
    int can_see = obj->obj.can_see & 0x03;
    int16_t third_timer = OBJ_TD_W(obj, ENEMY_THIRD_TIMER_OFF);
    bool attacking = false;
    int target_player = 0;
    bool burning = enemy_is_burning_object(state, obj);

    if (!burning && can_see && third_timer <= 0) {
        target_player = marine_pick_target_player(obj, state);
        attacking = (target_player != 0);
    }

    if (attacking) {
        (void)marine_track_target(obj, params, state, target_player, false);

        int16_t fourth_timer = OBJ_TD_W(obj, ENEMY_FOURTH_TIMER_OFF);
        fourth_timer -= state->temp_frames;
        if (fourth_timer <= 0) {
            OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, 50);
        }

        if (fourth_timer < 20) {
            fourth_timer = 30;
            OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, (int16_t)(100 + (rand() & 0x7F)));
            object_play_noise(obj, state, 9, 100);
            if (big_claws) {
                enemy_fire_at_player(obj, state, target_player, 2, 10, 64, 6);
            } else {
                enemy_fire_at_player(obj, state, target_player, 2, 10, 32, 4);
            }
        }
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, fourth_timer);
    } else if (burning) {
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, 70);
        enemy_burn_wander(obj, params, state);
    } else {
        (void)enemy_tick_third_timer(obj, state, can_see, 20, 63);
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, 70);
        enemy_wander_with_timer(obj, params, state, 150, 0);
    }

    enemy_tick_sec_timer_vocal(obj, state, params, attacking);

    {
        int16_t vn = enemy_anim_vect_for_type(obj->obj.number);
        if (vn >= 0) {
            int walk_step = attacking ? 0 : ((walk_cycle >> 3) & 3);
            enemy_update_anim_with_step(obj, state, vn, walk_step);
        }
    }
}

void object_handle_alien(GameObject *obj, GameState *state)
{
    if (!state->nasty) return;
    enemy_decay_worry_latched(obj);

    const EnemyParams *params = &enemy_params[0];
    if (enemy_check_damage(obj, params, state)) return;
    if (NASTY_LIVES(*obj) <= 0) return;

    enemy_update_can_see(obj, state);
    int can_see = obj->obj.can_see & 0x03;
    int16_t third_timer = OBJ_TD_W(obj, ENEMY_THIRD_TIMER_OFF);
    bool attacking = false;
    int target_player = 0;
    bool burning = enemy_is_burning_object(state, obj);

    if (!burning && can_see && third_timer <= 0) {
        target_player = marine_pick_target_player(obj, state);
        attacking = (target_player != 0);
    }

    if (attacking) {
        int32_t dist = marine_track_target(obj, params, state, target_player, true);
        int16_t fourth_timer = OBJ_TD_W(obj, ENEMY_FOURTH_TIMER_OFF);

        if (dist <= params->melee_range) {
            fourth_timer -= state->temp_frames;
            if (fourth_timer <= 0) {
                player_add_damage(state, target_player, params->melee_damage);
                fourth_timer = 20;
            }
        }
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, fourth_timer);
    } else if (burning) {
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, 25);
        enemy_burn_wander(obj, params, state);
    } else {
        (void)enemy_tick_third_timer(obj, state, can_see, 20, 63);
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, 25);
        enemy_wander_with_timer(obj, params, state, 50, 0);
    }

    enemy_tick_sec_timer_vocal(obj, state, params, attacking);

    enemy_update_anim(obj, state, 0);
}

void object_handle_robot(GameObject *obj, GameState *state)
{
    if (!state->nasty) return;
    enemy_decay_worry_full_byte(obj);

    const EnemyParams *params = &enemy_params[1];
    if (NASTY_LIVES(*obj) <= 0) return;

    /* Robot.s parity:
     *   entry: Facing -= 2048 ; Facing &= 8190
     *   exit:  Facing += 2048 ; Facing &= 8190
     * The robot AI/movement code runs in this internal facing space. */
    {
        int16_t facing = NASTY_FACING(*obj);
        facing = (int16_t)((facing - ANGLE_90) & ANGLE_EVEN_MASK);
        NASTY_SET_FACING(*obj, facing);
    }

    /* Robot.s writes maxspd=10 every tick (both prowl and attack paths). */
    NASTY_SET_MAXSPD(*obj, 10);

    /* Robot.s ROBFRAME:
     *   ROBFRAME += TempFrames; if >=43 then 0; frame = ROBFRAME>>1 (0..21). */
    int16_t robot_frame;
    {
        int16_t d0 = (int16_t)(robot_frame_counter + state->temp_frames);
        if (d0 >= 43) d0 = 0;
        robot_frame_counter = d0;
        robot_frame = (int16_t)(d0 >> 1);
    }

    int can_see = obj->obj.can_see & 0x03;
    int16_t third_timer = OBJ_TD_W(obj, ENEMY_THIRD_TIMER_OFF);
    bool attacking = false;
    bool can_shootgun = false;
    bool fired_this_tick = false;
    int target_player = 0;
    bool burning = enemy_is_burning_object(state, obj);

    if (!burning && !(can_see && third_timer <= 0)) {
        /* Robot.s .waitandsee: ObjTimer expiry can resume pursuit even
         * during ThirdTimer recovery; a wall hit sets ObjTimer to -1. */
        if (can_see) {
            third_timer = (int16_t)(third_timer - state->temp_frames);
            if (third_timer < 0) third_timer = 0;
        } else {
            third_timer = (int16_t)(20 + ((rand() >> 4) & 63));
        }
        OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, third_timer);
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, 30);
        if (can_see && (int16_t)(NASTY_TIMER(*obj) - state->temp_frames) <= 0) {
            NASTY_SET_TIMER(*obj, (int16_t)(NASTY_TIMER(*obj) - state->temp_frames));
            attacking = true;
        }
    } else if (!burning) {
        attacking = true;
    }
    if (attacking) {
        target_player = marine_pick_target_player(obj, state);
        attacking = (target_player != 0);
    }

    if (attacking) {
        (void)robot_track_target(obj, params, state, target_player, &can_shootgun);
    } else if (burning) {
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, 30);
        enemy_burn_wander(obj, params, state);
    } else {
        robot_wander(obj, params, state);
    }

    /* Robot.s applies damage after movement. A pain hit skips firing this
     * tick; the death blast is 400 while attacking, 120 while prowling. */
    bool hurt_this_tick = ((int8_t)obj->raw[19] >> 4) != 0;
    if (enemy_check_damage_with_robot_blast(obj, params, state, attacking ? 400 : 120))
        return;

    if (attacking) {

        int16_t fourth_timer = OBJ_TD_W(obj, ENEMY_FOURTH_TIMER_OFF);
        fourth_timer -= state->temp_frames;

        if (fourth_timer < 20 && !hurt_this_tick) {
            /* Robot.s gates shooting with canshootgun (must be facing target enough). */
            if (can_shootgun) {
                fourth_timer = 50;
                {
                    /* Robot.s shot cadence (single/co-op branches differ slightly):
                     *   d0 = ThirdTimer - 1
                     *   P1 path: if d0 < -1 -> d0 = 150 + ((GetRand>>4)&127)
                     *   P2 path: if d0 < -2 -> d0 = 100 + (GetRand&127) */
                    int16_t third_after = (int16_t)(OBJ_TD_W(obj, ENEMY_THIRD_TIMER_OFF) - 1);
                    if (target_player == 2) {
                        if (third_after < -2) {
                            third_after = (int16_t)(100 + (rand() & 0x7F));
                        }
                    } else {
                        if (third_after < -1) {
                            third_after = (int16_t)(150 + ((rand() >> 4) & 0x7F));
                        }
                    }
                    OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, third_after);
                }
                object_play_noise(obj, state, 9, 100);
                enemy_fire_at_player(obj, state, target_player, 4, 10, 16, 3);
                fired_this_tick = true;
            }
        }
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, fourth_timer);
    }

    /* Original prowl latches sightings; attack refreshes both visibility
     * bits after movement, before converting the vector model's facing. */
    enemy_update_can_see(obj, state);
    if (!attacking) obj->obj.can_see |= (uint8_t)can_see;

    /* Robot.s updates objVectBright from zone brightness each tick:
     * d0 = zone bright (upper/lower); sub.w #5,d0; move.w d0,2(a0). */
    {
        int zone_slots = level_zone_slot_count(&state->level);
        int src_zone = level_connect_to_zone_index(&state->level, OBJ_ZONE(obj));
        if (src_zone < 0 && OBJ_ZONE(obj) >= 0 && OBJ_ZONE(obj) < zone_slots)
            src_zone = OBJ_ZONE(obj);
        if (src_zone >= 0 && src_zone < zone_slots) {
            int16_t zb = level_get_zone_brightness(&state->level,
                                                   (int16_t)src_zone,
                                                   obj->obj.in_top ? 1 : 0);
            obj_sw(obj->raw + 2, (int16_t)(zb - 5));
        }
    }

    {
        int16_t anim_vect = ((uint8_t)obj->raw[6] == (uint8_t)OBJ_3D_SPRITE) ? 0 : 5;
        wbe16(obj->raw + 8, anim_vect);
        wbe16(obj->raw + 10, robot_frame);
    }

    /* Robot.s sets objVectBright to -100 in the firing branch after normal
     * zone-bright update, producing a brief muzzle-flash brightening. */
    if (fired_this_tick) {
        obj_sw(obj->raw + 2, -100);
    }

    {
        int16_t facing = NASTY_FACING(*obj);
        facing = (int16_t)((facing + ANGLE_90) & ANGLE_EVEN_MASK);
        NASTY_SET_FACING(*obj, facing);
    }
}

void object_handle_huge_red(GameObject *obj, GameState *state)
{
    enemy_handle_big_red_variant(obj, state, obj->obj.number == OBJ_NBR_SMALL_RED_THING);
}

void object_handle_worm(GameObject *obj, GameState *state)
{
    if (!state->nasty) return;
    enemy_decay_worry_latched(obj);

    /* HalfWorm.s writes #90*256+100 to 6(a0) every tick.
     * Keeping this in sync prevents under-scaled/floating worm sprites when
     * level-authored object sizes are stale or generic (e.g. 64x64). */
    obj->raw[6] = 90;
    obj->raw[7] = 100;

    const EnemyParams *params = &enemy_params[3];
    if (enemy_check_damage(obj, params, state)) return;
    if (NASTY_LIVES(*obj) <= 0) return;

    enemy_update_can_see(obj, state);
    int can_see = obj->obj.can_see & 0x03;
    int16_t third_timer = OBJ_TD_W(obj, ENEMY_THIRD_TIMER_OFF);
    bool attacking = false;
    int target_player = 0;
    bool burning = enemy_is_burning_object(state, obj);

    if (!burning && can_see && third_timer <= 0) {
        target_player = marine_pick_target_player(obj, state);
        attacking = (target_player != 0);
    }

    if (attacking) {
        (void)marine_track_target(obj, params, state, target_player, false);

        int16_t fourth_timer = OBJ_TD_W(obj, ENEMY_FOURTH_TIMER_OFF);
        fourth_timer -= state->temp_frames;
        if (fourth_timer <= 0) {
            OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, 50);
        }

        if (fourth_timer < 20) {
            fourth_timer = 30;
            {
                /* HalfWorm.s cadence: decrement ThirdTimer per spit, then only
                 * apply long reset once it drops below -3. This yields the
                 * short spit run before cooldown seen on Amiga. */
                int16_t third_after = (int16_t)(OBJ_TD_W(obj, ENEMY_THIRD_TIMER_OFF) - 1);
                if (third_after < -3) {
                    third_after = (int16_t)(100 + ((rand() >> 4) & 0xFF));
                }
                OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, third_after);
            }
            object_play_noise(obj, state, 9, 100);
            enemy_fire_at_player(obj, state, target_player, 5, 10, 16, 3);
        }
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, fourth_timer);
    } else if (burning) {
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, 30);
        enemy_burn_wander(obj, params, state);
    } else {
        (void)enemy_tick_third_timer(obj, state, can_see, 20, 63);
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, 30);
        enemy_wander_with_timer(obj, params, state, 50, 0);
    }

    enemy_tick_sec_timer_vocal(obj, state, params, attacking);

    {
        int walk_step = attacking ? 0 : ((walk_cycle >> 3) & 3);
        enemy_update_anim_with_step(obj, state, 13, walk_step);
    }
}

static int marine_pick_target_player(GameObject *obj, GameState *state)
{
    int can_see = obj->obj.can_see & 0x03;
    if (can_see == 0x01) return 1;
    if (can_see == 0x02) return 2;
    if (can_see != 0x03) return 0;

    int16_t ox = 0, oz = 0;
    get_object_pos(&state->level, (int)OBJ_CID(obj), &ox, &oz);

    int32_t dx1 = (int32_t)state->plr1.p_xoff - (int32_t)ox;
    int32_t dz1 = (int32_t)state->plr1.p_zoff - (int32_t)oz;
    int32_t dx2 = (int32_t)state->plr2.p_xoff - (int32_t)ox;
    int32_t dz2 = (int32_t)state->plr2.p_zoff - (int32_t)oz;
    int32_t d1 = dx1 * dx1 + dz1 * dz1;
    int32_t d2 = dx2 * dx2 + dz2 * dz2;
    return (d1 <= d2) ? 1 : 2;
}

/* Robot.s uses a sine-table turn deadband and a 60-degree forward cone.
 * Runtime sine values have half the Amiga bigsine amplitude; SinRet/CosRet
 * retain HeadTowardsAng's 32768 scale, so both long comparisons halve too. */
static bool robot_turn_towards_direction(GameObject *obj, int32_t sin_ret,
                                         int32_t cos_ret, int16_t turn_speed,
                                         int16_t forward_speed)
{
    int16_t facing = NASTY_FACING(*obj);
    int64_t cross = (int64_t)sin_lookup(facing) * cos_ret -
                    (int64_t)cos_lookup(facing) * sin_ret;
    int64_t threshold = (int64_t)sin_lookup(120) * 32768;
    int64_t forward = (int64_t)sin_lookup(facing) * sin_ret +
                      (int64_t)cos_lookup(facing) * cos_ret;
    int16_t turn = 0;
    if (cross >= threshold) turn = (int16_t)-turn_speed;
    else if (cross <= -threshold) turn = turn_speed;
    bool aligned = forward > 0x10000000;
    NASTY_SET_MAXSPD(*obj, aligned ? forward_speed : 0);
    if (!aligned) {
        turn = (int16_t)(turn * 2);
        if (!turn) turn = (int16_t)(turn_speed * 2);
    }
    NASTY_SET_FACING(*obj, (int16_t)((facing + turn) & ANGLE_MASK));
    return aligned;
}

/* The Robot.s prowl and attack branches share one MoveObject call, their
 * 160-unit extent, 20*256 step limits and wallflags #$200. */
static void robot_move(GameObject *obj, const EnemyParams *params,
                        GameState *state, const PlayerState *target, int32_t dist)
{
    int16_t obj_x = 0, obj_z = 0;
    get_object_pos(&state->level, (int)OBJ_CID(obj), &obj_x, &obj_z);
    {
        int16_t speed = NASTY_MAXSPD(*obj);
        if (speed < 0) speed = 0;

        MoveContext ctx;
        move_context_init(&ctx);
        ctx.oldx = obj_x;
        ctx.oldz = obj_z;
        ctx.thing_height = params->thing_height;
        {
            int zone_slots = level_zone_slot_count(&state->level);
            int32_t move_y = enemy_move_y_for_context(obj, params, state, zone_slots);
            ctx.oldy = move_y;
            ctx.newy = move_y;
            if (OBJ_ZONE(obj) >= 0 && state->level.zone_adds && state->level.data) {
                int src_zone = level_connect_to_zone_index(&state->level, OBJ_ZONE(obj));
                if (src_zone < 0 && OBJ_ZONE(obj) < zone_slots)
                    src_zone = OBJ_ZONE(obj);
                if (src_zone >= 0 && src_zone < zone_slots) {
                    int32_t zo = (int32_t)be32(state->level.zone_adds + (uint32_t)src_zone * 4u);
                    ctx.objroom = (uint8_t *)(state->level.data + zo);
                }
            }
        }
        enemy_apply_step_limits(obj, params, &ctx);
        ctx.extlen = params->extlen;
        ctx.awayfromwall = params->awayfromwall;
        ctx.wall_flags = 0x0200; /* Robot.s uses wallflags #%1000000000 */
        ctx.collide_flags = 0xFFDE1;
        ctx.coll_id = OBJ_CID(obj);
        ctx.pos_shift = 0;
        ctx.stood_in_top = obj->obj.in_top;

        if (!enemy_try_zone_teleport(obj, state, &ctx)) {
            int32_t move_dist = (int32_t)speed * (int32_t)state->temp_frames;
            int32_t toward_dist = target ? dist - 300 : move_dist; /* Robot.s attack standoff range. */
            if (toward_dist < 0) toward_dist = 0;
            if (move_dist > toward_dist) move_dist = toward_dist;

            if (move_dist > 0) {
                if (target) {
                    enemy_motion_step_towards_point(obj, state, &ctx,
                                                    (int16_t)(target->xoff >> 16),
                                                    (int16_t)(target->zoff >> 16), move_dist);
                } else {
                    int16_t move_facing = (int16_t)((NASTY_FACING(*obj) + ANGLE_180) & ANGLE_MASK);
                    enemy_motion_step_in_facing(obj, state, &ctx, move_facing, move_dist);
                }
            } else {
                ctx.newx = ctx.oldx;
                ctx.newz = ctx.oldz;
            }

            move_object(&ctx, &state->level);
        }

        enemy_commit_move_context(obj, state, &ctx);
        if (!target && ctx.hitwall) NASTY_SET_TIMER(*obj, -1);
    }
}

static void robot_wander(GameObject *obj, const EnemyParams *params, GameState *state)
{
    int16_t timer = (int16_t)(NASTY_TIMER(*obj) - state->temp_frames);
    if (timer <= 0) {
        obj_sw(obj->raw + 28, (int16_t)(rand() & ANGLE_EVEN_MASK)); /* CurrCPt */
        timer = (int16_t)(100 + (rand() & 63));
    }
    NASTY_SET_TIMER(*obj, timer);
    int16_t desired = obj_w(obj->raw + 28);
    (void)robot_turn_towards_direction(obj, (int32_t)sin_lookup(desired) * 2,
                                      (int32_t)cos_lookup(desired) * 2, 120, 10);
    robot_move(obj, params, state, NULL, 0);
}

static int32_t robot_track_target(GameObject *obj, const EnemyParams *params,
                                  GameState *state, int player_num,
                                  bool *out_can_shootgun)
{
    PlayerState *plr = player_num == 1 ? &state->plr1 : &state->plr2;
    int16_t obj_x = 0, obj_z = 0;
    get_object_pos(&state->level, (int)OBJ_CID(obj), &obj_x, &obj_z);
    /* Robot.s MUSTPLR1/2 reads resolved PLR*_xoff/zoff, as FireAtPlayer
     * does, rather than the p_* simulation inputs from before collision. */
    int32_t dx = (int16_t)(plr->xoff >> 16) - obj_x;
    int32_t dz = (int16_t)(plr->zoff >> 16) - obj_z;
    int32_t dist = calc_dist_euclidean(dx, dz);
    robot_move(obj, params, state, plr, dist);
    bool aligned;
    if (dist > 0) {
        int32_t sin_ret = (int32_t)((int64_t)dx * 32768 / (dist + 1));
        int32_t cos_ret = (int32_t)((int64_t)dz * 32768 / (dist + 1));
        aligned = robot_turn_towards_direction(obj, sin_ret, cos_ret,
                                               player_num == 2 ? 120 : 240, 4);
    } else {
        aligned = true;
    }
    if (out_can_shootgun) *out_can_shootgun = aligned;
    return dist;
}

static int32_t enemy_track_target_with_turn(GameObject *obj, const EnemyParams *params,
                                            GameState *state, int player_num,
                                            bool apply_translation, int16_t turn_speed)
{
    PlayerState *plr = (player_num == 1) ? &state->plr1 : &state->plr2;
    bool flying_hover = (obj->obj.number == OBJ_NBR_FLYING_NASTY ||
                         obj->obj.number == OBJ_NBR_EYEBALL);

    int16_t obj_x = 0, obj_z = 0;
    get_object_pos(&state->level, (int)OBJ_CID(obj), &obj_x, &obj_z);

    int32_t target_x = (int32_t)plr->p_xoff;
    int32_t target_z = (int32_t)plr->p_zoff;
    int32_t dx = target_x - obj_x;
    int32_t dz = target_z - obj_z;
    int32_t dist = calc_dist_approx(dx, dz);

    /* Keep close-range pathing direct: proximity should not force retreat. */

    int16_t speed = NASTY_MAXSPD(*obj);
    if (speed == 0) speed = 6;

    uint32_t collide_mask = 0xFFDE1;
    /* Amiga attack handlers only run pre-move Collision for Normal Alien.
     * Other enemy classes go straight to MoveObject here, which avoids
     * enemy-vs-enemy deadlocks while tracking a target. */
    bool use_pre_collision = false;
    switch (obj->obj.number) {
    case OBJ_NBR_ALIEN:
        collide_mask = 0xFFDC1;
        use_pre_collision = true;
        break;
    case OBJ_NBR_WORM:
        collide_mask = 0x7FDE1;
        break;
    case OBJ_NBR_TREE:
        collide_mask = 0xDFDE1;
        break;
    case OBJ_NBR_HUGE_RED_THING:
        collide_mask = 0x0DE1;
        break;
    case OBJ_NBR_SMALL_RED_THING:
    case OBJ_NBR_FLAME_MARINE:
    case OBJ_NBR_TOUGH_MARINE:
    case OBJ_NBR_MARINE:
    case OBJ_NBR_FLYING_NASTY:
    case OBJ_NBR_EYEBALL:
        collide_mask = 0xFFDE1;
        break;
    case OBJ_NBR_ROBOT:
    case OBJ_NBR_BIG_NASTY:
        break;
    default:
        break;
    }

    MoveContext ctx;
    move_context_init(&ctx);
    ctx.oldx = obj_x;
    ctx.oldz = obj_z;
    ctx.thing_height = params->thing_height;
    int zone_slots = level_zone_slot_count(&state->level);
    {
        int32_t move_y = enemy_move_y_for_context(obj, params, state, zone_slots);
        ctx.oldy = move_y;
        ctx.newy = move_y;
    }
    enemy_apply_step_limits(obj, params, &ctx);
    ctx.extlen = params->extlen;
    ctx.awayfromwall = params->awayfromwall;
    ctx.collide_flags = collide_mask;
    ctx.coll_id = OBJ_CID(obj);
    ctx.pos_shift = 0;
    ctx.stood_in_top = obj->obj.in_top;

    if (OBJ_ZONE(obj) >= 0 && state->level.zone_adds && state->level.data) {
        int src_zone = level_connect_to_zone_index(&state->level, OBJ_ZONE(obj));
        if (src_zone < 0 && OBJ_ZONE(obj) < zone_slots)
            src_zone = OBJ_ZONE(obj);
        if (src_zone >= 0 && src_zone < zone_slots) {
            int32_t zo = (int32_t)be32(state->level.zone_adds + (uint32_t)src_zone * 4u);
            ctx.objroom = (uint8_t *)(state->level.data + zo);
        }
    }

    int16_t facing = NASTY_FACING(*obj);
    if (turn_speed <= 0) turn_speed = 120;
    if (obj->obj.number == OBJ_NBR_ROBOT) {
        /* head_towards_angle uses the shared reversed-facing convention.
         * Convert robot facing in/out so gameplay-facing remains Amiga-parity. */
        int16_t work_facing = (int16_t)((facing + ANGLE_180) & ANGLE_MASK);
        enemy_motion_turn_towards_target(&work_facing, target_x, target_z,
                                         ctx.oldx, ctx.oldz, turn_speed);
        if (apply_translation) {
            enemy_motion_step_in_facing(obj, state, &ctx, work_facing,
                                        (int32_t)speed * (int32_t)state->temp_frames);
        } else {
            ctx.newx = ctx.oldx;
            ctx.newz = ctx.oldz;
            enemy_motion_zero_slot(enemy_motion_slot_index(state, obj));
        }
        facing = (int16_t)((work_facing - ANGLE_180) & ANGLE_MASK);
    } else {
        enemy_motion_turn_towards_target(&facing, target_x, target_z,
                                         ctx.oldx, ctx.oldz, turn_speed);
        if (apply_translation) {
            enemy_motion_step_in_facing(obj, state, &ctx, facing,
                                        (int32_t)speed * (int32_t)state->temp_frames);
        } else {
            ctx.newx = ctx.oldx;
            ctx.newz = ctx.oldz;
            enemy_motion_zero_slot(enemy_motion_slot_index(state, obj));
        }
    }
    NASTY_SET_FACING(*obj, facing);

    if (!enemy_try_zone_teleport(obj, state, &ctx)) {
        if (use_pre_collision) {
            collision_check(&ctx, &state->level);
        }
        if (ctx.hitwall) {
            ctx.newx = ctx.oldx;
            ctx.newz = ctx.oldz;
        } else {
            /* Match original enemy chase movement (single MoveObject call). */
            move_object(&ctx, &state->level);
        }

        /* Robot.s does not run the extra anti-overlap guard; keeping it disabled
         * here avoids mech stalls at close range in parity-critical battles. */
        if (obj->obj.number != OBJ_NBR_ROBOT && !flying_hover) {
            int16_t contact_x = (int16_t)ctx.newx;
            int16_t contact_z = (int16_t)ctx.newz;
            enemy_prevent_deeper_player_overlap(obj, state, (int16_t)ctx.oldx, (int16_t)ctx.oldz,
                                                &contact_x, &contact_z);
            ctx.newx = contact_x;
            ctx.newz = contact_z;
        }

    }

    enemy_commit_move_context(obj, state, &ctx);

    return dist;
}

static int16_t enemy_exact_facing_to_point(int16_t current_facing,
                                           int32_t origin_x, int32_t origin_z,
                                           int32_t target_x, int32_t target_z)
{
    int32_t dx = target_x - origin_x;
    int32_t dz = target_z - origin_z;
    int16_t target_angle;

    if (dx == 0 && dz == 0)
        return current_facing;

    target_angle = math_angle_to_target(dx,dz);
    return target_angle;
}

static void enemy_motion_step_towards_point_range(const GameObject *obj,
                                                  const GameState *state,
                                                  MoveContext *ctx,
                                                  int32_t target_x,
                                                  int32_t target_z,
                                                  int32_t speed_units,
                                                  int32_t range_units)
{
    int32_t dx;
    int32_t dz;
    int32_t dist;
    int32_t move_dist;
    int slot;

    if (!ctx)
        return;

    dx = target_x - ctx->oldx;
    dz = target_z - ctx->oldz;
    dist = calc_dist_euclidean(dx, dz);
    slot = enemy_motion_slot_index(state, obj);

    if (range_units < 0)
        range_units = 0;
    if (dist <= range_units) {
        ctx->newx = ctx->oldx;
        ctx->newz = ctx->oldz;
        enemy_motion_zero_slot(slot);
        return;
    }

    if (speed_units < 0)
        speed_units = -speed_units;
    move_dist = dist - range_units;
    if (move_dist > speed_units)
        move_dist = speed_units;
    if (move_dist <= 0) {
        ctx->newx = ctx->oldx;
        ctx->newz = ctx->oldz;
        enemy_motion_zero_slot(slot);
        return;
    }

    enemy_motion_step_towards_point(obj, state, ctx, target_x, target_z, move_dist);
}

static int32_t mutant_marine_track_target(GameObject *obj,
                                          const EnemyParams *params,
                                          GameState *state,
                                          int player_num,
                                          bool apply_translation)
{
    PlayerState *plr = (player_num == 1) ? &state->plr1 : &state->plr2;
    int16_t obj_x = 0, obj_z = 0;
    int32_t target_x;
    int32_t target_z;
    int32_t dx;
    int32_t dz;
    int32_t dist;
    int16_t facing;
    MoveContext ctx;
    int zone_slots;

    get_object_pos(&state->level, (int)OBJ_CID(obj), &obj_x, &obj_z);
    target_x = (int32_t)plr->p_xoff;
    target_z = (int32_t)plr->p_zoff;
    dx = target_x - obj_x;
    dz = target_z - obj_z;
    dist = calc_dist_euclidean(dx, dz);

    move_context_init(&ctx);
    ctx.oldx = obj_x;
    ctx.oldz = obj_z;
    ctx.thing_height = params->thing_height;
    zone_slots = level_zone_slot_count(&state->level);
    {
        int32_t move_y = enemy_move_y_for_context(obj, params, state, zone_slots);
        ctx.oldy = move_y;
        ctx.newy = move_y;
    }
    enemy_apply_step_limits(obj, params, &ctx);
    ctx.extlen = params->extlen;
    ctx.awayfromwall = params->awayfromwall;
    ctx.wall_flags = 0x0200; /* MutantMarine.s HeadTowardsAng path sets wallflags #%1000000000. */
    ctx.collide_flags = 0xFFDE1;
    ctx.coll_id = OBJ_CID(obj);
    ctx.pos_shift = 0;
    ctx.stood_in_top = obj->obj.in_top;

    if (OBJ_ZONE(obj) >= 0 && state->level.zone_adds && state->level.data) {
        int src_zone = level_connect_to_zone_index(&state->level, OBJ_ZONE(obj));
        if (src_zone < 0 && OBJ_ZONE(obj) < zone_slots)
            src_zone = OBJ_ZONE(obj);
        if (src_zone >= 0 && src_zone < zone_slots) {
            int32_t zo = (int32_t)be32(state->level.zone_adds + (uint32_t)src_zone * 4u);
            ctx.objroom = (uint8_t *)(state->level.data + zo);
        }
    }

    facing = enemy_exact_facing_to_point(NASTY_FACING(*obj),
                                        ctx.oldx, ctx.oldz,
                                        target_x, target_z);
    NASTY_SET_FACING(*obj, facing);

    if (!enemy_try_zone_teleport(obj, state, &ctx)) {
        if (apply_translation) {
            int16_t speed = NASTY_MAXSPD(*obj);
            if (speed == 0)
                speed = 6;
            /* MutantMarine.s attack uses HeadTowardsAng with Range=80. */
            enemy_motion_step_towards_point_range(obj, state, &ctx,
                                                  target_x, target_z,
                                                  (int32_t)speed * (int32_t)state->temp_frames,
                                                  80);
        } else {
            ctx.newx = ctx.oldx;
            ctx.newz = ctx.oldz;
            enemy_motion_zero_slot(enemy_motion_slot_index(state, obj));
        }

        move_object(&ctx, &state->level);
    }

    enemy_commit_move_context(obj, state, &ctx);
    return dist;
}

static int32_t marine_track_target(GameObject *obj, const EnemyParams *params,
                                   GameState *state, int player_num,
                                   bool apply_translation)
{
    if (obj && obj->obj.number == OBJ_NBR_MARINE)
        return mutant_marine_track_target(obj, params, state, player_num,
                                          apply_translation);

    return enemy_track_target_with_turn(obj, params, state, player_num,
                                        apply_translation, 120);
}

static void marine_hitscan_burst(GameObject *obj, GameState *state,
                                 int player_num, int pellets, int damage)
{
    int16_t obj_x = 0, obj_z = 0;
    if (enemy_is_burning_object(state, obj))
        return;

    get_object_pos(&state->level, (int)OBJ_CID(obj), &obj_x, &obj_z);

    PlayerState *plr = (player_num == 1) ? &state->plr1 : &state->plr2;
    int32_t dx = (int32_t)plr->p_xoff - (int32_t)obj_x;
    int32_t dz = (int32_t)plr->p_zoff - (int32_t)obj_z;
    int32_t dist_sq = dx * dx + dz * dz;
    int32_t hit_threshold = dist_sq >> 6; /* Amiga compares against rand<<2 */

    for (int i = 0; i < pellets; i++) {
        int32_t r = (int32_t)(rand() & 0x7FFF) << 2;
        if (r > hit_threshold) {
            player_add_damage(state, player_num, damage);
        }
    }
}

void object_handle_marine(GameObject *obj, GameState *state)
{
    if (!state->nasty) return;
    enemy_decay_worry_latched(obj);

    int8_t type = obj->obj.number;

    int param_idx;
    if (type == OBJ_NBR_FLAME_MARINE)     param_idx = 4;
    else if (type == OBJ_NBR_TOUGH_MARINE) param_idx = 5;
    else                                   param_idx = 6;

    const EnemyParams *params = &enemy_params[param_idx];
    if (enemy_check_damage(obj, params, state)) return;

    int8_t lives = NASTY_LIVES(*obj);
    if (lives <= 0) return;

    enemy_update_can_see(obj, state);

    int can_see = obj->obj.can_see & 0x03;
    int16_t third_timer = OBJ_TD_W(obj, ENEMY_THIRD_TIMER_OFF);
    int16_t fourth_reset = (type == OBJ_NBR_FLAME_MARINE) ? 30 : 25;
    bool attacking = false;
    int target_player = 0;
    bool burning = enemy_is_burning_object(state, obj);

    if (!burning && can_see && third_timer <= 0) {
        target_player = marine_pick_target_player(obj, state);
        attacking = (target_player != 0);
    }

    if (attacking) {
        bool apply_translation = (type == OBJ_NBR_MARINE);
        (void)marine_track_target(obj, params, state, target_player, apply_translation);

        int16_t fourth_timer = OBJ_TD_W(obj, ENEMY_FOURTH_TIMER_OFF);
        fourth_timer -= state->temp_frames;
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, fourth_timer);
        if (fourth_timer <= 0) {
            OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, 50);
        }

        if ((type == OBJ_NBR_MARINE && fourth_timer <= 20) ||
            (type != OBJ_NBR_MARINE && fourth_timer < 20)) {
            if (type == OBJ_NBR_MARINE) {
                OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, 50 + (int16_t)(rand() & 0xFF));
                /* MutantMarine.s hitscan burst uses Noisevol=200. Projectile
                 * attackers use AlienControl.s FireAtPlayer's Noisevol=100. */
                if (params->attack_sound >= 0) object_play_noise(obj, state, params->attack_sound, 200);
                if (state->cfg_marine_hitscan_projectiles) {
                    /* Optional non-parity path: use SHOTTYPE 0, the orange plasma
                     * projectile fired by EyeBall.s / FlyingScalyBall.s. */
                    enemy_fire_at_player(obj, state, target_player,
                                         params->shot_type, params->shot_power,
                                         params->shot_speed, params->shot_shift);
                } else {
                    marine_hitscan_burst(obj, state, target_player, 1, 4);
                }
            } else if (type == OBJ_NBR_TOUGH_MARINE) {
                OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, 50 + (int16_t)(rand() & 0x1F));
                if (params->attack_sound >= 0) object_play_noise(obj, state, params->attack_sound, 100);
                enemy_fire_at_player(obj, state, target_player, 6, 7, 32, 4);
            } else {
                /* FlameMarine.s FlameMarineAttack (player 1): shotgun despite
                 * the legacy name. Use this attack for either target; the
                 * source's player-2 branch contains a conflicting flamer. */
                OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, 200 + (int16_t)(rand() & 0xFF));
                if (params->attack_sound >= 0) object_play_noise(obj, state, params->attack_sound, 200);
                marine_hitscan_burst(obj, state, target_player, 5, 2);
            }
            OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, fourth_timer);
        }
    } else if (burning) {
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, fourth_reset);
        enemy_burn_wander(obj, params, state);
    } else {
        (void)enemy_tick_third_timer(obj, state, can_see, 20, 63);
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, fourth_reset);
        enemy_wander_with_timer(obj, params, state, 50, 0);
    }

    enemy_tick_sec_timer_vocal(obj, state, params, attacking);

    {
        int16_t vn = (type == OBJ_NBR_TOUGH_MARINE) ? 16 :
                     (type == OBJ_NBR_FLAME_MARINE) ? 17 : 10;
        int walk_step = attacking ? 0 : ((walk_cycle >> 3) & 3);
        enemy_update_anim_with_step(obj, state, vn, walk_step);
    }
}

void object_handle_big_nasty(GameObject *obj, GameState *state)
{
    if (!state->nasty) return;

    const EnemyParams *params = &enemy_params[7];
    if (enemy_check_damage(obj, params, state)) return;
    if (NASTY_LIVES(*obj) <= 0) return;

    enemy_update_can_see(obj, state);
    int can_see = obj->obj.can_see & 0x03;
    bool attacking = false;
    int target_player = 0;
    bool burning = enemy_is_burning_object(state, obj);

    if (!burning && can_see && NASTY_TIMER(*obj) <= 0 && (rand() & 0xFF) <= 250) {
        target_player = marine_pick_target_player(obj, state);
        attacking = (target_player != 0);
    }

    if (attacking) {
        int32_t dist = marine_track_target(obj, params, state, target_player, true);
        if (dist <= 80) {
            PlayerState *plr = (target_player == 1) ? &state->plr1 : &state->plr2;
            plr->energy -= (int16_t)state->temp_frames;
            object_play_noise(obj, state, 2, 50); /* BigUglyAlien.s GotThere */
        }

        /* BigUglyAlien.s: baddiegun (#9) at Noisevol 200; SecTimer = 50+(rand&7) after shot */
        int16_t sec_timer = OBJ_TD_W(obj, ENEMY_SEC_TIMER_OFF);
        sec_timer = (int16_t)(sec_timer - state->temp_frames);
        if (sec_timer < 0) {
            sec_timer = (int16_t)(50 + (rand() & 7));
            object_play_noise(obj, state, 9, 200);
            enemy_fire_at_player(obj, state, target_player, 1, 10, 16, 4);
        }
        OBJ_SET_TD_W(obj, ENEMY_SEC_TIMER_OFF, sec_timer);
    } else if (burning) {
        enemy_burn_wander(obj, params, state);
    } else {
        enemy_wander_with_timer(obj, params, state, 20, 15);
    }

    enemy_update_anim(obj, state, 3);
}

void object_handle_big_claws(GameObject *obj, GameState *state)
{
    enemy_handle_big_red_variant(obj, state, true);
}

/* -----------------------------------------------------------------------
 * Flying Nasty / Eyeball
 *
 * Translated from FlyingScalyBall.s ItsAFlyingNasty.
 *
 * Unique behavior: continuous rotation, vertical bobbing.
 * ----------------------------------------------------------------------- */
void object_handle_flying_nasty(GameObject *obj, GameState *state)
{
    if (!state->nasty) return;
    enemy_decay_worry_latched(obj);

    /* Amiga scripts force per-type world size every tick. */
    if (obj->obj.number == OBJ_NBR_EYEBALL) {
        obj->raw[6] = 0x10;
        obj->raw[7] = 0x20;
    } else {
        obj->raw[6] = 0x60;
        obj->raw[7] = 0x60;
    }

    const EnemyParams *params = &enemy_params[9];

    if (enemy_check_damage(obj, params, state)) return;

    int8_t lives = NASTY_LIVES(*obj);
    if (lives <= 0) {
        if (obj->obj.number == OBJ_NBR_FLYING_NASTY) {
            enemy_update_flying_soft_dead(obj, params, state);
        } else if (obj->obj.number == OBJ_NBR_EYEBALL) {
            /* EyeBall.s kill path removes object (GraphicRoom=-1 equivalent). */
            OBJ_SET_ZONE(obj, -1);
        }
        return;
    }

    enemy_update_can_see(obj, state);
    int can_see = obj->obj.can_see & 0x03;
    int16_t third_timer = OBJ_TD_W(obj, ENEMY_THIRD_TIMER_OFF);
    bool attacking = false;
    bool fired_this_tick = false;
    int target_player = 0;
    bool burning = enemy_is_burning_object(state, obj);

    if (!burning && can_see && third_timer <= 0) {
        target_player = marine_pick_target_player(obj, state);
        attacking = (target_player != 0);
    }

    if (attacking) {
        (void)marine_track_target(obj, params, state, target_player, false);

        int16_t fourth_timer = OBJ_TD_W(obj, ENEMY_FOURTH_TIMER_OFF);
        fourth_timer -= state->temp_frames;
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, fourth_timer);
        if (fourth_timer <= 0) {
            OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, 50);
        }

        if (fourth_timer < 20) {
            OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, 50);
            object_play_noise(obj, state, 20, 100);
            enemy_fire_at_player(obj, state, target_player, 0, 5, 16, 3);
            fired_this_tick = true;
        }
    } else if (burning) {
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, 30);
        enemy_burn_wander(obj, params, state);
    } else {
        /* Continuous rotation while prowling */
        int16_t facing = NASTY_FACING(*obj);
        int16_t turn_speed = OBJ_TD_W(obj, ENEMY_TURN_SPEED_OFF);
        facing = (facing + turn_speed * state->temp_frames) & ANGLE_MASK;
        NASTY_SET_FACING(*obj, facing);

        (void)enemy_tick_third_timer(obj, state, can_see, 10, 31);
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, 30);

        enemy_wander_with_timer(obj, params, state, 50, 0);
    }

    enemy_update_flying_vertical(obj, state);

    enemy_tick_sec_timer_vocal(obj, state, params, attacking);

    {
        int walk_step = (attacking && obj->obj.number != OBJ_NBR_FLYING_NASTY)
            ? 0 : ((walk_cycle >> 3) & 3);

        if (obj->obj.number == OBJ_NBR_EYEBALL) {
            /* EyeBall.s does not use directional 0..15 rotations.
             * It renders from Tree sheet (vect 15) using frames 18..21
             * while prowling, and frame 18 while attacking/firing. */
            enemy_apply_sprite_source_dims(obj);
            wbe16(obj->raw + 8, 15);
            wbe16(obj->raw + 10, (int16_t)(18 + walk_step));
        } else {
            enemy_update_anim_with_step(obj, state, 4, walk_step);
        }
    }

    if (obj->obj.number == OBJ_NBR_FLYING_NASTY && attacking) {
        int16_t plr_x, plr_z;
        if (state->plr1.zone >= 0) {
            plr_x = (int16_t)state->plr1.p_xoff;
            plr_z = (int16_t)state->plr1.p_zoff;
        } else {
            plr_x = (int16_t)state->plr2.p_xoff;
            plr_z = (int16_t)state->plr2.p_zoff;
        }

        int angle = enemy_viewpoint(obj, plr_x, plr_z, &state->level);
        if (fired_this_tick) {
            wbe16(obj->raw + 10, 17);  /* FlyingScalyBall.s fire frame */
        } else if (angle == 0) {
            wbe16(obj->raw + 10, 16);  /* Front-facing attack frame */
        }
    }
}

/* -----------------------------------------------------------------------
 * Tree enemy
 *
 * Translated from Tree.s ItsATree.
 * ----------------------------------------------------------------------- */
void object_handle_tree(GameObject *obj, GameState *state)
{
    if (!state->nasty) return;
    enemy_decay_worry_latched(obj);

    /* Tree.s: move.w #128*256+128,6(a0) every tick. */
    obj->raw[6] = 0x80;
    obj->raw[7] = 0x80;

    const EnemyParams *params = &enemy_params[10];
    if (enemy_check_damage(obj, params, state)) return;
    if (NASTY_LIVES(*obj) <= 0) return;

    enemy_update_can_see(obj, state);
    int can_see = obj->obj.can_see & 0x03;
    int16_t third_timer = OBJ_TD_W(obj, ENEMY_THIRD_TIMER_OFF);
    bool attacking = false;
    bool fired_this_tick = false;
    int target_player = 0;
    bool burning = enemy_is_burning_object(state, obj);

    if (!burning && can_see && third_timer <= 0) {
        target_player = marine_pick_target_player(obj, state);
        attacking = (target_player != 0);
    }

    if (attacking) {
        (void)marine_track_target(obj, params, state, target_player, false);

        int16_t fourth_timer = OBJ_TD_W(obj, ENEMY_FOURTH_TIMER_OFF);
        fourth_timer -= state->temp_frames;
        if (fourth_timer <= 0) {
            OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, 50);
        }

        if (fourth_timer < 20) {
            fourth_timer = 30;
            {
                int16_t third_base = (target_player == 2) ? 100 : 300;
                OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, (int16_t)(third_base + (rand() & 0x7F)));
            }
            object_play_noise(obj, state, 16, 100);
            (void)enemy_spawn_tree_eyeball(obj, state);
            fired_this_tick = true;
        }
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, fourth_timer);
    } else if (burning) {
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, 30);
        enemy_burn_wander(obj, params, state);
    } else {
        (void)enemy_tick_third_timer(obj, state, can_see, 20, 63);
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, 30);
        enemy_wander_with_timer(obj, params, state, 50, 0);
    }

    enemy_tick_sec_timer_vocal(obj, state, params, attacking);

    enemy_update_anim_with_step(obj, state, 15, attacking ? 0 : ((walk_cycle >> 3) & 3));

    if (attacking) {
        int16_t plr_x = (target_player == 2) ? (int16_t)state->plr2.p_xoff : (int16_t)state->plr1.p_xoff;
        int16_t plr_z = (target_player == 2) ? (int16_t)state->plr2.p_zoff : (int16_t)state->plr1.p_zoff;
        int angle = enemy_viewpoint(obj, plr_x, plr_z, &state->level);
        if (fired_this_tick) {
            /* Tree.s fire frame while spawning EyeBall. */
            wbe16(obj->raw + 10, 17);
        } else if (angle == 0) {
            /* Tree.s special front-facing attack frame. */
            wbe16(obj->raw + 10, 16);
        } else {
            wbe16(obj->raw + 10, (int16_t)(angle << 2));
        }
    }
}

/* -----------------------------------------------------------------------
 * Gas pipe flame emitter
 *
 * Translated from Anims.s ItsAGasPipe (line ~1230-1325).
 * Periodically spawns flame projectiles in its facing direction.
 * ----------------------------------------------------------------------- */
void object_handle_gas_pipe(GameObject *obj, GameState *state)
{
    enum {
        /* Defs.i: SecTimer=40 (td+22), ThirdTimer=52 (td+34), FourthTimer=54 (td+36). */
        GAS_PIPE_SEC_TIMER_OFF = 22,
        /* Anims.s: ItsAGasPipe writes #10 to FourthTimer before and during bursts. */
        GAS_PIPE_BURST_GAP_TICKS = 10
    };

    obj->obj.worry = 0;
    /* Static hazard emitter: do not treat as a living enemy target. */
    NASTY_LIVES(*obj) = 0;

    int16_t tf = state->temp_frames;
    if (tf < 1) tf = 1;

    /* ThirdTimer = delay before starting a burst. */
    int16_t third = OBJ_TD_W(obj, ENEMY_THIRD_TIMER_OFF);
    if (third > 0) {
        OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, (int16_t)(third - tf));
        OBJ_SET_TD_W(obj, GAS_PIPE_SEC_TIMER_OFF, 5);
        OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, GAS_PIPE_BURST_GAP_TICKS);
        return;
    }

    /* FourthTimer = interval between shots in burst. */
    int16_t fourth = OBJ_TD_W(obj, ENEMY_FOURTH_TIMER_OFF);
    fourth = (int16_t)(fourth - tf);
    OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, fourth);
    if (fourth >= 0) return;

    OBJ_SET_TD_W(obj, ENEMY_FOURTH_TIMER_OFF, GAS_PIPE_BURST_GAP_TICKS);

    int16_t sec = OBJ_TD_W(obj, GAS_PIPE_SEC_TIMER_OFF);
    sec = (int16_t)(sec - 1);
    OBJ_SET_TD_W(obj, GAS_PIPE_SEC_TIMER_OFF, sec);
    if (sec <= 0) {
        OBJ_SET_TD_W(obj, ENEMY_THIRD_TIMER_OFF, OBJ_TD_W(obj, ENEMY_OBJ_TIMER_OFF));
    }
    if (sec == 4) object_play_noise(obj, state, 22, 200);

    /* Spawn one flame projectile (Amiga: at most one per handler call). */
    if (!state->level.nasty_shot_data) return;
    uint8_t *shots = state->level.nasty_shot_data;
    GameObject *bullet = NULL;
    for (int i = 0; i < NASTY_SHOT_SLOT_COUNT; i++) {
        GameObject *c = (GameObject*)(shots + i * OBJECT_SIZE);
        if (OBJ_ZONE(c) < 0) { bullet = c; break; }
    }
    if (!bullet) return;

    SHOT_ANIM(*bullet) = 0;
    SHOT_SET_ANIM_ACCUM(*bullet, 0);
    bullet->obj.number = OBJ_NBR_BULLET;
    OBJ_SET_ZONE(bullet, OBJ_ZONE(obj));
    int16_t src_y = (int16_t)((obj->raw[4] << 8) | obj->raw[5]);
    src_y -= 80;
    bullet->raw[4] = (uint8_t)(src_y >> 8);
    bullet->raw[5] = (uint8_t)(src_y);
    SHOT_SET_ACCYPOS(*bullet, (int32_t)src_y << 7);
    SHOT_STATUS(*bullet) = 0;
    SHOT_SET_YVEL(*bullet, 0);
    SHOT_SIZE(*bullet) = 3;
    SHOT_SET_FLAGS(*bullet, 0);
    SHOT_SET_GRAV(*bullet, 0);
    SHOT_POWER(*bullet) = 7;
    SHOT_SET_LIFE(*bullet, 0);

    /* Copy position from gas pipe to bullet in ObjectPoints. */
    if (state->level.object_points) {
        int self_idx = (int)OBJ_CID(obj);
        int bul_idx = (int)OBJ_CID(bullet);
        if (self_idx >= 0 && bul_idx >= 0 &&
            self_idx < state->level.num_object_points &&
            bul_idx < state->level.num_object_points) {
            uint8_t *sp = state->level.object_points + self_idx * 8;
            uint8_t *dp = state->level.object_points + bul_idx * 8;
            memcpy(dp, sp, 8);
        }
    }

    int16_t facing = NASTY_FACING(*obj);
    int16_t s = sin_lookup(facing);
    int16_t c = cos_lookup(facing);
    int32_t xvel = (((int32_t)s << 4) >> 16);
    int32_t zvel = (((int32_t)c << 4) >> 16);
    SHOT_SET_XVEL(*bullet, xvel << 16);
    SHOT_SET_ZVEL(*bullet, zvel << 16);
    NASTY_SET_EFLAGS(*bullet, (1u << OBJ_NBR_PLR1) | (1u << OBJ_NBR_PLR2));
    bullet->obj.in_top = obj->obj.in_top;
    bullet->obj.worry = 127;
}

/* -----------------------------------------------------------------------
 * Barrel
 *
 * Translated from Anims.s ItsABarrel.
 * Barrels explode on enough damage, dealing area damage.
 * ----------------------------------------------------------------------- */
void object_handle_barrel(GameObject *obj, GameState *state)
{
    obj->obj.worry = 0;
    /* Anims.s ItsABarrel: exploding state is vect=8, frame increments 0..7 then remove. */
    if (obj_w(obj->raw + 8) == 8) {
        int16_t tf = state->temp_frames;
        if (tf < 1) tf = 1;

        int16_t accum = OBJ_TD_W(obj, ENEMY_OBJ_TIMER_OFF);
        if (accum < 0) accum = 0;
        accum = (int16_t)(accum + tf);
        int steps = accum / SPRITE_ANIM_FRAME_STEP_VBLANKS;
        accum = (int16_t)(accum % SPRITE_ANIM_FRAME_STEP_VBLANKS);
        OBJ_SET_TD_W(obj, ENEMY_OBJ_TIMER_OFF, accum);

        if (steps <= 0) return;

        int16_t frame = obj_w(obj->raw + 10);
        while (steps-- > 0) {
            obj_sw(obj->raw+6,(int16_t)((uint16_t)obj_w(obj->raw+6)+0x0404u));
            frame = (int16_t)(frame + 1);
            if (frame == 8) {
                OBJ_SET_ZONE(obj, -1);
                return;
            }
        }
        obj_sw(obj->raw + 10, frame);
        return;
    }

    /* Intact barrels still use PlayerShoot's can_see gate. */
    enemy_update_can_see(obj, state);

    /* Keep barrel anchored to floor each tick (y = floor>>7 - 60). */
    {
        int src_zone = object_resolve_zone_index(&state->level, OBJ_ZONE(obj));
        if (src_zone >= 0 && state->level.zone_adds && state->level.data) {
            int32_t zo = (int32_t)be32(state->level.zone_adds + (uint32_t)src_zone * 4u);
            const uint8_t *zd = state->level.data + zo;
            int use_upper = object_zone_use_upper(&state->level, src_zone, obj->obj.in_top);
            int32_t floor_h = be32(zd + (use_upper ? ZONE_OFF_UPPER_FLOOR : ZONE_OFF_FLOOR));
            if (!use_upper) obj->obj.in_top = 0;
            obj_sw(obj->raw + 4, (int16_t)((floor_h >> 7) - 60));
        }
    }

    uint8_t damage = obj->raw[19];
    if (damage == 0) return;

    obj->raw[19] = 0;
    int32_t lives = (int32_t)NASTY_LIVES(*obj);
    lives -= (int32_t)damage;
    if (lives > 0) {
        NASTY_LIVES(*obj) = (int8_t)lives;
        return;
    }

    NASTY_LIVES(*obj) = 0;

    int16_t bx, bz;
    get_object_pos(&state->level, (int)OBJ_CID(obj), &bx, &bz);

    /* Amiga ItsABarrel: move.w #40,d0 ; jsr ComputeBlast */
#ifdef AB3D_AMIGA
    uint64_t blast_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
#endif
    compute_blast(state, bx, bz, ((int32_t)obj_w(obj->raw + 4)) << 7,
                  40, OBJ_ZONE(obj), obj->obj.in_top);
#ifdef AB3D_AMIGA
    if(blast_start)amiga_profile_stage(AMIGA_STAGE_BLAST,blast_start);
#endif
    object_play_noise(obj, state, 15, 300);

    obj_sw(obj->raw + 8, 8);     /* vect = explosion */
    obj_sw(obj->raw + 10, 0);    /* frame = 0 */
    OBJ_SET_TD_W(obj, ENEMY_OBJ_TIMER_OFF, 0);
    obj->raw[14] = 0x20;         /* src cols = 32 */
    obj->raw[15] = 0x20;         /* src rows = 32 */
    obj_sw(obj->raw + 2, -30);   /* objVectBright */
}

/* -----------------------------------------------------------------------
 * Pickup: Medikit
 *
 * Translated from Anims.s ItsAMediKit (line ~1463-1591).
 * ----------------------------------------------------------------------- */
void object_handle_medikit(GameObject *obj, GameState *state)
{
    /* Check distance to each player */
    if (pickup_distance_check(obj, state, 1)) {
        PlayerState *plr = &state->plr1;
        if (plr->energy < PLAYER_MAX_ENERGY) {
            plr->energy += HEAL_FACTOR;
            if (plr->energy > PLAYER_MAX_ENERGY)
                plr->energy = PLAYER_MAX_ENERGY;
            OBJ_SET_ZONE(obj, -1); /* Remove pickup */
            audio_play_sample(4, 50);
        }
    }
    if (state->mode != MODE_SINGLE && pickup_distance_check(obj, state, 2)) {
        PlayerState *plr = &state->plr2;
        if (plr->energy < PLAYER_MAX_ENERGY) {
            plr->energy += HEAL_FACTOR;
            if (plr->energy > PLAYER_MAX_ENERGY)
                plr->energy = PLAYER_MAX_ENERGY;
            OBJ_SET_ZONE(obj, -1);
            audio_play_sample(4, 50);
        }
    }
}

static bool object_take_ammo_clip(GameObject *obj, const GameState *state,
                                  PlayerState *plr,
                                  const GunDataEntry *guns, int gun_idx)
{
    if (!obj || !plr || !guns || gun_idx < 0 || gun_idx >= MAX_GUNS)
        return false;
    (void)state;
    if (gun_idx == AB3D_GUN_FLAMETHROWER)
        return false;
    if (plr->gun_data[gun_idx].ammo >= AMMO_PICKUP_LIMIT)
        return false;

    /* Anims.s ItsAnAmmoClip reads byte 4(a6) from that gun's data and shifts it by 3. */
    int16_t ammo_add = (int16_t)(((uint8_t)guns[gun_idx].ammo_in_clip) << 3);
    plr->gun_data[gun_idx].ammo = (int16_t)(plr->gun_data[gun_idx].ammo + ammo_add);
    OBJ_SET_ZONE(obj, -1);
    audio_play_sample(11, 50);
    return true;
}

/* -----------------------------------------------------------------------
 * Pickup: Ammo
 *
 * Translated from Anims.s ItsAnAmmoClip (line ~1601-1744).
 * ----------------------------------------------------------------------- */
void object_handle_ammo(GameObject *obj, GameState *state)
{
    /* Amiga ItsAnAmmoClip: set vect=PICKUPS(1) and frame from AMGR table every tick */
    int16_t ammo_gun_type = OBJ_TD_W(obj, 0);  /* AmmoType EQU 18 */
    bool ammo_type_valid = (ammo_gun_type >= 0 && ammo_gun_type < MAX_GUNS);
    if (ammo_type_valid) {
        obj_sw(obj->raw + 8,  1);  /* objVectNumber  = PICKUPS vect */
        obj_sw(obj->raw + 10, (int16_t)ammo_graphic_table[(int)ammo_gun_type]);
    }

    if (pickup_distance_check(obj, state, 1)) {
        if (ammo_type_valid) {
            (void)object_take_ammo_clip(obj, state, &state->plr1, default_plr1_guns,
                                        (int)ammo_gun_type);
        }
    }
    if (state->mode != MODE_SINGLE && pickup_distance_check(obj, state, 2)) {
        if (ammo_type_valid) {
            (void)object_take_ammo_clip(obj, state, &state->plr2, default_plr2_guns,
                                        (int)ammo_gun_type);
        }
    }
}

/* -----------------------------------------------------------------------
 * Pickup: Key
 *
 * Translated from Anims.s ItsAKey (line ~1905-2010).
 * Keys set condition bits that unlock doors.
 * ----------------------------------------------------------------------- */
void object_handle_key(GameObject *obj, GameState *state)
{
    if (pickup_distance_check(obj, state, 1)) {
        /* Determine which key from shared "can_see" */
        game_conditions = (int16_t)((uint16_t)game_conditions | (uint16_t)(uint8_t)obj->obj.can_see);
        OBJ_SET_ZONE(obj, -1);
        audio_play_sample(4, 50);
    }
    if (state->mode != MODE_SINGLE && pickup_distance_check(obj, state, 2)) {
        game_conditions = (int16_t)((uint16_t)game_conditions | (uint16_t)(uint8_t)obj->obj.can_see);
        OBJ_SET_ZONE(obj, -1);
        audio_play_sample(4, 50);
    }
}

/* -----------------------------------------------------------------------
 * Pickup: Big Gun (weapon pickup)
 *
 * Translated from Anims.s ItsABigGun (line ~1748-1890).
 * ----------------------------------------------------------------------- */
static bool object_big_gun_pickup_indices(uint8_t pickup_idx, int *gun_idx, int *ammo_idx)
{
    /* The AMOS level editor defines pickup art for these IDs only:
     * 0 plasma, 1 rocket, 3 grenade, 6 shotgun. PC flamethrower stays on key 6
     * as an extra config weapon and must not replace any authored pickup. */
    static const int8_t pickup_to_gun[MAX_GUNS] = {
        AB3D_GUN_PLASMA,
        AB3D_GUN_ROCKET,
        -1,
        AB3D_GUN_GRENADE_LAUNCHER,
        -1,
        -1,
        AB3D_GUN_SHOTGUN,
        -1
    };

    if (pickup_idx >= MAX_GUNS)
        return false;
    if (pickup_to_gun[pickup_idx] < 0)
        return false;
    if (gun_idx) *gun_idx = (int)pickup_to_gun[pickup_idx];
    if (ammo_idx) *ammo_idx = (int)pickup_idx;
    return true;
}

static bool object_take_big_gun(GameObject *obj, const GameState *state,
                                PlayerState *plr, uint8_t pickup_idx)
{
    int gun_idx = -1;
    int ammo_idx = -1;
    if (!obj || !plr || !object_big_gun_pickup_indices(pickup_idx, &gun_idx, &ammo_idx))
        return false;
    if (state && !state->cfg_flamethrower_weapon && gun_idx == AB3D_GUN_FLAMETHROWER)
        return false;

    plr->gun_data[gun_idx].visible = -1;
    /* Anims.s ItsABigGun adds AmmoInGuns words directly; it does not shift by 3. */
    plr->gun_data[gun_idx].ammo = (int16_t)(plr->gun_data[gun_idx].ammo + ammo_in_guns[ammo_idx]);
    OBJ_SET_ZONE(obj, -1);
    audio_play_sample(4, 50);
    return true;
}

void object_handle_big_gun(GameObject *obj, GameState *state)
{
    if (pickup_distance_check(obj, state, 1)) {
        (void)object_take_big_gun(obj, state, &state->plr1, (uint8_t)obj->obj.can_see);
    }
    if (state->mode != MODE_SINGLE && pickup_distance_check(obj, state, 2)) {
        (void)object_take_big_gun(obj, state, &state->plr2, (uint8_t)obj->obj.can_see);
    }
}

/* -----------------------------------------------------------------------
 * Bullet swept-hit helper
 *
 * Tests whether a bullet movement segment intersects a 2D target radius and
 * returns the closest hit point along the segment (t in [0..len_sq]).
 * ----------------------------------------------------------------------- */
static bool bullet_segment_hits_target_radius(int32_t sx, int32_t sz,
                                              int32_t ex, int32_t ez,
                                              int32_t tx, int32_t tz,
                                              int32_t radius,
                                              int64_t *out_t_clamped,
                                              int32_t *out_hit_x,
                                              int32_t *out_hit_z)
{
    if (radius < 0) radius = 0;

    int64_t vx = (int64_t)ex - (int64_t)sx;
    int64_t vz = (int64_t)ez - (int64_t)sz;
    int64_t wx = (int64_t)tx - (int64_t)sx;
    int64_t wz = (int64_t)tz - (int64_t)sz;
    int64_t max_dist_sq = (int64_t)radius * (int64_t)radius;
    int64_t line_len_sq = vx * vx + vz * vz;
    int64_t t_clamped = 0;

    if (line_len_sq <= 0) {
        int64_t point_dist_sq = wx * wx + wz * wz;
        if (point_dist_sq > max_dist_sq) return false;
        if (out_t_clamped) *out_t_clamped = 0;
        if (out_hit_x) *out_hit_x = sx;
        if (out_hit_z) *out_hit_z = sz;
        return true;
    }

    {
        int64_t dot = wx * vx + wz * vz;
        if (dot <= 0) {
            int64_t start_dist_sq = wx * wx + wz * wz;
            if (start_dist_sq > max_dist_sq) return false;
            t_clamped = 0;
            if (out_hit_x) *out_hit_x = sx;
            if (out_hit_z) *out_hit_z = sz;
        } else if (dot >= line_len_sq) {
            int64_t exd = (int64_t)tx - (int64_t)ex;
            int64_t ezd = (int64_t)tz - (int64_t)ez;
            int64_t end_dist_sq = exd * exd + ezd * ezd;
            if (end_dist_sq > max_dist_sq) return false;
            t_clamped = line_len_sq;
            if (out_hit_x) *out_hit_x = ex;
            if (out_hit_z) *out_hit_z = ez;
        } else {
            int64_t cross = wx * vz - wz * vx;
            if (cross < 0) cross = -cross;
            if ((cross * cross) > (max_dist_sq * line_len_sq)) return false;
            t_clamped = dot;
            if (out_hit_x) *out_hit_x = sx + (int32_t)((vx * t_clamped) / line_len_sq);
            if (out_hit_z) *out_hit_z = sz + (int32_t)((vz * t_clamped) / line_len_sq);
        }
    }

    if (out_t_clamped) *out_t_clamped = t_clamped;
    return true;
}

/* -----------------------------------------------------------------------
 * Bullet processing
 *
 * Translated from Anims.s ItsABullet (line ~2774-3384).
 * ----------------------------------------------------------------------- */
static bool object_is_player_shot_slot(const GameState *state, const GameObject *obj)
{
    if (!state || !obj || !state->level.player_shot_data) return false;

    const uint8_t *base = state->level.player_shot_data;
    const uint8_t *ptr = obj->raw;
    const uint8_t *end = base + (size_t)PLAYER_SHOT_SLOT_COUNT * OBJECT_SIZE;
    if (ptr < base || ptr >= end) return false;

    return (((size_t)(ptr - base)) % OBJECT_SIZE) == 0;
}

static int16_t object_player_shot_lifetime(const GameState *state,
                                           const GameObject *obj,
                                           int8_t shot_size)
{
    int16_t max_life = default_plr1_guns[shot_size].bullet_lifetime;

    if (state && state->cfg_mouse_look &&
        shot_size == AB3D_GUN_GRENADE_LAUNCHER &&
        object_is_player_shot_slot(state, obj)) {
        /* TKG media/includes/test.lnk BulT_Lifetime_l for the Grenade bullet. */
        return TKG_MOUSE_LOOK_GRENADE_LIFETIME;
    }

    return max_life;
}

static int16_t object_shot_explosive_force(const GameState *state,
                                           const GameObject *obj,
                                           int8_t shot_size)
{
    int16_t force = bullet_types[shot_size].explosive_force;

    if (state && state->cfg_mouse_look &&
        shot_size == AB3D_GUN_GRENADE_LAUNCHER &&
        object_is_player_shot_slot(state, obj)) {
        /* TKG media/includes/test.lnk BulT_ExplosiveForce_l for the Grenade bullet. */
        return TKG_MOUSE_LOOK_GRENADE_EXPLOSIVE_FORCE;
    }

    return force;
}

static void object_extinguish_flame_shot(GameObject *obj)
{
    if (!obj) return;

    OBJ_SET_ZONE(obj, -1);
    SHOT_STATUS(*obj) = 0;
    SHOT_ANIM(*obj) = 0;
    SHOT_SET_ANIM_ACCUM(*obj, 0);
    SHOT_SET_LIFE(*obj, 0);
}

static bool object_flamethrower_flame_is_extinguishable(const GameState *state,
                                                        const GameObject *obj,
                                                        int8_t shot_size,
                                                        int16_t flags)
{
    if (!state || !obj || shot_size != AB3D_GUN_FLAMETHROWER)
        return false;

    return (flags & SHOT_FLAG_VISUAL_ONLY) ||
           object_is_player_shot_slot(state, obj);
}

static bool object_flame_shot_is_underwater(const GameState *state,
                                            const GameObject *obj,
                                            int32_t accypos)
{
    int zone_idx;
    int32_t zone_off;
    const uint8_t *zd;
    int use_upper;
    int32_t roof_h;
    int32_t floor_h;
    int32_t water_h;

    if (!state || !obj || !state->level.zone_adds || !state->level.data)
        return false;

    zone_idx = object_resolve_zone_index(&state->level, OBJ_ZONE(obj));
    if (zone_idx < 0)
        return false;

    zone_off = (int32_t)be32(state->level.zone_adds +
                             (uint32_t)zone_idx * 4u);
    if (zone_off < 0)
        return false;

    zd = state->level.data + zone_off;
    use_upper = object_zone_use_upper(&state->level, zone_idx,
                                      obj->obj.in_top);
    roof_h = be32(zd + (use_upper ? ZONE_OFF_UPPER_ROOF : ZONE_OFF_ROOF));
    floor_h = be32(zd + (use_upper ? ZONE_OFF_UPPER_FLOOR : ZONE_OFF_FLOOR));
    water_h = be32(zd + ZONE_OFF_WATER);

    return water_h > roof_h && water_h < floor_h && accypos >= water_h;
}

static void bullet_play_impact_noise(const GameObject *obj, const GameState *state,
                                     int shot_size)
{
    /* Anims.s HitNoises: rocket and grenade explosions, plus gib impacts. */
    if (shot_size >= 50 && shot_size < MAX_BULLET_ANIM_IDX) {
        object_play_noise(obj, state, 13, 50);
    } else if (shot_size >= 0 && shot_size < 8 && bullet_types[shot_size].hit_noise >= 0) {
        object_play_noise(obj, state, bullet_types[shot_size].hit_noise,
                          bullet_types[shot_size].hit_noisevol);
    }
}

void object_handle_bullet(GameObject *obj, GameState *state)
{
    int32_t xvel = SHOT_XVEL(*obj);
    int32_t zvel = SHOT_ZVEL(*obj);
    int16_t yvel = SHOT_YVEL(*obj);
    int16_t grav = SHOT_GRAV(*obj);
    int16_t life = SHOT_LIFE(*obj);
    int16_t flags = SHOT_FLAGS(*obj);
    int8_t  shot_status = SHOT_STATUS(*obj);
    int8_t  shot_size = SHOT_SIZE(*obj);
    int zone_slots = level_zone_slot_count(&state->level);
    int anim_ticks = (int)state->temp_frames;
    if (anim_ticks < 1) anim_ticks = 1;
    bool    timed_out = false;
    bool    extinguishable_flame =
        object_flamethrower_flame_is_extinguishable(state, obj, shot_size,
                                                    flags);

    if (extinguishable_flame &&
        object_flame_shot_is_underwater(state, obj, SHOT_ACCYPOS(*obj))) {
        object_extinguish_flame_shot(obj);
        return;
    }

    /* Popping path (Amiga ItsABullet shotstatus!=0): advance pop sequence only. */
    if (shot_status != 0) {
        if (shot_size < 0 || shot_size >= MAX_BULLET_ANIM_IDX ||
            !bullet_pop_tables[shot_size]) {
            OBJ_SET_ZONE(obj, -1);
            SHOT_STATUS(*obj) = 0;
            SHOT_ANIM(*obj) = 0;
            return;
        }

        const BulletAnimFrame *table = bullet_pop_tables[shot_size];
        int16_t pop_accum = SHOT_ANIM_ACCUM(*obj);
        int anim_steps;
        if(pop_accum==SHOT_POP_FIRST_FRAME_PENDING) {
            anim_steps=1;
            pop_accum=0;
        } else {
            if(pop_accum<0)pop_accum=0;
            pop_accum=(int16_t)(pop_accum+anim_ticks);
            anim_steps=pop_accum/SPRITE_ANIM_FRAME_STEP_VBLANKS;
            pop_accum=(int16_t)(pop_accum%SPRITE_ANIM_FRAME_STEP_VBLANKS);
        }
        SHOT_SET_ANIM_ACCUM(*obj, pop_accum);
        if (anim_steps < 1) return;

        uint8_t anim_idx = SHOT_ANIM(*obj);
        int32_t acc = SHOT_ACCYPOS(*obj);
        const BulletAnimFrame *f = NULL;
        while (anim_steps > 0) {
            f = &table[anim_idx];
            if (f->width < 0) {
                OBJ_SET_ZONE(obj, -1);
                SHOT_STATUS(*obj) = 0;
                SHOT_ANIM(*obj) = 0;
                return;
            }
            acc += ((int32_t)f->y_offset << 7);
            anim_idx = (uint8_t)(anim_idx + 1);
            anim_steps--;
        }

        SHOT_ANIM(*obj) = anim_idx;
        obj->raw[6] = (uint8_t)f->width;
        obj->raw[7] = (uint8_t)f->height;
        obj_sw(obj->raw + 8,  f->vect_num);
        obj_sw(obj->raw + 10, f->frame_num);

        if (shot_size >= 50) {
            obj->raw[14] = 8;
            obj->raw[15] = 8;
        } else {
            obj->raw[14] = bullet_pop_src_cols[shot_size];
            obj->raw[15] = bullet_pop_src_rows[shot_size];
        }

        SHOT_SET_ACCYPOS(*obj, acc);
        obj_sw(obj->raw + 4, (int16_t)(acc >> 7));
        return;
    }

    /* Check lifetime against gun data */
    if (shot_size >= 0 && shot_size < 8) {
        int16_t max_life = object_player_shot_lifetime(state, obj, shot_size);
        /* Amiga ItsABullet times out only once shotlife exceeds max life
         * (cmp.w shotlife,maxlife ; bge notdone). */
        if (max_life >= 0 && life > max_life) {
            timed_out = true;
        }
    }
    /* Increment life for regular bullets. Visual cadence uses shotimpact
     * (SHOT_ANIM_ACCUM), leaving SHOT_LIFE for Amiga lifetime semantics. */
    if (shot_size < 50) {
        life += state->temp_frames;
        SHOT_SET_LIFE(*obj, life);
    }

    /* Advance bullet animation (Amiga ItsABullet notpopping path).
     * BulletTypes[shot_size].anim_ptr drives size/vect/frame each tick. */
    if (shot_status == 0 && shot_size >= 0 && shot_size < MAX_BULLET_ANIM_IDX && bullet_anim_tables[shot_size]) {
        int16_t accum = SHOT_ANIM_ACCUM(*obj);
        if (accum < 0) accum = 0;
        accum = (int16_t)(accum + anim_ticks);
        int anim_steps = accum / SPRITE_ANIM_FRAME_STEP_VBLANKS;
        accum = (int16_t)(accum % SPRITE_ANIM_FRAME_STEP_VBLANKS);
        SHOT_SET_ANIM_ACCUM(*obj, accum);

        uint8_t anim_idx = SHOT_ANIM(*obj);
        const BulletAnimFrame *f = &bullet_anim_tables[shot_size][anim_idx];
        /* Wrap at end-of-sequence sentinel (width == -1) */
        if (f->width < 0) {
            anim_idx = 0;
            f = &bullet_anim_tables[shot_size][0];
        }
        /* Write size to obj[6:7], vect to obj[8:9], frame to obj[10:11] */
        obj->raw[6] = (uint8_t)f->width;
        obj->raw[7] = (uint8_t)f->height;
        obj_sw(obj->raw + 8,  f->vect_num);
        obj_sw(obj->raw + 10, f->frame_num);
        /* Update src_cols/rows (obj[14:15]).
         * Gibs (50-53): each frame is 16×16 in the alien sheet. eff = src*2, so src=8 → eff=16. */
        if (shot_size >= 50) {
            obj->raw[14] = 8;
            obj->raw[15] = 8;
        } else {
            obj->raw[14] = bullet_fly_src_cols[(uint8_t)shot_size < MAX_BULLET_ANIM_IDX ? (uint8_t)shot_size : 0];
            obj->raw[15] = bullet_fly_src_rows[(uint8_t)shot_size < MAX_BULLET_ANIM_IDX ? (uint8_t)shot_size : 0];
        }
        /* ItsABullet notpopping: add anim y_offset to accypos (Anims.s; flame table uses 0). */
        {
            int32_t acc = SHOT_ACCYPOS(*obj) + ((int32_t)f->y_offset << 7);
            SHOT_SET_ACCYPOS(*obj, acc);
            obj_sw(obj->raw + 4, (int16_t)(acc >> 7));
        }
        /* Advance for the next visual step(s); physics and lifetime stay TempFrames-scaled. */
        while (anim_steps > 0) {
            anim_idx = (uint8_t)(anim_idx + 1);
            if (bullet_anim_tables[shot_size][anim_idx].width < 0)
                anim_idx = 0;
            anim_steps--;
        }
        SHOT_ANIM(*obj) = anim_idx;
    }

    if (flags & SHOT_FLAG_VISUAL_ONLY) {
        int idx = (int)OBJ_CID(obj);
        if (!state->level.object_points || idx < 0 ||
            idx >= state->level.num_object_points ||
            life > ENEMY_BURN_PARTICLE_LIFETIME_TICKS) {
            OBJ_SET_ZONE(obj, -1);
            SHOT_STATUS(*obj) = 0;
            SHOT_ANIM(*obj) = 0;
            return;
        }

        uint8_t *bullet_pts = state->level.object_points + (uint32_t)idx * 8u;
        int32_t bx_fp = obj_l(bullet_pts) + xvel * state->temp_frames;
        int32_t bz_fp = obj_l(bullet_pts + 4) + zvel * state->temp_frames;
        int32_t accypos = SHOT_ACCYPOS(*obj) + (int32_t)yvel * state->temp_frames;

        obj_sl(bullet_pts, bx_fp);
        obj_sl(bullet_pts + 4, bz_fp);
        SHOT_SET_ACCYPOS(*obj, accypos);
        obj_sw(obj->raw + 4, (int16_t)(accypos >> 7));
        if (extinguishable_flame &&
            object_flame_shot_is_underwater(state, obj, accypos)) {
            object_extinguish_flame_shot(obj);
        }
        return;
    }

    /* Position is in object_points at OBJ_CID (works for both object_data and nasty_shot_data bullets). */
    int idx = (int)OBJ_CID(obj);
    if (!state->level.object_points || idx < 0 || idx >= state->level.num_object_points) {
        OBJ_SET_ZONE(obj, -1);
        return;
    }
    uint8_t *bullet_pts = state->level.object_points + (uint32_t)idx * 8u;
    int32_t bx_fp = obj_l(bullet_pts);
    int32_t bz_fp = obj_l(bullet_pts + 4);
    int16_t bx = (int16_t)(bx_fp >> 16);
    int16_t bz = (int16_t)(bz_fp >> 16);
    int32_t accypos = SHOT_ACCYPOS(*obj);

    int bullet_zone_idx = -1;
    if (OBJ_ZONE(obj) >= 0 && state->level.zone_adds && state->level.data) {
        bullet_zone_idx = level_connect_to_zone_index(&state->level, OBJ_ZONE(obj));
        if (bullet_zone_idx < 0 && OBJ_ZONE(obj) < zone_slots)
            bullet_zone_idx = OBJ_ZONE(obj);
    }

    /* Floor/roof collision (from Anims.s ItsABullet lines 2882-3015) */
    if (state->level.zone_adds && state->level.data &&
        bullet_zone_idx >= 0 && bullet_zone_idx < zone_slots) {
        const uint8_t *za = state->level.zone_adds;
        int16_t zone = (int16_t)bullet_zone_idx;
        int32_t zone_off = (int32_t)((za[zone*4]<<24)|(za[zone*4+1]<<16)|
                           (za[zone*4+2]<<8)|za[zone*4+3]);
        const uint8_t *zd = state->level.data + zone_off;
        int zd_off = obj->obj.in_top ? 8 : 0;

        /* Roof check (Amiga: blt .nohitroof → hit when roof - accypos >= 10*128) */
        int32_t roof = (int32_t)((zd[6+zd_off]<<24)|(zd[7+zd_off]<<16)|
                       (zd[8+zd_off]<<8)|zd[9+zd_off]);
        if (roof - accypos >= 10 * 128) {
            if (flags & 1) {
                /* Bounce off roof */
                yvel = (int16_t)(-yvel);
                SHOT_SET_YVEL(*obj, yvel);
                accypos = roof + 10 * 128;
                SHOT_SET_ACCYPOS(*obj, accypos);
                if (flags & 2) {
                    xvel >>= 1;
                    zvel >>= 1;
                    SHOT_SET_XVEL(*obj, xvel);
                    SHOT_SET_ZVEL(*obj, zvel);
                }
            } else {
                timed_out = true; /* Impact on roof */
            }
        }

        /* Floor check (Amiga: bgt .nohitfloor → hit when floor - accypos <= 10*128) */
        int32_t floor_h = (int32_t)((zd[2+zd_off]<<24)|(zd[3+zd_off]<<16)|
                          (zd[4+zd_off]<<8)|zd[5+zd_off]);
        if (floor_h - accypos <= 10 * 128) {
            if (flags & 1) {
                /* Bounce off floor */
                if (yvel > 0) {
                    yvel = (int16_t)(-(yvel >> 1));
                    SHOT_SET_YVEL(*obj, yvel);
                    accypos = floor_h - 10 * 128;
                    SHOT_SET_ACCYPOS(*obj, accypos);
                    if (flags & 2) {
                        xvel >>= 1;
                        zvel >>= 1;
                        SHOT_SET_XVEL(*obj, xvel);
                        SHOT_SET_ZVEL(*obj, zvel);
                    }
                }
            } else {
                timed_out = true; /* Impact on floor */
            }
        }
    }
    int32_t new_bx_fp = bx_fp + xvel * state->temp_frames;
    int32_t new_bz_fp = bz_fp + zvel * state->temp_frames;
    int16_t new_bx = (int16_t)(new_bx_fp >> 16);
    int16_t new_bz = (int16_t)(new_bz_fp >> 16);

    /* Y integration order matches Amiga ItsABullet: oldy=accypos, then apply yvel and gravity. */
    int32_t old_accypos = accypos;
    int32_t y_delta = (int32_t)yvel * state->temp_frames;
    if (grav != 0) {
        int32_t grav_delta = (int32_t)grav * state->temp_frames;
        y_delta += grav_delta;
        int32_t new_yvel = (int32_t)yvel + grav_delta;
        if (new_yvel > 10 * 256) new_yvel = 10 * 256;
        yvel = (int16_t)new_yvel;
        SHOT_SET_YVEL(*obj, yvel);
    }
    accypos += y_delta;
    SHOT_SET_ACCYPOS(*obj, accypos);

    /* MoveObject for wall collision */
    MoveContext ctx;
    move_context_init(&ctx);
    ctx.oldx = bx;
    ctx.oldz = bz;
    ctx.newx = new_bx;
    ctx.newz = new_bz;
    ctx.oldy = old_accypos;
    ctx.newy = accypos - 5 * 128;
    ctx.thing_height = 10 * 128;
    ctx.step_up_val = 0;
    ctx.step_down_val = 0x1000000;
    ctx.extlen = 0;
    ctx.awayfromwall = -1;
    ctx.exitfirst = (flags & 1) ? 0 : 1;
    ctx.wallbounce = (int8_t)(flags & 1);
    ctx.stood_in_top = obj->obj.in_top;
    ctx.wall_flags = 0x0400;
    /* Set objroom from bullet's current zone so move_object uses zone-based collision and updates zone on transition */
    if (bullet_zone_idx >= 0 && state->level.zone_adds && state->level.data &&
        bullet_zone_idx < zone_slots) {
        int32_t zo = (int32_t)be32(state->level.zone_adds + (uint32_t)bullet_zone_idx * 4u);
        ctx.objroom = (uint8_t *)(state->level.data + zo);
    }

    if (new_bx != bx || new_bz != bz) {
        move_object_substepped(&ctx, &state->level);
    }

    int32_t final_bx_fp = new_bx_fp;
    int32_t final_bz_fp = new_bz_fp;
    if (ctx.newx != new_bx) final_bx_fp = ((int32_t)ctx.newx << 16);
    if (ctx.newz != new_bz) final_bz_fp = ((int32_t)ctx.newz << 16);

    obj->obj.in_top = ctx.stood_in_top;

    /* Wall bounce physics (Anims.s lines 3098-3140) */
    if (ctx.wallbounce && ctx.hitwall) {
        int16_t wall_len = ctx.wall_length;
        if (wall_len != 0) {
            int16_t vx = (int16_t)(xvel >> 16);
            int16_t vz = (int16_t)(zvel >> 16);
            int32_t d0 = (int32_t)vz * (int32_t)ctx.wall_xsize -
                         (int32_t)vx * (int32_t)ctx.wall_zsize;
            d0 /= wall_len;

            vx = (int16_t)(vx + (int16_t)(((int32_t)(ctx.wall_zsize * 2) * d0) / wall_len));
            vz = (int16_t)(vz - (int16_t)(((int32_t)(ctx.wall_xsize * 2) * d0) / wall_len));

            xvel = (int32_t)vx << 16;
            zvel = (int32_t)vz << 16;
            SHOT_SET_XVEL(*obj, xvel);
            SHOT_SET_ZVEL(*obj, zvel);
        } else {
            SHOT_SET_XVEL(*obj, -xvel);
            SHOT_SET_ZVEL(*obj, -zvel);
        }
        if (flags & 2) {
            /* Friction on bounce */
            SHOT_SET_XVEL(*obj, SHOT_XVEL(*obj) >> 1);
            SHOT_SET_ZVEL(*obj, SHOT_ZVEL(*obj) >> 1);
        }
    } else if (!ctx.wallbounce && ctx.hitwall) {
        timed_out = true; /* Non-bouncing bullet hit a wall */
    }

    /* lab (Anims.s ~3195): commit position after MoveObject, before nasty scan.
     * Amiga never returns on wall/lifetime timeout before "Check if hit a nasty";
     * a corridor shot can register hitwall and still intersect the player on the
     * same segment (oldx,oldz)-(newx,newz). */

    /* Update position in ObjectPoints */
    obj_sl(bullet_pts, final_bx_fp);
    obj_sl(bullet_pts + 4, final_bz_fp);

    /* Amiga ItsABullet: move.w (accypos>>7),4(a0). */
    obj_sw(obj->raw + 4, (int16_t)(accypos >> 7));

    /* Update zone from room (room pointer is authoritative). */
    if (ctx.objroom && state->level.data) {
        int new_zone = level_zone_index_from_room_ptr(&state->level, ctx.objroom);
        if (new_zone < 0) {
            int16_t room_zone_word = (int16_t)((ctx.objroom[0] << 8) | ctx.objroom[1]);
            new_zone = level_connect_to_zone_index(&state->level, room_zone_word);
        }
        if (new_zone >= 0 && new_zone < zone_slots)
            OBJ_SET_ZONE(obj, (int16_t)new_zone);
    }

    if (extinguishable_flame &&
        object_flame_shot_is_underwater(state, obj, accypos)) {
        object_extinguish_flame_shot(obj);
        return;
    }

    /* ---- Object-to-object hit detection (Anims.s: Check if hit a nasty) ---- */
    uint32_t enemy_flags = NASTY_EFLAGS(*obj);

    int32_t seg_start_x = bx;
    int32_t seg_start_z = bz;
    int32_t seg_end_x = ctx.newx;
    int32_t seg_end_z = ctx.newz;

    bool have_hit = false;
    int64_t best_hit_t = 0;
    int32_t best_hit_x = seg_end_x;
    int32_t best_hit_z = seg_end_z;
    int best_hit_idx = -1;
    GameObject *best_target = NULL;

    if (enemy_flags != 0 && state->level.object_data) {
    int check_idx = 0;
    while (1) {
        GameObject *target = (GameObject*)(state->level.object_data +
                             check_idx * OBJECT_SIZE);
        if (OBJ_CID(target) < 0) break;

        if (OBJ_ZONE(target) < 0 || target == obj) {
            check_idx++;
            continue;
        }

        /* Check enemy flags bitmask */
        int tgt_type = target->obj.number;
        if (tgt_type < 0 || tgt_type > 20 || !(enemy_flags & (1u << tgt_type))) {
            check_idx++;
            continue;
        }

        /* Dead enemies (death animation or removed) do not receive shot hits */
        if (tgt_type == OBJ_NBR_DEAD) {
            check_idx++;
            continue;
        }
        /* Anims.s uses tst.b numlives ; beq .notanasty:
         * only zero is skipped, negative byte values are still treated nonzero. */
        if (NASTY_LIVES(*target) == 0) {
            check_idx++;
            continue;
        }

        /* Height check (Anims.s: abs(target_y - bullet_y) <= half_height). */
        const CollisionBox *box = &col_box_table[tgt_type];
        int16_t ydiff = (int16_t)(obj_w(obj->raw + 4) - obj_w(target->raw + 4));
        if (ydiff < 0) ydiff = (int16_t)(-ydiff);
        if (ydiff > box->half_height) {
            check_idx++;
            continue;
        }

        /* Position (Amiga: (a1,d0.w*8) = target point index). */
        int16_t target_cid = OBJ_CID(target);
        if (target_cid < 0 || target_cid >= state->level.num_object_points) {
            check_idx++;
            continue;
        }
        int16_t tx, tz;
        get_object_pos(&state->level, target_cid, &tx, &tz);

        /* Swept 2D capsule hit: this fixes tunneling where bullets cross a
         * target between ticks but endpoint checks miss. Keep the legacy +40
         * slack so close passes still register similarly to Amiga feel. */
        int32_t hit_radius = (int32_t)box->width + 40;
        int64_t cand_t = 0;
        int32_t cand_hit_x = seg_end_x;
        int32_t cand_hit_z = seg_end_z;
        if (!bullet_segment_hits_target_radius(seg_start_x, seg_start_z,
                                               seg_end_x, seg_end_z,
                                               tx, tz, hit_radius,
                                               &cand_t,
                                               &cand_hit_x, &cand_hit_z)) {
            check_idx++;
            continue;
        }

        if (!have_hit || cand_t < best_hit_t) {
            have_hit = true;
            best_hit_t = cand_t;
            best_hit_x = cand_hit_x;
            best_hit_z = cand_hit_z;
            best_hit_idx = check_idx;
            best_target = target;
        }

        check_idx++;
    }
    }

    if (!have_hit || !best_target) {
        /* No object hit: wall/lifetime/floor/roof impact only (.hitsomething on Amiga). */
        if (timed_out) {
            SHOT_STATUS(*obj) = 1;
            SHOT_ANIM(*obj) = 0;
            SHOT_SET_ANIM_ACCUM(*obj, SHOT_POP_FIRST_FRAME_PENDING);
            SHOT_SET_LIFE(*obj, 0);

            bullet_play_impact_noise(obj, state, shot_size);

            int16_t timeout_explosive_force =
                (shot_size >= 0 && shot_size < 8) ?
                object_shot_explosive_force(state, obj, shot_size) : 0;
            if (timeout_explosive_force > 0) {
                int16_t blast_zone = OBJ_ZONE(obj);
                int8_t blast_top = obj->obj.in_top;
                if (ctx.objroom && state->level.data) {
                    int zi = level_zone_index_from_room_ptr(&state->level, ctx.objroom);
                    if (zi < 0) {
                        int16_t room_zone_word = (int16_t)((ctx.objroom[0] << 8) | ctx.objroom[1]);
                        zi = level_connect_to_zone_index(&state->level, room_zone_word);
                    }
                    if (zi >= 0 && zi < zone_slots)
                        blast_zone = (int16_t)zi;
                    blast_top = ctx.stood_in_top;
                }
                compute_blast(state, ctx.newx, ctx.newz, accypos,
                              timeout_explosive_force,
                              blast_zone, blast_top);
            }
            /* The pop stays at the committed impact point. Interpolating
             * from the projectile's previous position would make the blast
             * slide through a wall between simulation ticks. */
            if(state->level.prev_object_points)
                memcpy(state->level.prev_object_points+(size_t)idx*8u,bullet_pts,8);
        }
        return;
    }

    int16_t hit_explosive_force =
        (shot_size >= 0 && shot_size < 8) ?
        object_shot_explosive_force(state, obj, shot_size) : 0;
    bool explosive_projectile_hit = hit_explosive_force > 0;
    bool flame_hits_enemy =
        shot_size == AB3D_GUN_FLAMETHROWER &&
        best_hit_idx >= 0 &&
        obj_type_to_enemy_index(best_target->obj.number) >= 0;
    bool flame_ignites_enemy =
        flame_hits_enemy && enemy_can_burn_object(best_target);

    /* HIT! Apply damage */
    if (flame_ignites_enemy) {
        enemy_ignite_burning(best_target, state, best_hit_idx);
    } else if (!flame_hits_enemy) {
        best_target->raw[19] = damage_accumulate_u8(best_target->raw[19],
                                                    (int32_t)(uint8_t)SHOT_POWER(*obj));
        NASTY_SET_IMPACTX(best_target, SHOT_XVEL(*obj) >> 16);
        NASTY_SET_IMPACTZ(best_target, SHOT_ZVEL(*obj) >> 16);
    }
    if (!flame_ignites_enemy &&
        explosive_projectile_hit && best_hit_idx >= 0 && best_hit_idx < MAX_OBJECTS) {
        /* Direct rocket/grenade impacts should always count as explosion kills
         * even if the subsequent splash visibility test excludes the target. */
        explosion_damage_flag[best_hit_idx] = 1;
    }

    /* Set bullet to popping */
    SHOT_STATUS(*obj) = 1;
    SHOT_ANIM(*obj) = 0;
    SHOT_SET_ANIM_ACCUM(*obj, SHOT_POP_FIRST_FRAME_PENDING);
    SHOT_SET_LIFE(*obj, 0);

    /* Resolve the point before calculating spatial sound gain or spawning
     * the blast. Synchronize interpolation history at the impact boundary. */
    obj_sl(bullet_pts, (int32_t)best_hit_x << 16);
    obj_sl(bullet_pts + 4, (int32_t)best_hit_z << 16);
    if(state->level.prev_object_points)
        memcpy(state->level.prev_object_points+(size_t)idx*8u,bullet_pts,8);
    obj_sw(obj->raw + 4, (int16_t)(accypos >> 7));

    /* Hit sound + explosive splash */
    bullet_play_impact_noise(obj, state, shot_size);
    if (explosive_projectile_hit) {
        int16_t blast_zone = OBJ_ZONE(obj);
        int8_t blast_top = obj->obj.in_top;
        if (ctx.objroom && state->level.data) {
            int zi = level_zone_index_from_room_ptr(&state->level, ctx.objroom);
            if (zi < 0) {
                int16_t room_zone_word = (int16_t)((ctx.objroom[0] << 8) | ctx.objroom[1]);
                zi = level_connect_to_zone_index(&state->level, room_zone_word);
            }
            if (zi >= 0 && zi < zone_slots)
                blast_zone = (int16_t)zi;
            blast_top = ctx.stood_in_top;
        }
        compute_blast(state, best_hit_x, best_hit_z, accypos,
                      hit_explosive_force,
                      blast_zone, blast_top);
    }

}

/* Door/lift wall list: 10 bytes per entry:
 *   +0 fline (be16), +2 ptr_to_wall_rec (be32), +6 gfx_base (be32). */
#define DOOR_WALL_ENT_SIZE   10
#define DOOR_FLINE_SIZE      16
#define DOOR_FLINE_X         0
#define DOOR_FLINE_Z         2
#define DOOR_FLINE_XLEN      4
#define DOOR_FLINE_ZLEN      6
#define DOOR_NEAR_THRESH     24  /* forgiving door press distance from the controlling floor line */
#define LIFT_NEAR_THRESH     32  /* give lifts a little extra interaction room near their trigger lines */

static bool player_near_floor_line(GameState *state, int16_t fline_idx, int plr_num, int16_t near_thresh)
{
    if (!state || !state->level.floor_lines || near_thresh < 0) return false;
    if (fline_idx < 0 || (int32_t)fline_idx >= state->level.num_floor_lines) return false;

    const PlayerState *plr = (plr_num == 0) ? &state->plr1 : &state->plr2;
    int32_t px = plr->p_xoff;
    int32_t pz = plr->p_zoff;

    const uint8_t *fl = state->level.floor_lines + (uint32_t)(int16_t)fline_idx * DOOR_FLINE_SIZE;
    int32_t ax = (int32_t)be16(fl + DOOR_FLINE_X);
    int32_t az = (int32_t)be16(fl + DOOR_FLINE_Z);
    int32_t bx = ax + (int32_t)be16(fl + DOOR_FLINE_XLEN);
    int32_t bz = az + (int32_t)be16(fl + DOOR_FLINE_ZLEN);

    int64_t vx = (int64_t)bx - (int64_t)ax;
    int64_t vz = (int64_t)bz - (int64_t)az;
    int64_t wx = (int64_t)px - (int64_t)ax;
    int64_t wz = (int64_t)pz - (int64_t)az;
    int64_t max_dist_sq = (int64_t)near_thresh * (int64_t)near_thresh;
    int64_t line_len_sq = vx * vx + vz * vz;

    if (line_len_sq <= 0) {
        int64_t point_dist_sq = wx * wx + wz * wz;
        return point_dist_sq <= max_dist_sq;
    }

    int64_t dot = wx * vx + wz * vz;
    if (dot <= 0) {
        int64_t start_dist_sq = wx * wx + wz * wz;
        return start_dist_sq <= max_dist_sq;
    }
    if (dot >= line_len_sq) {
        int64_t ex = (int64_t)px - (int64_t)bx;
        int64_t ez = (int64_t)pz - (int64_t)bz;
        int64_t end_dist_sq = ex * ex + ez * ez;
        return end_dist_sq <= max_dist_sq;
    }

    /* For projections that land on the segment: compare perpendicular distance
     * without dividing to keep this fast and stable in integer math. */
    int64_t cross = wx * vz - wz * vx;
    if (cross < 0) cross = -cross;
    return (cross * cross) <= (max_dist_sq * line_len_sq);
}

/* Amiga DoorRoutine consumes floorline word +14 wall-touch bits set by MoveObject:
 * PLR1 uses 0x0100, PLR2 uses 0x0800.  We mirror that behavior here. */
static bool player_at_door_zone(GameState *state, int16_t door_zone_id, int16_t player_zone, int door_idx, int plr_num)
{
    (void)door_zone_id;
    if (player_zone < 0) return false;

    if (!state->level.door_wall_list || !state->level.door_wall_list_offsets || !state->level.floor_lines) return false;
    if (door_idx < 0 || door_idx >= state->level.num_doors) return false;
    uint16_t player_touch_flag = (plr_num == 0) ? 0x0100u : 0x0800u;

    uint32_t start = state->level.door_wall_list_offsets[door_idx];
    uint32_t end   = state->level.door_wall_list_offsets[door_idx + 1];
    for (uint32_t j = start; j < end; j++) {
        const uint8_t *ent = state->level.door_wall_list + j * DOOR_WALL_ENT_SIZE;
        int16_t fi = be16(ent);
        if (fi < 0 || (int32_t)fi >= state->level.num_floor_lines) continue;
        const uint8_t *fl = state->level.floor_lines + (uint32_t)(int16_t)fi * DOOR_FLINE_SIZE;
        uint16_t touched = (uint16_t)be16(fl + 14);
        if ((touched & player_touch_flag) != 0u) return true;
        if (player_near_floor_line(state, fi, plr_num, DOOR_NEAR_THRESH)) return true;
    }
    return false;
}

/* Amiga LiftRoutine sets PLR*_stoodonlift from zone equality only:
 *   cmp.w (PLR*_Roompt),lift_zone ; seq PLR*_stoodonlift
 * There is no geometric "near lift wall" test in this step. */
static bool player_at_lift_zone(GameState *state, int16_t lift_zone_id, int16_t player_zone, int lift_idx, int plr_num)
{
    if ((player_zone >= 0) && (player_zone == lift_zone_id)) return true;

    if (!state || !state->level.lift_wall_list || !state->level.lift_wall_list_offsets ||
        !state->level.floor_lines)
        return false;
    if (lift_idx < 0 || lift_idx >= state->level.num_lifts) return false;

    uint32_t start = state->level.lift_wall_list_offsets[lift_idx];
    uint32_t end   = state->level.lift_wall_list_offsets[lift_idx + 1];
    for (uint32_t j = start; j < end; j++) {
        const uint8_t *ent = state->level.lift_wall_list + j * DOOR_WALL_ENT_SIZE;
        int16_t fi = be16(ent);
        if (player_near_floor_line(state, fi, plr_num, LIFT_NEAR_THRESH)) return true;
    }
    return false;
}

/* Door wall lists retain the legacy texture-byte base: each 16-column tile
 * occupies 4096 bytes. WallRoutine3.ChipMem.s itsawalldraw instead reads a
 * tile number and a separate row offset from wall_rec+10/+12. Decode the
 * base before applying Anims.s DoorRoutine's -(curr>>2)&255 absolute scroll.
 * This also keeps the wall-list bytes compatible with existing full saves. */
static uint32_t door_wall_texture_words(uint32_t legacy_base, int32_t door_pos)
{
    uint32_t tile = legacy_base >> 12;
    uint32_t base_yoff = legacy_base & 0x0FFFu;
    uint32_t scroll = (uint32_t)(-(door_pos >> 8)) & 0x00FFu;
    return (tile << 16) | (uint16_t)(base_yoff + scroll);
}

/* Pure Anims.s DoorRoutine/LiftRoutine geometry projection. Keeping this
 * separate lets paused editor inspection show a loaded controller's position
 * without advancing timers, velocity, trigger flags, players or audio. */
static void moving_wall_apply_position(LevelState *level, uint32_t wall_index,
                                       int32_t position, bool lift)
{
    const uint8_t *list = lift ? level->lift_wall_list : level->door_wall_list;
    const uint8_t *entry = list + (size_t)wall_index * DOOR_WALL_ENT_SIZE;
    int32_t graphic = (int32_t)be32(entry + 2);
    if (graphic < 0) return;
    uint8_t *wall = level->graphics + (uint32_t)graphic;
    wbe32(wall + (lift ? 20 : 24), position);
    if (!lift) {
        uint32_t texture = door_wall_texture_words(level_door_wall_texture_base(level, wall_index), position);
        wbe32(wall + 10, (int32_t)texture);
    }
    /* Lift texture references stay decoded; the renderer synthesizes their
     * packed phase from the native wall list instead of replacing these words. */
}

void objects_apply_moving_positions(GameState *state)
{
    LevelState *level = &state->level;
    for (int lift = 0; lift <= 1; lift++) {
        const uint8_t *table = lift ? level->lift_data : level->door_data;
        const uint8_t *walls = lift ? level->lift_wall_list : level->door_wall_list;
        const uint32_t *offsets = lift ? level->lift_wall_list_offsets : level->door_wall_list_offsets;
        int count = lift ? level->num_lifts : level->num_doors;
        if (!table) continue;
        for (int index = 0; index < count; index++) {
            const uint8_t *record = table + index * (lift ? 20 : 22);
            int16_t zone = be16(record);
            if (zone < 0) break;
            int32_t position = be32(record + 4);
            if (lift) level_set_zone_floor(level, zone, position);
            else level_set_zone_roof(level, zone, position);
            if (!walls || !offsets || !level->graphics) continue;
            for (uint32_t wall = offsets[index]; wall < offsets[index + 1]; wall++)
                moving_wall_apply_position(level, wall, position, lift != 0);
        }
    }
}

/* -----------------------------------------------------------------------
 * Door routine
 *
 * Translated from Anims.s DoorRoutine (line ~642-796).
 *
 * Normalized door data format (22 bytes per entry):
 *   0: zone index (word)
 *   2: door type (word) - 0=player+space, 1=condition, 2=condition2, etc.
 *   4: door position (long) - current Y (*256)
 *   8: door velocity (word) - current speed
 *  10: open position (long)
 *  14: closed position (long)
 *  18: timer (word)
 *  20: condition mask (word)
 * ----------------------------------------------------------------------- */
void door_routine(GameState *state)
{
    if (!state->level.door_data) return;
    const int zone_slots = level_zone_slot_count(&state->level);

    uint8_t *door = state->level.door_data;
    int door_idx = 0;

    /* Iterate door entries (22 bytes each, terminated by -1). Same layout as lift: pos/top/bot (world *256). */
    while (1) {
        int16_t zone_id = be16(door);
        if (zone_id < 0) break;

        int16_t door_type = be16(door + 2); /* high byte=open mode, low byte=close mode (Amiga bytes 16/17) */
        int32_t door_pos = be32(door + 4);
        int16_t door_vel = be16(door + 8);
        int32_t door_top = be32(door + 10);  /* open position (more negative) */
        int32_t door_bot = be32(door + 14);  /* closed position (more positive) */
        int16_t timer = be16(door + 18);
        uint16_t door_flags = (uint16_t)be16(door + 20);
        uint8_t door_open_mode = (uint8_t)((uint16_t)door_type >> 8);
        uint8_t door_close_mode = (uint8_t)((uint16_t)door_type & 0xFFu);

        /* Amiga state flow:
         * 1) Advance with current velocity.
         * 2) Clamp at top/bottom and zero velocity at limits.
         * 3) Only at limits, evaluate trigger mask and optionally set new velocity.
         * This avoids mid-travel flip-flopping that causes visible stutter. */
        int16_t prev_vel = door_vel;
        door_pos += (int32_t)door_vel * state->temp_frames * 64;

        bool door_closed = false;
        bool door_open = false;
        if (door_pos >= door_bot) {
            door_closed = true;
            if (door_pos > door_bot) door_pos = door_bot;
            if (door_vel > 0) door_vel = 0;
        }
        if (door_pos <= door_top) {
            door_open = true;
            if (door_pos < door_top) door_pos = door_top;
            if (door_vel < 0) door_vel = 0;
        }

        int16_t trigger_vel = door_vel;
        uint16_t trigger_mask = 0;
        bool clear_touch_flags = false; /* Amiga simplecheck writes 0 to floorline+14 when conditions not met. */
        bool plr1_door_press_near = false;
        bool plr2_door_press_near = false;

        /* Amiga NotGoBackUp (Anims.s DoorRoutine ~707–718): if player 1 is in the door zone,
         * door not fully open, and velocity >= 0, jump to backfromtst and skip the Conditions
         * check. That incorrectly opens switch-gated doors (e.g. level 2 exit needing 6 switches)
         * as soon as you enter the zone. Only take this shortcut when door_flags==0 (no mask). */
        if (zone_id == state->plr1.zone && !door_open && door_vel >= 0 && door_flags == 0) {
            trigger_vel = -16;
            trigger_mask = (uint16_t)0x8000;
        } else {
            bool conditions_met = (((uint16_t)game_conditions & door_flags) == door_flags);
            if (!conditions_met) {
                clear_touch_flags = true;
            } else if (door_open) {
                if (door_close_mode == 0) {
                    trigger_vel = 4;
                    trigger_mask = (uint16_t)0x8000;
                }
            } else if (door_closed) {
                trigger_vel = -16;
                switch (door_open_mode) {
                    case 0: {
                        uint16_t m = 0;
                        if (state->plr1.p_spctap) {
                            if (player_at_door_zone(state, zone_id, state->plr1.zone, door_idx, 0)) {
                                plr1_door_press_near = true;
                                m = (uint16_t)0x8000;
                            } else {
                                m |= (uint16_t)0x0100;
                            }
                        }
                        if (m != (uint16_t)0x8000 && state->plr2.p_spctap) {
                            if (player_at_door_zone(state, zone_id, state->plr2.zone, door_idx, 1)) {
                                plr2_door_press_near = true;
                                m = (uint16_t)0x8000;
                            } else {
                                m |= (uint16_t)0x0800;
                            }
                        }
                        trigger_mask = m;
                        break;
                    }
                    case 1: trigger_mask = (uint16_t)0x0900; break;
                    case 2: trigger_mask = (uint16_t)0x0400; break;
                    case 3: trigger_mask = (uint16_t)0x0200; break;
                    case 4: trigger_mask = (uint16_t)0x8000; break;
                    case 5: trigger_mask = 0; break;
                    default: trigger_mask = 0; break;
                }
            }
        }

        /* Write back (big-endian) */
        wbe32(door + 4, door_pos);
        /* door_vel may be updated below from trigger bits. */
        wbe16(door + 18, timer);

        /* Update zone data: write door position directly to zone roof (same as Amiga). */
        if (zone_id >= 0 && zone_id < zone_slots)
            level_set_zone_roof(&state->level, zone_id, door_pos);

        /* Amiga-style: patch floor line 14 and graphics wall record for each door wall (when data was loaded). */
        if (state->level.door_wall_list && state->level.door_wall_list_offsets &&
            state->level.graphics && door_idx < state->level.num_doors) {
            bool triggered = false;
            uint32_t start = state->level.door_wall_list_offsets[door_idx];
            uint32_t end   = state->level.door_wall_list_offsets[door_idx + 1];
            for (uint32_t j = start; j < end; j++) {
                const uint8_t *ent = state->level.door_wall_list + j * DOOR_WALL_ENT_SIZE;
                int16_t fline = be16(ent);
                if (state->level.floor_lines && fline >= 0 && (int32_t)fline < state->level.num_floor_lines) {
                    uint8_t *fl = state->level.floor_lines + (uint32_t)(int16_t)fline * 16u;
                    uint16_t old_flags = (uint16_t)be16(fl + 14);
                    if (trigger_mask != 0 && (old_flags & trigger_mask) != 0)
                        triggered = true;
                    wbe16(fl + 14, clear_touch_flags ? (int16_t)0 : (int16_t)(uint16_t)0x8000);
                }
                moving_wall_apply_position(&state->level, j, door_pos, false);
            }
            if (!triggered && (plr1_door_press_near || plr2_door_press_near))
                triggered = true;
            if (triggered)
                door_vel = trigger_vel;
        }

        wbe16(door + 8, door_vel);
        if (door_vel != 0 && prev_vel == 0)
            audio_play_sample(5, 64);  /* newdoor: play when door starts opening or closing */

        door_idx++;
        door += 22;
    }
}

/* -----------------------------------------------------------------------
 * Lift routine
 *
 * Translated from Anims.s LiftRoutine (line ~377-627).
 *
 * Lift entry layout (20 bytes): zone(w), type(w), pos(l), vel(w), top(l), bot(l), flags(w).
 *   type: high byte = behaviour when at top (0=space/on lift, 1=player on lift, 2=auto, 3=no move),
 *         low byte = behaviour when at bottom (same).
 *   flags: 0 = always active; else same as door (satisfied when (game_conditions & flags) == flags).
 * ----------------------------------------------------------------------- */
void lift_routine(GameState *state)
{
    if (!state->level.lift_data) return;
    lift_top_hold_sync(state);
    const int zone_slots = level_zone_slot_count(&state->level);

    uint8_t *lift = state->level.lift_data;
    int lift_idx = 0;
    /* Per-zone max floor (×64 scale to match doors). Lifts store pos in ×256; we convert when writing to zone/wall. */
    //int32_t zone_max_floor[256];
    //uint8_t zone_lift_seen[256];
    //memset(zone_lift_seen, 0, sizeof(zone_lift_seen));

    /* Iterate lift entries (terminated by -1) */
    while (1) {
        int16_t zone_id = be16(lift);
        if (zone_id < 0) break;

        int16_t lift_type = be16(lift + 2);
        int32_t lift_pos = be32(lift + 4);
        int16_t lift_vel = be16(lift + 8);
        int16_t prev_lift_vel = lift_vel;
        int32_t lift_top = be32(lift + 10);
        int32_t lift_bot = be32(lift + 14);
        uint16_t lift_flags = (uint16_t)be16(lift + 18);

        int plr1_at = player_at_lift_zone(state, zone_id, state->plr1.zone, lift_idx, 0);
        int plr2_at = player_at_lift_zone(state, zone_id, state->plr2.zone, lift_idx, 1);
        int plr1_on = state->plr1.stood_on_lift && plr1_at;
        int plr2_on = state->plr2.stood_on_lift && plr2_at;

        int32_t old_pos = lift_pos;
        lift_pos += (int32_t)lift_vel * state->temp_frames * 64;

        bool at_top = false;
        bool at_bot = false;
        if (lift_pos >= lift_bot) {
            at_bot = true;
            if (lift_pos > lift_bot) lift_pos = lift_bot;
            if (lift_vel > 0) lift_vel = 0;
        }
        if (lift_pos <= lift_top) {
            at_top = true;
            if (lift_pos < lift_top) lift_pos = lift_top;
            if (lift_vel < 0) lift_vel = 0;
        }

        /* Amiga: mode word bytes at +16/+17 in source data.
         * At top: use low byte (d5) to decide lowering behavior.
         * At bottom: use high byte (d4) to decide raising behavior. */
        uint8_t mode_raise_at_bottom = (uint8_t)((uint16_t)lift_type >> 8);
        uint8_t mode_lower_at_top    = (uint8_t)((uint16_t)lift_type & 0xFFu);

        bool tracked_lift = (lift_idx >= 0 && lift_idx < MAX_TRACKED_LIFTS);
        bool top_hold_latched = tracked_lift ? (lift_top_hold_latch[lift_idx] != 0) : false;
        int16_t trigger_vel = lift_vel;
        uint16_t trigger_mask = 0;
        bool clear_touch_flags = false;
        bool force_latched_switch_release = false;

        /* Conditions gate all behavior; when not satisfied Amiga simplecheck clears 14(a4). */
        bool conditions_met = (((uint16_t)game_conditions & lift_flags) == lift_flags);
        if (!conditions_met && tracked_lift)
            lift_top_hold_latch[lift_idx] = 0;

        if (conditions_met &&
            at_top &&
            prev_lift_vel < 0 &&
            mode_lower_at_top == 2 &&
            mode_raise_at_bottom == 0 &&
            lift_flags != 0 &&
            tracked_lift) {
            lift_top_hold_latch[lift_idx] = 1;
            lift_top_hold_cond_snapshot[lift_idx] = (uint16_t)((uint16_t)game_conditions & lift_flags);
            top_hold_latched = true;
        }

        if (at_bot && tracked_lift) {
            lift_top_hold_latch[lift_idx] = 0;
            lift_top_hold_cond_snapshot[lift_idx] = (uint16_t)((uint16_t)game_conditions & lift_flags);
            top_hold_latched = false;
        }

        if (top_hold_latched && at_top && lift_flags != 0 && tracked_lift) {
            uint16_t cond_now = (uint16_t)((uint16_t)game_conditions & lift_flags);
            if (cond_now != lift_top_hold_cond_snapshot[lift_idx]) {
                force_latched_switch_release = true;
                lift_top_hold_latch[lift_idx] = 0;
                top_hold_latched = false;
            }
        }

        bool allow_bottom_manual_when_unsatisfied =
            at_bot &&
            mode_raise_at_bottom == 0 &&
            mode_lower_at_top == 2 &&
            lift_flags != 0;

        if (!conditions_met && !force_latched_switch_release && !allow_bottom_manual_when_unsatisfied) {
            clear_touch_flags = true;
        } else if (at_top) {
            switch (mode_lower_at_top) {
                case 0: {
                    trigger_vel = 4;
                    uint16_t m = 0;
                    if (state->plr1.p_spctap) {
                        m |= (uint16_t)0x0100;
                        if (plr1_at) m = (uint16_t)0x8000;
                    }
                    if (m != (uint16_t)0x8000 && state->plr2.p_spctap) {
                        m |= (uint16_t)0x0800;
                        if (plr2_at) m = (uint16_t)0x8000;
                    }
                    trigger_mask = m;
                    break;
                }
                case 1:
                    trigger_vel = 4;
                    trigger_mask = (plr1_at || plr2_at) ? (uint16_t)0x8000 : (uint16_t)0x0900;
                    break;
                case 2:
                    trigger_vel = 4;
                    if (force_latched_switch_release) {
                        trigger_mask = (uint16_t)0x8000;
                    } else if (top_hold_latched && lift_flags != 0 && mode_raise_at_bottom == 0) {
                        /* Switch-call lifts: once ridden back up, hold at top,
                         * but allow manual send-down with Space while on the lift. */
                        uint16_t m = 0;
                        if (state->plr1.p_spctap) {
                            m |= (uint16_t)0x0100;
                            if (plr1_at) m = (uint16_t)0x8000;
                        }
                        if (m != (uint16_t)0x8000 && state->plr2.p_spctap) {
                            m |= (uint16_t)0x0800;
                            if (plr2_at) m = (uint16_t)0x8000;
                        }
                        trigger_mask = m;
                    } else {
                        trigger_mask = (uint16_t)0x8000;
                    }
                    break;
                case 3:
                default:
                    trigger_mask = 0;
                    break;
            }
        } else if (at_bot) {
            switch (mode_raise_at_bottom) {
                case 0: {
                    trigger_vel = -4;
                    uint16_t m = 0;
                    if (state->plr1.p_spctap) {
                        m |= (uint16_t)0x0100;
                        if (plr1_at) m = (uint16_t)0x8000;
                    }
                    if (m != (uint16_t)0x8000 && state->plr2.p_spctap) {
                        m |= (uint16_t)0x0800;
                        if (plr2_at) m = (uint16_t)0x8000;
                    }
                    trigger_mask = m;
                    break;
                }
                case 1:
                    trigger_vel = -4;
                    trigger_mask = (plr1_at || plr2_at) ? (uint16_t)0x8000 : (uint16_t)0x0900;
                    break;
                case 2:
                    trigger_vel = -4;
                    trigger_mask = (uint16_t)0x8000;
                    break;
                case 3:
                default:
                    trigger_mask = 0;
                    break;
            }
        }

        int32_t lift_delta = lift_pos - old_pos;

        wbe32(lift + 4, lift_pos);

        if (zone_id >= 0 && zone_id < zone_slots)
        {
            level_set_zone_floor(&state->level, (int16_t)zone_id, lift_pos);
        }

        /* Amiga: move players with the lift.
         * lift_pos and s_yoff share the same coordinate system (both come from/write to zone
         * data in the same scale), so adding lift_delta keeps the player glued to the platform. */
        if (lift_delta != 0) {
            if (plr1_on) {
                state->plr1.s_yoff  += lift_delta;
                state->plr1.s_tyoff += lift_delta;
                state->plr1.s_yvel   = 0;
            }
            if (plr2_on) {
                state->plr2.s_yoff  += lift_delta;
                state->plr2.s_tyoff += lift_delta;
                state->plr2.s_yvel   = 0;
            }
        }

        /* Amiga-style: patch floor line 14 and graphics wall record. */
        if (state->level.lift_wall_list && state->level.lift_wall_list_offsets &&
            state->level.graphics && lift_idx < state->level.num_lifts) {
            bool triggered = false;
            uint32_t start = state->level.lift_wall_list_offsets[lift_idx];
            uint32_t end   = state->level.lift_wall_list_offsets[lift_idx + 1];
            for (uint32_t j = start; j < end; j++) {
                const uint8_t *ent = state->level.lift_wall_list + j * DOOR_WALL_ENT_SIZE;
                int16_t fline = be16(ent);
                if (state->level.floor_lines && fline >= 0 && (int32_t)fline < state->level.num_floor_lines) {
                    uint8_t *fl = state->level.floor_lines + (uint32_t)(int16_t)fline * 16u;
                    uint16_t old_flags = (uint16_t)be16(fl + 14);
                    if (trigger_mask != 0 && (old_flags & trigger_mask) != 0u)
                        triggered = true;
                    wbe16(fl + 14, clear_touch_flags ? (int16_t)0 : (int16_t)(uint16_t)0x8000);
                }
                moving_wall_apply_position(&state->level, j, lift_pos, true);
            }
            if (triggered)
                lift_vel = trigger_vel;
        }

        wbe16(lift + 8, lift_vel);
        if (lift_vel != 0 && prev_lift_vel == 0)
            audio_play_sample(5, 64);  /* newdoor: play when lift starts moving (same as door) */

        lift_idx++;
        lift += LIFT_ENTRY_SIZE;
    }
}


/* -----------------------------------------------------------------------
 * Switch routine
 *
 * Translated from Anims.s SwitchRoutine (line ~868-1034).
 * ----------------------------------------------------------------------- */
void switch_routine(GameState *state)
{
    if (!state->level.switch_data) return;

    /* Timed switches were tuned around the port's older batched update cadence.
     * Drive the byte countdown from elapsed 50 Hz wall-clock time and keep the
     * slower 2-units-per-tick decay so two-switch puzzles remain solvable. */
    static const uint8_t *s_last_switch_data = NULL;
    static uint32_t s_last_switch_tick_ms = 0;
    static uint32_t s_switch_vblank_remainder_ms = 0;
    uint32_t now_ms = state->current_ticks_ms;
    if (state->level.switch_data != s_last_switch_data) {
        s_last_switch_data = state->level.switch_data;
        s_last_switch_tick_ms = now_ms;
        s_switch_vblank_remainder_ms = 0;
    }
    uint32_t elapsed_ms = now_ms - s_last_switch_tick_ms;
    s_last_switch_tick_ms = now_ms;
    if (elapsed_ms > 200u) elapsed_ms = 200u;
    s_switch_vblank_remainder_ms += elapsed_ms;
    int auto_vblanks = (int)(s_switch_vblank_remainder_ms / 20u);
    s_switch_vblank_remainder_ms %= 20u;
    int8_t auto_dec = (int8_t)(auto_vblanks * 2);

    const int32_t switch_dist_sq = 60 * 60;
    uint8_t *sw = state->level.switch_data;

    /* Amiga parity: SwitchRoutine iterates exactly 8 entries (d0 = 7..0). */
    for (int switch_index = 0; switch_index < 8; switch_index++, sw += 14) {
        int16_t zone_id = be16(sw);

        /* Amiga: condition bit from switch index (d0=7..0, bit = 4 + (7-d0)).
         * With forward index this is simply bit 4 + index. */
        unsigned int bit_num = 4 + (unsigned int)switch_index;
        uint16_t bit_mask = (uint16_t)(1u << bit_num);
        int32_t gfx_off = (int32_t)be32(sw + 6);
        /* Inactive slots retain unused source fields. Do not turn a stale
         * graphics word into a live write target. All switch writes touch six
         * bytes (phase at +0 and texture at +4), including timer resets. */
        uint8_t *wall_ptr = NULL;
        if (state->level.graphics && gfx_off >= 0 && state->level.graphics_byte_count >= 6u &&
            (size_t)gfx_off <= state->level.graphics_byte_count - 6u)
            wall_ptr = state->level.graphics + (size_t)gfx_off;

        /* Auto-reset branch (backtoend/nobutt): keep the fixed-update countdown
         * stable in real time instead of tying it to the current render cadence. */
        if (sw[2] != 0 && sw[10] != 0) {
            if (auto_dec != 0) {
                sw[3] = (uint8_t)((int8_t)sw[3] - auto_dec);
                if ((int8_t)sw[3] == 0) {
                    sw[10] = 0;
                    if (wall_ptr) {
                        write_be16(wall_ptr + 4, 11);
                        int16_t w = be16(wall_ptr);
                        w = (int16_t)(w & 0x007C);
                        write_be16(wall_ptr, w);
                    }
                    game_conditions = (int16_t)((uint16_t)game_conditions & (uint16_t)~bit_mask);
                    audio_play_sample(10, 50);
                }
            }
        }

        /* p1/p2 SpaceIsPressed path. Amiga uses switch point index (word at +4)
         * and checks distance to midpoint of two consecutive points:
         *  cx=(x0+x1)/2, cz=(z0+z1)/2, dist^2 < 60^2.
         * No facing test and no explicit zone match in original code. */
        {
            int16_t pidx = be16(sw + 4);
            bool near_plr1 = false;
            bool near_plr2 = false;

            if (zone_id >= 0 && state->level.points && pidx >= 0) {
                const uint8_t *p0 = state->level.points + (uint32_t)(uint16_t)pidx * 4u;
                int16_t x0 = be16(p0 + 0);
                int16_t z0 = be16(p0 + 2);
                int16_t x1 = be16(p0 + 4);
                int16_t z1 = be16(p0 + 6);
                int32_t cx = ((int32_t)x0 + (int32_t)x1) >> 1;
                int32_t cz = ((int32_t)z0 + (int32_t)z1) >> 1;

                if (state->plr1.p_spctap) {
                    int32_t dx = cx - state->plr1.p_xoff;
                    int32_t dz = cz - state->plr1.p_zoff;
                    near_plr1 = (dx * dx + dz * dz) < switch_dist_sq;
                }
                if (state->plr2.p_spctap) {
                    int32_t dx = cx - state->plr2.p_xoff;
                    int32_t dz = cz - state->plr2.p_zoff;
                    near_plr2 = (dx * dx + dz * dz) < switch_dist_sq;
                }
            }

            if (near_plr1 || near_plr2) {
                sw[10] = (uint8_t)(~sw[10]); /* not.b 10(a0) */
                if (wall_ptr) {
                    write_be16(wall_ptr + 4, 11);
                    int16_t w = be16(wall_ptr);
                    w = (int16_t)(w & 0x007C);
                    if ((int8_t)sw[10] != 0) w = (int16_t)(w | 2);
                    write_be16(wall_ptr, w);
                }
                game_conditions ^= bit_mask;
                sw[3] = 0;  /* move.b #0,3(a0) */
                audio_play_sample(10, 50);
            }
        }

        /* Keep active wall state synced after save/load. Anims.s nobutt has no
         * unconditional graphics write for an unused/off slot; its stored
         * graphics field is not a live attachment. */
        if (zone_id >= 0 && wall_ptr) {
            write_be16(wall_ptr + 4, 11);
            int16_t w = be16(wall_ptr);
            w = (int16_t)(w & 0x007C);
            if ((int8_t)sw[10] != 0) w = (int16_t)(w | 2);
            write_be16(wall_ptr, w);
        }
    }
}

/* -----------------------------------------------------------------------
 * Water animations
 *
 * Translated from Anims.s DoWaterAnims (line ~322-373).
 * ----------------------------------------------------------------------- */
void do_water_anims(GameState *state)
{
    /* Raw Amiga WaterList lives after LiftData's 999 terminator.
     * Format per anim slot (Anims.s DoWaterAnims):
     *   long top, long bot, long current, word velocity,
     *   then repeating pairs: word zone_id, long water_poly_gfx_off, ... , word -1.
     * There are 21 slots (d0 starts at 20, dbra loop). */
    if (!state->level.water_list) return;
    const int zone_slots = level_zone_slot_count(&state->level);

    uint8_t *wl = state->level.water_list;
    for (int slot = 0; slot <= 20; slot++) {
        int32_t top_level = be32(wl + 0);
        int32_t bot_level = be32(wl + 4);
        int32_t cur_level = be32(wl + 8);
        int16_t vel = be16(wl + 12);

        cur_level += (int32_t)vel * state->temp_frames;
        if (cur_level <= top_level) {
            cur_level = top_level;
            vel = 128;
        }
        if (cur_level >= bot_level) {
            cur_level = bot_level;
            vel = -128;
        }

        wbe32(wl + 8, cur_level);
        wbe16(wl + 12, vel);

        wl += 14;

        /* Consume the terminator even when all 256 runtime rooms are listed. */
        int safety = 257;
        while (safety-- > 0) {
            int16_t zone_id = be16(wl);
            wl += 2;
            if (zone_id < 0) break;

            int32_t gfx_off = be32(wl);
            wl += 4;

            /* Amiga writes water ypos word at +2 in the floor entry pointed by graphics offset. */
            if (state->level.graphics && gfx_off >= 0) {
                uint8_t *poly = state->level.graphics + (uint32_t)gfx_off;
                wbe16(poly + 2, (int16_t)(cur_level >> 6));
            }

            if (zone_id >= 0 && zone_id < zone_slots)
                level_set_zone_water(&state->level, zone_id, cur_level);
        }
    }
}

#define BRIGHT_ANIM_SENTINEL 999
/* Advance anim tables every logic tick (50 Hz), matching Amiga vblank. */
#define BRIGHT_ANIM_TICK_DIVIDER 1

/* Advance one brightness animation; returns current value, updates index. */
static int16_t bright_anim_advance(const int16_t *table, unsigned int *idx)
{
    int16_t val = table[*idx];
    if (val == BRIGHT_ANIM_SENTINEL) {
        *idx = 0;
        val = table[0];
        (*idx)++;
    } else {
        (*idx)++;
    }
    return val;
}

/* -----------------------------------------------------------------------
 * Brightness animation handler
 *
 * Advances the three global anims (pulse, flicker, fire) each tick.
 * Render time reads these via level_get_zone_brightness() and level_get_point_brightness().
 * Anim selection is encoded in zone words and pointBrights entries (Amiga format).
 * ----------------------------------------------------------------------- */
void bright_anim_handler(GameState *state)
{
    LevelState *lev = &state->level;
    static unsigned int bright_anim_tick_count = 0;

    bright_anim_tick_count++;
    if (bright_anim_tick_count % BRIGHT_ANIM_TICK_DIVIDER == 0) {
        lev->bright_anim_values[0] = bright_anim_advance(pulse_anim, &lev->bright_anim_indices[0]);
        lev->bright_anim_values[1] = bright_anim_advance(flicker_anim, &lev->bright_anim_indices[1]);
        lev->bright_anim_values[2] = bright_anim_advance(fire_flicker_anim, &lev->bright_anim_indices[2]);
    }
}

/* -----------------------------------------------------------------------
 * Utility: fire a projectile from an enemy
 *
 * Translated from the common FireAtPlayer pattern in enemy .s files.
 * Creates a bullet in NastyShotData.
 * ----------------------------------------------------------------------- */
void enemy_fire_at_player(GameObject *obj, GameState *state,
                          int player_num, int shot_type, int shot_power,
                          int shot_speed, int shot_shift)
{
    if (!state->level.nasty_shot_data) return;
    if (enemy_is_burning_object(state, obj)) return;

    PlayerState *plr = (player_num == 1) ? &state->plr1 : &state->plr2;

    /* Find free slot in NastyShotData */
    uint8_t *shots = state->level.nasty_shot_data;
    GameObject *bullet = NULL;
    for (int i = 0; i < NASTY_SHOT_SLOT_COUNT; i++) {
        GameObject *candidate = (GameObject*)(shots + i * OBJECT_SIZE);
        if (OBJ_ZONE(candidate) < 0) {
            bullet = candidate;
            break;
        }
    }
    if (!bullet) return;

    /* Calculate direction to player (AlienControl.s FireAtPlayer1 lines 360-411) */
    int idx = (int)OBJ_CID(obj);
    int16_t obj_x, obj_z;
    if (idx < 0 || idx >= state->level.num_object_points) return;
    get_object_pos(&state->level, idx, &obj_x, &obj_z);

    /* AlienControl.s FireAtPlayer uses PLR*_xoff / PLR*_zoff (world X/Z),
     * not the pre-physics p_* inputs. */
    int32_t plr_x = (int32_t)(plr->xoff >> 16);
    int32_t plr_z = (int32_t)(plr->zoff >> 16);

    /* Lead prediction: offset target by player velocity * (dist/speed) */
    int32_t dx = plr_x - obj_x;
    int32_t dz = plr_z - obj_z;
    int32_t dist = calc_dist_approx(dx, dz);
    if (dist == 0) dist = 1;

    /* Apply lead if speed > 0 */
    int16_t target_xdiff = (player_num == 1) ? state->xdiff1 : state->xdiff2;
    int16_t target_zdiff = (player_num == 1) ? state->zdiff1 : state->zdiff2;
    if (shot_speed > 0 && (target_xdiff != 0 || target_zdiff != 0)) {
        int16_t lead_x = (int16_t)((target_xdiff * dist) / (shot_speed * 16));
        int16_t lead_z = (int16_t)((target_zdiff * dist) / (shot_speed * 16));
        plr_x += lead_x;
        plr_z += lead_z;
    }

    /* Set up bullet (preserve slot CID, which indexes ObjectPoints). */
    int16_t saved_cid = OBJ_CID(bullet);
    memset(bullet, 0, OBJECT_SIZE);
    OBJ_SET_CID(bullet, saved_cid);
    OBJ_SET_ZONE(bullet, OBJ_ZONE(obj));
    bullet->obj.number = OBJ_NBR_BULLET;

    /* Use HeadTowards to calculate velocity toward (potentially led) target */
    MoveContext hctx;
    move_context_init(&hctx);
    hctx.oldx = obj_x;
    hctx.oldz = obj_z;
    head_towards(&hctx, (int32_t)plr_x, (int32_t)plr_z, (int16_t)shot_speed);

    int32_t xvel = hctx.newx - obj_x;
    int32_t zvel = hctx.newz - obj_z;

    /* Copy bullet position to ObjectPoints.
     * Also seed prev snapshot for interpolation so a recycled shot slot does
     * not render as a one-frame "teleport/fast extra shot" streak. */
    int bul_idx = (int)OBJ_CID(bullet);
    if (state->level.object_points && bul_idx >= 0 &&
        bul_idx < state->level.num_object_points) {
        uint8_t *pts = state->level.object_points + bul_idx * 8;
        obj_sl(pts, (int32_t)hctx.newx << 16);
        obj_sl(pts + 4, (int32_t)hctx.newz << 16);

        if (state->level.prev_object_points) {
            uint8_t *prev_pts = state->level.prev_object_points + bul_idx * 8;
            obj_sl(prev_pts, (int32_t)hctx.newx << 16);
            obj_sl(prev_pts + 4, (int32_t)hctx.newz << 16);
        }
    }

    SHOT_SET_XVEL(*bullet, xvel << 16);
    SHOT_SET_ZVEL(*bullet, zvel << 16);
    SHOT_POWER(*bullet) = (int8_t)shot_power;
    SHOT_SIZE(*bullet) = (int8_t)shot_type;
    SHOT_SET_ANIM_ACCUM(*bullet, 0);
    SHOT_SET_LIFE(*bullet, 0);

    /* EnemyFlags = both players (bits 5 and 11: OBJ_NBR_PLR1 / OBJ_NBR_PLR2) */
    NASTY_SET_EFLAGS(*bullet, (1u << OBJ_NBR_PLR1) | (1u << OBJ_NBR_PLR2));

    /* Y position and vertical aim (AlienControl.s lines 415-439) */
    int16_t obj_y = (int16_t)((obj->raw[4] << 8) | obj->raw[5]);
    int32_t acc_y = ((int32_t)obj_y << 7);
    SHOT_SET_ACCYPOS(*bullet, acc_y);
    bullet->raw[4] = obj->raw[4];
    bullet->raw[5] = obj->raw[5];
    bullet->obj.in_top = obj->obj.in_top;

    /* Vertical aim toward player */
    uint8_t *plr_obj_raw = (player_num == 1) ? state->level.plr1_obj : state->level.plr2_obj;
    if (plr_obj_raw) {
        int16_t plr_y = (int16_t)((plr_obj_raw[4] << 8) | plr_obj_raw[5]);
        int32_t y_diff = ((int32_t)(plr_y - 20) << 7) - acc_y;
        y_diff += y_diff; /* *2 */
        int32_t dist_shifted = dist;
        if (shot_shift > 0) dist_shifted >>= shot_shift;
        if (dist_shifted < 1) dist_shifted = 1;
        SHOT_SET_YVEL(*bullet, (int16_t)(y_diff / dist_shifted));
    }

    /* Gravity and flags from gun data (for shot_type) */
    if (shot_type >= 0 && shot_type < 8) {
        SHOT_SET_GRAV(*bullet, default_plr1_guns[shot_type].shot_gravity);
        SHOT_SET_FLAGS(*bullet, default_plr1_guns[shot_type].shot_flags);
    }

    bullet->obj.worry = 127;
}

static int16_t blast_rand_xz_delta(int16_t spread)
{
    /* Anims.s ComputeBlast:
     *   jsr GetRand
     *   ext.w d0        ; byte -> word
     *   muls d5,d0
     *   asr.w #1,d0
     * So X/Z spread uses signed 8-bit randomness. */
    int16_t r = (int16_t)(int8_t)(rand() & 0xFF);
    int32_t prod = (int32_t)r * (int32_t)spread;
    int16_t d = (int16_t)prod;               /* asr.w operates on low word */
    d = (int16_t)(d >> 1);
    if (d == 0) d = 2;
    return d;
}

static int16_t blast_rand_s16(void)
{
    /* Amiga ComputeBlast Y jitter uses GetRand low word with MULS (signed word).
     * Compose a full 16-bit value so sign bit is not lost on CRT rand() impls
     * that only return 15 random bits. */
    uint16_t lo = (uint16_t)(rand() & 0xFF);
    uint16_t hi = (uint16_t)(rand() & 0xFF);
    return (int16_t)(lo | (uint16_t)(hi << 8));
}

static void spawn_blast_particles(GameState *state, int32_t x, int32_t z, int32_t y,
                                  int16_t zone, int8_t in_top)
{
    if (!state) return;

    uint8_t *shot_pool = state->level.player_shot_data;
    if (!shot_pool) return; /* blast particles only use player_shot_data; nasty_shot_data is reserved for gibs */

    int zone_slots = level_zone_slot_count(&state->level);
    int src_zone = level_connect_to_zone_index(&state->level, zone);
    if (src_zone < 0 && zone >= 0 && zone < zone_slots) src_zone = zone;

    uint8_t *src_room = NULL;
    if (src_zone >= 0 && src_zone < zone_slots &&
        state->level.zone_adds && state->level.data) {
        int32_t zo = (int32_t)be32(state->level.zone_adds + (uint32_t)src_zone * 4u);
        src_room = state->level.data + zo;
    }

    for (int ring = 0; ring < 4; ring++) {
        int16_t spread = (int16_t)(2 + ring);          /* Amiga d5: 2..5 */
        int8_t start_anim = (int8_t)(5 - spread);      /* Amiga: shotanim=5-d5 */

        for (int n = 0; n < 3; n++) {
            int16_t saved_cid = -1;
            GameObject *part = find_free_shot_slot(shot_pool, &saved_cid);
            if (!part) return;

            part->obj.number = OBJ_NBR_BULLET;

            MoveContext ctx;
            move_context_init(&ctx);
            ctx.oldx = x;
            ctx.oldz = z;
            ctx.newx = x + blast_rand_xz_delta(spread);
            ctx.newz = z + blast_rand_xz_delta(spread);
            {
                int16_t ry = blast_rand_s16();
                ctx.newy = y + (((int32_t)ry * (int32_t)spread) >> 3); /* asr.l #3 */
            }
            ctx.objroom = src_room;
            ctx.extlen = 80;
            ctx.awayfromwall = 1;
            ctx.exitfirst = 0;
            ctx.wallbounce = 0;
            ctx.stood_in_top = in_top;
            ctx.thing_height = 10 * 128;
            ctx.step_up_val = 0;
            ctx.step_down_val = 0x1000000;
            ctx.wall_flags = 0;

            if (ctx.objroom && (ctx.newx != ctx.oldx || ctx.newz != ctx.oldz))
                move_object(&ctx, &state->level);

            int16_t new_zone = zone;
            if (ctx.objroom && state->level.data) {
                int zi = level_zone_index_from_room_ptr(&state->level, ctx.objroom);
                if (zi < 0) {
                    int16_t room_zone_word = (int16_t)((ctx.objroom[0] << 8) | ctx.objroom[1]);
                    zi = level_connect_to_zone_index(&state->level, room_zone_word);
                }
                if (zi >= 0 && zi < zone_slots) new_zone = (int16_t)zi;
            }

            int32_t py = ctx.newy;
            if (ctx.objroom) {
                int off = ctx.stood_in_top ? 8 : 0;
                int32_t floor_h = be32(ctx.objroom + 2 + off);
                int32_t roof_h  = be32(ctx.objroom + 6 + off);
                if (py > floor_h) py = floor_h;
                if (py < roof_h)  py = roof_h;
            }

            OBJ_SET_ZONE(part, new_zone);
            part->obj.in_top = ctx.stood_in_top;
            SHOT_SET_ACCYPOS(*part, py);
            obj_sw(part->raw + 4, (int16_t)(py >> 7));
            SHOT_STATUS(*part) = 1;
            SHOT_SIZE(*part) = 2;                /* RockPop */
            SHOT_ANIM(*part) = (uint8_t)start_anim;
            SHOT_SET_ANIM_ACCUM(*part, SHOT_POP_FIRST_FRAME_PENDING);
            SHOT_SET_LIFE(*part, 0);
            part->raw[14] = 0x20;
            part->raw[15] = 0x20;
            if (bullet_pop_tables[2]) {
                const BulletAnimFrame *pf = &bullet_pop_tables[2][(uint8_t)start_anim];
                if (pf->width >= 0) {
                    part->raw[6] = (uint8_t)pf->width;
                    part->raw[7] = (uint8_t)pf->height;
                    obj_sw(part->raw + 8, pf->vect_num);
                    obj_sw(part->raw + 10, pf->frame_num);
                }
            }
            part->obj.worry = 127;

            if (saved_cid >= 0 && state->level.object_points &&
                saved_cid < state->level.num_object_points) {
                uint8_t *pt = state->level.object_points + (uint32_t)saved_cid * 8u;
                obj_sl(pt,     (int32_t)ctx.newx << 16);
                obj_sl(pt + 4, (int32_t)ctx.newz << 16);

                if (state->level.prev_object_points) {
                    uint8_t *prev_pt = state->level.prev_object_points + (uint32_t)saved_cid * 8u;
                    obj_sl(prev_pt,     (int32_t)ctx.newx << 16);
                    obj_sl(prev_pt + 4, (int32_t)ctx.newz << 16);
                }
            }
        }
    }
}

static bool compute_blast_can_hit_obj_type(int8_t obj_type)
{
    switch (obj_type) {
    case OBJ_NBR_ALIEN:
    case OBJ_NBR_PLR1:
    case OBJ_NBR_ROBOT:
    case OBJ_NBR_BIG_NASTY:
    case OBJ_NBR_FLYING_NASTY:
    case OBJ_NBR_BARREL:
    case OBJ_NBR_PLR2:
    case OBJ_NBR_MARINE:
    case OBJ_NBR_WORM:
    case OBJ_NBR_HUGE_RED_THING:
    case OBJ_NBR_SMALL_RED_THING:
    case OBJ_NBR_TREE:
    case OBJ_NBR_EYEBALL:
    case OBJ_NBR_TOUGH_MARINE:
    case OBJ_NBR_FLAME_MARINE:
    case OBJ_NBR_GAS_PIPE:
        return true;
    default:
        return false;
    }
}

/* Amiga ComputeBlast distance approximation:
 * sqrt(dx*dx + dz*dz) via 3 Newton refinements from 2^(highest_bit/2). */
static int16_t compute_blast_dist_sqrt(uint32_t sum_sq)
{
    /* The original signed sum treats the wrapped (-32768,-32768) case
     * as nonpositive. All other squared word differences fit here. */
    if (!sum_sq || sum_sq>INT32_MAX) return 0;

#ifdef AB3D_AMIGA
    int32_t guess=1u<<((31u-(unsigned)__builtin_clz(sum_sq))>>1);
#else
    int32_t guess=1;
    for (int bit=30;bit>=0;--bit) {
        if (sum_sq&(1u<<bit)) {
            guess=1<<(bit>>1);
            break;
        }
    }
#endif
    for(int i=0;i<3;++i) {
        /* After the initial power-of-two estimate the guess is at most
         * 49152. Its unsigned square fits 32 bits, and the difference
         * from the original signed sum fits a signed longword. */
        int32_t difference=(int32_t)((uint32_t)guess*(uint32_t)guess-sum_sq);
        guess-=(difference>>1)/guess;
        if(guess<=0)guess=1;
    }
    if(guess>32767)guess=32767;
    return (int16_t)guess;
}

#define BLAST_IMPACT_BASE_MAG 36
#define BLAST_IMPACT_MAX_ABS  64
#define BLAST_LOS_BYPASS_DIST 24

static inline int16_t clamp_blast_impact_component(int32_t v)
{
    if (v > BLAST_IMPACT_MAX_ABS) return (int16_t)BLAST_IMPACT_MAX_ABS;
    if (v < -BLAST_IMPACT_MAX_ABS) return (int16_t)-BLAST_IMPACT_MAX_ABS;
    return (int16_t)v;
}

static inline uint8_t damage_accumulate_u8(uint8_t current, int32_t add)
{
    if (add <= 0) return current;
    return (uint8_t)(current + (uint8_t)add); /* Amiga add.b wrap */
}

static void compute_blast_apply_target(GameState *state,
                                       const uint8_t *from_room,
                                       int zone_slots,
                                       int16_t viewer_x, int16_t viewer_z, int16_t viewer_y,
                                       int8_t in_top,
                                       int16_t max_damage,
                                       int16_t target_x, int16_t target_z, int16_t target_y,
                                       int16_t target_zone, int8_t target_in_top,
                                       int16_t target_radius,
                                       GameObject *target_obj,
                                       int target_obj_index,
                                       int target_player_num)
{
    int16_t dx=(int16_t)(target_x-viewer_x),dz=(int16_t)(target_z-viewer_z);
    uint32_t sum_sq=(uint32_t)((int32_t)dx*dx)+(uint32_t)((int32_t)dz*dz);
    if(target_radius<0)target_radius=0;
    int32_t limit=(int32_t)target_radius+287;
    /* A bucket above 31 always misses. Each Newton step stays at or
     * above floor(sqrt(sum_sq)), so a squared lower bound can reject
     * distant targets before the divisions and room lookup. */
    if(limit<32767 && sum_sq<=INT32_MAX &&
       sum_sq>=(uint32_t)(limit+1)*(uint32_t)(limit+1))return;

    int tgt_zone = level_connect_to_zone_index(&state->level, target_zone);
    if (tgt_zone < 0 && target_zone >= 0 && target_zone < zone_slots)
        tgt_zone = target_zone;
    if (tgt_zone < 0 || tgt_zone >= zone_slots) return;

    int32_t tgt_off = (int32_t)be32(state->level.zone_adds + (uint32_t)tgt_zone * 4u);
    if (tgt_off < 0) return;
    const uint8_t *to_room = state->level.data + tgt_off;

    int16_t dist = compute_blast_dist_sqrt(sum_sq);

    /* Treat the target as a cylinder: blast reaches the collision edge, not just center point. */
    int16_t effective_dist = (int16_t)(dist - target_radius);
    if (effective_dist < 0) effective_dist = 0;

    /* The original ComputeBlast falloff rejects these targets regardless of
     * visibility. Apply that same range check before traversing room portals. */
    int16_t dist_bucket = (int16_t)(effective_dist >> 3);
    dist_bucket = (int16_t)(dist_bucket - 4);
    if (dist_bucket < 0) dist_bucket = 0;
    if (dist_bucket > 31) return;

    int16_t to_zone_id = (int16_t)((to_room[0] << 8) | to_room[1]);
    /* Very close overlaps are allowed even when LOS is flaky at portal seams/edge cases. */
    if (effective_dist > BLAST_LOS_BYPASS_DIST) {
        uint8_t vis = can_it_be_seen(&state->level,
                                     from_room, to_room, to_zone_id,
                                     viewer_x, viewer_z, viewer_y,
                                     target_x, target_z, target_y,
                                     in_top, target_in_top, 1);
        if (!vis) return;
    }

    int16_t atten = (int16_t)(32 - dist_bucket);
    int32_t damage = ((int32_t)max_damage * (int32_t)atten) >> 5;
    if (damage > max_damage) damage = max_damage;
    if (damage < 1) {
        bool huge_red_center_falloff = (target_obj && target_obj->obj.number == OBJ_NBR_HUGE_RED_THING);
        if (!huge_red_center_falloff) {
            damage = 1;
        }
    }

    if (target_player_num == 1 || target_player_num == 2) {
        player_add_damage(state, target_player_num, (int)damage);
        if (target_player_num == 1) state->hitcol = 0xF00;
        else state->hitcol2 = 0xF00;
        audio_play_sample(19, amiga_noisevol_to_pc(PLAYER_PAIN_NOISEVOL));
    } else if (target_obj && enemy_corpse_original_type(target_obj) < 0) {
        if (damage > 0) {
            target_obj->raw[19] = damage_accumulate_u8(target_obj->raw[19], damage);
            if (target_obj_index >= 0 && target_obj_index < MAX_OBJECTS) {
                explosion_damage_flag[target_obj_index] = 1;
            }
        }
    }

    /* Keep blast knockback in a sane range:
     * directional unit vector scaled by attenuated magnitude.
     * This keeps explosion gib force around "gunshot + 150%" territory
     * instead of huge distance-driven spikes. */
    int32_t push_mag = ((int32_t)atten * BLAST_IMPACT_BASE_MAG + 16) >> 5;
    if (push_mag < 1) push_mag = 1;
    int32_t impact_x = 0;
    int32_t impact_z = 0;
    if (dist > 0) {
        impact_x = ((int32_t)dx * push_mag) / (int32_t)dist;
        impact_z = ((int32_t)dz * push_mag) / (int32_t)dist;
    }
    int16_t impact_x_clamped = clamp_blast_impact_component(impact_x);
    int16_t impact_z_clamped = clamp_blast_impact_component(impact_z);
    if ((int32_t)impact_x_clamped != impact_x || (int32_t)impact_z_clamped != impact_z) {
        printf("[BLAST-IMPACT] clamp obj=%d type=%d raw=(%ld,%ld) clamped=(%d,%d) dist=%d atten=%d\n",
               target_obj_index,
               target_obj ? (int)target_obj->obj.number : -1,
               (long)impact_x, (long)impact_z,
               (int)impact_x_clamped, (int)impact_z_clamped,
               (int)dist, (int)atten);
    }
    if (target_obj) {
        NASTY_SET_IMPACTX(target_obj, impact_x_clamped);
        NASTY_SET_IMPACTZ(target_obj, impact_z_clamped);
        int corpse_type = enemy_corpse_original_type(target_obj);
        if (corpse_type >= 0 && damage > 0)
            enemy_gib_corpse(target_obj, state, corpse_type, damage);
    }
}

/* -----------------------------------------------------------------------
 * Utility: compute blast damage + visual blast particles
 *
 * Translated from Anims.s ComputeBlast.
 * ----------------------------------------------------------------------- */
void compute_blast(GameState *state, int32_t x, int32_t z, int32_t y,
                   int16_t max_damage, int16_t zone, int8_t in_top)
{
    if (!state || !state->level.object_data) return;
    if (max_damage <= 0) return;

    int zone_slots = level_zone_slot_count(&state->level);
    int src_zone = level_connect_to_zone_index(&state->level, zone);
    if (src_zone < 0 && zone >= 0 && zone < zone_slots) src_zone = zone;
    if (src_zone < 0 || src_zone >= zone_slots ||
        !state->level.zone_adds || !state->level.data) {
        spawn_blast_particles(state, (int16_t)x, (int16_t)z, ((int32_t)((int16_t)(y >> 7))) << 7, zone, in_top);
        return;
    }

    level_blast_light_flash(&state->level,src_zone,max_damage);

    int16_t viewer_x = (int16_t)x;
    int16_t viewer_z = (int16_t)z;
    int16_t viewer_y = (int16_t)(y >> 7);
    int32_t src_off = (int32_t)be32(state->level.zone_adds + (uint32_t)src_zone * 4u);
    if (src_off < 0) {
        spawn_blast_particles(state, viewer_x, viewer_z, ((int32_t)viewer_y) << 7, zone, in_top);
        return;
    }
    const uint8_t *from_room = state->level.data + src_off;
    GameObject *plr1_obj = (GameObject *)state->level.plr1_obj;
    GameObject *plr2_obj = (GameObject *)state->level.plr2_obj;
    bool plr1_in_list = false;
    bool plr2_in_list = false;

    for (int obj_index = 0;; obj_index++) {
        GameObject *obj = get_object(&state->level, obj_index);
        if (!obj || OBJ_CID(obj) < 0) break;
        if (OBJ_ZONE(obj) < 0) continue;
        int corpse_type = enemy_corpse_original_type(obj);
        if (corpse_type < 0 && !compute_blast_can_hit_obj_type(obj->obj.number)) continue;

        if (obj == plr1_obj) plr1_in_list = true;
        if (obj == plr2_obj) plr2_in_list = true;

        int16_t target_x, target_z;
        get_object_pos(&state->level, (int)OBJ_CID(obj), &target_x, &target_z);
        int16_t target_y = obj_w(obj->raw + 4);

        int16_t target_radius = 40;
        int target_type = corpse_type >= 0 ? corpse_type : obj->obj.number;
        if (target_type >= 0 && target_type < 21)
            target_radius = col_box_table[target_type].width;
        if (obj->obj.number == OBJ_NBR_HUGE_RED_THING) {
            /* BigRedThing.s ComputeBlast falloff uses center-point distance.
             * Edge-radius splash makes the level-15 boss die much faster than Amiga. */
            target_radius = 0;
        }
        int target_player_num = 0;
        if (obj->obj.number == OBJ_NBR_PLR1) target_player_num = 1;
        else if (obj->obj.number == OBJ_NBR_PLR2) target_player_num = 2;

        compute_blast_apply_target(state,
                                   from_room, zone_slots,
                                   viewer_x, viewer_z, viewer_y, in_top,
                                   max_damage,
                                   target_x, target_z, target_y,
                                   OBJ_ZONE(obj), obj->obj.in_top,
                                   target_radius,
                                   obj, obj_index, target_player_num);
    }

    /* Some level builds keep player objects outside the contiguous object list
     * that compute_blast scans (terminated by cid < 0). Ensure players still
     * participate in splash filtering/damage even in that layout. */
    if (!plr1_in_list && state->plr1.zone >= 0) {
        int16_t py = (int16_t)((state->plr1.p_yoff + state->plr1.s_height / 2) >> 7);
        int16_t pr = col_box_table[OBJ_NBR_PLR1].width;
        compute_blast_apply_target(state,
                                   from_room, zone_slots,
                                   viewer_x, viewer_z, viewer_y, in_top,
                                   max_damage,
                                   (int16_t)(state->plr1.xoff >> 16),
                                   (int16_t)(state->plr1.zoff >> 16),
                                   py,
                                   state->plr1.zone,
                                   state->plr1.stood_in_top ? 1 : 0,
                                   pr,
                                   plr1_obj, -1, 1);
    }

    if (state->mode != MODE_SINGLE &&
        !plr2_in_list && state->plr2.zone >= 0) {
        int16_t py = (int16_t)((state->plr2.p_yoff + state->plr2.s_height / 2) >> 7);
        int16_t pr = col_box_table[OBJ_NBR_PLR2].width;
        compute_blast_apply_target(state,
                                   from_room, zone_slots,
                                   viewer_x, viewer_z, viewer_y, in_top,
                                   max_damage,
                                   (int16_t)(state->plr2.xoff >> 16),
                                   (int16_t)(state->plr2.zoff >> 16),
                                   py,
                                   state->plr2.zone,
                                   state->plr2.stood_in_top ? 1 : 0,
                                   pr,
                                   plr2_obj, -1, 2);
    }

    spawn_blast_particles(state, viewer_x, viewer_z, ((int32_t)viewer_y) << 7, zone, in_top);
}

/* -----------------------------------------------------------------------
 * Explosion animation (visual only; damage is compute_blast).
 * Progress with the same Amiga sprite cadence used by bullet pop frames.
 * ----------------------------------------------------------------------- */
void explosion_spawn(GameState *state, int16_t x, int16_t z, int16_t zone, int8_t in_top, int32_t y_floor,
                    int8_t size_scale, int8_t anim_rate)
{
    if (state->num_explosions >= MAX_EXPLOSIONS) return;
    if (size_scale <= 0) size_scale = 100;
    if (anim_rate <= 0) anim_rate = 100;
    int i = state->num_explosions++;
    state->explosions[i].x = x;
    state->explosions[i].z = z;
    state->explosions[i].zone = zone;
    state->explosions[i].in_top = in_top;
    state->explosions[i].y_floor = y_floor;
    state->explosions[i].frame = 0;
    state->explosions[i].frame_frac = 0;
    state->explosions[i].size_scale = size_scale;
    state->explosions[i].anim_rate = anim_rate;
    /* 0..3 tick delay so particles don't all animate in lockstep */
    state->explosions[i].start_delay = (int8_t)(rand() & 3);
}

/* anim_rate is percentage of one frame per SPRITE_ANIM_FRAME_STEP_VBLANKS. */
void explosion_advance(GameState *state)
{
    int n = state->num_explosions;
    int ticks = (int)state->temp_frames;
    if (ticks < 1) ticks = 1;
    for (int i = 0; i < n; i++) {
        int ticks_left = ticks;
        if (state->explosions[i].start_delay > 0) {
            int delay = (int)state->explosions[i].start_delay;
            if (ticks_left >= delay) {
                ticks_left -= delay;
                state->explosions[i].start_delay = 0;
            } else {
                state->explosions[i].start_delay = (int8_t)(delay - ticks_left);
                ticks_left = 0;
            }
        }
        if (ticks_left > 0) {
            int rate = (int)state->explosions[i].anim_rate;
            if (rate <= 0) rate = 100;
            int frame_threshold = 100 * SPRITE_ANIM_FRAME_STEP_VBLANKS;
            int frac = (int)state->explosions[i].frame_frac + (rate * ticks_left);
            while (frac >= frame_threshold) {
                state->explosions[i].frame = (int8_t)(state->explosions[i].frame + 1);
                frac -= frame_threshold;
            }
            state->explosions[i].frame_frac = (int16_t)frac;
        }
        if ((int)state->explosions[i].frame >= 9) {
            /* Remove: shift down */
            n--;
            for (int j = i; j < n; j++)
                state->explosions[j] = state->explosions[j + 1];
            state->num_explosions = n;
            i--;
        }
    }
}

/* -----------------------------------------------------------------------
 * Utility: pickup distance check
 *
 * Returns 1 if player is close enough to pick up the object.
 * ----------------------------------------------------------------------- */
int pickup_distance_check(GameObject *obj, GameState *state, int player_num)
{
    PlayerState *plr = (player_num == 1) ? &state->plr1 : &state->plr2;

    int16_t obj_zone = OBJ_ZONE(obj);
    if (obj_zone < 0 || plr->zone != obj_zone) {
        return 0;
    }
    if ((plr->stood_in_top != 0) != (obj->obj.in_top != 0)) {
        return 0;
    }

    int16_t cid = OBJ_CID(obj);
    if (cid < 0 || !state->level.object_points ||
        cid >= state->level.num_object_points) {
        return 0;
    }

    int16_t ox, oz;
    get_object_pos(&state->level, (int)cid, &ox, &oz);

    int32_t dx = (plr->xoff >> 16) - ox;
    int32_t dz = (plr->zoff >> 16) - oz;
    int32_t dist_sq = dx * dx + dz * dz;
    if (dist_sq >= PICKUP_DISTANCE_SQ) {
        return 0;
    }

    int16_t pickup_half_height = 20;
    int obj_type = (int8_t)obj->obj.number;
    if (obj_type >= 0 && obj_type < 21) {
        pickup_half_height = col_box_table[obj_type].half_height;
    }

    int16_t obj_y = obj_w(obj->raw + 4);
    int16_t obj_bot = obj_y - pickup_half_height;
    int16_t obj_top = obj_y + pickup_half_height;

    int16_t plr_bot = (int16_t)(plr->yoff >> 7);
    int16_t plr_top = (int16_t)((plr->yoff + plr->height) >> 7);
    if (plr_top < plr_bot) {
        int16_t tmp = plr_top;
        plr_top = plr_bot;
        plr_bot = tmp;
    }

    if (plr_top < obj_bot || plr_bot > obj_top) {
        return 0;
    }

    return 1;
}

/* -----------------------------------------------------------------------
 * USEPLR1 / USEPLR2 - Update player object data for rendering
 *
 * Translated from AB3DI.s USEPLR1 (line ~2302-2537).
 * Copies player state into the player's GameObject in ObjectData.
 * ----------------------------------------------------------------------- */
void use_player1(GameState *state)
{
    if (!state->level.plr1_obj) return;

    GameObject *plr_obj = (GameObject*)state->level.plr1_obj;
    /* AB3DI main loop forces player object types each tick (#5 / #11). */
    plr_obj->obj.number = OBJ_NBR_PLR1;

    /* Update position in ObjectPoints */
    if (state->level.object_points) {
        int idx = (int)OBJ_CID(plr_obj);
        if (idx >= 0 && idx < state->level.num_object_points) {
            uint8_t *pts = state->level.object_points + idx * 8;
            obj_sl(pts, state->plr1.xoff);
            obj_sl(pts + 4, state->plr1.zoff);
        }
    }

    /* Update zone */
    OBJ_SET_ZONE(plr_obj, state->plr1.zone);

    /* Update objInTop */
    plr_obj->obj.in_top = state->plr1.stood_in_top;

    /* Damage flash + pain sound (AB3DI.s lines 2323-2348) */
    uint8_t damage = (uint8_t)plr_obj->raw[19];
    if (damage != 0u) {
        state->plr1.energy -= (int16_t)damage;
        NASTY_DAMAGE(*plr_obj) = 0;
        state->hitcol = 0xF00; /* Red flash */
        audio_play_sample(19, amiga_noisevol_to_pc(PLAYER_PAIN_NOISEVOL));
    }

    /* Amiga USEPLR1 does move.b PLR1_energy+1,numlives(a0):
     * +1 is byte-addressing of the word (low byte), not arithmetic +1. */
    NASTY_LIVES(*plr_obj) = (int8_t)state->plr1.energy;

    /* Zone brightness (AB3DI.s lines 2358-2366) */
    if (state->plr1.zone >= 0) {
        int16_t zb = level_get_zone_brightness(&state->level, state->plr1.zone,
                                                state->plr1.stood_in_top ? 1 : 0);
        plr_obj->raw[2] = (uint8_t)(zb >> 8);
        plr_obj->raw[3] = (uint8_t)(zb);
    }

    /* Y position: (yoff + height/2) >> 7 (AB3DI.s line 2368) */
    int32_t plr_y = (state->plr1.p_yoff + state->plr1.s_height / 2) >> 7;
    plr_obj->raw[4] = (uint8_t)(plr_y >> 8);
    plr_obj->raw[5] = (uint8_t)(plr_y);

    /* ViewpointToDraw for PLR2 looking at PLR1 (AB3DI.s line 2370) */
    /* This sets the animation frame for how PLR1 looks from PLR2's perspective.
     * Rendering-only but the angle calc is game logic. */
    int16_t frame = viewpoint_to_draw(
        (int16_t)(state->plr2.xoff >> 16), (int16_t)(state->plr2.zoff >> 16),
        (int16_t)(state->plr1.xoff >> 16), (int16_t)(state->plr1.zoff >> 16),
        (int16_t)(state->plr1.angpos * 2));

    /* Facing (AB3DI.s lines 2407-2416) */
    plr_obj->raw[8] = (uint8_t)(state->plr1.angpos >> 8);
    plr_obj->raw[9] = (uint8_t)(state->plr1.angpos);

    /* Animation frame with head bob + viewpoint (AB3DI.s line 2418) */
    int16_t anim = (int16_t)(frame + state->plr1.bob_frame);
    plr_obj->raw[10] = (uint8_t)(anim >> 8);
    plr_obj->raw[11] = (uint8_t)(anim);

    /* Graphic room = -1 (AB3DI.s line 2420) */
    OBJ_SET_GROOM(plr_obj, -1);
}

void use_player2(GameState *state)
{
    if (!state->level.plr2_obj) return;

    GameObject *plr_obj = (GameObject*)state->level.plr2_obj;
    plr_obj->obj.number = OBJ_NBR_PLR2;

    if (state->level.object_points) {
        int idx = (int)OBJ_CID(plr_obj);
        if (idx >= 0 && idx < state->level.num_object_points) {
            uint8_t *pts = state->level.object_points + idx * 8;
            obj_sl(pts, state->plr2.xoff);
            obj_sl(pts + 4, state->plr2.zoff);
        }
    }

    OBJ_SET_ZONE(plr_obj, state->plr2.zone);
    plr_obj->obj.in_top = state->plr2.stood_in_top;

    uint8_t damage = (uint8_t)plr_obj->raw[19];
    if (damage != 0u) {
        state->plr2.energy -= (int16_t)damage;
        NASTY_DAMAGE(*plr_obj) = 0;
        state->hitcol2 = 0xF00;
        audio_play_sample(19, amiga_noisevol_to_pc(PLAYER_PAIN_NOISEVOL));
    }

    /* Same low-byte semantics as USEPLR1 above. */
    NASTY_LIVES(*plr_obj) = (int8_t)state->plr2.energy;

    if (state->plr2.zone >= 0) {
        int16_t zb = level_get_zone_brightness(&state->level, state->plr2.zone,
                                                state->plr2.stood_in_top ? 1 : 0);
        plr_obj->raw[2] = (uint8_t)(zb >> 8);
        plr_obj->raw[3] = (uint8_t)(zb);
    }

    int32_t plr_y = (state->plr2.p_yoff + state->plr2.s_height / 2) >> 7;
    plr_obj->raw[4] = (uint8_t)(plr_y >> 8);
    plr_obj->raw[5] = (uint8_t)(plr_y);

    int16_t frame = viewpoint_to_draw(
        (int16_t)(state->plr1.xoff >> 16), (int16_t)(state->plr1.zoff >> 16),
        (int16_t)(state->plr2.xoff >> 16), (int16_t)(state->plr2.zoff >> 16),
        (int16_t)(state->plr2.angpos * 2));

    plr_obj->raw[8] = (uint8_t)(state->plr2.angpos >> 8);
    plr_obj->raw[9] = (uint8_t)(state->plr2.angpos);

    int16_t anim = (int16_t)(frame + state->plr2.bob_frame);
    plr_obj->raw[10] = (uint8_t)(anim >> 8);
    plr_obj->raw[11] = (uint8_t)(anim);

    OBJ_SET_GROOM(plr_obj, -1);
}

/* -----------------------------------------------------------------------
 * CalcPLR1InLine / CalcPLR2InLine
 *
 * Translated from AB3DI.s CalcPLR1InLine (line ~4171-4236).
 *
 * For each object, determine if it's in the player's field of view
 * and calculate its distance. Used by auto-aim and rendering.
 * ----------------------------------------------------------------------- */
static void calc_plr_in_line_for(LevelState *level, const PlayerState *plr,
                                 int8_t *obs_out, int16_t *dists_out)
{
    int16_t sin_val = plr->sinval;
    int16_t cos_val = plr->cosval;
    int16_t plr_x = (int16_t)(plr->xoff >> 16);
    int16_t plr_z = (int16_t)(plr->zoff >> 16);

    int point_count = level->num_object_points;
    if (point_count < 0) point_count = 0;
    if (point_count > MAX_OBJECTS) point_count = MAX_OBJECTS;

    for (int i = 0; i < point_count; i++) {
        GameObject *obj = get_object(level, i);
        if (!obj) break;
        if (OBJ_CID(obj) < 0) break;

        if (OBJ_ZONE(obj) < 0) {
            obs_out[i] = 0;
            dists_out[i] = 0;
            continue;
        }

        /* Amiga CalcPLR1InLine walks ObjectPoints and ObjectData in slot order. */
        const uint8_t *pt = level->object_points + (size_t)i * 8u;
        int16_t ox = obj_w(pt + 0);
        int16_t oz = obj_w(pt + 4);
        int16_t dx = (int16_t)(ox - plr_x);
        int16_t dz = (int16_t)(oz - plr_z);

        int obj_type = (uint8_t)obj->obj.number;
        int16_t box_width = 40;
        if (obj_type >= 0 && obj_type <= 20) {
            box_width = col_box_table[obj_type].width;
        }

        int32_t cross = (int32_t)(((int64_t)dx * cos_val) - ((int64_t)dz * sin_val));
        cross = (int32_t)((uint32_t)cross << 1);
        if (cross <= 0) cross = -cross;
        int16_t perp = (int16_t)(((uint32_t)cross) >> 16);

        int32_t dot = (int32_t)(((int64_t)dx * sin_val) + ((int64_t)dz * cos_val));
        dot = (int32_t)((uint32_t)dot << 2);
        int16_t fwd = (int16_t)(((uint32_t)dot) >> 16);

        int8_t in_line = 0;
        if (fwd > 0) {
            int16_t half_perp = (int16_t)(perp >> 1);
            if (half_perp <= box_width) in_line = -1;
        }

        obs_out[i] = in_line;
        dists_out[i] = fwd;

        /* PlayerShoot reads ObjDists by CID; keep that mapping synced too. */
        {
            int16_t cid = OBJ_CID(obj);
            if (cid >= 0 && cid < MAX_OBJECTS) dists_out[cid] = fwd;
        }
    }
}

void calc_plr1_in_line(GameState *state)
{
    if (!state->level.object_data || !state->level.object_points) return;
    memset(plr1_obs_in_line, 0, sizeof(plr1_obs_in_line));
    memset(plr1_obj_dists, 0, sizeof(plr1_obj_dists));
    calc_plr_in_line_for(&state->level, &state->plr1, plr1_obs_in_line, plr1_obj_dists);
}

void calc_plr2_in_line(GameState *state)
{
    if (!state->level.object_data || !state->level.object_points) return;
    memset(plr2_obs_in_line, 0, sizeof(plr2_obs_in_line));
    memset(plr2_obj_dists, 0, sizeof(plr2_obj_dists));
    calc_plr_in_line_for(&state->level, &state->plr2, plr2_obs_in_line, plr2_obj_dists);
}

