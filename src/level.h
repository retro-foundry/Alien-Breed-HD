/*
 * Alien Breed 3D I - PC Port
 * level.h - Level data parsing and initialization
 *
 * Translated from: AB3DI.s blag: section (~line 722-848),
 *                  LevelData2.s (InitPlayer, data pointers)
 *
 * Level data comes in three files:
 *   disk/levels/level_X/twolev.bin        - Level geometry & objects
 *   disk/levels/level_X/twolev.graph.bin  - Zone graphics data
 *   disk/levels/level_X/twolev.clips      - Clip/visibility data
 *
 * All three are LHA-compressed in the original. The raw data has a
 * specific header format with offsets to sub-structures.
 */

#ifndef LEVEL_H
#define LEVEL_H

#include "game_state.h"

/* Apply a validated optional setup atomically; invalid data leaves state intact. */
int level_apply_setup(LevelState *level, const uint8_t *bytes, size_t length,
                      int16_t original_exit, int16_t *out_exit);

/* Door alignment is derived from the original graphics at level load, so
 * restoring live graphics and controller bytes from a save retains it. */
static inline uint32_t level_door_wall_texture_base(const LevelState *level, uint32_t wall_index)
{
    const uint8_t *entry = level->door_wall_list + (size_t)wall_index * 10u;
    uint32_t base = (uint32_t)obj_l(entry + 6);
    if (level->door_wall_textures) {
        const DoorWallTextureInfo *texture = &level->door_wall_textures[wall_index];
        if (texture->aligned_base != texture->source_base && texture->source_base == base &&
            texture->graphic == (uint32_t)obj_l(entry + 2))
            return texture->aligned_base;
    }
    return base;
}

static inline int level_same_draw_room(const LevelState *level, int a, int b)
{
    if (a < 0 || b < 0) return 0;
    int ga = (level && a < level->draw_group_count) ? level->draw_groups[a] : a;
    int gb = (level && b < level->draw_group_count) ? level->draw_groups[b] : b;
    return ga == gb;
}

/*
 * Zone info returned by level_get_zone_info (big-endian reads from level data).
 */
typedef struct {
    int16_t zone_id;
    int32_t floor_y;
    int32_t roof_y;
    int32_t upper_floor_y;
    int32_t upper_roof_y;
    int32_t water_y;
    int16_t brightness;
    int16_t upper_brightness;
    int16_t tel_zone;
    int16_t tel_x;
    int16_t tel_z;
} ZoneInfo;

/*
 * Return a copy of *z with byte order of all multi-byte fields swapped. Use when
 * a ZoneInfo was filled from raw big-endian bytes and you need host order, or vice versa.
 * If z is NULL, returns a zeroed ZoneInfo.
 */
ZoneInfo zone_info_swap_endianness(const ZoneInfo *z);

/*
 * Fill *out with zone data for the given zone_id. Returns 0 on success, -1 if
 * zone_id is out of range or level has no zone_adds/data.
 */
int level_get_zone_info(const LevelState *level, int16_t zone_id, ZoneInfo *out);

/*
 * Return a pointer to the zone data block for zone_id (writable), or NULL if
 * invalid. Use this when updating zone data (e.g. door roof) so the address
 * comes from the same lookup as validation.
 */
uint8_t *level_get_zone_data_ptr(const LevelState *level, int16_t zone_id);

/*
 * Get current brightness for a zone (lower or upper floor). Reads from level zone data and
 * applies animated brightness (pulse/flicker/fire) using level->bright_anim_values. No allocation.
 * use_upper: 0 = lower floor (ZONE_OFF_BRIGHTNESS), 1 = upper floor (ZONE_OFF_UPPER_BRIGHT).
 * Returns brightness value (0-15 for animated; raw word for static), or 0 if invalid.
 */
int16_t level_get_zone_brightness(const LevelState *level, int16_t zone_id, int use_upper);

/*
 * Get per-point brightness (pointBrights table) for a rotated level point.
 * use_upper: 0 = lower word at +0, 1 = upper word at +2.
 * Applies animated brightness encoding used by Amiga pointBrights entries.
 * Selectors 1..3 use live animations; 4..15 blend toward the original table's
 * unmodified zero entries. A negative base byte bypasses animation.
 * Returns 0 if point table is unavailable or point_id is out of range.
 */
int16_t level_get_point_brightness(const LevelState *level, int16_t point_id, int use_upper);

/*
 * Set the zone roof Y (big-endian long at ZONE_OFF_ROOF). Returns 0 on success, -1 if invalid.
 */
int level_set_zone_roof(LevelState *level, int16_t zone_id, int32_t roof_y);

/*
 * Set the zone floor Y (big-endian long at ZONE_OFF_FLOOR). Returns 0 on success, -1 if invalid.
 */
int level_set_zone_floor(LevelState *level, int16_t zone_id, int32_t floor_y);

/*
 * Set the zone water Y (big-endian long at ZONE_OFF_WATER). Returns 0 on success, -1 if invalid.
 */
int level_set_zone_water(LevelState *level, int16_t zone_id, int32_t water_y);

/*
 * Number of zone entries available in the zone_adds table.
 * Usually equals num_zones, but real Amiga levels can have an extra slot.
 */
int level_zone_slot_count(const LevelState *level);

/*
 * Return 1 when zone_id has a usable upper section (valid upper height range
 * and valid upper graphics stream when graph tables are present), else 0.
 * Accepts either a zone slot index or a file-zone id/connect value.
 */
int level_zone_has_upper_layer(const LevelState *level, int16_t zone_id);

/*
 * Map floor-line connect value (zone id/index from file) to a zone_adds slot index.
 * Returns index in range 0..level_zone_slot_count()-1, or -1 if invalid/unresolvable.
 */
int level_connect_to_zone_index(const LevelState *level, int16_t connect);

/*
 * Resolve zone_adds slot index from an absolute room pointer/offset into level->data.
 * Returns index in range 0..level_zone_slot_count()-1, or -1 if unresolved.
 */
int level_zone_index_from_room_ptr(const LevelState *level, const uint8_t *room_ptr);
int level_zone_index_from_room_offset(const LevelState *level, int32_t room_offset);

/*
 * Find which zone contains world point (x,z). hint_zone is optional and tested first.
 * Returns index in range 0..level_zone_slot_count()-1, or -1 if no containing zone is found.
 */
int level_find_zone_for_point(const LevelState *level, int32_t x, int32_t z, int16_t hint_zone);

/*
 * Log each zone's offset, id, floor, roof, brightness to stdout (for periodic debug output).
 */
void level_log_zones(const LevelState *level);

/*
 * Log the viewing player's current zone index, decoded zone data block, and parsed
 * lower/upper graphics polygon streams (walls/floors/roofs/objects). Intended for debug.
 */
void level_log_player_zone_full(const GameState *state);
/*
 * Log one specific zone index with decoded zone data block and parsed lower/upper
 * graphics polygon streams (walls/floors/roofs/objects). Intended for debug.
 * label may be NULL; when provided it is included in the dump header.
 */
void level_log_zone_full(const LevelState *level, int16_t zone_id, const char *label);

/*
 * Parse loaded level data and resolve all internal pointers.
 *
 * Translated from AB3DI.s blag: section.
 *
 * Level data header (twolev.bin):
 *   Word  0: PLR1 start X
 *   Word  1: PLR1 start Z
 *   Word  2: PLR1 start zone
 *   Word  3: PLR2 start X
 *   Word  4: PLR2 start Z
 *   Word  5: PLR2 start zone
 *   Word  6: unused
 *   Word  7: Number of points
 *   Word  8: unused
 *   Word  9: unused
 *   Word 10: Number of object points
 *   Long 11: Offset to points
 *   Long 13: Offset to floor lines
 *   Long 15: Offset to object data
 *   Long 17: Offset to player shot data
 *   Long 19: Offset to nasty shot data
 *   Long 21: Offset to object points
 *   Long 23: Offset to player 1 object
 *   Long 25: Offset to player 2 object
 *   Word 16: Number of zones (in graphics data)
 *
 * Graphics data header (twolev.graph.bin):
 *   Long  0: Offset to door data
 *   Long  1: Offset to lift data
 *   Long  2: Offset to switch data
 *   Long  3: Offset to zone graph adds
 *   Then: zone offset table (one long per zone)
 */
int level_parse(LevelState *level);

/* Header +14 stores the last point index. AB3DI.s derives pointBrights as
 * Points + 4 + index*4, so the actual point count includes that final point. */
int level_point_count(const LevelState *level);

/* Anims.s Flash, with a fixed VBlank lifetime independent of presentation. */
void level_blast_light_advance(LevelState *level, int ticks);
void level_blast_light_flash(LevelState *level, int zone, int force);
static inline bool level_blast_light_active(const LevelState *level)
{
    return level->blast_light[0].active || level->blast_light[1].active;
}


/*
 * Assign clip data to zone graph lists.
 * Translated from AB3DI.s assignclips loop (~line 812-843).
 */
void level_assign_clips(LevelState *level, int16_t num_zones);

/* Reserved load-time compatibility hook. Currently no level buffers are patched. */
void level_apply_level_specific_fixes(LevelState *level, int16_t level_num);

/* Resolve a view's authored ListOfGraphRooms, repairing known data omissions
 * into caller-owned storage. The returned list lives until scratch is reused. */
const uint8_t *level_view_graph_rooms(const LevelState *level, int16_t level_num,
                                     int16_t viewer_zone, const uint8_t *authored,
                                     uint8_t *scratch, size_t scratch_size);

#endif /* LEVEL_H */
