/* Level 3 entry from a crouched previous level and save/restore of both stances. */
#include "player.h"
#include "io.h"
#include "level.h"
#include "math_tables.h"
#include "renderer.h"
#include "sb_decompress.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

void io_make_exe_path(char *out, size_t size, const char *name)
{
    snprintf(out, size, "build/feedback-tests/level-start-%s", name);
}

/* These saves have no explored automap walls. */
void renderer_automap_lock(void) {}
void renderer_automap_unlock(void) {}
uint32_t renderer_automap_seen_key_plus1(uint32_t offset, int16_t x1, int16_t z1,
                                         int16_t x2, int16_t z2)
{
    (void)offset; (void)x1; (void)z1; (void)x2; (void)z2;
    abort();
}
int renderer_get_width(void) { return 320; }
int renderer_get_height(void) { return 200; }

static void load_level_three(LevelState *level)
{
    assert(sb_load_file("amiga/data/levels/level_c/twolev.bin",
                        &level->data, &level->data_byte_count) == 0);
    assert(sb_load_file("amiga/data/levels/level_c/twolev.graph.bin",
                        &level->graphics, &level->graphics_byte_count) == 0);
    assert(level_parse(level) == 0);
}

static void set_crouched(PlayerState *player, int32_t height)
{
    player->ducked = player->p_ducked = 1;
    player->height = player->s_height = player->p_height = height;
    player->s_targheight = PLAYER_CROUCHED;
}

static void check_standing(const PlayerState *player, const LevelState *level)
{
    assert(!player->ducked && !player->p_ducked);
    assert(player->height == PLAYER_HEIGHT && player->p_height == PLAYER_HEIGHT);
    assert(player->s_height == PLAYER_HEIGHT && player->s_targheight == PLAYER_HEIGHT);
    const uint8_t *room = level_get_zone_data_ptr(level, player->zone);
    assert(room);
    int32_t floor = obj_l(room + ZONE_OFF_FLOOR);
    assert(floor - obj_l(room + ZONE_OFF_ROOF) > PLAYER_HEIGHT + 3 * 1024);
    assert(player->yoff == floor - PLAYER_HEIGHT && player->s_yoff == player->yoff);
}

static void check_standing_save(GameState *state, GameState *restored)
{
    player_save_autosave(state);
    assert(player_load_autosave_from_file(restored, 0) == PLAYER_SAVE_LOAD_NEED_LEVEL_RELOAD);
    assert(restored->current_level == 2);
    player_apply_save_payload_after_level_load(restored);
    check_standing(&restored->plr1, &restored->level);
    check_standing(&restored->plr2, &restored->level);
    assert(restored->plr1.energy == 78 && restored->plr1.gun_data[0].ammo == 248);
}

int main(void)
{
    static GameState state, restored;
    math_tables_init();
    game_state_init(&state);
    game_state_init(&restored);
    load_level_three(&state.level);
    load_level_three(&restored.level);

    state.current_level = 2;
    state.plr1.energy = 78;
    state.plr1.gun_data[0].ammo = 248;
    set_crouched(&state.plr1, PLAYER_CROUCHED);
    set_crouched(&state.plr2, PLAYER_CROUCHED);
    player_init_from_level(&state);
    check_standing(&state.plr1, &state.level);
    check_standing(&state.plr2, &state.level);
    check_standing_save(&state, &restored);

    /* Reproduce the old level-start snapshot with standing simulation heights
     * and crouch state carried over from the previous level. */
    PlayerState *players[] = {&state.plr1, &state.plr2};
    for (size_t i = 0; i < sizeof(players) / sizeof(players[0]); i++) {
        players[i]->ducked = players[i]->p_ducked = 1;
        players[i]->height = players[i]->p_height = PLAYER_CROUCHED;
    }
    check_standing_save(&state, &restored);

    /* A real crouched quicksave still restores both a settled and moving stance. */
    set_crouched(&state.plr1, PLAYER_CROUCHED);
    set_crouched(&state.plr2, PLAYER_HEIGHT - 1024);
    player_save_position(&state);
    assert(player_load_save_from_file(&restored) == PLAYER_SAVE_LOAD_NEED_LEVEL_RELOAD);
    player_apply_save_payload_after_level_load(&restored);
    assert(restored.plr1.ducked && restored.plr1.p_ducked &&
           restored.plr1.s_height == PLAYER_CROUCHED && restored.plr1.s_targheight == PLAYER_CROUCHED);
    assert(restored.plr2.ducked && restored.plr2.p_ducked &&
           restored.plr2.s_height == PLAYER_HEIGHT - 1024 && restored.plr2.s_targheight == PLAYER_CROUCHED);

    remove("build/feedback-tests/level-start-autosave.bin");
    remove("build/feedback-tests/level-start-autosave1.bin");
    remove("build/feedback-tests/level-start-savegame.bin");
    puts("PASS: both level 3 spawns stand, new and older autosaves resume standing, crouched quicksave restores both stances");
    return 0;
}
