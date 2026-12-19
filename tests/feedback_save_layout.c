/* Historical v7 fixture: wasm32 GameState from 38859d9^:src/game_state.h,
 * before authored draw groups enlarged its embedded LevelState. Generated
 * with the scalar values asserted below; contains no pointers or user data. */
#include "../src/player.c"
#include <assert.h>
#undef printf

int main(void)
{
    static GameState restored, current;
    FullSaveHeader hdr = {0};
    FILE *f = fopen("tests/fixtures/save-v7-before-draw-groups.bin", "rb");
    assert(f);
    hdr.version = 7;
    hdr.game_state_size = 5960;
    assert(player_save_read_game_state(f, &hdr, &restored));
    fclose(f);
    assert(restored.mode == MODE_SINGLE);
    assert(restored.plr1.energy == 87 && restored.plr1.xoff == 123456);
    assert(restored.plr1.zoff == -654321);
    assert(restored.current_level == 11 && restored.max_level == 15);
    assert(restored.running && restored.do_anything && !restored.finished_level);
    assert(restored.energy == 87 && restored.temp_frames == 1);
    assert(restored.key_map[3] == 1 && restored.end_zones[11] == 132);
    assert(restored.enemy_burn_time_left[12] == 75);
    assert(restored.cfg_hud_bars && restored.cfg_run_speed == 130);

    /* v7 saves made after the layout change and new v8 saves both retain
     * their offsets. A short payload must fail rather than partially load. */
    current = restored;
    current.cfg_dos_screen_size = 80;
    current.cfg_mouse_sensitivity = 75;
    for (unsigned version = 7; version <= SAVE_VERSION_FULL; version++) {
        hdr.version = version;
        hdr.game_state_size = sizeof(current);
        f = fopen("build/feedback-tests/save-layout.tmp", "w+b"); assert(f);
        assert(fwrite(&current, 1, sizeof(current), f) == sizeof(current));
        rewind(f);
        assert(player_save_read_game_state(f, &hdr, &restored));
        assert(restored.current_level == 11 && restored.running);
        assert(restored.cfg_dos_screen_size == 80);
        assert(restored.cfg_mouse_sensitivity == 75);
        fclose(f);
    }
    /* v9 saves predating mouse sensitivity may end at the preceding
     * preference, including the old structure's trailing alignment. */
    size_t state_align=_Alignof(GameState);
    size_t prior_size=(offsetof(GameState,cfg_mouse_sensitivity)+state_align-1)/state_align*state_align;
    hdr.version=9;
    hdr.game_state_size=prior_size;
    current.cfg_mouse_sensitivity=0;
    f=fopen("build/feedback-tests/save-layout.tmp","w+b");assert(f);
    assert(fwrite(&current,1,prior_size,f)==prior_size);
    rewind(f);
    assert(player_save_read_game_state(f,&hdr,&restored));
    assert(restored.cfg_dos_screen_size==80 && restored.current_level==11);
    fclose(f);
    current.cfg_mouse_sensitivity=75;
    /* Files saved by the v8 executable before the blast-lighting addition
     * have the same serialized tail at the previous LevelState boundary. */
    size_t align=_Alignof(uint8_t *);
    size_t old_workspace=(offsetof(LevelState,blast_light)+align-1)/align*align;
    size_t added=offsetof(LevelState,workspace)-old_workspace;
    size_t current_tail=offsetof(GameState,current_level),old_tail=current_tail-added;
    size_t old_size=sizeof(current)-added;
    unsigned char legacy[sizeof(GameState)];
    memcpy(legacy,&current,old_tail);
    memcpy(legacy+old_tail,(const unsigned char *)&current+current_tail,sizeof(current)-current_tail);
    for(unsigned version=7;version<=8;++version) {
        hdr.version=version;
        hdr.game_state_size=old_size;
        f=fopen("build/feedback-tests/save-layout.tmp","w+b");assert(f);
        assert(fwrite(legacy,1,old_size,f)==old_size);
        rewind(f);
        assert(player_save_read_game_state(f,&hdr,&restored));
        assert(restored.current_level==11 && restored.running && restored.cfg_dos_screen_size==80);
        assert(restored.enemy_burn_time_left[12]==75 && !level_blast_light_active(&restored.level));
        fclose(f);
    }
    hdr.version=SAVE_VERSION_FULL;
    hdr.game_state_size=sizeof(current);
    f = fopen("build/feedback-tests/save-layout.tmp", "w+b"); assert(f);
    assert(fwrite(&current, 1, sizeof(current) - 1, f) == sizeof(current) - 1);
    rewind(f);
    assert(!player_save_read_game_state(f, &hdr, &restored));
    fclose(f);
    hdr.game_state_size = 1;
    f = fopen("build/feedback-tests/save-layout.tmp", "w+b"); assert(f);
    assert(!player_save_read_game_state(f, &hdr, &restored));
    fclose(f);
    remove("build/feedback-tests/save-layout.tmp");
    puts("Historical v7, pre-flash v7/v8, current v9 and truncated save layout checks passed");
    return 0;
}
