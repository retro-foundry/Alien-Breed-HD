#include "platform_dos.h"
#include <SDL.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <dpmi.h>
#include <crt0.h>
#include <unistd.h>
#include "assets_dos.h"
#include "game_loop.h"
#include "control_loop.h"
#include "game_data.h"
#include "level.h"
#include "audio.h"
#include "cd_music.h"
#include "player.h"
#include "renderer_alloc.h"
#include "renderer_fixed.h"
#include "display.h"
#include "renderer.h"
#include "settings.h"
#include "logging.h"
int dos_benchmark_frames;
int dos_capture_next_frame;
int dos_check_enabled;
int dos_screen_size_check_enabled;
int dos_frontend_check_enabled;
int dos_fixed_test_ticks;
int dos_force_vga;
static int stack[16],depth;
static Uint64 last,cost[DOS_BUCKETS];
static unsigned frames;
static Uint64 frame_start,frame_total,frame_times[1024];
/* Original floor/bump/smooth/water files each occupy one 64 KiB bank. Keep
 * those four resident banks in conventional RAM instead of wasting that RAM
 * while exhausting the much smaller XMS heap of a 4 MB DOS machine. */
static unsigned char *asset_banks;
static int asset_bank_selector=-1;
static unsigned asset_bank_mask;
static unsigned scene_mask,scene_offset[4],scene_size[4];

static void dos_console_write(const char *message)
{
    __dpmi_regs regs = {0};
    for (const unsigned char *p = (const unsigned char *)message; *p; ++p) {
        if (*p == '\n') {
            regs.x.ax = 0x0e0d; regs.x.bx = 7;
            __dpmi_int(0x10, &regs);
        }
        regs.x.ax = 0x0e00 | *p; regs.x.bx = 7;
        __dpmi_int(0x10, &regs);
    }
}

void dos_show_fatal_error(const char *message)
{
    /* SDL restores the video mode and releases the Sound Blaster IRQ first.
     * Direct console output stays visible even when stdout/stderr are files. */
    if (SDL_WasInit(0)) SDL_Quit();
    __dpmi_regs regs = {0};
    regs.h.ah = 0x0f;
    __dpmi_int(0x10, &regs);
    if ((regs.h.al & 0x7f) != 3) {
        regs.x.ax = 3;
        __dpmi_int(0x10, &regs);
    }
    regs.x.ax = 0x0500;
    __dpmi_int(0x10, &regs);
    dos_console_write("\nAlien Breed 3D - Fatal error\n");
    dos_console_write(message);
    dos_console_write(ab3d_log_file_ready() ?
        "\nSee AB3D.LOG and STARTUP.LOG in the game directory for details.\n" :
        "\nCheck STARTUP.LOG for launcher diagnostics.\n");
}

static void ensure_asset_banks(void)
{
    if(asset_banks)return;
    int segment=__dpmi_allocate_dos_memory(20480,&asset_bank_selector);
    if(segment<0){ab3d_fatal("DOS needs 320 KiB free conventional RAM for resident texture banks");}
    asset_banks=(unsigned char *)(__djgpp_conventional_base+(unsigned long)segment*16u);
}
static void release_unused_banks(void)
{
    if(asset_banks && !asset_bank_mask && !scene_mask) {
        __dpmi_free_dos_memory(asset_bank_selector);asset_bank_selector=-1;asset_banks=NULL;
    }
}
void *dos_shared_asset_alloc(size_t size)
{
    if(!size || size>65536u){ab3d_fatal("DOS shared bank size %lu exceeds 64 KiB",(unsigned long)size);}
    ensure_asset_banks();
    for(unsigned i=0;i<4;i++)if(!(asset_bank_mask&(1u<<i))) {
        asset_bank_mask|=1u<<i;return asset_banks+i*65536u;
    }
    ab3d_fatal("DOS shared texture banks exhausted");
}
void dos_shared_asset_free(void *ptr)
{
    if(!ptr)return;
    uintptr_t offset=(uintptr_t)ptr-(uintptr_t)asset_banks;
    if(!asset_banks || offset>=262144u || offset%65536u || !(asset_bank_mask&(1u<<(offset/65536u)))) {
        ab3d_fatal("DOS invalid shared texture bank free");
    }
    asset_bank_mask&=~(1u<<(offset/65536u));
    release_unused_banks();
}
void *dos_scene_asset_alloc(unsigned slot,size_t size)
{
    if(slot>=4 || !size || size>65536u || (scene_mask&(1u<<slot))) {
        ab3d_fatal("Invalid DOS scene bank allocation");
    }
    ensure_asset_banks();
    unsigned start=0,n=((unsigned)size+15u)&~15u;
    for(;;) {
        bool collision=false;
        for(unsigned i=0;i<4;i++)if((scene_mask&(1u<<i)) && start<scene_offset[i]+scene_size[i] && start+n>scene_offset[i]) {
            start=scene_offset[i]+scene_size[i];collision=true;break;
        }
        if(!collision)break;
    }
    if(start+n>65536u){ab3d_fatal("DOS sky/gun bank exceeds 64 KiB");}
    scene_mask|=1u<<slot;scene_offset[slot]=start;scene_size[slot]=n;
    return asset_banks+262144u+start;
}
void dos_scene_asset_free(void *ptr)
{
    if(!ptr)return;
    for(unsigned i=0;i<4;i++)if((scene_mask&(1u<<i)) && ptr==asset_banks+262144u+scene_offset[i]) {
        scene_mask&=~(1u<<i);release_unused_banks();return;
    }
    ab3d_fatal("Invalid DOS scene bank free");
}
#ifdef AB3D_NATIVE_RGB565
/* Derived water colours have a renderer lifetime, separate from the four
 * immutable texture banks and the scene's sky/gun bank. */
static void *water_lookup_memory;
static int water_lookup_selector=-1;
void *dos_water_lookup_alloc(size_t bytes)
{
    if(!bytes || bytes>65536u || water_lookup_memory) {
        ab3d_fatal("Invalid DOS water lookup allocation (%lu bytes)",(unsigned long)bytes);
    }
    int segment=__dpmi_allocate_dos_memory((bytes+15u)/16u,&water_lookup_selector);
    if(segment<0) {
        ab3d_fatal("Native water lookup needs %lu bytes free conventional RAM",(unsigned long)bytes);
    }
    water_lookup_memory=(void *)(__djgpp_conventional_base+(unsigned long)segment*16u);
    return water_lookup_memory;
}
void dos_water_lookup_free(void *ptr)
{
    if(!ptr)return;
    if(ptr!=water_lookup_memory) {
        ab3d_fatal("Invalid DOS water lookup free");
    }
    __dpmi_free_dos_memory(water_lookup_selector);
    water_lookup_selector=-1;water_lookup_memory=NULL;
}
#endif
void dos_platform_bootstrap(const char *executable)
{
    /* SDL_MAIN_HANDLED bypasses SDL_RunApp, whose DOS filesystem backend
     * records argv[0] here for SDL_GetBasePath/searchpath. Set it before logging. */
    extern const char *SDL_argv0;
    SDL_argv0=executable;
    _crt0_startup_flags &= ~_CRT0_FLAG_LOCK_MEMORY;
    if (!isatty(STDOUT_FILENO)) {
        /* The batch can capture this before the C log opens. Avoid allocating
         * a stdio buffer before reserving the contiguous game heap. */
        static const char marker[] = "[GAME] Entered C startup. See AB3D.LOG for game diagnostics.\n";
        (void)write(STDOUT_FILENO, marker, sizeof marker - 1);
        (void)fsync(STDOUT_FILENO);
    }
    SDL_SetMainReady();
}

void dos_startup_stage(const char *stage)
{
    ab3d_log_printf("[DOS STARTUP] %s\n", stage);
    /* Commit startup milestones to DOS, including the directory entry, in
     * case the machine freezes before the game can close the file. */
    if (ab3d_log_file_ready()) (void)fsync(fileno(stdout));
}

static void reserve_game_heap(void)
{
    /* DJGPP's non-moving sbrk rounds each new DPMI zone to 64 KiB. Give its
     * normal allocator one contiguous game heap first, rather than losing
     * the padding of many small zones while loading differently-sized assets.
     * Leave room for the optimized renderer's larger text at 4 MB. */
    /* Use the available contiguous block, capped at the existing game heap
     * budget. A separate final 64 KiB zone can strand space between assets.
     * Leave one page for nmalloc's alignment/extension bookkeeping. */
    __dpmi_free_mem_info info;
    size_t heap_zone=1280u*1024u;
    if(__dpmi_get_free_memory_information(&info)==0) {
        size_t available=info.largest_available_free_block_in_bytes & ~65535u;
        heap_zone=available<1344u*1024u ? available : 1344u*1024u;
    }
    const size_t heap_size=heap_zone>4096u ? heap_zone-4096u : 0;
    volatile unsigned char *heap=heap_size ? malloc(heap_size) : NULL;
    if(!heap)ab3d_out_of_memory("the DOS game heap",heap_size ? heap_size : 1280u*1024u);
    heap[0]=0;heap[heap_size-1]=0;
    free((void *)heap);
}

static void check_key(GameState *state,GameLoopCtx *ctx,SDL_Scancode code)
{
    if(!Ab3dDos_PushKey(code,true)) {
        ab3d_fatal("DOS diagnostic key enqueue failed: %s",SDL_GetError());
    }
    game_loop_front_menu_tick(state,ctx);
    SDL_Delay(10);game_loop_front_menu_tick(state,ctx);
    display_dos_check_text_screen("menu",0);
    if(!Ab3dDos_PushKey(code,false)) {
        fprintf(stderr,"DOS diagnostic key release failed: %s\n",SDL_GetError());exit(1);
    }
    game_loop_front_menu_tick(state,ctx);
    SDL_Delay(10);game_loop_front_menu_tick(state,ctx);
}
void dos_check_frontend(GameState *state)
{
    /* Compare the actual 486 IDIV path against the former 64-bit expression.
     * Include signed coordinates, exact columns and both sides of boundaries. */
    static const int32_t divisors[] = {1, 2, 3, 255, 256, 65535, 65536, 16777215, 16777216};
    static const int32_t columns[] = {-32768, -123, -1, 0, 1, 123, 32767};
    unsigned checked = 0;
    for (unsigned d = 0; d < sizeof(divisors)/sizeof(divisors[0]); d++) {
        int32_t divisor = divisors[d];
        for (unsigned c = 0; c < sizeof(columns)/sizeof(columns[0]); c++) {
            int32_t offsets[] = {-divisor+1, -1, 0, 1, divisor-1};
            for (unsigned r = 0; r < sizeof(offsets)/sizeof(offsets[0]); r++) {
                int64_t numerator = (int64_t)columns[c] * divisor + offsets[r];
                /* The reference multiply itself must fit signed 64 bits. */
                if (numerator < -(INT64_C(1) << 39) || numerator >= (INT64_C(1) << 39)) continue;
                int32_t expected = (int32_t)(((numerator * INT64_C(16777216)) / divisor) >> 24);
                if (renderer_wall_tex_column(numerator, divisor) != expected) {
                    fprintf(stderr, "DOS wall texture division mismatch\n");exit(1);
                }
                checked++;
            }
        }
    }
    printf("[DOSCHECK] %u wall texture divisions match original fixed-point expression\n", checked);
    for(size_t size=1;size<2048;size+=31) {
        unsigned char *p=ab3d_aligned_calloc(64,size,1);
        if(!p || (uintptr_t)p%64) { fprintf(stderr,"DOS aligned allocation check failed\n");exit(1); }
        for(size_t i=0;i<size;i++) {
            if(p[i]) { fprintf(stderr,"DOS calloc zero-fill check failed\n");exit(1); }
            p[i]=0xa5;
        }
        ab3d_aligned_free(p);
    }
    int benchmark=dos_benchmark_frames;
    dos_benchmark_frames=0;
    GameLoopCtx ctx;
    game_loop_front_menu_init(&ctx,state);
    for(int i=0;i<12;i++) { game_loop_front_menu_tick(state,&ctx);SDL_Delay(20); }
    dos_capture_frame("MENU.BMP");
    if (cd_music_available() && !ctx.ingame_menu_autosave_count) {
        check_key(state, &ctx, SDL_SCANCODE_DOWN);
        check_key(state, &ctx, SDL_SCANCODE_RETURN);
        if (!ctx.ingame_menu_cd_available)
            ab3d_fatal("DOS Options did not show the mounted CD soundtrack");
        printf("[DOSCHECK] CD soundtrack option fits the native menu\n");
        check_key(state, &ctx, SDL_SCANCODE_ESCAPE);
        check_key(state, &ctx, SDL_SCANCODE_UP);
    }
    check_key(state,&ctx,SDL_SCANCODE_RETURN);
    check_key(state,&ctx,SDL_SCANCODE_UP);
    check_key(state,&ctx,SDL_SCANCODE_RETURN);
    if(ctx.ingame_menu_result!=GAME_LOOP_FRONT_MENU_NEW_GAME) {
        fprintf(stderr,"DOS keyboard/menu check failed: result=%d\n",ctx.ingame_menu_result);exit(1);
    }
    printf("[DOSCHECK] title, streamed music and keyboard New Game passed\n");
    dos_benchmark_frames=benchmark;
}
void dos_check_zone_index(const LevelState *level)
{
    int slots=level_zone_slot_count(level),checked=0;
    for(int i=0;i<slots;i++) {
        const uint8_t *p=level->zone_adds+i*4;
        int32_t offset=(int32_t)(((uint32_t)p[0]<<24)|((uint32_t)p[1]<<16)|((uint32_t)p[2]<<8)|p[3]);
        for(int delta=-1;delta<=1;delta++) {
            int64_t value=(int64_t)offset+delta;if(value<INT32_MIN || value>INT32_MAX)continue;
            int expected=-1;
            if(value>=0)for(int z=0;z<slots;z++) {
                p=level->zone_adds+z*4;
                int32_t candidate=(int32_t)(((uint32_t)p[0]<<24)|((uint32_t)p[1]<<16)|((uint32_t)p[2]<<8)|p[3]);
                if(candidate==value){expected=z;break;}
            }
            if(level_zone_index_from_room_offset(level,(int32_t)value)!=expected) {
                fprintf(stderr,"DOS zone index differs from original linear lookup at %ld\n",(long)value);exit(1);
            }
            checked++;
        }
    }
    printf("[DOSCHECK] %d compact zone lookups match original zoneAdds ordering\n",checked);
}
static unsigned save_hash_bytes(unsigned hash,const void *data,size_t size)
{
    const unsigned char *bytes=data;
    for(size_t i=0;i<size;i++)hash=(hash^bytes[i])*16777619u;
    return hash;
}
static unsigned save_level_hash(const GameState *state)
{
    const LevelState *level=&state->level;unsigned hash=2166136261u;
    hash=save_hash_bytes(hash,level->data,level->data_byte_count);
    hash=save_hash_bytes(hash,level->graphics,level->graphics_byte_count);
    hash=save_hash_bytes(hash,level->clips,level->clips_byte_count);
    hash=save_hash_bytes(hash,level->object_points,(size_t)level->num_object_points*8u);
    /* reserved stores renderer-derived zone hints; it is deliberately absent
     * from the existing v3 disk format and is rebuilt after a load. */
    for(unsigned i=0;i<level->automap_seen_count;i++)
        hash=save_hash_bytes(hash,&level->automap_seen_walls[i],offsetof(AutomapSeenWall,reserved));
    return hash;
}
void dos_check_saves(GameState *state)
{
    player_save_position(state);
    for(int i=0;i<PLAYER_AUTOSAVE_SLOT_COUNT;i++)player_save_autosave(state);
    for(int i=0;i<PLAYER_AUTOSAVE_SLOT_COUNT;i++) {
        PlayerAutosaveInfo info;
        if(!player_read_autosave_info(i,&info)) {
            fprintf(stderr,"DOS autosave slot %d failed\n",i);exit(1);
        }
    }
    unsigned hash=save_level_hash(state);
    int energy=state->energy;
    int sensitivity=state->cfg_mouse_sensitivity;
    int live_sensitivity=sensitivity==MOUSE_SENSITIVITY_PERCENT_MIN
        ? MOUSE_SENSITIVITY_PERCENT_MAX : MOUSE_SENSITIVITY_PERCENT_MIN;
    state->cfg_mouse_sensitivity=(int16_t)live_sensitivity;
    for(int reload=0;reload<8;reload++) {
        state->energy=energy-1;
        if(player_load_save_from_file(state)!=PLAYER_SAVE_LOAD_NEED_LEVEL_RELOAD) {
            fprintf(stderr,"DOS full quickload staging failed\n");exit(1);
        }
        state->debug_f9_need_level_reload=true;
        if(!play_the_game_after_game_loop(state)){fprintf(stderr,"DOS quickload reload not requested\n");exit(1);}
        bool ready=true;
        play_the_game_prepare_level(state,&ready);
        if(state->energy!=energy || save_level_hash(state)!=hash ||
           state->cfg_mouse_sensitivity!=live_sensitivity){
            fprintf(stderr,"DOS quickload state or mouse sensitivity mismatch\n");exit(1);
        }
    }
    FILE *save=fopen("savegame.bin","r+b");
    if(!save || fseek(save,0,SEEK_END) || ftell(save)<1 || ftruncate(fileno(save),ftell(save)-1)) {
        fprintf(stderr,"Cannot create truncated DOS save diagnostic\n");exit(1);
    }
    fclose(save);
    if(player_load_save_from_file(state)!=PLAYER_SAVE_LOAD_FAILED || state->energy!=energy || save_level_hash(state)!=hash) {
        fprintf(stderr,"DOS truncated save was accepted or changed live state\n");exit(1);
    }
    state->cfg_mouse_sensitivity=(int16_t)sensitivity;
    player_save_position(state);
    printf("[DOSCHECK] eight full quickloads and all five 8.3 autosave slots passed; truncated payload rejected\n");
}
void dos_check_ui_screens(GameState *state)
{
    display_dos_check_hit_flash(state);
    renderer_dos_check_projection_cache();
    renderer_dos_check_zone_order_cache(state);
    /* Repeat after gameplay, with discovered map walls and live enemy state. */
    dos_check_saves(state);
    display_draw_display(state);
    state->automap_visible=true;
    display_present_last_frame(state);dos_capture_frame("MAP.BMP");
    state->automap_visible=false;
    int bars=state->cfg_hud_bars;state->cfg_hud_bars=0;
    display_present_last_frame(state);dos_capture_frame("HUD.BMP");
    state->cfg_hud_bars=bars;
    int16_t conditions = game_conditions;
    game_conditions = (game_conditions & ~15) | 5;
    display_present_last_frame(state);dos_capture_frame("KEYS.BMP");
    game_conditions = conditions;
    dos_ui_check_images();
    display_dos_check_hud_bounds(state);
#if defined(AB3D_NATIVE_RGB565) || defined(AB3D_DOS_INDEXED)
    /* Exercise every weapon with the live level still occupying its memory. */
    display_dos_check_gun_frames(state);
#endif
    play_the_game_finalize_session(state);
    GameLoopCtx ctx;
    game_loop_front_menu_init(&ctx,state);
    for(int i=0;i<3;i++)check_key(state,&ctx,SDL_SCANCODE_DOWN);
    check_key(state,&ctx,SDL_SCANCODE_RETURN);
    dos_capture_frame("OPTIONS.BMP");
    for(int i=0;i<2;i++)check_key(state,&ctx,SDL_SCANCODE_DOWN);
    int old_sensitivity=state->cfg_mouse_sensitivity;
    int slower=old_sensitivity-MOUSE_SENSITIVITY_PERCENT_STEP;
    if(slower<MOUSE_SENSITIVITY_PERCENT_MIN)slower=MOUSE_SENSITIVITY_PERCENT_MIN;
    check_key(state,&ctx,SDL_SCANCODE_LEFT);
    if(state->cfg_mouse_sensitivity!=slower) {
        fprintf(stderr,"DOS mouse sensitivity menu left arrow failed\n");exit(1);
    }
    state->cfg_mouse_sensitivity=MOUSE_SENSITIVITY_PERCENT_MAX;
    settings_load(state);
    if(state->cfg_mouse_sensitivity!=slower) {
        fprintf(stderr,"DOS mouse sensitivity menu INI persistence failed\n");exit(1);
    }
    check_key(state,&ctx,SDL_SCANCODE_RIGHT);
    if(state->cfg_mouse_sensitivity!=slower+MOUSE_SENSITIVITY_PERCENT_STEP) {
        fprintf(stderr,"DOS mouse sensitivity menu right arrow failed\n");exit(1);
    }
    state->cfg_mouse_sensitivity=MOUSE_SENSITIVITY_PERCENT_MAX;
    check_key(state,&ctx,SDL_SCANCODE_RETURN);
    if(state->cfg_mouse_sensitivity!=MOUSE_SENSITIVITY_PERCENT_MIN) {
        fprintf(stderr,"DOS mouse sensitivity menu wrap failed\n");exit(1);
    }
    state->cfg_mouse_sensitivity=(int16_t)old_sensitivity;
    settings_save_menu_options(state);
    printf("[DOSCHECK] mouse sensitivity menu adjustment, INI persistence and wrap passed\n");
    for(int i=0;i<8;i++)check_key(state,&ctx,SDL_SCANCODE_DOWN);
    if(renderer_smooth_water) {
        fprintf(stderr,"DOS water effect should default to original sampling\n");exit(1);
    }
    check_key(state,&ctx,SDL_SCANCODE_RETURN);
    if(!renderer_smooth_water) {
        fprintf(stderr,"DOS smooth water menu selection failed\n");exit(1);
    }
    renderer_smooth_water=false;
    settings_load(state);
    if(!renderer_smooth_water) {
        fprintf(stderr,"DOS water effect INI persistence failed\n");exit(1);
    }
    check_key(state,&ctx,SDL_SCANCODE_RETURN);
    if(renderer_smooth_water) {
        fprintf(stderr,"DOS original water menu selection failed\n");exit(1);
    }
    printf("[DOSCHECK] original water default, smooth selection and INI persistence passed\n");
    check_key(state,&ctx,SDL_SCANCODE_DOWN);
    int old_screen_size=state->cfg_dos_screen_size;
    check_key(state,&ctx,SDL_SCANCODE_LEFT);
    int smaller=old_screen_size>40?old_screen_size-20:40;
    if(state->cfg_dos_screen_size!=smaller) {
        fprintf(stderr,"DOS screen-size menu left arrow failed\n");exit(1);
    }
    check_key(state,&ctx,SDL_SCANCODE_RIGHT);
    if(old_screen_size==40)check_key(state,&ctx,SDL_SCANCODE_LEFT);
    if(state->cfg_dos_screen_size!=old_screen_size) {
        fprintf(stderr,"DOS screen-size menu restoration failed\n");exit(1);
    }
    printf("[DOSCHECK] screen-size menu changes apply and persist\n");
    check_key(state,&ctx,SDL_SCANCODE_DOWN);
    check_key(state,&ctx,SDL_SCANCODE_RETURN);
    check_key(state,&ctx,SDL_SCANCODE_UP);
    check_key(state,&ctx,SDL_SCANCODE_RETURN);
    dos_capture_frame("AUTOS.BMP");
    for(int i=0;i<4;i++)check_key(state,&ctx,SDL_SCANCODE_DOWN);
    check_key(state,&ctx,SDL_SCANCODE_RETURN);
    dos_capture_frame("LOAD.BMP");
    check_key(state,&ctx,SDL_SCANCODE_ESCAPE);
    check_key(state,&ctx,SDL_SCANCODE_ESCAPE);
    check_key(state,&ctx,SDL_SCANCODE_UP);
    check_key(state,&ctx,SDL_SCANCODE_RETURN);
    dos_capture_frame("NEWGAME.BMP");
    check_key(state,&ctx,SDL_SCANCODE_ESCAPE);
    /* The same menu in its in-game presentation, over the last world frame. */
    ctx.ingame_menu_frontend=0;
    check_key(state,&ctx,SDL_SCANCODE_DOWN);
    dos_capture_frame("PAUSE.BMP");
    printf("[DOSCHECK] main/options/autosaves/load/new-game/pause menus fit 320x200/240\n");
    display_dos_check_text_layouts(state);
#if defined(AB3D_NATIVE_RGB565) || defined(AB3D_DOS_INDEXED)
    display_release_title_memory();
    display_dos_check_gun_frames(state);
#endif
#ifdef AB3D_DOS_INDEXED
    renderer_dos_check_indexed_pixels(state);
    display_dos_check_gun_frames(state);
    printf("[DOSCHECK] indexed palette roundtrip, 255 water/tint samples and weapon cache refresh passed\n");
    display_draw_display(state);
    dos_ui_check_indexed_images();
#endif
    printf("[DOSCHECK] native pixel SDL UI, numeric HUD and map passed\n");
}
void dos_memory_report(const char *phase)
{
    if(!strcmp(phase,"startup")) {
        int paragraphs=0;
        if(__dpmi_allocate_dos_memory(65535,&paragraphs)<0)
            printf("[DOSMEM] free conventional RAM after DPMI startup=%uKB\n",(unsigned)paragraphs/64u);
    }
    __dpmi_free_mem_info info;
    if(__dpmi_get_free_memory_information(&info)==0)
        printf("[DOSMEM] %s physical=%luKB free=%luKB largest-block=%luKB\n",phase,
            info.total_number_of_physical_pages*4,info.total_number_of_free_pages*4,
            info.largest_available_free_block_in_bytes/1024);
    if(strstr(phase,"failed") || !strcmp(phase,"startup")) {
        for(int i=0;i<256;i++)if(__djgpp_memory_handle_size[i])
            printf("[DOSHEAP] zone %d reserved=%uKB offset=%08x\n",i,
                __djgpp_memory_handle_size[i]/1024,__djgpp_memory_handle_list[i].address);
    }
}
static int compare_path(const char *a,const char *b)
{
    for(;;a++,b++) {
        int x=tolower((unsigned char)*a),y=tolower((unsigned char)*b);
        if(x=='\\')x='/';if(y=='\\')y='/';
        if(x!=y || !x)return x-y;
    }
}
const char *dos_asset_alias(const char *path)
{
    int low=0,high=(int)(sizeof(dos_assets)/sizeof(dos_assets[0]))-1;
    while(low<=high) {
        int mid=(low+high)/2,c=compare_path(path,dos_assets[mid].logical);
        if(!c)return dos_assets[mid].short_path;
        if(c<0)high=mid-1;else low=mid+1;
    }
    /* Preserve original handling of optional replacements and writable files. */
    if(!compare_path(path,"autosave1.bin"))return "AUTO1.BIN";
    if(!compare_path(path,"autosave2.bin"))return "AUTO2.BIN";
    if(!compare_path(path,"autosave3.bin"))return "AUTO3.BIN";
    if(!compare_path(path,"autosave4.bin"))return "AUTO4.BIN";
    return path;
}
void dos_platform_init(int argc,char **argv)
{
    dos_startup_stage("Reserving the DOS game heap");
    reserve_game_heap();
    dos_startup_stage("Configuring DOS input and video drivers");
    extern int _8087; /* DJGPP startup's hardware-coprocessor detection. */
    printf("[DOS FPU] %s\n",_8087 ? "hardware x87" : "software emulation");
    SDL_SetHint("SDL_DOS_SKIP_EVENT_YIELD","1");
    const char *mouse=getenv("AB3D_DOS_MOUSE");
    SDL_SetHint("SDL_DOS_SKIP_MOUSE_PUMP",mouse && !strcmp(mouse,"0")?"1":"0");
    SDL_SetHint(SDL_HINT_DOS_ALLOW_DIRECT_FRAMEBUFFER,"1");
    SDL_SetHint(SDL_HINT_RENDER_DRIVER,"software");
    setenv("AB3D_RENDER_DRIVER","software",1);
    setenv("AB3D_DISABLE_GL_UNPACK","1",1);
    for(int i=1;i<argc;i++) {
        if(!strcmp(argv[i],"--dos-bench")) {
            char *end;
            long count = i+1<argc ? strtol(argv[++i],&end,10) : 0;
            if(count<1 || count>1024 || *end) {
                ab3d_fatal("Use --dos-bench 1..1024 [--dos-check]");
            }
            dos_benchmark_frames=(int)count;
        }
        else if(!strcmp(argv[i],"--dos-check"))dos_check_enabled=1;
        else if(!strcmp(argv[i],"--dos-check-frontend"))dos_frontend_check_enabled=1;
        else if(!strcmp(argv[i],"--dos-check-screen-sizes"))dos_screen_size_check_enabled=1;
        else if(!strcmp(argv[i],"--dos-fixed-ticks"))dos_fixed_test_ticks=1;
        else if(!strcmp(argv[i],"--dos-vga"))dos_force_vga=1;
    }
    if(dos_benchmark_frames<0 || dos_benchmark_frames>1024 || ((dos_check_enabled || dos_frontend_check_enabled || dos_screen_size_check_enabled) && !dos_benchmark_frames)) {
        ab3d_fatal("Use --dos-bench 1..1024 [--dos-check]");
    }
    printf("[DOS] 486 target; optional x87; software VESA; i486 instructions and tuning\n");
    printf("[DOS MOUSE] %s\n",mouse && !strcmp(mouse,"0")?
        "disabled by AB3D_DOS_MOUSE=0":"driver polling enabled; DOS mouse driver required");
    if(dos_fixed_test_ticks)printf("[DOS] Fixed diagnostic ticks; FPS is not a real-game benchmark\n");
    dos_memory_report("startup");
}
void dos_profile_begin(int bucket)
{
    if(!dos_benchmark_frames)return;
    Uint64 now=SDL_GetPerformanceCounter();
    if(!depth && bucket==DOS_UPDATE)frame_start=now;
    if(depth)cost[stack[depth-1]]+=now-last;
    if(depth>=16){fprintf(stderr,"DOS profiler scope overflow\n");exit(1);}
    stack[depth++]=bucket;last=now;
}
void dos_profile_reset(void)
{
    depth=0;frames=0;frame_total=0;memset(cost,0,sizeof(cost));
}
void dos_profile_end(void)
{
    if(!dos_benchmark_frames)return;
    Uint64 now=SDL_GetPerformanceCounter();
    if(depth)cost[stack[--depth]]+=now-last;
    last=now;
}
void dos_profile_frame(void)
{
    if(!dos_benchmark_frames)return;
    extern int _8087;
    if(!_8087) {
        unsigned short control;
        __asm__ volatile("smsw %0" : "=r"(control));
        if(!(control & 12u)) {
            fprintf(stderr,"Software FPU trap disabled during benchmark\n");exit(1);
        }
        if(!frames || frames+1==(unsigned)dos_benchmark_frames)
            printf("[DOS FPU CHECK] frame=%u traps active control=%04x\n",frames+1,control);
    }
    Uint64 elapsed=SDL_GetPerformanceCounter()-frame_start;
    frame_times[frames++]=elapsed;frame_total+=elapsed;
    if((frames%16)==0 || frames==(unsigned)dos_benchmark_frames) {
        Uint64 frequency=SDL_GetPerformanceFrequency(),denominator=frequency*frames;
        Uint64 fps=(denominator*100+frame_total/2)/frame_total;
        Uint64 frame=(frame_total*100000+denominator/2)/denominator;
        Uint64 update=(cost[DOS_UPDATE]*100000+denominator/2)/denominator;
        Uint64 input=(cost[DOS_INPUT]*100000+denominator/2)/denominator;
        Uint64 render=(cost[DOS_RENDER]*100000+denominator/2)/denominator;
        Uint64 present=(cost[DOS_PRESENT]*100000+denominator/2)/denominator;
        Uint64 audio=(cost[DOS_AUDIO]*100000+denominator/2)/denominator;
        Uint64 sorted[1024];memcpy(sorted,frame_times,frames*sizeof(Uint64));
        for(unsigned i=1;i<frames;i++) {
            Uint64 v=sorted[i];unsigned j=i;
            while(j && sorted[j-1]>v) { sorted[j]=sorted[j-1];j--; }
            sorted[j]=v;
        }
#define DOS_FIXED_PARTS(v) (unsigned long)((v)/100),(unsigned long)((v)%100)
        printf("[DOSPROFILE] n=%u fps=%lu.%02lu frame=%lu.%02lu update=%lu.%02lu input=%lu.%02lu render=%lu.%02lu present=%lu.%02lu audio=%lu.%02lu ms\n",
            frames,DOS_FIXED_PARTS(fps),DOS_FIXED_PARTS(frame),DOS_FIXED_PARTS(update),
            DOS_FIXED_PARTS(input),DOS_FIXED_PARTS(render),DOS_FIXED_PARTS(present),DOS_FIXED_PARTS(audio));
        Uint64 minimum=(sorted[0]*100000+frequency/2)/frequency;
        Uint64 p95=(sorted[(frames*95+99)/100-1]*100000+frequency/2)/frequency;
        Uint64 maximum=(sorted[frames-1]*100000+frequency/2)/frequency;
        printf("[DOSPACING] min=%lu.%02lu p95=%lu.%02lu max=%lu.%02lu ms\n",
            DOS_FIXED_PARTS(minimum),DOS_FIXED_PARTS(p95),DOS_FIXED_PARTS(maximum));
#undef DOS_FIXED_PARTS
        fflush(stdout);
    }
}
