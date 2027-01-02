/*
 * Alien Breed 3D I - PC Port
 * main.c - Entry point
 *
 * Translated from: AB3DI.s Main (~line 66)
 *
 * Original flow:
 *   Main:
 *     SAVEREGS
 *     jsr OSFriendlyStartup     ; Take over Amiga hardware from OS
 *     jsr SetupGame             ; Init hardware, open libraries, alloc memory
 *     jsr PlayGame              ; Outer game loop (menu + levels)
 *     jsr TearDownGame          ; Cleanup: stop audio, free memory, save passwords
 *     jsr OSFriendlyExit        ; Restore Amiga OS
 *     move.l #0,d0
 *     rts
 *
 * On PC:
 *   - OSFriendlyStartup/Exit are no-ops (no Amiga OS to save/restore)
 *   - SetupGame initializes subsystems instead of hardware registers
 *   - PlayGame is the same outer loop
 *   - TearDownGame shuts down subsystems
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "logging.h"
#include "build_version.h"
#define printf ab3d_log_printf

/* Define SDL_MAIN_HANDLED before including SDL.h so SDL doesn't hijack main(). */
#ifndef SDL_MAIN_HANDLED
#define SDL_MAIN_HANDLED
#endif
#include <SDL.h>
#include "game_types.h"
#include "game_state.h"
#include "math_tables.h"
#include "control_loop.h"
#include "display.h"
#include "input.h"
#include "audio.h"
#include "cd_music.h"
#include "io.h"
#include "renderer_3dobj.h"
#include "settings.h"
#ifdef AB3D_AMIGA
#include "amiga_platform.h"
#include "amiga_wav_stream.h"
#include "game_loop.h"
#include "renderer.h"
#include "level.h"
#include "objects.h"
#endif
#ifdef AB3D_DOS
#include "platform_dos.h"
#include "game_loop.h"
#include "renderer.h"
#define DOS_STARTUP(stage) dos_startup_stage(stage)
#else
#define DOS_STARTUP(stage) ((void)0)
#endif

#if defined(__EMSCRIPTEN__)
#include "emscripten_loop.h"
#endif

/*
 * setup_game - Initialize all subsystems
 *
 * Translated from AB3DI.s SetupGame (~line 84):
 *   - Set serial port baud rate (for multiplayer)   -> stubbed
 *   - Init control mode flags                       -> game_state_init
 *   - Open dos.library, lowlevel.library            -> stubbed (io_init)
 *   - Allocate text screen, level data memory       -> stubbed (display)
 *   - Setup text screen copper                      -> stubbed
 *   - Add copper interrupt, keyboard interrupt      -> stubbed (input)
 *   - Load passwords, prefs                         -> stubbed (io)
 *   - Setup mouse sensitivity                       -> native input/settings
 */
static void setup_game(GameState *state)
{
    printf("=== Alien Breed 3D I - PC Port ===\n");
#ifndef AB3D_DOS
    printf("[BUILD] %s build %s\n", AB3D_BUILD_VERSION, AB3D_BUILD_ID);
#endif
    printf("SetupGame\n");

    DOS_STARTUP("Preparing game state and data paths");
    math_tables_init();
    game_state_init(state);

    io_init();
    DOS_STARTUP("Initializing SDL video");
    if (SDL_Init(SDL_INIT_VIDEO) < 0) {
        ab3d_fatal("[DISPLAY] Cannot initialize video: %s", SDL_GetError());
    }
    DOS_STARTUP("Loading AB3D.INI");
    settings_load(state);
#ifdef AB3D_AMIGA
    int width, height;
    int selected = amiga_select_mode(&width, &height);
    if (selected <= 0) {
        if (selected < 0) ab3d_fatal("[" AMIGA_DISPLAY_NAME "] %s", SDL_GetError());
        SDL_Quit();
        ab3d_log_shutdown();
        exit(0);
    }
    amiga_apply_settings(state);
#endif
    fflush(stdout);

    DOS_STARTUP("Selecting the display mode");
    display_init(state);
    DOS_STARTUP("Initializing keyboard and mouse input");
    input_init();
#ifdef AB3D_AMIGA
    audio_init();
    cd_music_init();
#else
    DOS_STARTUP("Detecting the CD soundtrack");
    cd_music_init();
    DOS_STARTUP("Initializing game audio");
    audio_init();
#endif
    audio_set_master_volume((int)state->cfg_volume);
    cd_music_set_mix_volume(state->cfg_volume, settings_cd_music_volume());

    DOS_STARTUP("Preparing the briefing display and game preferences");
    display_alloc_text_screen();

    io_load_passwords();
    io_load_prefs(state->prefs_file, sizeof(state->prefs_file));

    printf("SetupGame complete\n\n");
    DOS_STARTUP("Core game setup complete");
}

/*
 * tear_down_game - Cleanup all subsystems
 *
 * Translated from AB3DI.s TearDownGame (~line 163):
 *   - mt_end (stop audio)
 *   - Set null copper list
 *   - Remove copper/keyboard interrupts
 *   - SavePasswords
 *   - Close libraries
 *   - Release all allocated memory
 */
void tear_down_game(GameState *state)
{
    printf("\nTearDownGame\n");

    cd_music_shutdown();
    audio_mt_end();

    io_save_passwords();

    io_release_level_memory(&state->level);

    display_release_text_screen();
    display_release_copper_screen();
    display_release_title_memory();

    audio_shutdown();
    input_shutdown();
    display_shutdown();
    io_shutdown();

    printf("TearDownGame complete\n");
}

#ifdef AB3D_AMIGA
/* Level A zone 85 contains the authored water quad spanning
 * (-96,3136)..(16,3232). Render the ordinary game loop at the center,
 * using its live water height and the same audio call as normal play. */
static bool verify_amiga_water_filter(GameState *state, GameLoopCtx *ctx)
{
    const int zone=85;
    const uint8_t *room=level_get_zone_data_ptr(&state->level,zone);
    if(state->current_level!=0 || !room || obj_w(room)!=zone || amiga_paula_filter_state()!=0) {
        fprintf(stderr,"[PAULA FILTER] Verification requires level A and initialized Paula audio\n");
        return false;
    }
    int32_t plane=obj_l(room+ZONE_OFF_WATER);
    PlayerState *p=&state->plr1;
    p->zone=zone;
    p->roompt=(int32_t)(room-state->level.data);
    p->xoff=p->oldxoff=-40*65536;
    p->zoff=p->oldzoff=3184*65536;
    p->angpos=p->oldangpos=0;
    p->look_y=p->oldlook_y=0;
    p->stood_in_top=0;
    state->zone_order_count=1;
    state->zone_order_zones[0]=zone;
    state->view_list_of_graph_rooms=room+ZONE_OFF_LIST_OF_GRAPH;

    const int heights[]={512,0,-512,512,-512};
    const int expected[]={0,-1,15,0,15};
    for(unsigned i=0;i<sizeof heights/sizeof heights[0];++i) {
        p->yoff=p->oldyoff=plane-heights[i];
        /* Keep this a visual test without movement or interpolation changing
         * the authored test position. The normal frame still presents it. */
        ctx->pending_vblanks=0;
        ctx->vblank_remainder_ms=0;
        ctx->last_ticks=SDL_GetTicks();
        if(i==4)state->cfg_post_tint=false;
        game_loop_tick(state,ctx);
        int fill=renderer_get_last_fill_screen_water();
        int filter=amiga_paula_filter_state();
        printf("[PAULA FILTER] eye=%ld water=%ld fill=%d active=%d tint=%d\n",
            (long)p->yoff,(long)plane,fill,filter,state->cfg_post_tint);
        if(fill!=expected[i] || filter!=(expected[i]!=0))return false;
        /* The original Boom sample exercises Paula while each state is held
         * over multiple VBlanks. Both dry and wet samples use the same DMA. */
        audio_stop_all();
        audio_set_underwater(fill!=0);
        audio_play_sample(15,255);
        SDL_Delay(1600);
        if(amiga_paula_filter_state()!=filter)return false;
    }
    audio_stop_all();
    return amiga_paula_filter_state()==0;
}

/* Start above the deep pool near the beginning of Level C and let the
 * normal player gravity and water physics bring the camera to the floor. */
static bool prepare_amiga_water_drop(GameState *state)
{
    const int zone=20, x=-976, z=-752;
    const uint8_t *room=level_get_zone_data_ptr(&state->level,zone);
    if(state->current_level!=2 || !room || obj_w(room)!=zone ||
       level_find_zone_for_point(&state->level,x,z,zone)!=zone) {
        fprintf(stderr,"[" AMIGA_DISPLAY_NAME " BENCH] Water drop requires the original level C pool\n");
        return false;
    }
    PlayerState *p=&state->plr1;
    int32_t water=obj_l(room+ZONE_OFF_WATER);
    int32_t floor=obj_l(room+ZONE_OFF_FLOOR);
    int32_t offset=(int32_t)(room-state->level.data);
    p->xoff=p->s_xoff=p->oldxoff=p->p_xoff=p->s_oldxoff=x*65536;
    p->zoff=p->s_zoff=p->oldzoff=p->p_zoff=p->s_oldzoff=z*65536;
    p->yoff=p->s_yoff=p->oldyoff=p->p_yoff=water-4096;
    p->tyoff=p->s_tyoff=floor-PLAYER_HEIGHT;
    p->yvel=p->s_yvel=0;
    p->zone=p->s_zone=zone;
    p->roompt=p->s_roompt=p->old_roompt=p->s_old_roompt=offset;
    p->list_of_graph_rooms=p->s_list_of_graph_rooms=offset+ZONE_OFF_LIST_OF_GRAPH;
    p->points_to_rotate_ptr=p->s_points_to_rotate_ptr=offset+obj_w(room+ZONE_OFF_PTS);
    p->angpos=p->s_angpos=p->oldangpos=0;
    state->infinite_health=true;
    return true;
}

/* Reproduce the two authored GreenInd.vec models in level D, room 102,
 * with adjoining door 103 open. The second pass approaches the near plane
 * and varies the viewing angle to exercise large clipped triangles. */
static bool prepare_amiga_door_lights(GameState *state,unsigned frame)
{
    static const int centers[]={-5288,-4944};
    static const int distances[]={32,48,72},close_distances[]={12,20,28};
    const unsigned step=frame%192,group=(step%96)/16;
    const bool close=step>=96;
    int x=centers[group/3]+(close?-32+4*(int)(step%16):-48+6*(int)(step%16));
    int z=640+(close?close_distances[group%3]:distances[group%3]);
    const int zone=102;
    const uint8_t *room=level_get_zone_data_ptr(&state->level,zone);
    if(state->current_level!=3 || !room || obj_w(room)!=zone ||
       level_find_zone_for_point(&state->level,x,z,zone)!=zone) {
        fprintf(stderr,"[" AMIGA_DISPLAY_NAME " BENCH] Door lights require the original level D indicator room\n");
        return false;
    }
    if(!frame) {
        bool opened=false;
        for(int i=0;state->level.door_data && i<state->level.num_doors;++i) {
            uint8_t *door=state->level.door_data+i*22;
            if(obj_w(door)!=103)continue;
            obj_sl(door+4,obj_l(door+10));obj_sw(door+8,0);
            opened=true;break;
        }
        if(!opened) {
            fprintf(stderr,"[" AMIGA_DISPLAY_NAME " BENCH] Level D indicator door 103 is missing\n");
            return false;
        }
        door_routine(state);
    }
    PlayerState *p=&state->plr1;
    int32_t offset=(int32_t)(room-state->level.data);
    p->xoff=p->s_xoff=p->oldxoff=p->p_xoff=p->s_oldxoff=x*65536;
    p->zoff=p->s_zoff=p->oldzoff=p->p_zoff=p->s_oldzoff=z*65536;
    p->yoff=p->s_yoff=p->oldyoff=p->p_yoff=p->tyoff=p->s_tyoff=obj_l(room+ZONE_OFF_FLOOR)-PLAYER_HEIGHT;
    p->yvel=p->s_yvel=0;
    p->zone=p->s_zone=zone;
    p->roompt=p->s_roompt=p->old_roompt=p->s_old_roompt=offset;
    p->list_of_graph_rooms=p->s_list_of_graph_rooms=offset+ZONE_OFF_LIST_OF_GRAPH;
    p->points_to_rotate_ptr=p->s_points_to_rotate_ptr=offset+obj_w(room+ZONE_OFF_PTS);
    p->angpos=p->s_angpos=p->oldangpos=p->p_angpos=ANGLE_180+(close?(int)(step%8)*64-224:0);
    p->look_y=p->s_look_y=p->oldlook_y=p->p_look_y=0;
    state->infinite_health=true;
    return true;
}
#endif

/*
 * main - Entry point
 */
int main(int argc, char *argv[])
{
#ifdef AB3D_AMIGA
    ab3d_set_fatal_handler(amiga_show_fatal_error);
    amiga_parse_args(argc, argv);
#endif
#ifdef AB3D_DOS
    ab3d_set_fatal_handler(dos_show_fatal_error);
    dos_platform_bootstrap(argv[0]);
#endif
    int log_init_ok;
    int enable_3dobj_anim = 1;

    /* OSFriendlyStartup is a no-op on PC
     * (no Amiga system state to save/restore) */
#ifndef AB3D_DOS
    SDL_SetMainReady();
#endif

    log_init_ok = ab3d_log_init_file();
    if (!log_init_ok) {
        fprintf(stderr, "[LOG] Failed to open log file (expected: %s)\n", ab3d_log_path());
    }

#ifdef AB3D_DOS
    printf("[BUILD] %s build %s\n", AB3D_BUILD_VERSION, AB3D_BUILD_ID);
    dos_platform_init(argc, argv);
#ifdef AB3D_DOS_INDEXED
    DOS_STARTUP("Preparing the VGA palette");
    dos_palette_load(-1);
#endif
#endif
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--3dobj-anim") == 0) {
            enable_3dobj_anim = 1;
        } else if (strcmp(argv[i], "--amiga-3dobj-static") == 0) {
            enable_3dobj_anim = 0;
        }
    }
    poly_obj_set_use_object_frame(enable_3dobj_anim);
    if (enable_3dobj_anim) {
        printf("[3DOBJ] Animation mode: object frame enabled (default; --3dobj-anim)\n");
    } else {
        printf("[3DOBJ] Animation mode: Amiga static frame 0 (--amiga-3dobj-static)\n");
    }

    setup_game(&g_state);
#if defined(__EMSCRIPTEN__)
    emscripten_run_game(&g_state);
    /* Game runs in emscripten_set_main_loop; tear_down + log shutdown happen when the loop ends. */
    return 0;
#else
#ifdef AB3D_DOS
    if(dos_benchmark_frames>0) {
        dos_memory_report("subsystems ready");
        play_game_load_shared_assets(&g_state);
        dos_memory_report("shared assets loaded");
        if(dos_check_enabled || dos_frontend_check_enabled)dos_check_frontend(&g_state);
        play_game_apply_front_menu_result(&g_state,GAME_LOOP_FRONT_MENU_NEW_GAME);
        bool ready=false;
        play_the_game_prepare_level(&g_state,&ready);
        dos_check_zone_index(&g_state.level);
        if(dos_check_enabled)dos_check_saves(&g_state);
        GameLoopCtx ctx;
        game_loop_ctx_init(&ctx,&g_state);
        srand(1);
        dos_memory_report("level loaded");
        audio_dos_reset_stats();
        dos_profile_reset();
        const char *turn_env = getenv("AB3D_DOS_BENCH_TURN");
        int turn = turn_env && !strcmp(turn_env, "1");
        int initial_angle = g_state.plr1.angpos;
        int turn_observed = 0;
        if (turn && !Ab3dDos_PushKey(SDL_SCANCODE_RIGHT, true)) {
            fprintf(stderr, "DOS benchmark turn enqueue failed: %s\n", SDL_GetError());exit(1);
        }
        for(int i=0;i<dos_benchmark_frames && g_state.running;i++) {
            dos_profile_begin(DOS_UPDATE);
            if(dos_check_enabled) {
                if(i%4==0)audio_play_sample((i&4)?21:22,255);
                audio_set_underwater(i>=dos_benchmark_frames/2);
            }
            game_loop_tick(&g_state,&ctx);
            if (g_state.plr1.angpos != initial_angle) turn_observed = 1;
            dos_profile_end();dos_profile_frame();
        }
        if (turn) {
            if (!Ab3dDos_PushKey(SDL_SCANCODE_RIGHT, false) || !turn_observed) {
                fprintf(stderr, "DOS benchmark camera did not turn\n");exit(1);
            }
            printf("[DOSCHECK] benchmark camera turned from %d to %d\n", initial_angle, g_state.plr1.angpos);
        }
#if defined(AB3D_NATIVE_RGB565) || defined(AB3D_DOS_INDEXED)
        if (g_renderer.buffer || g_renderer.back_buffer || renderer_get_buffer()) {
            fprintf(stderr,"DOS pixel tag buffers unexpectedly allocated\n");exit(1);
        }
        printf("[DOSCHECK] pixel tag buffers absent (0 bytes)\n");
#endif
        printf("[DOSBENCH] draws=%d menu=%d color-buffers=%p %p\n",ctx.frame_count,ctx.ingame_menu_open,
            (void *)g_renderer.cw_buffer,(void *)g_renderer.cw_back_buffer);
        audio_dos_report_stats();
        dos_benchmark_frames=0;
        dos_capture_next_frame=1;
        display_draw_display(&g_state);
        if(dos_check_enabled)dos_check_ui_screens(&g_state);
        if(dos_screen_size_check_enabled)display_dos_check_screen_sizes(&g_state);
    } else
#endif
#ifdef AB3D_AMIGA
    if (amiga_benchmark_frames > 0) {
        uint64_t load_started=amiga_clock_us();
        play_game_load_shared_assets(&g_state);
        play_game_apply_front_menu_result(&g_state, GAME_LOOP_FRONT_MENU_NEW_GAME);
        uint64_t level_started=amiga_clock_us();
        bool ready = false;
        play_the_game_prepare_level(&g_state, &ready);
        uint64_t level_loaded=amiga_clock_us();
        GameLoopCtx ctx;
        game_loop_ctx_init(&ctx, &g_state);
        if(amiga_verify_water_filter) {
            bool pass=verify_amiga_water_filter(&g_state,&ctx);
            printf("[PAULA FILTER] %s\n",pass?"PASS":"FAIL");
            tear_down_game(&g_state);
            return pass?0:1;
        }
        if(amiga_verify_gun_cache) {
            bool pass=renderer_amiga_verify_gun_frames(&g_state);
            tear_down_game(&g_state);
            return pass?0:1;
        }
        if(amiga_benchmark_water_drop && !prepare_amiga_water_drop(&g_state)) {
            tear_down_game(&g_state);
            return 1;
        }
        srand(1);
        int initial_angle=g_state.plr1.angpos;
        bool turn_observed=false;
        bool walking = amiga_benchmark_walk || amiga_benchmark_route;
        if(walking)amiga_push_key(SDL_SCANCODE_UP,true);
        else if(amiga_benchmark_turn)amiga_push_key(SDL_SCANCODE_RIGHT,true);
        if(amiga_benchmark_fire)amiga_push_key(SDL_SCANCODE_LCTRL,true);
        uint64_t start = amiga_clock_us();
        amiga_reset_profile();
        int initial_x = g_state.plr1.xoff, initial_z = g_state.plr1.zoff;
        /* Reproduce movement through the opening corridor, rotation in the
         * next room, and a second movement/rotation sequence. */
        unsigned route_phase=0;
        static const unsigned route_ms[]={3600,8600,12200,15800};
        static const SDL_Scancode route_keys[]={SDL_SCANCODE_UP,SDL_SCANCODE_RIGHT,
            SDL_SCANCODE_UP,SDL_SCANCODE_RIGHT,SDL_SCANCODE_LEFT};
        unsigned next_hit_ms=2500;
        GameObject *benchmark_barrel=NULL;
        int barrel_x=0,barrel_z=0,barrel_zone=-1;
        if(amiga_benchmark_barrel) {
            int64_t nearest=INT64_MAX;
            for(int j=0;g_state.level.object_data;++j) {
                GameObject *object=(GameObject *)(g_state.level.object_data+j*OBJECT_SIZE);
                int cid=OBJ_CID(object);
                if(cid<0)break;
                if(OBJ_ZONE(object)<0 || object->obj.number!=OBJ_NBR_BARREL ||
                   cid>=g_state.level.num_object_points)continue;
                const uint8_t *point=g_state.level.object_points+cid*8;
                int x=obj_w(point),z=obj_w(point+4);
                int64_t dx=x-(initial_x>>16),dz=z-(initial_z>>16);
                int64_t distance=dx*dx+dz*dz;
                if(distance<nearest) {
                    nearest=distance;benchmark_barrel=object;
                    barrel_x=x;barrel_z=z;barrel_zone=OBJ_ZONE(object);
                }
            }
            if(!benchmark_barrel) {
                fprintf(stderr,"Barrel benchmark requires an authored barrel\n");
                tear_down_game(&g_state);
                return 1;
            }
            if(amiga_benchmark_barrel==2) {
                /* Same close authored barrel view as tests/dos_model_scene.c. */
                int index=level_connect_to_zone_index(&g_state.level,barrel_zone);
                if(index<0) { tear_down_game(&g_state); return 1; }
                PlayerState *p=&g_state.plr1;
                int32_t room=obj_l(g_state.level.zone_adds+index*4);
                p->xoff=p->s_xoff=p->oldxoff=p->p_xoff=barrel_x*65536;
                p->zoff=p->s_zoff=p->oldzoff=p->p_zoff=(barrel_z-amiga_benchmark_barrel_distance)*65536;
                p->zone=p->s_zone=(int16_t)index;
                p->roompt=p->s_roompt=p->old_roompt=p->s_old_roompt=room;
                p->yoff=p->s_yoff=p->oldyoff=p->p_yoff=p->tyoff=p->s_tyoff=
                    obj_l(g_state.level.data+room+2)-PLAYER_HEIGHT;
                p->angpos=p->s_angpos=0;
                g_state.infinite_health=true;
                initial_x=p->xoff;initial_z=p->zoff;
            }
        }
        for (int i = 0; i < amiga_benchmark_frames && g_state.running; ++i) {
            if(amiga_benchmark_door_lights && !prepare_amiga_door_lights(&g_state,(unsigned)i)) {
                tear_down_game(&g_state);
                return 1;
            }
            unsigned elapsed_ms=amiga_benchmark_fixed_ticks?(unsigned)i*20:
                (unsigned)((amiga_clock_us()-start)/1000);
            if(amiga_benchmark_route && route_phase<sizeof route_ms/sizeof route_ms[0] && elapsed_ms>=route_ms[route_phase]) {
                amiga_push_key(route_keys[route_phase],false);
                ++route_phase;
                amiga_push_key(route_keys[route_phase],true);
            }
            if(amiga_benchmark_hit_flash && elapsed_ms>=next_hit_ms) {
                g_state.hitcol=0xf00;
                next_hit_ms+=2500;
            }
            if(!amiga_benchmark_route && walking && amiga_benchmark_turn && elapsed_ms>=3600) {
                walking=false;
                amiga_push_key(SDL_SCANCODE_UP,false);
                amiga_push_key(SDL_SCANCODE_RIGHT,true);
                printf("[" AMIGA_DISPLAY_NAME " BENCH] Walked %d frames in %lu ms to (%ld,%ld)\n",ctx.frame_count,
                    (unsigned long)((amiga_clock_us()-start)/1000), (long)g_state.plr1.xoff,(long)g_state.plr1.zoff);
            }
            if(benchmark_barrel && i==30) {
                /* Send ordinary lethal damage through objects_update. */
                int lives=NASTY_LIVES(*benchmark_barrel);
                benchmark_barrel->raw[19]=(uint8_t)(lives>0?lives:1);
            }
            if(i%20==0) {
                uint64_t start_audio=SDL_GetPerformanceCounter();
                audio_play_sample(21,255);
                amiga_profile_stage(AMIGA_STAGE_BENCH_AUDIO,start_audio);
            }
            int before_frame = ctx.frame_count;
            game_loop_tick(&g_state, &ctx);
            turn_observed |= initial_angle!=g_state.plr1.angpos;
            if (ctx.frame_count == before_frame) SDL_Delay(1);
            else amiga_yield_game_task();
        }
        printf("[" AMIGA_DISPLAY_NAME " BENCH] %d rendered frames in %lu ms, menu=%d\n", ctx.frame_count,
               (unsigned long)((amiga_clock_us() - start) / 1000), ctx.ingame_menu_open);
        printf("[" AMIGA_DISPLAY_NAME " LOAD] shared=%lu ms level=%lu ms\n",
               (unsigned long)((level_started-load_started)/1000),
               (unsigned long)((level_loaded-level_started)/1000));
        amiga_report_profile();
        if (!amiga_no_audio && (amiga_music_options.source == AMIGA_MUSIC_WAV ||
            amiga_music_options.source == AMIGA_MUSIC_RAM) && !amiga_audio_stream_played()) {
            fprintf(stderr,"[WAV] Benchmark ended before any PCM was submitted to Paula\n");
            tear_down_game(&g_state);
            return 1;
        }
        if(benchmark_barrel)
            printf("[" AMIGA_DISPLAY_NAME " BLAST] target=(%d,%d) zone=%d vect=%d frame=%d\n",
                barrel_x,barrel_z,barrel_zone,obj_w(benchmark_barrel->raw+8),
                obj_w(benchmark_barrel->raw+10));
        if(amiga_benchmark_fire)amiga_push_key(SDL_SCANCODE_LCTRL,false);
        if(amiga_benchmark_route)amiga_push_key(route_keys[route_phase],false);
        if(amiga_benchmark_walk || amiga_benchmark_route) {
            amiga_push_key(SDL_SCANCODE_UP,false);
            printf("[" AMIGA_DISPLAY_NAME " BENCH] position (%ld,%ld) -> (%ld,%ld)\n", (long)initial_x,(long)initial_z,
                (long)g_state.plr1.xoff,(long)g_state.plr1.zoff);
        }
        if(amiga_benchmark_turn) {
            amiga_push_key(SDL_SCANCODE_RIGHT,false);
            printf("[" AMIGA_DISPLAY_NAME " BENCH] camera angle %d -> %d\n",initial_angle,g_state.plr1.angpos);
            if(!turn_observed) {
                fprintf(stderr,"[" AMIGA_DISPLAY_NAME " BENCH] camera did not turn\n");
                tear_down_game(&g_state);
                return 1;
            }
        }
    } else
#endif
    play_game(&g_state);
    tear_down_game(&g_state);

    /* OSFriendlyExit is a no-op on PC */

    printf("\n=== Exit (code 0) ===\n");
    ab3d_log_shutdown();
    return 0;
#endif
}
