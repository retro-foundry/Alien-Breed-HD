#ifndef AB3D_AMIGA_PLATFORM_H
#define AB3D_AMIGA_PLATFORM_H
#include <SDL.h>
#include <stdint.h>
#include <stdbool.h>
#include "game_state.h"
#ifdef AB3D_AMIGA_AGA
#define AMIGA_DISPLAY_NAME "AGA"
void amiga_aga_set_scene(SDL_Window *window, int scene);
#else
#define AMIGA_DISPLAY_NAME "RTG"
#endif

/* The screen selection happens before renderer allocation. */
int amiga_select_mode(int *width, int *height);
void amiga_report_fast_memory_failure(const char *purpose,size_t bytes);
void amiga_show_fatal_error(const char *message);
void amiga_apply_settings(GameState *state);
SDL_Window *amiga_open_auxiliary_window(SDL_Window *game, int min_width, int min_height, const char *purpose);
void amiga_close_auxiliary_window(SDL_Window *extra, SDL_Window *game);
void amiga_parse_args(int argc, char **argv);
extern int amiga_benchmark_frames;
extern int amiga_benchmark_level;
extern bool amiga_benchmark_turn;
extern bool amiga_benchmark_walk;
extern bool amiga_benchmark_route;
extern bool amiga_benchmark_hit_flash;
extern bool amiga_benchmark_fire;
extern bool amiga_benchmark_water_drop;
extern bool amiga_benchmark_door_lights;
extern bool amiga_benchmark_fixed_ticks;
extern int amiga_benchmark_barrel;
extern int amiga_benchmark_barrel_distance;
extern bool amiga_disable_gun_cache;
extern bool amiga_verify_gun_cache;
extern bool amiga_verify_water_filter;
extern bool amiga_fps_log;
extern bool amiga_no_audio;
extern bool amiga_direct_rtg;
extern bool amiga_coarse_profile;
extern bool amiga_static_scene_cache;
extern bool amiga_generated_wall_code;
extern bool amiga_verify_scene_cache;
extern bool amiga_verify_native_walls;
extern bool amiga_verify_native_water;
extern bool amiga_verify_native_sprites;
extern bool amiga_verify_native_polygons;
extern unsigned amiga_native_poly_fast,amiga_native_poly_verified;
extern unsigned amiga_native_sprites_verified;
extern bool amiga_verify_floor_math;
extern bool amiga_verify_zone_order;
extern unsigned amiga_order_side_reuses,amiga_order_reuses_verified;
enum {
    AMIGA_STAGE_SETUP, AMIGA_STAGE_WORLD, AMIGA_STAGE_BACKDROP,
    AMIGA_STAGE_WALL, AMIGA_STAGE_FLOOR, AMIGA_STAGE_OBJECT, AMIGA_STAGE_HUD,
    AMIGA_STAGE_LOGIC, AMIGA_STAGE_ORDER, AMIGA_STAGE_AI,
    AMIGA_STAGE_HISTORY, AMIGA_STAGE_FLASH, AMIGA_STAGE_WATER, AMIGA_STAGE_FLOOR_RASTER,
    AMIGA_STAGE_YIELD, AMIGA_STAGE_BENCH_AUDIO, AMIGA_STAGE_AUDIO_CALL,
    AMIGA_STAGE_BILLBOARD, AMIGA_STAGE_BILLBOARD_CLIP, AMIGA_STAGE_BILLBOARD_INDEX,
    AMIGA_STAGE_BLAST, AMIGA_STAGE_OBJECT_SELECT, AMIGA_STAGE_BILLBOARD_NARROW,
    AMIGA_STAGE_SPRITE_GROUPS, AMIGA_STAGE_SPRITE_ROWS, AMIGA_STAGE_SPRITE_COLUMNS,
    AMIGA_STAGE_POLYGON, AMIGA_STAGE_WATER_TINT, AMIGA_STAGE_WATER_SPANS, AMIGA_STAGE_OCCLUDER,
    AMIGA_STAGE_COUNT
};
void amiga_profile_stage(unsigned stage,uint64_t start);
void amiga_push_key(SDL_Scancode code, bool down);
void amiga_audio_report(void);
/* 1 active, 0 bypassed, -1 unavailable or not driving the pin. */
int amiga_paula_filter_state(void);
bool amiga_begin_world_canvas(SDL_Renderer *renderer,const uint16_t *source,
                              const SDL_Rect *areas,unsigned count);
void amiga_end_world_canvas(SDL_Renderer *renderer);
void amiga_prepare_flash_luts(void);
void amiga_release_flash_luts(void);
bool amiga_copy_hit_world(SDL_Renderer *renderer,const uint16_t *source,int width,int height,
                          const SDL_Rect *dest,unsigned alpha,bool allow_direct,int *direct_canvas);
bool amiga_can_borrow_world_canvas(SDL_Renderer *renderer);
void amiga_restore_world_canvas(SDL_Renderer *renderer,uint16_t *destination);
bool amiga_render_history_valid(SDL_Window *window);
#ifdef AB3D_AMIGA_AGA
/* A planar page cannot be borrowed as an RGB565 render target. */
static inline uint16_t *amiga_lock_render_page(SDL_Window *window,const uint16_t *history)
{ (void)window; (void)history; return NULL; }
static inline bool amiga_read_render_history(SDL_Window *window,uint16_t *history)
{ (void)window; (void)history; return false; }
#else
uint16_t *amiga_lock_render_page(SDL_Window *window,const uint16_t *history);
bool amiga_read_render_history(SDL_Window *window,uint16_t *history);
#endif
void amiga_discard_render_history(void);
void amiga_copy_world(SDL_Renderer *renderer, const uint16_t *source,
                      int width, int height, const SDL_Rect *dest);
void amiga_prepare_hud_texture(SDL_Texture *texture,unsigned slots);
void amiga_prepare_hud_blit(SDL_Renderer *renderer,SDL_Texture *texture,const SDL_Rect *source,
                            int width,int height,unsigned slot);
void amiga_copy_hud_texture(SDL_Renderer *renderer,SDL_Texture *texture,const SDL_Rect *source,
                            const SDL_Rect *destination,unsigned slot);
void amiga_prepare_hud_bar(SDL_Texture *texture);
void amiga_draw_hud_bar(SDL_Renderer *renderer,SDL_Texture *texture,const SDL_Rect *track,int rows);
void amiga_draw_automap(SDL_Renderer *renderer,const SDL_Rect *view,int count,
                        const int *x0,const int *y0,const int *x1,const int *y1,const uint16_t *colors);
bool amiga_save_menu_background(SDL_Renderer *renderer);
bool amiga_menu_background_ready(SDL_Renderer *renderer);
void amiga_restore_menu_background_rect(SDL_Renderer *renderer,const SDL_Rect *rect);
void amiga_release_menu_background(SDL_Renderer *renderer);
void amiga_yield_game_task(void);
uint64_t amiga_clock_us(void);
bool amiga_profile_active(void);
void amiga_record_render(uint64_t elapsed_ticks);
void amiga_record_present(uint64_t start,uint64_t end);
void amiga_record_frame_time(const GameState *state,uint64_t ticks,uint64_t start,uint64_t end);
void amiga_record_hud_fps(unsigned fps);
void amiga_reset_profile(void);
void amiga_report_profile(void);
void amiga_report_fps_sample(const GameState *state,unsigned frames,uint64_t ticks,uint64_t slowest);
void renderer_amiga_scene_report(void);
#endif
