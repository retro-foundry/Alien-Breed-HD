/*
 * settings.h - Optional INI next to executable (start level, cheats).
 */

#ifndef SETTINGS_H
#define SETTINGS_H

#include "game_state.h"

/* Load ab3d.ini or ab3d.ini.template from SDL_GetBasePath(). Call after SDL_Init. */
void settings_load(GameState *state);

/* Persist runtime main-menu options that are safe to change while playing. */
void settings_save_menu_options(const GameState *state);
int settings_cd_music_volume(void);
void settings_set_cd_music_volume(int volume);

#if !defined(AB3D_DOS) && !defined(AB3D_AMIGA) && !defined(__EMSCRIPTEN__)
/* Empty when the desktop should look for the archive beside the executable. */
const char *settings_cd_music_path(void);
#endif

/* One-line summary of INI-backed fields (same values as at startup). Call where useful for logs. */
void settings_log_recap(const GameState *state);

#endif
