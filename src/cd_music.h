#ifndef CD_MUSIC_H
#define CD_MUSIC_H

#include <stdbool.h>
#include <stdint.h>

enum { CD_TRACK_COUNT = 6, CD_SECTOR_BYTES = 2352, CD_SECTORS_PER_SECOND = 75 };
#define CD_ARCHIVE_NAME "Alien-Breed-3D_Amiga-CD32_EN.zip"

typedef struct {
    uint32_t sectors;
    uint32_t pregap;
} CdTrackLayout;

extern const CdTrackLayout cd_track_layout[CD_TRACK_COUNT];

unsigned cd_music_level_track(unsigned level);
bool cd_music_matches_toc(const uint32_t starts[CD_TRACK_COUNT + 1]);

/* Playback of one looping track. All calls are made on the game thread.
 * update returns true when the CD owns the scene, including while muted. */
void cd_music_init(void);
bool cd_music_available(void);
void cd_music_play(unsigned track);
bool cd_music_update(void);
void cd_music_stop(void);
void cd_music_set_volume(int volume);
void cd_music_set_mix_volume(int master_volume, int cd_volume);
void cd_music_shutdown(void);

#endif
