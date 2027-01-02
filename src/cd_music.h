#ifndef CD_MUSIC_H
#define CD_MUSIC_H

#include <stdbool.h>
#include <stdint.h>

enum {
    CD32_TRACK_COUNT = 6, CD_EXTENDED_TRACK_COUNT = 12,
    CD_SECTOR_BYTES = 2352, CD_SECTORS_PER_SECOND = 75, CD_WAV_HEADER_MAX = 65536
};
#define CD32_ARCHIVE_NAME "Alien-Breed-3D_Amiga-CD32_EN.zip"
#define CD_EXTENDED_ARCHIVE_NAME "Alien-Breed-3D_Extended-Soundtrack-CD.zip"
#define CD_EXTENDED_LEGACY_ARCHIVE_NAME "Alien-Breed-3D_Extended-Soundtrack.zip"
#define CD_EXTENDED_CUE_NAME "Alien Breed 3D (Extended Soundtrack).cue"

typedef struct {
    uint32_t sectors;
    uint32_t pregap;
} CdTrackLayout;

typedef struct {
    unsigned cd32;
    unsigned extended;
    bool once;
} CdTrackSelection;

extern const CdTrackLayout cd32_track_layout[CD32_TRACK_COUNT];
extern const CdTrackLayout cd_extended_track_layout[CD_EXTENDED_TRACK_COUNT];

bool cd_music_matches_toc(const uint32_t *starts, unsigned count);

/* Playback of one track. All calls are made on the game thread.
 * update returns true when the CD owns the scene, including while muted. */
void cd_music_init(void);
bool cd_music_available(void);
bool cd_music_extended_available(void);
void cd_music_play(CdTrackSelection tracks);
void cd_music_play_title(void);
void cd_music_play_level(unsigned level);
void cd_music_play_credits(void);
bool cd_music_update(void);
#ifdef __EMSCRIPTEN__
bool cd_music_pending(void);
#endif
void cd_music_stop(void);
void cd_music_set_volume(int volume);
void cd_music_set_mix_volume(int master_volume, int cd_volume);
void cd_music_shutdown(void);

#endif
