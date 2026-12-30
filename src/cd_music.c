#include "cd_music.h"

/* The supplied CD32 disc's split BIN/CUE. Track 1 is MODE1/2352.
 * Each BIN includes its INDEX 00 area, where present. */
const CdTrackLayout cd_track_layout[CD_TRACK_COUNT] = {
    { 1311, 0 }, { 17427, 224 }, { 22294, 149 },
    { 18383, 149 }, { 26130, 149 }, { 23870, 149 }
};

unsigned cd_music_level_track(unsigned level)
{
    /* CD32 abd CODE+0x31c2 selects (level & 3) + 2, and CODE+0x8ec0
     * adds one for cd.device. CODE+0x44df0 selects 1 for the title. */
    return 3 + (level & 3);
}

void cd_music_set_mix_volume(int master_volume, int cd_volume)
{
    cd_music_set_volume((master_volume * cd_volume + 50) / 100);
}

bool cd_music_matches_toc(const uint32_t starts[CD_TRACK_COUNT + 1])
{
    uint32_t origin = starts[0];
    uint32_t sectors = 0;
    for (unsigned i = 0; i < CD_TRACK_COUNT; ++i) {
        if (starts[i] - origin != sectors + cd_track_layout[i].pregap)
            return false;
        sectors += cd_track_layout[i].sectors;
    }
    uint32_t lead_out = starts[CD_TRACK_COUNT] - origin;
    /* WinUAE's split-BIN CUE reader can also count the last INDEX 00
     * at lead-out. Track starts still match the physical disc exactly. */
    return lead_out == sectors ||
           lead_out == sectors + cd_track_layout[CD_TRACK_COUNT - 1].pregap;
}
