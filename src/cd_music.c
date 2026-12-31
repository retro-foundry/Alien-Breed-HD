#include "cd_music.h"

/* The supplied CD32 disc's split BIN/CUE. Track 1 is MODE1/2352.
 * Each BIN includes its INDEX 00 area, where present. */
const CdTrackLayout cd32_track_layout[CD32_TRACK_COUNT] = {
    { 1311, 0 }, { 17427, 224 }, { 22294, 149 },
    { 18383, 149 }, { 26130, 149 }, { 23870, 149 }
};

/* Sector-aligned album masters produced by tools/package_cd_soundtrack.py. */
const CdTrackLayout cd_extended_track_layout[CD_EXTENDED_TRACK_COUNT] = {
    { 17344, 0 }, { 18340, 0 }, { 25290, 0 }, { 24082, 0 }, { 26015, 0 },
    { 18967, 0 }, { 19329, 0 }, { 23044, 0 }, { 10848, 0 }, { 21017, 0 },
    { 26645, 0 }, { 29400, 0 }
};

void cd_music_play_title(void)
{
    cd_music_play((CdTrackSelection){ .cd32 = 2, .extended = 1 });
}

void cd_music_play_level(unsigned level)
{
    /* CD32 abd CODE+0x31c2 selects (level & 3) + 2, and CODE+0x8ec0
     * adds one for cd.device. CODE+0x44df0 selects 1 for the title. */
    /* Start with the CD32 level themes, then play the remaining level
     * tracks in album order. Track 12 is a listening bonus on the disc. */
    static const unsigned extended_levels[] = {
        8, 2, 5, 4, 3, 6, 7, 9, 10
    };
    cd_music_play((CdTrackSelection){
        .cd32 = 3 + (level & 3),
        .extended = extended_levels[level % (sizeof(extended_levels) / sizeof(extended_levels[0]))]
    });
}

void cd_music_play_credits(void)
{
    cd_music_play((CdTrackSelection){ .extended = 11 });
}

void cd_music_set_mix_volume(int master_volume, int cd_volume)
{
    cd_music_set_volume((master_volume * cd_volume + 50) / 100);
}

bool cd_music_matches_toc(const uint32_t *starts, unsigned count)
{
    const CdTrackLayout *layout;
    if (count == CD32_TRACK_COUNT)
        layout = cd32_track_layout;
    else if (count == CD_EXTENDED_TRACK_COUNT)
        layout = cd_extended_track_layout;
    else
        return false;

    uint32_t origin = starts[0];
    uint32_t sectors = 0;
    for (unsigned i = 0; i < count; ++i) {
        if (starts[i] - origin != sectors + layout[i].pregap)
            return false;
        sectors += layout[i].sectors;
    }
    uint32_t lead_out = starts[count] - origin;
    /* WinUAE's split-BIN CUE reader can also count the last INDEX 00
     * at lead-out. Track starts still match the physical disc exactly. */
    return lead_out == sectors ||
           lead_out == sectors + layout[count - 1].pregap;
}
