#include "cd_music.h"

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>

EM_JS(void, web_cd_init, (const CdTrackLayout *cd32, unsigned cd32_count,
                         const CdTrackLayout *extended, unsigned extended_count,
                         unsigned sector_bytes, unsigned wav_header_max,
                         const char *cd32_name, const char *extended_name,
                         const char *extended_legacy_name, const char *extended_cue), {
    if (window.ab3dCdMusic) {
        const tracks = (layout, count) => Array.from({length: count}, (_, i) => {
            const offset = (layout >>> 2) + 2 * i;
            return { size: HEAPU32[offset] * sector_bytes, skip: HEAPU32[offset + 1] * sector_bytes };
        });
        window.ab3dCdMusic.init({
            cd32: tracks(cd32, cd32_count),
            extended: tracks(extended, extended_count),
            wavHeaderMax: wav_header_max,
            cd32Name: UTF8ToString(cd32_name),
            extendedName: UTF8ToString(extended_name),
            extendedLegacyName: UTF8ToString(extended_legacy_name),
            extendedCue: UTF8ToString(extended_cue)
        });
    }
});

EM_JS(void, web_cd_play, (unsigned cd32, unsigned extended, int once), {
    if (window.ab3dCdMusic) window.ab3dCdMusic.play(cd32, extended, Boolean(once));
});

EM_JS(int, web_cd_playing, (), {
    return window.ab3dCdMusic && window.ab3dCdMusic.serving() ? 1 : 0;
});

EM_JS(int, web_cd_available, (), {
    return window.ab3dCdMusic && window.ab3dCdMusic.available() ? 1 : 0;
});

EM_JS(int, web_cd_extended_available, (), {
    return window.ab3dCdMusic && window.ab3dCdMusic.extendedAvailable() ? 1 : 0;
});

EM_JS(int, web_cd_pending, (), {
    return window.ab3dCdMusic && window.ab3dCdMusic.pending() ? 1 : 0;
});

EM_JS(void, web_cd_volume, (int volume), {
    if (window.ab3dCdMusic) window.ab3dCdMusic.volume(volume);
});

EM_JS(void, web_cd_shutdown, (), {
    if (window.ab3dCdMusic) window.ab3dCdMusic.shutdown();
});

void cd_music_init(void)
{
    web_cd_init(cd32_track_layout, CD32_TRACK_COUNT, cd_extended_track_layout,
                CD_EXTENDED_TRACK_COUNT, CD_SECTOR_BYTES, CD_WAV_HEADER_MAX,
                CD32_ARCHIVE_NAME, CD_EXTENDED_ARCHIVE_NAME, CD_EXTENDED_LEGACY_ARCHIVE_NAME,
                CD_EXTENDED_CUE_NAME);
}

void cd_music_play(CdTrackSelection tracks) { web_cd_play(tracks.cd32, tracks.extended, tracks.once); }
bool cd_music_available(void) { return web_cd_available() != 0; }
bool cd_music_extended_available(void) { return web_cd_extended_available() != 0; }
bool cd_music_update(void) { return web_cd_playing() != 0; }
bool cd_music_pending(void) { return web_cd_pending() != 0; }
void cd_music_stop(void) { web_cd_play(0, 0, 0); }
void cd_music_set_volume(int volume) { web_cd_volume(volume); }
void cd_music_shutdown(void) { web_cd_shutdown(); }
#endif
