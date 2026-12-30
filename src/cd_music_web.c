#include "cd_music.h"

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>

EM_JS(void, web_cd_init, (const uint32_t *layout, unsigned count, unsigned sector_bytes), {
    if (window.ab3dCdMusic) {
        const tracks = [];
        for (let i = 0; i < count; ++i) {
            const offset = (layout >>> 2) + 2 * i;
            tracks.push({
                size: HEAPU32[offset] * sector_bytes,
                skip: HEAPU32[offset + 1] * sector_bytes
            });
        }
        window.ab3dCdMusic.init(tracks);
    }
});

EM_JS(void, web_cd_play, (unsigned track), {
    if (window.ab3dCdMusic) window.ab3dCdMusic.play(track);
});

EM_JS(int, web_cd_playing, (), {
    return window.ab3dCdMusic && window.ab3dCdMusic.serving() ? 1 : 0;
});

EM_JS(int, web_cd_available, (), {
    return window.ab3dCdMusic && window.ab3dCdMusic.available() ? 1 : 0;
});

EM_JS(void, web_cd_volume, (int volume), {
    if (window.ab3dCdMusic) window.ab3dCdMusic.volume(volume);
});

EM_JS(void, web_cd_shutdown, (), {
    if (window.ab3dCdMusic) window.ab3dCdMusic.shutdown();
});

void cd_music_init(void)
{
    uint32_t layout[CD_TRACK_COUNT * 2];
    for (unsigned i = 0; i < CD_TRACK_COUNT; ++i) {
        layout[i * 2] = cd_track_layout[i].sectors;
        layout[i * 2 + 1] = cd_track_layout[i].pregap;
    }
    web_cd_init(layout, CD_TRACK_COUNT, CD_SECTOR_BYTES);
}

void cd_music_play(unsigned track) { web_cd_play(track); }
bool cd_music_available(void) { return web_cd_available() != 0; }
bool cd_music_update(void) { return web_cd_playing() != 0; }
void cd_music_stop(void) { web_cd_play(0); }
void cd_music_set_volume(int volume) { web_cd_volume(volume); }
void cd_music_shutdown(void) { web_cd_shutdown(); }
#endif
