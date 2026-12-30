#include "cd_music.h"

#if !defined(AB3D_DOS) && !defined(AB3D_AMIGA) && !defined(__EMSCRIPTEN__)
#include "audio.h"
#include "io.h"
#include "logging.h"
#include "settings.h"

#include <SDL.h>
#include <stdio.h>
#include <string.h>
#include "stb_image.h"

enum { ZIP_END_BYTES = 22, ZIP_ENTRY_BYTES = 46, ZIP_LOCAL_BYTES = 30 };

typedef struct {
    uint32_t offset;
    uint32_t compressed;
    uint16_t method;
} ZipTrack;

static SDL_RWops *archive;
static ZipTrack tracks[CD_TRACK_COUNT];
static uint32_t directory_offset;
static bool playing;

static uint16_t le16(const uint8_t *bytes)
{
    return bytes[0] | (uint16_t)bytes[1] << 8;
}

static uint32_t le32(const uint8_t *bytes)
{
    return le16(bytes) | (uint32_t)le16(bytes + 2) << 16;
}

static bool read_at(Sint64 offset, void *bytes, size_t size)
{
    return SDL_RWseek(archive, offset, RW_SEEK_SET) == offset &&
           SDL_RWread(archive, bytes, 1, size) == size;
}

static bool index_tracks(void)
{
    Sint64 file_size = SDL_RWsize(archive);
    if (file_size < ZIP_END_BYTES || file_size > UINT32_MAX)
        return false;

    size_t tail_size = (size_t)SDL_min(file_size, 65535 + ZIP_END_BYTES);
    uint8_t *tail = SDL_malloc(tail_size);
    if (!tail) return false;
    bool read = read_at(file_size - tail_size, tail, tail_size);
    unsigned entries = 0;
    uint32_t directory_size = 0;
    for (size_t pos = tail_size - ZIP_END_BYTES + 1; read && pos > 0;) {
        const uint8_t *end = tail + --pos;
        if (le32(end) != 0x06054b50 || pos + ZIP_END_BYTES + le16(end + 20) != tail_size)
            continue;
        if (le32(end + 4) == 0 && le16(end + 8) == le16(end + 10)) {
            directory_offset = le32(end + 16);
            directory_size = le32(end + 12);
            if ((Sint64)directory_offset + directory_size <= file_size - (Sint64)tail_size + (Sint64)pos)
                entries = le16(end + 10);
        }
        break;
    }
    SDL_free(tail);
    if (!entries || directory_size > 1024 * 1024)
        return false;

    const char *cue = "Alien Breed 3D (Europe).cue";
    bool cue_found = false;
    unsigned found = 0;
    uint32_t position = directory_offset;
    uint32_t end = directory_offset + directory_size;
    while (entries--) {
        uint8_t entry[ZIP_ENTRY_BYTES];
        if (position > end || end - position < sizeof(entry) ||
            !read_at(position, entry, sizeof(entry)) || le32(entry) != 0x02014b50)
            return false;
        position += sizeof(entry);
        unsigned name_size = le16(entry + 28);
        unsigned fields = name_size + le16(entry + 30) + le16(entry + 32);
        if (fields > end - position)
            return false;
        char name[64];
        bool named = name_size < sizeof(name) && read_at(position, name, name_size);
        position += fields;
        if (!named || memchr(name, '\0', name_size))
            continue;
        name[name_size] = '\0';
        if (strcmp(name, cue) == 0)
            cue_found = le32(entry + 16) == 0xb2fe7e26;

        for (unsigned i = 0; i < CD_TRACK_COUNT; ++i) {
            char expected[64];
            snprintf(expected, sizeof(expected), "Alien Breed 3D (Europe) (Track %u).bin", i + 1);
            if (strcmp(name, expected) != 0) continue;
            uint32_t raw_size = cd_track_layout[i].sectors * CD_SECTOR_BYTES;
            uint32_t compressed = le32(entry + 20);
            uint32_t offset = le32(entry + 42);
            uint16_t method = le16(entry + 10);
            if (tracks[i].compressed || (le16(entry + 8) & 1) ||
                le16(entry + 34) != 0 || le32(entry + 24) != raw_size ||
                (method != 0 && method != 8) || (method == 0 && compressed != raw_size) ||
                !compressed || compressed > raw_size + 1024 * 1024 ||
                offset > directory_offset || directory_offset - offset < ZIP_LOCAL_BYTES)
                return false;
            tracks[i] = (ZipTrack){ offset, compressed, method };
            ++found;
        }
    }
    return found == CD_TRACK_COUNT && cue_found;
}

static uint8_t *read_track(unsigned index)
{
    const ZipTrack *track = &tracks[index];
    uint8_t local[ZIP_LOCAL_BYTES];
    if (!read_at(track->offset, local, sizeof(local)) || le32(local) != 0x04034b50 ||
        (le16(local + 6) & 1) || le16(local + 8) != track->method)
        return NULL;
    uint64_t offset = (uint64_t)track->offset + sizeof(local) + le16(local + 26) + le16(local + 28);
    if (offset + track->compressed > directory_offset)
        return NULL;

    int raw_size = (int)(cd_track_layout[index].sectors * CD_SECTOR_BYTES);
    uint8_t *pcm = SDL_malloc((size_t)raw_size);
    if (!pcm) return NULL;
    bool ok;
    if (track->method == 0) {
        ok = read_at((Sint64)offset, pcm, (size_t)raw_size);
    } else {
        uint8_t *compressed = SDL_malloc(track->compressed);
        ok = compressed && read_at((Sint64)offset, compressed, track->compressed) &&
             stbi_zlib_decode_noheader_buffer((char *)pcm, raw_size,
                 (const char *)compressed, (int)track->compressed) == raw_size;
        SDL_free(compressed);
    }
    if (!ok) {
        SDL_free(pcm);
        return NULL;
    }
    return pcm;
}

static bool archive_path_is_absolute(const char *path)
{
#ifdef _WIN32
    if (path[0] == '\\' ||
        (path[1] == ':' && (path[2] == '/' || path[2] == '\\')))
        return true;
#endif
    return path[0] == '/';
}

void cd_music_init(void)
{
    const char *configured = settings_cd_music_path();
    char executable_path[2048];
    const char *path = configured;
    if (!*configured || !archive_path_is_absolute(configured)) {
        io_make_exe_path(executable_path, sizeof(executable_path),
                         *configured ? configured : CD_ARCHIVE_NAME);
        path = executable_path;
    }
    archive = SDL_RWFromFile(path, "rb");
    if (!archive) {
        if (*configured)
            ab3d_log_printf("[CD] Could not open cd_music_path '%s': %s\n", path, SDL_GetError());
        return;
    }
    memset(tracks, 0, sizeof(tracks));
    if (!index_tracks()) {
        ab3d_log_printf("[CD] Unsupported or damaged CD32 archive: %s\n", path);
        cd_music_shutdown();
        return;
    }
    ab3d_log_printf("[CD] Loaded track index from %s\n", path);
}

bool cd_music_available(void)
{
    return archive != NULL;
}

void cd_music_play(unsigned track)
{
    cd_music_stop();
    if (!archive || track < 2 || track > CD_TRACK_COUNT) return;
    unsigned index = track - 1;
    uint8_t *pcm = read_track(index);
    if (!pcm) {
        ab3d_log_printf("[CD] Could not decode track %u from %s\n", track, CD_ARCHIVE_NAME);
        return;
    }
    const CdTrackLayout *layout = &cd_track_layout[index];
    uint32_t skip = layout->pregap * CD_SECTOR_BYTES;
    uint32_t length = (layout->sectors - layout->pregap) * CD_SECTOR_BYTES;
    memmove(pcm, pcm + skip, length);
    playing = audio_play_cd_pcm(pcm, length);
    if (playing)
        ab3d_log_printf("[CD] Playing track %u\n", track);
}

bool cd_music_update(void)
{
    return playing;
}

void cd_music_stop(void)
{
    if (playing) audio_unload_module();
    playing = false;
}

void cd_music_set_volume(int volume) { audio_set_cd_volume(volume); }

void cd_music_shutdown(void)
{
    cd_music_stop();
    if (archive) SDL_RWclose(archive);
    archive = NULL;
}
#endif
