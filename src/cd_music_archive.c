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
    uint32_t size;
    uint16_t method;
} ZipTrack;

typedef enum {
    ARCHIVE_CD32, ARCHIVE_EXTENDED_BIN, ARCHIVE_EXTENDED_WAV, ARCHIVE_EXTENDED_ALBUM_WAV
} ArchiveFormat;

static SDL_RWops *archive;
static ZipTrack tracks[CD_EXTENDED_TRACK_COUNT];
static ArchiveFormat archive_format;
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

static unsigned wav_track_number(const char *name)
{
    const char *base = strrchr(name, '/');
    const char *extension = strrchr(name, '.');
    if (!extension || SDL_strcasecmp(extension, ".wav") != 0) return 0;
    const char *number = base ? base + 1 : name;
    unsigned track = 0;
    for (;;) {
        if (extension - number >= 3 && number[0] >= '0' && number[0] <= '9' &&
            number[1] >= '0' && number[1] <= '9' && number[2] == ' ')
            track = (unsigned)(number[0] - '0') * 10 + (unsigned)(number[1] - '0');
        number = strstr(number, " - ");
        if (!number) return track;
        number += 3;
    }
}

static bool index_tracks(ArchiveFormat format)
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

    const bool cd32 = format == ARCHIVE_CD32;
    const bool wav = format >= ARCHIVE_EXTENDED_WAV;
    const char *cue = cd32 ? "Alien Breed 3D (Europe).cue" : CD_EXTENDED_CUE_NAME;
    const CdTrackLayout *layout = cd32 ? cd32_track_layout : cd_extended_track_layout;
    unsigned track_count = cd32 ? CD32_TRACK_COUNT : CD_EXTENDED_TRACK_COUNT;
    bool cue_found = wav;
    unsigned found = 0;
    memset(tracks, 0, sizeof(tracks));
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
        char name[512];
        bool named = name_size < sizeof(name) && read_at(position, name, name_size);
        position += fields;
        if (!named || memchr(name, '\0', name_size))
            continue;
        name[name_size] = '\0';
        if (!wav && strcmp(name, cue) == 0)
            cue_found = !cd32 || le32(entry + 16) == 0xb2fe7e26;

        unsigned number;
        if (wav) {
            number = wav_track_number(name);
            if (format == ARCHIVE_EXTENDED_ALBUM_WAV && number >= 12) {
                if (number != 13) continue;
                number = 12;
            }
        } else {
            for (number = 1; number <= track_count; ++number) {
                char expected[64];
                snprintf(expected, sizeof(expected),
                         cd32 ? "Alien Breed 3D (Europe) (Track %u).bin" : "Track %02u.bin",
                         number);
                if (strcmp(name, expected) == 0) break;
            }
        }
        if (!number || number > track_count) continue;

        unsigned i = number - 1;
        uint32_t pcm_size = layout[i].sectors * CD_SECTOR_BYTES;
        uint32_t raw_size = le32(entry + 24);
        uint32_t compressed = le32(entry + 20);
        uint32_t offset = le32(entry + 42);
        uint16_t method = le16(entry + 10);
        bool correct_size = wav ? raw_size >= pcm_size + 44 &&
                                  raw_size <= pcm_size + CD_WAV_HEADER_MAX : raw_size == pcm_size;
        if (tracks[i].compressed || (le16(entry + 8) & 1) ||
            le16(entry + 34) != 0 || !correct_size ||
            (method != 0 && method != 8) || (method == 0 && compressed != raw_size) ||
            !compressed || compressed > raw_size + 1024 * 1024 ||
            offset > directory_offset || directory_offset - offset < ZIP_LOCAL_BYTES)
            return false;
        tracks[i] = (ZipTrack){ offset, compressed, raw_size, method };
        ++found;
    }
    return found == track_count && cue_found;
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

    int raw_size = (int)track->size;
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

static bool extract_wave_pcm(uint8_t *bytes, uint32_t size, uint32_t pcm_size)
{
    if (size < 44 || memcmp(bytes, "RIFF", 4) != 0 ||
        le32(bytes + 4) != size - 8 || memcmp(bytes + 8, "WAVE", 4) != 0)
        return false;

    bool format_ok = false;
    for (uint32_t offset = 12; size - offset >= 8;) {
        const uint8_t *chunk = bytes + offset;
        uint32_t length = le32(chunk + 4);
        offset += 8;
        if (length > size - offset) return false;
        const uint8_t *data = bytes + offset;
        if (memcmp(chunk, "fmt ", 4) == 0)
            format_ok = length >= 16 && le16(data) == 1 && le16(data + 2) == 2 &&
                        le32(data + 4) == 44100 && le16(data + 12) == 4 && le16(data + 14) == 16;
        if (memcmp(chunk, "data", 4) == 0) {
            if (!format_ok || length != pcm_size) return false;
            memmove(bytes, data, length);
            return true;
        }
        offset += length;
        if ((length & 1) && offset < size) ++offset;
    }
    return false;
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

static bool open_archive(const char *name, bool configured)
{
    char executable_path[2048];
    const char *path = name;
    if (!archive_path_is_absolute(name)) {
        io_make_exe_path(executable_path, sizeof(executable_path), name);
        path = executable_path;
    }
    archive = SDL_RWFromFile(path, "rb");
    if (!archive) {
        if (configured)
            ab3d_log_printf("[CD] Could not open cd_music_path '%s': %s\n", path, SDL_GetError());
        return false;
    }
    for (unsigned type = ARCHIVE_CD32; type <= ARCHIVE_EXTENDED_ALBUM_WAV; ++type) {
        if (!index_tracks((ArchiveFormat)type)) continue;
        archive_format = (ArchiveFormat)type;
        ab3d_log_printf("[CD] Loaded track index from %s (%s)\n", path,
                       archive_format == ARCHIVE_CD32 ? "CD32" : "extended soundtrack");
        return true;
    }
    ab3d_log_printf("[CD] Unsupported or damaged soundtrack archive: %s\n", path);
    cd_music_shutdown();
    return false;
}

void cd_music_init(void)
{
    const char *configured = settings_cd_music_path();
    if (*configured)
        open_archive(configured, true);
    else if (!open_archive(CD_EXTENDED_ARCHIVE_NAME, false) &&
             !open_archive(CD_EXTENDED_LEGACY_ARCHIVE_NAME, false))
        open_archive(CD32_ARCHIVE_NAME, false);
}

bool cd_music_available(void)
{
    return archive != NULL;
}

bool cd_music_extended_available(void)
{
    return archive && archive_format != ARCHIVE_CD32;
}

void cd_music_play(CdTrackSelection selection)
{
    cd_music_stop();
    if (!archive) return;
    bool cd32 = archive_format == ARCHIVE_CD32;
    unsigned track = cd32 ? selection.cd32 : selection.extended;
    if (track < (cd32 ? 2 : 1) || track > (cd32 ? CD32_TRACK_COUNT : CD_EXTENDED_TRACK_COUNT))
        return;
    unsigned index = track - 1;
    const CdTrackLayout *layout = cd32 ? &cd32_track_layout[index] : &cd_extended_track_layout[index];
    uint8_t *pcm = read_track(index);
    uint32_t skip = layout->pregap * CD_SECTOR_BYTES;
    uint32_t length = (layout->sectors - layout->pregap) * CD_SECTOR_BYTES;
    if (pcm && archive_format >= ARCHIVE_EXTENDED_WAV &&
        !extract_wave_pcm(pcm, tracks[index].size, length)) {
        SDL_free(pcm);
        pcm = NULL;
    }
    if (!pcm) {
        ab3d_log_printf("[CD] Could not decode soundtrack track %u\n", track);
        return;
    }
    if (skip) memmove(pcm, pcm + skip, length);
    playing = audio_play_cd_pcm(pcm, length, !selection.once);
    if (playing)
        ab3d_log_printf("[CD] Playing track %u\n", track);
}

bool cd_music_update(void)
{
    return playing && audio_cd_pcm_playing();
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
