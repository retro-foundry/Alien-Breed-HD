#include "cd_music.h"
#include "logging.h"

#include <SDL.h>
#include <dpmi.h>
#include <stdlib.h>
#include <string.h>
#include <sys/movedata.h>

enum {
    MSCDEX = 0x2f, MSCDEX_INSTALLED = 0x1500, MSCDEX_DRIVES = 0x150d,
    MSCDEX_REQUEST = 0x1510, IOCTL_IN = 3, IOCTL_OUT = 12,
    PLAY_AUDIO = 132, STOP_AUDIO = 133, STATUS_BUSY = 0x0200, STATUS_ERROR = 0x8000,
    DEVICE_STATUS = 6, MEDIA_CHANGE = 9, AUDIO_STATUS = 15,
    DOOR_OPEN = 0x01, DISC_ABSENT = 0x08, MEDIA_CHANGED = 0xff,
    REQUEST_BUFFER = 32, DOS_BUFFER_SIZE = 64
};

static int segment = -1, selector, drive = -1, media_drive = -1;
static uint8_t drives[26];
static unsigned drive_count;
static CdTrackSelection wanted_tracks;
static uint32_t toc[CD_EXTENDED_TRACK_COUNT + 1], next_poll;
static int volume = 100;
static uint8_t original_channels[9];
static bool saved_channels;
static unsigned available_track_count;

static void put16(uint8_t *bytes, unsigned value)
{
    bytes[0] = (uint8_t)value;
    bytes[1] = (uint8_t)(value >> 8);
}

static void put32(uint8_t *bytes, uint32_t value)
{
    put16(bytes, value);
    put16(bytes + 2, value >> 16);
}

static unsigned request(int unit, uint8_t *packet, unsigned size)
{
    __dpmi_regs regs = {0};
    uint8_t status[2];
    unsigned address = (unsigned)segment << 4;
    packet[0] = (uint8_t)size;
    dosmemput(packet, size, address);
    regs.x.ax = MSCDEX_REQUEST;
    regs.x.cx = (uint16_t)unit;
    regs.x.es = (uint16_t)segment;
    if (__dpmi_int(MSCDEX, &regs) != 0 || (regs.x.flags & 1))
        return STATUS_ERROR;
    dosmemget(address + 3, sizeof(status), status);
    return status[0] | (unsigned)status[1] << 8;
}

static unsigned ioctl(int unit, unsigned command, uint8_t *data, unsigned size)
{
    uint8_t packet[26] = {0};
    unsigned address = ((unsigned)segment << 4) + REQUEST_BUFFER;
    packet[2] = (uint8_t)command;
    put16(packet + 14, REQUEST_BUFFER);
    put16(packet + 16, (unsigned)segment);
    put16(packet + 18, size);
    dosmemput(data, size, address);
    unsigned status = request(unit, packet, sizeof(packet));
    if (!(status & STATUS_ERROR) && command == IOCTL_IN)
        dosmemget(address, size, data);
    return status;
}

static bool disc_present(int unit, unsigned *result)
{
    uint8_t status[5] = {DEVICE_STATUS};
    *result = ioctl(unit, IOCTL_IN, status, sizeof(status));
    /* The returned dword starts at byte 1. Door open is bit 0 and
     * media absent is bit 11, independently of the audio busy bit. */
    return !(*result & STATUS_ERROR) && !(status[1] & DOOR_OPEN) && !(status[2] & DISC_ABSENT);
}

static uint32_t msf_sector(const uint8_t msf[4])
{
    /* MSCDEX Red Book positions are frame, second, minute, zero in memory. */
    return ((uint32_t)msf[2] * 60 + msf[1]) * CD_SECTORS_PER_SECOND + msf[0];
}

static unsigned read_toc(int unit)
{
    uint8_t disk[7] = {10};
    if ((ioctl(unit, IOCTL_IN, disk, sizeof(disk)) & STATUS_ERROR) ||
        disk[1] != 1 || (disk[2] != CD32_TRACK_COUNT && disk[2] != CD_EXTENDED_TRACK_COUNT))
        return 0;
    unsigned count = disk[2];
    toc[count] = msf_sector(disk + 3);
    for (unsigned i = 0; i < count; ++i) {
        uint8_t track[7] = {11, (uint8_t)(i + 1)};
        unsigned expected = i == 0 && count == CD32_TRACK_COUNT ? 0x40 : 0;
        if ((ioctl(unit, IOCTL_IN, track, sizeof(track)) & STATUS_ERROR) ||
            (track[6] & 0x40) != expected)
            return 0;
        toc[i] = msf_sector(track + 2);
    }
    return toc[0] >= 150 && cd_music_matches_toc(toc, count) ? count : 0;
}

static void apply_volume(void)
{
    if (drive < 0 || !saved_channels) return;
    uint8_t channels[sizeof(original_channels)];
    memcpy(channels, original_channels, sizeof(channels));
    channels[0] = 3;
    for (unsigned i = 2; i < sizeof(channels); i += 2)
        channels[i] = (uint8_t)((channels[i] * volume + 50) / 100);
    ioctl(drive, IOCTL_OUT, channels, sizeof(channels));
}

static void stop_drive(void)
{
    if (drive < 0) return;
    uint8_t packet[13] = {0};
    packet[2] = STOP_AUDIO;
    request(drive, packet, sizeof(packet));
    if (saved_channels) {
        original_channels[0] = 3;
        ioctl(drive, IOCTL_OUT, original_channels, sizeof(original_channels));
    }
    saved_channels = false;
    drive = -1;
}

void cd_music_init(void)
{
    const char *enabled = getenv("AB3D_DOS_SOUND");
    if (enabled && strcmp(enabled, "0") == 0) return;
    __dpmi_regs regs = {0};
    regs.x.ax = MSCDEX_INSTALLED;
    if (__dpmi_int(MSCDEX, &regs) != 0 || !regs.x.bx || regs.x.bx > sizeof(drives))
        return;
    unsigned count = regs.x.bx;
    segment = __dpmi_allocate_dos_memory(DOS_BUFFER_SIZE / 16, &selector);
    if (segment < 0) return;
    memset(&regs, 0, sizeof(regs));
    regs.x.ax = MSCDEX_DRIVES;
    regs.x.es = (uint16_t)segment;
    if (__dpmi_int(MSCDEX, &regs) == 0 && !(regs.x.flags & 1)) {
        dosmemget((unsigned)segment << 4, count, drives);
        drive_count = count;
    }
}

void cd_music_play(CdTrackSelection tracks)
{
    stop_drive();
    wanted_tracks = tracks;
    available_track_count = 0;
    media_drive = -1;
    next_poll = SDL_GetTicks() + 1000;
    if (!tracks.cd32 && !tracks.extended) return;

    for (unsigned i = 0; i < drive_count; ++i) {
        int unit = drives[i];
        unsigned status;
        if (unit >= 26 || !disc_present(unit, &status)) continue;
        uint8_t change[2] = {MEDIA_CHANGE};
        ioctl(unit, IOCTL_IN, change, sizeof(change));
        unsigned count = read_toc(unit);
        if (!count) continue;
        unsigned track = count == CD32_TRACK_COUNT ? tracks.cd32 : tracks.extended;
        if (!track || track > count) continue;
        if (volume == 0) {
            available_track_count = count;
            media_drive = unit;
            return;
        }
        uint8_t packet[22] = {0};
        packet[2] = PLAY_AUDIO;
        /* HSG addresses begin 150 sectors after Red Book 00:00:00. */
        put32(packet + 14, toc[track - 1] - 150);
        put32(packet + 18, toc[track] - toc[track - 1]);
        original_channels[0] = 4;
        saved_channels = !(ioctl(unit, IOCTL_IN, original_channels, sizeof(original_channels)) & STATUS_ERROR);
        if (request(unit, packet, sizeof(packet)) & STATUS_ERROR) {
            ab3d_log_printf("[CD] Drive %c: could not play track %u\n", 'A' + unit, track);
            saved_channels = false;
            continue;
        }
        drive = unit;
        media_drive = unit;
        available_track_count = count;
        apply_volume();
        next_poll = SDL_GetTicks() + 1000;
        ab3d_log_printf("[CD] Playing track %u from %c: (%s)\n", track, 'A' + drive,
                        count == CD32_TRACK_COUNT ? "CD32" : "extended soundtrack");
        return;
    }
}

bool cd_music_available(void) { return available_track_count != 0; }
bool cd_music_extended_available(void) { return available_track_count == CD_EXTENDED_TRACK_COUNT; }

bool cd_music_update(void)
{
    if ((!wanted_tracks.cd32 && !wanted_tracks.extended) || !drive_count) return false;
    uint32_t now = SDL_GetTicks();
    if ((int32_t)(now - next_poll) >= 0) {
        next_poll = now + 1000;
        if (media_drive < 0) {
            cd_music_play(wanted_tracks);
            return drive >= 0 || (media_drive >= 0 && volume == 0);
        }
        unsigned result;
        if (!disc_present(media_drive, &result)) {
            stop_drive();
            media_drive = -1;
            available_track_count = 0;
            return false;
        }
        uint8_t change[2] = {MEDIA_CHANGE};
        if (!(ioctl(media_drive, IOCTL_IN, change, sizeof(change)) & STATUS_ERROR) && change[1] == MEDIA_CHANGED) {
            cd_music_play(wanted_tracks);
            return drive >= 0 || (media_drive >= 0 && volume == 0);
        }
        if (drive >= 0) {
            uint8_t status[11] = {AUDIO_STATUS};
            unsigned audio_result = ioctl(drive, IOCTL_IN, status, sizeof(status));
            if (!(audio_result & STATUS_ERROR)) result = audio_result;
            if (!(result & STATUS_BUSY)) {
                if (wanted_tracks.once)
                    cd_music_stop();
                else
                    cd_music_play(wanted_tracks);
            }
        }
    }
    return drive >= 0 || (media_drive >= 0 && volume == 0);
}

void cd_music_stop(void)
{
    stop_drive();
    wanted_tracks = (CdTrackSelection){0};
}

void cd_music_set_volume(int value)
{
    int previous = volume;
    if (value == previous) return;
    volume = value;
    if (!volume)
        stop_drive();
    else if (!previous && (wanted_tracks.cd32 || wanted_tracks.extended))
        cd_music_play(wanted_tracks);
    else
        apply_volume();
}

void cd_music_shutdown(void)
{
    cd_music_stop();
    if (segment >= 0) __dpmi_free_dos_memory(selector);
    segment = -1;
    drive_count = 0;
    available_track_count = 0;
    media_drive = -1;
}
