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
    REQUEST_BUFFER = 32, DOS_BUFFER_SIZE = 64
};

static int segment = -1, selector, drive = -1;
static uint8_t drives[26];
static unsigned drive_count, wanted_track;
static uint32_t toc[CD_TRACK_COUNT + 1], next_poll;
static int volume = 100;
static uint8_t original_channels[9];
static bool saved_channels;
static bool disc_available;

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

static uint32_t msf_sector(const uint8_t msf[4])
{
    /* MSCDEX Red Book positions are frame, second, minute, zero in memory. */
    return ((uint32_t)msf[2] * 60 + msf[1]) * CD_SECTORS_PER_SECOND + msf[0];
}

static bool read_toc(int unit)
{
    uint8_t disk[7] = {10};
    if ((ioctl(unit, IOCTL_IN, disk, sizeof(disk)) & STATUS_ERROR) ||
        disk[1] != 1 || disk[2] != CD_TRACK_COUNT)
        return false;
    toc[CD_TRACK_COUNT] = msf_sector(disk + 3);
    for (unsigned i = 0; i < CD_TRACK_COUNT; ++i) {
        uint8_t track[7] = {11, (uint8_t)(i + 1)};
        if ((ioctl(unit, IOCTL_IN, track, sizeof(track)) & STATUS_ERROR) ||
            ((track[6] & 0x40) != (i == 0 ? 0x40 : 0)))
            return false;
        toc[i] = msf_sector(track + 2);
    }
    return toc[0] >= 150 && cd_music_matches_toc(toc);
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

void cd_music_play(unsigned track)
{
    stop_drive();
    wanted_track = track;
    disc_available = false;
    if (!drive_count || track < 2 || track > CD_TRACK_COUNT)
        return;

    for (unsigned i = 0; i < drive_count; ++i) {
        int unit = drives[i];
        if (unit >= 26 || !read_toc(unit)) continue;
        if (volume == 0) {
            disc_available = true;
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
        disc_available = true;
        apply_volume();
        next_poll = SDL_GetTicks() + 1000;
        ab3d_log_printf("[CD] Playing track %u from %c:\n", track, 'A' + drive);
        return;
    }
}

bool cd_music_available(void) { return disc_available; }

bool cd_music_update(void)
{
    if (drive < 0) return disc_available && wanted_track && volume == 0;
    uint32_t now = SDL_GetTicks();
    if ((int32_t)(now - next_poll) >= 0) {
        next_poll = now + 1000;
        uint8_t status[11] = {15};
        unsigned result = ioctl(drive, IOCTL_IN, status, sizeof(status));
        if (result & STATUS_ERROR) {
            uint8_t device_status[5] = {6};
            result = ioctl(drive, IOCTL_IN, device_status, sizeof(device_status));
        }
        if (result & STATUS_ERROR) {
            stop_drive();
            disc_available = false;
        } else if (!(result & STATUS_BUSY)) {
            cd_music_play(wanted_track);
        }
    }
    return drive >= 0;
}

void cd_music_stop(void)
{
    stop_drive();
    wanted_track = 0;
}

void cd_music_set_volume(int value)
{
    int previous = volume;
    if (value == previous) return;
    volume = value;
    if (!volume)
        stop_drive();
    else if (!previous && wanted_track)
        cd_music_play(wanted_track);
    else
        apply_volume();
}

void cd_music_shutdown(void)
{
    cd_music_stop();
    if (segment >= 0) __dpmi_free_dos_memory(selector);
    segment = -1;
    drive_count = 0;
    disc_available = false;
}
