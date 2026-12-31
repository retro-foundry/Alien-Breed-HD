#include "cd_music.h"
#include "amiga_platform.h"
#include "logging.h"

#include <SDL.h>
#include <devices/cd.h>
#include <devices/scsidisk.h>
#include <dos/dosextens.h>
#include <dos/filehandler.h>
#include <exec/io.h>
#include <proto/dos.h>
#include <proto/exec.h>
#include <string.h>

enum {
    DATA_TRACK = 0x40, SCSI_TOC_BYTES = 4 + 8 * (CD_EXTENDED_TRACK_COUNT + 1),
    SCSI_AUDIO_PAGE = 0x0e, SCSI_AUDIO_PAGE_BYTES = 16,
    SCSI_MODE_HEADER_6 = 4, SCSI_MODE_HEADER_10 = 8,
    SCSI_AUDIO_PLAYING = 0x11, SCSI_AUDIO_PAUSED = 0x12, SCSI_AUDIO_COMPLETE = 0x13,
    SCSI_AUDIO_NO_STATUS = 0x15
};
typedef enum { DRIVE_NONE, DRIVE_CD_DEVICE, DRIVE_SCSI } DriveType;

static struct MsgPort *port;
static struct IOStdReq *control;
static struct IOStdReq *player;
static DriveType drive;
static CdTrackSelection wanted_tracks;
static unsigned track_count, playing_track;
static uint32_t toc[CD_EXTENDED_TRACK_COUNT + 1], next_poll;
static ULONG change_number;
static bool change_number_known;
static int volume = 100;
static LONG original_gain = -1;
static UBYTE original_audio_page[SCSI_AUDIO_PAGE_BYTES];
static unsigned scsi_mode_header;
static bool scsi_gain_changed;
static bool playing, disc_available;

static bool cd_request(UWORD command, ULONG offset, ULONG length, APTR data)
{
    control->io_Command = command;
    control->io_Offset = offset;
    control->io_Length = length;
    control->io_Data = data;
    return DoIO((struct IORequest *)control) == 0;
}

static bool cd_toc(void)
{
    union CDTOC entries[CD_EXTENDED_TRACK_COUNT + 1];
    if (!cd_request(CD_TOCLSN, 0, 1, entries) ||
        control->io_Actual != 1 || entries[0].Summary.FirstTrack != 1)
        return false;
    unsigned count = entries[0].Summary.LastTrack;
    if ((count != CD32_TRACK_COUNT && count != CD_EXTENDED_TRACK_COUNT) ||
        !cd_request(CD_TOCLSN, 0, count + 1, entries) ||
        control->io_Actual != count + 1 || entries[0].Summary.FirstTrack != 1 ||
        entries[0].Summary.LastTrack != count)
        return false;
    for (unsigned i = 0; i < count; ++i) {
        const struct TOCEntry *entry = &entries[i + 1].Entry;
        unsigned expected = i == 0 && count == CD32_TRACK_COUNT ? DATA_TRACK : 0;
        if (entry->Track != i + 1 || (entry->CtlAdr & DATA_TRACK) != expected)
            return false;
        toc[i] = entry->Position.LSN;
    }
    toc[count] = entries[0].Summary.LeadOut.LSN;
    if (!cd_music_matches_toc(toc, count)) return false;
    track_count = count;
    return true;
}

static bool scsi(UBYTE *command, UWORD command_length, UWORD *data,
                 ULONG length, UBYTE flags, ULONG *received)
{
    UBYTE sense[32];
    struct SCSICmd request = {0};
    request.scsi_Data = data;
    request.scsi_Length = length;
    request.scsi_Command = command;
    request.scsi_CmdLength = command_length;
    request.scsi_Flags = flags | SCSIF_AUTOSENSE;
    request.scsi_SenseData = sense;
    request.scsi_SenseLength = sizeof(sense);
    bool ok = cd_request(HD_SCSICMD, 0, sizeof(request), &request) && request.scsi_Status == 0;
    if (received) *received = request.scsi_Actual;
    return ok;
}

static bool scsi_toc(void)
{
    UBYTE command[10] = {0x43};
    command[8] = SCSI_TOC_BYTES;
    UWORD words[SCSI_TOC_BYTES / 2];
    ULONG length;
    if (!scsi(command, sizeof(command), words, sizeof(words), SCSIF_READ, &length) ||
        length < 4)
        return false;
    const UBYTE *bytes = (const UBYTE *)words;
    unsigned count = bytes[3];
    if (bytes[2] != 1 || (count != CD32_TRACK_COUNT && count != CD_EXTENDED_TRACK_COUNT) ||
        length < 4 + 8 * (count + 1))
        return false;
    for (unsigned i = 0; i <= count; ++i) {
        const UBYTE *entry = bytes + 4 + i * 8;
        unsigned expected = i == 0 && count == CD32_TRACK_COUNT ? 4 : 0;
        if (entry[2] != (i == count ? 0xaa : i + 1) ||
            (i < count && (entry[1] & 4) != expected))
            return false;
        toc[i] = (uint32_t)entry[4] << 24 | (uint32_t)entry[5] << 16 |
                 (uint32_t)entry[6] << 8 | entry[7];
    }
    if (!cd_music_matches_toc(toc, count)) return false;
    track_count = count;
    return true;
}

static bool scsi_read_audio_page(bool mode10)
{
    unsigned header = mode10 ? SCSI_MODE_HEADER_10 : SCSI_MODE_HEADER_6;
    unsigned size = header + SCSI_AUDIO_PAGE_BYTES;
    UBYTE command[10] = {0x5a, 8, SCSI_AUDIO_PAGE}; /* DBD requests no block descriptors. */
    command[8] = (UBYTE)size;
    if (!mode10) {
        command[0] = 0x1a;
        command[4] = (UBYTE)size;
    }
    UWORD words[(SCSI_MODE_HEADER_10 + SCSI_AUDIO_PAGE_BYTES) / 2];
    ULONG length;
    if (!scsi(command, mode10 ? 10 : 6, words, size, SCSIF_READ, &length) || length < size)
        return false;
    const UBYTE *bytes = (const UBYTE *)words;
    if (bytes[header - 1] != 0 || (mode10 && bytes[header - 2] != 0))
        return false;
    const UBYTE *page = bytes + header;
    if ((page[0] & 0x7f) != SCSI_AUDIO_PAGE || page[1] != SCSI_AUDIO_PAGE_BYTES - 2)
        return false;
    memcpy(original_audio_page, page, SCSI_AUDIO_PAGE_BYTES);
    scsi_mode_header = header;
    return true;
}

static bool scsi_write_gain(int gain)
{
    unsigned size = scsi_mode_header + SCSI_AUDIO_PAGE_BYTES;
    bool mode10 = scsi_mode_header == SCSI_MODE_HEADER_10;
    UBYTE command[10] = {0x55, 0x10}; /* Select current mode page without saving it. */
    command[8] = (UBYTE)size;
    if (!mode10) {
        command[0] = 0x15;
        command[4] = (UBYTE)size;
    }
    UWORD words[(SCSI_MODE_HEADER_10 + SCSI_AUDIO_PAGE_BYTES) / 2] = {0};
    UBYTE *page = (UBYTE *)words + scsi_mode_header;
    memcpy(page, original_audio_page, SCSI_AUDIO_PAGE_BYTES);
    page[0] = SCSI_AUDIO_PAGE;
    for (unsigned port_gain = 9; port_gain < SCSI_AUDIO_PAGE_BYTES; port_gain += 2)
        page[port_gain] = (UBYTE)((original_audio_page[port_gain] * gain + 50) / 100);
    return scsi(command, mode10 ? 10 : 6, words, size, SCSIF_WRITE, NULL);
}

static bool open_scsi(void)
{
    /* Classic OS CD filesystems expose their underlying Exec device and unit
     * through the mounted CD0–CD9 DOS devices. Copy before unlocking the list. */
    for (char number = '0'; number <= '9'; ++number) {
        char dos_name[] = "CD0";
        char device[256] = "";
        ULONG unit = 0, flags = 0;
        dos_name[2] = number;
        struct DosList *list = LockDosList(LDF_DEVICES | LDF_READ);
        if (!list) return false;
        const struct DosList *entry = FindDosEntry(list, dos_name, LDF_DEVICES);
        if (entry && entry->dol_misc.dol_handler.dol_Startup > 255) {
            const struct FileSysStartupMsg *startup = BADDR(entry->dol_misc.dol_handler.dol_Startup);
            const UBYTE *name = BADDR(startup->fssm_Device);
            if (name && name[0]) {
                memcpy(device, name + 1, name[0]);
                device[name[0]] = '\0';
                unit = startup->fssm_Unit;
                flags = startup->fssm_Flags;
            }
        }
        UnLockDosList(LDF_DEVICES | LDF_READ);
        if (!device[0] || strcmp(device, "cd.device") == 0 ||
            OpenDevice(device, unit, (struct IORequest *)control, flags) != 0)
            continue;
        if (scsi_toc()) return true;
        CloseDevice((struct IORequest *)control);
    }
    return false;
}

static bool open_drive(void)
{
    if (!control || !player) return false;
    if (OpenDevice("cd.device", 0, (struct IORequest *)control, 0) == 0) {
        bool has_state = cd_request(CD_CHANGESTATE, 0, 0, NULL);
        if ((!has_state || control->io_Actual == 0) && cd_toc()) {
            drive = DRIVE_CD_DEVICE;
            player->io_Device = control->io_Device;
            player->io_Unit = control->io_Unit;
            if (cd_request(CD_ATTENUATE, (ULONG)-1, 0, NULL))
                original_gain = (LONG)control->io_Actual;
            change_number_known = cd_request(CD_CHANGENUM, 0, 0, NULL);
            if (change_number_known) change_number = control->io_Actual;
            return true;
        }
        CloseDevice((struct IORequest *)control);
    }
    if (!open_scsi()) return false;
    drive = DRIVE_SCSI;
    if (!scsi_read_audio_page(true))
        scsi_read_audio_page(false);
    return true;
}

static void stop_playback(void)
{
    if (drive == DRIVE_CD_DEVICE) {
        if (playing) {
            if (!CheckIO((struct IORequest *)player))
                AbortIO((struct IORequest *)player);
            WaitIO((struct IORequest *)player);
        }
        if (original_gain >= 0)
            cd_request(CD_ATTENUATE, (ULONG)original_gain, 0, NULL);
    } else if (drive == DRIVE_SCSI) {
        if (playing) {
            UBYTE stop[10] = {0x4e}; /* STOP PLAY/SCAN */
            scsi(stop, sizeof(stop), NULL, 0, SCSIF_WRITE, NULL);
        }
        if (scsi_gain_changed)
            scsi_write_gain(100);
        scsi_gain_changed = false;
    }
    playing = false;
}

static void close_drive(void)
{
    stop_playback();
    if (drive != DRIVE_NONE) CloseDevice((struct IORequest *)control);
    drive = DRIVE_NONE;
    change_number_known = false;
    original_gain = -1;
    scsi_mode_header = 0;
}

static void apply_volume(void)
{
    if (drive == DRIVE_CD_DEVICE && original_gain >= 0)
        cd_request(CD_ATTENUATE, (ULONG)(original_gain * volume + 50) / 100, 0, NULL);
    else if (drive == DRIVE_SCSI && scsi_mode_header && (volume != 100 || scsi_gain_changed)) {
        if (scsi_write_gain(volume))
            scsi_gain_changed = volume != 100;
    }
}

void cd_music_init(void)
{
    if (amiga_no_audio) return;
    port = CreateMsgPort();
    if (port) {
        control = CreateIORequest(port, sizeof(*control));
        player = CreateIORequest(port, sizeof(*player));
    }
}

void cd_music_play(CdTrackSelection tracks)
{
    close_drive();
    wanted_tracks = tracks;
    disc_available = false;
    next_poll = SDL_GetTicks() + 1000;
    if ((!tracks.cd32 && !tracks.extended) || !open_drive())
        return;
    unsigned track = track_count == CD32_TRACK_COUNT ? tracks.cd32 : tracks.extended;
    if (!track || track > track_count) {
        close_drive();
        return;
    }
    playing_track = track;
    if (volume == 0) {
        disc_available = true;
        return;
    }
    apply_volume();
    if (drive == DRIVE_CD_DEVICE) {
        player->io_Command = CD_PLAYTRACK;
        player->io_Offset = track;
        player->io_Length = 1;
        player->io_Data = NULL;
        SendIO((struct IORequest *)player);
        playing = true;
    } else {
        uint32_t start = toc[track - 1], count = toc[track] - start;
        UBYTE play[10] = {0x45, 0, (UBYTE)(start >> 24), (UBYTE)(start >> 16),
                          (UBYTE)(start >> 8), (UBYTE)start, 0,
                          (UBYTE)(count >> 8), (UBYTE)count, 0};
        playing = scsi(play, sizeof(play), NULL, 0, SCSIF_WRITE, NULL);
    }
    if (playing) {
        disc_available = true;
        ab3d_log_printf("[CD] Playing track %u (%s)\n", track,
                        track_count == CD32_TRACK_COUNT ? "CD32" : "extended soundtrack");
    } else {
        ab3d_log_printf("[CD] Drive could not play track %u\n", track);
        close_drive();
    }
}

bool cd_music_available(void) { return disc_available; }
bool cd_music_extended_available(void) { return disc_available && track_count == CD_EXTENDED_TRACK_COUNT; }

static void cd_music_media_lost(void)
{
    close_drive();
    disc_available = false;
    track_count = 0;
}

bool cd_music_update(void)
{
    if ((!wanted_tracks.cd32 && !wanted_tracks.extended) || !control || !player) return false;
    if (drive == DRIVE_CD_DEVICE && playing && CheckIO((struct IORequest *)player)) {
        bool finished = WaitIO((struct IORequest *)player) == 0;
        playing = false;
        if (finished) {
            if (wanted_tracks.once)
                cd_music_stop();
            else
                cd_music_play(wanted_tracks);
        } else {
            ab3d_log_printf("[CD] Track %u ended with device error %d\n", playing_track, player->io_Error);
            cd_music_media_lost();
        }
    } else {
        uint32_t now = SDL_GetTicks();
        if ((int32_t)(now - next_poll) >= 0) {
            next_poll = now + 1000;
            if (drive == DRIVE_NONE) {
                cd_music_play(wanted_tracks);
            } else if (drive == DRIVE_CD_DEVICE) {
                bool has_state = cd_request(CD_CHANGESTATE, 0, 0, NULL);
                unsigned previous_count = track_count;
                bool present = has_state ? control->io_Actual == 0 : cd_toc();
                if (!present)
                    cd_music_media_lost();
                else if (track_count != previous_count ||
                         (change_number_known && cd_request(CD_CHANGENUM, 0, 0, NULL) &&
                          control->io_Actual != change_number))
                    cd_music_play(wanted_tracks);
            } else if (!playing) {
                /* Revalidate the disc while muted, when there is no audio status. */
                unsigned previous_count = track_count;
                if (!scsi_toc())
                    cd_music_media_lost();
                else if (track_count != previous_count)
                    cd_music_play(wanted_tracks);
            } else {
                UBYTE subchannel[10] = {0x42, 0, 0x40, 1, 0, 0, 0, 0, 16, 0};
                UWORD data[8];
                ULONG length;
                if (!scsi(subchannel, sizeof(subchannel), data, sizeof(data), SCSIF_READ, &length) || length < 4) {
                    cd_music_media_lost();
                } else {
                    UBYTE status = ((const UBYTE *)data)[1];
                    if (status == SCSI_AUDIO_COMPLETE || status == SCSI_AUDIO_NO_STATUS) {
                        playing = false;
                        /* Recheck the TOC before restarting a completed track. */
                        if (wanted_tracks.once)
                            cd_music_stop();
                        else
                            cd_music_play(wanted_tracks);
                    } else if (status != SCSI_AUDIO_PLAYING && status != SCSI_AUDIO_PAUSED) {
                        cd_music_media_lost();
                    }
                }
            }
        }
    }
    return playing || (drive != DRIVE_NONE && disc_available && volume == 0);
}

void cd_music_stop(void)
{
    close_drive();
    wanted_tracks = (CdTrackSelection){0};
}

void cd_music_set_volume(int value)
{
    int previous = volume;
    if (value == previous) return;
    volume = value;
    if (!volume)
        stop_playback();
    else if (!previous && (wanted_tracks.cd32 || wanted_tracks.extended))
        cd_music_play(wanted_tracks);
    else
        apply_volume();
}

void cd_music_shutdown(void)
{
    cd_music_stop();
    if (player) DeleteIORequest(player);
    if (control) DeleteIORequest(control);
    if (port) DeleteMsgPort(port);
    player = control = NULL;
    port = NULL;
    disc_available = false;
}
