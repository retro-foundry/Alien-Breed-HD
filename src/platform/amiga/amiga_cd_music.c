#include "cd_music.h"
#include "amiga_platform.h"
#include "amiga_wav_stream.h"
#include "io.h"
#include "logging.h"

#include <SDL.h>
#include <devices/cd.h>
#include <devices/scsidisk.h>
#include <dos/dosextens.h>
#include <dos/filehandler.h>
#include <exec/io.h>
#include <proto/dos.h>
#include <proto/exec.h>
#include <stdio.h>
#include <string.h>

enum {
    DATA_TRACK = 0x40, SCSI_TOC_BYTES = 4 + 8 * (CD_EXTENDED_TRACK_COUNT + 1),
    SCSI_AUDIO_PAGE = 0x0e, SCSI_AUDIO_PAGE_BYTES = 16,
    SCSI_MODE_HEADER_6 = 4, SCSI_MODE_HEADER_10 = 8,
    SCSI_AUDIO_PLAYING = 0x11, SCSI_AUDIO_PAUSED = 0x12, SCSI_AUDIO_COMPLETE = 0x13,
    SCSI_AUDIO_NO_STATUS = 0x15
};
typedef enum { DRIVE_NONE, DRIVE_CD_DEVICE, DRIVE_SCSI } DriveType;
typedef enum { BACKEND_NONE, BACKEND_CD, BACKEND_WAV } MusicBackend;
typedef enum { PACK_EXTENDED, PACK_CD32, PACK_FLAT, PACK_COUNT } PackType;
typedef struct { unsigned present, padded, failed; } WavPack;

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
static MusicBackend backend, last_backend;
static WavPack packs[PACK_COUNT];
static bool flat_extended, wav_ready, override_failed;
static PackType active_pack;
static unsigned active_track, wav_requests, cd_requests, wav_failures;
static char active_path[AMIGA_MUSIC_PATH_MAX], benchmark_path[AMIGA_MUSIC_PATH_MAX];

AmigaMusicOptions amiga_music_options;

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

static bool cd_enabled(void)
{
    return control && player;
}

static bool scene_requested(void)
{
    return wanted_tracks.cd32 || wanted_tracks.extended;
}

static void wav_path(char *path, PackType pack, unsigned track, bool padded)
{
    static const char *folders[] = {"music/extended/", "music/cd32/", "music/"};
    char relative[48];
    snprintf(relative, sizeof relative, "%s%0*u.wav", folders[pack], padded ? 2 : 1, track);
    io_make_data_path(path, AMIGA_MUSIC_PATH_MAX, relative);
}

static bool exists_as(const char *path, struct FileInfoBlock *info, bool directory)
{
    BPTR lock = Lock(path, ACCESS_READ);
    if (!lock) return false;
    bool exists = Examine(lock, info) && (directory ? info->fib_DirEntryType > 0 : info->fib_DirEntryType < 0);
    UnLock(lock);
    return exists;
}

static void scan_wavs(void)
{
    struct FileInfoBlock *info = AllocDosObject(DOS_FIB, NULL);
    if (!info) return;
    struct Process *process = (struct Process *)FindTask(NULL);
    APTR window = process->pr_WindowPtr;
    process->pr_WindowPtr = (APTR)-1;
    char path[AMIGA_MUSIC_PATH_MAX];
    io_make_data_path(path, sizeof path, "music");
    if (exists_as(path, info, true)) {
        for (PackType pack = PACK_EXTENDED; pack < PACK_COUNT; ++pack) {
            if (pack != PACK_FLAT) {
                io_make_data_path(path, sizeof path, pack == PACK_CD32 ? "music/cd32" : "music/extended");
                if (!exists_as(path, info, true)) continue;
            }
            unsigned first = pack == PACK_CD32 ? 2 : 1;
            unsigned count = pack == PACK_CD32 ? CD32_TRACK_COUNT : CD_EXTENDED_TRACK_COUNT;
            for (unsigned track = first; track <= count; ++track) {
                unsigned bit = 1u << (track - 1);
                wav_path(path, pack, track, false);
                if (exists_as(path, info, false)) {
                    packs[pack].present |= bit;
                    continue;
                }
                if (track >= 10) continue;
                wav_path(path, pack, track, true);
                if (exists_as(path, info, false)) {
                    packs[pack].present |= bit;
                    packs[pack].padded |= bit;
                }
            }
        }
    }
    flat_extended = (packs[PACK_FLAT].present & ~((1u << CD32_TRACK_COUNT) - 2)) != 0;
    process->pr_WindowPtr = window;
    FreeDosObject(DOS_FIB, info);
}

void cd_music_init(void)
{
    if (amiga_no_audio) return;
    AmigaMusicSource source = amiga_music_options.source;
    if (source == AMIGA_MUSIC_AUTO || source == AMIGA_MUSIC_CD) {
        port = CreateMsgPort();
        if (port) {
            control = CreateIORequest(port, sizeof(*control));
            player = CreateIORequest(port, sizeof(*player));
        }
    }
    if (source == AMIGA_MUSIC_CD || source == AMIGA_MUSIC_OFF) return;
    if (amiga_music_options.benchmark_file) {
        io_make_data_path(benchmark_path, sizeof benchmark_path, amiga_music_options.benchmark_file);
    } else {
        scan_wavs();
    }
    if (benchmark_path[0] || packs[PACK_EXTENDED].present || packs[PACK_CD32].present || packs[PACK_FLAT].present)
        wav_ready = amiga_wav_stream_init();
}

static bool try_drive(void)
{
    close_drive();
    disc_available = false;
    next_poll = SDL_GetTicks() + 1000;
    if (!open_drive()) return false;
    unsigned track = track_count == CD32_TRACK_COUNT ? wanted_tracks.cd32 : wanted_tracks.extended;
    if (!track || track > track_count) {
        close_drive();
        return false;
    }
    if (wav_ready) amiga_audio_flush_stream();
    playing_track = track;
    if (volume) {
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
    }
    if (playing || !volume) {
        disc_available = true;
        backend = last_backend = BACKEND_CD;
        ++cd_requests;
        if (playing)
            ab3d_log_printf("[CD] Playing track %u (%s)\n", track,
                            track_count == CD32_TRACK_COUNT ? "CD32" : "extended soundtrack");
    } else {
        ab3d_log_printf("[CD] Drive could not play track %u\n", track);
        close_drive();
    }
    return disc_available;
}

static unsigned available_tracks(PackType pack)
{
    return packs[pack].present & ~packs[pack].failed;
}

static bool choose_track(PackType pack, unsigned track)
{
    if (!track || !(available_tracks(pack) & (1u << (track - 1)))) return false;
    active_pack = pack;
    active_track = track;
    wav_path(active_path, pack, track, (packs[pack].padded & (1u << (track - 1))) != 0);
    return true;
}

static bool complete_extended(PackType pack)
{
    unsigned required = (1u << (CD_EXTENDED_TRACK_COUNT - 1)) - 1;
    return (available_tracks(pack) & required) == required;
}

static bool choose_pack(void)
{
    unsigned cd32 = wanted_tracks.cd32, extended = wanted_tracks.extended;
    if (complete_extended(PACK_EXTENDED) && choose_track(PACK_EXTENDED, extended)) return true;
    if (flat_extended && complete_extended(PACK_FLAT) && choose_track(PACK_FLAT, extended)) return true;
    if (choose_track(PACK_CD32, cd32) || (!flat_extended && choose_track(PACK_FLAT, cd32))) return true;
    return choose_track(PACK_EXTENDED, extended) || (flat_extended && choose_track(PACK_FLAT, extended));
}

static bool try_wav(void)
{
    if (!wav_ready) return false;
    if (benchmark_path[0]) {
        if (override_failed) return false;
        strcpy(active_path, benchmark_path);
        active_track = 0;
    } else if (!choose_pack()) {
        return false;
    }
    backend = last_backend = BACKEND_WAV;
    ++wav_requests;
    if (volume) amiga_wav_stream_start(active_path, wanted_tracks.once, volume);
    return true;
}

static bool try_scene_music(void)
{
    return try_wav() || (cd_enabled() && try_drive());
}

bool cd_music_available(void)
{
    return disc_available || (wav_ready && ((benchmark_path[0] && !override_failed) ||
           available_tracks(PACK_EXTENDED) || available_tracks(PACK_CD32) || available_tracks(PACK_FLAT)));
}

bool cd_music_extended_available(void)
{
    const unsigned credits = 1u << (CD_EXTENDED_TRACK_COUNT - 2);
    return (disc_available && track_count == CD_EXTENDED_TRACK_COUNT) ||
           (wav_ready && ((available_tracks(PACK_EXTENDED) |
                           (flat_extended ? available_tracks(PACK_FLAT) : 0)) & credits));
}

static void end_backend(void)
{
    if (backend == BACKEND_WAV) amiga_wav_stream_stop();
    close_drive();
    disc_available = false;
    backend = BACKEND_NONE;
}

void cd_music_play(CdTrackSelection tracks)
{
    end_backend();
    wanted_tracks = tracks;
    if (!scene_requested()) return;
    if (amiga_music_options.benchmark_once) wanted_tracks.once = true;
    try_scene_music();
}

static bool drive_lost(void)
{
    end_backend();
    track_count = 0;
    return try_wav();
}

static bool drive_finished(void)
{
    if (wanted_tracks.once) {
        cd_music_stop();
        return false;
    }
    return try_drive() || drive_lost();
}

static bool update_drive(void)
{
    if (drive == DRIVE_CD_DEVICE && playing && CheckIO((struct IORequest *)player)) {
        bool finished = WaitIO((struct IORequest *)player) == 0;
        playing = false;
        if (finished) return drive_finished();
        ab3d_log_printf("[CD] Track %u ended with device error %d\n", playing_track, player->io_Error);
        return drive_lost();
    }
    uint32_t now = SDL_GetTicks();
    if ((int32_t)(now - next_poll) < 0) return true;
    next_poll = now + 1000;
    unsigned previous_count = track_count;
    if (drive == DRIVE_CD_DEVICE) {
        bool has_state = cd_request(CD_CHANGESTATE, 0, 0, NULL);
        if (!(has_state ? control->io_Actual == 0 : cd_toc())) return drive_lost();
        if (track_count != previous_count ||
            (change_number_known && cd_request(CD_CHANGENUM, 0, 0, NULL) && control->io_Actual != change_number))
            return try_drive() || drive_lost();
    } else if (!playing) {
        /* Revalidate the disc while muted, when there is no audio status. */
        if (!scsi_toc()) return drive_lost();
        if (track_count != previous_count) return try_drive() || drive_lost();
    } else {
        UBYTE subchannel[10] = {0x42, 0, 0x40, 1, 0, 0, 0, 0, 16, 0};
        UWORD data[8];
        ULONG length;
        if (!scsi(subchannel, sizeof(subchannel), data, sizeof(data), SCSIF_READ, &length) || length < 4)
            return drive_lost();
        UBYTE status = ((const UBYTE *)data)[1];
        if (status == SCSI_AUDIO_COMPLETE || status == SCSI_AUDIO_NO_STATUS) {
            playing = false;
            if (status == SCSI_AUDIO_NO_STATUS && !scsi_toc()) return drive_lost();
            return drive_finished();
        }
        if (status != SCSI_AUDIO_PLAYING && status != SCSI_AUDIO_PAUSED) return drive_lost();
    }
    return true;
}

bool cd_music_update(void)
{
    if (!scene_requested()) return false;
    if (backend == BACKEND_CD) return update_drive();
    if (backend == BACKEND_WAV) {
        if (!volume) return true;
        AmigaWavState state = amiga_wav_stream_info().state;
        if (state == WAV_FAILED) {
            ++wav_failures;
            if (active_track) packs[active_pack].failed |= 1u << (active_track - 1);
            else override_failed = true;
            end_backend();
            return try_scene_music();
        }
        if (state == WAV_FINISHED) {
            cd_music_stop();
            return false;
        }
        return true;
    }
    if (cd_enabled() && (int32_t)(SDL_GetTicks() - next_poll) >= 0) return try_drive();
    return false;
}

void cd_music_stop(void)
{
    end_backend();
    wanted_tracks = (CdTrackSelection){0};
}

void cd_music_set_volume(int value)
{
    int previous = volume;
    if (value == previous) return;
    volume = value;
    if (backend == BACKEND_WAV) {
        if (!volume) amiga_wav_stream_stop();
        else if (!previous) amiga_wav_stream_start(active_path, wanted_tracks.once, volume);
        else amiga_wav_stream_set_volume(volume);
    } else if (backend == BACKEND_CD) {
        if (!volume) stop_playback();
        else if (!previous) {
            if (!try_drive()) drive_lost();
        } else apply_volume();
    }
}

void amiga_music_report(void)
{
    static const char *modes[] = {"auto", "cd", "wav", "off", "ram"};
    const char *name = last_backend == BACKEND_CD ? "CD" : last_backend == BACKEND_WAV ?
                       (amiga_music_options.source == AMIGA_MUSIC_RAM ? "RAM" : "WAV") : "none";
    printf("[MUSIC] mode=%s backend=%s CD_requests=%u WAV_requests=%u WAV_failures=%u\n",
           modes[amiga_music_options.source], name, cd_requests, wav_requests, wav_failures);
    if (active_path[0]) printf("[MUSIC] WAV path=%s\n", active_path);
    amiga_wav_stream_report();
}

void cd_music_shutdown(void)
{
    cd_music_stop();
    if (wav_ready) amiga_wav_stream_shutdown();
    if (!amiga_benchmark_frames && wav_ready) amiga_music_report();
    wav_ready = false;
    if (player) DeleteIORequest(player);
    if (control) DeleteIORequest(control);
    if (port) DeleteMsgPort(port);
    player = control = NULL;
    port = NULL;
    disc_available = false;
}
