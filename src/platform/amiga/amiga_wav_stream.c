#include "amiga_wav_stream.h"
#include "amiga_wav.h"
#include "amiga_platform.h"
#include "logging.h"

#include <devices/timer.h>
#include <dos/dostags.h>
#include <exec/memory.h>
#include <exec/semaphores.h>
#include <proto/dos.h>
#include <proto/exec.h>
#include <stdio.h>
#include <string.h>

enum {
    BLOCK_BYTES = AB3D_AMIGA_WAV_BLOCK_BYTES, RING_BYTES = 256 * 1024,
    RAM_SOURCE_BYTES = 64 * 1024, MAX_BLOCKS = RING_BYTES / BLOCK_BYTES,
    TRACE_EVENTS = 128, WORST_READS = 8
};

typedef struct {
    char path[AMIGA_MUSIC_PATH_MAX];
    bool once;
} StreamCommand;

typedef struct {
    unsigned bytes;
    bool end;
} StreamBlock;

typedef struct {
    uint64_t due, start, end;
    uint32_t generation;
    unsigned bytes, ready;
} ReadEvent;

static struct {
    struct SignalSemaphore lock;
    struct Task *parent;
    struct MsgPort *commands;
    struct Message command_notice;
    BYTE ack;
    bool command_pending, shutdown;
    volatile bool live;
    volatile uint32_t generation;
    volatile AmigaWavState state;
    StreamCommand command;
    unsigned volume, rate, channels;

    uint8_t *pcm, *ram_source;
    unsigned capacity, prime_bytes, target_bytes, urgent_bytes, recovery_bytes;
    unsigned head, tail, queued, ready_bytes;
    bool held, eof;
    StreamBlock blocks[MAX_BLOCKS];

    unsigned starts, loops, refills, read_calls, disk_bytes, min_ready, peak_ready, stalls;
    uint32_t max_refill_gap, max_read, max_late;
    const char *last_error;
    LONG dos_error;
    char error_path[AMIGA_MUSIC_PATH_MAX];
    ReadEvent trace[TRACE_EVENTS], in_flight, worst[WORST_READS];
    uint64_t worst_start, worst_end;
    unsigned trace_count, worst_count;
} stream;

typedef struct {
    uint8_t short_pcm[BLOCK_BYTES];
    const uint8_t *cached;
    BPTR file;
    uint32_t generation;
    LONG dos_error;
    unsigned position, length, loops;
    AmigaWavFormat format;
    bool once;
} ReaderTrack;

static unsigned smaller(unsigned a, unsigned b) { return a < b ? a : b; }

static void wake_reader(void)
{
    /* The port pointer is published and cleared under the stream lock. */
    if (stream.commands)
        Signal(stream.commands->mp_SigTask, 1ul << stream.commands->mp_SigBit);
}

static void post_command(void)
{
    if (!stream.command_pending) {
        stream.command_pending = true;
        PutMsg(stream.commands, &stream.command_notice);
    }
}

static void fail_track(uint32_t generation, const char *reason, LONG error)
{
    ObtainSemaphore(&stream.lock);
    if (stream.generation == generation && stream.state != WAV_IDLE) {
        stream.last_error = reason;
        stream.dos_error = error;
        memcpy(stream.error_path, stream.command.path, sizeof stream.error_path);
        stream.state = WAV_FAILED;
        wake_reader();
    }
    ReleaseSemaphore(&stream.lock);
    amiga_audio_wake();
}

static bool dos_read_at(void *context, uint32_t offset, void *buffer, unsigned size)
{
    ReaderTrack *track = context;
    if (track->generation != stream.generation) return false;
    bool read = Seek(track->file, (LONG)offset, OFFSET_BEGINNING) != -1 &&
                Read(track->file, buffer, size) == (LONG)size;
    if (!read) track->dos_error = IoErr();
    return read;
}

static bool read_pcm(BPTR file, uint8_t *out, unsigned bytes, uint64_t due, uint32_t generation)
{
    uint64_t start = SDL_GetPerformanceCounter();
    if (amiga_music_options.trace) {
        ObtainSemaphore(&stream.lock);
        stream.in_flight = (ReadEvent){due, start, 0, generation, bytes, stream.ready_bytes};
        ReleaseSemaphore(&stream.lock);
    }
    LONG got = Read(file, out, bytes);
    uint64_t end = SDL_GetPerformanceCounter();
    ObtainSemaphore(&stream.lock);
    ++stream.read_calls;
    if (got > 0) stream.disk_bytes += (unsigned)got;
    uint32_t duration = (uint32_t)(end - start);
    uint32_t late = start > due ? (uint32_t)(start - due) : 0;
    if (duration > stream.max_read) stream.max_read = duration;
    if (late > stream.max_late) stream.max_late = late;
    if (amiga_music_options.trace) {
        ReadEvent *event = &stream.trace[stream.trace_count++ % TRACE_EVENTS];
        *event = stream.in_flight;
        event->end = end;
        event->bytes = got > 0 ? (unsigned)got : 0;
        stream.in_flight.start = 0;
    }
    ReleaseSemaphore(&stream.lock);
    return got == (LONG)bytes;
}

static const char *open_track(ReaderTrack *track, const StreamCommand *command, uint32_t generation)
{
    const char *failure = "Cannot open WAV";
    track->file = Open(command->path, MODE_OLDFILE);
    if (!track->file) goto dos_failure;
    track->generation = generation;
    track->dos_error = 0;
    failure = "Cannot determine WAV file size";
    if (Seek(track->file, 0, OFFSET_END) == -1) goto dos_failure;
    LONG size = Seek(track->file, 0, OFFSET_BEGINNING);
    if (size < 0) goto dos_failure;
    const char *error = amiga_wav_parse(dos_read_at, track, size, &track->format);
    if (error) return error;
    failure = "Cannot seek to PCM data";
    if (Seek(track->file, (LONG)track->format.data_offset, OFFSET_BEGINNING) == -1) goto dos_failure;

    track->position = track->loops = 0;
    track->length = track->format.data_bytes;
    track->once = command->once;
    track->cached = NULL;
    /* Read tiny loops once. A short clip could otherwise require hundreds
     * of seek/read pairs to fill one block. RAM benchmarks use the same ring. */
    uint8_t *cache = stream.ram_source;
    if (!track->once && track->length < BLOCK_BYTES && !cache)
        cache = track->short_pcm;
    if (cache) {
        if (cache == stream.ram_source) {
            if (track->once && track->length > RAM_SOURCE_BYTES)
                return "RAM benchmark one-shot exceeds 64 KiB of PCM";
            track->length = smaller(track->length, RAM_SOURCE_BYTES);
        }
        failure = "Short read while loading PCM";
        for (unsigned offset = 0; offset < track->length;) {
            if (generation != stream.generation) return NULL;
            unsigned bytes = smaller(BLOCK_BYTES, track->length - offset);
            if (!read_pcm(track->file, cache + offset, bytes, SDL_GetPerformanceCounter(), generation))
                goto dos_failure;
            offset += bytes;
        }
        track->cached = cache;
        Close(track->file);
        track->file = 0;
    }
    return NULL;

dos_failure:
    track->dos_error = IoErr();
    return failure;
}

static unsigned fill_block(ReaderTrack *track, uint8_t *out, uint64_t due, uint32_t generation)
{
    if (track->cached) {
        unsigned bytes = track->once ? smaller(BLOCK_BYTES, track->length - track->position) : BLOCK_BYTES;
        unsigned first = smaller(bytes, track->length - track->position);
        memcpy(out, track->cached + track->position, first);
        if (first < bytes) {
            unsigned repeated = smaller(bytes - first, track->length);
            memcpy(out + first, track->cached, repeated);
            while (first + repeated < bytes) {
                unsigned run = smaller(repeated, bytes - first - repeated);
                memcpy(out + first + repeated, out + first, run);
                repeated += run;
            }
        }
        track->position += bytes;
        if (!track->once && track->position >= track->length) {
            track->loops += track->position / track->length;
            track->position %= track->length;
        }
        return bytes;
    }

    if (track->position == track->length) {
        if (Seek(track->file, (LONG)track->format.data_offset, OFFSET_BEGINNING) == -1) return 0;
        track->position = 0;
        ++track->loops;
    }
    /* The consumer joins a short tail to the next block on a loop. This
     * keeps the wrap to one DOS read per timer opportunity. */
    unsigned bytes = smaller(BLOCK_BYTES, track->length - track->position);
    if (!read_pcm(track->file, out, bytes, due, generation)) return 0;
    track->position += bytes;
    return bytes;
}

static void wait_reader(struct timerequest *timer, ULONG commands, uint32_t ticks)
{
    if (!ticks) {
        Wait(commands);
        return;
    }
    ULONG time_signal = 1ul << timer->tr_node.io_Message.mn_ReplyPort->mp_SigBit;
    uint64_t micros = (uint64_t)ticks * 1000000 / SDL_GetPerformanceFrequency();
    timer->tr_node.io_Command = TR_ADDREQUEST;
    timer->tr_time.tv_secs = micros / 1000000;
    timer->tr_time.tv_micro = micros % 1000000;
    SendIO(&timer->tr_node);
    ULONG signals = Wait(commands | time_signal);
    if (!(signals & time_signal) && !CheckIO(&timer->tr_node)) AbortIO(&timer->tr_node);
    WaitIO(&timer->tr_node);
    SetSignal(0, time_signal);
}

static ULONG reader_entry(void)
{
    struct MsgPort *commands = CreateMsgPort();
    struct MsgPort *timer_port = CreateMsgPort();
    struct timerequest *timer = timer_port ? CreateIORequest(timer_port, sizeof *timer) : NULL;
    if (!commands || !timer || OpenDevice(TIMERNAME, UNIT_MICROHZ, &timer->tr_node, 0)) {
        if (timer) DeleteIORequest(timer);
        if (timer_port) DeleteMsgPort(timer_port);
        if (commands) DeleteMsgPort(commands);
        return 0;
    }
    ObtainSemaphore(&stream.lock);
    stream.commands = commands;
    ReleaseSemaphore(&stream.lock);
    Signal(stream.parent, 1ul << stream.ack);

    ReaderTrack track = {0};
    StreamCommand command;
    uint32_t generation = 0;
    uint64_t next_read = 0, last_publish = 0;
    unsigned last_loops = 0;
    uint32_t frequency = (uint32_t)SDL_GetPerformanceFrequency();
    ULONG command_signal = 1ul << commands->mp_SigBit;
    bool urgent = true, parked = false;
    for (;;) {
        ObtainSemaphore(&stream.lock);
        if (GetMsg(commands)) stream.command_pending = false;
        if (stream.shutdown) {
            stream.commands = NULL;
            ReleaseSemaphore(&stream.lock);
            break;
        }
        AmigaWavState state = stream.state;
        if (generation != stream.generation) {
            if (stream.held) {
                ReleaseSemaphore(&stream.lock);
                Wait(command_signal);
                continue;
            }
            generation = stream.generation;
            stream.head = stream.tail = stream.queued = stream.ready_bytes = 0;
            stream.eof = false;
            command = stream.command;
            ReleaseSemaphore(&stream.lock);

            if (track.file) Close(track.file);
            track.file = 0;
            if (state != WAV_PRIMING) continue;
            const char *error = open_track(&track, &command, generation);
            if (error) {
                fail_track(generation, error, track.dos_error);
                continue;
            }
            ObtainSemaphore(&stream.lock);
            if (stream.generation == generation && stream.state == WAV_PRIMING) {
                stream.rate = track.format.rate;
                stream.channels = track.format.channels;
            }
            ReleaseSemaphore(&stream.lock);
            next_read = SDL_GetPerformanceCounter();
            last_publish = last_loops = 0;
            urgent = true;
            parked = false;
            continue;
        }
        if ((state != WAV_PRIMING && state != WAV_READY) || stream.eof ||
            stream.ready_bytes >= stream.target_bytes || stream.queued + stream.held == stream.capacity) {
            ReleaseSemaphore(&stream.lock);
            if (track.file && state != WAV_PRIMING && state != WAV_READY) {
                Close(track.file);
                track.file = 0;
            }
            parked = true;
            Wait(command_signal);
            continue;
        }
        if (urgent && stream.ready_bytes >= stream.recovery_bytes) urgent = false;
        if (stream.ready_bytes < stream.urgent_bytes) urgent = true;
        unsigned index = stream.tail;
        ReleaseSemaphore(&stream.lock);

        uint64_t start = SDL_GetPerformanceCounter();
        if (start < next_read) {
            wait_reader(timer, command_signal, (uint32_t)(next_read - start));
            continue;
        }
        uint64_t due = next_read;
        if (parked) due = start;
        parked = false;
        next_read = start + (frequency * (BLOCK_BYTES / 1024)) / (urgent ? 160 : 80);
        if (stream.generation != generation) continue;
        unsigned bytes = fill_block(&track, stream.pcm + index * BLOCK_BYTES, due, generation);
        if (!bytes) {
            fail_track(generation, "Cannot seek or read the declared PCM data", IoErr());
            continue;
        }
        bool end = track.once && track.position == track.length;
        if (end && track.file) {
            Close(track.file);
            track.file = 0;
        }
        uint64_t published = SDL_GetPerformanceCounter();
        bool wake = false;
        ObtainSemaphore(&stream.lock);
        if (stream.generation == generation && (stream.state == WAV_PRIMING || stream.state == WAV_READY)) {
            stream.blocks[index] = (StreamBlock){bytes, end};
            stream.tail = (index + 1) % stream.capacity;
            ++stream.queued;
            stream.ready_bytes += bytes;
            if (stream.ready_bytes > stream.peak_ready) stream.peak_ready = stream.ready_bytes;
            stream.eof = end;
            ++stream.refills;
            stream.loops += track.loops - last_loops;
            if (stream.state == WAV_READY && last_publish) {
                uint32_t gap = (uint32_t)(published - last_publish);
                if (gap > stream.max_refill_gap) stream.max_refill_gap = gap;
            }
            if (stream.state == WAV_PRIMING && (end || stream.ready_bytes >= stream.prime_bytes)) {
                stream.state = WAV_READY;
                ++stream.starts;
                wake = true;
            } else if (stream.state == WAV_READY && (end || stream.ready_bytes >= stream.prime_bytes)) {
                wake = stream.ready_bytes - bytes < stream.prime_bytes || end;
            }
            if (amiga_music_options.read_stall_ms && !stream.stalls && stream.ready_bytes >= stream.target_bytes) {
                ++stream.stalls;
                next_read = published + (uint64_t)frequency * amiga_music_options.read_stall_ms / 1000;
            }
        }
        ReleaseSemaphore(&stream.lock);
        last_publish = published;
        last_loops = track.loops;
        if (wake) amiga_audio_wake();
    }

    if (track.file) Close(track.file);
    CloseDevice(&timer->tr_node);
    DeleteIORequest(timer);
    DeleteMsgPort(timer_port);
    DeleteMsgPort(commands);
    return 0;
}

static ULONG reader_exit(void)
{
    /* DOS resumes after this callback with no further game-code calls. */
    Forbid();
    Signal(stream.parent, 1ul << stream.ack);
    return 0;
}

bool amiga_wav_stream_init(void)
{
    if (stream.live) return true;
    if (!amiga_audio_can_stream()) {
        ab3d_log_printf("[WAV] Streaming needs a Paula stereo pair for music and a pair for effects, plus Chip RAM for DMA\n");
        return false;
    }
    memset(&stream, 0, sizeof stream);
    unsigned bytes = RING_BYTES;
    stream.pcm = AllocMem(bytes, MEMF_FAST);
    if (!stream.pcm) {
        bytes /= 2;
        stream.pcm = AllocMem(bytes, MEMF_FAST);
    }
    if (amiga_music_options.source == AMIGA_MUSIC_RAM)
        stream.ram_source = AllocMem(RAM_SOURCE_BYTES, MEMF_FAST);
    stream.ack = AllocSignal(-1);
    if (stream.pcm && stream.ack >= 0 && (amiga_music_options.source != AMIGA_MUSIC_RAM || stream.ram_source)) {
        InitSemaphore(&stream.lock);
        stream.parent = FindTask(NULL);
        stream.capacity = bytes / BLOCK_BYTES;
        stream.prime_bytes = 32 * 1024;
        stream.target_bytes = bytes * 3 / 4;
        stream.urgent_bytes = bytes / 4;
        stream.recovery_bytes = bytes * 3 / 8;
        stream.min_ready = UINT32_MAX;
        struct TagItem tags[] = {
            {NP_Entry, (ULONG)reader_entry}, {NP_ExitCode, (ULONG)reader_exit},
            {NP_Name, (ULONG)"AB3D WAV reader"}, {NP_StackSize, 32768},
            {NP_WindowPtr, (ULONG)-1}, {NP_CopyVars, FALSE}, {TAG_END, 0}
        };
        if (CreateNewProc(tags)) {
            Wait(1ul << stream.ack);
            stream.live = stream.commands != NULL;
            if (stream.live) return true;
        }
    }
    if (stream.ack >= 0) FreeSignal(stream.ack);
    if (stream.ram_source) FreeMem(stream.ram_source, RAM_SOURCE_BYTES);
    if (stream.pcm) FreeMem(stream.pcm, bytes);
    stream.pcm = stream.ram_source = NULL;
    stream.capacity = 0;
    ab3d_log_printf("[WAV] Cannot allocate Fast RAM or start the DOS reader and timer\n");
    return false;
}

static void set_command(const char *path, bool once, unsigned volume)
{
    if (!stream.live) return;
    ObtainSemaphore(&stream.lock);
    ++stream.generation;
    stream.state = path ? WAV_PRIMING : WAV_IDLE;
    stream.rate = stream.channels = 0;
    stream.volume = volume;
    if (path) strcpy(stream.command.path, path);
    stream.command.once = once;
    post_command();
    ReleaseSemaphore(&stream.lock);
    amiga_audio_wake();
}

void amiga_wav_stream_start(const char *path, bool once, unsigned volume)
{
    set_command(path, once, volume);
}

void amiga_wav_stream_stop(void)
{
    set_command(NULL, false, 0);
}

void amiga_wav_stream_set_volume(unsigned volume)
{
    if (!stream.live) return;
    ObtainSemaphore(&stream.lock);
    stream.volume = volume;
    ReleaseSemaphore(&stream.lock);
}

AmigaWavStreamInfo amiga_wav_stream_info(void)
{
    AmigaWavStreamInfo info = {0};
    if (!stream.live) return info;
    ObtainSemaphore(&stream.lock);
    info = (AmigaWavStreamInfo){stream.generation, stream.state, stream.rate, stream.channels,
                              stream.volume, stream.ready_bytes, stream.eof};
    ReleaseSemaphore(&stream.lock);
    return info;
}

bool amiga_wav_stream_take(uint32_t generation, AmigaWavBlock *block)
{
    ObtainSemaphore(&stream.lock);
    bool ready = stream.generation == generation && stream.state == WAV_READY && stream.queued && !stream.held;
    if (ready) {
        unsigned index = stream.head;
        StreamBlock next = stream.blocks[index];
        *block = (AmigaWavBlock){stream.pcm + index * BLOCK_BYTES, next.bytes, next.end};
        stream.head = (index + 1) % stream.capacity;
        --stream.queued;
        stream.held = true;
        stream.ready_bytes -= next.bytes;
        if (!stream.eof && stream.ready_bytes < stream.min_ready) stream.min_ready = stream.ready_bytes;
    }
    ReleaseSemaphore(&stream.lock);
    return ready;
}

void amiga_wav_stream_release(void)
{
    ObtainSemaphore(&stream.lock);
    stream.held = false;
    wake_reader();
    ReleaseSemaphore(&stream.lock);
}

bool amiga_wav_stream_reprimed(const AmigaWavStreamInfo *info)
{
    return info->eof || info->ready_bytes >= stream.prime_bytes;
}

bool amiga_wav_stream_current(uint32_t generation)
{
    return stream.generation == generation && stream.state == WAV_READY;
}

void amiga_wav_stream_drained(uint32_t generation, bool device_error)
{
    if (device_error) {
        fail_track(generation, "Paula rejected a stereo write", 0);
        return;
    }
    ObtainSemaphore(&stream.lock);
    if (stream.generation == generation && stream.state == WAV_READY) stream.state = WAV_FINISHED;
    ReleaseSemaphore(&stream.lock);
}

void amiga_wav_stream_shutdown(void)
{
    if (!stream.live) return;
    amiga_wav_stream_stop();
    ObtainSemaphore(&stream.lock);
    stream.shutdown = true;
    post_command();
    ReleaseSemaphore(&stream.lock);
    amiga_audio_flush_stream();
    Wait(1ul << stream.ack);
    stream.live = false;
    FreeSignal(stream.ack);
    FreeMem(stream.pcm, stream.capacity * BLOCK_BYTES);
    if (stream.ram_source) FreeMem(stream.ram_source, RAM_SOURCE_BYTES);
    stream.pcm = stream.ram_source = NULL;
}

void amiga_wav_stream_capture_reads(uint64_t start, uint64_t end)
{
    if (!stream.live || !amiga_music_options.trace) return;
    ObtainSemaphore(&stream.lock);
    stream.worst_count = 0;
    stream.worst_start = start;
    stream.worst_end = end;
    if (stream.in_flight.start && stream.in_flight.start <= end)
        stream.worst[stream.worst_count++] = stream.in_flight;
    for (unsigned i = 0; i < TRACE_EVENTS && i < stream.trace_count && stream.worst_count < WORST_READS; ++i) {
        ReadEvent event = stream.trace[(stream.trace_count - 1 - i) % TRACE_EVENTS];
        if (event.end < start) break;
        if (event.start <= end) stream.worst[stream.worst_count++] = event;
    }
    ReleaseSemaphore(&stream.lock);
}

static unsigned long elapsed_us(uint64_t ticks)
{
    return (unsigned long)(ticks * 1000000 / SDL_GetPerformanceFrequency());
}

void amiga_wav_stream_report(void)
{
    struct {
        unsigned starts, loops, refills, reads, disk, min_ready, peak_ready, stalls;
        uint32_t gap, read_time, wake_late;
        const char *error;
        LONG dos_error;
        char path[AMIGA_MUSIC_PATH_MAX];
        ReadEvent worst[WORST_READS];
        uint64_t worst_start, worst_end;
        unsigned worst_count;
    } report;
    if (!stream.capacity) return;
    if (stream.live) ObtainSemaphore(&stream.lock);
    report.starts = stream.starts;
    report.loops = stream.loops;
    report.refills = stream.refills;
    report.reads = stream.read_calls;
    report.disk = stream.disk_bytes;
    report.min_ready = stream.min_ready;
    report.peak_ready = stream.peak_ready;
    report.stalls = stream.stalls;
    report.gap = stream.max_refill_gap;
    report.read_time = stream.max_read;
    report.wake_late = stream.max_late;
    report.error = stream.last_error;
    report.dos_error = stream.dos_error;
    memcpy(report.path, stream.error_path, sizeof report.path);
    memcpy(report.worst, stream.worst, sizeof report.worst);
    report.worst_count = stream.worst_count;
    report.worst_start = stream.worst_start;
    report.worst_end = stream.worst_end;
    if (stream.live) ReleaseSemaphore(&stream.lock);
    printf("[WAV] ring=%u block=%u starts=%u loops=%u refills=%u reads=%u disk_bytes=%u min_ready=%u peak_ready=%u stalls=%u\n",
           stream.capacity * BLOCK_BYTES, BLOCK_BYTES, report.starts, report.loops, report.refills,
           report.reads, report.disk, report.min_ready == UINT32_MAX ? 0 : report.min_ready,
           report.peak_ready, report.stalls);
    printf("[WAV] max_refill_gap=%lu us max_DOS_read=%lu us max_reader_late=%lu us\n",
           elapsed_us(report.gap), elapsed_us(report.read_time), elapsed_us(report.wake_late));
    if (report.error) {
        if (report.dos_error > 0)
            ab3d_log_printf("[WAV] %s: %s (IoErr %ld)\n", report.path, report.error, (long)report.dos_error);
        else ab3d_log_printf("[WAV] %s: %s\n", report.path, report.error);
    }
    if (amiga_music_options.trace) {
        printf("[WAV] DOS reads overlapping the slowest gameplay frame: %u, start=%lu end=%lu EClock ticks\n",
               report.worst_count, (unsigned long)report.worst_start, (unsigned long)report.worst_end);
        for (unsigned i = 0; i < report.worst_count; ++i) {
            const ReadEvent *event = &report.worst[i];
            printf("[WAV TRACE] generation=%lu bytes=%u ready=%u due=%lu start=%lu end=%lu EClock ticks\n",
                   (unsigned long)event->generation, event->bytes, event->ready, (unsigned long)event->due,
                   (unsigned long)event->start, (unsigned long)event->end);
        }
    }
}
