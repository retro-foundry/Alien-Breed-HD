#ifndef AB3D_AMIGA_WAV_STREAM_H
#define AB3D_AMIGA_WAV_STREAM_H

#include <stdbool.h>
#include <stdint.h>

#ifndef AB3D_AMIGA_WAV_BLOCK_BYTES
#define AB3D_AMIGA_WAV_BLOCK_BYTES 4096
#endif
#ifndef AB3D_AMIGA_WAV_DMA_FRAMES
#define AB3D_AMIGA_WAV_DMA_FRAMES 1024
#endif

enum { AMIGA_MUSIC_PATH_MAX = 512 };
typedef enum {
    AMIGA_MUSIC_AUTO, AMIGA_MUSIC_CD, AMIGA_MUSIC_WAV, AMIGA_MUSIC_OFF, AMIGA_MUSIC_RAM
} AmigaMusicSource;

typedef struct {
    AmigaMusicSource source;
    const char *benchmark_file;
    unsigned read_stall_ms, paula_stall_ms, baseline_ms;
    bool trace, benchmark_once;
} AmigaMusicOptions;

extern AmigaMusicOptions amiga_music_options;

typedef enum { WAV_IDLE, WAV_PRIMING, WAV_READY, WAV_FINISHED, WAV_FAILED } AmigaWavState;

typedef struct {
    uint32_t generation;
    AmigaWavState state;
    unsigned rate, channels, volume, ready_bytes;
    bool eof;
} AmigaWavStreamInfo;

typedef struct {
    const uint8_t *pcm;
    unsigned bytes;
    bool end;
} AmigaWavBlock;

/* Game thread. Shutdown follows cancellation and a Paula flush. */
bool amiga_wav_stream_init(void);
void amiga_wav_stream_start(const char *path, bool once, unsigned volume);
void amiga_wav_stream_stop(void);
void amiga_wav_stream_set_volume(unsigned volume);
void amiga_wav_stream_shutdown(void);
void amiga_wav_stream_capture_reads(uint64_t start, uint64_t end);
void amiga_wav_stream_report(void);

/* The Paula task owns a block from take to release, even across a stop. */
AmigaWavStreamInfo amiga_wav_stream_info(void);
bool amiga_wav_stream_take(uint32_t generation, AmigaWavBlock *block);
void amiga_wav_stream_release(void);
bool amiga_wav_stream_reprimed(const AmigaWavStreamInfo *info);
/* Call with Exec scheduling excluded while submitting a stereo pair. */
bool amiga_wav_stream_current(uint32_t generation);
void amiga_wav_stream_drained(uint32_t generation, bool device_error);

bool amiga_audio_can_stream(void);
void amiga_audio_wake(void);
void amiga_audio_flush_stream(void);
bool amiga_audio_stream_played(void);
void amiga_music_report(void);

#endif
