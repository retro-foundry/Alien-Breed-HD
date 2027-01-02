#ifndef AB3D_AMIGA_WAV_H
#define AB3D_AMIGA_WAV_H

#include <stdbool.h>
#include <stdint.h>

typedef struct {
    uint32_t data_offset, data_bytes;
    unsigned rate, channels;
} AmigaWavFormat;

typedef bool (*AmigaWavRead)(void *source, uint32_t offset, void *buffer, unsigned bytes);

/* Return a diagnostic on failure. The callback must read the entire range. */
const char *amiga_wav_parse(AmigaWavRead read_at, void *source, uint32_t file_size,
                            AmigaWavFormat *format);
void amiga_wav_split(int8_t *left, int8_t *right, const uint8_t *pcm,
                     unsigned frames, unsigned channels);

#endif
