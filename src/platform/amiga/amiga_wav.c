#include "amiga_wav.h"

#include <string.h>

static uint32_t le32(const uint8_t *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static unsigned le16(const uint8_t *p)
{
    return p[0] | (unsigned)p[1] << 8;
}

const char *amiga_wav_parse(AmigaWavRead read_at, void *source, uint32_t file_size,
                            AmigaWavFormat *format)
{
    uint8_t header[12];
    if (file_size < sizeof header || !read_at(source, 0, header, sizeof header) ||
        memcmp(header, "RIFF", 4) || memcmp(header + 8, "WAVE", 4))
        return "Expected a RIFF/WAVE file";

    uint32_t riff_bytes = le32(header + 4);
    if (riff_bytes < 4 || riff_bytes > file_size - 8)
        return "RIFF size exceeds the file bounds";
    uint32_t end = riff_bytes + 8;
    AmigaWavFormat result = {0};
    for (uint32_t offset = sizeof header; offset < end;) {
        uint8_t chunk[8];
        if (end - offset < sizeof chunk || !read_at(source, offset, chunk, sizeof chunk))
            return "Truncated WAV chunk header";
        uint32_t bytes = le32(chunk + 4);
        uint32_t data = offset + sizeof chunk;
        if (bytes > end - data || (bytes == end - data && (bytes & 1)))
            return "WAV chunk exceeds the RIFF bounds or is missing padding";

        if (!memcmp(chunk, "fmt ", 4)) {
            uint8_t fmt[16];
            if (result.rate || bytes < sizeof fmt || !read_at(source, data, fmt, sizeof fmt))
                return "Invalid WAV format chunk";
            unsigned channels = le16(fmt + 2);
            uint32_t rate = le32(fmt + 4);
            if (le16(fmt) != 1 || le16(fmt + 14) != 8 || (channels != 1 && channels != 2) ||
                rate < 8000 || rate > 28000)
                return "Convert to unsigned 8-bit PCM WAV, mono or stereo, at 8000-28000 Hz";
            if (le16(fmt + 12) != channels || le32(fmt + 8) != rate * channels)
                return "Invalid PCM block alignment or byte rate";
            result.rate = rate;
            result.channels = channels;
        } else if (!memcmp(chunk, "data", 4)) {
            if (result.data_offset || !bytes)
                return "Invalid WAV data chunk";
            result.data_offset = data;
            result.data_bytes = bytes;
        }
        offset = data + bytes + (bytes & 1);
    }
    if (!result.rate || !result.data_bytes || result.data_bytes % result.channels)
        return "WAV is missing format or PCM data, or ends on a partial sample frame";
    *format = result;
    return NULL;
}

void amiga_wav_split(int8_t *left, int8_t *right, const uint8_t *pcm,
                     unsigned frames, unsigned channels)
{
    if (channels == 2) {
        for (unsigned i = 0; i < frames; ++i, pcm += 2) {
            left[i] = (int8_t)(pcm[0] ^ 0x80);
            right[i] = (int8_t)(pcm[1] ^ 0x80);
        }
    } else {
        for (unsigned i = 0; i < frames; ++i)
            left[i] = right[i] = (int8_t)(pcm[i] ^ 0x80);
    }
}
