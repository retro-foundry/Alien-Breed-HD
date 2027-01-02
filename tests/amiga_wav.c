/* Host test: cc -Isrc/platform/amiga tests/amiga_wav.c src/platform/amiga/amiga_wav.c -o amiga_wav_test */
#include "amiga_wav.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    uint8_t bytes[128];
    uint32_t length;
} WavFixture;

static bool read_at(void *source, uint32_t offset, void *buffer, unsigned bytes)
{
    WavFixture *wav = source;
    if (offset > wav->length || bytes > wav->length - offset) return false;
    memcpy(buffer, wav->bytes + offset, bytes);
    return true;
}

static void write_u32(uint8_t *out, uint32_t value)
{
    for (unsigned i = 0; i < 4; ++i) out[i] = (uint8_t)(value >> (8 * i));
}

static unsigned add_chunk(WavFixture *wav, const char *id, const void *data, unsigned length)
{
    unsigned offset = wav->length + 8;
    assert(offset + length + (length & 1) <= sizeof wav->bytes);
    memcpy(wav->bytes + wav->length, id, 4);
    write_u32(wav->bytes + wav->length + 4, length);
    memcpy(wav->bytes + offset, data, length);
    wav->length = offset + length + (length & 1);
    write_u32(wav->bytes + 4, wav->length - 8);
    return offset;
}

int main(void)
{
    WavFixture wav = {.bytes = "RIFF\0\0\0\0WAVE", .length = 12};
    uint8_t pcm[] = {128, 255, 0, 128, 192, 64};
    uint8_t fmt[] = {1, 0, 2, 0, 0x60, 0x6d, 0, 0, 0xc0, 0xda, 0, 0, 2, 0, 8, 0};
    add_chunk(&wav, "JUNK", "odd", 3);
    unsigned payload = add_chunk(&wav, "data", pcm, sizeof pcm);
    unsigned format = add_chunk(&wav, "fmt ", fmt, sizeof fmt);
    add_chunk(&wav, "LIST", "metadata", 8);
    AmigaWavFormat parsed;
    assert(!amiga_wav_parse(read_at, &wav, wav.length, &parsed));
    assert(parsed.data_offset == payload && parsed.data_bytes == sizeof pcm);
    assert(parsed.rate == 28000 && parsed.channels == 2);

    int8_t left[3], right[3];
    amiga_wav_split(left, right, pcm, 3, 2);
    assert(left[0] == 0 && left[1] == -128 && left[2] == 64);
    assert(right[0] == 127 && right[1] == 0 && right[2] == -64);
    amiga_wav_split(left, right, pcm, 3, 1);
    assert(memcmp(left, right, sizeof left) == 0);
    assert(left[0] == 0 && left[1] == 127 && left[2] == -128);

    assert(amiga_wav_parse(read_at, &wav, wav.length - 1, &parsed));
    wav.bytes[format + 14] = 16;
    assert(strstr(amiga_wav_parse(read_at, &wav, wav.length, &parsed), "8-bit PCM"));
    wav.bytes[format + 14] = 8;
    wav.bytes[format + 12] = 1;
    assert(amiga_wav_parse(read_at, &wav, wav.length, &parsed));
    wav.bytes[format + 12] = 2;
    write_u32(wav.bytes + payload - 4, sizeof pcm - 1);
    assert(amiga_wav_parse(read_at, &wav, wav.length, &parsed));
    write_u32(wav.bytes + payload - 4, UINT32_MAX);
    assert(amiga_wav_parse(read_at, &wav, wav.length, &parsed));

    WavFixture mono = {.bytes = "RIFF\0\0\0\0WAVE", .length = 12};
    fmt[2] = fmt[12] = 1;
    write_u32(fmt + 8, 28000);
    add_chunk(&mono, "fmt ", fmt, sizeof fmt);
    add_chunk(&mono, "data", pcm, 3);
    assert(!amiga_wav_parse(read_at, &mono, mono.length, &parsed));
    assert(parsed.channels == 1 && parsed.data_bytes == 3);
    write_u32(mono.bytes + 4, mono.length - 9);
    assert(amiga_wav_parse(read_at, &mono, mono.length, &parsed));

    puts("Amiga WAV parsing and Paula PCM conversion passed");
    return 0;
}
