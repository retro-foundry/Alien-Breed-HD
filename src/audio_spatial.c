#include "audio.h"
#include <math.h>
#include <limits.h>

int audio_distance_volume(int noise_volume, int dx, int dz)
{
#ifdef AB3D_AMIGA
    /* The original four-channel Paula player uses integer attenuation and
     * two Newton iterations, followed by a native 0..64 volume. */
    if (noise_volume <= 0) return 0;
    if (dx >= -16384 && dx <= 16383 && dz >= -16384 && dz <= 16383) {
        uint32_t distance2 = (uint32_t)(dx * dx) + (uint32_t)(dz * dz);
        if (!distance2) return 255;
        unsigned highest = 0;
        uint32_t bits = distance2;
        if (bits >> 16) { bits >>= 16; highest += 16; }
        if (bits >> 8) { bits >>= 8; highest += 8; }
        if (bits >> 4) { bits >>= 4; highest += 4; }
        if (bits >> 2) { bits >>= 2; highest += 2; }
        if (bits >> 1) ++highest;
        int estimate = 1 << (highest / 2);
        for (unsigned i = 0; i < 2; ++i) {
            estimate -= ((estimate * estimate - (int32_t)distance2) >> 1) / estimate;
            if (estimate < 1) estimate = 1;
        }
        int loudness = noise_volume > 511 ? 32767 : noise_volume * 64;
        unsigned volume = (unsigned)(loudness / ((estimate >> 2) + 1));
        return volume >= 64 ? 255 : (volume * 255 + 32) / 64;
    }
#endif
    /* SoundPlayer.s MakeSomeNoise's inverse-distance curve and loudness cap.
     * Keep fractional distance/gain until the final 0..255 mixer conversion:
     * rounding first to Paula's integer 0..64 caused audible volume steps. */
    uint64_t squared = (uint64_t)((int64_t)dx * dx) +
                       (uint64_t)((int64_t)dz * dz);
    if (noise_volume <= 0) return 0;
    if (squared == 0) return 255;
    int64_t numerator = (int64_t)noise_volume * 64;
    if (numerator > 32767) numerator = 32767;
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    /* Same MakeSomeNoise inverse-distance curve, retaining the PC port's
     * fractional gain until its final 0..255 conversion. For candidate v:
     *   v <= numerator*255 / (16*(sqrt(squared)+4))
     * iff squared*(16*v)^2 <= (numerator*255-64*v)^2.
     * Reject v=1 first; the remaining products then fit in uint64_t even
     * for callers with full-range int coordinates. No distance quantization. */
    uint64_t gain = (uint64_t)numerator * 255u;
    if (squared > (gain - 64u) * (gain - 64u) / 256u) return 0;
    unsigned low = 0, high = 256;
    while (high - low > 1) {
        unsigned v = (low + high) / 2;
        uint64_t remaining = gain - 64u * v;
        if (squared * (256u * v * v) <= remaining * remaining) low = v;
        else high = v;
    }
    return (int)low;
#else
    double volume = (double)numerator / (sqrt((double)squared) / 4.0 + 1.0);
    if (volume >= 64.0) return 255;
    return (int)(volume * 255.0 / 64.0);
#endif
}

int audio_world_volume(int noise_volume, int16_t dx, int16_t dz,
                       int16_t sine, int16_t cosine)
{
    /* AB3DI.s RotateObjectPts supplies Noisex/Noisez to MakeSomeNoise.
     * The port's sine/cosine table uses Q14. The original transform doubles
     * the rotated forward depth while keeping the lateral coordinate at scale. */
    int32_t x = ((int32_t)dx * cosine - (int32_t)dz * sine) >> 14;
    int32_t z = ((int32_t)dx * sine + (int32_t)dz * cosine) >> 13;
    return audio_distance_volume(noise_volume, x, z);
}
