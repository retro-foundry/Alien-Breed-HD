#ifndef AB3D_RENDERER_FIXED_H
#define AB3D_RENDERER_FIXED_H
#include <stdint.h>

/* Interpolation by an unsigned 0.32 phase. Keep the existing distinction:
 * camera coordinates truncate the final sum; object positions/angles truncate
 * the delta before adding the previous integer position. */
static inline int32_t renderer_interp_fixed_delta_i32(int32_t delta,uint32_t alpha)
{
    uint64_t magnitude=delta<0?(uint64_t)-(int64_t)delta:(uint64_t)delta;
    int64_t result=(int64_t)((magnitude*alpha)>>32);
    return (int32_t)(delta<0?-result:result);
}

static inline int32_t renderer_interp_fixed_i32(int32_t from,int32_t to,uint32_t alpha)
{
    int64_t delta=(int64_t)to-from;
    uint64_t magnitude=delta<0?(uint64_t)-delta:(uint64_t)delta;
    uint64_t product=magnitude*alpha;
    int64_t whole=(int64_t)from+(delta<0?-(int64_t)(product>>32):(int64_t)(product>>32));
    if((uint32_t)product) {
        if(delta>0 && whole<0)whole++;
        else if(delta<0 && whole>0)whole--;
    }
    return (int32_t)whole;
}

/* Nearest integer from signed 8.24 projection, ties away from zero.
 * WallRoutine3 projection stays in range of the original bias addition. */
static inline int32_t renderer_project_round_24(int64_t numerator)
{
#ifdef AB3D_DOS
    uint32_t low = (uint32_t)numerator, high = (uint32_t)((uint64_t)numerator >> 32);
    /* Unsigned high-word comparison puts !negative in carry. ADC then adds
     * the exact half-unit bias and propagates the low-word carry. Only the
     * low 32 quotient bits are returned, so the high-word shift is unused. */
    __asm__("cmpl $0x80000000, %1\n\t"
            "adcl $8388607, %0\n\t"
            "adcl $0, %1\n\t"
            "shrdl $24, %1, %0"
            : "+&r"(low), "+&r"(high) : : "cc");
    return (int32_t)low;
#else
    return (int32_t)((numerator + (numerator < 0 ? 8388607 : 8388608)) >> 24);
#endif
}

/* Signed nearest division by 2^shift, with ties away from zero (0..31).
 * Round the arithmetic quotient from its low-bit remainder; adding a bias to
 * the original signed value could overflow at INT32_MIN/MAX. */
static inline int32_t renderer_round_shift_away_i32(int32_t value,unsigned shift)
{
    if(!shift)return value;
#ifdef AB3D_DOS
    if(__builtin_constant_p(shift) && shift==8) {
        /* Add the half-unit bias across a sign-extended pair, including its
         * carry, so INT32_MIN/MAX retain their original wide rounding. */
        uint32_t low=(uint32_t)value,high=(uint32_t)(value>>31);
        __asm__("cmpl $0x80000000, %0\n\t"
                "adcl $127, %0\n\t"
                "adcl $0, %1\n\t"
                "shrdl $8, %1, %0"
                : "+&r"(low), "+&r"(high) : : "cc");
        return (int32_t)low;
    }
#endif
    uint32_t remainder=(uint32_t)value&((UINT32_C(1)<<shift)-1);
    uint32_t half=UINT32_C(1)<<(shift-1);
    return (value>>shift)+(remainder>=half+(value<0));
}

#ifdef AB3D_AMIGA
/* Divide the low quotient word using two base-65536 digits. The divisor
 * has at least 17 bits, and high < divisor. Normalization bounds each
 * trial quotient to at most two corrections. This uses native 32-bit
 * division on the 060 even when the original numerator is wide. */
static inline uint32_t renderer_amiga_divide_low(uint32_t high,uint32_t low,uint32_t divisor)
{
    unsigned shift=__builtin_clz(divisor);
    uint32_t normalized=divisor<<shift;
    uint32_t v1=normalized>>16,v0=normalized&65535;
    uint32_t upper=shift?(high<<shift)|(low>>(32-shift)):high;
    uint32_t lower=low<<shift;
    uint32_t u1=lower>>16,u0=lower&65535;
    uint32_t q1=0;
    if(upper>=v1) {
        q1=upper/v1;
        uint32_t remainder=upper-q1*v1;
        while(q1>=65536u || q1*v0>(remainder<<16)+u1) {
            --q1;
            remainder+=v1;
            if(remainder>=65536u)break;
        }
    }
    uint32_t middle=(upper<<16)+u1-q1*normalized;
    uint32_t q0=middle/v1;
    uint32_t remainder=middle-q0*v1;
    while(q0>=65536u || q0*v0>(remainder<<16)+u0) {
        --q0;
        remainder+=v1;
        if(remainder>=65536u)break;
    }
    return (q1<<16)|q0;
}

/* Keep the rare wide division out of the common narrow projection path.
 * The same signed quotient is retained for near-plane and large-world
 * coordinates. */
static __attribute__((noinline)) int64_t renderer_amiga_divide_wide(int64_t numerator,int32_t divisor)
{
    int negative = (numerator < 0) != (divisor < 0);
    uint64_t magnitude = numerator < 0 ? -(uint64_t)numerator : (uint64_t)numerator;
    uint32_t denominator = divisor < 0 ? -(uint32_t)divisor : (uint32_t)divisor;
    /* Projection denominators often include a fixed binary scale. Cancel
     * it exactly before division: floor(n/(d*2^k)) = floor((n>>k)/d). */
    if (!(denominator & 65535)) {
        magnitude >>= 16;
        denominator >>= 16;
    } else if (!(denominator & 255)) {
        magnitude >>= 8;
        denominator >>= 8;
    }
    uint32_t high = magnitude >> 32, low = magnitude;
    uint64_t result;
    if (!high) {
        result = low / denominator;
    } else if (denominator <= 65535) {
        uint32_t quotient_high = high / denominator;
        uint32_t upper = ((high % denominator) << 16) | (low >> 16);
        uint32_t quotient_upper = upper / denominator;
        uint32_t lower = ((upper % denominator) << 16) | (low & 65535);
        result = ((uint64_t)quotient_high << 32) | (quotient_upper << 16) | (lower / denominator);
    } else {
        uint32_t quotient_high=0;
        if(high>=denominator) {
            quotient_high=high/denominator;
            high-=quotient_high*denominator;
        }
        result=((uint64_t)quotient_high<<32)|renderer_amiga_divide_low(high,low,denominator);
    }
    return (int64_t)(negative ? -result : result);
}
#endif

/* Exact signed 64/32 division. Most projection/interpolation quotients need
 * one 386 DIV; the high-word step also preserves genuinely wide results.
 * Unlike __divdi3, the divisor's upper word is known to be zero here. */
static inline int64_t renderer_divide_i64_i32(int64_t numerator, int32_t divisor)
{
#ifdef AB3D_DOS
    int negative = (numerator < 0) != (divisor < 0);
    uint64_t magnitude = numerator < 0 ? UINT64_C(0) - (uint64_t)numerator : (uint64_t)numerator;
    uint32_t denominator = divisor < 0 ? 0u - (uint32_t)divisor : (uint32_t)divisor;
    uint32_t high = magnitude >> 32, low = magnitude, quotient_high = 0;
    if (high >= denominator) {
        quotient_high = high / denominator;
        high %= denominator;
    }
    uint32_t quotient, remainder;
    __asm__("divl %4" : "=a"(quotient), "=d"(remainder)
            : "a"(low), "d"(high), "rm"(denominator) : "cc");
    uint64_t result = ((uint64_t)quotient_high << 32) | quotient;
    return (int64_t)(negative ? UINT64_C(0) - result : result);
#elif defined(AB3D_AMIGA)
    if (numerator >= INT32_MIN && numerator <= INT32_MAX &&
        !(numerator == INT32_MIN && divisor == -1))
        return (int32_t)numerator / divisor;
    return renderer_amiga_divide_wide(numerator,divisor);
#else
    return numerator / divisor;
#endif
}

/* Every two-byte read is safe when the largest unsigned offset fits without
 * addition wrapping. Short/truncated inputs keep their checked sampling path. */
static inline int renderer_word_offsets_fit_u32(uint32_t base,uint32_t maximum,uint32_t bytes)
{
    return bytes>=2 && base<=bytes-2 && maximum<=bytes-2-base;
}

typedef struct {
    int32_t columns,width,step;
} RendererSkyStepCache;

/* Sky spans share this exact truncating quotient. Both positive inputs are
 * keys; projection/FOV changes update columns and width before lookup. */
static inline int32_t renderer_sky_step_cached(RendererSkyStepCache *cache,int32_t columns,int32_t width)
{
    if(cache->columns==columns && cache->width==width)return cache->step;
    int32_t step=(int32_t)renderer_divide_i64_i32((int64_t)columns*65536,width);
    cache->columns=columns;cache->width=width;cache->step=step;
    return step;
}

/* Billboard projection with an authored 16.16 scale and positive depth.
 * Whole-pixel scales cancel the common 65536 factor exactly. Fractional
 * scales retain the original wide numerator and denominator. */
static inline int64_t renderer_project_size_fp16(int32_t size,int64_t scale,int32_t depth)
{
#ifdef AB3D_AMIGA
    /* For positive billboard sizes, floor(size*scale/(depth*65536))
     * equals floor(floor(size*scale/65536)/depth). Under these bounds
     * the two partial products and their sum fit unsigned 32 bits. */
    if(size>=0 && size<=65535 && scale>=0 && scale<=UINT32_MAX && depth>0) {
        uint32_t native=(uint32_t)scale;
        uint32_t projected=(uint32_t)size*(native>>16)+
            (((uint32_t)size*(uint16_t)native)>>16);
        return projected/(uint32_t)depth;
    }
#endif
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    if(!(scale&65535))
        return renderer_divide_i64_i32((int64_t)size*(scale>>16),depth);
#endif
    return ((int64_t)size*scale)/((int64_t)depth<<16);
}

/* Endpoint-anchored wall interpolation: zero/full-span positions and constant
 * attributes already have their exact result, including signed deltas. */
static inline int64_t renderer_wall_interpolate_delta(int64_t delta, int32_t position, int32_t span)
{
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    if (!position) return 0;
    if (position == span) return delta;
    if (!delta) return 0;
#endif
    return renderer_divide_i64_i32(delta * position, span);
}

/* Nearest projection quotient, ties away from zero. The depth is positive
 * and the projection numerator leaves room for its half-depth bias. */
static inline int64_t renderer_divide_round_i64_i32(int64_t numerator, int32_t depth)
{
    return renderer_divide_i64_i32(numerator >= 0 ? numerator + depth / 2 : numerator - depth / 2, depth);
}

typedef struct {
    int64_t numerator;
    int32_t depth, quotient;
    int valid;
} RendererRoundCache;

/* Adjacent polygon edges share an endpoint. Cache the full division inputs,
 * keeping the screen centre outside the cache so view changes remain exact. */
static inline int32_t renderer_divide_round_cached(RendererRoundCache *cache, int64_t numerator, int32_t depth)
{
    if (cache->valid && cache->numerator == numerator && cache->depth == depth)
        return cache->quotient;
    int32_t quotient = (int32_t)renderer_divide_round_i64_i32(numerator, depth);
    cache->numerator = numerator;
    cache->depth = depth;
    cache->quotient = quotient;
    cache->valid = 1;
    return quotient;
}

/* AB3DI.s texturedwater: cancel the common factor in sine*256/(depth*64).
 * The doubled sine table is bounded by +/-65536, so the numerator fits 32 bits. */
static inline int32_t renderer_water_vertical_refraction(int32_t sine, int32_t distance)
{
    return sine * 4 / (distance + 300);
}

/* WallRoutine3.ChipMem.s wall texture column selection, using the port's
 * perspective-correct tex/z interpolation. inv_z is positive, at most 2^24
 * (the one-world-unit near plane); the resulting column fits int32_t.
 * floor(trunc(tex_z * 2^24 / inv_z) / 2^24) == floor(tex_z / inv_z)
 * for these integer inputs, including negative texture coordinates.
 * The reduced quotient fits a single 386 IDIV instead of libgcc's 64-bit
 * division. Keep the original expression as the portable implementation. */
static inline int32_t renderer_wall_tex_column(int64_t tex_z, int32_t inv_z)
{
#ifdef AB3D_DOS
    int32_t quotient, remainder;
    __asm__("idivl %4"
            : "=a"(quotient), "=d"(remainder)
            : "a"((uint32_t)tex_z), "d"((int32_t)(tex_z >> 32)), "rm"(inv_z)
            : "cc");
    return quotient - (remainder < 0);
#elif defined(AB3D_AMIGA)
    if (tex_z >= INT32_MIN && tex_z <= INT32_MAX) {
        int32_t n=(int32_t)tex_z;
        return n<0?(n+1)/inv_z-1:n/inv_z;
    }
    return tex_z<0?(int32_t)renderer_divide_i64_i32(tex_z+1,inv_z)-1:
                   (int32_t)renderer_divide_i64_i32(tex_z,inv_z);
#else
    return (int32_t)(((tex_z * INT64_C(16777216)) / inv_z) >> 24);
#endif
}

typedef struct {
    uint32_t quotient, quotient_step, remainder, remainder_step;
    uint32_t fraction, fraction_step, divisor;
} RendererWallTextureWalk;

/* ScreenWallstripdraw with constant inverse Z. Keep the original 16-bit
 * interpolation fraction and Euclidean remainder separately: their carries
 * reproduce floor((phase >> 16) / inv_z), including negative steps. */
static inline int renderer_wall_texture_walk_init(RendererWallTextureWalk *walk,
                                                  int64_t phase, int64_t step, int32_t inv_z)
{
    int64_t integer_step = step >> 16;
    if (inv_z <= 0 || integer_step < INT32_MIN || integer_step > INT32_MAX) return 0;
    int32_t quotient = renderer_wall_tex_column(phase >> 16, inv_z);
    int32_t quotient_step = renderer_wall_tex_column(integer_step, inv_z);
    walk->quotient = (uint32_t)quotient;
    walk->quotient_step = (uint32_t)quotient_step;
    walk->remainder = (uint32_t)((phase >> 16) - (int64_t)quotient * inv_z);
    walk->remainder_step = (uint32_t)(integer_step - (int64_t)quotient_step * inv_z);
    walk->fraction = (uint32_t)phase & 65535;
    walk->fraction_step = (uint32_t)step & 65535;
    walk->divisor = (uint32_t)inv_z;
    return 1;
}

static inline void renderer_wall_texture_walk_advance(RendererWallTextureWalk *walk)
{
    uint32_t fraction = walk->fraction + walk->fraction_step;
    uint32_t remainder = walk->remainder + walk->remainder_step + (fraction >> 16);
    walk->fraction = fraction & 65535;
    walk->quotient += walk->quotient_step;
    if (remainder >= walk->divisor) {
        remainder -= walk->divisor;
        walk->quotient++;
    }
    walk->remainder = remainder;
}
#endif
