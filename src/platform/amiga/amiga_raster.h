#ifndef AB3D_AMIGA_RASTER_H
#define AB3D_AMIGA_RASTER_H
#include <stdint.h>
#include <limits.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

typedef struct {
    const uint8_t *source;
    uint8_t *texels;
    unsigned words;
    uint32_t *column_offsets;
} AmigaWallTexture;

typedef struct {
    uint16_t *pixels;
    bool solid;
} AmigaFloorShade;

void amiga_raster_release_gameplay_caches(void);
void amiga_raster_prepare_gameplay_caches(void);
void amiga_raster_prepare_small_wall_cache(void);
void amiga_prepare_wall_texture(unsigned slot,const uint8_t *source,size_t bytes);
void amiga_prepare_floor_texture(unsigned slot,const uint8_t *texture,const uint8_t *palette,unsigned variants);
const AmigaWallTexture *amiga_wall_texture_lookup(const uint8_t *source);
const AmigaFloorShade *amiga_floor_texture_lookup(const uint8_t *texture,const uint8_t *palette);

typedef struct {
    const uint8_t *column;
    const uint16_t *palette;
    uint32_t y,dy;
} AmigaWallRectColumn;

void amiga_raster_wall_rect(uint16_t *dst,unsigned stride,unsigned width,unsigned height,
    const AmigaWallRectColumn *columns,unsigned mask,bool cap_top,bool cap_bottom);
void amiga_raster_wall_magnified_320(uint16_t *dst,unsigned count,const uint8_t *column,
    const uint16_t *palette,uint32_t y,uint32_t dy,unsigned mask);
void amiga_raster_wall_cached(uint16_t *dst,unsigned count,unsigned stride,
    const uint8_t *column,const uint16_t *palette,uint32_t y,uint32_t dy,unsigned mask);
void amiga_raster_wall_mapped(uint16_t *dst,unsigned count,unsigned stride,
    const uint8_t *column,const uint16_t *palette,uint32_t y,uint32_t dy,unsigned mask);
bool amiga_raster_wall_mapped_pair(uint16_t *dst,unsigned count,unsigned stride,
    const uint8_t *a,const uint16_t *pal_a,uint32_t ya,uint32_t dya,unsigned mask_a,
    const uint8_t *b,const uint16_t *pal_b,uint32_t yb,uint32_t dyb,unsigned mask_b);
typedef struct {
    const uint8_t *wad,*ptr;
    size_t wad_bytes,ptr_bytes;
    const uint16_t *palette;
    uint32_t ptr_offset,u,du,v,dv;
    unsigned columns,rows,down_strip;
} AmigaSpriteRows;
typedef struct { unsigned visible,drawn; } AmigaSpriteCoverage;
void amiga_raster_clear_prepared_sprites(void);
void amiga_raster_prepare_sprite_frame(unsigned slot,const AmigaSpriteRows *sprite);
const uint8_t *amiga_raster_prepared_sprite_columns(const AmigaSpriteRows *sprite);

void amiga_raster_sprite_batch_begin(uint16_t *surface,unsigned height);
void amiga_raster_sprite_batch_end(void);
bool amiga_raster_sprite_batch_active(void);
bool amiga_raster_sprite_batch_rect_hidden(int left,int top,int right,int bottom);

AmigaSpriteCoverage amiga_raster_sprite_rows_320(uint16_t *dst,unsigned width,unsigned height,
    const AmigaSpriteRows *sprite);
unsigned amiga_raster_sprite_column(uint16_t *dst,unsigned count,unsigned stride,
    const uint8_t *source,const uint16_t *palette,const int *rows,unsigned limit,
    unsigned shift,bool decoded);
void amiga_raster_floor_span_cached(uint16_t *dst,unsigned count,const AmigaFloorShade *shade,
    uint32_t u,uint32_t v,int32_t du,int32_t dv,int32_t level,int32_t step);
void amiga_raster_report_cache(void);
void amiga_raster_record_pair(unsigned count);

static inline const uint8_t *amiga_decoded_wall_column(const AmigaWallTexture *wall, unsigned col,unsigned rows)
{
    return wall->texels+(col/3)*rows+(col%3)*wall->words;
}

/* Floor/ceiling sideloop edge tables. Only the visible row band is cleared. */
static inline void amiga_raster_floor_edges_init(int16_t *left, int16_t *right,
                                               unsigned count, int16_t empty_left)
{
    if (count & 1) { *left++=empty_left; *right++=-1; --count; }
    if (!count) return;
    uint32_t packed=(uint32_t)(uint16_t)empty_left<<16 | (uint16_t)empty_left;
    uint32_t empty_right=UINT32_MAX;
    unsigned pairs=count/2-1;
    __asm__ volatile(
        "1: move.l %[l],(%[left])+\n\t"
        "move.l %[r],(%[right])+\n\t"
        "dbra %[count],1b"
        : [left] "+&a"(left), [right] "+&a"(right), [count] "+&d"(pairs)
        : [l] "d"(packed), [r] "d"(empty_right)
        : "cc","memory");
}

static inline void amiga_raster_floor_edge(int16_t *left, int16_t *right,
    int16_t *left_bright, int16_t *right_bright, unsigned count,
    uint32_t x, uint32_t dx, uint32_t bright, uint32_t db)
{
    /* Callers prove the complete edge fits signed 16.16. For edges on
     * one side of zero, the right-edge rounding bias is constant. */
    if(!count)return;
    uint32_t last=x+(count-1)*dx;
    bool positive=x<=0x7fff0000u && last<=0x7fff0000u;
    if(count>=8 && (positive || ((int32_t)x<=0 && (int32_t)last<=0))) {
        unsigned rows=count-1,column,shade;
        unsigned bias=positive?65535:0;
        if(!left_bright && !right_bright) {
            __asm__ volatile(
                "1: move.l %[x],%[column]\n\tswap %[column]\n\t"
                "cmp.w (%[left])+,%[column]\n\tbge.s 2f\n\tmove.w %[column],-2(%[left])\n\t"
                "2: move.l %[x],%[column]\n\tadd.l %[bias],%[column]\n\tswap %[column]\n\t"
                "cmp.w (%[right])+,%[column]\n\tble.s 3f\n\tmove.w %[column],-2(%[right])\n\t"
                "3: add.l %[dx],%[x]\n\tdbra %[rows],1b"
                : [left] "+&a"(left),[right] "+&a"(right),[x] "+&d"(x),[rows] "+&d"(rows),
                  [column] "=&d"(column)
                : [dx] "d"(dx),[bias] "d"(bias):"cc","memory");
            return;
        }
        if(left_bright && right_bright) {
            __asm__ volatile(
                "1: move.l %[bright],%[shade]\n\tswap %[shade]\n\t"
                "move.l %[x],%[column]\n\tswap %[column]\n\t"
                "cmp.w (%[left])+,%[column]\n\tbge.s 2f\n\t"
                "move.w %[column],-2(%[left])\n\tmove.w %[shade],(%[lb])\n\t"
                "2: move.l %[x],%[column]\n\tadd.l %[bias],%[column]\n\tswap %[column]\n\t"
                "cmp.w (%[right])+,%[column]\n\tble.s 3f\n\t"
                "move.w %[column],-2(%[right])\n\tmove.w %[shade],(%[rb])\n\t"
                "3: addq.l #2,%[lb]\n\taddq.l #2,%[rb]\n\t"
                "add.l %[dx],%[x]\n\tadd.l %[db],%[bright]\n\tdbra %[rows],1b"
                : [left] "+&a"(left),[right] "+&a"(right),[lb] "+&a"(left_bright),
                  [rb] "+&a"(right_bright),[x] "+&d"(x),[bright] "+&d"(bright),
                  [rows] "+&d"(rows),[column] "=&d"(column),[shade] "=&d"(shade)
                : [dx] "d"(dx),[db] "d"(db),[bias] "d"(bias):"cc","memory");
            return;
        }
    }
    for (unsigned i=0;i<count;i++) {
        int l=(int32_t)x>>16;
        int r=l+((int32_t)x>0 && (uint16_t)x!=0);
        if(l<left[i]) {
            left[i]=(int16_t)l;
            if(left_bright)left_bright[i]=(int16_t)(bright>>16);
        }
        if(r>right[i]) {
            right[i]=(int16_t)(r>INT16_MAX?INT16_MAX:r);
            if(right_bright)right_bright[i]=(int16_t)(bright>>16);
        }
        x+=dx;
        bright+=db;
    }
}

typedef struct {
    const uint8_t *strip;
    const uint16_t *palette;
    unsigned shift;
} AmigaFlatWallColumn;

static inline void amiga_flat_wall_column(AmigaFlatWallColumn *column, const uint8_t *texture,
                                           const AmigaWallTexture *decoded,
                                           const uint8_t *zero, int col, unsigned rows)
{
    column->strip = col < 0 ? zero : decoded ? amiga_decoded_wall_column(decoded,col,rows)
                                           : texture + (col / 3) * rows * 2;
    column->shift = col < 0 ? 0 : (unsigned)(col % 3) * 5;
}

static inline void amiga_raster_copy_words(uint16_t *dst,const uint16_t *src,unsigned count)
{
    unsigned groups=count/16;
    if(groups) {
        --groups;
        __asm__ volatile("1: move.l (%[src])+,(%[dst])+\n\t"
            "move.l (%[src])+,(%[dst])+\n\tmove.l (%[src])+,(%[dst])+\n\t"
            "move.l (%[src])+,(%[dst])+\n\tmove.l (%[src])+,(%[dst])+\n\t"
            "move.l (%[src])+,(%[dst])+\n\tmove.l (%[src])+,(%[dst])+\n\t"
            "move.l (%[src])+,(%[dst])+\n\tdbra %[groups],1b"
            : [src] "+&a"(src),[dst] "+&a"(dst),[groups] "+&d"(groups): : "cc","memory");
    }
    unsigned pairs=(count&15)/2;
    if(pairs) {
        --pairs;
        __asm__ volatile("1: move.l (%[src])+,(%[dst])+\n\tdbra %[pairs],1b"
            : [src] "+&a"(src),[dst] "+&a"(dst),[pairs] "+&d"(pairs): : "cc","memory");
    }
    if(count&1)*dst=*src;
}

/* Use complete bus bursts for aligned framebuffer transfers. The source
 * and destination are distinct buffers, including RTG history pages. */
static inline void amiga_raster_copy_frame(uint16_t *dst,const uint16_t *src,unsigned count)
{
    if(!count)return;
#if defined(__mc68040__) || defined(__mc68060__)
    if(!(((uintptr_t)dst|(uintptr_t)src|((uintptr_t)count*2))&15)) {
        unsigned blocks=count/8;
        __asm__ volatile("1: move16 (%[src])+,(%[dst])+\n\t"
            "subq.l #1,%[blocks]\n\tbne.s 1b"
            : [src] "+&a"(src),[dst] "+&a"(dst),[blocks] "+&d"(blocks)
            : : "cc","memory");
    } else
#endif
        memcpy(dst,src,(size_t)count*sizeof *src);
}

/* Gather native sky words from the screen-column offset table. */
static inline void amiga_raster_sky_row(uint16_t *dst,const uint8_t *source,
    const uint32_t *offsets,unsigned count)
{
    unsigned groups=count/4,index;
#define SKY_SAMPLE "move.l (%[offsets])+,%[index]\n\tmove.w (%[source],%[index].l),(%[dst])+\n\t"
    if(groups) {
        --groups;
        __asm__ volatile("1: " SKY_SAMPLE SKY_SAMPLE SKY_SAMPLE SKY_SAMPLE "dbra %[groups],1b"
            : [dst] "+&a"(dst),[offsets] "+&a"(offsets),[groups] "+&d"(groups),[index] "=&d"(index)
            : [source] "a"(source):"cc","memory");
    }
#undef SKY_SAMPLE
    for(unsigned tail=count&3;tail;--tail)*dst++=*(const uint16_t *)(source+*offsets++);
}

/* With a constant depth, all columns share the same vertical coordinate.
 * Gather the row in display order so stores use adjacent Fast RAM words. */
static inline void amiga_raster_flat_wall(uint16_t *dst, unsigned width, unsigned height, unsigned pitch,
    const AmigaFlatWallColumn *columns, const uint16_t *palette, uint32_t y, uint32_t dy, unsigned mask,bool decoded)
{
    unsigned previous=UINT_MAX;
    for (unsigned row = 0; row < height; row++) {
        unsigned sample = (y >> 16) & mask;
        unsigned offset=sample*2;
        if(sample==previous) {
            amiga_raster_copy_words(dst,dst-pitch,width);
        } else if(decoded && palette) {
            for(unsigned x=0;x<width;x++)dst[x]=palette[columns[x].strip[sample]];
        } else if(decoded) {
            for(unsigned x=0;x<width;x++)dst[x]=columns[x].palette[columns[x].strip[sample]];
        } else if (palette) {
            for (unsigned x = 0; x < width; x++) {
                uint16_t packed = *(const uint16_t *)(const void *)(columns[x].strip + offset);
                dst[x] = palette[(packed >> columns[x].shift) & 31];
            }
        } else {
            for (unsigned x = 0; x < width; x++) {
                uint16_t packed = *(const uint16_t *)(const void *)(columns[x].strip + offset);
                dst[x] = columns[x].palette[(packed >> columns[x].shift) & 31];
            }
        }
        dst += pitch;
        y += dy;
        previous=sample;
    }
}

static inline void amiga_raster_wall_decoded(uint16_t *dst,unsigned count,unsigned stride,
    const uint8_t *column,const uint16_t *palette,uint32_t y,uint32_t dy,unsigned mask)
{
    if(!count)return;
    if(stride==320 && count>=32 && dy<=8192) {
        amiga_raster_wall_magnified_320(dst,count,column,palette,y,dy,mask);
        return;
    }
    unsigned row,texel=0;
    --count;
    stride*=2;
    /* Magnified columns reuse the shade until the fraction carries into
     * the next source row. DBcc keeps the repeated store loop in registers. */
    if(dy<65536) {
        row=(y>>16)&mask;
        __asm__ volatile(
            "1: moveq #0,%[color]\n\t"
            "move.b (%[column],%[row].w),%[color]\n\t"
            "move.w (%[pal],%[color].w*2),%[color]\n\t"
            "2: move.w %[color],(%[dst])\n\t"
            "adda.l %[stride],%[dst]\n\t"
            "add.w %[dy],%[y]\n\t"
            "dbcs %[count],2b\n\t"
            "bcc.s 3f\n\t"
            "addq.w #1,%[row]\n\t"
            "and.w %[mask],%[row]\n\t"
            "dbra %[count],1b\n\t"
            "3:"
            : [dst] "+&a"(dst), [y] "+&d"(y), [count] "+&d"(count),
              [row] "+&d"(row), [color] "=&d"(texel)
            : [column] "a"(column), [pal] "a"(palette), [dy] "d"(dy),
              [stride] "a"(stride), [mask] "d"(mask)
            : "cc","memory");
        return;
    }
    __asm__ volatile(
        "1: move.l %[y],%[row]\n\t"
        "swap %[row]\n\t"
        "and.w %[mask],%[row]\n\t"
        "move.b (%[column],%[row].w),%[texel]\n\t"
        "move.w (%[pal],%[texel].w*2),(%[dst])\n\t"
        "adda.l %[stride],%[dst]\n\t"
        "add.l %[dy],%[y]\n\t"
        "dbra %[count],1b"
        : [dst] "+&a"(dst), [y] "+&d"(y), [count] "+&d"(count),
          [row] "=&d"(row), [texel] "+&d"(texel)
        : [column] "a"(column), [pal] "a"(palette), [dy] "d"(dy),
          [stride] "a"(stride), [mask] "d"(mask)
        : "cc","memory");
}

/* Adjacent wall columns that share their exact projected height, phase
 * and shade-row walk can be written as one longword. Texture color and
 * brightness are still independent for both columns. */
static inline void amiga_raster_wall_pair(uint16_t *dst,unsigned count,unsigned stride,
    const uint8_t *a,const uint16_t *pal_a,const uint8_t *b,const uint16_t *pal_b,
    uint32_t y,uint32_t dy,unsigned mask)
{
    if(!count)return;
    unsigned row,color,temp;
    --count;
    stride*=2;
    if(dy<65536 && a==b && pal_a==pal_b) {
        row=(y>>16)&mask;
        __asm__ volatile(
            "1: moveq #0,%[color]\n\t"
            "move.b (%[a],%[row].w),%[color]\n\t"
            "move.w (%[pa],%[color].w*2),%[color]\n\t"
            "move.w %[color],%[temp]\n\tswap %[color]\n\tmove.w %[temp],%[color]\n\t"
            "2: move.l %[color],(%[dst])\n\tadda.l %[stride],%[dst]\n\t"
            "add.w %[dy],%[y]\n\tdbcs %[count],2b\n\t"
            "bcc.s 3f\n\taddq.w #1,%[row]\n\tand.w %[mask],%[row]\n\t"
            "dbra %[count],1b\n\t3:"
            : [dst] "+&a"(dst),[count] "+&d"(count),[y] "+&d"(y),
              [row] "+&d"(row),[color] "=&d"(color),[temp] "=&d"(temp)
            : [a] "a"(a),[pa] "a"(pal_a),[stride] "a"(stride),[dy] "d"(dy),[mask] "d"(mask)
            : "cc","memory");
        return;
    }
    if(dy<65536) {
        row=(y>>16)&mask;
        __asm__ volatile(
            "1: moveq #0,%[color]\n\t"
            "move.b (%[a],%[row].w),%[color]\n\t"
            "move.w (%[pa],%[color].w*2),%[color]\n\t"
            "swap %[color]\n\t"
            "moveq #0,%[temp]\n\t"
            "move.b (%[b],%[row].w),%[temp]\n\t"
            "move.w (%[pb],%[temp].w*2),%[color]\n\t"
            "2: move.l %[color],(%[dst])\n\t"
            "adda.l %[stride],%[dst]\n\t"
            "add.w %[dy],%[y]\n\t"
            "dbcs %[count],2b\n\t"
            "bcc.s 3f\n\t"
            "addq.w #1,%[row]\n\t"
            "and.w %[mask],%[row]\n\t"
            "dbra %[count],1b\n\t"
            "3:"
            : [dst] "+&a"(dst),[count] "+&d"(count),[y] "+&d"(y),
              [row] "+&d"(row),[color] "=&d"(color),[temp] "=&d"(temp)
            : [a] "a"(a),[b] "a"(b),[pa] "a"(pal_a),[pb] "a"(pal_b),
              [stride] "a"(stride),[dy] "d"(dy),[mask] "d"(mask)
            : "cc","memory");
    } else {
        __asm__ volatile(
            "1: move.l %[y],%[row]\n\tswap %[row]\n\t"
            "and.w %[mask],%[row]\n\t"
            "moveq #0,%[color]\n\tmove.b (%[a],%[row].w),%[color]\n\t"
            "move.w (%[pa],%[color].w*2),%[color]\n\tswap %[color]\n\t"
            "moveq #0,%[temp]\n\tmove.b (%[b],%[row].w),%[temp]\n\t"
            "move.w (%[pb],%[temp].w*2),%[color]\n\t"
            "move.l %[color],(%[dst])\n\tadda.l %[stride],%[dst]\n\t"
            "add.l %[dy],%[y]\n\tdbra %[count],1b"
            : [dst] "+&a"(dst),[count] "+&d"(count),[y] "+&d"(y),
              [row] "=&d"(row),[color] "=&d"(color),[temp] "=&d"(temp)
            : [a] "a"(a),[b] "a"(b),[pa] "a"(pal_a),[pb] "a"(pal_b),
              [stride] "a"(stride),[dy] "d"(dy),[mask] "d"(mask)
            : "cc","memory");
    }
}

/* Pre-shaded 64x64 tiles on a padded 128-word pitch replace sparse texture and palette
 * reads with one native word fetch. Axis-aligned spans need one UV walk. */
static inline void amiga_raster_floor_shaded(uint16_t *dst,unsigned count,
    const AmigaFloorShade *shade,uint32_t u,uint32_t v,int32_t du,int32_t dv)
{
    if(!count)return;
    const uint16_t *tile=shade->pixels;
    if(shade->solid) {
        uint32_t color=tile[0];
        if(count&1){*dst++=color;--count;}
        if(count) {
            unsigned pairs=count/2;
            color|=color<<16;
            if(pairs>=8) {
                unsigned groups=pairs/8-1;
                __asm__ volatile("1: move.l %[color],(%[dst])+\n\t"
                    "move.l %[color],(%[dst])+\n\tmove.l %[color],(%[dst])+\n\t"
                    "move.l %[color],(%[dst])+\n\tmove.l %[color],(%[dst])+\n\t"
                    "move.l %[color],(%[dst])+\n\tmove.l %[color],(%[dst])+\n\t"
                    "move.l %[color],(%[dst])+\n\tdbra %[groups],1b"
                    : [dst] "+&a"(dst),[groups] "+&d"(groups):[color] "d"(color):"cc","memory");
                pairs&=7;
            }
            if(pairs) {
                --pairs;
                __asm__ volatile("1: move.l %[color],(%[dst])+\n\tdbra %[pairs],1b"
                    : [dst] "+&a"(dst), [pairs] "+&d"(pairs) : [color] "d"(color) : "cc","memory");
            }
        }
        return;
    }
    --count;
    if(!dv) {
        /* End-around carry maintains the integer texel index in the low word
         * and the full 16-bit fractional phase above it. */
        tile+=((v>>16)&63)*128;
        uint32_t phase=(u<<16)|((u>>16)&63);
        uint32_t step=((uint32_t)du<<16)|(((uint32_t)du>>16)&63);
        uint32_t zero=0;
        unsigned pixels=count+1,groups=pixels/4;
#define FLOOR_AXIS_SAMPLE "and.w #63,%[phase]\n\t" \
            "move.w (%[tile],%[phase].w*2),(%[dst])+\n\t" \
            "add.l %[step],%[phase]\n\taddx.l %[zero],%[phase]\n\t"
        if(groups) {
            --groups;
            __asm__ volatile("1: " FLOOR_AXIS_SAMPLE FLOOR_AXIS_SAMPLE FLOOR_AXIS_SAMPLE FLOOR_AXIS_SAMPLE
                "dbra %[groups],1b" : [dst] "+&a"(dst),[phase] "+&d"(phase),[groups] "+&d"(groups)
                : [tile] "a"(tile),[step] "d"(step),[zero] "d"(zero):"cc","memory");
        }
        if(pixels&3) {
            unsigned tail=(pixels&3)-1;
            __asm__ volatile("1: " FLOOR_AXIS_SAMPLE "dbra %[tail],1b"
                : [dst] "+&a"(dst),[phase] "+&d"(phase),[tail] "+&d"(tail)
                : [tile] "a"(tile),[step] "d"(step),[zero] "d"(zero):"cc","memory");
        }
#undef FLOOR_AXIS_SAMPLE
        return;
    }
    if(!du) {
        tile+=(u>>16)&63;
        uint32_t phase=v<<7,step=(uint32_t)dv<<7,index;
        __asm__ volatile(
            "1: move.l %[phase],%[index]\n\tswap %[index]\n\t"
            "and.w #0x1f80,%[index]\n\t"
            "move.w (%[tile],%[index].w*2),(%[dst])+\n\t"
            "add.l %[step],%[phase]\n\tdbra %[count],1b"
            : [dst] "+&a"(dst),[phase] "+&d"(phase),[count] "+&d"(count),[index] "=&d"(index)
            : [tile] "a"(tile),[step] "d"(step):"cc","memory");
        return;
    }
    /* Carry from V's previous fractional addition is reflected in both
     * the next sample and the following step. The extra row at the end
     * repeats row zero, so a carry can read one full row ahead without
     * duplicating every texel in the data cache. */
    uint32_t uv=(v<<16)|(((v>>16)&63)<<7)|((u>>16)&63);
    uint32_t uv_step=((uint32_t)dv<<16)|((((uint32_t)dv>>16)&63)<<7)|(((uint32_t)du>>16)&63);
    uint32_t carry_step=uv_step+128;
    unsigned pixels=count+1,groups=pixels/2;
#define FLOOR_NORMAL_SAMPLE \
        "and.w #0x1fbf,%[uv]\n\t" \
        "move.w (%[tile],%[uv].w*2),(%[dst])+\n\t" \
        "add.w %[du],%[u]\n\taddx.l %[step],%[uv]\n\t"
#define FLOOR_CARRY_SAMPLE \
        "and.w #0x1fbf,%[uv]\n\t" \
        "move.w 256(%[tile],%[uv].w*2),(%[dst])+\n\t" \
        "add.w %[du],%[u]\n\taddx.l %[carry],%[uv]\n\t"
    if(groups) {
        --groups;
        __asm__ volatile(
            "1: " FLOOR_NORMAL_SAMPLE
            "bcs.s 3f\n\t"
            "2: " FLOOR_NORMAL_SAMPLE
            "dbcs %[groups],1b\n\tdbcc %[groups],4f\n\tbra.s 5f\n\t"
            "4: " FLOOR_CARRY_SAMPLE
            "bcc.s 2b\n\t"
            "3: " FLOOR_CARRY_SAMPLE
            "dbcs %[groups],1b\n\tdbcc %[groups],4b\n\t"
            "5: scs %[groups]"
            : [dst] "+&a"(dst),[u] "+&d"(u),[uv] "+&d"(uv),[groups] "+&d"(groups)
            : [tile] "a"(tile),[du] "d"(du),[step] "d"(uv_step),[carry] "d"(carry_step)
            : "cc","memory");
    }
    if(pixels&1)*dst=tile[(uv&0x1fbfu)+((groups&255)?128:0)];
#undef FLOOR_NORMAL_SAMPLE
#undef FLOOR_CARRY_SAMPLE
}

static inline void amiga_raster_floor_shaded_gouraud(uint16_t *dst,unsigned count,
    const AmigaFloorShade *shades,uint32_t u,uint32_t v,int32_t du,int32_t dv,int32_t level,int32_t step)
{
    unsigned gradient=step<0?-(uint32_t)step:(uint32_t)step;
    if(!gradient) {
        amiga_raster_floor_shaded(dst,count,&shades[(unsigned)level>>16],u,v,du,dv);
        return;
    }
    if(gradient<8192) {
        if(!count)return;
        const AmigaFloorShade *shade=&shades[(unsigned)level>>16];
        unsigned fraction=(step<0?~(uint32_t)level:(uint32_t)level)&65535;
        unsigned distance=65536-fraction;
        if((count-1)*gradient<distance) {
            amiga_raster_floor_shaded(dst,count,shade,u,v,du,dv);
            return;
        }
        int direction=step<0?-1:1;
        unsigned run=(distance+gradient-1)/gradient;
        unsigned phase=fraction+run*gradient-65536u;
        unsigned base=65536u/gradient,remainder=65536u-base*gradient;
        /* The next lighting boundary is base or base+1 samples away.
         * Carry the exact fractional remainder between runs, including
         * descending light levels, without a division for every run. */
        while(count) {
            if(run>count)run=count;
            amiga_raster_floor_shaded(dst,run,shade,u,v,du,dv);
            count-=run;
            if(!count)break;
            dst+=run;u+=(uint32_t)du*run;v+=(uint32_t)dv*run;
            shade+=direction;
            run=base;
            if(phase<remainder){++run;phase+=gradient;}
            phase-=remainder;
        }
        return;
    }
    if(count && gradient<65536) {
        const AmigaFloorShade *shade=&shades[(unsigned)level>>16];
        const uint16_t *tile=shade->pixels;
        intptr_t shade_stride=step<0?-(intptr_t)sizeof(*shades):(intptr_t)sizeof(*shades);
        uint32_t fraction=step<0?~(uint32_t)level:(uint32_t)level;
        uint32_t uv=(v<<16)|(((v>>16)&63)<<7)|((u>>16)&63);
        uint32_t uv_step=((uint32_t)dv<<16)|((((uint32_t)dv>>16)&63)<<7)|(((uint32_t)du>>16)&63);
        uint32_t carry_step=uv_step+128;
        --count;
        /* The lighting fraction advances independently of the UV fraction.
         * Load the neighboring full-resolution shade only on carry. */
        __asm__ volatile(
            "1: and.w #0x1fbf,%[uv]\n\t"
            "move.w (%[tile],%[uv].w*2),(%[dst])+\n\t"
            "add.w %[gradient],%[fraction]\n\tbcc.s 4f\n\t"
            "adda.l %[stride],%[shade]\n\tmove.l (%[shade]),%[tile]\n\t"
            "4: add.w %[du],%[u]\n\taddx.l %[step],%[uv]\n\t"
            "dbcs %[count],1b\n\tdbcc %[count],2f\n\tbra.s 3f\n\t"
            "2: and.w #0x1fbf,%[uv]\n\t"
            "move.w 256(%[tile],%[uv].w*2),(%[dst])+\n\t"
            "add.w %[gradient],%[fraction]\n\tbcc.s 5f\n\t"
            "adda.l %[stride],%[shade]\n\tmove.l (%[shade]),%[tile]\n\t"
            "5: add.w %[du],%[u]\n\taddx.l %[carry],%[uv]\n\t"
            "dbcs %[count],1b\n\tdbcc %[count],2b\n\t3:"
            : [dst] "+&a"(dst),[tile] "+&a"(tile),[shade] "+&a"(shade),[u] "+&d"(u),
              [uv] "+&d"(uv),[fraction] "+&d"(fraction),[count] "+&d"(count)
            : [du] "d"(du),[step] "d"(uv_step),[carry] "d"(carry_step),
              [gradient] "d"(gradient),[stride] "a"(shade_stride)
            : "cc","memory");
        return;
    }
    v<<=7;
    uint32_t v_step=(uint32_t)dv<<7;
    while(count--) {
        unsigned index=((u>>16)&63)|((v>>16)&0x1f80);
        *dst++=shades[(unsigned)level>>16].pixels[index];
        u+=(uint32_t)du;v+=v_step;level+=step;
    }
}

/* A column samples one of the three five-bit packed texels in each word.
 * Keep the vertical coordinate, stride and palette in registers throughout. */
static inline void amiga_raster_wall(uint16_t *dst, unsigned count, unsigned stride,
    const uint8_t *strip, const uint16_t *palette, uint32_t y, uint32_t dy,
    unsigned mask, unsigned shift)
{
    if (!count) return;
    unsigned row;
    --count;
    stride *= 2;
    __asm__ volatile(
        "1: move.l %[y],%[row]\n\t"
        "swap %[row]\n\t"
        "and.w %[mask],%[row]\n\t"
        "move.w (%[strip],%[row].w*2),%[row]\n\t"
        "lsr.w %[shift],%[row]\n\t"
        "and.w #31,%[row]\n\t"
        "move.w (%[pal],%[row].w*2),(%[dst])\n\t"
        "adda.l %[stride],%[dst]\n\t"
        "add.l %[dy],%[y]\n\t"
        "dbra %[count],1b"
        : [dst] "+&a"(dst), [y] "+&d"(y), [count] "+&d"(count), [row] "=&d"(row)
        : [strip] "a"(strip), [pal] "a"(palette), [dy] "d"(dy),
          [stride] "a"(stride), [mask] "d"(mask), [shift] "d"(shift)
        : "cc", "memory");
}

/* AB3DI floor tiles store each texel four bytes apart. Shift the wrapped
 * UV accumulators once so SWAP exposes the corresponding texture offsets.
 * The palette is already in native big-endian color-word order. */
static inline void amiga_raster_floor(uint16_t *dst, unsigned count,
    const uint8_t *texture, const uint16_t *palette,
    uint32_t u, uint32_t v, int32_t du, int32_t dv)
{
    if (!count) return;
    u <<= 2;
    v <<= 10;
    uint32_t u_step = (uint32_t)du << 2;
    uint32_t v_step = (uint32_t)dv << 10;
    uint32_t index, texel;
    --count;
    __asm__ volatile(
        "1: move.l %[u],%[index]\n\t"
        "swap %[index]\n\t"
        "and.l #0xfc,%[index]\n\t"
        "move.l %[v],%[texel]\n\t"
        "swap %[texel]\n\t"
        "and.w #0xfc00,%[texel]\n\t"
        "or.w %[texel],%[index]\n\t"
        "moveq #0,%[texel]\n\t"
        "move.b (%[tex],%[index].l),%[texel]\n\t"
        "move.w (%[pal],%[texel].w*2),(%[dst])+\n\t"
        "add.l %[du],%[u]\n\t"
        "add.l %[dv],%[v]\n\t"
        "dbra %[count],1b"
        : [dst] "+&a"(dst), [u] "+&d"(u), [v] "+&d"(v),
          [count] "+&d"(count), [index] "=&d"(index), [texel] "=&d"(texel)
        : [tex] "a"(texture), [pal] "a"(palette), [du] "d"(u_step), [dv] "d"(v_step)
        : "cc", "memory");
}

static inline void amiga_raster_floor_gouraud(uint16_t *dst, unsigned count,
    const uint8_t *texture, const uint16_t (*palette)[256],
    uint32_t u, uint32_t v, int32_t du, int32_t dv, int32_t level, int32_t step)
{
    u <<= 2;
    v <<= 10;
    uint32_t u_step = (uint32_t)du << 2, v_step = (uint32_t)dv << 10;
    for (unsigned i = 0; i < count; i++) {
        unsigned offset = ((u >> 16) & 0xfc) | ((v >> 16) & 0xfc00);
        *dst++ = palette[(unsigned)level >> 16][texture[offset]];
        u += u_step;
        v += v_step;
        level += step;
    }
}
#endif
