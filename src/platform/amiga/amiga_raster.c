#include "amiga_raster.h"
#include "amiga_platform.h"
#include "renderer.h"
#include "renderer_alloc.h"
#include "sprite_format.h"
#include <stdio.h>
#include <exec/execbase.h>
#include <proto/exec.h>

enum { FLOOR_TEXTURES=3, FLOOR_SHADES=15, FLOOR_SHADE_STRIDE=FLOOR_SHADES+2 };
static AmigaWallTexture wall_textures[MAX_WALL_TILES];
typedef struct {
    const uint8_t *texture,*palette;
    unsigned variants;
    AmigaFloorShade *shades;
} FloorTexture;
static FloorTexture floor_textures[FLOOR_TEXTURES];

enum { WALL_CACHE_SLOTS=4096, WALL_CACHE_HEIGHT=256 };
typedef struct {
    const uint8_t *column;
    const uint16_t *palette;
    uint32_t y,dy;
    uint16_t count,mask;
    bool ready;
} WallSpanKey;
static WallSpanKey wall_span_keys[WALL_CACHE_SLOTS];
static uint16_t *wall_span_colors;
static unsigned wall_cache_hits,wall_cache_misses,wall_pair_pixels;

/* Vertical sampling depends only on projected height, phase and row mask.
 * It can be shared by unrelated texture strips and palette shades. */
enum { MAP_SLOTS=4096, SHADE_SLOTS=4096,
       MAP_CODE_WORDS=3*WALL_CACHE_HEIGHT+2*(WALL_CACHE_HEIGHT/50)+1 };
typedef struct {
    uint32_t y,dy;
    uint16_t count,mask;
    bool ready,compiled;
    unsigned uses;
} WallRowMap;
typedef struct {
    const uint8_t *column;
    const uint16_t *palette;
    unsigned mask;
} WallShadeKey;
static unsigned map_slots=2048,shade_slots=2048;
static bool map_size_chosen;
static WallRowMap row_maps[MAP_SLOTS];
typedef struct {
    uint32_t y,dy;
    uint16_t count,mask;
} WallRowPending;
static WallRowPending row_pending[MAP_SLOTS/2];
static WallShadeKey shade_keys[SHADE_SLOTS];
static uint8_t row_victim[MAP_SLOTS/2],shade_victim[SHADE_SLOTS/2];
static uint8_t *row_offsets;
static uint16_t *shade_colors;
static unsigned mapped_pixels,mapped_pair_pixels,compiled_pixels,compiled_maps,magnified_pixels;
static unsigned rect_pixels,rect_batches,rect_changes;
static uint16_t *wall_code;
static WallRowMap *last_row_map;
static const uint8_t *last_row_offsets;
static WallRowMap *last_compiled_map;
static const uint16_t *last_compiled_code;
static WallShadeKey *last_shade_key;
static const uint16_t *last_shade_colors;

static const uint8_t *wall_row_map(unsigned count,uint32_t y,uint32_t dy,unsigned mask)
{
    uint32_t wrap=((mask+1)<<16)-1;
    y&=wrap;
    dy&=wrap;
    if(last_row_map && last_row_map->ready && last_row_map->count==count &&
       last_row_map->mask==mask && last_row_map->y==y && last_row_map->dy==dy) {
        ++last_row_map->uses;
        return last_row_offsets;
    }
    unsigned hash=(y>>5)^(dy>>2)^(count*29u)^mask;
    unsigned bucket=(hash^(hash>>11)^(hash>>22))&(map_slots/2-1);
    unsigned slot=bucket*2;
    WallRowMap *key=&row_maps[slot];
    if(key->count!=count || key->y!=y || key->dy!=dy || key->mask!=mask) {
        ++slot;++key;
        if(key->count!=count || key->y!=y || key->dy!=dy || key->mask!=mask) {
            slot=bucket*2+row_victim[bucket];
            if(row_maps[slot].compiled && !row_maps[slot^1].compiled)slot^=1;
            key=&row_maps[slot];
            bool compiled=key->compiled;
            /* A novel clipped span may be used only once. Preserve compiled
             * sampling code until the competing key has been seen twice. */
            if(compiled) {
                WallRowPending *pending=&row_pending[bucket];
                if(pending->count!=count || pending->mask!=mask || pending->y!=y || pending->dy!=dy) {
                    *pending=(WallRowPending){y,dy,count,mask};
                    return NULL;
                }
                pending->count=0;
            }
            row_victim[bucket]=(slot&1)^1;
            *key=(WallRowMap){.y=y,.dy=dy,.count=count,.mask=mask};
            if(!compiled)return NULL;
        }
    }
    row_victim[bucket]=(slot&1)^1;
    uint8_t *offsets=row_offsets+slot*WALL_CACHE_HEIGHT;
    if(!key->ready) {
        for(unsigned i=0;i<count;++i,y+=dy)offsets[i]=(y>>16)&mask;
        key->ready=true;
    }
    ++key->uses;
    last_row_map=key;
    last_row_offsets=offsets;
    return offsets;
}

/* On the 68060 a single memory-to-memory MOVE.W can sample an already
 * shaded texture column and store the result at a constant screen offset.
 * Compile only repeatedly used vertical row maps, and synchronize the
 * instruction/data caches with Exec before executing the generated code. */
static const uint16_t *wall_sample_code(const uint8_t *offsets,unsigned count,unsigned stride)
{
    if(!wall_code || !offsets || stride!=320 || count<48)return NULL;
    unsigned slot=(offsets-row_offsets)/WALL_CACHE_HEIGHT;
    WallRowMap *map=&row_maps[slot];
    if(map->uses<3)return NULL;
    uint16_t *code=wall_code+slot*MAP_CODE_WORDS;
    if(!map->compiled) {
        uint16_t *out=code;
        unsigned displacement=0;
        for(unsigned i=0;i<count;++i) {
            if(displacement==32000) {
                *out++=0x43e9; /* lea 32000(a1),a1 */
                *out++=32000;
                displacement=0;
            }
            *out++=0x3368; /* move.w sample(a0),displacement(a1) */
            *out++=offsets[i]*2;
            *out++=displacement;
            displacement+=640;
        }
        *out++=0x4e75; /* rts */
        CacheClearE(code,(out-code)*sizeof *code,CACRF_ClearI|CACRF_ClearD);
        map->compiled=true;
        ++compiled_maps;
    }
    return code;
}

static inline void draw_wall_code(uint16_t *dst,const uint16_t *shade,const uint16_t *code)
{
    register const uint16_t *source __asm__("a0")=shade;
    register uint16_t *target __asm__("a1")=dst;
    __asm__ volatile("jsr (%[code])" : "+&a"(target),"+&a"(source) : [code] "a"(code) : "cc","memory");
}

static const uint16_t *wall_shaded_column(const uint8_t *column,const uint16_t *palette,unsigned mask)
{
    if(last_shade_key && last_shade_key->column==column && last_shade_key->palette==palette &&
       last_shade_key->mask==mask)return last_shade_colors;
    unsigned hash=((uintptr_t)column>>3)^((uintptr_t)palette>>6)^mask;
    unsigned bucket=(hash^(hash>>11)^(hash>>22))&(shade_slots/2-1);
    unsigned slot=bucket*2;
    WallShadeKey *key=&shade_keys[slot];
    if(key->column!=column || key->palette!=palette || key->mask!=mask) {++slot;++key;}
    bool missing=key->column!=column || key->palette!=palette || key->mask!=mask;
    if(missing) {slot=bucket*2+shade_victim[bucket];key=&shade_keys[slot];}
    shade_victim[bucket]=(slot&1)^1;
    uint16_t *colors=shade_colors+slot*WALL_CACHE_HEIGHT;
    if(missing) {
        *key=(WallShadeKey){column,palette,mask};
        const uint8_t *source=column;
        uint16_t *out=colors;
        unsigned count=mask,index=0;
        __asm__ volatile(
            "1: move.b (%[source])+,%[index]\n\t"
            "move.w (%[palette],%[index].w*2),(%[out])+\n\t"
            "dbra %[count],1b"
            : [source] "+&a"(source),[out] "+&a"(out),[index] "+&d"(index),[count] "+&d"(count)
            : [palette] "a"(palette) : "cc","memory");
    }
    last_shade_key=key;last_shade_colors=colors;
    return colors;
}

/* Both lookups must succeed before starting a pair. If the second key
 * evicts the first, the caller uses the ordinary sampler. */
bool amiga_raster_wall_mapped_pair(uint16_t *dst,unsigned count,unsigned stride,
    const uint8_t *a,const uint16_t *pal_a,uint32_t ya,uint32_t dya,unsigned mask_a,
    const uint8_t *b,const uint16_t *pal_b,uint32_t yb,uint32_t dyb,unsigned mask_b)
{
    if(!row_offsets || !shade_colors || count<32 || count>WALL_CACHE_HEIGHT ||
       mask_a>255 || mask_b>255 || (mask_a&(mask_a+1)) || (mask_b&(mask_b+1)))return false;
    const uint8_t *map_a=wall_row_map(count,ya,dya,mask_a);
    const uint8_t *map_b=wall_row_map(count,yb,dyb,mask_b);
    if(!map_a || !map_b)return false;
    if(map_a==map_b && (mask_a!=mask_b || ((ya^yb)| (dya^dyb))&(((mask_a+1)<<16)-1)))return false;
    const uint16_t *code_a=wall_sample_code(map_a,count,stride);
    const uint16_t *code_b=wall_sample_code(map_b,count,stride);
    if(map_a==map_b && (!code_a || !code_b))return false;
    const uint16_t *shade_a=wall_shaded_column(a,pal_a,mask_a);
    const uint16_t *shade_b=wall_shaded_column(b,pal_b,mask_b);
    if(shade_a==shade_b && (a!=b || pal_a!=pal_b || mask_a!=mask_b))return false;
    if(code_a && code_b) {
        draw_wall_code(dst,shade_a,code_a);
        draw_wall_code(dst+1,shade_b,code_b);
        compiled_pixels+=count*2;
        return true;
    }
    mapped_pair_pixels+=count*2;
    unsigned index=0,color;
    if(stride==320 && count>=4) {
        unsigned groups=count/4-1;
#define MAP_PAIR_SAMPLE(offset) \
        "move.b (%[ma])+,%[index]\n\t" \
        "move.w (%[sa],%[index].w*2),%[color]\n\t" \
        "swap %[color]\n\t" \
        "move.b (%[mb])+,%[index]\n\t" \
        "move.w (%[sb],%[index].w*2),%[color]\n\t" \
        "move.l %[color]," offset "(%[dst])\n\t"
        __asm__ volatile(
            "1: " MAP_PAIR_SAMPLE("")
            MAP_PAIR_SAMPLE("640")
            MAP_PAIR_SAMPLE("1280")
            MAP_PAIR_SAMPLE("1920")
            "lea 2560(%[dst]),%[dst]\n\t"
            "dbra %[groups],1b"
            : [dst] "+&a"(dst),[ma] "+&a"(map_a),[mb] "+&a"(map_b),[index] "+&d"(index),
              [color] "=&d"(color),[groups] "+&d"(groups)
            : [sa] "a"(shade_a),[sb] "a"(shade_b) : "cc","memory");
#undef MAP_PAIR_SAMPLE
        count&=3;
        if(!count)return true;
    }
    --count;
    stride*=2;
    __asm__ volatile(
        "1: move.b (%[ma])+,%[index]\n\t"
        "move.w (%[sa],%[index].w*2),%[color]\n\t"
        "swap %[color]\n\t"
        "move.b (%[mb])+,%[index]\n\t"
        "move.w (%[sb],%[index].w*2),%[color]\n\t"
        "move.l %[color],(%[dst])\n\t"
        "adda.l %[stride],%[dst]\n\t"
        "dbra %[count],1b"
        : [dst] "+&a"(dst),[ma] "+&a"(map_a),[mb] "+&a"(map_b),[index] "+&d"(index),
          [color] "=&d"(color),[count] "+&d"(count)
        : [sa] "a"(shade_a),[sb] "a"(shade_b),[stride] "a"(stride) : "cc","memory");
    return true;
}

/* Both pointers have the same alignment within a 16-byte cache line.
 * Advance to the aligned body, then transfer complete native pixel blocks. */
static inline void wall_rect_copy_row(uint16_t *dst,const uint16_t *src,unsigned width)
{
#if defined(__mc68040__) || defined(__mc68060__)
    if(((uintptr_t)dst^(uintptr_t)src)&15) {
        amiga_raster_copy_words(dst,src,width);
        return;
    }
    unsigned head=((16u-(uintptr_t)dst)&15u)/2u;
    if(head>width)head=width;
    if(head) {
        amiga_raster_copy_words(dst,src,head);
        dst+=head;src+=head;width-=head;
    }
    unsigned blocks=width/8;
    if(blocks) {
        --blocks;
        __asm__ volatile("1: move16 (%[src])+,(%[dst])+\n\tdbra %[blocks],1b"
            : [src] "+&a"(src),[dst] "+&a"(dst),[blocks] "+&d"(blocks) : : "cc","memory");
    }
    amiga_raster_copy_words(dst,src,width&7);
#else
    amiga_raster_copy_words(dst,src,width);
#endif
}

/* A magnified rectangular wall has at most 64 changes of source
 * row in a 256-pixel column. Schedule those changes by screen row and copy
 * the live colors from Fast RAM in display order. This replaces strided
 * word writes with contiguous longword writes even at varying depth. */
static void amiga_raster_wall_rect_chunk(uint16_t *dst,unsigned stride,unsigned width,unsigned height,
    const AmigaWallRectColumn *columns,unsigned mask,unsigned start,bool cap_top,bool cap_bottom)
{
    /* Each column can contribute at most one event to any row. Store
     * those events contiguously in display order for the scanline pass. */
    static uint32_t events[256][320];
    uint32_t *ends[256];
    uint16_t color_storage[320+8] __attribute__((aligned(16)));
    uint16_t *colors=color_storage+((uintptr_t)dst&15u)/2u;
    unsigned event_count=0;
    for(unsigned row=0;row<height;++row)ends[row]=events[row];
    uint32_t prior_dy=UINT32_MAX;
    unsigned base=0,remainder=0;
    for(unsigned x=0;x<width;++x) {
        const AmigaWallRectColumn *c=&columns[x];
        uint32_t y=c->y+start*c->dy;
        unsigned row=(y>>16)&mask;
        uint16_t previous=c->palette[c->column[row]];
        colors[x]=previous;
        if(!c->dy)continue;
        if(c->dy!=prior_dy) {
            prior_dy=c->dy;
            base=65536u/c->dy;
            remainder=65536u-base*c->dy;
        }
        unsigned fraction=y&65535;
        unsigned next=(65536u-fraction+c->dy-1)/c->dy;
        unsigned phase=fraction+next*c->dy-65536u;
        while(next<height) {
            row=(row+1)&mask;
            uint16_t color=c->palette[c->column[row]];
            if(color!=previous) {
                *ends[next]++=(x<<16)|color;
                ++event_count;
                previous=color;
            }
            unsigned run=base;
            if(phase<remainder){++run;phase+=c->dy;}
            phase-=remainder;
            next+=run;
        }
    }
    rect_changes+=event_count;
    if(cap_top)wall_rect_copy_row(dst-stride,colors,width);
    for(unsigned row=0;row<height;++row) {
        const uint32_t *source=events[row];
        unsigned count=ends[row]-source;
        if(count) {
            --count;
            unsigned x;
            __asm__ volatile("1: move.w (%[source])+,%[x]\n\t"
                "move.w (%[source])+,(%[colors],%[x].w*2)\n\t"
                "dbra %[count],1b"
                : [source] "+&a"(source),[count] "+&d"(count),[x] "=&d"(x)
                : [colors] "a"(colors):"cc","memory");
        }
        wall_rect_copy_row(dst,colors,width);
        dst+=stride;
    }
    if(cap_bottom)wall_rect_copy_row(dst,colors,width);
}

void amiga_raster_wall_rect(uint16_t *dst,unsigned stride,unsigned width,unsigned height,
    const AmigaWallRectColumn *columns,unsigned mask,bool cap_top,bool cap_bottom)
{
    /* Keep the existing bounded event storage at every display resolution.
     * Start each vertical chunk at exactly the same texture phase as a
     * single column draw. */
    rect_pixels+=width*height;
    ++rect_batches;
    for(unsigned start=0;start<height;) {
        unsigned count=height-start;
        if(count>256)count=256;
        amiga_raster_wall_rect_chunk(dst+start*stride,stride,width,count,columns,mask,start,
            cap_top && !start,cap_bottom && start+count==height);
        start+=count;
    }
}

/* Close walls can repeat a single source texel over many screen rows.
 * Advance by exact carry boundaries and write eight repeated words at a
 * time, avoiding the per-pixel fractional addition in the general loop. */
void amiga_raster_wall_magnified_320(uint16_t *dst,unsigned count,const uint8_t *column,
    const uint16_t *palette,uint32_t y,uint32_t dy,unsigned mask)
{
    magnified_pixels+=count;
    unsigned row=(y>>16)&mask,run=count,base=0,remainder=0,phase=0;
    if(dy) {
        base=65536u/dy;
        remainder=65536u-base*dy;
        unsigned fraction=y&65535;
        run=(65536u-fraction+dy-1)/dy;
        phase=fraction+run*dy-65536u;
    }
    while(count) {
        if(run>count)run=count;
        unsigned color=palette[column[row]],groups=run/8,tail=run&7;
        if(groups) {
            --groups;
            __asm__ volatile(
                "1: move.w %[color],(%[dst])\n\t"
                "move.w %[color],640(%[dst])\n\t"
                "move.w %[color],1280(%[dst])\n\t"
                "move.w %[color],1920(%[dst])\n\t"
                "move.w %[color],2560(%[dst])\n\t"
                "move.w %[color],3200(%[dst])\n\t"
                "move.w %[color],3840(%[dst])\n\t"
                "move.w %[color],4480(%[dst])\n\t"
                "lea 5120(%[dst]),%[dst]\n\tdbra %[groups],1b"
                : [dst] "+&a"(dst),[groups] "+&d"(groups) : [color] "d"(color) : "cc","memory");
        }
        if(tail) {
            --tail;
            __asm__ volatile("1: move.w %[color],(%[dst])\n\tlea 640(%[dst]),%[dst]\n\tdbra %[tail],1b"
                : [dst] "+&a"(dst),[tail] "+&d"(tail) : [color] "d"(color) : "cc","memory");
        }
        count-=run;
        row=(row+1)&mask;
        run=base;
        if(phase<remainder){++run;phase+=dy;}
        phase-=remainder;
    }
}

void amiga_raster_wall_mapped(uint16_t *dst,unsigned count,unsigned stride,
    const uint8_t *column,const uint16_t *palette,uint32_t y,uint32_t dy,unsigned mask)
{
    /* Magnified columns already reuse their decoded color. Row-map
     * preparation for these spans is only useful to the generated sampler. */
    if(dy<65536 && (!wall_code || stride!=320)) {
        amiga_raster_wall_decoded(dst,count,stride,column,palette,y,dy,mask);
        return;
    }
    if(stride==320 && last_compiled_map && count==last_compiled_map->count &&
       mask==last_compiled_map->mask && last_compiled_map->compiled) {
        unsigned wrap=((mask+1)<<16)-1;
        if((y&wrap)==last_compiled_map->y && (dy&wrap)==last_compiled_map->dy) {
            draw_wall_code(dst,wall_shaded_column(column,palette,mask),last_compiled_code);
            compiled_pixels+=count;
            return;
        }
    }
    /* Magnified spans already reuse the color for consecutive pixels. */
    if(row_offsets && shade_colors && count>=32 && count<=WALL_CACHE_HEIGHT &&
       (dy>=65536 || count>=48) && mask<=255 && !(mask&(mask+1))) {
        const uint8_t *map=wall_row_map(count,y,dy,mask);
        if(map) {
            const uint16_t *code=wall_sample_code(map,count,stride);
            if(code) {
                last_compiled_map=&row_maps[(map-row_offsets)/WALL_CACHE_HEIGHT];
                last_compiled_code=code;
                draw_wall_code(dst,wall_shaded_column(column,palette,mask),code);
                compiled_pixels+=count;
                return;
            }
            if(dy<65536) {
                amiga_raster_wall_decoded(dst,count,stride,column,palette,y,dy,mask);
                return;
            }
            const uint16_t *shade=wall_shaded_column(column,palette,mask);
            unsigned index=0;
            mapped_pixels+=count;
            if((stride==320 || stride==640) && count>=8) {
                unsigned groups=count/8-1;
#define MAP_WALL_SAMPLE(offset) \
                "move.b (%[map])+,%[index]\n\t" \
                "move.w (%[shade],%[index].w*2)," offset "(%[dst])\n\t"
#define MAP_WALL_GROUP(a,b,c,d,e,f,g,step) \
                __asm__ volatile("1: " MAP_WALL_SAMPLE("") MAP_WALL_SAMPLE(a) MAP_WALL_SAMPLE(b) \
                    MAP_WALL_SAMPLE(c) MAP_WALL_SAMPLE(d) MAP_WALL_SAMPLE(e) MAP_WALL_SAMPLE(f) MAP_WALL_SAMPLE(g) \
                    "lea " step "(%[dst]),%[dst]\n\tdbra %[groups],1b" \
                    : [dst] "+&a"(dst),[map] "+&a"(map),[index] "+&d"(index),[groups] "+&d"(groups) \
                    : [shade] "a"(shade):"cc","memory")
                if(stride==320)MAP_WALL_GROUP("640","1280","1920","2560","3200","3840","4480","5120");
                else MAP_WALL_GROUP("1280","2560","3840","5120","6400","7680","8960","10240");
#undef MAP_WALL_GROUP
#undef MAP_WALL_SAMPLE
                count&=7;
                if(!count)return;
            }
            --count;
            stride*=2;
            __asm__ volatile(
                "1: move.b (%[map])+,%[index]\n\t"
                "move.w (%[shade],%[index].w*2),(%[dst])\n\t"
                "adda.l %[stride],%[dst]\n\t"
                "dbra %[count],1b"
                : [dst] "+&a"(dst),[map] "+&a"(map),[index] "+&d"(index),[count] "+&d"(count)
                : [shade] "a"(shade),[stride] "a"(stride) : "cc","memory");
            return;
        }
    }
    amiga_raster_wall_decoded(dst,count,stride,column,palette,y,dy,mask);
}

/* Decode each distinct horizontal source column once. A magnified
 * sprite reuses an opaque screen-row span for every repeated source row;
 * index-zero holes keep their existing destination pixels. */
typedef struct {
    const uint8_t *source;
    unsigned limit,shift;
    uint16_t x,width;
} AmigaSpriteGroup;
typedef struct {
    uint16_t x,count;
} AmigaSpriteSpan;
static unsigned sprite_row_calls,sprite_row_pixels,sprite_column_calls,sprite_column_pixels;

/* A reversed billboard-only painter pass claims each opaque destination
 * pixel once. Coverage is local to the current room/section object pass,
 * so terrain and objects in subsequent passes retain their authored order. */
enum { SPRITE_BATCH_WIDTH=320, SPRITE_BATCH_HEIGHT=256, SPRITE_BATCH_WORDS=10 };
static uint16_t *sprite_batch_surface;
static unsigned sprite_batch_height;
static uint32_t sprite_covered[SPRITE_BATCH_HEIGHT][SPRITE_BATCH_WORDS];
static uint8_t sprite_open_words[SPRITE_BATCH_HEIGHT];
static unsigned sprite_batch_passes,sprite_batch_skipped,sprite_batch_written;
enum { PREPARED_SPRITE_COUNT=10, PREPARED_SPRITE_SIZE=64 };
typedef struct {
    const uint8_t *wad,*ptr;
    size_t wad_bytes,ptr_bytes;
    uint32_t ptr_offset;
    unsigned down_strip;
    uint8_t valid[PREPARED_SPRITE_SIZE];
    uint8_t first[PREPARED_SPRITE_SIZE],last[PREPARED_SPRITE_SIZE];
    uint8_t texels[PREPARED_SPRITE_SIZE*PREPARED_SPRITE_SIZE];
} AmigaPreparedSprite;
static AmigaPreparedSprite prepared_sprites[PREPARED_SPRITE_COUNT];
static unsigned prepared_sprite_hits;

void amiga_raster_clear_prepared_sprites(void)
{
    for(unsigned i=0;i<PREPARED_SPRITE_COUNT;++i)prepared_sprites[i].wad=NULL;
}

void amiga_raster_prepare_sprite_frame(unsigned slot,const AmigaSpriteRows *sprite)
{
    if(slot>=PREPARED_SPRITE_COUNT)return;
    AmigaPreparedSprite *frame=prepared_sprites+slot;
    frame->wad=NULL;
    if(!sprite->wad || !sprite->ptr || sprite->columns!=PREPARED_SPRITE_SIZE ||
       sprite->rows!=PREPARED_SPRITE_SIZE || sprite->ptr_offset>sprite->ptr_bytes ||
       sprite->ptr_bytes-sprite->ptr_offset<PREPARED_SPRITE_SIZE*4)return;
    memset(frame,0,sizeof *frame);
    memset(frame->first,PREPARED_SPRITE_SIZE,sizeof frame->first);
    for(unsigned col=0;col<PREPARED_SPRITE_SIZE;++col) {
        const uint8_t *entry=sprite->ptr+sprite->ptr_offset+col*4;
        uint32_t descriptor;
        memcpy(&descriptor,entry,sizeof descriptor);
        unsigned mode=descriptor>>24,offset=descriptor&0xffffffu;
        if((!mode && !offset) || offset>=sprite->wad_bytes)continue;
        unsigned words=(sprite->wad_bytes-offset)/2;
        if(words<=sprite->down_strip)continue;
        unsigned count=words-sprite->down_strip;
        if(count>PREPARED_SPRITE_SIZE)count=PREPARED_SPRITE_SIZE;
        frame->valid[col]=1;
        unsigned shift=!mode?0:mode==1?5:10;
        const uint8_t *src=sprite->wad+offset+sprite->down_strip*2;
        uint8_t *out=frame->texels+col*PREPARED_SPRITE_SIZE;
        for(unsigned row=0;row<count;++row) {
            unsigned texel=(sprite_word_read(src+row*2)>>shift)&31;
            out[row]=(uint8_t)texel;
            if(texel) {
                if(col<frame->first[row])frame->first[row]=(uint8_t)col;
                frame->last[row]=(uint8_t)(col+1);
            }
        }
    }
    frame->wad=sprite->wad;frame->ptr=sprite->ptr;
    frame->wad_bytes=sprite->wad_bytes;frame->ptr_bytes=sprite->ptr_bytes;
    frame->ptr_offset=sprite->ptr_offset;frame->down_strip=sprite->down_strip;
}

static const AmigaPreparedSprite *amiga_prepared_sprite(const AmigaSpriteRows *sprite)
{
    if(sprite->columns!=PREPARED_SPRITE_SIZE || sprite->rows!=PREPARED_SPRITE_SIZE)return NULL;
    for(unsigned i=0;i<PREPARED_SPRITE_COUNT;++i) {
        const AmigaPreparedSprite *frame=prepared_sprites+i;
        if(frame->wad && frame->wad==sprite->wad && frame->ptr==sprite->ptr &&
           frame->wad_bytes==sprite->wad_bytes && frame->ptr_bytes==sprite->ptr_bytes &&
           frame->ptr_offset==sprite->ptr_offset && frame->down_strip==sprite->down_strip) {
            ++prepared_sprite_hits;
            return frame;
        }
    }
    return NULL;
}

const uint8_t *amiga_raster_prepared_sprite_columns(const AmigaSpriteRows *sprite)
{
    const AmigaPreparedSprite *frame=amiga_prepared_sprite(sprite);
    return frame?frame->texels:NULL;
}

typedef struct {
    const uint16_t *dst;
    unsigned width,height,visible;
    AmigaSpriteRows sprite;
} AmigaSpriteHistory;
static AmigaSpriteHistory sprite_history[4];
static unsigned sprite_history_count,sprite_history_next;

static bool sprite_history_match(const AmigaSpriteHistory *entry,const uint16_t *dst,
    unsigned width,unsigned height,const AmigaSpriteRows *sprite)
{
    const AmigaSpriteRows *old=&entry->sprite;
    return entry->dst==dst && entry->width==width && entry->height==height &&
        old->wad==sprite->wad && old->ptr==sprite->ptr &&
        old->wad_bytes==sprite->wad_bytes && old->ptr_bytes==sprite->ptr_bytes &&
        old->ptr_offset==sprite->ptr_offset && old->u==sprite->u && old->du==sprite->du &&
        old->v==sprite->v && old->dv==sprite->dv && old->columns==sprite->columns &&
        old->rows==sprite->rows && old->down_strip==sprite->down_strip;
}


void amiga_raster_sprite_batch_begin(uint16_t *surface,unsigned height)
{
    sprite_batch_surface=surface;sprite_batch_height=height;
    memset(sprite_covered,0,height*sizeof sprite_covered[0]);
    memset(sprite_open_words,SPRITE_BATCH_WORDS,height);
    sprite_history_count=sprite_history_next=0;
    ++sprite_batch_passes;
}

void amiga_raster_sprite_batch_end(void) { sprite_batch_surface=NULL; }
bool amiga_raster_sprite_batch_active(void) { return sprite_batch_surface!=NULL; }


static bool sprite_batch_hidden(unsigned x,unsigned y,unsigned width,unsigned height)
{
    unsigned first=x/32,last=(x+width-1)/32;
    uint32_t left=UINT32_MAX>>(x&31),right=UINT32_MAX<<(31-((x+width-1)&31));
    if(first==last)left&=right;
    for(unsigned row=y;row<y+height;++row) {
        if(!sprite_open_words[row])continue;
        const uint32_t *covered=sprite_covered[row];
        if((covered[first]&left)!=left)return false;
        for(unsigned word=first+1;word<last;++word)
            if(covered[word]!=UINT32_MAX)return false;
        if(last!=first && (covered[last]&right)!=right)return false;
    }
    return true;
}

bool amiga_raster_sprite_batch_rect_hidden(int left,int top,int right,int bottom)
{
    if(!sprite_batch_surface)return false;
    if(left<0)left=0;
    if(top<0)top=0;
    if(right>SPRITE_BATCH_WIDTH)right=SPRITE_BATCH_WIDTH;
    if(bottom>(int)sprite_batch_height)bottom=(int)sprite_batch_height;
    if(left>=right || top>=bottom)return true;
    if(!sprite_batch_hidden((unsigned)left,(unsigned)top,(unsigned)(right-left),(unsigned)(bottom-top)))return false;
    ++sprite_batch_skipped;
    return true;
}

/* Repeated source rows share the same opaque ranges. With identical incoming
 * coverage, reuse both the fresh spans and the updated mask for later rows. */
static unsigned sprite_batch_rows(uint16_t *dst,unsigned x,unsigned y,unsigned height,
    const uint16_t *colors,const AmigaSpriteSpan *spans,unsigned span_count)
{
    if(!span_count)return 0;
    unsigned first=(x+spans[0].x)/32;
    unsigned last=(x+spans[span_count-1].x+spans[span_count-1].count-1)/32;
    unsigned words=last-first+1,total=0;
    uint32_t opaque[SPRITE_BATCH_WORDS]={0};
    for(unsigned i=0;i<span_count;++i) {
        unsigned start=x+spans[i].x,end=start+spans[i].count-1;
        unsigned a=start/32,b=end/32;
        uint32_t left=UINT32_MAX>>(start&31),right=UINT32_MAX<<(31-(end&31));
        if(a==b)opaque[a-first]|=left&right;
        else {
            opaque[a-first]|=left;
            opaque[b-first]|=right;
            for(unsigned word=a+1;word<b;++word)opaque[word-first]=UINT32_MAX;
        }
    }
    for(unsigned dy=0;dy<height;) {
        if(!sprite_open_words[y+dy]){++dy;continue;}
        uint32_t before[SPRITE_BATCH_WORDS],after[SPRITE_BATCH_WORDS];
        uint32_t fresh[SPRITE_BATCH_WORDS];
        uint32_t *covered=sprite_covered[y+dy]+first;
        unsigned closed=0,overlap=0,any=0;
        for(unsigned word=0;word<words;++word) {
            uint32_t old=covered[word],mask=opaque[word];
            before[word]=old;after[word]=old|mask;fresh[word]=mask&~old;
            overlap|=old&mask;any|=fresh[word];
            if(old!=UINT32_MAX && after[word]==UINT32_MAX)++closed;
        }
        AmigaSpriteSpan ranges[160];
        const AmigaSpriteSpan *copy=spans;
        unsigned count=span_count;
        if(!any)count=0;
        else if(overlap) {
            count=0;
            for(unsigned word=0;word<words;++word) {
                uint32_t bits=fresh[word];
                while(bits) {
                    unsigned bit=(unsigned)__builtin_clz(bits);
                    uint32_t shifted=bits<<bit;
                    unsigned length=shifted==UINT32_MAX?32u:(unsigned)__builtin_clz(~shifted);
                    unsigned offset=(first+word)*32+bit-x;
                    if(count && ranges[count-1].x+ranges[count-1].count==offset)
                        ranges[count-1].count+=length;
                    else ranges[count++]=(AmigaSpriteSpan){offset,length};
                    unsigned end=bit+length;
                    bits=end<32?bits&(UINT32_MAX>>end):0;
                }
            }
            copy=ranges;
        }
        unsigned written=0;
        for(unsigned i=0;i<count;++i)written+=copy[i].count;
        unsigned next=dy;
        do {
            uint32_t *other=sprite_covered[y+next]+first;
            if(any) {
                for(unsigned word=0;word<words;++word)other[word]=after[word];
                sprite_open_words[y+next]-=(uint8_t)closed;
                uint16_t *target=dst+next*SPRITE_BATCH_WIDTH;
                for(unsigned i=0;i<count;++i)
                    wall_rect_copy_row(target+copy[i].x,colors+copy[i].x,copy[i].count);
                total+=written;
            }
            ++next;
            if(next==height)break;
            other=sprite_covered[y+next]+first;
            unsigned word=0;
            while(word<words && other[word]==before[word])++word;
            if(word!=words)break;
        } while(true);
        dy=next;
    }
    sprite_batch_written+=total;
    return total;
}


AmigaSpriteCoverage amiga_raster_sprite_rows_320(uint16_t *dst,unsigned width,unsigned height,
    const AmigaSpriteRows *sprite)
{
    AmigaSpriteCoverage result={0,0};
    if(!width || width>320 || !height || !sprite->columns || !sprite->rows ||
       sprite->ptr_bytes<=sprite->ptr_offset)return result;
    unsigned available=(sprite->ptr_bytes-sprite->ptr_offset)/4u;
    if(!available)return result;
    bool batch=sprite_batch_surface!=NULL;
    unsigned batch_x=0,batch_y=0;
    if(batch) {
        unsigned at=(unsigned)(dst-sprite_batch_surface);
        batch_y=at/SPRITE_BATCH_WIDTH;batch_x=at%SPRITE_BATCH_WIDTH;
        if(sprite_batch_hidden(batch_x,batch_y,width,height)) {
            ++sprite_batch_skipped;
            return result;
        }
        for(unsigned i=0;i<sprite_history_count;++i)
            if(sprite_history_match(&sprite_history[i],dst,width,height,sprite)) {
                result.visible=sprite_history[i].visible;
                ++sprite_batch_skipped;
                return result;
            }
    }
    uint64_t group_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
    const AmigaPreparedSprite *prepared=amiga_prepared_sprite(sprite);
    AmigaSpriteGroup groups[320];
    AmigaSpriteSpan spans[160];
    uint16_t color_storage[320+8] __attribute__((aligned(16)));
    uint16_t *colors=color_storage+((uintptr_t)dst&15u)/2u;
    unsigned group_count=0,previous=UINT32_MAX;
    uint32_t u=sprite->u;
    unsigned du=sprite->du;
    unsigned whole=0,remainder=0,run=1,fraction=0,column=u>>16;
    bool magnified=du && du<65536u;
    if(magnified) {
        whole=65536u/du;remainder=65536u%du;
        run=(65535u-(u&65535u))/du+1u;
        fraction=(u&65535u)+run*du-65536u;
    }
    for(unsigned x=0;x<width;) {
        unsigned sample=column,length=run;
        if(length>width-x)length=width-x;
        if(sample>=sprite->columns)sample=sprite->columns-1;
        if(sample>=available)sample=available-1;
        if(sample==previous)groups[group_count-1].width+=length;
        else {
            previous=sample;
            AmigaSpriteGroup *group=&groups[group_count++];
            *group=(AmigaSpriteGroup){.x=x,.width=length};
            if(prepared) {
                if(prepared->valid[sample]) {
                    group->source=prepared->texels+sample*PREPARED_SPRITE_SIZE;
                    group->limit=PREPARED_SPRITE_SIZE-1;
                }
            } else {
                const uint8_t *entry=sprite->ptr+sprite->ptr_offset+sample*4;
                uint32_t descriptor;
                memcpy(&descriptor,entry,sizeof descriptor);
                unsigned mode=descriptor>>24,offset=descriptor&0xffffffu;
                if((mode || offset) && offset<sprite->wad_bytes) {
                    unsigned words=(sprite->wad_bytes-offset)/2;
                    if(words>sprite->down_strip) {
                        group->source=sprite->wad+offset+sprite->down_strip*2u;
                        group->limit=words-1-sprite->down_strip;
                        group->shift=!mode?0:mode==1?5:10;
                    }
                }
            }
        }
        x+=length;
        if(magnified) {
            column=(column+1u)&65535u;
            run=whole+(fraction<remainder);
            fraction=fraction>=remainder?fraction-remainder:fraction+du-remainder;
        } else {u+=du;column=u>>16;}
    }
    for(unsigned i=0;i<group_count;++i)
        if(groups[i].source)result.visible+=groups[i].width*height;
    if(group_start)amiga_profile_stage(AMIGA_STAGE_SPRITE_GROUPS,group_start);
    uint64_t rows_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
    uint32_t v=sprite->v;
    unsigned first_source=sprite->u>>16;
    bool consecutive=prepared && magnified && first_source<sprite->columns &&
        sprite->u<=UINT32_MAX-(width-1)*du;
    for(unsigned y=0;y<height;) {
        unsigned row=v>>16,run=1;
        if(row>=sprite->rows-1 || !sprite->dv) {
            if(row>=sprite->rows)row=sprite->rows-1;
            run=height-y;
        } else if(sprite->dv<65536) {
            run=(65535u-(v&65535u))/sprite->dv+1u;
            if(run>height-y)run=height-y;
        }
        unsigned first=0,last=group_count;
        if(prepared) {
            if(!prepared->last[row]){y+=run;v+=run*sprite->dv;continue;}
            if(consecutive) {
                first=prepared->first[row]>first_source?prepared->first[row]-first_source:0;
                last=prepared->last[row]>first_source?prepared->last[row]-first_source:0;
                if(last>group_count)last=group_count;
                if(first>=last){y+=run;v+=run*sprite->dv;continue;}
            }
        }
        if(batch && sprite_batch_hidden(batch_x,batch_y+y,width,run)) {
            y+=run;v+=run*sprite->dv;
            continue;
        }
        unsigned span_count=0,opaque=0;
        for(unsigned i=first;i<last;++i) {
            const AmigaSpriteGroup *g=&groups[i];
            if(!g->source || row>g->limit)continue;
            unsigned texel=prepared?g->source[row]:(sprite_word_read(g->source+row*2u)>>g->shift)&31;
            if(!texel)continue;
            uint16_t color=sprite->palette[texel];
            uint16_t *out=colors+g->x;
            unsigned pairs=g->width/2;
            if(pairs) {
                uint32_t packed=((uint32_t)color<<16)|color;
                --pairs;
                __asm__ volatile("1: move.l %[color],(%[out])+\n\tdbra %[pairs],1b"
                    : [out] "+&a"(out),[pairs] "+&d"(pairs) : [color] "d"(packed) : "cc","memory");
            }
            if(g->width&1)*out=color;
            if(span_count && spans[span_count-1].x+spans[span_count-1].count==g->x)
                spans[span_count-1].count+=g->width;
            else spans[span_count++]=(AmigaSpriteSpan){g->x,g->width};
            opaque+=g->width;
        }
        uint16_t *target=dst+y*320;
        if(batch)result.drawn+=sprite_batch_rows(target,batch_x,batch_y+y,run,colors,spans,span_count);
        else {
            for(unsigned i=0;i<span_count;++i) {
                const AmigaSpriteSpan *span=&spans[i];
                uint16_t *out=target+span->x;
                const uint16_t *source=colors+span->x;
                for(unsigned r=0;r<run;++r,out+=320)
                    wall_rect_copy_row(out,source,span->count);
            }
            result.drawn+=opaque*run;
        }
        y+=run;v+=run*sprite->dv;
    }
    if(rows_start)amiga_profile_stage(AMIGA_STAGE_SPRITE_ROWS,rows_start);
    if(batch) {
        sprite_history[sprite_history_next]=(AmigaSpriteHistory){dst,width,height,result.visible,*sprite};
        sprite_history_next=(sprite_history_next+1)&3;
        if(sprite_history_count<4)++sprite_history_count;
    }
    ++sprite_row_calls;
    sprite_row_pixels+=result.drawn;
    return result;
}

/* The row map is monotonic. Trim an incomplete WAD strip once, then
 * sample opaque words directly along the destination column. */
unsigned amiga_raster_sprite_column(uint16_t *dst,unsigned count,unsigned stride,
    const uint8_t *source,const uint16_t *palette,const int *rows,unsigned limit,
    unsigned shift,bool decoded)
{
    while(count && (unsigned)rows[count-1]>limit)--count;
    if(!count)return 0;
    if(sprite_batch_surface) {
        unsigned at=(unsigned)(dst-sprite_batch_surface),y=at/SPRITE_BATCH_WIDTH;
        unsigned x=at%SPRITE_BATCH_WIDTH,word=x/32,drawn=0;
        uint32_t bit=1u<<(31-(x&31));
        for(unsigned i=0;i<count;++i,++y,dst+=stride) {
            uint32_t *covered=&sprite_covered[y][word];
            if(*covered&bit)continue;
            unsigned row=(unsigned)rows[i];
            unsigned texel=decoded?source[row]:(sprite_word_read(source+row*2)>>shift)&31;
            if(!texel)continue;
            *covered|=bit;
            if(*covered==UINT32_MAX)--sprite_open_words[y];
            *dst=palette[texel];++drawn;
        }
        ++sprite_column_calls;sprite_column_pixels+=drawn;sprite_batch_written+=drawn;
        return drawn;
    }
    unsigned index,texel=0,drawn=0;
    --count;
    uintptr_t step=(uintptr_t)stride*2;
    if(decoded) {
        __asm__ volatile(
            "1: move.l (%[rows])+,%[index]\n\t"
            "move.b (%[source],%[index].l),%[texel]\n\tbeq.s 2f\n\t"
            "move.w (%[palette],%[texel].w*2),(%[dst])\n\taddq.l #1,%[drawn]\n\t"
            "2: adda.l %[step],%[dst]\n\tdbra %[count],1b"
            : [dst] "+&a"(dst),[rows] "+&a"(rows),[count] "+&d"(count),
              [index] "=&d"(index),[texel] "+&d"(texel),[drawn] "+&d"(drawn)
            : [source] "a"(source),[palette] "a"(palette),[step] "a"(step):"cc","memory");
    } else {
        __asm__ volatile(
            "1: move.l (%[rows])+,%[index]\n\t"
            "move.w (%[source],%[index].l*2),%[texel]\n\t"
            "lsr.w %[shift],%[texel]\n\tand.w #31,%[texel]\n\tbeq.s 2f\n\t"
            "move.w (%[palette],%[texel].w*2),(%[dst])\n\taddq.l #1,%[drawn]\n\t"
            "2: adda.l %[step],%[dst]\n\tdbra %[count],1b"
            : [dst] "+&a"(dst),[rows] "+&a"(rows),[count] "+&d"(count),
              [index] "=&d"(index),[texel] "=&d"(texel),[drawn] "+&d"(drawn)
            : [source] "a"(source),[palette] "a"(palette),[step] "a"(step),
              [shift] "d"(shift):"cc","memory");
    }
    ++sprite_column_calls;
    sprite_column_pixels+=drawn;
    return drawn;
}

static void amiga_wall_cache_reset(void)
{
    memset(wall_span_keys,0,sizeof wall_span_keys);
    wall_cache_hits=wall_cache_misses=wall_pair_pixels=0;
    last_row_map=NULL;last_row_offsets=NULL;
    last_compiled_map=NULL;last_shade_key=NULL;
    memset(row_maps,0,sizeof row_maps);
    memset(shade_keys,0,sizeof shade_keys);
    memset(row_victim,0,sizeof row_victim);
    memset(row_pending,0,sizeof row_pending);
    memset(shade_victim,0,sizeof shade_victim);
    mapped_pixels=mapped_pair_pixels=compiled_pixels=compiled_maps=magnified_pixels=0;
    rect_pixels=rect_batches=rect_changes=0;
    sprite_row_calls=sprite_row_pixels=sprite_column_calls=sprite_column_pixels=0;
    sprite_batch_passes=sprite_batch_skipped=sprite_batch_written=0;
    prepared_sprite_hits=0;
}

/* Read four consecutive cached samples and scatter them down one column.
 * Unrolling removes three branch instructions for every four pixels. */
static inline void amiga_copy_wall_span(uint16_t *dst,const uint16_t *source,
                                        unsigned count,unsigned stride)
{
    /* At native 320 pixels, displacement addressing folds the vertical
     * step into each store, making a retained column a sequence of MOVEs. */
    if(stride==320 && count>=16) {
        unsigned groups=count/16-1;
        __asm__ volatile(
            "1: move.w (%[src])+,(%[dst])\n\t"
            "move.w (%[src])+,640(%[dst])\n\t"
            "move.w (%[src])+,1280(%[dst])\n\t"
            "move.w (%[src])+,1920(%[dst])\n\t"
            "move.w (%[src])+,2560(%[dst])\n\t"
            "move.w (%[src])+,3200(%[dst])\n\t"
            "move.w (%[src])+,3840(%[dst])\n\t"
            "move.w (%[src])+,4480(%[dst])\n\t"
            "move.w (%[src])+,5120(%[dst])\n\t"
            "move.w (%[src])+,5760(%[dst])\n\t"
            "move.w (%[src])+,6400(%[dst])\n\t"
            "move.w (%[src])+,7040(%[dst])\n\t"
            "move.w (%[src])+,7680(%[dst])\n\t"
            "move.w (%[src])+,8320(%[dst])\n\t"
            "move.w (%[src])+,8960(%[dst])\n\t"
            "move.w (%[src])+,9600(%[dst])\n\t"
            "lea 10240(%[dst]),%[dst]\n\t"
            "dbra %[groups],1b"
            : [dst] "+&a"(dst),[src] "+&a"(source),[groups] "+&d"(groups)
            : : "cc","memory");
        count&=15;
    }
    unsigned groups=count/4;
    unsigned tail=count&3;
    stride*=2;
    if(groups) {
        --groups;
        __asm__ volatile(
            "1: move.w (%[src])+,(%[dst])\n\t"
            "adda.l %[stride],%[dst]\n\t"
            "move.w (%[src])+,(%[dst])\n\t"
            "adda.l %[stride],%[dst]\n\t"
            "move.w (%[src])+,(%[dst])\n\t"
            "adda.l %[stride],%[dst]\n\t"
            "move.w (%[src])+,(%[dst])\n\t"
            "adda.l %[stride],%[dst]\n\t"
            "dbra %[groups],1b"
            : [dst] "+&a"(dst),[src] "+&a"(source),[groups] "+&d"(groups)
            : [stride] "a"(stride) : "cc","memory");
    }
    while(tail--) {
        *dst=*source++;
        dst=(uint16_t *)((uint8_t *)dst+stride);
    }
}

void amiga_raster_wall_cached(uint16_t *dst,unsigned count,unsigned stride,
    const uint8_t *column,const uint16_t *palette,uint32_t y,uint32_t dy,unsigned mask)
{
    if(!wall_span_colors || count>WALL_CACHE_HEIGHT || mask>255 || (mask&(mask+1))) {
        amiga_raster_wall_decoded(dst,count,stride,column,palette,y,dy,mask);
        return;
    }
    /* Repeated texture strips use the same wrapped position and step,
     * including negative authored offsets. Cache the exact sampled words. */
    uint32_t wrap=((mask+1)<<16)-1;
    y&=wrap;
    dy&=wrap;
    unsigned hash=((uintptr_t)column>>4)^((uintptr_t)palette>>6)^(y>>6)^(dy>>3)^count;
    unsigned slot=(hash^(hash>>12))&(WALL_CACHE_SLOTS-1);
    WallSpanKey *key=&wall_span_keys[slot];
    uint16_t *colors=wall_span_colors+slot*WALL_CACHE_HEIGHT;
    if(key->column==column && key->palette==palette && key->y==y &&
       key->dy==dy && key->count==count && key->mask==mask) {
        if(!key->ready) {
            amiga_raster_wall_decoded(colors,count,1,column,palette,y,dy,mask);
            key->ready=true;
        } else wall_cache_hits++;
        amiga_copy_wall_span(dst,colors,count,stride);
        return;
    }
    *key=(WallSpanKey){column,palette,y,dy,(uint16_t)count,(uint16_t)mask,false};
    wall_cache_misses++;
    /* Draw a new key normally. Only materialize samples if it repeats. */
    amiga_raster_wall_decoded(dst,count,stride,column,palette,y,dy,mask);
}

void amiga_raster_record_pair(unsigned count) { wall_pair_pixels+=count*2; }

static void report_floor_cache(void);

void amiga_raster_report_cache(void)
{
    printf("[" AMIGA_DISPLAY_NAME "] Wall column cache hits=%u misses=%u paired pixels=%u\n",
           wall_cache_hits,wall_cache_misses,wall_pair_pixels);
    printf("[" AMIGA_DISPLAY_NAME "] Mapped wall pixels=%u paired=%u\n",mapped_pixels,mapped_pair_pixels);
    printf("[" AMIGA_DISPLAY_NAME "] Compiled wall maps=%u pixels=%u\n",compiled_maps,compiled_pixels);
    if(amiga_coarse_profile)printf("[" AMIGA_DISPLAY_NAME " MEM] wall maps=%p shades=%p code=%p spans=%p\n",
        (void *)row_offsets,(void *)shade_colors,(void *)wall_code,(void *)wall_span_colors);
    printf("[" AMIGA_DISPLAY_NAME "] Magnified grouped wall pixels=%u\n",magnified_pixels);
    printf("[" AMIGA_DISPLAY_NAME "] Magnified wall rectangles=%u pixels=%u color changes=%u\n",
        rect_batches,rect_pixels,rect_changes);
    printf("[" AMIGA_DISPLAY_NAME "] Sprite row draws=%u pixels=%u verified=%u\n",
        sprite_row_calls,sprite_row_pixels,amiga_native_sprites_verified);
    printf("[" AMIGA_DISPLAY_NAME "] Sprite column draws=%u pixels=%u\n",sprite_column_calls,sprite_column_pixels);
    printf("[" AMIGA_DISPLAY_NAME "] Sprite batches=%u hidden=%u pixels=%u\n",sprite_batch_passes,sprite_batch_skipped,sprite_batch_written);
    printf("[" AMIGA_DISPLAY_NAME "] Prepared sprite source uses=%u\n",prepared_sprite_hits);
    report_floor_cache();
}

/* The menu plays the entire original stereo title recording from Fast RAM.
 * Release gameplay-only buffers while it is active and restore them before
 * rendering a level, retaining the selected cache size when possible. */
static void amiga_release_wall_caches(void)
{
    ab3d_aligned_free(wall_span_colors);wall_span_colors=NULL;
    ab3d_aligned_free(row_offsets);row_offsets=NULL;
    ab3d_aligned_free(shade_colors);shade_colors=NULL;
    ab3d_aligned_free(wall_code);wall_code=NULL;
    if(map_size_chosen && map_slots<2048) {
        map_size_chosen=false;
        map_slots=shade_slots=2048;
    }
    amiga_wall_cache_reset();
}

static void amiga_prepare_wall_caches(void)
{
    if(map_size_chosen && map_slots<2048)return;
    if(!map_size_chosen && AvailMem(MEMF_FAST)<16u*1024*1024)return;
    if(!wall_span_colors)wall_span_colors=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,
        WALL_CACHE_SLOTS*WALL_CACHE_HEIGHT*sizeof *wall_span_colors);
    if(!map_size_chosen) {
        map_slots=shade_slots=AvailMem(MEMF_FAST)>=24u*1024*1024?4096:2048;
        map_size_chosen=true;
    }
    if(!row_offsets)row_offsets=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,map_slots*WALL_CACHE_HEIGHT);
    if(!shade_colors)shade_colors=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,shade_slots*WALL_CACHE_HEIGHT*sizeof *shade_colors);
    if(amiga_generated_wall_code && !wall_code)wall_code=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,map_slots*MAP_CODE_WORDS*sizeof *wall_code);
    if(map_slots==4096 && (!row_offsets || !shade_colors || (amiga_generated_wall_code && !wall_code))) {
        ab3d_aligned_free(row_offsets);ab3d_aligned_free(shade_colors);ab3d_aligned_free(wall_code);
        row_offsets=NULL;shade_colors=NULL;wall_code=NULL;
        map_slots=shade_slots=2048;
        amiga_wall_cache_reset();
        row_offsets=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,map_slots*WALL_CACHE_HEIGHT);
        shade_colors=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,shade_slots*WALL_CACHE_HEIGHT*sizeof *shade_colors);
        if(amiga_generated_wall_code)wall_code=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,map_slots*MAP_CODE_WORDS*sizeof *wall_code);
    }
}

/* Smaller systems can still benefit from cached vertical samples.
 * Try a compact cache only after the level and required buffers exist.
 * Keep the ordinary sampler available if a Fast RAM allocation fails. */
void amiga_raster_prepare_small_wall_cache(void)
{
    if(map_size_chosen)return;
    for(unsigned slots=1024;slots>=128;slots/=2) {
        size_t bytes=(size_t)slots*(WALL_CACHE_HEIGHT+WALL_CACHE_HEIGHT*sizeof *shade_colors);
        if(amiga_generated_wall_code)bytes+=(size_t)slots*MAP_CODE_WORDS*sizeof *wall_code;
        if(AvailMem(MEMF_FAST)<bytes+512u*1024)continue;
        row_offsets=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,slots*WALL_CACHE_HEIGHT);
        shade_colors=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,slots*WALL_CACHE_HEIGHT*sizeof *shade_colors);
        if(amiga_generated_wall_code)wall_code=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,slots*MAP_CODE_WORDS*sizeof *wall_code);
        if(row_offsets && shade_colors && (!amiga_generated_wall_code || wall_code)) {
            map_slots=shade_slots=slots;
            map_size_chosen=true;
            amiga_wall_cache_reset();
            printf("[" AMIGA_DISPLAY_NAME "] Compact wall caches: %u maps and shaded columns, %lu KiB Fast RAM\n",
                slots,(unsigned long)(bytes/1024));
            return;
        }
        amiga_release_wall_caches();
    }
    if(amiga_coarse_profile)printf("[" AMIGA_DISPLAY_NAME " MEM] Compact wall cache skipped, %lu KiB Fast RAM free\n",
        (unsigned long)(AvailMem(MEMF_FAST)/1024));
}

/* Original wall words pack three five-bit texels. Separate their planes
 * once, retaining the authored row stride for every wall entry. */
void amiga_prepare_wall_texture(unsigned slot,const uint8_t *source,size_t bytes)
{
    if(slot>=MAX_WALL_TILES)return;
    if(slot==0 && !source)amiga_release_wall_caches();
    amiga_wall_cache_reset();
    AmigaWallTexture *wall=&wall_textures[slot];
    ab3d_aligned_free(wall->texels);
    ab3d_aligned_free(wall->column_offsets);
    *wall=(AmigaWallTexture){0};
    if(!source || bytes<2 || (bytes&1))return;
    unsigned words=bytes/2;
    uint8_t *texels=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,3*words);
    if(!texels)return;
    for(unsigned i=0;i<words;i++) {
        unsigned packed=(source[2*i]<<8)|source[2*i+1];
        texels[i]=packed&31;
        texels[words+i]=(packed>>5)&31;
        texels[2*words+i]=(packed>>10)&31;
    }
    uint32_t *column_offsets=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,5*1024*sizeof *column_offsets);
    if(column_offsets)for(unsigned shift=0;shift<5;++shift) {
        unsigned rows=16u<<shift;
        for(unsigned col=0;col<1024;++col)
            column_offsets[shift*1024+col]=(col/3)*rows+(col%3)*words;
    }
    *wall=(AmigaWallTexture){source,texels,words,column_offsets};
    amiga_prepare_wall_caches();
}

const AmigaWallTexture *amiga_wall_texture_lookup(const uint8_t *source)
{
    for(unsigned i=0;i<MAX_WALL_TILES;i++)
        if(wall_textures[i].source==source && wall_textures[i].texels)return &wall_textures[i];
    return NULL;
}

enum { FLOOR_SPAN_SLOTS=2048, FLOOR_SPAN_WIDTH=320 };
typedef struct {
    const AmigaFloorShade *shade;
    uint32_t u,v,du,dv;
    int32_t level,step;
    unsigned count;
} FloorSpanKey;
static FloorSpanKey floor_span_keys[FLOOR_SPAN_SLOTS];
static uint16_t *floor_span_colors;
static unsigned floor_span_slots=FLOOR_SPAN_SLOTS;
static unsigned floor_span_hits,floor_span_misses;
/* Reserve less memory for stationary-view spans on small accelerators,
 * leaving room for the compiled wall sampler used during movement. */
static void amiga_prepare_floor_span_cache(void)
{
    if(floor_span_colors)return;
    floor_span_slots=AvailMem(MEMF_FAST|MEMF_TOTAL)<32u*1024*1024?256:FLOOR_SPAN_SLOTS;
    floor_span_colors=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,
        floor_span_slots*FLOOR_SPAN_WIDTH*sizeof *floor_span_colors);
}

void amiga_raster_release_gameplay_caches(void)
{
    amiga_release_wall_caches();
    ab3d_aligned_free(floor_span_colors);floor_span_colors=NULL;
    memset(floor_span_keys,0,sizeof floor_span_keys);
    floor_span_hits=floor_span_misses=0;
}

void amiga_raster_prepare_gameplay_caches(void)
{
    /* Leave room for the next level's required assets before choosing
     * a new compact cache at the end of level preparation. */
    if(map_size_chosen && map_slots<2048)amiga_release_wall_caches();
    amiga_prepare_wall_caches();
    amiga_prepare_floor_span_cache();
    printf("[" AMIGA_DISPLAY_NAME "] Gameplay caches: %u wall row maps, %u shaded columns, generated wall code %s\n",
        row_offsets?map_slots:0,shade_colors?shade_slots:0,wall_code?"enabled":"disabled");
    printf("[" AMIGA_DISPLAY_NAME "] Water rendering: %s\n",
        amiga_direct_rtg?"direct RTG when available":"Fast RAM");
}

static void report_floor_cache(void)
{
    printf("[" AMIGA_DISPLAY_NAME "] Floor span cache hits=%u misses=%u\n",floor_span_hits,floor_span_misses);
}

void amiga_raster_floor_span_cached(uint16_t *dst,unsigned count,const AmigaFloorShade *shade,
    uint32_t u,uint32_t v,int32_t du,int32_t dv,int32_t level,int32_t step)
{
    if(!floor_span_colors || count<16 || count>FLOOR_SPAN_WIDTH || (!step && shade[level>>16].solid)) {
        amiga_raster_floor_shaded_gouraud(dst,count,shade,u,v,du,dv,level,step);
        return;
    }
    const uint32_t wrap=(64u<<16)-1;
    u&=wrap;v&=wrap;
    unsigned hash=((uintptr_t)shade>>6)^(u>>5)^(v>>1)^((uint32_t)du>>7)^((uint32_t)dv>>4)^((uint32_t)level>>12)^(uint32_t)step^count;
    unsigned slot=(hash^(hash>>11)^(hash>>22))&(floor_span_slots-1);
    FloorSpanKey *key=&floor_span_keys[slot];
    uint16_t *colors=floor_span_colors+slot*FLOOR_SPAN_WIDTH;
    if(key->shade==shade && key->u==u && key->v==v && key->du==(uint32_t)du && key->dv==(uint32_t)dv &&
       key->level==level && key->step==step && key->count==count) {
        ++floor_span_hits;
    } else {
        ++floor_span_misses;
        *key=(FloorSpanKey){shade,u,v,du,dv,level,step,count};
        amiga_raster_floor_shaded_gouraud(colors,count,shade,u,v,du,dv,level,step);
    }
    amiga_raster_copy_words(dst,colors,count);
}

/* FloorLine samples one of sixteen interleaved 64x64 tiles from its
 * 256x256 texture. Resolve the original 15 shade palettes at load time. */
void amiga_prepare_floor_texture(unsigned slot,const uint8_t *texture,const uint8_t *palette,unsigned variants)
{
    if(slot>=FLOOR_TEXTURES)return;
    memset(floor_span_keys,0,sizeof floor_span_keys);
    floor_span_hits=floor_span_misses=0;
    if(slot==0 && !texture) {
        ab3d_aligned_free(floor_span_colors);
        floor_span_colors=NULL;
    }
    if(texture)amiga_prepare_floor_span_cache();
    FloorTexture *floor=&floor_textures[slot];
    ab3d_aligned_free(floor->shades);
    *floor=(FloorTexture){0};
    if(!texture || !palette || !variants)return;
    /* The unused half of a 128-word UV row can hold a second full
     * lighting level. Adjacent shades share storage, with one guard row
     * per pair for the rasterizer's wrapped V carry. */
    enum { SHADE_PAIRS=(FLOOR_SHADES+1)/2, SHADE_PAIR_WORDS=65*128 };
    size_t descriptors=(size_t)variants*FLOOR_SHADE_STRIDE*sizeof(AmigaFloorShade);
    size_t pixel_offset=(descriptors+AB3D_CACHE_LINE_SIZE-1)&~(size_t)(AB3D_CACHE_LINE_SIZE-1);
    size_t shade_bytes=pixel_offset+(size_t)variants*SHADE_PAIRS*SHADE_PAIR_WORDS*sizeof(uint16_t);
    /* On smaller accelerators keep room for required assets and the title
     * recording. The exact unpacked texture sampler works without this cache. */
    if(AvailMem(MEMF_FAST|MEMF_TOTAL)<32u*1024*1024 &&
       AvailMem(MEMF_FAST)<shade_bytes+8u*1024*1024)return;
    AmigaFloorShade *shades=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,shade_bytes);
    if(!shades)return;
    uint16_t *pixels=(uint16_t *)((uint8_t *)shades+pixel_offset);
    for(unsigned variant=0;variant<variants;variant++) {
        const uint8_t *source=texture+(variant/4)*256+(variant%4);
        for(unsigned level=0;level<FLOOR_SHADES;level++) {
            const uint16_t *colors=(const uint16_t *)(const void *)palette+level*256;
            AmigaFloorShade *shade=&shades[variant*FLOOR_SHADE_STRIDE+level+1];
            shade->pixels=pixels+(variant*SHADE_PAIRS+level/2)*SHADE_PAIR_WORDS+(level&1)*64;
            uint16_t first=colors[source[0]];
            bool solid=true;
            for(unsigned y=0;y<64;y++)for(unsigned x=0;x<64;x++) {
                uint16_t color=colors[source[y*1024+x*4]];
                shade->pixels[y*128+x]=color;
                solid&=color==first;
            }
            memcpy(shade->pixels+64*128,shade->pixels,64*sizeof *shade->pixels);
            shade->solid=solid;
        }
        /* The Gouraud loop advances its descriptor after the final
         * pixel too. Keep that unused one-step read within the table. */
        AmigaFloorShade *first=shades+variant*FLOOR_SHADE_STRIDE+1;
        first[-1]=first[0];
        first[FLOOR_SHADES]=first[FLOOR_SHADES-1];
    }
    *floor=(FloorTexture){texture,palette,variants,shades};
    printf("[" AMIGA_DISPLAY_NAME "] Floor texture %u: %lu KiB pre-shaded Fast RAM\n",
        slot,(unsigned long)(shade_bytes/1024));
    if(amiga_coarse_profile)printf("[" AMIGA_DISPLAY_NAME " MEM] floor texture %u at %p\n",slot,(void *)shades);
}

const AmigaFloorShade *amiga_floor_texture_lookup(const uint8_t *texture,const uint8_t *palette)
{
    for(unsigned i=0;i<FLOOR_TEXTURES;i++) {
        const FloorTexture *floor=&floor_textures[i];
        if(!floor->shades || floor->palette!=palette)continue;
        uintptr_t offset=(uintptr_t)texture-(uintptr_t)floor->texture;
        if(offset>=1024 || (offset&255)>3)continue;
        unsigned variant=(offset>>8)*4+(offset&3);
        if(variant<floor->variants)return floor->shades+variant*FLOOR_SHADE_STRIDE+1;
    }
    return NULL;
}
