#include "amiga_internal.h"
#include "renderer_alloc.h"
#include "renderer_pixel.h"
#include "amiga_raster.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* SDL2's drawing API used by the shared game menus and HUD. The retained
 * canvas is native RGB565; all drawing completes synchronously in Fast RAM. */
struct SDL_Renderer {
    SDL_Window *window;
    uint16_t *pixels;
    uint16_t *owned_canvas;
    uint16_t *menu_background;
    bool menu_background_attempted;
    SDL_Rect saved_rects[5];
    unsigned saved_count;
    bool borrowed_rtg;
    SDL_Rect viewport, clip;
    SDL_bool clipped;
    Uint8 red,green,blue,alpha;
    SDL_BlendMode blend;
};
typedef struct {
    SDL_Rect source;
    int width,height;
    Uint32 mods;
    SDL_BlendMode blend;
    unsigned capacity;
    uint16_t *pixels;
    uint8_t *mask;
    bool valid,opaque;
} AmigaHudBlit;
struct SDL_Texture {
    int width,height,access;
    Uint32 format;
    SDL_BlendMode blend;
    Uint8 red,green,blue,alpha;
    uint16_t *pixels;
    uint8_t *mask;
    void *locked;
    SDL_Rect lock_rect;
    int lock_pitch;
    AmigaHudBlit blits[4];
    unsigned next_blit;
};

static inline uint16_t rgb565(unsigned r,unsigned g,unsigned b)
{ return amiga_rgb565_order((uint16_t)((r>>3)<<11 | (g>>2)<<5 | (b>>3))); }
static inline uint16_t blend565(uint16_t old,uint16_t color,unsigned alpha)
{
    if(alpha==255)return color;
    if(!alpha)return old;
    unsigned a=alpha+1;
    old=amiga_rgb565_order(old);
    color=amiga_rgb565_order(color);
    /* Widen the red/blue channel gap to hold the eight fractional bits.
     * Blend them together and green separately, preserving truncation. */
    unsigned rb=((old&0xf800)<<8)|(old&31), g=old&0x07e0;
    unsigned new_rb=((color&0xf800)<<8)|(color&31);
    rb=((rb<<8)+(new_rb-rb)*a)>>8;
    g=((g<<8)+((color&0x07e0)-g)*a)>>8;
    return amiga_rgb565_order((uint16_t)(((rb>>8)&0xf800)|(rb&31)|(g&0x07e0)));
}
static inline uint16_t modulate(uint16_t color,const SDL_Texture *t)
{
    if(t->red==255&&t->green==255&&t->blue==255)return color;
    color=amiga_rgb565_order(color);
    return amiga_rgb565_order((uint16_t)((((color>>11)*t->red+127)/255)<<11 |
           ((((color>>5)&63)*t->green+127)/255)<<5 | (((color&31)*t->blue+127)/255)));
}
static SDL_Rect intersect(SDL_Rect a,SDL_Rect b)
{
    int x=a.x>b.x?a.x:b.x,y=a.y>b.y?a.y:b.y;
    int right=a.x+a.w<b.x+b.w?a.x+a.w:b.x+b.w;
    int bottom=a.y+a.h<b.y+b.h?a.y+a.h:b.y+b.h;
    return (SDL_Rect){x,y,right>x?right-x:0,bottom>y?bottom-y:0};
}
static SDL_Rect render_clip(SDL_Renderer *r)
{
    SDL_Rect clip=intersect(r->viewport,(SDL_Rect){0,0,r->window->width,r->window->height});
    if(r->clipped)clip=intersect(clip,(SDL_Rect){r->viewport.x+r->clip.x,r->viewport.y+r->clip.y,r->clip.w,r->clip.h});
    return clip;
}
/* The two translucent HUD tracks have a fixed source color and opacity.
 * Prepare their exact 565 blend for all destination colors in Fast RAM. */
static uint16_t *bar_blend;
static uint8_t bar_blend5[32*32],bar_blend6[64*64];
static inline uint16_t amiga_bar_fill_blend(uint16_t old,uint16_t color)
{
    old=amiga_rgb565_order(old);color=amiga_rgb565_order(color);
    unsigned red=bar_blend5[((color>>11)<<5)|(old>>11)];
    unsigned green=bar_blend6[(color&0x07e0)<<1|((old>>5)&63)];
    unsigned blue=bar_blend5[(color&31)<<5|(old&31)];
    return amiga_rgb565_order((uint16_t)((red<<11)|(green<<5)|blue));
}
/* Damage decays through exactly fifteen authored hitcol values. Prepare
 * their native RGB565 blends before play, after the required world caches.
 * A board with less Fast RAM can keep the ordinary blend path. */
enum { FLASH_LEVELS=15, FLASH_ALPHA_MAX=88, FLASH_COLORS=65536 };
static uint16_t *flash_tables;
static const uint16_t *flash_lut[FLASH_ALPHA_MAX+1];

void amiga_release_flash_luts(void)
{
    ab3d_aligned_free(flash_tables);
    flash_tables=NULL;
    memset(flash_lut,0,sizeof flash_lut);
}

void amiga_prepare_flash_luts(void)
{
    if(flash_tables)return;
    size_t bytes=FLASH_LEVELS*FLASH_COLORS*sizeof *flash_tables;
    if(AvailMem(MEMF_FAST)<bytes+512u*1024)return;
    flash_tables=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,bytes);
    if(!flash_tables)return;
    for(unsigned level=1;level<=FLASH_LEVELS;++level) {
        unsigned alpha=level*FLASH_ALPHA_MAX/FLASH_LEVELS,a=alpha+1,k=256-a;
        uint16_t red[32],green[64],blue[32];
        for(unsigned i=0;i<32;++i) {
            red[i]=amiga_rgb565_order((uint16_t)(((i*k+31*a)>>8)<<11));
            blue[i]=amiga_rgb565_order((uint16_t)((i*k)>>8));
        }
        for(unsigned i=0;i<64;++i)green[i]=amiga_rgb565_order((uint16_t)(((i*k)>>8)<<5));
        uint16_t *table=flash_tables+(level-1)*FLASH_COLORS;
        for(unsigned hi=0;hi<256;++hi) {
            uint16_t b=blue[hi&31];
            unsigned gl=hi>>5;
            for(unsigned lo=0;lo<256;++lo)
                *table++=red[lo>>3]|green[((lo&7)<<3)|gl]|b;
        }
        flash_lut[alpha]=flash_tables+(level-1)*FLASH_COLORS;
    }
    printf("[RTG] Damage flash tables: %lu KiB Fast RAM\n",(unsigned long)(bytes/1024));
    if(amiga_coarse_profile)printf("[RTG MEM] Damage flash tables at %p\n",(void *)flash_tables);
}

static inline const uint16_t *amiga_flash_table(unsigned alpha)
{
    return alpha<=FLASH_ALPHA_MAX?flash_lut[alpha]:NULL;
}

/* Read the raw PC-order RGB565 value as the lookup index. The table result
 * has the same order and exact alpha/channel truncation as blend565. */
static void amiga_copy_flash_pixels(uint16_t *dst,const uint16_t *src,size_t count,const uint16_t *lut)
{
    unsigned index=0;
    while(count) {
        unsigned block=count>65536?65536:(unsigned)count;
        unsigned groups=block/4;
#define FLASH_PIXEL "move.w (%[src])+,%[index]\n\tmove.w (%[lut],%[index].l*2),(%[dst])+\n\t"
        if(groups) {
            --groups;
            __asm__ volatile("1: " FLASH_PIXEL FLASH_PIXEL FLASH_PIXEL FLASH_PIXEL "dbra %[groups],1b"
                : [dst] "+&a"(dst),[src] "+&a"(src),[index] "+&d"(index),[groups] "+&d"(groups)
                : [lut] "a"(lut):"cc","memory");
        }
#undef FLASH_PIXEL
        for(unsigned tail=block&3;tail;--tail)*dst++=lut[*src++];
        count-=block;
    }
}

bool amiga_copy_hit_world(SDL_Renderer *r,const uint16_t *source,int w,int h,
                          const SDL_Rect *dest,unsigned alpha,bool allow_direct,int *direct_canvas)
{
    const uint16_t *lut=amiga_flash_table(alpha);
    if(!lut || !source || dest->x || dest->y || dest->w!=w || dest->h!=h ||
       w!=r->window->width || h!=r->window->height || !amiga_can_borrow_world_canvas(r))return false;
    uint64_t flash_start=amiga_coarse_profile?SDL_GetPerformanceCounter():0;
    if(allow_direct) {
        /* The flash must never become retained world history. The renderer
         * keeps the unmodified source in Fast RAM and overwrites this page. */
        uint16_t *page=amiga_lock_render_page(r->window,NULL);
        if(page) {
            r->saved_count=0;
            r->owned_canvas=r->pixels;
            r->pixels=page;
            r->borrowed_rtg=true;
            *direct_canvas=1;
        }
    }
    amiga_copy_flash_pixels(r->pixels,source,(size_t)w*h,lut);
    if(flash_start)amiga_profile_stage(AMIGA_STAGE_FLASH,flash_start);
    return true;
}

static unsigned renderer_instances;
static void fill_pixels(uint16_t *dst,int count,uint16_t color,unsigned alpha)
{
    if(alpha==255) {
        if(count && ((uintptr_t)dst&2)) {*dst++=color;--count;}
        uint32_t packed=(uint32_t)color<<16|color;
        uint32_t *pairs=(uint32_t *)dst;
        for(int i=0;i<count/2;i++)pairs[i]=packed;
        if(count&1)dst[count-1]=color;
    } else if(bar_blend && count>0 && alpha==24 && color==rgb565(12,12,12)) {
        unsigned left=(unsigned)count-1,index=0;
        __asm__ volatile(
            "1: move.w (%[dst]),%[index]\n\t"
            "move.w (%[lut],%[index].l*2),(%[dst])+\n\t"
            "dbra %[left],1b"
            : [dst] "+&a"(dst),[index] "+&d"(index),[left] "+&d"(left)
            : [lut] "a"(bar_blend) : "cc","memory");
    } else if(count>0 && color==rgb565(255,0,0) && amiga_flash_table(alpha))
        amiga_copy_flash_pixels(dst,dst,count,amiga_flash_table(alpha));
    else for(int i=0;i<count;i++)dst[i]=blend565(dst[i],color,alpha);
}

/* A black overlay scales each RGB565 component independently. Build the
 * tiny component tables once per rectangle rather than multiply every pixel. */
static void dim_pixels(uint16_t *dst,int pitch,int width,int height,unsigned alpha)
{
    uint16_t red[32],green[64],blue[32];
    unsigned keep=255-alpha;
    for(unsigned i=0;i<32;++i) {
        unsigned value=i*keep>>8;
        red[i]=amiga_rgb565_order((uint16_t)(value<<11));
        blue[i]=amiga_rgb565_order((uint16_t)value);
    }
    for(unsigned i=0;i<64;++i)
        green[i]=amiga_rgb565_order((uint16_t)((i*keep>>8)<<5));
    for(int y=0;y<height;++y,dst+=pitch) {
        for(int x=0;x<width;++x) {
            unsigned color=amiga_rgb565_order(dst[x]);
            dst[x]=red[color>>11]|green[(color>>5)&63]|blue[color&31];
        }
    }
}
SDL_Renderer *SDL_CreateRenderer(SDL_Window *window,int index,Uint32 flags)
{
    (void)index;(void)flags;
    if(!window)return NULL;
    SDL_Renderer *r=calloc(1,sizeof *r);
    if(!r){amiga_report_fast_memory_failure("RTG renderer",sizeof *r);return NULL;}
    r->window=window;r->viewport=(SDL_Rect){0,0,window->width,window->height};r->alpha=255;
    r->pixels=ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE,(size_t)window->width*window->height,sizeof *r->pixels);
    if(!r->pixels){amiga_report_fast_memory_failure("RTG display canvas",(size_t)window->width*window->height*2);free(r);return NULL;}
    if(!renderer_instances++ && !bar_blend) {
        for(unsigned src=0;src<64;++src)for(unsigned dst=0;dst<64;++dst) {
            unsigned blended=(src*97+dst*159)>>8;
            bar_blend6[src*64+dst]=blended;
            if(src<32 && dst<32)bar_blend5[src*32+dst]=blended;
        }
        bar_blend=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,65536*sizeof *bar_blend);
        if(bar_blend)for(unsigned i=0;i<65536;++i)bar_blend[i]=blend565((uint16_t)i,rgb565(12,12,12),24);
    }
    return r;
}
void SDL_DestroyRenderer(SDL_Renderer *r)
{
    if(r) {
        amiga_end_world_canvas(r);
        amiga_release_menu_background(r);
        ab3d_aligned_free(r->pixels);
        free(r);
        if(!--renderer_instances) {
            ab3d_aligned_free(bar_blend);
            bar_blend=NULL;
            amiga_release_flash_luts();
        }
    }
}

/* A paused world or dimmed title stays fixed while menu labels change.
 * Retain the native canvas in Fast RAM and release it when leaving the menu. */
bool amiga_save_menu_background(SDL_Renderer *r)
{
    if(!r || r->owned_canvas)return false;
    unsigned count=(unsigned)r->window->width*r->window->height;
    if(!r->menu_background && !r->menu_background_attempted) {
        r->menu_background_attempted=true;
        size_t bytes=(size_t)count*sizeof *r->menu_background;
        if(AvailMem(MEMF_FAST)>=bytes+512u*1024)
            r->menu_background=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,bytes);
    }
    if(!r->menu_background)return false;
    amiga_raster_copy_frame(r->menu_background,r->pixels,count);
    return true;
}

bool amiga_menu_background_ready(SDL_Renderer *r)
{
    return r && r->menu_background && !r->owned_canvas;
}

void amiga_restore_menu_background_rect(SDL_Renderer *r,const SDL_Rect *rect)
{
    if(!amiga_menu_background_ready(r) || !rect)return;
    unsigned pitch=r->window->width;
    SDL_Rect area=intersect(*rect,(SDL_Rect){0,0,(int)pitch,r->window->height});
    if(!area.w || !area.h)return;
    size_t offset=(size_t)area.y*pitch+area.x;
    uint16_t *dst=r->pixels+offset;
    const uint16_t *src=r->menu_background+offset;
    for(int y=0;y<area.h;y++,dst+=pitch,src+=pitch)
        amiga_raster_copy_frame(dst,src,(unsigned)area.w);
}

void amiga_release_menu_background(SDL_Renderer *r)
{
    if(!r)return;
    ab3d_aligned_free(r->menu_background);
    r->menu_background=NULL;
    r->menu_background_attempted=false;
}
int SDL_GetRendererInfo(SDL_Renderer *r,SDL_RendererInfo *info)
{
    if(!r||!info)return -1;
    memset(info,0,sizeof *info);info->name="Amiga RTG";info->flags=SDL_RENDERER_SOFTWARE;
    info->num_texture_formats=1;info->texture_formats[0]=SDL_PIXELFORMAT_ARGB8888;
    info->max_texture_width=8192;info->max_texture_height=8192;return 0;
}
int SDL_GetRendererOutputSize(SDL_Renderer *r,int *w,int *h)
{ if(!r)return -1;SDL_GetWindowSize(r->window,w,h);return 0; }
int SDL_SetRenderDrawBlendMode(SDL_Renderer *r,SDL_BlendMode blend) { if(!r)return -1;r->blend=blend;return 0; }
int SDL_SetRenderDrawColor(SDL_Renderer *r,Uint8 red,Uint8 green,Uint8 blue,Uint8 alpha)
{ if(!r)return -1;r->red=red;r->green=green;r->blue=blue;r->alpha=alpha;return 0; }
int SDL_RenderSetViewport(SDL_Renderer *r,const SDL_Rect *rect)
{ if(!r)return -1;r->viewport=rect?*rect:(SDL_Rect){0,0,r->window->width,r->window->height};return 0; }
int SDL_RenderSetClipRect(SDL_Renderer *r,const SDL_Rect *rect)
{ if(!r)return -1;r->clipped=rect?SDL_TRUE:SDL_FALSE;if(rect)r->clip=*rect;return 0; }
void SDL_RenderGetClipRect(SDL_Renderer *r,SDL_Rect *rect) { if(rect)*rect=r&&r->clipped?r->clip:(SDL_Rect){0}; }
SDL_bool SDL_RenderIsClipEnabled(SDL_Renderer *r) { return r?r->clipped:SDL_FALSE; }
int SDL_RenderClear(SDL_Renderer *r)
{
    if(!r)return -1;
    fill_pixels(r->pixels,r->window->width*r->window->height,rgb565(r->red,r->green,r->blue),255);
    return 0;
}
int SDL_RenderFillRect(SDL_Renderer *r,const SDL_Rect *rect)
{
    if(!r)return -1;
    SDL_Rect a=rect?*rect:(SDL_Rect){0,0,r->viewport.w,r->viewport.h};
    a.x+=r->viewport.x;a.y+=r->viewport.y;a=intersect(a,render_clip(r));
    uint16_t color=rgb565(r->red,r->green,r->blue);unsigned alpha=r->blend==SDL_BLENDMODE_NONE?255:r->alpha;
    int pitch=r->window->width;
    if(!alpha || !a.w || !a.h)return 0;
    if(!color && alpha<255) {
        dim_pixels(r->pixels+(size_t)a.y*pitch+a.x,pitch,a.w,a.h,alpha);
        return 0;
    }
    for(int y=0;y<a.h;y++)fill_pixels(r->pixels+(size_t)(a.y+y)*pitch+a.x,a.w,color,alpha);
    return 0;
}
int SDL_RenderDrawPoint(SDL_Renderer *r,int x,int y)
{ SDL_Rect rect={x,y,1,1};return SDL_RenderFillRect(r,&rect); }
int SDL_RenderDrawLine(SDL_Renderer *r,int x0,int y0,int x1,int y1)
{
    if(!r)return -1;
    SDL_Rect c=render_clip(r);x0+=r->viewport.x;y0+=r->viewport.y;x1+=r->viewport.x;y1+=r->viewport.y;
    int dx=abs(x1-x0),dy=-abs(y1-y0),sx=x0<x1?1:-1,sy=y0<y1?1:-1,err=dx+dy;
    uint16_t color=rgb565(r->red,r->green,r->blue);unsigned alpha=r->blend==SDL_BLENDMODE_NONE?255:r->alpha;
    for(;;) {
        if(x0>=c.x&&x0<c.x+c.w&&y0>=c.y&&y0<c.y+c.h) {
            uint16_t *p=r->pixels+(size_t)y0*r->window->width+x0;*p=blend565(*p,color,alpha);
        }
        if(x0==x1&&y0==y1)break;
        int e=2*err;if(e>=dy){err+=dy;x0+=sx;}if(e<=dx){err+=dx;y0+=sy;}
    }
    return 0;
}
int SDL_RenderDrawRect(SDL_Renderer *r,const SDL_Rect *rect)
{
    SDL_Rect a=rect?*rect:(SDL_Rect){0,0,r->viewport.w,r->viewport.h};
    if(a.w<=0||a.h<=0)return 0;
    SDL_RenderDrawLine(r,a.x,a.y,a.x+a.w-1,a.y);
    SDL_RenderDrawLine(r,a.x,a.y+a.h-1,a.x+a.w-1,a.y+a.h-1);
    SDL_RenderDrawLine(r,a.x,a.y,a.x,a.y+a.h-1);
    return SDL_RenderDrawLine(r,a.x+a.w-1,a.y,a.x+a.w-1,a.y+a.h-1);
}
int SDL_RenderFlush(SDL_Renderer *r) { return r?0:-1; }
void SDL_RenderPresent(SDL_Renderer *r)
{
    if(!r)return;
    bool measure=amiga_profile_active();
    uint64_t then=measure?SDL_GetPerformanceCounter():0;
    amiga_show_pixels(r->window,r->pixels);
    if(measure)amiga_record_present(SDL_GetPerformanceCounter()-then);
}
SDL_Texture *SDL_CreateTexture(SDL_Renderer *r,Uint32 format,int access,int w,int h)
{
    (void)r;
    if(w<=0||h<=0 || (size_t)w*h>SIZE_MAX/2) return NULL;
    if(format!=SDL_PIXELFORMAT_ARGB8888 && format!=SDL_PIXELFORMAT_XRGB4444 && format!=SDL_PIXELFORMAT_ARGB4444)return NULL;
    SDL_Texture *t=calloc(1,sizeof *t);if(!t){amiga_report_fast_memory_failure("RTG texture",sizeof *t);return NULL;}
    t->width=w;t->height=h;t->format=format;t->access=access;t->red=t->green=t->blue=t->alpha=255;
    size_t n=(size_t)w*h;t->pixels=malloc(n*2);t->mask=malloc(n);
    if(!t->pixels||!t->mask){amiga_report_fast_memory_failure("RTG texture pixels",!t->pixels?n*2:n);SDL_DestroyTexture(t);return NULL;}
    return t;
}
void SDL_DestroyTexture(SDL_Texture *t) { if(t){free(t->pixels);free(t->mask);free(t->locked);for(unsigned i=0;i<4;++i){ab3d_aligned_free(t->blits[i].pixels);ab3d_aligned_free(t->blits[i].mask);}free(t);} }
int SDL_UpdateTexture(SDL_Texture *t,const SDL_Rect *rect,const void *pixels,int pitch)
{
    if(!t||!pixels)return -1;
    SDL_Rect a=rect?*rect:(SDL_Rect){0,0,t->width,t->height};
    if(a.x<0||a.y<0||a.x+a.w>t->width||a.y+a.h>t->height)return -1;
    for(unsigned i=0;i<4;++i)t->blits[i].valid=false;
    for(int y=0;y<a.h;y++) {
        uint16_t *out=t->pixels+(size_t)(a.y+y)*t->width+a.x;uint8_t *mask=t->mask+(size_t)(a.y+y)*t->width+a.x;
        if(t->format==SDL_PIXELFORMAT_ARGB8888) {
            const uint32_t *src=(const uint32_t *)((const uint8_t *)pixels+(size_t)y*pitch);
            for(int x=0;x<a.w;x++){uint32_t p=src[x];out[x]=rgb565((p>>16)&255,(p>>8)&255,p&255);mask[x]=p>>24;}
        } else {
            const uint16_t *src=(const uint16_t *)((const uint8_t *)pixels+(size_t)y*pitch);
            for(int x=0;x<a.w;x++){uint16_t p=src[x];out[x]=rgb565(((p>>8)&15)*17,((p>>4)&15)*17,(p&15)*17);mask[x]=t->format==SDL_PIXELFORMAT_ARGB4444?(p>>12)*17:255;}
        }
    }
    return 0;
}
int SDL_LockTexture(SDL_Texture *t,const SDL_Rect *rect,void **pixels,int *pitch)
{
    if(!t||t->locked||!pixels||!pitch)return -1;
    t->lock_rect=rect?*rect:(SDL_Rect){0,0,t->width,t->height};
    t->lock_pitch=t->lock_rect.w*(t->format==SDL_PIXELFORMAT_ARGB8888?4:2);
    t->locked=malloc((size_t)t->lock_rect.h*t->lock_pitch);
    if(!t->locked)return -1;
    *pixels=t->locked;*pitch=t->lock_pitch;return 0;
}
void SDL_UnlockTexture(SDL_Texture *t)
{ if(t&&t->locked){SDL_UpdateTexture(t,&t->lock_rect,t->locked,t->lock_pitch);free(t->locked);t->locked=NULL;} }
int SDL_QueryTexture(SDL_Texture *t,Uint32 *format,int *access,int *w,int *h)
{ if(!t)return -1;if(format)*format=t->format;if(access)*access=t->access;if(w)*w=t->width;if(h)*h=t->height;return 0; }
int SDL_SetTextureBlendMode(SDL_Texture *t,SDL_BlendMode blend) { if(!t)return -1;t->blend=blend;return 0; }
int SDL_SetTextureScaleMode(SDL_Texture *t,SDL_ScaleMode mode) { (void)mode;return t?0:-1; }
int SDL_SetTextureAlphaMod(SDL_Texture *t,Uint8 alpha) { if(!t)return -1;t->alpha=alpha;return 0; }
int SDL_GetTextureAlphaMod(SDL_Texture *t,Uint8 *alpha) { if(!t)return -1;if(alpha)*alpha=t->alpha;return 0; }
int SDL_SetTextureColorMod(SDL_Texture *t,Uint8 r,Uint8 g,Uint8 b) { if(!t)return -1;t->red=r;t->green=g;t->blue=b;return 0; }
int SDL_GetTextureColorMod(SDL_Texture *t,Uint8 *r,Uint8 *g,Uint8 *b) { if(!t)return -1;if(r)*r=t->red;if(g)*g=t->green;if(b)*b=t->blue;return 0; }
/* The gameplay HUD repeatedly scales the same small source rectangles.
 * Keep exact nearest-neighbor samples and effective alpha in Fast RAM. */
static bool amiga_copy_cached_hud(SDL_Renderer *r,SDL_Texture *t,SDL_Rect s,SDL_Rect d)
{
    unsigned count=(unsigned)d.w*d.h;
    Uint32 mods=(Uint32)t->red<<24|(Uint32)t->green<<16|(Uint32)t->blue<<8|t->alpha;
    if(count>2048)return false;
    AmigaHudBlit *blit=NULL;
    for(unsigned i=0;i<4;++i) {
        AmigaHudBlit *candidate=&t->blits[i];
        if(candidate->valid && candidate->width==d.w && candidate->height==d.h &&
           candidate->mods==mods && candidate->blend==t->blend &&
           candidate->source.x==s.x && candidate->source.y==s.y &&
           candidate->source.w==s.w && candidate->source.h==s.h) {
            blit=candidate;
            break;
        }
    }
    if(!blit) {
        blit=&t->blits[t->next_blit++&3];
        blit->valid=false;
        if(count>blit->capacity) {
            ab3d_aligned_free(blit->pixels);ab3d_aligned_free(blit->mask);
            blit->pixels=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,count*2);
            blit->mask=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,count);
            blit->capacity=blit->pixels&&blit->mask?count:0;
            if(!blit->capacity)return false;
        }
        blit->source=s;blit->width=d.w;blit->height=d.h;
        blit->mods=mods;blit->blend=t->blend;blit->opaque=true;
        unsigned step=(unsigned)((s.w<<16)/d.w);
        for(int y=0;y<d.h;++y) {
            unsigned sy=s.y+y*s.h/d.h;
            unsigned u=0;
            for(int x=0;x<d.w;++x,u+=step) {
                unsigned sx=u>>16;if(sx>=(unsigned)s.w)sx=s.w-1;
                unsigned source=sy*t->width+s.x+sx,dest=y*d.w+x;
                unsigned alpha=t->blend==SDL_BLENDMODE_NONE?255:t->mask[source]*t->alpha/255;
                blit->pixels[dest]=modulate(t->pixels[source],t);
                blit->mask[dest]=alpha;
                blit->opaque&=alpha==255;
            }
        }
        blit->valid=true;
    }
    const uint16_t *source=blit->pixels;
    const uint8_t *alpha=blit->mask;
    uint16_t *out=r->pixels+d.y*r->window->width+d.x;
    if(blit->opaque) {
        unsigned pitch=r->window->width;
        for(int y=0;y<d.h;y++,out+=pitch) {
            uint16_t *target=out;
            unsigned words=d.w-1;
            __asm__ volatile("1: move.w (%[source])+,(%[target])+\n\tdbra %[words],1b"
                : [source] "+&a"(source),[target] "+&a"(target),[words] "+&d"(words) : : "cc","memory");
        }
    } else {
        for(int y=0;y<d.h;++y,out+=r->window->width) {
            for(int x=0;x<d.w;++x,++source,++alpha) {
                if(*alpha==255)out[x]=*source;
                else if(*alpha==96)out[x]=amiga_bar_fill_blend(out[x],*source);
                else if(*alpha)out[x]=blend565(out[x],*source,*alpha);
            }
        }
    }
    return true;
}

int SDL_RenderCopy(SDL_Renderer *r,SDL_Texture *t,const SDL_Rect *src,const SDL_Rect *dst)
{
    if(!r||!t)return -1;
    SDL_Rect s=src?*src:(SDL_Rect){0,0,t->width,t->height};
    SDL_Rect d=dst?*dst:(SDL_Rect){0,0,r->viewport.w,r->viewport.h};
    if(s.w<=0||s.h<=0||d.w<=0||d.h<=0||s.x<0||s.y<0||s.x+s.w>t->width||s.y+s.h>t->height)return 0;
    d.x+=r->viewport.x;d.y+=r->viewport.y;
    SDL_Rect c=intersect(d,render_clip(r));
    if(r->owned_canvas && c.x==d.x && c.y==d.y && c.w==d.w && c.h==d.h &&
       amiga_copy_cached_hud(r,t,s,d))return 0;
    bool identity=t->red==255&&t->green==255&&t->blue==255;
    bool opaque=t->blend==SDL_BLENDMODE_NONE&&identity;
    bool full_alpha=t->alpha==255;
    uint32_t step=(uint32_t)((s.w<<16)/d.w);
    for(int y=c.y;y<c.y+c.h;y++) {
        unsigned sy=s.y+(y-d.y)*s.h/d.h;const uint16_t *colors=t->pixels+(size_t)sy*t->width+s.x;
        const uint8_t *mask=t->mask+(size_t)sy*t->width+s.x;
        uint16_t *out=r->pixels+(size_t)y*r->window->width+c.x;
        if(opaque && d.w==s.w) { memcpy(out,colors+c.x-d.x,c.w*2);continue; }
        uint32_t u=(uint32_t)(c.x-d.x)*step;
        for(int x=0;x<c.w;x++,u+=step) {
            unsigned sx=u>>16;if(sx>=(unsigned)s.w)sx=s.w-1;
            unsigned a=t->blend==SDL_BLENDMODE_NONE?255:full_alpha?mask[sx]:mask[sx]*t->alpha/255;
            if(a)out[x]=blend565(out[x],identity?colors[sx]:modulate(colors[sx],t),a);
        }
    }
    return 0;
}
static int edge(int ax,int ay,int bx,int by,int x,int y) { return (bx-ax)*(y-ay)-(by-ay)*(x-ax); }
int SDL_RenderGeometry(SDL_Renderer *r,SDL_Texture *texture,const SDL_Vertex *v,int count,const int *indices,int num_indices)
{
    if(!r||texture)return -1;
    SDL_Rect clip=render_clip(r);
    int n=indices?num_indices:count;
    for(int i=0;i+2<n;i+=3) {
        int x[3],y[3];const SDL_Vertex *a[3];
        for(int j=0;j<3;j++){a[j]=v+(indices?indices[i+j]:i+j);x[j]=(int)a[j]->position.x+r->viewport.x;y[j]=(int)a[j]->position.y+r->viewport.y;}
        int area=edge(x[0],y[0],x[1],y[1],x[2],y[2]);if(!area)continue;
        int left=x[0],top=y[0],right=x[0],bot=y[0];for(int j=1;j<3;j++){if(x[j]<left)left=x[j];if(y[j]<top)top=y[j];if(x[j]>right)right=x[j];if(y[j]>bot)bot=y[j];}
        SDL_Rect c=intersect((SDL_Rect){left,top,right-left+1,bot-top+1},clip);
        uint16_t color=rgb565(a[0]->color.r,a[0]->color.g,a[0]->color.b);
        for(int yy=c.y;yy<c.y+c.h;yy++)for(int xx=c.x;xx<c.x+c.w;xx++) {
            int e0=edge(x[0],y[0],x[1],y[1],xx,yy),e1=edge(x[1],y[1],x[2],y[2],xx,yy),e2=edge(x[2],y[2],x[0],y[0],xx,yy);
            if(area>0?(e0>=0&&e1>=0&&e2>=0):(e0<=0&&e1<=0&&e2<=0)) {
                uint16_t *p=r->pixels+(size_t)yy*r->window->width+xx;*p=blend565(*p,color,a[0]->color.a);
            }
        }
    }
    return 0;
}

/* As in the DOS direct canvas, preserve just the HUD rectangles in the
 * owned canvas and present the completed Fast RAM world image itself.
 * Restore the rectangles after presentation so RENDER_CLEAR=0 retains
 * exactly the same world history, including uncovered and water pixels. */
static void amiga_copy_canvas_rects(SDL_Renderer *r,bool restore)
{
    uint16_t *dst=restore?r->pixels:r->owned_canvas;
    const uint16_t *src=restore?r->owned_canvas:r->pixels;
    unsigned pitch=r->window->width;
    for(unsigned i=0;i<r->saved_count;i++) {
        SDL_Rect area=r->saved_rects[i];
        if(area.w<=0 || area.h<=0)continue;
        size_t offset=(size_t)area.y*pitch+area.x;
        uint16_t *out=dst+offset;
        const uint16_t *in=src+offset;
        unsigned rows=area.h-1;
        unsigned stride=pitch*2;
        if(area.w==6) {
            __asm__ volatile("1: move.l (%[in]),(%[out])\n\t"
                "move.l 4(%[in]),4(%[out])\n\t"
                "move.l 8(%[in]),8(%[out])\n\t"
                "adda.l %[stride],%[in]\n\tadda.l %[stride],%[out]\n\t"
                "dbra %[rows],1b"
                : [in] "+&a"(in),[out] "+&a"(out),[rows] "+&d"(rows)
                : [stride] "a"(stride) : "cc","memory");
        } else {
            for(int y=0;y<area.h;y++,in+=pitch,out+=pitch) {
                const uint16_t *source=in;
                uint16_t *target=out;
                unsigned words=area.w-1;
                __asm__ volatile("1: move.w (%[source])+,(%[target])+\n\tdbra %[words],1b"
                    : [source] "+&a"(source),[target] "+&a"(target),[words] "+&d"(words)
                    : : "cc","memory");
            }
        }
    }
}

bool amiga_can_borrow_world_canvas(SDL_Renderer *r)
{
    return r && !r->owned_canvas && !r->clipped && !r->viewport.x && !r->viewport.y &&
           r->viewport.w==r->window->width && r->viewport.h==r->window->height;
}

bool amiga_begin_world_canvas(SDL_Renderer *r,const uint16_t *source,
                              const SDL_Rect *areas,unsigned count)
{
    if(!amiga_can_borrow_world_canvas(r) || !source || !areas || count>sizeof r->saved_rects/sizeof r->saved_rects[0] || !count)return false;
    SDL_Rect bounds={0,0,r->window->width,r->window->height};
    for(unsigned i=0;i<count;i++)r->saved_rects[i]=intersect(areas[i],bounds);
    r->saved_count=count;
    r->owned_canvas=r->pixels;
    r->pixels=(uint16_t *)(uintptr_t)source;
    r->borrowed_rtg=r->window->render_pixels==source;
    amiga_copy_canvas_rects(r,false);
    return true;
}

void amiga_end_world_canvas(SDL_Renderer *r)
{
    if(!r || !r->owned_canvas)return;
    if(!r->borrowed_rtg) {
        amiga_copy_canvas_rects(r,true);
        r->saved_count=0;
    }
    r->pixels=r->owned_canvas;
    r->owned_canvas=NULL;
    r->borrowed_rtg=false;
}

void amiga_restore_world_canvas(SDL_Renderer *r,uint16_t *destination)
{
    if(!r || !destination || r->owned_canvas || !r->saved_count)return;
    r->owned_canvas=r->pixels;
    r->pixels=destination;
    amiga_copy_canvas_rects(r,true);
    r->pixels=r->owned_canvas;
    r->owned_canvas=NULL;
    r->saved_count=0;
}

/* AB3DI.s original 0RGB color words. Convert directly into the native RTG
 * staging buffer, keeping the table in Fast RAM and one word per pixel. */
void amiga_copy_world(SDL_Renderer *r,const uint16_t *source,int w,int h,const SDL_Rect *dest)
{
    int pitch=r->window->width;
    if(dest->x==0&&dest->y==0&&dest->w==w&&dest->h==h&&w==pitch&&h==r->window->height) {
        amiga_raster_copy_frame(r->pixels,source,(unsigned)w*h);
        return;
    }
    /* Preserve the selected aspect and clear only the border around the 3D view. */
    SDL_Rect a=*dest;
    if(a.x<0||a.y<0||a.x+a.w>pitch||a.y+a.h>r->window->height)return;
    memset(r->pixels,0,(size_t)a.y*pitch*2);
    for(int y=0;y<a.h;y++) {
        uint16_t *row=r->pixels+(size_t)(a.y+y)*pitch;
        memset(row,0,(size_t)a.x*2);
        const uint16_t *src=source+(size_t)(y*h/a.h)*w;
        if(a.w==w)memcpy(row+a.x,src,(size_t)w*sizeof *src);
        else if(a.w==w*2) {
            uint32_t *out=(uint32_t *)(row+a.x);
            for(int x=0;x<w;++x)out[x]=((uint32_t)src[x]<<16)|src[x];
        } else for(int x=0;x<a.w;x++)row[a.x+x]=src[x*w/a.w];
        memset(row+a.x+a.w,0,(size_t)(pitch-a.x-a.w)*2);
    }
    memset(r->pixels+(size_t)(a.y+a.h)*pitch,0,(size_t)(r->window->height-a.y-a.h)*pitch*2);
}
