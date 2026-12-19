/* Synchronous DOS UI primitives: SDL fills/blits on the native VESA surface. */
#include <SDL3/SDL.h>
#include "ui_dos.h"
#include "video_dos.h"
#include "native_automap.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#ifdef AB3D_DOS_INDEXED
#include "palette_dos.h"
#endif

#ifdef AB3D_NATIVE_RGB565
extern bool Ab3dDos_BeginCanvas(SDL_Window *window,SDL_Surface *source,void **backup);
extern void Ab3dDos_EndCanvas(SDL_Window *window);
extern bool Ab3dDos_MaterializeCanvas(SDL_Window *window);
extern void Ab3dDos_DiscardCanvasReadback(void);

void dos_ui_materialize_canvas(DosUiRenderer *r)
{
    if(!r || !r->canvas_surface_stale || r->window_pixels)return;
    if(!Ab3dDos_MaterializeCanvas(r->window)) {
        fprintf(stderr,"DOS canvas readback failed: %s\n",SDL_GetError());exit(1);
    }
    r->canvas_surface_stale=false;
}

void dos_ui_discard_canvas_readback(DosUiRenderer *r)
{
    if(!r || !r->canvas_surface_stale)return;
    r->canvas_surface_stale=false;
    Ab3dDos_DiscardCanvasReadback();
}

/* The two native allocations have the same word/dword alignment and pitch.
 * Select the leading/trailing word once, then retain both row pointers and
 * stride in registers throughout the rectangle. */
__attribute__((always_inline)) static inline
void copy_native_rectangle(void *destination,const void *source,unsigned pixels,
                            unsigned rows,unsigned pitch)
{
    if(!pixels || !rows)return;
    unsigned head=((uintptr_t)source&2)!=0;
    if (pixels == 10) {
        /* Both side bars use ten-word rows. Straight longword transfers
         * avoid the REP startup cost on every short strided row. */
        Uint8 *out = destination;
        const Uint8 *in = source;
        if (head) {
            for (unsigned y = 0; y < rows; y++, out += pitch, in += pitch) {
                memcpy(out, in, 2);
                memcpy(out + 2, in + 2, 16);
                memcpy(out + 18, in + 18, 2);
            }
        } else {
            for (unsigned y = 0; y < rows; y++, out += pitch, in += pitch)
                memcpy(out, in, 20);
        }
        return;
    }
    unsigned pairs=(pixels-head)/2,tail=(pixels-head)&1,skip=pitch-pixels*2;
#define COPY_RECTANGLE(HEAD,TAIL) \
    __asm__ volatile("1:\n\t" HEAD \
                     "movl %%ebx, %%ecx\n\t" \
                     "rep movsl\n\t" TAIL \
                     "addl %[skip], %%esi\n\t" \
                     "addl %[skip], %%edi\n\t" \
                     "decl %%edx\n\t" \
                     "jnz 1b" \
                     : "+&D"(destination), "+&S"(source), "+&d"(rows) \
                     : "b"(pairs), [skip] "r"(skip) : "ecx", "cc", "memory")
    if(head) {
        if(tail)COPY_RECTANGLE("movsw\n\t","movsw\n\t");
        else COPY_RECTANGLE("movsw\n\t","");
    } else {
        if(tail)COPY_RECTANGLE("","movsw\n\t");
        else COPY_RECTANGLE("","");
    }
#undef COPY_RECTANGLE
}

void dos_ui_check_canvas_copy(void)
{
    _Alignas(16) Uint16 source[8*64],actual[8*64],expected[8*64];
    static const unsigned widths[]={0,1,2,3,4,7,8,9,10,15,16,31};
    static const unsigned heights[]={0,1,2,4};
    for(unsigned i=0;i<8*64;i++)source[i]=(Uint16)(i*131+17);
    unsigned checked=0;
    for(unsigned x=0;x<4;x++)for(unsigned w=0;w<12;w++)for(unsigned h=0;h<4;h++) {
        memset(actual,0xa5,sizeof(actual));memcpy(expected,actual,sizeof(actual));
        unsigned start=64+x;
        for(unsigned row=0;row<heights[h];row++)
            memcpy(expected+start+row*64,source+start+row*64,widths[w]*2);
        copy_native_rectangle(actual+start,source+start,widths[w],heights[h],128);
        if(memcmp(actual,expected,sizeof(actual))) {
            fprintf(stderr,"DOS strided copy differs at x=%u width=%u height=%u\n",x,widths[w],heights[h]);exit(1);
        }
        checked++;
    }
    printf("[DOSCHECK] %u strided rectangle copies retain word alignment, odd sizes and row guards\n",checked);
}

static void copy_canvas_rects(DosUiRenderer *r,bool restore)
{
    SDL_Surface *s=r->surface;
    Uint8 *destination=restore?s->pixels:r->window_pixels;
    const Uint8 *source=restore?r->window_pixels:s->pixels;
    for(int n=0;n<r->saved_count;n++) {
        SDL_Rect a=r->saved_rects[n];
        int offset=a.y*s->pitch+a.x*2;
        copy_native_rectangle(destination+offset,source+offset,a.w,a.h,s->pitch);
    }
}

bool dos_ui_prepare_canvas(DosUiRenderer *r,const SDL_Rect *rects,int count)
{
    if(!r || r->window_pixels || !rects || count<1 ||
       count>(int)(sizeof r->saved_rects/sizeof r->saved_rects[0]))return false;
    r->saved_count=0;
    SDL_Rect bounds={0,0,r->surface->w,r->surface->h};
    for(int n=0;n<count;n++)
        if(!SDL_GetRectIntersection(&rects[n],&bounds,&r->saved_rects[n]))return false;
    r->saved_count=count;
    return true;
}

bool dos_ui_begin_canvas(DosUiRenderer *r,SDL_Surface *source)
{
    SDL_Rect clip;
    if(!r || r->window_pixels || !source || r->saved_count<1 ||
       r->saved_count>(int)(sizeof r->saved_rects/sizeof r->saved_rects[0]) ||
       r->viewport.x || r->viewport.y || r->viewport.w!=source->w || r->viewport.h!=source->h ||
       !SDL_GetSurfaceClipRect(r->surface,&clip) || clip.x || clip.y ||
       clip.w!=source->w || clip.h!=source->h)return false;
    if(!Ab3dDos_BeginCanvas(r->window,source,&r->window_pixels))return false;
    copy_canvas_rects(r,false);
    return true;
}

void dos_ui_restore_canvas(DosUiRenderer *r)
{
    if(!r || !r->window_pixels)return;
    copy_canvas_rects(r,true);
    Ab3dDos_EndCanvas(r->window);
    r->window_pixels=NULL;
    r->canvas_surface_stale=true;
}
#endif

DosUiRenderer *dos_ui_create_renderer(SDL_Window *window)
{
    SDL_Surface *s=SDL_GetWindowSurface(window);
    if(!s)return NULL; /* Preserve the backend's allocation or video error. */
    if(
#ifdef AB3D_DOS_INDEXED
       s->format!=SDL_PIXELFORMAT_INDEX8
#else
       dos_video_color_rank(s->format)<0
#endif
       ){SDL_SetError("DOS UI requires native pixel format");return NULL;}
    DosUiRenderer *r=calloc(1,sizeof(*r));if(!r){SDL_OutOfMemory();return NULL;}
    r->window=window;r->surface=s;r->viewport=(SDL_Rect){0,0,s->w,s->h};return r;
}
void dos_ui_destroy_renderer(DosUiRenderer *r){
#ifdef AB3D_NATIVE_RGB565
    dos_ui_restore_canvas(r);
#endif
    free(r);
}
static bool apply_clip(DosUiRenderer *r)
{
    SDL_Rect a=r->viewport;
    if(r->clipped){SDL_Rect b=r->clip;b.x+=a.x;b.y+=a.y;
        if(!SDL_GetRectIntersection(&a,&b,&a))a=(SDL_Rect){0,0,0,0};}
    SDL_SetSurfaceClipRect(r->surface,&a);return true;
}
bool dos_ui_viewport(DosUiRenderer *r,const SDL_Rect *rect)
{if(!r)return SDL_SetError("Missing DOS renderer");r->viewport=rect?*rect:(SDL_Rect){0,0,r->surface->w,r->surface->h};return apply_clip(r);}
bool dos_ui_clip(DosUiRenderer *r,const SDL_Rect *rect)
{if(!r)return SDL_SetError("Missing DOS renderer");r->clipped=rect!=NULL;if(rect)r->clip=*rect;return apply_clip(r);}
int dos_ui_color(DosUiRenderer *r,Uint8 red,Uint8 green,Uint8 blue,Uint8 alpha)
{if(!r || alpha!=255){SDL_SetError("DOS UI colors must be opaque");return -1;}
#ifdef AB3D_DOS_INDEXED
 r->color=dos_c12_to_index[((red>>4)<<8)|((green>>4)<<4)|(blue>>4)];
#else
 r->color=dos_video_color(r->surface->format,red,green,blue);
#endif
 return 0;}
int dos_ui_fill(DosUiRenderer *r,const SDL_Rect *rect)
{if(!r)return -1;
#ifdef AB3D_NATIVE_RGB565
 dos_ui_materialize_canvas(r);
#endif
 SDL_Rect a=rect?*rect:(SDL_Rect){0,0,r->viewport.w,r->viewport.h};
 a.x+=r->viewport.x;a.y+=r->viewport.y;
#ifdef AB3D_NATIVE_RGB565
 if(a.w==1 && a.h==1 && r->surface->pixels && !SDL_MUSTLOCK(r->surface) && !(r->surface->flags&SDL_SURFACE_LOCKED)) {
     SDL_Rect clip;
     if(SDL_GetSurfaceClipRect(r->surface,&clip)) {
         if(a.x>=clip.x && a.x<clip.x+clip.w && a.y>=clip.y && a.y<clip.y+clip.h) {
             Uint8 *row=(Uint8 *)r->surface->pixels+a.y*r->surface->pitch;
             ((Uint16 *)row)[a.x]=r->color;
         }
         return 0;
     }
 }
#endif
 return SDL_FillSurfaceRect(r->surface,&a,r->color)?0:-1;}
int dos_ui_fill_rects(DosUiRenderer *r,const SDL_Rect *rects,int count)
{
    if (!r || !rects || count < 0) return -1;
#ifdef AB3D_NATIVE_RGB565
    dos_ui_materialize_canvas(r);
#endif
    SDL_Surface *surface = r->surface;
    SDL_Rect clip;
    bool direct = surface->pixels && !SDL_MUSTLOCK(surface) &&
                  !(surface->flags & SDL_SURFACE_LOCKED) && SDL_GetSurfaceClipRect(surface, &clip);
    for (int i = 0; i < count; i++) {
        SDL_Rect a = rects[i];
        a.x += r->viewport.x;
        a.y += r->viewport.y;
        if (direct && a.w == 1 && a.h == 1) {
            if (a.x >= clip.x && a.x < clip.x + clip.w && a.y >= clip.y && a.y < clip.y + clip.h) {
                Uint8 *row = (Uint8 *)surface->pixels + a.y * surface->pitch;
#ifdef AB3D_DOS_INDEXED
                row[a.x] = (Uint8)r->color;
#else
                ((Uint16 *)row)[a.x] = r->color;
#endif
            }
        } else if (!SDL_FillSurfaceRect(surface, &a, r->color)) return -1;
    }
    return 0;
}
int dos_ui_clear(DosUiRenderer *r)
{if(!r)return -1;
#ifdef AB3D_NATIVE_RGB565
 dos_ui_materialize_canvas(r);
#endif
 SDL_SetSurfaceClipRect(r->surface,NULL);bool ok=SDL_FillSurfaceRect(r->surface,NULL,r->color);apply_clip(r);return ok?0:-1;}
int dos_ui_line(DosUiRenderer *r,int x0,int y0,int x1,int y1)
{
    if(!r)return -1;
#ifdef AB3D_NATIVE_RGB565
    dos_ui_materialize_canvas(r);
#endif
    SDL_Surface *surface=r->surface;SDL_Rect clip;
    if(!SDL_GetSurfaceClipRect(surface,&clip) || !SDL_LockSurface(surface))return -1;
    x0+=r->viewport.x;x1+=r->viewport.x;y0+=r->viewport.y;y1+=r->viewport.y;
    int dx=abs(x1-x0),dy=-abs(y1-y0),sx=x0<x1?1:-1,sy=y0<y1?1:-1,e=dx+dy;
    /* Same Bresenham pixels as the solid fill path, with one SDL lock per line. */
    for(;;) {
        if(x0>=clip.x && x0<clip.x+clip.w && y0>=clip.y && y0<clip.y+clip.h) {
#ifdef AB3D_DOS_INDEXED
            *((Uint8 *)surface->pixels+y0*surface->pitch+x0)=(Uint8)r->color;
#else
            *(Uint16 *)((Uint8 *)surface->pixels+y0*surface->pitch+x0*2)=r->color;
#endif
        }
        if(x0==x1 && y0==y1)break;
        int twice=e*2;if(twice>=dy){e+=dy;x0+=sx;}if(twice<=dx){e+=dx;y0+=sy;}
    }
    SDL_UnlockSurface(surface);return 0;
}

static void dos_map_line(RendererPixel *pixels,int pitch,NativeMapClip clip,
                         int x0,int y0,int x1,int y1,RendererPixel color)
{
    NativeMapLine line;
    if (!native_map_line_begin(&line,x0,y0,x1,y1,clip,pitch)) return;
    if (!line.dx) {
        for (int i=-line.dy;i>=0;i--,line.offset+=line.row_step) pixels[line.offset]=color;
    } else if (!line.dy) {
        for (int i=line.dx;i>=0;i--,line.offset+=line.sx) pixels[line.offset]=color;
    } else {
        do { pixels[line.offset]=color; } while (native_map_line_next(&line));
    }
}

int dos_ui_draw_automap(DosUiRenderer *r,const SDL_Rect *view,int count,
                       const int *x0,const int *y0,const int *x1,const int *y1,const uint16_t *colors)
{
    if (!r || !view || count < 0) return -1;
#ifdef AB3D_NATIVE_RGB565
    dos_ui_materialize_canvas(r);
#endif
    SDL_Rect dest = *view, surface_clip, area;
    dest.x += r->viewport.x;
    dest.y += r->viewport.y;
    SDL_Surface *surface = r->surface;
    if (!SDL_GetSurfaceClipRect(surface,&surface_clip)) return -1;
    if (!SDL_GetRectIntersection(&dest,&surface_clip,&area)) return 0;
    if (!SDL_LockSurface(surface)) return -1;
    NativeMapClip clip = {area.x,area.y,area.x+area.w-1,area.y+area.h-1};
    RendererPixel palette[MAP_PEN_COUNT];
    for (unsigned p=MAP_SHADOW;p<MAP_PEN_COUNT;p++) {
        unsigned c=native_map_colors[p];
#ifdef AB3D_DOS_INDEXED
        palette[p]=dos_c12_to_index[c];
#else
        palette[p]=dos_video_color(surface->format,(c>>8)*17,((c>>4)&15)*17,(c&15)*17);
#endif
    }
    RendererPixel *pixels=surface->pixels;
    int pitch=surface->pitch/sizeof *pixels;
    /* Lock once for the entire map. Paint the single-pixel shadows first,
     * then the ordered foreground pens so doors and the player stay clear. */
    for (int i=0;i<count;i++) {
        if (!native_map_has_shadow(native_map_pen(colors[i]))) continue;
        int a=x0[i]+dest.x,b=y0[i]+dest.y,c=x1[i]+dest.x,d=y1[i]+dest.y;
        native_map_shadow(&a,&b,&c,&d);
        dos_map_line(pixels,pitch,clip,a,b,c,d,palette[MAP_SHADOW]);
    }
    for (unsigned pen=MAP_INTERNAL;pen<MAP_PEN_COUNT;pen++) {
        for (int i=0;i<count;i++) {
            if (native_map_pen(colors[i])!=pen) continue;
            dos_map_line(pixels,pitch,clip,x0[i]+dest.x,y0[i]+dest.y,
                         x1[i]+dest.x,y1[i]+dest.y,palette[pen]);
        }
    }
    SDL_UnlockSurface(surface);
    return 0;
}

int dos_ui_outline(DosUiRenderer *r,const SDL_Rect *rect)
{
    if(!r)return -1;SDL_Rect a=rect?*rect:(SDL_Rect){0,0,r->viewport.w,r->viewport.h};
    if(a.w<1 || a.h<1)return 0;
    return dos_ui_line(r,a.x,a.y,a.x+a.w-1,a.y) || dos_ui_line(r,a.x,a.y+a.h-1,a.x+a.w-1,a.y+a.h-1) ||
           dos_ui_line(r,a.x,a.y,a.x,a.y+a.h-1) || dos_ui_line(r,a.x+a.w-1,a.y,a.x+a.w-1,a.y+a.h-1)?-1:0;
}
/* Blend hit flashes and the port's control_loop.c outcome fades on the
 * presentation surface. Water history and repeated presentation must always
 * start from the untinted renderer image. */
bool dos_ui_tint(DosUiRenderer *r,const SDL_Rect *rect,Uint8 target_red,Uint8 target_green,Uint8 target_blue,unsigned alpha)
{
    if(!r || !rect || alpha>255)return SDL_SetError("Invalid DOS tint target/opacity");
    if(!alpha)return true;
#ifdef AB3D_NATIVE_RGB565
    if(r->window_pixels)return SDL_SetError("DOS tint requires an independent presentation surface");
    dos_ui_materialize_canvas(r);
#endif
    SDL_Surface *surface=r->surface;
    SDL_Rect clip,area;
    if(!SDL_GetSurfaceClipRect(surface,&clip))return false;
    if(!SDL_GetRectIntersection(rect,&clip,&area))return true;
    Uint32 rgba=((Uint32)target_red<<24)|((Uint32)target_green<<16)|((Uint32)target_blue<<8)|alpha;
    static Uint32 prepared_rgba;
#ifdef AB3D_DOS_INDEXED
    static Uint8 tint[256];
    static unsigned prepared_epoch;
    if(prepared_rgba!=rgba || prepared_epoch!=dos_palette_epoch) {
        for(unsigned i=0;i<256;i++) {
            unsigned c=dos_index_to_c12[i];
            unsigned red=((((c>>8)&15)*17*(255-alpha)+target_red*alpha+127)/255)>>4;
            unsigned green=((((c>>4)&15)*17*(255-alpha)+target_green*alpha+127)/255)>>4;
            unsigned blue=(((c&15)*17*(255-alpha)+target_blue*alpha+127)/255)>>4;
            tint[i]=dos_c12_to_index[(red<<8)|(green<<4)|blue];
        }
        prepared_epoch=dos_palette_epoch;prepared_rgba=rgba;
    }
#else
    static Uint16 red[32],green[64],blue[32];
    static SDL_PixelFormat prepared_format;
    unsigned rshift=11,gshift=5,rmask=31,gmask=63,bmask=31;
    unsigned rloss=3,gloss=2,bloss=3;
    if(surface->format==SDL_PIXELFORMAT_XRGB1555){rshift=10;gmask=31;gloss=3;}
    else if(surface->format==SDL_PIXELFORMAT_XRGB4444) {
        rshift=8;gshift=4;rmask=gmask=bmask=15;rloss=gloss=bloss=4;
    }
    if(prepared_rgba!=rgba || prepared_format!=surface->format) {
        for(unsigned i=0;i<=rmask;i++) {
            red[i]=(Uint16)(((i*(255-alpha)+(target_red>>rloss)*alpha+127)/255)<<rshift);
            blue[i]=(Uint16)((i*(255-alpha)+(target_blue>>bloss)*alpha+127)/255);
        }
        for(unsigned i=0;i<=gmask;i++)green[i]=(Uint16)(((i*(255-alpha)+(target_green>>gloss)*alpha+127)/255)<<gshift);
        prepared_rgba=rgba;prepared_format=surface->format;
    }
#endif
    if(!SDL_LockSurface(surface))return false;
    for(int y=area.y;y<area.y+area.h;y++) {
#ifdef AB3D_DOS_INDEXED
        Uint8 *pixels=(Uint8 *)surface->pixels+y*surface->pitch+area.x;
        for(int x=0;x<area.w;x++)pixels[x]=tint[pixels[x]];
#else
        Uint16 *pixels=(Uint16 *)((Uint8 *)surface->pixels+y*surface->pitch)+area.x;
        if(surface->format==SDL_PIXELFORMAT_RGB565)for(int x=0;x<area.w;x++) {
            unsigned c=pixels[x];pixels[x]=red[c>>11]|green[(c>>5)&63]|blue[c&31];
        } else for(int x=0;x<area.w;x++) {
            unsigned c=pixels[x];pixels[x]=red[(c>>rshift)&rmask]|green[(c>>gshift)&gmask]|blue[c&bmask];
        }
#endif
    }
    SDL_UnlockSurface(surface);return true;
}

bool dos_ui_present(DosUiRenderer *r){
#ifdef AB3D_NATIVE_RGB565
    dos_ui_materialize_canvas(r);
#endif
    return r && SDL_UpdateWindowSurface(r->window);
}
SDL_Surface *dos_ui_readback(DosUiRenderer *r,const SDL_Rect *rect)
{
    if(!r)return NULL;
#ifdef AB3D_NATIVE_RGB565
    dos_ui_materialize_canvas(r);
#endif
    SDL_Rect a=rect?*rect:(SDL_Rect){0,0,r->surface->w,r->surface->h};
    SDL_Surface *copy=SDL_CreateSurface(a.w,a.h,SDL_PIXELFORMAT_RGB565);
    if(copy && !SDL_BlitSurface(r->surface,&a,copy,NULL)){SDL_DestroySurface(copy);return NULL;}return copy;
}
