/* UI pixels are converted once at upload, then copied as native opaque RGB565
 * runs. Alpha is only an on/off cutout mask; disabled items use cached grey. */
#include "logging.h"
#include <SDL3/SDL.h>
#include "ui_dos.h"
#include "video_dos.h"
#include "platform_dos.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef AB3D_DOS_INDEXED
#include "palette_dos.h"
static void release_indexed(DosUiImage *i)
{
    SDL_DestroySurface(i->indexed_normal);i->indexed_normal=NULL;
    SDL_DestroySurface(i->indexed_grey);i->indexed_grey=NULL;
    if(i->indexed_strips)for(int n=0;n<i->strip_count;n++)SDL_DestroySurface(i->indexed_strips[n]);
    free(i->indexed_strips);i->indexed_strips=NULL;
}
static void refresh_indexed(DosUiImage *i)
{if(i->palette_epoch!=dos_palette_epoch){release_indexed(i);i->palette_epoch=dos_palette_epoch;}}
#endif

static DosUiImage *images;
static SDL_Palette *grey_palette;
static bool hud_blits_enabled;

typedef struct {
    Uint16 offset,color;
} DosHudPixel;

typedef struct DosHudBlit {
    SDL_Rect area;
    int pitch;
    unsigned capacity,count;
    DosHudPixel *pixels;
    bool valid,grey;
#ifdef AB3D_DOS_INDEXED
    unsigned palette_epoch;
#endif
} DosHudBlit;

static void ui_fail(const char *operation)
{
    ab3d_fatal("fatal: DOS UI %s: %s", operation, SDL_GetError());
}

static Uint16 rgb565(Uint8 r, Uint8 g, Uint8 b)
{
    return (Uint16)(((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3));
}

DosUiImage *dos_ui_create_image(int width,int height,SDL_TextureAccess access)
{
    DosUiImage *i=calloc(1,sizeof(*i));
    if(!i){SDL_OutOfMemory();return NULL;}
    i->normal=SDL_CreateSurface(width,height,SDL_PIXELFORMAT_RGB565);
    if(!i->normal){free(i);return NULL;}
    i->width=width;i->height=height;
    i->alpha=i->red=i->green=i->blue=255;i->access=access;
    i->next=images;images=i;return i;
}

/* Native title rows occupy separate small allocations. Returning to the menu
 * must not require a contiguous 160 KiB hole in the level-loading heap. */
DosUiImage *dos_ui_create_striped_image(int width,int height)
{
    DosUiImage *i=calloc(1,sizeof(*i));if(!i){SDL_OutOfMemory();return NULL;}
    i->width=width;i->height=height;i->strip_count=(height+15)/16;
    i->alpha=i->red=i->green=i->blue=255;i->access=SDL_TEXTUREACCESS_STATIC;
    i->next=images;images=i;
    i->strips=calloc((size_t)i->strip_count,sizeof(*i->strips));
    if(!i->strips){dos_ui_texture_destroy(i);SDL_OutOfMemory();return NULL;}
    for(int n=0;n<i->strip_count;n++) {
        int rows=SDL_min(16,height-n*16);
        i->strips[n]=SDL_CreateSurface(width,rows,SDL_PIXELFORMAT_RGB565);
        if(!i->strips[n] || !SDL_FillSurfaceRect(i->strips[n],NULL,0) ||
           !SDL_SetSurfaceBlendMode(i->strips[n],SDL_BLENDMODE_NONE)) {
            dos_ui_texture_destroy(i);return NULL;
        }
    }
    return i;
}

void dos_ui_texture_destroy(DosUiImage *texture)
{
    DosUiImage **link = &images;
    while (*link) {
        DosUiImage *i = *link;
        if (i == texture) {
            *link = i->next;
#ifdef AB3D_DOS_INDEXED
            release_indexed(i);
#endif
            SDL_DestroySurface(i->normal);
            SDL_DestroySurface(i->grey);
            if (i->hud_blits)
                for (unsigned n = 0; n < i->hud_blit_count; n++) free(i->hud_blits[n].pixels);
            free(i->hud_blits);
            if(i->strips)for(int n=0;n<i->strip_count;n++)SDL_DestroySurface(i->strips[n]);
            free(i->strips);free(i);
            if(!images){SDL_DestroyPalette(grey_palette);grey_palette=NULL;}
            return;
        }
        link = &i->next;
    }
}

void dos_ui_texture_upload(DosUiImage *image, const SDL_Rect *rect, const void *pixels, int pitch)
{
#ifdef AB3D_DOS_INDEXED
    if(image)release_indexed(image);
#endif
    SDL_Surface *src = image?image->normal:NULL;
    if (!src || src->format!=SDL_PIXELFORMAT_RGB565) ui_fail("native texture surface");
    if(rect || !pixels || pitch<src->w*4)ui_fail("expected full ARGB8888 UI upload");
    SDL_DestroySurface(image->grey);image->grey=NULL;
    if (image->hud_blits)
        for (unsigned n = 0; n < image->hud_blit_count; n++) image->hud_blits[n].valid = false;
    if (!SDL_LockSurface(src)) ui_fail("upload lock");
    if(!SDL_SetSurfaceColorKey(src,false,0))ui_fail("reset mask");
    unsigned char used[65536 / 8] = {0};
    bool masked = false;
    for (int y = 0; y < src->h; y++) {
        const Uint32 *in = (const Uint32 *)((const Uint8 *)pixels + y * pitch);
        Uint16 *out = (Uint16 *)((Uint8 *)image->normal->pixels + y * image->normal->pitch);
        for (int x = 0; x < src->w; x++) {
            Uint8 r=in[x]>>16,g=in[x]>>8,b=in[x],a=in[x]>>24;
            Uint16 color = rgb565(r, g, b);
            out[x] = color;
            if (a) used[color >> 3] |= (1u << (color & 7));
            else masked = true;
        }
    }
    if (masked) {
        unsigned key;
        for (key = 1; key < 65536 && (used[key >> 3] & (1u << (key & 7))); key++);
        if (key == 65536) {
            if (used[0] & 1) ui_fail("no unused mask color");
            key = 0;
        }
        for (int y = 0; y < src->h; y++) {
            const Uint32 *in = (const Uint32 *)((const Uint8 *)pixels + y * pitch);
            Uint16 *out = (Uint16 *)((Uint8 *)image->normal->pixels + y * image->normal->pitch);
            for (int x = 0; x < src->w; x++) {
                Uint8 a=in[x]>>24;
                if (!a) out[x] = (Uint16)key;
            }
        }
        if (!SDL_SetSurfaceColorKey(image->normal, true, key)) ui_fail("mask");
    }
    SDL_UnlockSurface(src);
    /* The pinned SDL retains its bitmap alongside the RLE copy. Keep only
     * one resident image so live scenes leave room for UI cache creation. */
    if (!SDL_SetSurfaceBlendMode(image->normal, SDL_BLENDMODE_NONE) ||
        !SDL_SetSurfaceRLE(image->normal, false)) ui_fail("opaque cache");
}

SDL_Surface *dos_ui_prepare_grey_image(DosUiImage *image)
{
    if (image->grey) return image->grey;
    SDL_Surface *src = image->normal;
    if (!SDL_LockSurface(src)) ui_fail("grey source lock");
    /* The existing dim transform produces values 0..170. An exact grey
     * palette needs one byte per pixel, plus a separate cutout index 255. */
    image->grey = SDL_CreateSurface(src->w, src->h, SDL_PIXELFORMAT_INDEX8);
    if(!image->grey)ui_fail("grey bitmap allocation");
    if(!grey_palette) {
        grey_palette=SDL_CreatePalette(256);
        SDL_Color colors[256];
        for(unsigned i=0;i<256;i++)colors[i]=(SDL_Color){i,i,i,255};
        if(!grey_palette || !SDL_SetPaletteColors(grey_palette,colors,0,256))ui_fail("grey palette allocation");
    }
    if(!SDL_SetSurfacePalette(image->grey,grey_palette))ui_fail("grey palette attachment");
    Uint32 key;
    bool masked = SDL_SurfaceHasColorKey(src);
    if (masked && !SDL_GetSurfaceColorKey(src, &key)) ui_fail("grey mask");
    for (int y = 0; y < src->h; y++) {
        const Uint16 *in = (const Uint16 *)((const Uint8 *)src->pixels + y * src->pitch);
        Uint8 *out = (Uint8 *)image->grey->pixels + y * image->grey->pitch;
        for (int x = 0; x < src->w; x++) {
            Uint16 c = in[x];
            if (masked && c == key) { out[x] = 255; continue; }
            unsigned r = (c >> 11) * 255 / 31;
            unsigned g = ((c >> 5) & 63) * 255 / 63;
            unsigned b = (c & 31) * 255 / 31;
            unsigned value = SDL_max(r, SDL_max(g, b)) * 2 / 3;
            out[x] = (Uint8)value;
        }
    }
    SDL_UnlockSurface(src);
    if ((masked && !SDL_SetSurfaceColorKey(image->grey, true, 255)) ||
        !SDL_SetSurfaceBlendMode(image->grey, SDL_BLENDMODE_NONE)) ui_fail("opaque grey cache");
    return image->grey;
}

void dos_ui_mark_hud_image(DosUiImage *image,unsigned slots)
{
    image->hud = true;
    if (slots && !image->hud_blits) image->hud_blit_count = slots;
}

void dos_ui_enable_hud_blits(void)
{
    hud_blits_enabled = true;
}

/* The 4 MB target must be able to grow its discovered map and load any
 * level. Release the optional duplicate samples before competing for memory. */
bool dos_ui_release_hud_blits(void)
{
    if (!hud_blits_enabled) return false;
    hud_blits_enabled = false;
    bool released = false;
    for (DosUiImage *image = images; image; image = image->next) {
        if (!image->hud_blits) continue;
        for (unsigned n = 0; n < image->hud_blit_count; n++)
            free(image->hud_blits[n].pixels);
        free(image->hud_blits);
        image->hud_blits = NULL;
        released = true;
    }
    return released;
}

static SDL_Surface *dos_ui_image_pixels(DosUiImage *image, bool grey)
{
    SDL_Surface *pixels = grey ? dos_ui_prepare_grey_image(image) : image->normal;
#ifdef AB3D_DOS_INDEXED
    refresh_indexed(image);
    SDL_Surface **native = grey ? &image->indexed_grey : &image->indexed_normal;
    if (!*native) {
        *native = dos_palette_convert(pixels);
        /* HUD images are tiny, so direct native copies avoid the RLE setup
         * and SDL surface blit dispatch for every digit and key. */
        if (image->hud && !SDL_SetSurfaceRLE(*native, false)) ui_fail("HUD native cache");
    }
    pixels = *native;
#endif
    return pixels;
}

static DosHudBlit *dos_ui_hud_blit(DosUiImage *image,SDL_Rect area,int pitch,bool grey,unsigned slot)
{
    if (!hud_blits_enabled || slot >= image->hud_blit_count || area.w <= 0 || area.h <= 0 || area.x < 0 || area.y < 0 ||
        area.x+area.w > image->width || area.y+area.h > image->height) return NULL;
#ifdef AB3D_DOS_INDEXED
    enum { PIXEL_BYTES = 1 };
#else
    enum { PIXEL_BYTES = 2 };
#endif
    if ((unsigned)(area.h-1)*pitch + (area.w-1)*PIXEL_BYTES > UINT16_MAX) return NULL;
    if (!image->hud_blits) {
        image->hud_blits = calloc(image->hud_blit_count,sizeof *image->hud_blits);
        if (!image->hud_blits) {
            dos_ui_release_hud_blits();
            return NULL;
        }
    }
    DosHudBlit *blit = &image->hud_blits[slot];
    if (blit->valid && blit->pitch == pitch && blit->grey == grey &&
        blit->area.x == area.x && blit->area.y == area.y && blit->area.w == area.w && blit->area.h == area.h
#ifdef AB3D_DOS_INDEXED
        && blit->palette_epoch == dos_palette_epoch
#endif
        ) return blit;

    SDL_Surface *source = dos_ui_image_pixels(image,grey);
    Uint32 key = 0;
    bool masked = SDL_SurfaceHasColorKey(source);
    if (masked && !SDL_GetSurfaceColorKey(source,&key)) ui_fail("HUD sample mask");
    if (!SDL_LockSurface(source)) ui_fail("HUD sample lock");
    bool bytes = source->format == SDL_PIXELFORMAT_INDEX8;
    unsigned count = 0;
    for (int y = 0; y < area.h; y++) {
        const Uint8 *row = (const Uint8 *)source->pixels + (area.y+y)*source->pitch;
        for (int x = area.x; x < area.x+area.w; x++) {
            unsigned pixel = bytes ? row[x] : ((const Uint16 *)row)[x];
            count += !masked || pixel != key;
        }
    }
    blit->valid = false;
    if (count > blit->capacity) {
        DosHudPixel *pixels = realloc(blit->pixels,count*sizeof *pixels);
        if (!pixels) {
            SDL_UnlockSurface(source);
            dos_ui_release_hud_blits();
            return NULL;
        }
        blit->pixels = pixels;
        blit->capacity = count;
    }
    blit->count = 0;
    blit->area = area;
    blit->pitch = pitch;
    blit->grey = grey;
#ifdef AB3D_DOS_INDEXED
    blit->palette_epoch = dos_palette_epoch;
#endif
    for (int y = 0; y < area.h; y++) {
        const Uint8 *row = (const Uint8 *)source->pixels + (area.y+y)*source->pitch;
        for (int x = 0; x < area.w; x++) {
            int sx = area.x+x;
            unsigned pixel = bytes ? row[sx] : ((const Uint16 *)row)[sx];
            if (masked && pixel == key) continue;
#ifndef AB3D_DOS_INDEXED
            if (bytes) pixel = rgb565((Uint8)pixel,(Uint8)pixel,(Uint8)pixel);
#endif
            blit->pixels[blit->count++] = (DosHudPixel){(Uint16)(y*pitch+x*PIXEL_BYTES),(Uint16)pixel};
        }
    }
    SDL_UnlockSurface(source);
    blit->valid = true;
    return blit;
}

void dos_ui_prepare_hud_blit(DosUiRenderer *renderer,DosUiImage *image,const SDL_Rect *src,unsigned slot)
{
    if (!image || !renderer) return;
#ifndef AB3D_DOS_INDEXED
    if (renderer->surface->format != SDL_PIXELFORMAT_RGB565) return;
#endif
    SDL_Rect area = src ? *src : (SDL_Rect){0,0,image->width,image->height};
    dos_ui_hud_blit(image,area,renderer->surface->pitch,image->alpha != 255,slot);
}

#ifdef AB3D_DOS_INDEXED
void dos_ui_prepare_hud_palette(void)
{
    for (DosUiImage *image = images; image; image = image->next) {
        if (!image->hud) continue;
        dos_ui_image_pixels(image, false);
        if (image->grey) dos_ui_image_pixels(image, true);
        for (unsigned n = 0; image->hud_blits && n < image->hud_blit_count; n++) {
            DosHudBlit *blit = &image->hud_blits[n];
            if (blit->pitch) dos_ui_hud_blit(image,blit->area,blit->pitch,blit->grey,n);
        }
    }
}
#endif

#ifndef AB3D_DOS_INDEXED
void dos_ui_prepare_blits(DosUiRenderer *renderer)
{
    /* SDL builds small palette-to-RGB565 tables lazily. Allocate those with
     * the persistent images, before a live level fragments the 4 MB heap. */
    dos_ui_materialize_canvas(renderer);
    SDL_Surface *screen=renderer->surface;
    SDL_Rect saved_clip;
    if(!SDL_GetSurfaceClipRect(screen,&saved_clip) || !SDL_LockSurface(screen))
        ui_fail("prepare blit target");
    Uint16 saved=*(Uint16 *)screen->pixels;
    SDL_UnlockSurface(screen);
    SDL_SetSurfaceClipRect(screen,NULL);
    for(DosUiImage *image=images;image;image=image->next) {
        SDL_Surface *sources[]={image->normal,image->grey};
        for(unsigned n=0;n<2;n++) {
            if(!sources[n])continue;
            SDL_Rect area={0,0,1,1},target={0,0,1,1};
            if(!SDL_BlitSurface(sources[n],&area,screen,&target))ui_fail("prepare native blit");
        }
    }
    if(!SDL_LockSurface(screen))ui_fail("restore blit target");
    *(Uint16 *)screen->pixels=saved;
    SDL_UnlockSurface(screen);
    SDL_SetSurfaceClipRect(screen,&saved_clip);
}
#endif

void dos_ui_check_images(void)
{
    int count = 0;
    for (DosUiImage *i = images; i; i = i->next) {
        if (!i->grey) continue;
        SDL_BlendMode blend;
        if (!SDL_GetSurfaceBlendMode(i->grey, &blend) || blend != SDL_BLENDMODE_NONE)
            ui_fail("grey image must be opaque");
        Uint32 normal_key = 0, grey_key = 0;
        bool masked = SDL_SurfaceHasColorKey(i->normal);
        if (masked != SDL_SurfaceHasColorKey(i->grey)) ui_fail("grey mask missing");
        if (masked && (!SDL_GetSurfaceColorKey(i->normal, &normal_key) ||
                       !SDL_GetSurfaceColorKey(i->grey, &grey_key))) ui_fail("check mask");
        if (!SDL_LockSurface(i->normal) || !SDL_LockSurface(i->grey)) ui_fail("check lock");
        for (int y = 0; y < i->normal->h; y++) {
            const Uint16 *normal = (Uint16 *)((Uint8 *)i->normal->pixels + y * i->normal->pitch);
            const Uint8 *grey = (Uint8 *)i->grey->pixels + y * i->grey->pitch;
            for (int x = 0; x < i->normal->w; x++) {
                bool cutout = masked && normal[x] == normal_key;
                if (cutout != (masked && grey[x] == grey_key)) ui_fail("grey cutout differs");
                if (!cutout) {
                    Uint16 c=normal[x];
                    unsigned r=(c>>11)*255/31,g=((c>>5)&63)*255/63,b=(c&31)*255/31;
                    unsigned expected=SDL_max(r,SDL_max(g,b))*2/3;
                    SDL_Color actual=SDL_GetSurfacePalette(i->grey)->colors[grey[x]];
                    if(actual.r!=expected || actual.g!=expected || actual.b!=expected)
                        ui_fail("disabled pixel differs from original dim transform");
                }
            }
        }
        SDL_UnlockSurface(i->grey);
        SDL_UnlockSurface(i->normal);
        count++;
    }
    if (count < 4) ui_fail("missing disabled key images");
    printf("[DOSCHECK] %d opaque grey UI images preserve exact cutout masks\n", count);
}

#ifdef AB3D_DOS_INDEXED
void dos_ui_check_indexed_images(void)
{
    unsigned checked=0;
    for(DosUiImage *i=images;i;i=i->next) {
        if(i->palette_epoch!=dos_palette_epoch)continue; /* Unused cached images rebuild on next blit. */
        SDL_Surface *sources[]={i->normal,i->grey};
        SDL_Surface *targets[]={i->indexed_normal,i->indexed_grey};
        for(unsigned n=0;n<2;n++) {
            SDL_Surface *src=sources[n],*dst=targets[n];
            if(!dst)continue;
            Uint32 key=0;bool mask=SDL_SurfaceHasColorKey(src);
            if(mask && !SDL_GetSurfaceColorKey(src,&key))ui_fail("indexed cache source mask");
            if(!SDL_LockSurface(src) || !SDL_LockSurface(dst))ui_fail("indexed cache lock");
            for(int y=0;y<src->h;y++) {
                const Uint8 *a=(const Uint8 *)src->pixels+y*src->pitch;
                const Uint8 *b=(const Uint8 *)dst->pixels+y*dst->pitch;
                for(int x=0;x<src->w;x++) {
                    SDL_Palette *palette=SDL_GetSurfacePalette(src);
                    unsigned raw=palette?a[x]:((const Uint16 *)a)[x],c=raw;
                    if(palette){SDL_Color color=palette->colors[raw];c=rgb565(color.r,color.g,color.b);}
                    unsigned c12=(((c>>12)&15)<<8)|(((c>>7)&15)<<4)|((c>>1)&15);
                    unsigned expected=(mask && raw==key)?255:dos_c12_to_index[c12];
                    if(b[x]!=expected)ui_fail("stale indexed UI pixels or changed cutout");
                }
            }
            SDL_UnlockSurface(dst);SDL_UnlockSurface(src);checked++;
        }
    }
    if(!checked)ui_fail("no indexed UI caches exercised");
    printf("[DOSCHECK] %u indexed UI caches preserve current palette and exact cutouts\n",checked);
}
#endif

static bool dos_ui_direct_bounds(SDL_Surface *source,SDL_Rect area,SDL_Surface *screen,SDL_Rect target)
{
    if(!source || !screen || SDL_MUSTLOCK(source) || SDL_MUSTLOCK(screen) ||
       ((source->flags|screen->flags)&SDL_SURFACE_LOCKED) || !source->pixels || !screen->pixels ||
       area.w<=0 || area.h<=0 || area.x<0 || area.y<0 ||
       area.x+area.w>source->w || area.y+area.h>source->h)return false;
    SDL_Rect clip;
    if(!SDL_GetSurfaceClipRect(screen,&clip) || target.x<clip.x || target.y<clip.y ||
       target.x+area.w>clip.x+clip.w || target.y+area.h>clip.y+clip.h)return false;
    return true;
}

/* The common native HUD/text blit is an in-bounds, 1:1 opaque or cutout
 * copy between ordinary RAM surfaces. Preserve the SDL path for clipping,
 * format conversion and surfaces requiring a lock. */
static bool dos_ui_copy_pixels(SDL_Surface *source,SDL_Rect area,SDL_Surface *screen,SDL_Rect target)
{
    if (!dos_ui_direct_bounds(source, area, screen, target)) return false;
    Uint32 key=0;
    bool masked=SDL_SurfaceHasColorKey(source);
    if(masked && !SDL_GetSurfaceColorKey(source,&key))return false;
#ifdef AB3D_DOS_INDEXED
    if (source->format != SDL_PIXELFORMAT_INDEX8 || screen->format != SDL_PIXELFORMAT_INDEX8 ||
        SDL_GetSurfacePalette(source) != SDL_GetSurfacePalette(screen)) return false;
    const Uint8 *in = (const Uint8 *)source->pixels + area.y * source->pitch + area.x;
    Uint8 *out = (Uint8 *)screen->pixels + target.y * screen->pitch + target.x;
    for (int y = 0; y < area.h; y++, in += source->pitch, out += screen->pitch) {
        if (!masked) memcpy(out, in, (size_t)area.w);
        else for (int x = 0; x < area.w; x++) if (in[x] != key) out[x] = in[x];
    }
#else
    if(screen->format!=SDL_PIXELFORMAT_RGB565)return false;
    Uint8 *out=(Uint8 *)screen->pixels+target.y*screen->pitch+target.x*2;
    if(source->format==SDL_PIXELFORMAT_RGB565) {
        const Uint8 *in=(const Uint8 *)source->pixels+area.y*source->pitch+area.x*2;
        for(int y=0;y<area.h;y++,in+=source->pitch,out+=screen->pitch) {
            if(!masked)memcpy(out,in,(size_t)area.w*2);
            else {
                const Uint16 *src=(const Uint16 *)in;
                Uint16 *dst=(Uint16 *)out;
                for(int x=0;x<area.w;x++)if(src[x]!=key)dst[x]=src[x];
            }
        }
    } else if(source->format==SDL_PIXELFORMAT_INDEX8 && grey_palette && SDL_GetSurfacePalette(source)==grey_palette) {
        /* Disabled glyphs and key icons use exact greys, with a separate
         * reserved cutout index. Convert through a tiny native lookup. */
        static Uint16 grey[256];
        static bool prepared;
        if(!prepared) {
            for(unsigned i=0;i<256;i++)grey[i]=rgb565((Uint8)i,(Uint8)i,(Uint8)i);
            prepared=true;
        }
        const Uint8 *in=(const Uint8 *)source->pixels+area.y*source->pitch+area.x;
        for(int y=0;y<area.h;y++,in+=source->pitch,out+=screen->pitch) {
            Uint16 *dst=(Uint16 *)out;
            for(int x=0;x<area.w;x++)if(!masked || in[x]!=key)dst[x]=grey[in[x]];
        }
    } else return false;
#endif
    return true;
}

/* Prepared key and digit samples are compact (one word offset and one word
 * native color). Both the palette conversion and cutout test are cold work. */
int dos_ui_copy_hud_texture(DosUiRenderer *renderer,DosUiImage *image,const SDL_Rect *src,
                            const SDL_Rect *dst,unsigned slot)
{
    if (!renderer || !image || !dst) return -1;
    if (!image->alpha) return 0;
#ifdef AB3D_NATIVE_RGB565
    dos_ui_materialize_canvas(renderer);
    if (renderer->surface->format != SDL_PIXELFORMAT_RGB565) return dos_ui_blit(renderer,image,src,dst);
#endif
    SDL_Rect area = src ? *src : (SDL_Rect){0,0,image->width,image->height};
    SDL_Rect target = *dst;
    target.x += renderer->viewport.x;
    target.y += renderer->viewport.y;
    SDL_Surface *screen = renderer->surface;
    if (target.w != area.w || target.h != area.h ||
        !dos_ui_direct_bounds(image->normal,area,screen,target)) return dos_ui_blit(renderer,image,src,dst);
    DosHudBlit *blit = dos_ui_hud_blit(image,area,screen->pitch,image->alpha != 255,slot);
    if (!blit) return dos_ui_blit(renderer,image,src,dst);
    const DosHudPixel *pixels = blit->pixels;
#ifdef AB3D_DOS_INDEXED
    Uint8 *out = (Uint8 *)screen->pixels + target.y*screen->pitch + target.x;
    for (unsigned i = 0; i < blit->count; i++) out[pixels[i].offset] = (Uint8)pixels[i].color;
#else
    Uint8 *out = (Uint8 *)screen->pixels + target.y*screen->pitch + target.x*2;
    for (unsigned i = 0; i < blit->count; i++) *(Uint16 *)(out+pixels[i].offset) = pixels[i].color;
#endif
    return 0;
}

/* One opaque 10x130 image contains every shaded fill row and its border.
 * Read the first (empty) row until the filled part begins, then copy the
 * corresponding bottom rows. Each destination pixel is written just once. */
void dos_ui_draw_hud_bar(DosUiRenderer *renderer,DosUiImage *image,const SDL_Rect *outer,int rows)
{
    if (!renderer || !image || !outer || outer->w != 10 || outer->h != image->height ||
        image->width != outer->w || rows < 0 || rows >= outer->h - 1) ui_fail("HUD bar geometry");
#ifdef AB3D_NATIVE_RGB565
    dos_ui_materialize_canvas(renderer);
#endif
    SDL_Surface *source = dos_ui_image_pixels(image, false), *screen = renderer->surface;
    SDL_Rect target = *outer;
    target.x += renderer->viewport.x;
    target.y += renderer->viewport.y;
    int empty = target.h - rows - 1;
    SDL_Rect area = {0, 0, target.w, target.h};
    if (source->format == screen->format && dos_ui_direct_bounds(source, area, screen, target)) {
#ifdef AB3D_DOS_INDEXED
        enum { PIXEL_BYTES = 1 };
#else
        enum { PIXEL_BYTES = 2 };
#endif
        const Uint8 *first = source->pixels;
        Uint8 *out = (Uint8 *)screen->pixels + target.y * screen->pitch + target.x * PIXEL_BYTES;
        for (int y = 0; y < empty; y++, out += screen->pitch)
            memcpy(out, first, 10 * PIXEL_BYTES);
        const Uint8 *in = first + empty * source->pitch;
        for (int y = empty; y < target.h; y++, in += source->pitch, out += screen->pitch)
            memcpy(out, in, 10 * PIXEL_BYTES);
        return;
    }
    /* SDL retains clipping and RGB555/RGB444 surface conversion. */
    SDL_Rect top = {outer->x, outer->y, outer->w, empty};
    SDL_Rect src = {0, empty, outer->w, outer->h - empty};
    SDL_Rect bottom = {outer->x, outer->y + empty, src.w, src.h};
    if (dos_ui_color(renderer, 12, 12, 12, 255) || dos_ui_fill(renderer, &top) ||
        dos_ui_blit(renderer, image, &src, &bottom)) ui_fail("draw HUD bar");
}

int dos_ui_blit(DosUiRenderer *renderer, DosUiImage *image,
                const SDL_Rect *src, const SDL_Rect *dst)
{
    if (!image) ui_fail("texture was not uploaded");
    Uint8 alpha=image->alpha,r=image->red,g=image->green,b=image->blue;
    if (!alpha) return 0;
#ifdef AB3D_NATIVE_RGB565
    dos_ui_materialize_canvas(renderer);
#endif
    if (r != 255 || g != 255 || b != 255) ui_fail("unexpected color modulation");
    if(image->strips) {
#ifdef AB3D_DOS_INDEXED
        refresh_indexed(image);
        if(!image->indexed_strips)image->indexed_strips=calloc(image->strip_count,sizeof(SDL_Surface *));
        if(!image->indexed_strips)ui_fail("indexed title cache");
#endif
        if(src || !dst || dst->w!=image->width || dst->h!=image->height || alpha!=255)
            ui_fail("strip picture must be opaque and 1:1");
        if(!renderer)ui_fail("missing strip target");
        for(int n=0;n<image->strip_count;n++) {
            SDL_Rect target={dst->x+renderer->viewport.x,dst->y+renderer->viewport.y+n*16,image->width,image->strips[n]->h};
            SDL_Surface *strip=image->strips[n];
#ifdef AB3D_DOS_INDEXED
            if(!image->indexed_strips[n])image->indexed_strips[n]=dos_palette_convert(strip);
            strip=image->indexed_strips[n];
#endif
#ifndef AB3D_DOS_INDEXED
            SDL_Rect area={0,0,strip->w,strip->h};
            if(dos_ui_copy_pixels(strip,area,renderer->surface,target))continue;
#endif
            if(!SDL_BlitSurface(strip,NULL,renderer->surface,&target))ui_fail("native picture strip");
        }
        return 0;
    }
    SDL_Surface *pixels = dos_ui_image_pixels(image, alpha != 255);
    SDL_Rect area = src ? *src : (SDL_Rect){0, 0, pixels->w, pixels->h};
    if (!dst || dst->w != area.w || dst->h != area.h) ui_fail("UI must be 1:1");
    SDL_Surface *screen = renderer?renderer->surface:NULL;
    if (!screen ||
#ifdef AB3D_DOS_INDEXED
        screen->format!=SDL_PIXELFORMAT_INDEX8
#else
        dos_video_color_rank(screen->format)<0
#endif
        ) ui_fail("native DOS target");
    SDL_Rect target = *dst;
    target.x+=renderer->viewport.x;target.y+=renderer->viewport.y;
#ifdef AB3D_DOS_INDEXED
    if(image->hud && dos_ui_copy_pixels(pixels,area,screen,target))return 0;
#else
    if(dos_ui_copy_pixels(pixels,area,screen,target))return 0;
#endif
    if (!SDL_BlitSurface(pixels, &area, screen, &target)) {
        fprintf(stderr,"DOS UI blit failed: source=%dx%d format=%lx grey=%d\n",
                pixels->w,pixels->h,(unsigned long)pixels->format,alpha!=255);
        dos_memory_report("UI blit failed");
        ui_fail("opaque blit");
    }
    return 0;
}
