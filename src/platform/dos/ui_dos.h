#ifndef AB3D_UI_DOS_H
#define AB3D_UI_DOS_H

/* Immediate native SDL surfaces; no SDL_Renderer or duplicate texture pixels. */
typedef struct DosUiImage {
    SDL_Surface *normal,*grey;
#ifdef AB3D_DOS_INDEXED
    SDL_Surface *indexed_normal,*indexed_grey,**indexed_strips;
    unsigned palette_epoch;
#endif
    SDL_Surface **strips;
    int strip_count,width,height;
    Uint8 alpha,red,green,blue;
    bool hud;
    struct DosHudBlit *hud_blits;
    unsigned hud_blit_count;
    SDL_TextureAccess access;
    struct DosUiImage *next;
} DosUiImage;
typedef struct DosUiRenderer {
    SDL_Window *window;
    SDL_Surface *surface;
    SDL_Rect viewport,clip;
    bool clipped;
    Uint16 color;
#ifdef AB3D_NATIVE_RGB565
    void *window_pixels;
    SDL_Rect saved_rects[5];
    int saved_count;
    bool canvas_surface_stale;
#endif
} DosUiRenderer;
DosUiRenderer *dos_ui_create_renderer(SDL_Window *window);
void dos_ui_destroy_renderer(DosUiRenderer *renderer);
DosUiImage *dos_ui_create_image(int width,int height,SDL_TextureAccess access);
DosUiImage *dos_ui_create_striped_image(int width,int height);
void dos_ui_texture_upload(DosUiImage *image,const SDL_Rect *rect,const void *pixels,int pitch);
void dos_ui_texture_destroy(DosUiImage *image);
void dos_ui_mark_hud_image(DosUiImage *image,unsigned slots);
void dos_ui_enable_hud_blits(void);
bool dos_ui_release_hud_blits(void);
void dos_ui_prepare_hud_blit(DosUiRenderer *renderer,DosUiImage *image,const SDL_Rect *source,unsigned slot);
int dos_ui_copy_hud_texture(DosUiRenderer *renderer,DosUiImage *image,const SDL_Rect *source,
                            const SDL_Rect *destination,unsigned slot);
void dos_ui_draw_hud_bar(DosUiRenderer *renderer,DosUiImage *image,const SDL_Rect *outer,int rows);
void dos_ui_check_images(void);
SDL_Surface *dos_ui_prepare_grey_image(DosUiImage *image);
#ifndef AB3D_DOS_INDEXED
void dos_ui_prepare_blits(DosUiRenderer *renderer);
#endif
#ifdef AB3D_DOS_INDEXED
void dos_ui_check_indexed_images(void);
void dos_ui_prepare_hud_palette(void);
#endif
int dos_ui_blit(DosUiRenderer *renderer, DosUiImage *texture,
                const SDL_Rect *src, const SDL_Rect *dst);
int dos_ui_color(DosUiRenderer *r,Uint8 red,Uint8 green,Uint8 blue,Uint8 alpha);
int dos_ui_clear(DosUiRenderer *r);
int dos_ui_fill(DosUiRenderer *r,const SDL_Rect *rect);
int dos_ui_fill_rects(DosUiRenderer *r,const SDL_Rect *rects,int count);
int dos_ui_line(DosUiRenderer *r,int x0,int y0,int x1,int y1);
int dos_ui_draw_automap(DosUiRenderer *r,const SDL_Rect *view,int count,
                       const int *x0,const int *y0,const int *x1,const int *y1,const uint16_t *colors);
int dos_ui_outline(DosUiRenderer *r,const SDL_Rect *rect);
bool dos_ui_tint(DosUiRenderer *r,const SDL_Rect *rect,Uint8 red,Uint8 green,Uint8 blue,unsigned alpha);
bool dos_ui_viewport(DosUiRenderer *r,const SDL_Rect *rect);
bool dos_ui_clip(DosUiRenderer *r,const SDL_Rect *rect);
#ifdef AB3D_NATIVE_RGB565
bool dos_ui_prepare_canvas(DosUiRenderer *r,const SDL_Rect *rects,int count);
bool dos_ui_begin_canvas(DosUiRenderer *r,SDL_Surface *source);
void dos_ui_restore_canvas(DosUiRenderer *r);
void dos_ui_check_canvas_copy(void);
void dos_ui_materialize_canvas(DosUiRenderer *r);
void dos_ui_discard_canvas_readback(DosUiRenderer *r);
#endif
bool dos_ui_present(DosUiRenderer *r);
SDL_Surface *dos_ui_readback(DosUiRenderer *r,const SDL_Rect *rect);

#endif
