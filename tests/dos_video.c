/* VBE mode priority and preservation of the original 4096 source colors. */
#include <SDL3/SDL.h>
#include "platform/dos/video_dos.h"
#include <stdio.h>
#include <stdlib.h>
#define CHECK(c) do { if(!(c)){printf("DOS video failure at line %d: %s\n",__LINE__,#c);exit(1);} } while(0)
static void check_rows(void)
{
    static const unsigned widths[]={0,1,2,3,7,127,128};
    uint16_t source[130],actual[134],expected[134];
    for(unsigned f=0;f<2;f++)for(unsigned base=0;base<65536;base+=128)
    for(unsigned offset=0;offset<2;offset++)for(unsigned w=0;w<7;w++) {
        for(unsigned i=0;i<130;i++)source[i]=(uint16_t)(base+i);
        for(unsigned i=0;i<134;i++)actual[i]=expected[i]=0xa5a5;
        for(unsigned i=0;i<widths[w];i++) {
            unsigned p=source[i+offset],r=p>>11,g=(p>>5)&63,b=p&31;
            expected[i+offset+2]=(uint16_t)(f?((r>>1)<<8)|((g>>2)<<4)|(b>>1):(r<<10)|((g>>1)<<5)|b);
        }
        dos_video_convert_row(actual+offset+2,source+offset,widths[w],f?SDL_PIXELFORMAT_XRGB4444:SDL_PIXELFORMAT_XRGB1555);
        CHECK(!memcmp(actual,expected,sizeof(actual)));
    }
    puts("DOS video: all 65536 RGB565 inputs, odd widths, unaligned rows and guards preserved");
}
#ifdef AB3D_DOS
#include "platform/dos/ui_dos.h"
#include "native_automap.h"
/* The isolated video test has no live game heap report. */
void dos_memory_report(const char *phase)
{
    fprintf(stderr,"DOS video diagnostic: %s\n",phase);
}

static void check_hud_blits(void)
{
    const SDL_PixelFormat formats[] = {SDL_PIXELFORMAT_RGB565, SDL_PIXELFORMAT_XRGB1555, SDL_PIXELFORMAT_XRGB4444};
    const Uint16 color_masks[] = {0xffff,0x7fff,0x0fff};
    uint32_t strip[8*128], composed[10*130], icon[16*16];
    for (unsigned i=0;i<8*128;i++) strip[i] = i%5 ? 0x60000000u | ((i*7919u)&0xffffffu) : 0;
    for (unsigned i=0;i<10*130;i++) composed[i]=0xff0c0c0cu;
    for (int y=0;y<127;y++) for (int x=0;x<8;x++) {
        uint32_t pixel=strip[y*8+x];
        if (pixel>>24) composed[(y+2)*10+x+1]=pixel|0xff000000u;
    }
    for (unsigned i=0;i<16*16;i++) icon[i] = i%3 ? 0xff000000u | ((i*55579u)&0xffffffu) : 0;
    DosUiImage *original=dos_ui_create_image(8,128,SDL_TEXTUREACCESS_STATIC);
    DosUiImage *bar=dos_ui_create_image(10,130,SDL_TEXTUREACCESS_STATIC);
    DosUiImage *key=dos_ui_create_image(16,16,SDL_TEXTUREACCESS_STATIC);
    CHECK(original && bar && key);
    dos_ui_texture_upload(original,NULL,strip,8*4);
    dos_ui_texture_upload(bar,NULL,composed,10*4);
    dos_ui_texture_upload(key,NULL,icon,16*4);
    dos_ui_mark_hud_image(key,2);
    dos_ui_enable_hud_blits();

    unsigned checked=0;
    for (unsigned f=0;f<3;f++) {
        SDL_Surface *a=SDL_CreateSurface(64,144,formats[f]);
        SDL_Surface *b=SDL_CreateSurface(64,144,formats[f]);
        CHECK(a && b);
        DosUiRenderer actual={.surface=a,.viewport={0,0,64,144}};
        DosUiRenderer reference={.surface=b,.viewport={0,0,64,144}};
        for (int clipping=0;clipping<2;clipping++) {
            SDL_Rect clip={5,7,56,132};
            CHECK(SDL_SetSurfaceClipRect(a,clipping?&clip:NULL));
            CHECK(SDL_SetSurfaceClipRect(b,clipping?&clip:NULL));
            for (int rows=0;rows<=127;rows++) {
                for (int y=0;y<144;y++) for (int x=0;x<64;x++) {
                    Uint16 pixel=(Uint16)((y*139+x*17)&color_masks[f]);
                    ((Uint16 *)((Uint8 *)a->pixels+y*a->pitch))[x]=pixel;
                    ((Uint16 *)((Uint8 *)b->pixels+y*b->pitch))[x]=pixel;
                }
                SDL_Rect outer={3,5,10,130};
                dos_ui_draw_hud_bar(&actual,bar,&outer,rows);
                CHECK(dos_ui_color(&reference,12,12,12,255)==0);
                CHECK(dos_ui_fill(&reference,&outer)==0);
                if (rows) {
                    SDL_Rect src={0,127-rows,8,rows};
                    SDL_Rect dst={outer.x+1,outer.y+outer.h-1-rows,8,rows};
                    CHECK(dos_ui_blit(&reference,original,&src,&dst)==0);
                }
                SDL_Rect dest=clipping?(SDL_Rect){2,4,16,16}:(SDL_Rect){20,12,16,16};
                key->alpha=rows&1?128:255;
                CHECK(dos_ui_copy_hud_texture(&actual,key,NULL,&dest,rows&1)==0);
                CHECK(dos_ui_blit(&reference,key,NULL,&dest)==0);
                for (int y=0;y<144;y++) for (int x=0;x<64;x++) {
                    Uint16 p=((Uint16 *)((Uint8 *)a->pixels+y*a->pitch))[x];
                    Uint16 q=((Uint16 *)((Uint8 *)b->pixels+y*b->pitch))[x];
                    CHECK((p&color_masks[f])==(q&color_masks[f]));
                }
                checked++;
            }
        }
        SDL_DestroySurface(a);
        SDL_DestroySurface(b);
    }
    CHECK(dos_ui_release_hud_blits());
    CHECK(!dos_ui_release_hud_blits());
    dos_ui_texture_destroy(original);
    dos_ui_texture_destroy(bar);
    dos_ui_texture_destroy(key);
    printf("DOS video: %u clipped/full HUD bar and key cases match the original layered blits\n",checked);
}

static void check_automap_lines(void)
{
    const SDL_PixelFormat formats[]={SDL_PIXELFORMAT_RGB565,SDL_PIXELFORMAT_XRGB1555,SDL_PIXELFORMAT_XRGB4444};
    const SDL_Rect view={4,6,80,60}, clip={10,8,60,50};
    const int x0[]={-100,12,8,45,-200};
    const int y0[]={8,-100,20,32,-100};
    const int x1[]={100,12,50,55,200};
    const int y1[]={8,100,20,32,-100};
    const uint16_t colors[]={0xfff,0xfff|RENDERER_AUTOMAP_SEGFLAG_INTERNAL,0xf0f,
                             0xfff|RENDERER_AUTOMAP_SEGFLAG_PLAYER,0xfff};
    for (unsigned f=0;f<3;f++) {
        SDL_Surface *surface=SDL_CreateSurface(96,72,formats[f]);CHECK(surface);
        DosUiRenderer renderer={.surface=surface,.viewport={0,0,96,72}};
        uint16_t background=dos_video_color(formats[f],34,68,102);
        CHECK(SDL_FillSurfaceRect(surface,NULL,background));
        CHECK(SDL_SetSurfaceClipRect(surface,&clip));
        CHECK(dos_ui_draw_automap(&renderer,&view,5,x0,y0,x1,y1,colors)==0);
        uint16_t palette[MAP_PEN_COUNT];
        for (unsigned p=MAP_SHADOW;p<MAP_PEN_COUNT;p++) {
            unsigned c=native_map_colors[p];
            palette[p]=dos_video_color(formats[f],(c>>8)*17,((c>>4)&15)*17,(c&15)*17);
        }
#define PIXEL(x,y) (((uint16_t *)((uint8_t *)surface->pixels+(y)*surface->pitch))[x])
        CHECK(PIXEL(30,14)==palette[MAP_WALL]);
        CHECK(PIXEL(30,15)==palette[MAP_SHADOW]);
        CHECK(PIXEL(30,13)==background && PIXEL(30,16)==background);
        CHECK(PIXEL(16,10)==palette[MAP_INTERNAL] && PIXEL(17,10)==background);
        CHECK(PIXEL(16,14)==palette[MAP_WALL]);
        CHECK(PIXEL(16,26)==palette[MAP_LOCKED]);
        CHECK(PIXEL(30,26)==palette[MAP_LOCKED] && PIXEL(30,27)==palette[MAP_SHADOW]);
        CHECK(PIXEL(50,38)==palette[MAP_PLAYER] && PIXEL(50,39)==palette[MAP_SHADOW]);
        for (int y=0;y<surface->h;y++) for (int x=0;x<surface->w;x++)
            if (x<clip.x || x>=clip.x+clip.w || y<clip.y || y>=clip.y+clip.h) CHECK(PIXEL(x,y)==background);
#undef PIXEL
        SDL_DestroySurface(surface);
    }

    /* Clipping must bound raster work even for very long offscreen edges. */
    const int sizes[][2]={{128,80},{320,200},{320,240},{320,256},{640,480},{1920,1080},{8192,8192}};
    uint32_t seed=0x81d38a5u;
    unsigned checked=0;
    for(unsigned mode=0;mode<sizeof sizes/sizeof sizes[0];mode++) {
        int w=sizes[mode][0],h=sizes[mode][1],pitch=w+8;
        NativeMapClip bounds={3,5,w-4,h-6};
        for(unsigned i=0;i<512;i++) {
            int coordinates[4];
            for (unsigned k=0;k<4;k++) {
                seed=seed*1664525u+1013904223u;
                int extent=k&1?h:w;
                coordinates[k]=(int)(seed%(unsigned)(extent*6))-extent*3;
            }
            NativeMapLine line;
            if (native_map_line_begin(&line,coordinates[0],coordinates[1],coordinates[2],coordinates[3],bounds,pitch)) {
                unsigned steps=0;
                do {
                    CHECK(line.x>=bounds.left && line.x<=bounds.right && line.y>=bounds.top && line.y<=bounds.bottom);
                    CHECK(line.offset==line.y*pitch+line.x);
                    CHECK(++steps<=(unsigned)(w>h?w:h));
                } while (native_map_line_next(&line));
            }
            checked++;
        }
    }
    printf("DOS video: one-pixel map outlines, pen priority and %u clipped line cases passed\n",checked);
}

static void check_tints(void)
{
    static const struct {SDL_PixelFormat format;unsigned rs,gs,rm,gm,bm,rl,gl,bl;} formats[]={
        {SDL_PIXELFORMAT_RGB565,11,5,31,63,31,3,2,3},
        {SDL_PIXELFORMAT_XRGB1555,10,5,31,31,31,3,3,3},
        {SDL_PIXELFORMAT_XRGB4444,8,4,15,15,15,4,4,4}};
    static const unsigned alphas[]={0,55,110,128,220,255};
    static const unsigned targets[][3]={{255,255,255},{255,0,0},{17,119,238}};
    unsigned checked=0;
    for(unsigned f=0;f<3;f++) {
        SDL_Surface *surface=SDL_CreateSurface(128,512,formats[f].format);CHECK(surface);
        DosUiRenderer renderer={0};renderer.surface=surface;
        SDL_Rect clip={2,1,124,510},rect={1,2,126,509};
        CHECK(SDL_SetSurfaceClipRect(surface,&clip));
        unsigned rs=formats[f].rs,gs=formats[f].gs,rm=formats[f].rm,gm=formats[f].gm,bm=formats[f].bm;
        for(unsigned t=0;t<3;t++)for(unsigned a=0;a<6;a++) {
            unsigned alpha=alphas[a],mask=(rm<<rs)|(gm<<gs)|bm;
            for(int y=0;y<512;y++)for(int x=0;x<128;x++)
                ((Uint16 *)((Uint8 *)surface->pixels+y*surface->pitch))[x]=(Uint16)((y*128+x)&mask);
            CHECK(dos_ui_tint(&renderer,&rect,targets[t][0],targets[t][1],targets[t][2],alpha));
            for(int y=0;y<512;y++)for(int x=0;x<128;x++) {
                unsigned original=(y*128+x)&mask,expected=original;
                if(x>=2 && x<126 && y>=2 && y<511) {
                    unsigned r=(((original>>rs)&rm)*(255-alpha)+(targets[t][0]>>formats[f].rl)*alpha+127)/255;
                    unsigned g=(((original>>gs)&gm)*(255-alpha)+(targets[t][1]>>formats[f].gl)*alpha+127)/255;
                    unsigned b=((original&bm)*(255-alpha)+(targets[t][2]>>formats[f].bl)*alpha+127)/255;
                    expected=(r<<rs)|(g<<gs)|b;
                }
                CHECK(((Uint16 *)((Uint8 *)surface->pixels+y*surface->pitch))[x]==expected);checked++;
            }
        }
        CHECK(dos_ui_color(&renderer,17,119,238,255)==0);
        CHECK(renderer.color==dos_video_color(formats[f].format,17,119,238));
        SDL_DestroySurface(surface);
    }
    printf("DOS video: %u clipped tint pixels match independent scalar equations\n",checked);
}
#endif

int main(void)
{
    check_rows();
    SDL_DisplayMode modes[7]={0};
    SDL_PixelFormat formats[]={SDL_PIXELFORMAT_INDEX8,SDL_PIXELFORMAT_XRGB4444,
        SDL_PIXELFORMAT_XRGB1555,SDL_PIXELFORMAT_RGB565,SDL_PIXELFORMAT_RGB565,
        SDL_PIXELFORMAT_RGB24,SDL_PIXELFORMAT_RGB565};
    SDL_DisplayMode *pointers[7];
    for(int i=0;i<7;i++) {
        modes[i].format=formats[i];modes[i].w=320;modes[i].h=200;pointers[i]=modes+i;
    }
    modes[3].w=640;modes[3].h=480;modes[6].w=160;modes[6].h=100;
    CHECK(dos_video_choose_mode(pointers,7,320,200,0)==modes+4);
    CHECK(dos_video_choose_mode(pointers,7,320,240,0)==modes+3);
    CHECK(dos_video_choose_mode(pointers,3,320,200,0)==modes+2);
    CHECK(dos_video_choose_mode(pointers,2,320,200,0)==modes+1);
    CHECK(!dos_video_choose_mode(pointers,1,320,200,0));
    CHECK(dos_video_choose_mode(pointers,7,320,200,1)==modes);
    CHECK(!dos_video_choose_mode(pointers,7,320,240,1));
    CHECK(!dos_video_choose_mode(NULL,7,320,200,0));
    CHECK(!dos_video_choose_mode(pointers,0,320,200,0));
    for(int f=1;f<4;f++) {
        unsigned char used[65536]={0};
        for(unsigned c=0;c<4096;c++) {
            unsigned red=((c>>8)&15)*17,green=((c>>4)&15)*17,blue=(c&15)*17;
            unsigned p=dos_video_color(formats[f],red,green,blue);
            CHECK(!used[p]);used[p]=1;
            unsigned rshift=f==1?8:f==2?10:11,gshift=f==1?4:5;
            unsigned rbits=f==1?4:5,gbits=f==1?4:f==2?5:6,bbits=rbits;
            CHECK(((p>>rshift)&((1u<<rbits)-1))==(red>>(8-rbits)));
            CHECK(((p>>gshift)&((1u<<gbits)-1))==(green>>(8-gbits)));
            CHECK((p&((1u<<bbits)-1))==(blue>>(8-bbits)));
        }
    }
    puts("DOS video: ordered mode selection and all 4096 colors preserved in RGB565/555/444");
#ifdef AB3D_DOS
    check_tints();
    check_hud_blits();
    check_automap_lines();
#endif
    return 0;
}
