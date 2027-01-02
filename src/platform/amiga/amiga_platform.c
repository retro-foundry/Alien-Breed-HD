#include "amiga_internal.h"
#include "amiga_wav_stream.h"
#include "renderer_pixel.h"
#include "renderer.h"
#include "renderer_alloc.h"
#include "amiga_raster.h"
#include "audio.h"
#include "logging.h"

#include <clib/alib_protos.h>
#include <devices/timer.h>
#include <devices/inputevent.h>
#include <exec/memory.h>
#include <dos/dos.h>
#include <graphics/displayinfo.h>
#include <graphics/gfxbase.h>
#include <intuition/intuitionbase.h>
#include <libraries/keymap.h>
#include <libraries/lowlevel.h>
#include <proto/dos.h>
#include <proto/exec.h>
#include <proto/graphics.h>
#include <proto/intuition.h>
#include <proto/lowlevel.h>
#ifndef AB3D_AMIGA_AGA
#include <cybergraphx/cybergraphics.h>
#include <libraries/asl.h>
#include <proto/asl.h>
#include <proto/cybergraphics.h>
#include <proto/Picasso96.h>
#endif
#include <proto/timer.h>
#include <utility/hooks.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>

unsigned int __stack_size = 512 * 1024;
struct IntuitionBase *IntuitionBase;
struct GfxBase *GfxBase;
struct Library *CyberGfxBase, *AslBase, *LowLevelBase;
struct Library *P96Base;
struct Device *TimerBase;
SDL_Window *amiga_window;
static SDL_Window *amiga_game_window;
bool amiga_direct_rtg=false;
static int direct_rtg_override=-1;
static int water_refraction_override=-1;
static struct MsgPort *clock_port;
static struct timerequest *clock_request;
static uint64_t clock_start;
static ULONG clock_frequency;
static ULONG screen_mode = INVALID_ID;
static SDL_DisplayMode selected_display;
static int request_width, request_height, request_depth;
static Uint32 initialized;
static char last_error[256];
int amiga_benchmark_frames;
int amiga_benchmark_level;
bool amiga_benchmark_turn;
bool amiga_benchmark_walk;
bool amiga_benchmark_route;
bool amiga_benchmark_hit_flash;
bool amiga_benchmark_fire;
bool amiga_benchmark_water_drop;
bool amiga_benchmark_door_lights;
bool amiga_benchmark_fixed_ticks;
int amiga_benchmark_barrel;
int amiga_benchmark_barrel_distance=128;
bool amiga_disable_gun_cache;
bool amiga_verify_gun_cache;
bool amiga_verify_water_filter;
bool amiga_fps_log;
bool amiga_no_audio;
static bool profile_render;
bool amiga_coarse_profile;
bool amiga_static_scene_cache=true;
bool amiga_generated_wall_code=true;
bool amiga_verify_scene_cache;
bool amiga_verify_native_walls;
bool amiga_verify_native_water;
bool amiga_verify_native_sprites;
bool amiga_verify_native_polygons;
unsigned amiga_native_sprites_verified;
bool amiga_verify_floor_math;
bool amiga_verify_zone_order;
unsigned amiga_order_side_reuses,amiga_order_reuses_verified;
static uint64_t coarse_ticks[AMIGA_STAGE_COUNT];
static bool p96_copy = true;
static uint64_t render_ticks, present_ticks;
static unsigned render_count, present_count;
static uint64_t upload_wait_ticks, upload_copy_ticks, upload_flip_ticks;
static unsigned upload_count, direct_count, flip_retries;
static uint64_t flip_retry_ticks;
static uint64_t sample_ticks[AMIGA_STAGE_COUNT],sample_render_ticks;
static unsigned sample_render_count,sample_direct_count;
/* Accumulate benchmark latency in memory. Writing a log during each timed
 * sample can itself introduce a hitch on an Amiga filesystem. */
static unsigned frame_time_histogram[256],frame_time_count,frames_over_33ms;
typedef struct {
    unsigned histogram[256], count;
    uint64_t worst;
} FrameTiming;
static FrameTiming present_intervals, frame_work;
static uint64_t last_present;
static unsigned late_presents, slow_presents;
static uint64_t worst_frame_ticks,worst_frame_render,worst_frame_present;
static uint64_t frame_render_ticks,frame_present_ticks;
static int worst_frame_zone,worst_frame_angle;
static int32_t worst_frame_x,worst_frame_z;
static uint64_t worst_steady_ticks,steady_render_ticks,steady_present_ticks;
static unsigned frames_over_50ms,frames_over_66ms;
static unsigned hud_samples,hud_min_fps,hud_below_30;
static uint64_t max_logic_ticks,max_yield_ticks,max_audio_ticks;
static uint64_t max_object_ticks,max_billboard_ticks,max_billboard_index_ticks;
static uint64_t steady_stage_ticks[AMIGA_STAGE_COUNT],frame_stage_ticks[AMIGA_STAGE_COUNT];
static int steady_zone,steady_angle,steady_hit,steady_water;
static int32_t steady_x,steady_z;

typedef struct {
    unsigned frame,lit;
    uint64_t ticks,stages[AMIGA_STAGE_COUNT];
} AmigaBlastTrace;
static AmigaBlastTrace blast_trace[64];
static unsigned blast_trace_count;

static unsigned music_milliseconds(const char *arg,const char *value)
{
    char *end=NULL;
    unsigned long ms=value?strtoul(value,&end,10):0;
    if(!ms || ms>60000 || *end) {
        fprintf(stderr,"%s requires a duration of 1 to 60000 milliseconds\n",arg);
        exit(1);
    }
    return (unsigned)ms;
}

static AmigaMusicSource music_source(const char *name)
{
    static const char *modes[]={"auto","cd","wav","off","ram"};
    for(unsigned i=0;name && i<sizeof modes/sizeof modes[0];++i)
        if(strcmp(name,modes[i])==0)return (AmigaMusicSource)i;
    fprintf(stderr,"--music requires auto, cd, wav, off or ram\n");
    exit(1);
}

void amiga_parse_args(int argc, char **argv)
{
    /* Emu68 1.0.x discards translated code on an instruction cache flush,
     * making the generated wall sampler costly on these accelerators. */
    if (OpenResource("devicetree.resource"))
        amiga_generated_wall_code = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) request_width = atoi(argv[++i]);
        else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) request_height = atoi(argv[++i]);
        else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc) request_depth = atoi(argv[++i]);
        else if (strcmp(argv[i], "--benchmark") == 0 && i + 1 < argc) amiga_benchmark_frames = atoi(argv[++i]);
        else if (strcmp(argv[i], "--level") == 0 && i + 1 < argc) amiga_benchmark_level = atoi(argv[++i]);
        else if (strcmp(argv[i], "--nosound") == 0) amiga_no_audio = true;
        else if (strcmp(argv[i], "--music") == 0) amiga_music_options.source=music_source(argv[++i]);
        else if (strcmp(argv[i], "--music-file") == 0) {
            const char *path=argv[++i];
            if(!path || !*path || *path=='/' || strchr(path,':') || strlen(path)>=AMIGA_MUSIC_PATH_MAX-16) {
                fprintf(stderr,"--music-file requires a WAV path relative to the game data directory\n");
                exit(1);
            }
            amiga_music_options.benchmark_file=path;
        }
        else if (strcmp(argv[i], "--music-read-stall") == 0) {
            amiga_music_options.read_stall_ms=music_milliseconds(argv[i],argv[i+1]);
            ++i;
        }
        else if (strcmp(argv[i], "--music-paula-stall") == 0) {
            amiga_music_options.paula_stall_ms=music_milliseconds(argv[i],argv[i+1]);
            ++i;
        }
        else if (strcmp(argv[i], "--music-baseline-ms") == 0) {
            amiga_music_options.baseline_ms=music_milliseconds(argv[i],argv[i+1]);
            ++i;
        }
        else if (strcmp(argv[i], "--music-trace") == 0) amiga_music_options.trace=true;
        else if (strcmp(argv[i], "--music-once") == 0) amiga_music_options.benchmark_once=true;
        else if (strcmp(argv[i], "--profile-render") == 0) profile_render = true;
        else if (strcmp(argv[i], "--profile-coarse") == 0) amiga_coarse_profile = true;
        else if (strcmp(argv[i], "--no-static-scene-cache") == 0) amiga_static_scene_cache = false;
        else if (strcmp(argv[i], "--no-generated-wall-code") == 0) amiga_generated_wall_code = false;
        else if (strcmp(argv[i], "--verify-static-scene-cache") == 0) amiga_verify_scene_cache = true;
        else if (strcmp(argv[i], "--verify-native-walls") == 0) amiga_verify_native_walls = true;
        else if (strcmp(argv[i], "--verify-native-water") == 0) amiga_verify_native_water = true;
        else if (strcmp(argv[i], "--verify-native-sprites") == 0) amiga_verify_native_sprites = true;
        else if (strcmp(argv[i], "--verify-native-polygons") == 0) amiga_verify_native_polygons = true;
        else if (strcmp(argv[i], "--verify-floor-math") == 0) amiga_verify_floor_math = true;
        else if (strcmp(argv[i], "--verify-zone-order") == 0) amiga_verify_zone_order = true;
        else if (strcmp(argv[i], "--turn") == 0) amiga_benchmark_turn = true;
        else if (strcmp(argv[i], "--walk") == 0) amiga_benchmark_walk = true;
        else if (strcmp(argv[i], "--route") == 0) amiga_benchmark_route = true;
        else if (strcmp(argv[i], "--hit-flash") == 0) amiga_benchmark_hit_flash = true;
        else if (strcmp(argv[i], "--fire") == 0) amiga_benchmark_fire = true;
        else if (strcmp(argv[i], "--water-drop") == 0) amiga_benchmark_water_drop = true;
        else if (strcmp(argv[i], "--door-lights") == 0) amiga_benchmark_door_lights = true;
        else if (strcmp(argv[i], "--fixed-ticks") == 0) amiga_benchmark_fixed_ticks = true;
        else if (strcmp(argv[i], "--smooth-water") == 0) water_refraction_override = 1;
        else if (strcmp(argv[i], "--original-water") == 0) water_refraction_override = 0;
        else if (strcmp(argv[i], "--barrel-blast") == 0) amiga_benchmark_barrel = 1;
        else if (strcmp(argv[i], "--barrel-close") == 0) amiga_benchmark_barrel = 2;
        else if (strcmp(argv[i], "--barrel-distance") == 0 && i+1<argc) {
            int distance=atoi(argv[++i]);
            if(distance>=32 && distance<=512)amiga_benchmark_barrel_distance=distance;
        }
        else if (strcmp(argv[i], "--no-gun-cache") == 0) amiga_disable_gun_cache = true;
        else if (strcmp(argv[i], "--verify-gun-cache") == 0) amiga_verify_gun_cache = true;
        else if (strcmp(argv[i], "--verify-water-filter") == 0) amiga_verify_water_filter = true;
        else if (strcmp(argv[i], "--fps-log") == 0) amiga_fps_log = true;
        else if (strcmp(argv[i], "--p96-copy") == 0) p96_copy = true;
        else if (strcmp(argv[i], "--cgx-copy") == 0) p96_copy = false;
        else if (strcmp(argv[i], "--direct-rtg") == 0) direct_rtg_override = 1;
        else if (strcmp(argv[i], "--fast-ram-raster") == 0) direct_rtg_override = 0;
    }
    bool ram=amiga_music_options.source==AMIGA_MUSIC_RAM;
    bool wav=amiga_music_options.source==AMIGA_MUSIC_WAV;
    if((ram || amiga_music_options.benchmark_file || amiga_music_options.trace || amiga_music_options.baseline_ms ||
        amiga_music_options.read_stall_ms || amiga_music_options.paula_stall_ms || amiga_music_options.benchmark_once) &&
       amiga_benchmark_frames<=0) {
        fprintf(stderr,"Music measurement options require --benchmark with a positive frame count\n");
        exit(1);
    }
    if(((amiga_music_options.benchmark_file || amiga_music_options.benchmark_once || amiga_music_options.paula_stall_ms) &&
        !wav && !ram) || (amiga_music_options.read_stall_ms && !wav)) {
        fprintf(stderr,"Select --music wav or --music ram for a music benchmark file, one-shot or Paula stall. A reader stall requires wav.\n");
        exit(1);
    }
}

int SDL_SetError(const char *format, ...)
{
    va_list args;
    va_start(args, format);
    vsnprintf(last_error, sizeof last_error, format, args);
    va_end(args);
    return -1;
}
const char *SDL_GetError(void) { return last_error; }
void SDL_free(void *p) { free(p); }
char *SDL_getenv(const char *name)
{
    if (profile_render && strcmp(name,"AB3D_PROFILE_RENDER")==0) return "1";
    if (profile_render && strcmp(name,"AB3D_PROFILE_RENDER_EVERY_MS")==0) return "5000";
    return getenv(name);
}
char *SDL_GetBasePath(void)
{
    char *path = malloc(sizeof "PROGDIR:");
    if (path) strcpy(path, "PROGDIR:");
    return path;
}
size_t SDL_strlcpy(char *dst, const char *src, size_t capacity)
{
    size_t n = strlen(src);
    if (capacity) {
        size_t copy = n < capacity - 1 ? n : capacity - 1;
        memcpy(dst, src, copy); dst[copy] = 0;
    }
    return n;
}
float SDL_sqrtf(float value) { return sqrtf(value); }
/* Low-level SDL allocations can be optional. Preserve their diagnostic for
 * the caller, which reports a fatal error if the allocation is required. */
void amiga_report_fast_memory_failure(const char *purpose,size_t bytes)
{
    ULONG free_bytes=AvailMem(MEMF_FAST),largest=AvailMem(MEMF_FAST|MEMF_LARGEST);
    unsigned long needed=(unsigned long)(bytes/1024+(bytes%1024!=0));
    fprintf(stderr,"[MEMORY] Insufficient Fast RAM for %s. Required memory: %lu KiB. "
        "Available: %lu KiB (largest block %lu KiB).\n",
        purpose,needed,(unsigned long)(free_bytes/1024),(unsigned long)(largest/1024));
    fflush(stderr);
    SDL_SetError("Insufficient Fast RAM for %s.\nRequired: %lu KiB. Available: %lu KiB.\nLargest block: %lu KiB.",
        purpose,needed,(unsigned long)(free_bytes/1024),(unsigned long)(largest/1024));
}

void amiga_show_fatal_error(const char *message)
{
    /* Release Paula and RTG resources even if startup only partly completed.
     * This also leaves more memory for the Workbench error requester. */
    audio_shutdown();
    SDL_Quit();
    if (amiga_benchmark_frames) return;

    char text[896], wrapped[1024];
    snprintf(text, sizeof text, "%s\n\n%s", message, ab3d_log_file_ready() ?
        "See ab3d.log in the game directory." : "The game log was unavailable.");

    /* Keep requester lines short enough for low-resolution public screens,
     * including long asset paths with no spaces. */
    size_t out = 0, column = 0, space = SIZE_MAX;
    for (const char *p = text; *p && out + 2 < sizeof wrapped; ++p) {
        if (*p == '\n') { column = 0; space = SIZE_MAX; }
        else if (column == 38) {
            if (space != SIZE_MAX) {
                wrapped[space] = '\n';
                column = out - space - 1;
            } else {
                wrapped[out++] = '\n';
                column = 0;
            }
            space = SIZE_MAX;
        }
        if (*p == ' ') {
            if (!column) continue;
            space = out;
        }
        wrapped[out++] = *p;
        if (*p != '\n') ++column;
    }
    wrapped[out] = 0;

    IntuitionBase = (struct IntuitionBase *)OpenLibrary("intuition.library", 36);
    LONG result = -1;
    if (IntuitionBase) {
        struct EasyStruct request = {sizeof request, 0, (STRPTR)"Alien Breed 3D - Error",
            (STRPTR)"%s", (STRPTR)"OK"};
        ULONG args[] = {(ULONG)(uintptr_t)wrapped};
        result = EasyRequestArgs(NULL, &request, NULL, args);
        CloseLibrary((struct Library *)IntuitionBase);
        IntuitionBase = NULL;
    }
    if (result < 0) {
        BPTR console = Open("CON:0/0/640/180/Alien Breed 3D error/CLOSE/WAIT", MODE_NEWFILE);
        BPTR output = console ? console : Output();
        if (output) Write(output, wrapped, strlen(wrapped));
        if (console) Close(console);
    }
}

void *SDL_LoadFile(const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (!file) { SDL_SetError("Cannot open %s",path); return NULL; }
    if (fseek(file, 0, SEEK_END) != 0) { fclose(file); SDL_SetError("Cannot seek %s",path); return NULL; }
    long bytes = ftell(file);
    if (bytes < 0) { fclose(file); SDL_SetError("Cannot read size of %s",path); return NULL; }
    rewind(file);
    unsigned char *data = malloc((size_t)bytes + 1);
    if(!data)amiga_report_fast_memory_failure(path,(size_t)bytes+1);
    if (data && fread(data, 1, (size_t)bytes, file) != (size_t)bytes) {
        free(data); data = NULL; SDL_SetError("Cannot read %s",path);
    }
    fclose(file);
    if (data) { data[bytes] = 0; if (size) *size = (size_t)bytes; }
    return data;
}

Uint64 SDL_GetPerformanceCounter(void)
{
    struct EClockVal now;
    ReadEClock(&now);
    return ((uint64_t)now.ev_hi << 32) | now.ev_lo;
}
Uint64 SDL_GetPerformanceFrequency(void) { return clock_frequency; }
uint64_t amiga_clock_us(void)
{
    return (SDL_GetPerformanceCounter() - clock_start) * UINT64_C(1000000) / clock_frequency;
}
Uint32 SDL_GetTicks(void)
{
    uint64_t elapsed=SDL_GetPerformanceCounter()-clock_start;
    if(elapsed<=UINT32_MAX) {
        uint32_t ticks=(uint32_t)elapsed;
        uint32_t seconds=ticks/clock_frequency;
        return seconds*1000+(ticks-seconds*clock_frequency)*1000/clock_frequency;
    }
    return (Uint32)(elapsed*1000/clock_frequency);
}
void SDL_Delay(Uint32 ms)
{
    while (ms) {
        unsigned slice = ms > 10 ? 10 : ms;
        clock_request->tr_node.io_Command = TR_ADDREQUEST;
        clock_request->tr_time.tv_secs = 0;
        clock_request->tr_time.tv_micro = slice * 1000;
        DoIO(&clock_request->tr_node);
        ms -= slice;
    }
}
/* Let the OS schedule other ready tasks even when a rendered frame took
 * longer than the RTG refresh interval and the flip completed immediately. */
void amiga_yield_game_task(void)
{
    uint64_t start=amiga_benchmark_frames>0?SDL_GetPerformanceCounter():0;
    clock_request->tr_node.io_Command=TR_ADDREQUEST;
    clock_request->tr_time.tv_secs=0;
    clock_request->tr_time.tv_micro=100;
    DoIO(&clock_request->tr_node);
    if(start)amiga_profile_stage(AMIGA_STAGE_YIELD,start);
}
bool amiga_profile_active(void) { return amiga_benchmark_frames>0 || profile_render || amiga_coarse_profile; }
void amiga_record_render(uint64_t elapsed_ticks) { render_ticks += elapsed_ticks; ++render_count; }
static void record_timing(FrameTiming *timing,uint64_t ticks)
{
    uint64_t ms=ticks*1000/clock_frequency;
    ++timing->histogram[ms<255?(unsigned)ms:255];
    ++timing->count;
    if(ticks>timing->worst)timing->worst=ticks;
}

void amiga_record_present(uint64_t start,uint64_t end)
{
    present_ticks+=end-start;
    ++present_count;
    if(amiga_benchmark_frames>0) {
        if(last_present) {
            uint64_t interval=end-last_present;
            record_timing(&present_intervals,interval);
            unsigned refresh=selected_display.refresh_rate>0?selected_display.refresh_rate:
                             (GfxBase->DisplayFlags&PAL)?50:60;
            if(interval*refresh>clock_frequency+refresh)++late_presents;
            if(amiga_music_options.baseline_ms && interval*2000>(uint64_t)clock_frequency*amiga_music_options.baseline_ms*3)
                ++slow_presents;
        }
        last_present=end;
    }
}

void amiga_record_frame_time(const GameState *state,uint64_t ticks,uint64_t start,uint64_t end)
{
    uint64_t ms=ticks*1000/clock_frequency;
    ++frame_time_histogram[ms<255?(unsigned)ms:255];
    ++frame_time_count;
    if(ticks*30>clock_frequency)++frames_over_33ms;
    /* Normal level transitions suppress the first two rendered frames. */
    if(frame_time_count>2) {
        uint64_t elapsed=end-start,presentation=present_ticks-frame_present_ticks;
        record_timing(&frame_work,elapsed>presentation?elapsed-presentation:0);
        if(ticks*20>clock_frequency)++frames_over_50ms;
        if(ticks*15>clock_frequency)++frames_over_66ms;
        uint64_t logic=coarse_ticks[AMIGA_STAGE_LOGIC]-frame_stage_ticks[AMIGA_STAGE_LOGIC];
        uint64_t yield=coarse_ticks[AMIGA_STAGE_YIELD]-frame_stage_ticks[AMIGA_STAGE_YIELD];
        uint64_t audio=coarse_ticks[AMIGA_STAGE_AUDIO_CALL]-frame_stage_ticks[AMIGA_STAGE_AUDIO_CALL];
        if(logic>max_logic_ticks)max_logic_ticks=logic;
        if(yield>max_yield_ticks)max_yield_ticks=yield;
        if(audio>max_audio_ticks)max_audio_ticks=audio;
        if(amiga_coarse_profile) {
            uint64_t object=coarse_ticks[AMIGA_STAGE_OBJECT]-frame_stage_ticks[AMIGA_STAGE_OBJECT];
            uint64_t billboard=coarse_ticks[AMIGA_STAGE_BILLBOARD]-frame_stage_ticks[AMIGA_STAGE_BILLBOARD];
            uint64_t index=coarse_ticks[AMIGA_STAGE_BILLBOARD_INDEX]-frame_stage_ticks[AMIGA_STAGE_BILLBOARD_INDEX];
            if(object>max_object_ticks)max_object_ticks=object;
            if(billboard>max_billboard_ticks)max_billboard_ticks=billboard;
            if(index>max_billboard_index_ticks)max_billboard_index_ticks=index;
        }
    }
    if(frame_time_count>2 && ticks>worst_steady_ticks) {
        amiga_wav_stream_capture_reads(end-ticks,end);
        worst_steady_ticks=ticks;
        steady_render_ticks=render_ticks-frame_render_ticks;
        steady_present_ticks=present_ticks-frame_present_ticks;
        steady_zone=state->plr1.zone;
        steady_angle=state->plr1.angpos;
        steady_hit=state->mode==MODE_SLAVE?state->hitcol2:state->hitcol;
        steady_water=renderer_get_last_fill_screen_water();
        steady_x=state->plr1.xoff;
        steady_z=state->plr1.zoff;
        for(unsigned i=0;i<AMIGA_STAGE_COUNT;++i)
            steady_stage_ticks[i]=coarse_ticks[i]-frame_stage_ticks[i];
    }
    if(amiga_benchmark_barrel && frame_time_count>=25 && blast_trace_count<64) {
        AmigaBlastTrace *trace=&blast_trace[blast_trace_count++];
        trace->frame=frame_time_count;
        trace->lit=state->level.blast_light[0].active || state->level.blast_light[1].active;
        trace->ticks=ticks;
        for(unsigned i=0;i<AMIGA_STAGE_COUNT;++i)
            trace->stages[i]=coarse_ticks[i]-frame_stage_ticks[i];
    }
    memcpy(frame_stage_ticks,coarse_ticks,sizeof frame_stage_ticks);
    if(ticks>worst_frame_ticks) {
        worst_frame_ticks=ticks;
        worst_frame_render=render_ticks-frame_render_ticks;
        worst_frame_present=present_ticks-frame_present_ticks;
        worst_frame_zone=state->plr1.zone;
        worst_frame_angle=state->plr1.angpos;
        worst_frame_x=state->plr1.xoff;
        worst_frame_z=state->plr1.zoff;
    }
    frame_render_ticks=render_ticks;
    frame_present_ticks=present_ticks;
}

void amiga_record_hud_fps(unsigned fps)
{
    if(++hud_samples>1) {
        if(fps<hud_min_fps)hud_min_fps=fps;
        if(fps<30)++hud_below_30;
    }
}

static unsigned percentile_ms(const unsigned *histogram,unsigned count,uint64_t worst,unsigned percentile)
{
    unsigned rank=(unsigned)(((uint64_t)count*percentile+99)/100);
    unsigned total=0;
    for(unsigned i=0;i<256;++i) {
        total+=histogram[i];
        if(total>=rank) {
            if(i<255)return i+1;
            return (unsigned)((worst*1000+clock_frequency-1)/clock_frequency);
        }
    }
    return 256;
}

static void report_timing(const char *label,const FrameTiming *timing)
{
    printf("[" AMIGA_DISPLAY_NAME " BENCH] %s samples=%u median<=%u ms p95<=%u ms p99<=%u ms worst=%lu us\n",
           label,timing->count,percentile_ms(timing->histogram,timing->count,timing->worst,50),
           percentile_ms(timing->histogram,timing->count,timing->worst,95),
           percentile_ms(timing->histogram,timing->count,timing->worst,99),
           (unsigned long)(timing->worst*1000000/clock_frequency));
}

void amiga_profile_stage(unsigned stage,uint64_t start)
{
    coarse_ticks[stage]+=SDL_GetPerformanceCounter()-start;
}
void amiga_reset_profile(void)
{
    render_ticks = present_ticks = 0;
    render_count = present_count = 0;
    upload_wait_ticks = upload_copy_ticks = upload_flip_ticks = 0;
    upload_count = direct_count = flip_retries = 0;
    flip_retry_ticks=0;
    memset(coarse_ticks, 0, sizeof coarse_ticks);
    memset(sample_ticks, 0, sizeof sample_ticks);
    sample_render_ticks=0;
    sample_render_count=sample_direct_count=0;
    memset(frame_time_histogram,0,sizeof frame_time_histogram);
    frame_time_count=frames_over_33ms=0;
    present_intervals=(FrameTiming){0};
    frame_work=(FrameTiming){0};
    last_present=0;
    late_presents=slow_presents=0;
    blast_trace_count=0;
    amiga_native_poly_fast=amiga_native_poly_verified=0;
    frames_over_50ms=frames_over_66ms=0;
    max_logic_ticks=max_yield_ticks=max_audio_ticks=0;
    max_object_ticks=max_billboard_ticks=max_billboard_index_ticks=0;
    hud_samples=hud_below_30=0;hud_min_fps=UINT_MAX;
    amiga_order_side_reuses=amiga_order_reuses_verified=0;
    worst_steady_ticks=steady_render_ticks=steady_present_ticks=0;
    memset(frame_stage_ticks,0,sizeof frame_stage_ticks);
    memset(steady_stage_ticks,0,sizeof steady_stage_ticks);
    worst_frame_ticks=worst_frame_render=worst_frame_present=0;
    frame_render_ticks=frame_present_ticks=0;
}
/* Record the same 250 ms measurement used by the on-screen FPS counter.
 * Without coarse profiling this adds no timing calls to the raster loops. */
void amiga_report_fps_sample(const GameState *state,unsigned frames,uint64_t ticks,uint64_t slowest)
{
    unsigned long ms=(unsigned long)(ticks*1000/clock_frequency);
    printf("[" AMIGA_DISPLAY_NAME " FPS] %u frames/%lu ms fps=%u zone=%d pos=(%ld,%ld) angle=%d hit=%d water=%d energy=%d slowest=%lu us\n",
        frames,ms,state->fps_display,state->plr1.zone,(long)state->plr1.xoff,(long)state->plr1.zoff,
        state->plr1.angpos,state->hitcol,renderer_get_last_fill_screen_water(),state->plr1.energy,
        (unsigned long)(slowest*1000000/clock_frequency));
    if(amiga_coarse_profile && render_count>sample_render_count) {
        uint64_t denominator=(uint64_t)(render_count-sample_render_count)*clock_frequency;
        printf("[" AMIGA_DISPLAY_NAME " SAMPLE] render=%lu wall=%lu floor=%lu object=%lu hud=%lu logic=%lu direct=%u/%u\n",
            (unsigned long)((render_ticks-sample_render_ticks)*1000000/denominator),
            (unsigned long)((coarse_ticks[AMIGA_STAGE_WALL]-sample_ticks[AMIGA_STAGE_WALL])*1000000/denominator),
            (unsigned long)((coarse_ticks[AMIGA_STAGE_FLOOR]-sample_ticks[AMIGA_STAGE_FLOOR])*1000000/denominator),
            (unsigned long)((coarse_ticks[AMIGA_STAGE_OBJECT]-sample_ticks[AMIGA_STAGE_OBJECT])*1000000/denominator),
            (unsigned long)((coarse_ticks[AMIGA_STAGE_HUD]-sample_ticks[AMIGA_STAGE_HUD])*1000000/denominator),
            (unsigned long)((coarse_ticks[AMIGA_STAGE_LOGIC]-sample_ticks[AMIGA_STAGE_LOGIC])*1000000/denominator),
            direct_count-sample_direct_count,render_count-sample_render_count);
        memcpy(sample_ticks,coarse_ticks,sizeof sample_ticks);
        sample_render_count=render_count;
        sample_direct_count=direct_count;
        sample_render_ticks=render_ticks;
    }
}
void amiga_report_profile(void)
{
    if(frame_time_count) {
        printf("[" AMIGA_DISPLAY_NAME " LATENCY] frames=%u over_33.3ms=%u p95<=%u ms p99<=%u ms worst=%lu us render=%lu us present=%lu us zone=%d pos=(%ld,%ld) angle=%d\n",
            frame_time_count,frames_over_33ms,percentile_ms(frame_time_histogram,frame_time_count,worst_frame_ticks,95),
            percentile_ms(frame_time_histogram,frame_time_count,worst_frame_ticks,99),
            (unsigned long)(worst_frame_ticks*1000000/clock_frequency),
            (unsigned long)(worst_frame_render*1000000/clock_frequency),
            (unsigned long)(worst_frame_present*1000000/clock_frequency),
            worst_frame_zone,(long)worst_frame_x,(long)worst_frame_z,worst_frame_angle);
        if(frame_time_count>2)
            printf("[" AMIGA_DISPLAY_NAME " STEADY] worst=%lu us zone=%d pos=(%ld,%ld) angle=%d render=%lu us present=%lu us over_50ms=%u over_66.7ms=%u (excluding first two frames)\n",
                (unsigned long)(worst_steady_ticks*1000000/clock_frequency),steady_zone,
                (long)steady_x,(long)steady_z,steady_angle,
                (unsigned long)(steady_render_ticks*1000000/clock_frequency),
                (unsigned long)(steady_present_ticks*1000000/clock_frequency),
                frames_over_50ms,frames_over_66ms);
    }
    if(present_intervals.count) {
        report_timing("presentation interval",&present_intervals);
        printf("[" AMIGA_DISPLAY_NAME " BENCH] late_present_intervals=%u\n",late_presents);
        if(amiga_music_options.baseline_ms)
            printf("[" AMIGA_DISPLAY_NAME " BENCH] intervals_over_1.5x_baseline=%u baseline_ms=%u\n",
                   slow_presents,amiga_music_options.baseline_ms);
    }
    if(frame_work.count)report_timing("frame work excluding presentation",&frame_work);
    printf("[" AMIGA_DISPLAY_NAME " PROFILE] render=%lu us/frame (%u), present=%lu us/frame (%u)\n",
           (unsigned long)(render_count && clock_frequency ? render_ticks*1000000/((uint64_t)render_count*clock_frequency) : 0), render_count,
           (unsigned long)(present_count && clock_frequency ? present_ticks*1000000/((uint64_t)present_count*clock_frequency) : 0), present_count);
    if (upload_count && clock_frequency) {
        uint64_t denominator = (uint64_t)upload_count * clock_frequency;
        printf("[" AMIGA_DISPLAY_NAME " PROFILE] page wait=%lu us, upload=%lu us, flip=%lu us, direct=%u/%u\n",
               (unsigned long)(upload_wait_ticks*1000000/denominator),
               (unsigned long)(upload_copy_ticks*1000000/denominator),
               (unsigned long)(upload_flip_ticks*1000000/denominator), direct_count, upload_count);
    }
    if(upload_count && clock_frequency)
        printf("[" AMIGA_DISPLAY_NAME " FLIP] retries=%u wait=%lu us\n",flip_retries,
            (unsigned long)(flip_retry_ticks*1000000/clock_frequency));
    if(frame_time_count>2 && clock_frequency)
        printf("[" AMIGA_DISPLAY_NAME " STEADY WORK] logic=%lu us hud+copy=%lu us yield=%lu us benchmark_audio=%lu us audio_calls=%lu us\n",
            (unsigned long)(steady_stage_ticks[AMIGA_STAGE_LOGIC]*1000000/clock_frequency),
            (unsigned long)(steady_stage_ticks[AMIGA_STAGE_HUD]*1000000/clock_frequency),
            (unsigned long)(steady_stage_ticks[AMIGA_STAGE_YIELD]*1000000/clock_frequency),
            (unsigned long)(steady_stage_ticks[AMIGA_STAGE_BENCH_AUDIO]*1000000/clock_frequency),
            (unsigned long)(steady_stage_ticks[AMIGA_STAGE_AUDIO_CALL]*1000000/clock_frequency));
    if(frame_time_count>2 && clock_frequency)
        printf("[" AMIGA_DISPLAY_NAME " WORK MAX] logic=%lu us yield=%lu us audio_calls=%lu us\n",
            (unsigned long)(max_logic_ticks*1000000/clock_frequency),
            (unsigned long)(max_yield_ticks*1000000/clock_frequency),
            (unsigned long)(max_audio_ticks*1000000/clock_frequency));
    if(hud_samples>1)
        printf("[" AMIGA_DISPLAY_NAME " HUD FPS] minimum=%u samples=%u below30=%u (excluding first sample)\n",
            hud_min_fps,hud_samples-1,hud_below_30);
    if(amiga_coarse_profile && render_count && clock_frequency) {
        static const char *names[AMIGA_STAGE_COUNT]={"setup","world","backdrop","wall","floor","object","hud+copy","logic","zone order","AI","history","flash","water","floor raster","yield","benchmark audio","audio calls","billboard draw","billboard clip","billboard index","blast","object select","billboard narrowing","sprite groups","sprite rows","sprite columns","polygon","water tint","water spans","viewer occluder"};
        for(unsigned i=0;i<AMIGA_STAGE_COUNT;i++)
            printf("[" AMIGA_DISPLAY_NAME " STAGE] %s=%lu us/frame\n",names[i],
                (unsigned long)(coarse_ticks[i]*1000000/((uint64_t)render_count*clock_frequency)));
        printf("[" AMIGA_DISPLAY_NAME " OBJECT MAX] object=%lu us billboard=%lu us index=%lu us\n",
            (unsigned long)(max_object_ticks*1000000/clock_frequency),
            (unsigned long)(max_billboard_ticks*1000000/clock_frequency),
            (unsigned long)(max_billboard_index_ticks*1000000/clock_frequency));
        if(worst_steady_ticks)printf("[" AMIGA_DISPLAY_NAME " SLOW] hit=%d water=%d\n",steady_hit,steady_water);
        if(worst_steady_ticks)for(unsigned i=0;i<AMIGA_STAGE_COUNT;++i)
            printf("[" AMIGA_DISPLAY_NAME " SLOW] %s=%lu us\n",names[i],(unsigned long)(steady_stage_ticks[i]*1000000/clock_frequency));
    }
    if(amiga_benchmark_barrel)for(unsigned i=0;i<blast_trace_count;++i) {
        const AmigaBlastTrace *trace=&blast_trace[i];
        printf("[" AMIGA_DISPLAY_NAME " BLAST] frame=%u lit=%u total=%lu logic=%lu blast=%lu wall=%lu floor=%lu sprite=%lu flash=%lu audio=%lu us\n",
            trace->frame,trace->lit,(unsigned long)(trace->ticks*1000000/clock_frequency),
            (unsigned long)(trace->stages[AMIGA_STAGE_LOGIC]*1000000/clock_frequency),
            (unsigned long)(trace->stages[AMIGA_STAGE_BLAST]*1000000/clock_frequency),
            (unsigned long)(trace->stages[AMIGA_STAGE_WALL]*1000000/clock_frequency),
            (unsigned long)(trace->stages[AMIGA_STAGE_FLOOR]*1000000/clock_frequency),
            (unsigned long)(trace->stages[AMIGA_STAGE_BILLBOARD]*1000000/clock_frequency),
            (unsigned long)(trace->stages[AMIGA_STAGE_FLASH]*1000000/clock_frequency),
            (unsigned long)(trace->stages[AMIGA_STAGE_AUDIO_CALL]*1000000/clock_frequency));
        if(amiga_coarse_profile)printf("[" AMIGA_DISPLAY_NAME " BLAST RASTER] frame=%u object=%lu select=%lu narrow=%lu index=%lu groups=%lu rows=%lu columns=%lu us\n",
            trace->frame,(unsigned long)(trace->stages[AMIGA_STAGE_OBJECT]*1000000/clock_frequency),
            (unsigned long)(trace->stages[AMIGA_STAGE_OBJECT_SELECT]*1000000/clock_frequency),
            (unsigned long)(trace->stages[AMIGA_STAGE_BILLBOARD_NARROW]*1000000/clock_frequency),
            (unsigned long)(trace->stages[AMIGA_STAGE_BILLBOARD_INDEX]*1000000/clock_frequency),
            (unsigned long)(trace->stages[AMIGA_STAGE_SPRITE_GROUPS]*1000000/clock_frequency),
            (unsigned long)(trace->stages[AMIGA_STAGE_SPRITE_ROWS]*1000000/clock_frequency),
            (unsigned long)(trace->stages[AMIGA_STAGE_SPRITE_COLUMNS]*1000000/clock_frequency));
    }
    printf("[" AMIGA_DISPLAY_NAME " ORDER] moved-position reuses=%u verified=%u\n",
        amiga_order_side_reuses,amiga_order_reuses_verified);
    printf("[" AMIGA_DISPLAY_NAME "] Native polygon triangles=%u verified=%u\n",amiga_native_poly_fast,amiga_native_poly_verified);
    amiga_raster_report_cache();
    renderer_amiga_scene_report();
    amiga_audio_report();
    if(amiga_benchmark_frames>0)amiga_music_report();
}

void SDL_SetMainReady(void) {}
int SDL_Init(Uint32 flags)
{
    if (!TimerBase) {
        clock_port = CreateMsgPort();
        if (clock_port) clock_request = CreateIORequest(clock_port, sizeof *clock_request);
        if (!clock_request) return SDL_SetError("Cannot allocate timer.device request (out of memory)");
        if (OpenDevice(TIMERNAME, UNIT_MICROHZ, &clock_request->tr_node, 0))
            return SDL_SetError("Cannot open timer.device");
        TimerBase = clock_request->tr_node.io_Device;
        struct EClockVal now;
        clock_frequency = ReadEClock(&now);
        clock_start = ((uint64_t)now.ev_hi << 32) | now.ev_lo;
        if (!clock_frequency) return SDL_SetError("No EClock");
    }
    if (flags & SDL_INIT_VIDEO) {
        if (!IntuitionBase) IntuitionBase = (struct IntuitionBase *)OpenLibrary("intuition.library", 39);
        if (!GfxBase) GfxBase = (struct GfxBase *)OpenLibrary("graphics.library", 39);
        if (!IntuitionBase) return SDL_SetError("Cannot open intuition.library v39. AmigaOS 3.x is required.");
        if (!GfxBase) return SDL_SetError("Cannot open graphics.library v39. AmigaOS 3.x is required.");
#ifdef AB3D_AMIGA_AGA
        if (!(GfxBase->ChipRevBits0 & GFXF_AA_LISA)) return SDL_SetError("The AGA executable requires an AGA chipset");
#else
        if (!CyberGfxBase) CyberGfxBase = OpenLibrary("cybergraphics.library", 40);
        if (!P96Base) P96Base = OpenLibrary("Picasso96API.library", 2);
        if (!CyberGfxBase) return SDL_SetError("Cannot open cybergraphics.library v40. Install a working Picasso96/CyberGraphX RTG driver.");
#endif
    }
    if ((flags & SDL_INIT_GAMECONTROLLER) && !LowLevelBase)
        LowLevelBase = OpenLibrary("lowlevel.library", 40);
    initialized |= flags;
    return 0;
}
int SDL_InitSubSystem(Uint32 flags) { return SDL_Init(flags); }
Uint32 SDL_WasInit(Uint32 flags) { return flags ? initialized & flags : initialized; }
void SDL_QuitSubSystem(Uint32 flags) { initialized &= ~flags; }
void SDL_Quit(void)
{
    if (amiga_window) SDL_DestroyWindow(amiga_window);
    if (amiga_game_window) SDL_DestroyWindow(amiga_game_window);
    if (LowLevelBase) { CloseLibrary(LowLevelBase); LowLevelBase = NULL; }
    if (P96Base) { CloseLibrary(P96Base); P96Base = NULL; }
    if (CyberGfxBase) { CloseLibrary(CyberGfxBase); CyberGfxBase = NULL; }
    if (GfxBase) { CloseLibrary((struct Library *)GfxBase); GfxBase = NULL; }
    if (IntuitionBase) { CloseLibrary((struct Library *)IntuitionBase); IntuitionBase = NULL; }
    if (TimerBase) { CloseDevice(&clock_request->tr_node); TimerBase = NULL; }
    if (clock_request) { DeleteIORequest(clock_request); clock_request = NULL; }
    if (clock_port) { DeleteMsgPort(clock_port); clock_port = NULL; }
    initialized = 0;
}

#ifndef AB3D_AMIGA_AGA
static bool supported_mode(ULONG mode)
{
    if (mode == INVALID_ID || !IsCyberModeID(mode)) return false;
    ULONG w = GetCyberIDAttr(CYBRIDATTR_WIDTH, mode), h = GetCyberIDAttr(CYBRIDATTR_HEIGHT, mode);
    ULONG d = GetCyberIDAttr(CYBRIDATTR_DEPTH, mode);
    return w >= 320 && h >= 200 && w <= 1920 && h <= 1200 && (d == 15 || d == 16 || d == 24 || d == 32);
}
static ULONG find_mode(unsigned w, unsigned h)
{
    static const unsigned depths[] = {16, 15, 32, 24};
    for (unsigned i = 0; i < sizeof depths / sizeof *depths; ++i) {
        if (request_depth && request_depth != depths[i] && !(request_depth==32 && depths[i]==24)) continue;
        ULONG mode = BestCModeIDTags(CYBRBIDTG_NominalWidth,w,CYBRBIDTG_NominalHeight,h,
            CYBRBIDTG_Depth,depths[i],TAG_DONE);
        if (supported_mode(mode) && GetCyberIDAttr(CYBRIDATTR_WIDTH,mode) == w &&
            GetCyberIDAttr(CYBRIDATTR_HEIGHT,mode) == h &&
            (GetCyberIDAttr(CYBRIDATTR_DEPTH,mode) == depths[i] ||
             (depths[i]==32 && GetCyberIDAttr(CYBRIDATTR_BPPIX,mode)==4)) &&
            (request_depth!=32 || GetCyberIDAttr(CYBRIDATTR_BPPIX,mode)==4)) return mode;
    }
    return INVALID_ID;
}
static ULONG mode_filter(struct Hook *hook, APTR req, APTR mode)
{
    (void)hook; (void)req;
    return supported_mode((ULONG)(uintptr_t)mode);
}
#endif
int amiga_select_mode(int *width, int *height)
{
    ULONG total=AvailMem(MEMF_FAST|MEMF_TOTAL),available=AvailMem(MEMF_FAST);
    printf("[MEMORY] Fast RAM: %lu KiB installed, %lu KiB available; 40 MB used in performance tests\n",
        (unsigned long)(total/1024),(unsigned long)(available/1024));
    if(available<320u*200u*2u)
        ab3d_out_of_memory("the smallest Amiga framebuffer",320u*200u*2u);
#ifdef AB3D_AMIGA_AGA
    int result = amiga_aga_mode(request_width, request_height, request_depth, &selected_display);
    if (result < 0) return result;
    *width = selected_display.w;
    *height = selected_display.h;
#else
    if (request_width > 0 && request_height > 0) {
        screen_mode = find_mode(request_width, request_height);
        if (screen_mode == INVALID_ID) return SDL_SetError("Requested RTG resolution %dx%d (depth %d, 0=automatic) is unavailable",
            request_width,request_height,request_depth);
    } else {
        AslBase = OpenLibrary("asl.library", 38);
        if (!AslBase) return SDL_SetError("Cannot open ASL screen mode requester");
        ULONG initial = find_mode(640, 480);
        if (initial == INVALID_ID) initial = find_mode(320, 240);
        if (initial == INVALID_ID) {
            for (ULONG id=NextDisplayInfo(INVALID_ID);id!=INVALID_ID;id=NextDisplayInfo(id)) {
                if (supported_mode(id)) { initial=id; break; }
            }
        }
        if (initial == INVALID_ID) {
            CloseLibrary(AslBase); AslBase=NULL;
            return SDL_SetError("No supported 15/16/24/32-bit RTG screen mode is available. Check your RTG driver and modes.");
        }
        struct Hook filter = {.h_Entry=(HOOKFUNC)HookEntry,.h_SubEntry=(HOOKFUNC)mode_filter};
        struct TagItem tags[] = {
            {ASLSM_TitleText,(ULONG)"Alien Breed 3D - RTG mode"},{ASLSM_PositiveText,(ULONG)"Play"},
            {ASLSM_FilterFunc,(ULONG)&filter},{ASLSM_PropertyMask,0},
            {ASLSM_MinWidth,320},{ASLSM_MinHeight,200},{ASLSM_MaxWidth,1920},{ASLSM_MaxHeight,1200},
            {ASLSM_MinDepth,15},{ASLSM_MaxDepth,32},
            {initial == INVALID_ID ? TAG_IGNORE : ASLSM_InitialDisplayID,initial},
            {ASLSM_InitialDisplayDepth,initial == INVALID_ID ? 16 : GetCyberIDAttr(CYBRIDATTR_DEPTH, initial)},
            {ASLSM_InitialAutoScroll,FALSE},{TAG_DONE,0}
        };
        struct ScreenModeRequester *req = AllocAslRequest(ASL_ScreenModeRequest, tags);
        int error = 0;
        if (!req) error = SDL_SetError("Cannot allocate screen requester (out of memory)");
        else {
            SetIoErr(0);
            if (AslRequest(req,NULL)) screen_mode = req->sm_DisplayID;
            else if (IoErr()) error = SDL_SetError("RTG screen requester failed (DOS error %ld)",(long)IoErr());
            FreeAslRequest(req);
        }
        CloseLibrary(AslBase); AslBase = NULL;
        if (error) return error;
        if (screen_mode == INVALID_ID) return 0;
        if (!supported_mode(screen_mode)) return SDL_SetError("Unsupported RTG mode");
    }
    *width = GetCyberIDAttr(CYBRIDATTR_WIDTH, screen_mode);
    *height = GetCyberIDAttr(CYBRIDATTR_HEIGHT, screen_mode);
    printf("[RTG] Selected %dx%d, depth %lu (%lu-bit storage)\n", *width,*height,
           GetCyberIDAttr(CYBRIDATTR_DEPTH,screen_mode),8*GetCyberIDAttr(CYBRIDATTR_BPPIX,screen_mode));
    /* Compose in cached Fast RAM on every RTG board. Keep the selected board
     * name for diagnostics and the explicit direct-rendering comparison. */
    const char *board = NULL;
    if (P96Base && p96GetModeIDAttr(screen_mode,P96IDA_ISP96)) {
        ULONG name = p96GetModeIDAttr(screen_mode,P96IDA_BOARDNAME);
        if (name && name != ~0UL) board = (const char *)(uintptr_t)name;
    }
    amiga_direct_rtg = direct_rtg_override == 1;
    printf("[RTG] Board: %s, rendering: %s%s\n", board?board:"unknown",
        amiga_direct_rtg?"direct RTG when available":"Fast RAM with frame upload",
        direct_rtg_override<0?"":" (command-line override)");
    selected_display=(SDL_DisplayMode){SDL_PIXELFORMAT_RGB565,*width,*height,50,NULL};
#endif
    return 1;
}

void amiga_apply_settings(GameState *state)
{
    if(water_refraction_override>=0)renderer_smooth_water=water_refraction_override!=0;
    if (!selected_display.w) return;
    state->cfg_render_width = selected_display.w;
    state->cfg_render_height = selected_display.h;
    state->cfg_supersampling = 1;
    state->cfg_render_threads = false;
    state->cfg_weapon_post_gl = false;
    if (amiga_benchmark_level > 0 && amiga_benchmark_level <= MAX_LEVELS)
        state->cfg_start_level = amiga_benchmark_level - 1;
}

enum { FLIP_SAFE=1, FLIP_DISPLAYED=2 };
static void finish_flip(SDL_Window *w, unsigned required)
{
    while (w->pending & required) {
        struct Message *msg;
        while ((msg = GetMsg(w->flip_port))) {
            struct DBufInfo *info = w->pages[w->front]->sb_DBufInfo;
            if (msg == &info->dbi_SafeMessage) w->pending &= ~FLIP_SAFE;
            if (msg == &info->dbi_DispMessage) w->pending &= ~FLIP_DISPLAYED;
        }
        if(w->pending & required)WaitPort(w->flip_port);
    }
}

/* SafeMessage permits writing the old buffer. DispMessage is only needed
 * before requesting the next swap, allowing rendering to overlap the
 * display of the previous page. A temporary Intuition refusal can be
 * retried after a timer yield without waiting a whole chipset frame. */
static void present_page(SDL_Window *w)
{
    finish_flip(w,FLIP_DISPLAYED);
    unsigned back=w->front^1;
    if(!ChangeScreenBuffer(w->screen,w->pages[back])) {
        bool measure=amiga_profile_active();
        uint64_t start=measure?SDL_GetPerformanceCounter():0;
        do {
            ++flip_retries;
            SDL_Delay(1);
        } while(!ChangeScreenBuffer(w->screen,w->pages[back]));
        if(measure)flip_retry_ticks+=SDL_GetPerformanceCounter()-start;
    }
    w->front=back;
    w->pending=FLIP_SAFE|FLIP_DISPLAYED;
}

static void release_pages(SDL_Window *w)
{
    if (w->pending) finish_flip(w, FLIP_SAFE | FLIP_DISPLAYED);
    if (w->front == 1 && w->pages[0]) {
        while (!ChangeScreenBuffer(w->screen,w->pages[0])) WaitTOF();
        w->front = 0; w->pending = FLIP_SAFE | FLIP_DISPLAYED;
        finish_flip(w,FLIP_SAFE | FLIP_DISPLAYED);
    }
    for (unsigned i=0;i<2;i++) if (w->pages[i]) {
        struct DBufInfo *info=w->pages[i]->sb_DBufInfo;
        info->dbi_SafeMessage.mn_ReplyPort=NULL;
        info->dbi_DispMessage.mn_ReplyPort=NULL;
        FreeScreenBuffer(w->screen,w->pages[i]); w->pages[i]=NULL;
    }
    if (w->flip_port) DeleteMsgPort(w->flip_port);
    w->flip_port=NULL;
}
static void allocate_pages(SDL_Window *w, struct BitMap *bitmaps)
{
#ifndef AB3D_AMIGA_AGA
    struct DisplayInfo info={0};
    if (!GetDisplayInfoData(NULL,(UBYTE *)&info,sizeof info,DTAG_DISP,screen_mode) || !(info.PropertyFlags&DIPF_IS_DBUFFER)) return;
#endif
    w->flip_port=CreateMsgPort();
    if (!w->flip_port) return;
    w->pages[0]=AllocScreenBuffer(w->screen,bitmaps,bitmaps ? 0 : SB_SCREEN_BITMAP);
    if (w->pages[0]) w->pages[1]=AllocScreenBuffer(w->screen,bitmaps ? &bitmaps[1] : NULL,bitmaps ? 0 : SB_COPY_BITMAP);
    if (!w->pages[1]) { release_pages(w); return; }
    for(unsigned i=0;i<2;i++) {
        struct DBufInfo *b=w->pages[i]->sb_DBufInfo;
        b->dbi_SafeMessage.mn_ReplyPort=w->flip_port;
        b->dbi_DispMessage.mn_ReplyPort=w->flip_port;
    }
}
SDL_Window *SDL_CreateWindow(const char *title,int x,int y,int width,int height,Uint32 flags)
{
    (void)x;(void)y;(void)flags;
    SDL_Window *w=calloc(1,sizeof *w);
    if (!w) { amiga_report_fast_memory_failure("Amiga window",sizeof *w); return NULL; }
    w->width=width;w->height=height;
    ULONG idcmp=IDCMP_RAWKEY|IDCMP_MOUSEMOVE|IDCMP_DELTAMOVE|IDCMP_MOUSEBUTTONS|IDCMP_ACTIVEWINDOW|IDCMP_INACTIVEWINDOW;
    if(IntuitionBase->LibNode.lib_Version>=47) idcmp|=IDCMP_EXTENDEDMOUSE;
#ifdef AB3D_AMIGA_AGA
    if (!amiga_aga_open(w,title)) { SDL_DestroyWindow(w); return NULL; }
#else
    ULONG depth=GetCyberIDAttr(CYBRIDATTR_DEPTH, screen_mode);
    ULONG screen_error=0;
    w->screen=OpenScreenTags(NULL, SA_DisplayID,screen_mode,SA_Width,width,SA_Height,height,
        SA_ErrorCode,(ULONG)&screen_error,
        SA_Depth,depth,SA_Type,CUSTOMSCREEN,SA_Quiet,TRUE,SA_ShowTitle,FALSE,SA_Title,(ULONG)title,TAG_DONE);
#endif
    if (w->screen) w->window=OpenWindowTags(NULL,WA_CustomScreen,(ULONG)w->screen,
        WA_Left,0,WA_Top,0,WA_Width,width,WA_Height,height,WA_Borderless,TRUE,WA_Activate,TRUE,
        WA_RMBTrap,TRUE,WA_ReportMouse,TRUE,
        WA_IDCMP,idcmp,TAG_DONE);
    if (!w->window) {
#ifdef AB3D_AMIGA_AGA
        SDL_DestroyWindow(w);
        SDL_SetError("Cannot open the AGA input window");
#else
        bool screen_open=w->screen!=NULL;
        SDL_DestroyWindow(w);
        if (screen_error==OSERR_NOCHIPMEM)
            SDL_SetError("Insufficient Chip RAM for RTG screen (%lu KiB available)",(unsigned long)(AvailMem(MEMF_CHIP)/1024));
        else if (screen_error==OSERR_NOMEM)
            SDL_SetError("Insufficient RAM for RTG screen (%lu KiB Fast RAM available)",(unsigned long)(AvailMem(MEMF_FAST)/1024));
        else if (screen_error==OSERR_NORTGBITMAP)
            SDL_SetError("Cannot allocate RTG bitmap. Free graphics memory or choose a smaller mode.");
        else if (screen_open)
            SDL_SetError("Cannot open RTG window. Free RAM and check the RTG driver.");
        else SDL_SetError("Cannot open selected RTG screen (Intuition error %lu)",(unsigned long)screen_error);
#endif
        return NULL;
    }
    w->pointer=AllocMem(6*sizeof(uint16_t),MEMF_CHIP|MEMF_CLEAR);
#ifdef AB3D_AMIGA_AGA
    allocate_pages(w,amiga_aga_bitmaps(w));
    if (!w->flip_port) {
        SDL_DestroyWindow(w);
        SDL_SetError("Cannot allocate both AGA screen buffers and their reply port");
        return NULL;
    }
#else
    allocate_pages(w,NULL);
    printf("[RTG] %s, depth %lu\n", w->flip_port?"double-buffered screen":"single-transfer screen",depth);
#endif
    amiga_window=w;
    if(!amiga_game_window)amiga_game_window=w;
    return w;
}
void SDL_DestroyWindow(SDL_Window *w)
{
    if (!w) return;
#ifndef AB3D_AMIGA_AGA
    if(w->render_lock)UnLockBitMap(w->render_lock);
#endif
    if (w->window) { ClearPointer(w->window); CloseWindow(w->window); }
    if (w->pointer) FreeMem(w->pointer,6*sizeof(uint16_t));
    release_pages(w);
    if (w->screen) CloseScreen(w->screen);
#ifdef AB3D_AMIGA_AGA
    amiga_aga_free(w);
#endif
    ab3d_aligned_free(w->upload);
    if (w==amiga_window) amiga_window=NULL;
    if(w==amiga_game_window)amiga_game_window=NULL;
    free(w);
}
/* AB3DI.s PlayTheGame selects TextCop for the 80-character briefing.
 * Keep the selected RTG gameplay screen and its buffers allocated behind
 * a temporary, sufficiently large screen, as the DOS text mode does. */
SDL_Window *amiga_open_auxiliary_window(SDL_Window *game,int min_width,int min_height,const char *purpose)
{
    if(!game || (game->width>=min_width && game->height>=min_height))return NULL;
#ifdef AB3D_AMIGA_AGA
    int width=640, height=game->height;
#else
    ULONG best=INVALID_ID;
    unsigned best_area=UINT_MAX,best_depth=UINT_MAX;
    for(ULONG id=NextDisplayInfo(INVALID_ID);id!=INVALID_ID;id=NextDisplayInfo(id)) {
        if(!supported_mode(id))continue;
        unsigned width=GetCyberIDAttr(CYBRIDATTR_WIDTH,id);
        unsigned height=GetCyberIDAttr(CYBRIDATTR_HEIGHT,id);
        unsigned depth=GetCyberIDAttr(CYBRIDATTR_DEPTH,id);
        unsigned area=width*height;
        if(width<(unsigned)min_width || height<(unsigned)min_height)continue;
        if(area<best_area || (area==best_area && depth<best_depth)) {
            best=id;best_area=area;best_depth=depth;
        }
    }
    if(best==INVALID_ID) {
        SDL_SetError("No RTG mode fits the requested menu or text screen");
        return NULL;
    }
    ULONG game_mode=screen_mode;
    screen_mode=best;
    int width=GetCyberIDAttr(CYBRIDATTR_WIDTH,best), height=GetCyberIDAttr(CYBRIDATTR_HEIGHT,best);
#endif
    char title[80];
    snprintf(title,sizeof title,"Alien Breed 3D - %s",purpose);
    SDL_Window *text=SDL_CreateWindow(title,0,0,width,height,0);
#ifndef AB3D_AMIGA_AGA
    screen_mode=game_mode;
#endif
    if(text)printf("[" AMIGA_DISPLAY_NAME "] %s %dx%d, gameplay %dx%d\n",purpose,
                   text->width,text->height,game->width,game->height);
    return text;
}

void amiga_close_auxiliary_window(SDL_Window *text,SDL_Window *game)
{
    if(!text)return;
    SDL_DestroyWindow(text);
    amiga_window=game;
    if(game && game->window) {
        ScreenToFront(game->screen);
        ActivateWindow(game->window);
    }
}

void SDL_GetWindowSize(SDL_Window *w,int *x,int *y) { if(x)*x=w->width;if(y)*y=w->height; }
Uint32 SDL_GetWindowFlags(SDL_Window *w) { return w ? SDL_WINDOW_FULLSCREEN|SDL_WINDOW_SHOWN : 0; }
int SDL_SetWindowFullscreen(SDL_Window *w,Uint32 flags) { (void)w;(void)flags; return SDL_SetError(AMIGA_DISPLAY_NAME " screen mode is selected at launch"); }
void SDL_SetWindowTitle(SDL_Window *w,const char *title) { (void)w;(void)title; }
void SDL_SetWindowPosition(SDL_Window *w,int x,int y) { (void)w;(void)x;(void)y; }
void SDL_SetWindowSize(SDL_Window *w,int width,int height) { (void)w;(void)width;(void)height; }
int SDL_GetCurrentDisplayMode(int display,SDL_DisplayMode *mode)
{
    if (display || !selected_display.w) return -1;
    *mode=selected_display;
    return 0;
}
int SDL_GetDesktopDisplayMode(int display,SDL_DisplayMode *mode) { return SDL_GetCurrentDisplayMode(display,mode); }
int SDL_GetDisplayBounds(int display,SDL_Rect *r)
{
    SDL_DisplayMode mode; if(SDL_GetCurrentDisplayMode(display,&mode))return -1;
    *r=(SDL_Rect){0,0,mode.w,mode.h};return 0;
}
SDL_GLContext SDL_GL_GetCurrentContext(void) { return NULL; }
void *SDL_GL_GetProcAddress(const char *name) { (void)name;return NULL; }
int SDL_GL_SetAttribute(SDL_GLattr attr,int value) { (void)attr;(void)value;return -1; }
int SDL_GL_BindTexture(SDL_Texture *texture,float *w,float *h) { (void)texture;(void)w;(void)h;return -1; }
int SDL_GL_UnbindTexture(SDL_Texture *texture) { (void)texture;return -1; }
void SDL_GL_GetDrawableSize(SDL_Window *w,int *width,int *height) { SDL_GetWindowSize(w,width,height); }
SDL_bool SDL_SetHint(const char *name,const char *value) { (void)name;(void)value;return SDL_FALSE; }
SDL_bool SDL_GetHintBoolean(const char *name,SDL_bool initial) { (void)name;return initial; }

/* Complete a frame on the hidden screen bitmap, then flip it. */
#ifndef AB3D_AMIGA_AGA
static uint32_t rgb888(uint16_t pixel)
{
    pixel=amiga_rgb565_order(pixel);
    unsigned r=pixel>>11,g=(pixel>>5)&63,b=pixel&31;
    return 0xff000000u | ((r<<3|r>>2)<<16) | ((g<<2|g>>4)<<8) | (b<<3|b>>2);
}

/* RTG memory is a sequential write destination. Align the destination before
 * issuing longword stores; only the unaligned edges need byte writes. The
 * 32-bit loop counter also handles an entire high-resolution framebuffer. */
static void copy_rtg_bytes(uint8_t *dst,const uint8_t *src,unsigned bytes)
{
    while(bytes && ((uintptr_t)dst&3)) {
        *dst++=*src++;
        --bytes;
    }
    unsigned groups=bytes/32;
    if(groups) {
        __asm__ volatile("1: move.l (%[src])+,(%[dst])+\n\t"
            "move.l (%[src])+,(%[dst])+\n\tmove.l (%[src])+,(%[dst])+\n\t"
            "move.l (%[src])+,(%[dst])+\n\tmove.l (%[src])+,(%[dst])+\n\t"
            "move.l (%[src])+,(%[dst])+\n\tmove.l (%[src])+,(%[dst])+\n\t"
            "move.l (%[src])+,(%[dst])+\n\tsubq.l #1,%[groups]\n\tbne.s 1b"
            : [src] "+&a"(src),[dst] "+&a"(dst),[groups] "+&d"(groups): : "cc","memory");
    }
    unsigned longs=(bytes&31)/4;
    if(longs) {
        --longs;
        __asm__ volatile("1: move.l (%[src])+,(%[dst])+\n\tdbra %[longs],1b"
            : [src] "+&a"(src),[dst] "+&a"(dst),[longs] "+&d"(longs): : "cc","memory");
    }
    for(unsigned tail=bytes&3;tail;--tail)*dst++=*src++;
}

static void copy_rgb16_be(uint16_t *dst, const uint16_t *src, unsigned count)
{
    unsigned pairs=count/2;
    if(pairs) {
        uint32_t pixels;
        --pairs;
        /* Swap the bytes of both words with one longword store. */
        __asm__ volatile(
            "1: move.l (%[src])+,%[pixels]\n\t"
            "ror.w #8,%[pixels]\n\t"
            "swap %[pixels]\n\t"
            "ror.w #8,%[pixels]\n\t"
            "swap %[pixels]\n\t"
            "move.l %[pixels],(%[dst])+\n\t"
            "dbra %[pairs],1b"
            : [src] "+&a"(src), [dst] "+&a"(dst), [pairs] "+&d"(pairs), [pixels] "=&d"(pixels)
            : : "cc", "memory");
    }
    if(count&1) {
        uint16_t p=*src;
        __asm__("ror.w #8,%0":"+d"(p));
        *dst=p;
    }
}

static unsigned rtg_pixel_bytes(ULONG format)
{
    if(format<PIXFMT_RGB15 || format>PIXFMT_RGBA32)return 0;
    if(format<=PIXFMT_BGR16PC)return 2;
    if(format==PIXFMT_RGB24 || format==PIXFMT_BGR24)return 3;
    return 4;
}

static uint32_t *amiga_upload_scratch(SDL_Window *w,size_t pixels)
{
    if(w->upload_capacity<pixels) {
        ab3d_aligned_free(w->upload);
        w->upload=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,pixels*sizeof *w->upload);
        if(!w->upload)ab3d_out_of_memory("RTG upload buffer",pixels*sizeof *w->upload);
        w->upload_capacity=pixels;
    }
    return w->upload;
}

static void copy_to_bitmap(uint8_t *dst,const uint16_t *src,unsigned width,unsigned height,
                           unsigned pitch,ULONG format,uint32_t *row)
{
    unsigned row_bytes=width*rtg_pixel_bytes(format);
    if(format==PIXFMT_RGB16PC && pitch==row_bytes) {
        copy_rtg_bytes(dst,(const uint8_t *)src,row_bytes*height);
        return;
    }
    for(unsigned y=0;y<height;y++,dst+=pitch,src+=width) {
        if(format==PIXFMT_RGB16PC) {
            copy_rtg_bytes(dst,(const uint8_t *)src,row_bytes);
            continue;
        }
        /* Convert one scanline in Fast RAM. The framebuffer sees only copies,
         * including packed 15/24-bit modes and 32-bit color expansion. */
        if(format==PIXFMT_RGB16) {
            copy_rgb16_be((uint16_t *)row,src,width);
        } else if(format<=PIXFMT_BGR16PC) {
            uint16_t *out=(uint16_t *)row;
            bool bgr=format==PIXFMT_BGR15 || format==PIXFMT_BGR15PC || format==PIXFMT_BGR16 || format==PIXFMT_BGR16PC;
            bool bits15=format<=PIXFMT_BGR15PC,swap=format==PIXFMT_RGB15PC||format==PIXFMT_BGR15PC||format==PIXFMT_BGR16PC;
            for(unsigned x=0;x<width;x++) {
                uint16_t p=amiga_rgb565_order(src[x]); unsigned r=p>>11,g=(p>>5)&63,b=p&31;
                if(bgr){unsigned t=r;r=b;b=t;}
                p=bits15?(r<<10)|(g>>1<<5)|b:(r<<11)|(g<<5)|b;
                if(swap) p=(p>>8)|(p<<8);out[x]=p;
            }
        } else if(format==PIXFMT_RGB24 || format==PIXFMT_BGR24) {
            uint8_t *out=(uint8_t *)row;
            for(unsigned x=0;x<width;x++) { uint32_t c=rgb888(src[x]);
                out[0]=format==PIXFMT_RGB24?c>>16:c;out[1]=c>>8;out[2]=format==PIXFMT_RGB24?c:c>>16;out+=3; }
        } else {
            for(unsigned x=0;x<width;x++) { uint32_t c=rgb888(src[x]);
                if(format==PIXFMT_BGRA32)c=(c<<24)|(c&0xff00)<<8|(c>>8&0xff00)|0xff;
                else if(format==PIXFMT_RGBA32)c=(c<<8)|0xff;
                row[x]=c;
            }
        }
        copy_rtg_bytes(dst,(const uint8_t *)row,row_bytes);
    }
}
#endif
bool amiga_render_history_valid(SDL_Window *w)
{
    return w && w->render_history;
}

void amiga_discard_render_history(void)
{
    if(amiga_game_window)amiga_game_window->render_history=false;
}

/* XTR uses LockBitMap on the hidden linear RTG page. AB3D retains its
 * world pixels between draws, so initialize the hidden page from the
 * previous display page using the RTG driver's bitmap blitter. */
#ifndef AB3D_AMIGA_AGA
uint16_t *amiga_lock_render_page(SDL_Window *w,const uint16_t *history)
{
    if(!amiga_direct_rtg || !w || !w->flip_port || w->render_lock)return NULL;
    finish_flip(w,FLIP_SAFE);
    struct BitMap *back=w->pages[w->front^1]->sb_BitMap;
    if(!GetCyberMapAttr(back,CYBRMATTR_ISCYBERGFX) ||
       !GetCyberMapAttr(back,CYBRMATTR_ISLINEARMEM) ||
       GetCyberMapAttr(back,CYBRMATTR_PIXFMT)!=PIXFMT_RGB16PC)return NULL;
    if(history && w->render_history) {
        struct BitMap *front=w->pages[w->front]->sb_BitMap;
        BltBitMap(front,0,0,back,0,0,w->width,w->height,0xc0,0xff,NULL);
        WaitBlit();
    }
    ULONG address=0,pitch=0,format=0;
    APTR lock=LockBitMapTags(back,LBMI_BASEADDRESS,(ULONG)&address,
        LBMI_BYTESPERROW,(ULONG)&pitch,LBMI_PIXFMT,(ULONG)&format,TAG_DONE);
    if(!lock || !address || pitch!=(ULONG)w->width*2 || format!=PIXFMT_RGB16PC) {
        if(lock)UnLockBitMap(lock);
        return NULL;
    }
    w->render_lock=lock;
    w->render_pixels=(uint16_t *)(uintptr_t)address;
    w->retain_render_history=history!=NULL;
    if(history && !w->render_history)amiga_raster_copy_frame(w->render_pixels,history,(unsigned)w->width*w->height);
    return w->render_pixels;
}

bool amiga_read_render_history(SDL_Window *w,uint16_t *history)
{
    if(!w || !w->render_history || !history)return false;
    finish_flip(w,FLIP_SAFE);
    struct BitMap *front=w->pages[w->front]->sb_BitMap;
    ULONG address=0,pitch=0,format=0;
    APTR lock=LockBitMapTags(front,LBMI_BASEADDRESS,(ULONG)&address,
        LBMI_BYTESPERROW,(ULONG)&pitch,LBMI_PIXFMT,(ULONG)&format,TAG_DONE);
    bool ok=lock && address && pitch>=(ULONG)w->width*2 && format==PIXFMT_RGB16PC;
    if(ok && pitch==(ULONG)w->width*2)
        amiga_raster_copy_frame(history,(const uint16_t *)(uintptr_t)address,(unsigned)w->width*w->height);
    else if(ok)for(int y=0;y<w->height;y++)
        amiga_raster_copy_frame(history+(size_t)y*w->width,
            (const uint16_t *)((const uint8_t *)(uintptr_t)address+(size_t)y*pitch),w->width);
    if(lock)UnLockBitMap(lock);
    w->render_history=false;
    return ok;
}

#endif
void amiga_show_pixels(SDL_Window *w,const uint16_t *pixels)
{
    bool measure=amiga_profile_active();
    uint64_t start=measure?SDL_GetPerformanceCounter():0;
#ifdef AB3D_AMIGA_AGA
    finish_flip(w,FLIP_SAFE);
    if (w->aga_scene != w->aga_next_scene) {
        /* Before changing the band's colours put a complete frame using
         * only shared pens on screen. Its colours survive the list rebuild. */
        if (w->aga_scene) {
            amiga_aga_convert(w,pixels,false);
            present_page(w);
        }
        finish_flip(w,FLIP_SAFE | FLIP_DISPLAYED);
        amiga_aga_palette(w,pixels);
    }
    uint64_t begin_copy=measure?SDL_GetPerformanceCounter():0;
    amiga_aga_convert(w,pixels,w->aga_scene!=0);
#else
    struct RastPort target; InitRastPort(&target);
    if(w->render_lock && pixels==w->render_pixels) {
        UnLockBitMap(w->render_lock);
        w->render_lock=NULL;
        w->render_pixels=NULL;
        present_page(w);
        w->render_history=w->retain_render_history;
        if(measure) {
            upload_flip_ticks+=SDL_GetPerformanceCounter()-start;
            ++direct_count;
            ++upload_count;
        }
        return;
    }
    w->render_history=false;
    if(w->flip_port) {
        finish_flip(w,FLIP_SAFE);
        target.BitMap=w->pages[w->front^1]->sb_BitMap;
    } else target.BitMap=w->screen->RastPort.BitMap;
    uint64_t begin_copy=measure?SDL_GetPerformanceCounter():0;
    if (p96_copy && P96Base && p96GetBitMapAttr(target.BitMap,P96BMA_ISP96)) {
        struct RenderInfo source={ (APTR)pixels, (WORD)(w->width*2), 0, RGBFB_R5G6B5PC };
        p96WritePixelArray(&source,0,0,&target,0,0,w->width,w->height);
    } else {
        /* Allocate conversion scratch before taking the bitmap lock. A single
         * row suffices for every format supported by the locked bitmap. */
        uint32_t *row=amiga_upload_scratch(w,w->width);
        ULONG address=0,pitch=0,format=0;
        APTR lock=LockBitMapTags(target.BitMap,LBMI_BASEADDRESS,(ULONG)&address,LBMI_BYTESPERROW,(ULONG)&pitch,
            LBMI_PIXFMT,(ULONG)&format,TAG_DONE);
        unsigned pixel_bytes=rtg_pixel_bytes(format);
        if(lock && address && pixel_bytes && pitch>=(unsigned)w->width*pixel_bytes) {
            copy_to_bitmap((uint8_t *)(uintptr_t)address,pixels,w->width,w->height,pitch,format,row);
            UnLockBitMap(lock);
        } else {
            if(lock)UnLockBitMap(lock);
            unsigned count=(unsigned)w->width*w->height;
            uint32_t *upload=amiga_upload_scratch(w,count);
            for(unsigned i=0;i<count;i++)upload[i]=rgb888(pixels[i]);
            ULONG written=WritePixelArray(upload,0,0,w->width*4,&target,0,0,w->width,w->height,RECTFMT_ARGB);
            if(written!=count){ab3d_fatal("RTG frame upload failed");}
        }
    }
#endif
    uint64_t end_copy=measure?SDL_GetPerformanceCounter():0;
    if(w->flip_port)present_page(w);
    if(measure) {
        upload_wait_ticks += begin_copy-start;
        upload_copy_ticks += end_copy-begin_copy;
        upload_flip_ticks += SDL_GetPerformanceCounter()-end_copy;
        ++upload_count;
    }
}

/* Intuition RAWKEY uses the Amiga key positions consumed by input.c's
 * original-key mapping. Convert to the same SDL scancodes as the other ports. */
static const SDL_Scancode raw_scancode[128] = {
    [0x01]=SDL_SCANCODE_1,[0x02]=SDL_SCANCODE_2,[0x03]=SDL_SCANCODE_3,[0x04]=SDL_SCANCODE_4,
    [0x05]=SDL_SCANCODE_5,[0x06]=SDL_SCANCODE_6,[0x07]=SDL_SCANCODE_7,[0x08]=SDL_SCANCODE_8,
    [0x11]=SDL_SCANCODE_W,[0x19]=SDL_SCANCODE_P,[0x20]=SDL_SCANCODE_A,[0x21]=SDL_SCANCODE_S,
    [0x22]=SDL_SCANCODE_D,[0x28]=SDL_SCANCODE_L,[0x33]=SDL_SCANCODE_C,[0x39]=SDL_SCANCODE_PERIOD,
    [0x3a]=SDL_SCANCODE_SLASH,[0x40]=SDL_SCANCODE_SPACE,[0x42]=SDL_SCANCODE_TAB,
    [0x43]=SDL_SCANCODE_KP_ENTER,[0x44]=SDL_SCANCODE_RETURN,[0x45]=SDL_SCANCODE_ESCAPE,
    [0x4c]=SDL_SCANCODE_UP,[0x4d]=SDL_SCANCODE_DOWN,[0x4e]=SDL_SCANCODE_RIGHT,[0x4f]=SDL_SCANCODE_LEFT,
    [0x50]=SDL_SCANCODE_F1,[0x51]=SDL_SCANCODE_F2,[0x52]=SDL_SCANCODE_F3,[0x53]=SDL_SCANCODE_F4,
    [0x54]=SDL_SCANCODE_F5,[0x55]=SDL_SCANCODE_F6,[0x56]=SDL_SCANCODE_F7,[0x57]=SDL_SCANCODE_F8,
    [0x58]=SDL_SCANCODE_F9,[0x59]=SDL_SCANCODE_F10,[0x5f]=SDL_SCANCODE_F11,
    [0x60]=SDL_SCANCODE_LSHIFT,[0x61]=SDL_SCANCODE_RSHIFT,[0x63]=SDL_SCANCODE_LCTRL,
    [0x64]=SDL_SCANCODE_LALT,[0x65]=SDL_SCANCODE_RALT,
    [0x1d]=SDL_SCANCODE_KP_1,[0x1e]=SDL_SCANCODE_KP_2,[0x1f]=SDL_SCANCODE_KP_3,
    [0x2d]=SDL_SCANCODE_KP_4,[0x2e]=SDL_SCANCODE_KP_5,[0x2f]=SDL_SCANCODE_KP_6,
    [0x3d]=SDL_SCANCODE_KP_7,[0x3e]=SDL_SCANCODE_KP_8,[0x48]=SDL_SCANCODE_PAGEUP,[0x49]=SDL_SCANCODE_PAGEDOWN
};
enum { EVENT_COUNT=128 };
static SDL_Event events[EVENT_COUNT];
static unsigned event_head,event_count;
static Uint32 mouse_buttons;
static int mouse_x,mouse_y;
static SDL_bool relative_mouse=SDL_FALSE;
static int cursor_visible=1;
static bool active=true;
static ULONG pad_bits;
static bool pad_connected;
static int pad_events=SDL_ENABLE;

static void queue_event(const SDL_Event *event)
{
    if (event_count==EVENT_COUNT) return;
    events[(event_head+event_count)%EVENT_COUNT]=*event;++event_count;
}
void amiga_push_key(SDL_Scancode code, bool down)
{
    SDL_Event event={0};
    event.type=down ? SDL_KEYDOWN : SDL_KEYUP;
    event.key.state=down ? SDL_PRESSED : SDL_RELEASED;
    event.key.keysym.scancode=code;
    queue_event(&event);
}
static uint8_t pad_button(ULONG bits,SDL_GameControllerButton b)
{
    switch(b) {
    case SDL_CONTROLLER_BUTTON_A:return (bits&JPF_BUTTON_RED)!=0;
    case SDL_CONTROLLER_BUTTON_B:return (bits&JPF_BUTTON_BLUE)!=0;
    case SDL_CONTROLLER_BUTTON_Y:return (bits&JPF_BUTTON_YELLOW)!=0;
    case SDL_CONTROLLER_BUTTON_X:return (bits&JPF_BUTTON_GREEN)!=0;
    case SDL_CONTROLLER_BUTTON_START:return (bits&JPF_BUTTON_PLAY)!=0;
    case SDL_CONTROLLER_BUTTON_LEFTSHOULDER:return (bits&JPF_BUTTON_REVERSE)!=0;
    case SDL_CONTROLLER_BUTTON_RIGHTSHOULDER:return (bits&JPF_BUTTON_FORWARD)!=0;
    case SDL_CONTROLLER_BUTTON_DPAD_UP:return (bits&JPF_JOY_UP)!=0;
    case SDL_CONTROLLER_BUTTON_DPAD_DOWN:return (bits&JPF_JOY_DOWN)!=0;
    case SDL_CONTROLLER_BUTTON_DPAD_LEFT:return (bits&JPF_JOY_LEFT)!=0;
    case SDL_CONTROLLER_BUTTON_DPAD_RIGHT:return (bits&JPF_JOY_RIGHT)!=0;
    default:return 0;
    }
}
static void update_pad(void)
{
    if(!LowLevelBase)return;
    ULONG bits=ReadJoyPort(1);
    bool present=(bits&JP_TYPE_MASK)==JP_TYPE_GAMECTLR || (bits&JP_TYPE_MASK)==JP_TYPE_JOYSTK;
    if(present!=pad_connected) {
        SDL_Event e={0};e.type=present?SDL_CONTROLLERDEVICEADDED:SDL_CONTROLLERDEVICEREMOVED;e.cdevice.which=0;
        if(pad_events)queue_event(&e);
    }
    if(!present||!active)bits=0;
    if(pad_events) for(unsigned i=0;i<SDL_CONTROLLER_BUTTON_MAX;i++) {
        uint8_t old=pad_button(pad_bits,i),now=pad_button(bits,i);
        if(old!=now) {
            SDL_Event e={0};e.type=now?SDL_CONTROLLERBUTTONDOWN:SDL_CONTROLLERBUTTONUP;e.cbutton.which=0;e.cbutton.button=i;e.cbutton.state=now;queue_event(&e);
        }
    }
    pad_connected=present;pad_bits=bits;
}
void SDL_PumpEvents(void)
{
    if(amiga_window && amiga_window->window) {
        struct Window *win=amiga_window->window;
        struct IntuiMessage *msg;
        while((msg=(struct IntuiMessage *)GetMsg(win->UserPort))) {
            ULONG cls=msg->Class; UWORD code=msg->Code,qual=msg->Qualifier;
            WORD dx=msg->MouseX,dy=msg->MouseY;
            SDL_Event e={0};
            if(cls==IDCMP_RAWKEY && active) {
                UWORD key=code&~IECODE_UP_PREFIX;
                /* NewMouse-compatible drivers deliver one raw key per
                 * detent. Ignore the matching key-up event. */
                if(key==RAWKEY_WHEEL_UP || key==RAWKEY_WHEEL_DOWN) {
                    if(!(code&IECODE_UP_PREFIX)) {
                        e.type=SDL_MOUSEWHEEL;
                        e.wheel.y=key==RAWKEY_WHEEL_UP?1:-1;
                        e.wheel.direction=SDL_MOUSEWHEEL_NORMAL;
                    }
                } else if((code&0x7f)==0x10 && (qual&IEQUALIFIER_CONTROL) && !(code&0x80)) e.type=SDL_QUIT;
                else {
                    e.type=(code&0x80)?SDL_KEYUP:SDL_KEYDOWN;
                    e.key.keysym.scancode=raw_scancode[code&0x7f];e.key.repeat=(qual&IEQUALIFIER_REPEAT)!=0;
                }
            } else if(cls==IDCMP_EXTENDEDMOUSE && active && code==IMSGCODE_INTUIWHEELDATA && msg->IAddress) {
                const struct IntuiWheelData *wheel=msg->IAddress;
                if((wheel->Version==1 || wheel->Version==2) && wheel->WheelY) {
                    /* Intuition reports positive deltas downwards; SDL
                     * reports positive deltas upwards. */
                    e.type=SDL_MOUSEWHEEL;
                    e.wheel.y=-(Sint32)wheel->WheelY;
                    e.wheel.direction=SDL_MOUSEWHEEL_NORMAL;
                }
            } else if(cls==IDCMP_MOUSEMOVE && active) {
                mouse_x=win->MouseX;mouse_y=win->MouseY;
                e.type=SDL_MOUSEMOTION;e.motion.x=mouse_x;e.motion.y=mouse_y;e.motion.xrel=dx;e.motion.yrel=dy;
            } else if(cls==IDCMP_MOUSEBUTTONS && active) {
                unsigned button=code==SELECTDOWN||code==SELECTUP?SDL_BUTTON_LEFT:
                    code==MENUDOWN||code==MENUUP?SDL_BUTTON_RIGHT:SDL_BUTTON_MIDDLE;
                bool down=(code&IECODE_UP_PREFIX)==0;
                if(down)mouse_buttons|=SDL_BUTTON(button);else mouse_buttons&=~SDL_BUTTON(button);
                mouse_x=win->MouseX;mouse_y=win->MouseY;
                e.type=down?SDL_MOUSEBUTTONDOWN:SDL_MOUSEBUTTONUP;e.button.button=button;e.button.x=mouse_x;e.button.y=mouse_y;
            } else if(cls==IDCMP_INACTIVEWINDOW || cls==IDCMP_ACTIVEWINDOW) {
                active=cls==IDCMP_ACTIVEWINDOW; if(!active)mouse_buttons=0;
                e.type=SDL_WINDOWEVENT;e.window.event=active?SDL_WINDOWEVENT_FOCUS_GAINED:SDL_WINDOWEVENT_FOCUS_LOST;
            }
            ReplyMsg(&msg->ExecMessage);
            if(e.type)queue_event(&e);
        }
    }
    if(SetSignal(0,SIGBREAKF_CTRL_C)&SIGBREAKF_CTRL_C) { SDL_Event e={0};e.type=SDL_QUIT;queue_event(&e); }
    update_pad();
}
int SDL_PollEvent(SDL_Event *event)
{
    if(!event_count)SDL_PumpEvents();
    if(!event_count)return 0;
    if(event){*event=events[event_head];event_head=(event_head+1)%EVENT_COUNT;--event_count;}
    return 1;
}
Uint32 SDL_GetMouseState(int *x,int *y) { if(x)*x=mouse_x;if(y)*y=mouse_y;return mouse_buttons; }
int SDL_ShowCursor(int toggle)
{
    if(toggle==SDL_QUERY)return cursor_visible;
    cursor_visible=toggle!=SDL_DISABLE;
    if(amiga_window && amiga_window->window) {
        if(!cursor_visible && amiga_window->pointer)SetPointer(amiga_window->window,amiga_window->pointer,1,16,0,0);
        else ClearPointer(amiga_window->window);
    }
    return cursor_visible;
}
int SDL_SetRelativeMouseMode(SDL_bool enabled) { relative_mouse=enabled;return 0; }
SDL_bool SDL_GetRelativeMouseMode(void) { return relative_mouse; }
int SDL_CaptureMouse(SDL_bool enabled) { (void)enabled;return 0; }
int SDL_NumJoysticks(void) { update_pad();return pad_connected?1:0; }
SDL_bool SDL_IsGameController(int index) { return index==0&&pad_connected?SDL_TRUE:SDL_FALSE; }
static unsigned controller_handle;
SDL_GameController *SDL_GameControllerOpen(int index) { return SDL_IsGameController(index)?(SDL_GameController *)(void *)&controller_handle:NULL; }
void SDL_GameControllerClose(SDL_GameController *pad) { (void)pad; }
const char *SDL_GameControllerName(SDL_GameController *pad) { return pad?"Amiga joystick/CD32":""; }
SDL_Joystick *SDL_GameControllerGetJoystick(SDL_GameController *pad) { return (SDL_Joystick *)pad; }
SDL_JoystickID SDL_JoystickInstanceID(SDL_Joystick *joy) { return joy?0:-1; }
int SDL_GameControllerEventState(int state) { if(state!=SDL_QUERY)pad_events=state;return pad_events; }
Uint8 SDL_GameControllerGetButton(SDL_GameController *pad,SDL_GameControllerButton b) { return pad?pad_button(pad_bits,b):0; }
Sint16 SDL_GameControllerGetAxis(SDL_GameController *pad,SDL_GameControllerAxis axis)
{
    if(!pad)return 0;
    if(axis==SDL_CONTROLLER_AXIS_LEFTX)return (pad_bits&JPF_JOY_RIGHT?32767:0)-(pad_bits&JPF_JOY_LEFT?32767:0);
    if(axis==SDL_CONTROLLER_AXIS_LEFTY)return (pad_bits&JPF_JOY_DOWN?32767:0)-(pad_bits&JPF_JOY_UP?32767:0);
    return 0;
}
/* Single-threaded renderer means one TLS owner. */
static void *tls_slot[8];
static unsigned tls_count;
SDL_TLSID SDL_TLSCreate(void) { return tls_count<8?++tls_count:0; }
void *SDL_TLSGet(SDL_TLSID id) { return id&&id<=tls_count?tls_slot[id-1]:NULL; }
int SDL_TLSSet(SDL_TLSID id,const void *value,void (SDLCALL *destructor)(void *))
{
    (void)destructor;if(!id||id>tls_count)return -1;tls_slot[id-1]=(void *)value;return 0;
}
void SDL_AtomicLock(SDL_SpinLock *lock) { *lock=1; }
void SDL_AtomicUnlock(SDL_SpinLock *lock) { *lock=0; }

/* A few shared renderer/automap ownership paths use recursive SDL mutexes
 * even in the single-threaded build. Back them with Exec signal semaphores. */
struct SDL_mutex { struct SignalSemaphore semaphore; };
SDL_mutex *SDL_CreateMutex(void)
{
    SDL_mutex *mutex=malloc(sizeof *mutex);
    if(mutex)InitSemaphore(&mutex->semaphore);
    return mutex;
}
int SDL_LockMutex(SDL_mutex *mutex) { if(!mutex)return -1;ObtainSemaphore(&mutex->semaphore);return 0; }
int SDL_TryLockMutex(SDL_mutex *mutex) { if(!mutex)return -1;return AttemptSemaphore(&mutex->semaphore)?0:SDL_MUTEX_TIMEDOUT; }
int SDL_UnlockMutex(SDL_mutex *mutex) { if(!mutex)return -1;ReleaseSemaphore(&mutex->semaphore);return 0; }
void SDL_DestroyMutex(SDL_mutex *mutex) { free(mutex); }
