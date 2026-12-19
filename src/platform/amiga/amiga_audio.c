/* AB3DI.s defaults to SoundPlayer.s fourchannel / MakeSomeNoise.
 * Keep the original samples in Chip RAM and give Paula the sample address,
 * length, period and volume. The OS audio.device owns the DMA channels.
 * Tracker music is prepared from the original modules for the frontend. */
#include "amiga_platform.h"
#include "audio.h"
#include "audio_samples.h"
#include "io.h"
#include "renderer_alloc.h"
#include "logging.h"
#include <devices/audio.h>
#include <clib/alib_protos.h>
#include <exec/memory.h>
#include <exec/semaphores.h>
#include <proto/exec.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { SFX_PERIOD=443, MUSIC_CHUNK=512, MUSIC_SLOTS=3, PAULA_CHANNELS=4,
       MUSIC_BLOCK_SHIFT=16, MUSIC_BLOCK_BYTES=1<<MUSIC_BLOCK_SHIFT };
enum { FLUSH_MUSIC=1, FLUSH_EFFECTS=2 };

typedef struct { int8_t *data; unsigned length; } Sample;
typedef struct { struct IOAudio request; bool pending,aborting; } AudioWrite;
typedef struct {
    AudioWrite write;
    int id,volume,emitter;
    unsigned frame;
    bool restart;
} EffectChannel;

static Sample samples[NUM_NAMED_SFX];
static EffectChannel effects[PAULA_CHANNELS];
static AudioWrite music_writes[MUSIC_SLOTS][PAULA_CHANNELS];
static unsigned frame_id;
static struct MsgPort *port;
static struct IOAudio *device;
static struct SignalSemaphore audio_lock;
static struct Task *audio_task,*main_task;
static BYTE wake_bit=-1,ack_bit=-1;
static bool opened,task_ready,shutdown_requested,music_continuation;
static const char *task_error;
static unsigned flush_requested,channels,music_mask,next_slot;
static unsigned submitted,completed,underruns,errors,effect_starts,effect_replacements;
static int master=100;
static bool filter_saved;
static uint8_t original_filter_bit,original_filter_direction;
static int8_t *dma_music;
static uint8_t **music;
static unsigned music_blocks;
static unsigned music_length,music_position,music_channels,music_period;
static bool music_playing,music_loop=true;

static unsigned le32(const uint8_t *p)
{ return p[0]|((unsigned)p[1]<<8)|((unsigned)p[2]<<16)|((unsigned)p[3]<<24); }
static void fatal(const char *op,const char *path)
{ ab3d_fatal("[PAULA] %s: %s",op,path); }

static void chip_memory_error(const char *purpose, unsigned bytes)
{
    ab3d_fatal("[MEMORY] Insufficient Chip RAM for %s.\nRequested: %u bytes.\n"
        "Available: %lu KiB. Largest block: %lu KiB.\nFree Chip RAM and try again.",
        purpose,bytes,(unsigned long)(AvailMem(MEMF_CHIP)/1024),
        (unsigned long)(AvailMem(MEMF_CHIP|MEMF_LARGEST)/1024));
}

static void collect_replies(void)
{
    struct Message *msg;
    while((msg=GetMsg(port))) {
        AudioWrite *write=(AudioWrite *)msg;
        write->pending=false;
        if(!write->aborting) {
            if(write->request.ioa_Request.io_Error)++errors;
            ++completed;
        }
        write->aborting=false;
    }
}

static void stop_write(AudioWrite *write)
{
    if(!write->pending)return;
    struct IORequest *io=(struct IORequest *)&write->request;
    if(!write->aborting && !CheckIO(io))AbortIO(io);
    WaitIO(io);
    write->pending=write->aborting=false;
}

static void submit_write(AudioWrite *write,const int8_t *data,unsigned length,
                         unsigned period,unsigned volume)
{
    struct IOAudio *io=&write->request;
    io->ioa_Request.io_Command=CMD_WRITE;
    io->ioa_Request.io_Flags=ADIOF_PERVOL;
    io->ioa_Request.io_Error=0;
    io->ioa_Data=(UBYTE *)data;
    io->ioa_Length=length;
    io->ioa_Period=period;
    io->ioa_Volume=volume;
    io->ioa_Cycles=1;
    write->pending=true;
    write->aborting=false;
    BeginIO((struct IORequest *)io);
    ++submitted;
}

static void flush_audio(unsigned flags)
{
    collect_replies();
    if(flags&FLUSH_MUSIC) {
        for(unsigned slot=0;slot<MUSIC_SLOTS;slot++)
            for(unsigned ch=0;ch<PAULA_CHANNELS;ch++)stop_write(&music_writes[slot][ch]);
        next_slot=0;
        music_continuation=false;
        music_mask=0;
    }
    if(flags&FLUSH_EFFECTS) {
        for(unsigned ch=0;ch<PAULA_CHANNELS;ch++) {
            EffectChannel *effect=&effects[ch];
            stop_write(&effect->write);
            effect->id=-1;
            effect->restart=false;
        }
    }
}

/* SoundPlayer.s fourchannel uses per-channel DMA and the sample's
 * original volume. Replacing a sound only interrupts its own channel. */
static void pump_effects(void)
{
    for(unsigned ch=0;ch<PAULA_CHANNELS;ch++) {
        if(!(channels&(1u<<ch)))continue;
        EffectChannel *effect=&effects[ch];
        if(music_mask&(1u<<ch)) {
            stop_write(&effect->write);
            effect->id=-1;
            effect->restart=false;
            continue;
        }
        if(!effect->restart)continue;
        if(effect->write.pending) {
            /* The audio.device owns this request until its reply arrives.
             * Ask it to cancel the old sample and let the game task run
             * while waiting. The reply wakes this task to start the queued
             * replacement, without holding audio_lock across WaitIO. */
            if(!effect->write.aborting) {
                struct IORequest *io=(struct IORequest *)&effect->write.request;
                if(!CheckIO(io)) {
                    effect->write.aborting=true;
                    AbortIO(io);
                }
                ++effect_replacements;
                collect_replies();
            }
            if(effect->write.pending)continue;
        }
        effect->restart=false;
        if(effect->id<0)continue;
        const Sample *sample=&samples[effect->id];
        unsigned volume=(effect->volume*64u*(unsigned)master+12750u)/25500u;
        submit_write(&effect->write,sample->data,sample->length,SFX_PERIOD,volume);
        ++effect_starts;
    }
}

static bool music_slot_busy(unsigned slot)
{
    for(unsigned ch=0;ch<PAULA_CHANNELS;ch++)
        if(music_writes[slot][ch].pending)return true;
    return false;
}

static void fill_music(int8_t *left,int8_t *right)
{
    unsigned filled=0;
    while(filled<MUSIC_CHUNK) {
        if(music_position>=music_length) {
            if(music_loop)music_position=0;
            else music_playing=false;
        }
        if(!music_playing) {
            memset(left+filled,0,MUSIC_CHUNK-filled);
            memset(right+filled,0,MUSIC_CHUNK-filled);
            return;
        }
        size_t byte=(size_t)music_position*music_channels;
        unsigned offset=byte&(MUSIC_BLOCK_BYTES-1);
        const uint8_t *sample=music[byte>>MUSIC_BLOCK_SHIFT]+offset;
        unsigned run=(MUSIC_BLOCK_BYTES-offset)/music_channels;
        if(run>music_length-music_position)run=music_length-music_position;
        if(run>MUSIC_CHUNK-filled)run=MUSIC_CHUNK-filled;
        if(music_channels==2) {
            for(unsigned i=0;i<run;++i,sample+=2) {
                left[filled+i]=(int8_t)(sample[0]^128);
                right[filled+i]=(int8_t)(sample[1]^128);
            }
        } else {
            for(unsigned i=0;i<run;++i,++sample)
                left[filled+i]=right[filled+i]=(int8_t)(*sample^128);
        }
        filled+=run;
        music_position+=run;
    }
}

static void pump_music(void)
{
    unsigned busy=0;
    for(unsigned slot=0;slot<MUSIC_SLOTS;slot++)busy+=music_slot_busy(slot);
    if(!busy && music_continuation)++underruns;
    while(music_playing && music && music_mask && !music_slot_busy(next_slot)) {
        int8_t *left=dma_music+next_slot*2*MUSIC_CHUNK;
        int8_t *right=left+MUSIC_CHUNK;
        fill_music(left,right);
        unsigned volume=(44u*(unsigned)master+50)/100;
        for(unsigned ch=0;ch<PAULA_CHANNELS;ch++)if(music_mask&(1u<<ch)) {
            bool left_channel=ch==0 || ch==3;
            submit_write(&music_writes[next_slot][ch],left_channel?left:right,
                         MUSIC_CHUNK,music_period,volume);
        }
        next_slot=(next_slot+1)%MUSIC_SLOTS;
    }
    music_continuation=music_playing;
    if(!music_playing && !busy && !music_slot_busy(0) &&
       !music_slot_busy(1) && !music_slot_busy(2))music_mask=0;
}

static unsigned choose_music_channels(void)
{
    unsigned left=channels&9u,right=channels&6u;
    /* Paula channels 0/3 are left, 1/2 are right. Reserve one of each
     * for the frontend tune and retain the remaining hardware voices. */
    return (left&-left)|(right&-right);
}

/* Keep the audio.device reply port and all IOAudio requests owned by
 * one Exec task. Game logic queues a channel selection and returns. */
static void audio_task_entry(void)
{
    wake_bit=AllocSignal(-1);
    port=CreateMsgPort();
    if(port)device=CreateIORequest(port,sizeof *device);
    if(device) {
        UBYTE choices[]={15,3,5,10,12,1,2,4,8};
        device->ioa_Data=choices;
        device->ioa_Length=sizeof choices;
        device->ioa_Request.io_Flags=ADIOF_NOWAIT;
        opened=OpenDevice(AUDIONAME,0,(struct IORequest *)device,0)==0;
    }
    if(opened) {
        channels=(unsigned)(uintptr_t)device->ioa_Request.io_Unit;
        device->ioa_Data=NULL;
        dma_music=AllocMem(MUSIC_SLOTS*2*MUSIC_CHUNK,MEMF_CHIP|MEMF_CLEAR);
        for(unsigned ch=0;ch<PAULA_CHANNELS;ch++) {
            effects[ch].write.request=*device;
            effects[ch].write.request.ioa_Request.io_Unit=(struct Unit *)(uintptr_t)(1u<<ch);
            for(unsigned slot=0;slot<MUSIC_SLOTS;slot++) {
                music_writes[slot][ch].request=*device;
                music_writes[slot][ch].request.ioa_Request.io_Unit=(struct Unit *)(uintptr_t)(1u<<ch);
            }
        }
    }
    task_ready=opened && dma_music && wake_bit>=0;
    if(!task_ready) {
        if(wake_bit<0)task_error="Cannot allocate the Paula task signal";
        else if(!port || !device)task_error="Cannot allocate audio.device request (out of memory)";
        else if(!opened)task_error="Cannot open audio.device or acquire Paula channels";
        else task_error=NULL; /* The DMA allocation failed. */
    }
    if(task_ready) {
        Signal(main_task,1ul<<ack_bit);
        ULONG mask=(1ul<<wake_bit)|(1ul<<port->mp_SigBit);
        for(;;) {
            Wait(mask);
            ObtainSemaphore(&audio_lock);
            collect_replies();
            bool stop=shutdown_requested;
            unsigned flush=flush_requested;
            flush_requested=0;
            if(stop)flush|=FLUSH_MUSIC|FLUSH_EFFECTS;
            if(flush)flush_audio(flush);
            if(!stop) {
                pump_effects();
                pump_music();
            }
            ReleaseSemaphore(&audio_lock);
            if(stop)break;
            if(flush)Signal(main_task,1ul<<ack_bit);
        }
    }
    if(opened){CloseDevice((struct IORequest *)device);opened=false;}
    if(dma_music){FreeMem(dma_music,MUSIC_SLOTS*2*MUSIC_CHUNK);dma_music=NULL;}
    if(device){DeleteIORequest(device);device=NULL;}
    if(port){DeleteMsgPort(port);port=NULL;}
    if(wake_bit>=0)FreeSignal(wake_bit);
    Signal(main_task,1ul<<ack_bit);
    for(;;)Wait(0);
}

static void wake_audio(void)
{
    if(audio_task && wake_bit>=0)Signal(audio_task,1ul<<wake_bit);
}

static void request_flush(unsigned flags)
{
    if(!audio_task || !task_ready)return;
    SetSignal(0,1ul<<ack_bit);
    ObtainSemaphore(&audio_lock);
    flush_requested|=flags;
    ReleaseSemaphore(&audio_lock);
    wake_audio();
    Wait(1ul<<ack_bit);
}

void audio_init(void)
{
    for(unsigned i=0;i<PAULA_CHANNELS;i++)effects[i].id=-1;
    if(amiga_no_audio)return;
    /* LoadFromDisk.s reads the exact SFX_NAMES byte count. In particular,
     * the Teleport file has trailing bytes outside its authored sample. */
    for(unsigned id=0;id<NUM_NAMED_SFX;id++) {
        char sub[80],path[512];
        snprintf(sub,sizeof sub,"sounds/%s",sfx_names[id]);
        io_make_data_path(path,sizeof path,sub);
        FILE *file=fopen(path,"rb");
        if(!file)fatal("Missing original sample",path);
        unsigned bytes=amiga_sfx_sizes[id];
        samples[id].data=AllocMem(bytes,MEMF_CHIP);
        samples[id].length=bytes;
        if(!samples[id].data)chip_memory_error(path,bytes);
        if(fread(samples[id].data,1,bytes,file)!=bytes)
            fatal("Truncated or unreadable original sample",path);
        fclose(file);
    }
    InitSemaphore(&audio_lock);
    main_task=FindTask(NULL);
    ack_bit=AllocSignal(-1);
    if(ack_bit<0)fatal("Cannot allocate audio signal","Exec");
    audio_task=CreateTask("AB3D Paula",5,(APTR)audio_task_entry,16384);
    if(!audio_task)ab3d_out_of_memory("Paula audio task",16384);
    Wait(1ul<<ack_bit);
    if(!task_ready) {
        if(!task_error)chip_memory_error("Paula music DMA buffers",MUSIC_SLOTS*2*MUSIC_CHUNK);
        ab3d_fatal("[PAULA] %s.\nAvailable Chip RAM: %lu KiB (largest block %lu KiB).",
            task_error,(unsigned long)(AvailMem(MEMF_CHIP)/1024),
            (unsigned long)(AvailMem(MEMF_CHIP|MEMF_LARGEST)/1024));
    }
    /* CIA-A PA1 is the active-low audio filter control. Save both the pin
     * state and its direction, and drive the dry setting before enabling
     * the output. Restore both on every normal exit. */
    Disable();
    original_filter_bit=*(volatile uint8_t *)0xbfe001&2;
    original_filter_direction=*(volatile uint8_t *)0xbfe201&2;
    __asm__ volatile("bset.b #1,0xbfe001\n\tbset.b #1,0xbfe201":::"cc","memory");
    filter_saved=true;
    Enable();
    printf("[PAULA] Original four-channel DMA, channels=$%x, sample period=%d\n",channels,SFX_PERIOD);
}

void audio_begin_frame(void)
{
    if(!opened)return;
    uint64_t start=amiga_benchmark_frames>0?SDL_GetPerformanceCounter():0;
    ObtainSemaphore(&audio_lock);
    if(++frame_id==0) {
        for(unsigned i=0;i<PAULA_CHANNELS;i++)effects[i].frame=0;
        frame_id=1;
    }
    ReleaseSemaphore(&audio_lock);
    if(start)amiga_profile_stage(AMIGA_STAGE_AUDIO_CALL,start);
}

void audio_play_sfx(int id,int volume,int emitter)
{
    if(!opened||id<0||id>=NUM_NAMED_SFX||volume<=0)return;
    if(volume>255)volume=255;
    uint64_t start=amiga_benchmark_frames>0?SDL_GetPerformanceCounter():0;
    ObtainSemaphore(&audio_lock);
    /* Logical order of SoundPlayer.s LEFTCHANDATA / RIGHTCHANDATA,
     * with the original two available voices per side in four-channel mode. */
    static const unsigned order[PAULA_CHANNELS]={0,3,1,2};
    EffectChannel *chosen=NULL;
    unsigned quietest=UINT32_MAX;
    for(unsigned i=0;i<PAULA_CHANNELS;i++) {
        unsigned ch=order[i];
        if(!((channels&~music_mask)&(1u<<ch)))continue;
        EffectChannel *effect=&effects[ch];
        bool busy=effect->restart||effect->write.pending;
        if(busy && emitter>=0 && effect->emitter==emitter) {
            chosen=effect;
            quietest=0;
            break;
        }
        /* SoundPlayer.s FindChannel identifies a voice by IDNUM, not by
         * Samplenum. Distinct Boom emitters in a barrel/rocket chain must
         * compete for their own physical Paula channels. */
        if(busy && frame_id && effect->frame==frame_id && effect->id==id &&
           (id!=15 || emitter<0)) {
            if(volume>effect->volume)effect->volume=volume;
            ReleaseSemaphore(&audio_lock);
            if(start)amiga_profile_stage(AMIGA_STAGE_AUDIO_CALL,start);
            return;
        }
        unsigned priority=busy?(unsigned)effect->volume:0;
        if(priority<=quietest) {
            quietest=priority;
            chosen=effect;
        }
    }
    /* MakeSomeNoise rejects a quieter new sound when all channels are busy. */
    if(chosen && (unsigned)volume>=quietest) {
        chosen->id=id;
        chosen->volume=volume;
        chosen->emitter=emitter;
        chosen->frame=frame_id;
        chosen->restart=true;
    }
    ReleaseSemaphore(&audio_lock);
    wake_audio();
    if(start)amiga_profile_stage(AMIGA_STAGE_AUDIO_CALL,start);
}

void audio_play_sample(int id,int volume) { audio_play_sfx(id,volume,-1); }

void audio_set_master_volume(int volume)
{
    if(opened)ObtainSemaphore(&audio_lock);
    master=volume<0?0:volume>100?100:volume;
    if(opened)ReleaseSemaphore(&audio_lock);
}

int amiga_paula_filter_state(void)
{
    if(!filter_saved || !(*(volatile uint8_t *)0xbfe201&2))return -1;
    return !(*(volatile uint8_t *)0xbfe001&2);
}

void audio_set_underwater(int enabled)
{
    if(!filter_saved || amiga_paula_filter_state()==(enabled!=0))return;
    /* AB3DI.s fillscrnwater switches the CIA-A LED/audio filter bit for
     * both the surface and underwater states. Read the actual pin instead
     * of caching the last request, because AmigaOS also uses the LED. */
    Disable();
    if(enabled)__asm__ volatile("bclr.b #1,0xbfe001":::"cc","memory");
    else __asm__ volatile("bset.b #1,0xbfe001":::"cc","memory");
    if(!(*(volatile uint8_t *)0xbfe201&2))
        __asm__ volatile("bset.b #1,0xbfe201":::"cc","memory");
    Enable();
}

void audio_stop_all(void)
{
    if(!opened)return;
    request_flush(FLUSH_EFFECTS);
    audio_set_underwater(0);
}

void audio_stop_player(void)
{
    if(!opened)return;
    ObtainSemaphore(&audio_lock);
    music_playing=false;
    ReleaseSemaphore(&audio_lock);
    request_flush(FLUSH_MUSIC);
}

static void free_music_blocks(uint8_t **blocks,unsigned count)
{
    if(!blocks)return;
    for(unsigned i=0;i<count;++i)ab3d_aligned_free(blocks[i]);
    ab3d_aligned_free(blocks);
}

void audio_unload_module(void)
{
    if(!opened)return;
    audio_stop_player();
    ObtainSemaphore(&audio_lock);
    uint8_t **old=music;
    unsigned old_blocks=music_blocks;
    music=NULL;music_blocks=0;
    music_length=music_position=0;
    ReleaseSemaphore(&audio_lock);
    free_music_blocks(old,old_blocks);
}

void audio_load_module(const char *filename)
{
    audio_unload_module();
    if(!opened)return;
    char sub[256],path[512];
    snprintf(sub,sizeof sub,"%s",filename);
    char *ext=strrchr(sub,'.');
    if(ext)snprintf(ext,sizeof sub-(ext-sub),".wav");
    io_make_data_path(path,sizeof path,sub);
    FILE *file=fopen(path,"rb");
    if(!file)fatal("Missing music",path);
    uint8_t header[12];
    if(fread(header,1,12,file)!=12||memcmp(header,"RIFF",4)||memcmp(header+8,"WAVE",4))
        fatal("Invalid WAV",path);
    unsigned rate=0,source_channels=0;
    bool valid=false;
    for(;;) {
        uint8_t chunk[8];
        if(fread(chunk,1,8,file)!=8)fatal("Missing WAV data",path);
        unsigned bytes=le32(chunk+4);
        if(!memcmp(chunk,"fmt ",4)) {
            uint8_t fmt[16];
            if(bytes<16||fread(fmt,1,16,file)!=16)fatal("Invalid WAV format",path);
            source_channels=fmt[2]|((unsigned)fmt[3]<<8);
            rate=le32(fmt+4);
            valid=fmt[0]==1&&fmt[1]==0&&(source_channels==1||source_channels==2)&&
                rate>=8000&&rate<=28000&&fmt[14]==8&&fmt[15]==0;
            fseek(file,bytes-16+(bytes&1),SEEK_CUR);
        } else if(!memcmp(chunk,"data",4)) {
            if(!valid||!bytes||bytes%source_channels)fatal("Expected 8-bit PCM music",path);
            /* A 3-minute stereo title recording can fit in total Fast RAM
             * even when no single 8 MB block is available. Keep the exact PCM
             * bytes in independently allocated, sample-aligned blocks. */
            unsigned count=(bytes-1)/MUSIC_BLOCK_BYTES+1;
            uint8_t **data=ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE,count,sizeof *data);
            unsigned remaining=bytes;
            bool loaded=data!=NULL,read_error=false;
            for(unsigned i=0;loaded && i<count;++i) {
                unsigned block_bytes=remaining>MUSIC_BLOCK_BYTES?MUSIC_BLOCK_BYTES:remaining;
                data[i]=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,block_bytes);
                if(!data[i])loaded=false;
                else if(fread(data[i],1,block_bytes,file)!=block_bytes) {
                    loaded=false;read_error=true;
                }
                remaining-=block_bytes;
            }
            if(!loaded) {
                free_music_blocks(data,count);
                fclose(file);
                if(read_error)fatal("Cannot read music",path);
                ab3d_out_of_memory("original title music",bytes);
            }
            ObtainSemaphore(&audio_lock);
            music=data;music_blocks=count;
            music_channels=source_channels;
            music_length=bytes/source_channels;
            music_position=0;
            music_period=(unsigned)((SDL_GetPerformanceFrequency()*5+rate/2)/rate);
            music_loop=true;
            ReleaseSemaphore(&audio_lock);
            break;
        } else fseek(file,bytes+(bytes&1),SEEK_CUR);
    }
    fclose(file);
}

void audio_init_player(void) { audio_stop_player(); }
void audio_rem_player(void) { audio_unload_module(); }

void audio_init_module(void)
{
    if(!opened)return;
    ObtainSemaphore(&audio_lock);
    music_position=0;
    ReleaseSemaphore(&audio_lock);
}

static void start_music(bool loop)
{
    if(!opened)return;
    ObtainSemaphore(&audio_lock);
    music_loop=loop;
    music_playing=music!=NULL;
    music_mask=music_playing?choose_music_channels():0;
    ReleaseSemaphore(&audio_lock);
    wake_audio();
}

void audio_play_module(void) { start_music(true); }

void audio_play_module_blocking_once_with_tick(const char *file,audio_blocking_tick_fn tick,void *userdata)
{
    audio_load_module(file);
    if(!music){if(tick)tick(AUDIO_PROGRESS_END,userdata);return;}
    audio_init_module();
    start_music(false);
    for(;;) {
        ObtainSemaphore(&audio_lock);
        bool playing=music_playing;
        for(unsigned slot=0;slot<MUSIC_SLOTS;slot++)playing|=music_slot_busy(slot);
        unsigned position=music_position,length=music_length;
        ReleaseSemaphore(&audio_lock);
        if(!playing)break;
        if(tick)tick(audio_progress_ratio(position,length),userdata);
        SDL_PumpEvents();SDL_Delay(10);
    }
    if(tick)tick(AUDIO_PROGRESS_END,userdata);
}

void audio_play_module_blocking_once(const char *file)
{ audio_play_module_blocking_once_with_tick(file,NULL,NULL); }

void audio_mt_init(void) { audio_unload_module();audio_stop_all(); }
void audio_mt_end(void) { audio_stop_all();audio_stop_player(); }

void amiga_audio_report(void)
{
    if(opened)ObtainSemaphore(&audio_lock);
    unsigned sent=submitted,done=completed,gaps=underruns,failed=errors;
    unsigned sfx=effect_starts,replaced=effect_replacements;
    if(opened)ReleaseSemaphore(&audio_lock);
    printf("[PAULA] submitted=%u completed=%u underruns=%u errors=%u DMA effects=%u replacements=%u\n",
           sent,done,gaps,failed,sfx,replaced);
}

void audio_shutdown(void)
{
    if(opened)amiga_audio_report();
    audio_unload_module();
    if(audio_task) {
        if(task_ready) {
            SetSignal(0,1ul<<ack_bit);
            ObtainSemaphore(&audio_lock);
            shutdown_requested=true;
            ReleaseSemaphore(&audio_lock);
            wake_audio();
            Wait(1ul<<ack_bit);
        }
        DeleteTask(audio_task);
        audio_task=NULL;
        task_ready=false;
    }
    if(ack_bit>=0) {
        FreeSignal(ack_bit);
        ack_bit=-1;
    }
    for(unsigned i=0;i<NUM_NAMED_SFX;i++)if(samples[i].data) {
        FreeMem(samples[i].data,samples[i].length);
        samples[i].data=NULL;
    }
    if(filter_saved) {
        Disable();
        if(!original_filter_direction)__asm__ volatile("bclr.b #1,0xbfe201":::"cc","memory");
        if(original_filter_bit)__asm__ volatile("bset.b #1,0xbfe001":::"cc","memory");
        else __asm__ volatile("bclr.b #1,0xbfe001":::"cc","memory");
        if(original_filter_direction)__asm__ volatile("bset.b #1,0xbfe201":::"cc","memory");
        Enable();
        filter_saved=false;
        if(amiga_verify_water_filter) {
            unsigned port_bit=*(volatile uint8_t *)0xbfe001&2;
            unsigned direction=*(volatile uint8_t *)0xbfe201&2;
            printf("[PAULA FILTER] Restored PA1=%u direction=%u\n",port_bit!=0,direction!=0);
            if(direction!=original_filter_direction || (direction && port_bit!=original_filter_bit))
                fatal("CIA-A filter restoration failed","PA1");
        }
    }
}
