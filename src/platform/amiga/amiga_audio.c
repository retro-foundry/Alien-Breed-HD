/* AB3DI.s defaults to SoundPlayer.s fourchannel / MakeSomeNoise.
 * Keep the original samples in Chip RAM and give Paula the sample address,
 * length, period and volume. The OS audio.device owns the DMA channels.
 * Tracker music is prepared from the original modules for the frontend. */
#include "amiga_platform.h"
#include "amiga_wav.h"
#include "amiga_wav_stream.h"
#include "audio.h"
#include "audio_samples.h"
#include "io.h"
#include "renderer_alloc.h"
#include "logging.h"
#include <devices/audio.h>
#include <devices/timer.h>
#include <clib/alib_protos.h>
#include <exec/memory.h>
#include <exec/semaphores.h>
#include <proto/exec.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { SFX_PERIOD=443, RESIDENT_FRAMES=512, STREAM_FRAMES=AB3D_AMIGA_WAV_DMA_FRAMES,
       MUSIC_SLOTS=3, PAULA_CHANNELS=4, RAMP_SHIFT=6, RAMP_FRAMES=1<<RAMP_SHIFT,
       MUSIC_BLOCK_SHIFT=16, MUSIC_BLOCK_BYTES=1<<MUSIC_BLOCK_SHIFT };
enum { FLUSH_RESIDENT=1, FLUSH_EFFECTS=2, FLUSH_STREAM=4 };
typedef enum { OUTPUT_NONE, OUTPUT_RESIDENT, OUTPUT_STREAM } MusicOutput;

typedef struct { int8_t *data; unsigned length; } Sample;
typedef struct { struct IOAudio request; unsigned slot; bool pending,aborting; } AudioWrite;
typedef struct {
    AudioWrite write;
    int id,volume,emitter;
    unsigned frame;
    bool restart;
} EffectChannel;
typedef struct {
    uint8_t **blocks;
    unsigned length, position, channels, period, generation;
    bool playing, loop;
} ResidentMusic;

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
static unsigned dma_frames, resident_blocks;
static ResidentMusic resident;
static MusicOutput output;
typedef struct {
    AmigaWavBlock block;
    uint32_t generation;
    unsigned offset, period, ramp_out;
    int8_t left, right;
    bool draining, starved, stopped, device_error;
} WavOutput;
static WavOutput wav;
static unsigned stream_slots, stream_bytes, stream_starvations, stream_silence, stream_dma_gaps;
static unsigned stream_dma_min=UINT32_MAX, stream_dma_errors;
static uint32_t slot_reply[MUSIC_SLOTS], max_resubmit, lock_since, max_lock_wait, max_lock_hold;
static struct MsgPort *stall_port;
static struct timerequest *stall_timer;
static bool stall_pending, stall_injected;

static void fatal(const char *op,const char *path)
{ ab3d_fatal("[PAULA] %s: %s",op,path); }

static void chip_memory_error(const char *purpose, unsigned bytes)
{
    ab3d_fatal("[MEMORY] Insufficient Chip RAM for %s.\nRequested: %u bytes.\n"
        "Available: %lu KiB. Largest block: %lu KiB.\nFree Chip RAM and try again.",
        purpose,bytes,(unsigned long)(AvailMem(MEMF_CHIP)/1024),
        (unsigned long)(AvailMem(MEMF_CHIP|MEMF_LARGEST)/1024));
}

static void lock_audio(void)
{
    uint32_t start=amiga_benchmark_frames>0?(uint32_t)SDL_GetPerformanceCounter():0;
    ObtainSemaphore(&audio_lock);
    if(amiga_benchmark_frames>0) {
        lock_since=(uint32_t)SDL_GetPerformanceCounter();
        uint32_t waited=lock_since-start;
        if(waited>max_lock_wait)max_lock_wait=waited;
    }
}

static void unlock_audio(void)
{
    if(amiga_benchmark_frames>0) {
        uint32_t held=(uint32_t)SDL_GetPerformanceCounter()-lock_since;
        if(held>max_lock_hold)max_lock_hold=held;
    }
    ReleaseSemaphore(&audio_lock);
}

static bool music_slot_busy(unsigned slot)
{
    for(unsigned ch=0;ch<PAULA_CHANNELS;ch++)
        if(music_writes[slot][ch].pending)return true;
    return false;
}

static void collect_replies(void)
{
    struct Message *msg;
    while((msg=GetMsg(port))) {
        AudioWrite *write=(AudioWrite *)msg;
        write->pending=false;
        if(!write->aborting) {
            if(write->request.ioa_Request.io_Error) {
                ++errors;
                if(write->slot && output==OUTPUT_STREAM) {
                    wav.device_error=true;
                    ++stream_dma_errors;
                }
            }
            ++completed;
            if(amiga_benchmark_frames>0 && write->slot && output==OUTPUT_STREAM && !music_slot_busy(write->slot-1))
                slot_reply[write->slot-1]=(uint32_t)SDL_GetPerformanceCounter();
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

static bool music_control(unsigned command)
{
    /* audio.device accepts these paired commands synchronously via BeginIO. */
    struct IOAudio io=*device;
    io.ioa_Request.io_Unit=(struct Unit *)(uintptr_t)music_mask;
    io.ioa_Request.io_Command=command;
    io.ioa_Request.io_Flags=IOF_QUICK;
    io.ioa_Request.io_Error=0;
    BeginIO((struct IORequest *)&io);
    return io.ioa_Request.io_Error==0;
}

static void flush_music(void)
{
    if(wav.block.pcm)amiga_wav_stream_release();
    for(unsigned slot=0;slot<MUSIC_SLOTS;slot++) {
        for(unsigned ch=0;ch<PAULA_CHANNELS;ch++)stop_write(&music_writes[slot][ch]);
        slot_reply[slot]=0;
    }
    if(wav.stopped && !music_control(CMD_START))++errors;
    wav=(WavOutput){0};
    next_slot=0;
    music_continuation=false;
    output=OUTPUT_NONE;
    lock_audio();
    music_mask=0;
    unlock_audio();
}

static void flush_audio(unsigned flags)
{
    if(((flags&FLUSH_RESIDENT) && output==OUTPUT_RESIDENT) ||
       ((flags&FLUSH_STREAM) && output==OUTPUT_STREAM))flush_music();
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
        if(music_mask&(1u<<ch))continue;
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

static unsigned choose_music_channels(void)
{
    unsigned left=channels&9u,right=channels&6u;
    return (left&-left)|(right&-right);
}

static void reserve_music(MusicOutput source)
{
    unsigned mask=choose_music_channels();
    lock_audio();
    music_mask=mask;
    for(unsigned ch=0;ch<PAULA_CHANNELS;ch++)if(mask&(1u<<ch)) {
        effects[ch].id=-1;
        effects[ch].restart=false;
    }
    unlock_audio();
    for(unsigned ch=0;ch<PAULA_CHANNELS;ch++)if(mask&(1u<<ch))stop_write(&effects[ch].write);
    output=source;
}

static void submit_music(const int8_t *left,const int8_t *right,unsigned frames,
                         unsigned period,unsigned volume)
{
    for(unsigned ch=0;ch<PAULA_CHANNELS;ch++)if(music_mask&(1u<<ch)) {
        bool left_channel=ch==0 || ch==3;
        submit_write(&music_writes[next_slot][ch],left_channel?left:right,frames,period,volume);
    }
    next_slot=(next_slot+1)%MUSIC_SLOTS;
}

static unsigned busy_music_slots(void)
{
    unsigned busy=0;
    for(unsigned slot=0;slot<MUSIC_SLOTS;slot++)busy+=music_slot_busy(slot);
    return busy;
}

static void pad_silence(int8_t *left,int8_t *right,unsigned frames)
{
    memset(left,0,frames);
    memset(right,0,frames);
}

static void fill_resident(ResidentMusic *track,int8_t *left,int8_t *right)
{
    unsigned filled=0;
    while(filled<RESIDENT_FRAMES) {
        if(track->position==track->length && track->loop)track->position=0;
        if(track->position==track->length)break;
        size_t byte=(size_t)track->position*track->channels;
        unsigned offset=byte&(MUSIC_BLOCK_BYTES-1);
        const uint8_t *sample=track->blocks[byte>>MUSIC_BLOCK_SHIFT]+offset;
        unsigned run=(MUSIC_BLOCK_BYTES-offset)/track->channels;
        if(run>track->length-track->position)run=track->length-track->position;
        if(run>RESIDENT_FRAMES-filled)run=RESIDENT_FRAMES-filled;
        amiga_wav_split(left+filled,right+filled,sample,run,track->channels);
        filled+=run;
        track->position+=run;
    }
    track->playing=track->loop || track->position<track->length;
    pad_silence(left+filled,right+filled,RESIDENT_FRAMES-filled);
}

static bool pump_resident(void)
{
    lock_audio();
    ResidentMusic track=resident;
    unlock_audio();
    unsigned busy=busy_music_slots();
    if(!track.playing) {
        if(!busy && output==OUTPUT_RESIDENT)flush_music();
        return false;
    }
    if(output==OUTPUT_NONE)reserve_music(OUTPUT_RESIDENT);
    if(music_slot_busy(next_slot))return false;
    if(!busy && music_continuation)++underruns;
    int8_t *left=dma_music+next_slot*2*dma_frames;
    int8_t *right=left+dma_frames;
    fill_resident(&track,left,right);
    lock_audio();
    if(resident.generation==track.generation && resident.playing) {
        resident.position=track.position;
        resident.playing=track.playing;
        music_continuation=track.playing;
        submit_music(left,right,RESIDENT_FRAMES,track.period,(44u*(unsigned)master+50)/100);
    }
    unlock_audio();
    return track.playing && !music_slot_busy(next_slot);
}

static unsigned fill_stream(const AmigaWavStreamInfo *info,int8_t *left,int8_t *right)
{
    unsigned filled=0;
    bool ramp_in=wav.starved;
    if(!wav.starved || amiga_wav_stream_reprimed(info)) {
        while(filled<STREAM_FRAMES && !wav.draining) {
            if(!wav.block.pcm && !amiga_wav_stream_take(info->generation,&wav.block))break;
            unsigned run=(wav.block.bytes-wav.offset)/info->channels;
            if(run>STREAM_FRAMES-filled)run=STREAM_FRAMES-filled;
            amiga_wav_split(left+filled,right+filled,wav.block.pcm+wav.offset,run,info->channels);
            wav.offset+=run*info->channels;
            filled+=run;
            if(wav.offset==wav.block.bytes) {
                wav.draining=wav.block.end;
                wav.block.pcm=NULL;
                wav.offset=0;
                amiga_wav_stream_release();
            }
        }
    }
    if(filled) {
        if(ramp_in)for(unsigned i=0;i<filled && i<RAMP_FRAMES;++i) {
            left[i]=(int8_t)((left[i]*(int)(i+1))>>RAMP_SHIFT);
            right[i]=(int8_t)((right[i]*(int)(i+1))>>RAMP_SHIFT);
        }
        wav.starved=false;
        wav.ramp_out=0;
        wav.left=left[filled-1];
        wav.right=right[filled-1];
    }
    unsigned padded=filled;
    if(filled<STREAM_FRAMES && !wav.draining) {
        if(!wav.starved) {
            ++stream_starvations;
            wav.starved=true;
            wav.ramp_out=RAMP_FRAMES;
        }
        while(wav.ramp_out && padded<STREAM_FRAMES) {
            int gain=(int)--wav.ramp_out;
            left[padded]=(int8_t)((wav.left*gain)>>RAMP_SHIFT);
            right[padded]=(int8_t)((wav.right*gain)>>RAMP_SHIFT);
            ++padded;
        }
        stream_silence+=STREAM_FRAMES-filled;
    }
    pad_silence(left+padded,right+padded,STREAM_FRAMES-padded);
    return filled;
}

static bool pump_stream(const AmigaWavStreamInfo *info)
{
    if(output!=OUTPUT_STREAM) {
        if(output!=OUTPUT_NONE)flush_music();
        reserve_music(OUTPUT_STREAM);
        wav.generation=info->generation;
        wav.period=(unsigned)((SDL_GetPerformanceFrequency()*5+info->rate/2)/info->rate);
        wav.stopped=music_control(CMD_STOP);
        wav.device_error=!wav.stopped;
        if(wav.device_error)++stream_dma_errors;
    }
    if(wav.device_error) {
        amiga_wav_stream_drained(wav.generation,true);
        flush_music();
        return false;
    }
    unsigned busy=busy_music_slots();
    if(wav.draining) {
        if(!busy) {
            amiga_wav_stream_drained(wav.generation,false);
            flush_music();
        }
        return false;
    }
    if(stall_pending || music_slot_busy(next_slot))return false;
    if(!wav.stopped && busy<stream_dma_min)stream_dma_min=busy;
    if(!busy && !wav.stopped) {
        ++stream_dma_gaps;
        wav.stopped=music_control(CMD_STOP);
        if(!wav.stopped) {
            wav.device_error=true;
            ++stream_dma_errors;
            return true;
        }
    }

    unsigned slot=next_slot;
    int8_t *left=dma_music+slot*2*dma_frames;
    int8_t *right=left+dma_frames;
    unsigned filled=fill_stream(info,left,right);
    /* The game can replace the generation during conversion. Exclude task
     * switches only for the final validation and asynchronous submissions. */
    Forbid();
    bool current=amiga_wav_stream_current(info->generation);
    if(current) {
        submit_music(left,right,STREAM_FRAMES,wav.period,(64u*info->volume+50)/100);
        if(wav.stopped && (busy+1==MUSIC_SLOTS || wav.draining)) {
            wav.device_error=!music_control(CMD_START);
            wav.stopped=wav.device_error;
            if(wav.device_error)++stream_dma_errors;
        }
    }
    Permit();
    if(!current)return true;
    ++stream_slots;
    stream_bytes+=filled*info->channels;
    if(slot_reply[slot]) {
        uint32_t elapsed=(uint32_t)SDL_GetPerformanceCounter()-slot_reply[slot];
        if(elapsed>max_resubmit)max_resubmit=elapsed;
        slot_reply[slot]=0;
    }
    if(stall_timer && !stall_injected && stream_slots>MUSIC_SLOTS && !wav.stopped && !wav.draining) {
        stall_timer->tr_node.io_Command=TR_ADDREQUEST;
        stall_timer->tr_time.tv_secs=amiga_music_options.paula_stall_ms/1000;
        stall_timer->tr_time.tv_micro=(amiga_music_options.paula_stall_ms%1000)*1000;
        SendIO(&stall_timer->tr_node);
        stall_pending=stall_injected=true;
    }
    return wav.device_error || (!wav.draining && !music_slot_busy(next_slot));
}

static bool pump_music(void)
{
    AmigaWavStreamInfo info=amiga_wav_stream_info();
    if(output==OUTPUT_STREAM && (info.generation!=wav.generation || info.state!=WAV_READY))flush_music();
    if(info.state==WAV_READY)return pump_stream(&info);
    if(info.state==WAV_PRIMING)return false;
    return pump_resident();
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
        if(channels==15 && amiga_music_options.source!=AMIGA_MUSIC_OFF && amiga_music_options.source!=AMIGA_MUSIC_CD) {
            dma_frames=STREAM_FRAMES;
            dma_music=AllocMem(MUSIC_SLOTS*2*dma_frames,MEMF_CHIP|MEMF_CLEAR);
        }
        if(!dma_music) {
            dma_frames=RESIDENT_FRAMES;
            dma_music=AllocMem(MUSIC_SLOTS*2*dma_frames,MEMF_CHIP|MEMF_CLEAR);
        }
        for(unsigned ch=0;ch<PAULA_CHANNELS;ch++) {
            effects[ch].write.request=*device;
            effects[ch].write.request.ioa_Request.io_Unit=(struct Unit *)(uintptr_t)(1u<<ch);
            for(unsigned slot=0;slot<MUSIC_SLOTS;slot++) {
                music_writes[slot][ch].request=*device;
                music_writes[slot][ch].request.ioa_Request.io_Unit=(struct Unit *)(uintptr_t)(1u<<ch);
                music_writes[slot][ch].slot=slot+1;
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
        if(amiga_music_options.paula_stall_ms) {
            stall_port=CreateMsgPort();
            if(stall_port)stall_timer=CreateIORequest(stall_port,sizeof *stall_timer);
            if(stall_timer && OpenDevice(TIMERNAME,UNIT_MICROHZ,&stall_timer->tr_node,0)) {
                DeleteIORequest(stall_timer);
                stall_timer=NULL;
            }
        }
        Signal(main_task,1ul<<ack_bit);
        ULONG mask=(1ul<<wake_bit)|(1ul<<port->mp_SigBit);
        if(stall_timer)mask|=1ul<<stall_port->mp_SigBit;
        bool again=false;
        for(;;) {
            if(!again)Wait(mask);
            if(stall_pending && CheckIO(&stall_timer->tr_node)) {
                WaitIO(&stall_timer->tr_node);
                stall_pending=false;
            }
            lock_audio();
            collect_replies();
            bool stop=shutdown_requested;
            unsigned flush=flush_requested;
            flush_requested=0;
            unlock_audio();
            if(stop)flush|=FLUSH_RESIDENT|FLUSH_STREAM|FLUSH_EFFECTS;
            if(flush)flush_audio(flush);
            if(stop)break;
            lock_audio();
            pump_effects();
            unlock_audio();
            if(flush)Signal(main_task,1ul<<ack_bit);
            again=pump_music();
        }
    }
    if(stall_timer) {
        if(stall_pending) {
            if(!CheckIO(&stall_timer->tr_node))AbortIO(&stall_timer->tr_node);
            WaitIO(&stall_timer->tr_node);
        }
        CloseDevice(&stall_timer->tr_node);
        DeleteIORequest(stall_timer);
    }
    if(stall_port)DeleteMsgPort(stall_port);
    if(opened){CloseDevice((struct IORequest *)device);opened=false;}
    if(dma_music){FreeMem(dma_music,MUSIC_SLOTS*2*dma_frames);dma_music=NULL;}
    if(device){DeleteIORequest(device);device=NULL;}
    if(port){DeleteMsgPort(port);port=NULL;}
    if(wake_bit>=0)FreeSignal(wake_bit);
    Signal(main_task,1ul<<ack_bit);
    for(;;)Wait(0);
}

void amiga_audio_wake(void)
{
    if(audio_task && wake_bit>=0)Signal(audio_task,1ul<<wake_bit);
}

static void request_flush(unsigned flags)
{
    if(!audio_task || !task_ready)return;
    SetSignal(0,1ul<<ack_bit);
    lock_audio();
    flush_requested|=flags;
    unlock_audio();
    amiga_audio_wake();
    Wait(1ul<<ack_bit);
}

void amiga_audio_flush_stream(void) { request_flush(FLUSH_STREAM); }

bool amiga_audio_can_stream(void)
{
    unsigned spare=channels&~choose_music_channels();
    return task_ready && dma_frames>=STREAM_FRAMES && (spare&9u) && (spare&6u);
}

bool amiga_audio_stream_played(void) { return stream_bytes!=0; }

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
        if(!task_error)chip_memory_error("Paula music DMA buffers",MUSIC_SLOTS*2*RESIDENT_FRAMES);
        ab3d_fatal("[PAULA] %s.\nAvailable Chip RAM: %lu KiB (largest block %lu KiB).",
            task_error,(unsigned long)(AvailMem(MEMF_CHIP)/1024),
            (unsigned long)(AvailMem(MEMF_CHIP|MEMF_LARGEST)/1024));
    }
    if(amiga_music_options.paula_stall_ms && !stall_timer)
        ab3d_log_printf("[PAULA] Cannot open the benchmark stall timer\n");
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
    lock_audio();
    if(++frame_id==0) {
        for(unsigned i=0;i<PAULA_CHANNELS;i++)effects[i].frame=0;
        frame_id=1;
    }
    unlock_audio();
    if(start)amiga_profile_stage(AMIGA_STAGE_AUDIO_CALL,start);
}

void audio_play_sfx(int id,int volume,int emitter)
{
    if(!opened||id<0||id>=NUM_NAMED_SFX||volume<=0)return;
    if(volume>255)volume=255;
    uint64_t start=amiga_benchmark_frames>0?SDL_GetPerformanceCounter():0;
    lock_audio();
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
            unlock_audio();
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
    unlock_audio();
    amiga_audio_wake();
    if(start)amiga_profile_stage(AMIGA_STAGE_AUDIO_CALL,start);
}

void audio_play_sample(int id,int volume) { audio_play_sfx(id,volume,-1); }

void audio_set_master_volume(int volume)
{
    if(opened)lock_audio();
    master=volume<0?0:volume>100?100:volume;
    if(opened)unlock_audio();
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
    lock_audio();
    resident.playing=false;
    ++resident.generation;
    unlock_audio();
    request_flush(FLUSH_RESIDENT);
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
    lock_audio();
    uint8_t **old=resident.blocks;
    unsigned old_blocks=resident_blocks;
    resident.blocks=NULL;
    resident_blocks=0;
    resident.length=resident.position=0;
    unlock_audio();
    free_music_blocks(old,old_blocks);
}

static bool resident_read_at(void *file,uint32_t offset,void *buffer,unsigned bytes)
{
    return fseek(file,offset,SEEK_SET)==0 && fread(buffer,1,bytes,file)==bytes;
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
    long size=fseek(file,0,SEEK_END)==0?ftell(file):-1;
    if(size<0)fatal("Cannot determine WAV file size",path);
    AmigaWavFormat format;
    const char *error=amiga_wav_parse(resident_read_at,file,size,&format);
    if(error)fatal(error,path);
    if(fseek(file,format.data_offset,SEEK_SET)!=0)fatal("Cannot seek to PCM data",path);

    /* Keep the original tunes in independently allocated, sample-aligned
     * Fast RAM blocks, including the blocking end-of-level fanfares. */
    unsigned count=(format.data_bytes-1)/MUSIC_BLOCK_BYTES+1;
    uint8_t **data=ab3d_aligned_calloc(AB3D_CACHE_LINE_SIZE,count,sizeof *data);
    unsigned remaining=format.data_bytes;
    bool loaded=data!=NULL,read_error=false;
    for(unsigned i=0;loaded && i<count;++i) {
        unsigned block_bytes=remaining>MUSIC_BLOCK_BYTES?MUSIC_BLOCK_BYTES:remaining;
        data[i]=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,block_bytes);
        if(!data[i])loaded=false;
        else if(fread(data[i],1,block_bytes,file)!=block_bytes) {
            loaded=false;
            read_error=true;
        }
        remaining-=block_bytes;
    }
    fclose(file);
    if(!loaded) {
        free_music_blocks(data,count);
        if(read_error)fatal("Cannot read music",path);
        ab3d_out_of_memory("original title music",format.data_bytes);
    }
    lock_audio();
    resident.blocks=data;
    resident_blocks=count;
    resident.channels=format.channels;
    resident.length=format.data_bytes/format.channels;
    resident.period=(unsigned)((SDL_GetPerformanceFrequency()*5+format.rate/2)/format.rate);
    unlock_audio();
}

void audio_init_player(void) { audio_stop_player(); }
void audio_rem_player(void) { audio_unload_module(); }

void audio_init_module(void)
{
    if(!opened)return;
    lock_audio();
    resident.position=0;
    ++resident.generation;
    unlock_audio();
}

static void start_music(bool loop)
{
    if(!opened)return;
    lock_audio();
    resident.loop=loop;
    resident.playing=resident.blocks!=NULL;
    ++resident.generation;
    unlock_audio();
    amiga_audio_wake();
}

void audio_play_module(void) { start_music(true); }

void audio_play_module_blocking_once_with_tick(const char *file,audio_blocking_tick_fn tick,void *userdata)
{
    audio_load_module(file);
    if(!resident.blocks){if(tick)tick(AUDIO_PROGRESS_END,userdata);return;}
    audio_init_module();
    start_music(false);
    for(;;) {
        lock_audio();
        bool playing=resident.playing || (output==OUTPUT_RESIDENT && busy_music_slots());
        unsigned position=resident.position,length=resident.length;
        unlock_audio();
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
    Forbid();
    unsigned sent=submitted,done=completed,gaps=underruns,failed=errors;
    unsigned sfx=effect_starts,replaced=effect_replacements;
    unsigned slots=stream_slots,bytes=stream_bytes,starves=stream_starvations,silence=stream_silence;
    unsigned min_slots=stream_dma_min,dma_gaps=stream_dma_gaps,dma_errors=stream_dma_errors;
    uint32_t resubmit=max_resubmit,hold=max_lock_hold,wait=max_lock_wait;
    bool stalled=stall_injected;
    Permit();
    printf("[PAULA] submitted=%u completed=%u underruns=%u errors=%u DMA effects=%u replacements=%u\n",
           sent,done,gaps,failed,sfx,replaced);
    if(slots || dma_errors) {
        printf("[PAULA WAV] slots=%u frames_per_slot=%u pcm_bytes=%u min_queued=%u DMA_gaps=%u DMA_errors=%u starvation=%u silence_frames=%u stalls=%u\n",
               slots,STREAM_FRAMES,bytes,min_slots==UINT32_MAX?0:min_slots,dma_gaps,dma_errors,starves,silence,stalled);
    }
    if(amiga_benchmark_frames>0) {
        uint64_t hz=SDL_GetPerformanceFrequency();
        printf("[PAULA] max_reply_to_resubmit=%lu us max_audio_lock_hold=%lu us max_audio_lock_wait=%lu us\n",
               (unsigned long)((uint64_t)resubmit*1000000/hz),
               (unsigned long)((uint64_t)hold*1000000/hz),
               (unsigned long)((uint64_t)wait*1000000/hz));
    }
}

void audio_shutdown(void)
{
    if(opened)amiga_audio_report();
    audio_unload_module();
    if(audio_task) {
        if(task_ready) {
            SetSignal(0,1ul<<ack_bit);
            lock_audio();
            shutdown_requested=true;
            unlock_audio();
            amiga_audio_wake();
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
