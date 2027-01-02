# Alien Breed 3D HD | Streaming WAV music on classic Amigas

Implementation plan for the AGA and RTG builds · 2 January 2027

## Decision

Keep physical CD playback. Add an optional soundtrack directory on HDD or CompactFlash. Stream one uncompressed WAV at a time through a **256 KiB Fast RAM ring** and the existing Paula output task. Keep the original frontend music available as a fallback. No level track needs to fit in RAM.

Start with **8-bit stereo PCM at 28,000 Hz, 4 KiB reads and three 1,024-frame DMA slots**. These are starting values for measurement on a 68060/50. Keep the rate and sizes configurable in development builds. The main risk is a short burst of IDE or audio work delaying a frame even when average disk bandwidth is ample.

**First milestone:** play one looping file during the existing level 1 benchmark, with SFX enabled. Compare it with the same audio fed from RAM before integrating menus or packaging a whole soundtrack.

## 1. Reuse the existing code

| File | Change |
|---|---|
| [src/cd_music.c](https://github.com/retro-foundry/Alien-Breed-HD/blob/main/src/cd_music.c) | Keep the existing scene selection and master × music volume calculation. |
| [src/cd_music.h](https://github.com/retro-foundry/Alien-Breed-HD/blob/main/src/cd_music.h) | Preserve the game-thread API, including scene ownership while muted and the per-request `once` flag. |
| [amiga_cd_music.c](https://github.com/retro-foundry/Alien-Breed-HD/blob/main/src/platform/amiga/amiga_cd_music.c) | Separate physical drive state from scene selection. Route requests to one backend at a time. Remove any early exit that makes file playback depend on CD device handles. |
| [amiga_audio.c](https://github.com/retro-foundry/Alien-Breed-HD/blob/main/src/platform/amiga/amiga_audio.c) | Reuse `audio.device`, the reply port, slot completion checks, volume handling and Paula channel arbitration. Refactor `pump_music()` to accept resident or streamed PCM. |
| New `src/platform/amiga/amiga_wav_stream.c` and header | Own the DOS reader process, file parser, fixed-size queue, stream commands, generation IDs and counters. Add to both Amiga build targets. |
| [amiga_platform.c](https://github.com/retro-foundry/Alien-Breed-HD/blob/main/src/platform/amiga/amiga_platform.c) and [main.c](https://github.com/retro-foundry/Alien-Breed-HD/blob/main/src/main.c) | Add benchmark switches, timing samples and an end-of-run report. Check that direct benchmark entry starts and services music. |

The current `audio_load_module()` reads every WAV block before returning. Splitting the allocation handles fragmentation but still costs the full track size. Factor out its RIFF validation. Do not put a file read into its sample-copy loop. Preserve the resident path for existing short tunes and the blocking progress API until streamed playback passes transition tests.

## 2. Define the file contract

- Resolve paths relative to the game's data directory. Use `music/cd32/02.wav` through `06.wav` or `music/extended/01.wav` through `12.wav`. Preserve disc numbering. CD32 track 1 is data. Extended track 12 is optional for gameplay.
- Prepare files offline from the player's source material. Accept RIFF/WAVE PCM format 1, 8-bit unsigned, one or two channels, 8,000–28,000 Hz. Prefer stereo. Use a low-pass resampler and dither once when reducing bit depth. Offer 22,050 Hz stereo for slower systems. Reject 16-bit CD masters with a useful conversion message.
- Walk RIFF chunks, honour odd-byte padding and skip metadata. Validate block alignment, sample rate, channel count, file bounds and whole frames. Check arithmetic for overflow. Store the data offset and byte count. A WAV header can exceed 44 bytes.
- Read only the declared PCM region. Never stream headers, trailing tags or CD pregaps into a loop. Treat an unexpected short file as a track error. Keep loop points in sample frames.
- Derive the Paula period from the existing clock calculation. At PAL clock 3,546,895 Hz and period 127, actual playback is about 27,928 Hz. For pitch-sensitive preparation, export at 27,928 Hz on PAL. Size and test buffers against the actual playback clock.

Use the existing `CdTrackSelection` directly. The following is a regression checklist for the current port. Do not maintain another level table in the file backend.

| Scene | CD32 file number | Extended file number |
|---|---|---|
| Title | 02 | 01 |
| Levels, beginning at internal index 0 | 03, 04, 05, 06 repeating | 08, 02, 05, 04, 03, 06, 07, 09, 10 repeating |
| Credits | No selection, use existing fallback | 11 |

## 3. Budget memory and time independently

At nominal 28 kHz stereo, one sample frame occupies two bytes. The reader must sustain 56,000 bytes/s. A five-minute file occupies 16.8 MB on disk.

| Resource | Starting value | What it buys |
|---|---:|---|
| Fast RAM queue | 64 × 4 KiB | 4.68 s at full occupancy |
| Playback start | 32 KiB ready | 585 ms of audio, independent of time spent reading it |
| Normal target | 192 KiB | 3.51 s of buffered audio |
| Urgent threshold | 64 KiB | 1.17 s remaining |
| One refill | 4 KiB | 73.1 ms of audio, about 13.7 requests/s |
| Paula DMA | 3 × 1,024 × 2 bytes | 6 KiB Chip RAM, 36.6 ms per slot, 109.7 ms total |

Budget extra Fast RAM for the reader stack, messages and metadata. Allocate once before gameplay. If 256 KiB is unavailable, try 128 KiB with a 96 KiB target and 32 KiB urgent threshold. Disable optional music gracefully if allocation still fails.

There are **two separate deadlines**. Disk stalls are covered by the Fast RAM queue. If the Paula task cannot run, a full disk queue cannot help. With three queued slots, after the first completes there are only about 73 ms left to replace it. The existing 512-frame slots halve that margin. Try 2,048 frames per slot (12 KiB total) if the audio task misses deadlines. Larger slots also increase copy bursts and the delay before queued volume changes take effect.

## 4. Implement a single producer and consumer

### DOS reader process

Create an AmigaDOS process with `CreateNewProc()` and a private command port. Use DOS `Open/Read/Seek/Close` in that process. Avoid sharing C runtime file handles or relying on a bare Exec task for DOS work. Suppress interactive filesystem requesters in the reader and report errors to the game.

Initially use one synchronous `Read()` at a time **inside the reader process**. This keeps file waits off both the renderer and the Paula task, with simple cancellation and ownership rules. Consider asynchronous DOS packets only if profiling finds a throughput problem.

1. Receive a start command containing an owned path, generation ID, loop policy and volume. Open and validate the file. Reply with the format or a failure.
2. Reserve one free Fast RAM block. Read into it outside all shared locks. Fill across a loop boundary by seeking straight to the PCM data offset. Recheck commands between reads. Bound retries and reject zero-length data.
3. Publish the valid frame count, generation and end flag only after the block is complete. Signal the audio task when primed or when recovering from starvation.
4. Wait for the next refill opportunity, command or shutdown. Never busy-poll. At one-shot EOF, publish the last partial block and wait. Allow short tracks to start below the priming threshold.

Use a small dedicated semaphore for queue metadata or equivalent Exec message passing. A block moves through `FREE → FILLING → READY → CONSUMING → FREE`. Only the owner touches its bytes. Hold the semaphore only to transfer ownership and counters. Never hold it across DOS calls, PCM conversion, device waits or signal waits. Avoid nested acquisition with `audio_lock`. A wakeup is a hint to recheck state, since Exec signals can coalesce.

### Paula consumer

Keep ownership of all `IOAudio` requests in the existing audio task. Preserve its ordering of collecting replies and servicing SFX before music. Add the stream-ready wakeup to the existing wait path.

- Take a ready block, retain a private frame offset and fill only free DMA slots. Split interleaved samples into left and right Chip RAM buffers and XOR each byte with 0x80 in the same pass. Duplicate mono into both sides. Use hardware volume.
- Never overwrite a slot until both channel writes have completed. Start stereo channels together using the existing device strategy and verify alignment with a stereo impulse test. Keep the two writes paired across wraps.
- The current task calls `pump_music()` under `audio_lock`. A renderer submitting SFX can therefore wait behind PCM copies. Move conversion outside that lock using an audio-task-owned slot and immutable block. Recheck the generation before submission. Keep the previous stream alive until the consumer acknowledges release.
- During normal playback refill one completed stereo slot per pass, then recheck SFX and pending commands. If more slots are immediately due, continue without sleeping. Prime all slots before starting when practical.
- On starvation, count the event, ramp briefly to signed silence and queue silence without waiting. Resume after re-priming, with a short ramp up. On one-shot EOF pad only the final slot with silence, drain the writes, then release the channels. Normal completion is not an underrun.

### Protect sound effects

Physical CD playback leaves four Paula voices available. Streamed stereo needs one left and one right voice, leaving **two SFX voices** when all four were acquired. Check the actual allocation mask before enabling music. If it would consume every voice or leave no stereo pair for SFX, keep effects and decline streaming. Mono duplicated to both speakers still occupies two voices.

When switching to streamed music, stop and collect any SFX writes on the chosen channels before reassigning them. Return the pair only after music writes are drained or aborted and collected. Keep SFX replacement counts in the performance report. Evaluate a software SFX mixer separately if gameplay suffers.

## 5. Minimise frame-time spikes

Motherboard IDE transfers consume CPU time. Moving a read into another process prevents a direct wait in the game loop, but the driver and filesystem can still interrupt rendering. Control the size and frequency of that work.

### Pace reads by audio consumption

1. **Pre-roll during loading.** Request the next scene as soon as its track is known. Fill towards 192 KiB during a loading screen if game asset reads permit. Give asset loading priority. If playback starts with only 32 KiB ready, continue filling in paced steps.
2. **Use a real-time clock.** Start with a reader timer or timed signal every 50 ms while below target. Issue at most one 4 KiB read per opportunity, with one request outstanding. Sleep at target until a block is released. Space read starts apart. Drop missed timer ticks instead of issuing catch-up bursts. At 20 opportunities/s this permits 81,920 bytes/s before delays.
3. **Keep presentation optional.** A frame-complete signal may move a due read into a measured idle period near vertical blank. Do not require it. One 4 KiB read per frame at 10 fps delivers only 40,960 bytes/s, so this design would inevitably run dry in heavy scenes.
4. **Avoid priority starvation.** Keep the Paula task at its existing priority +5. Start the reader at the game process's priority and let it sleep between reads. A lower-priority process can starve under a continuously runnable renderer. If measurements show delayed dispatch, test a short priority boost below Paula only while urgent. Restore priority immediately on recovery.
5. **Recover gradually.** Below 64 KiB, permit one read every 25 ms until the queue reaches 96 KiB. Resume normal pacing thereafter. Do not refill the entire ring in a tight loop during gameplay. If recovery repeatedly fails, log it and offer a lower-rate pack.
6. **Keep the hot path bounded.** No allocation, directory scanning, WAV parsing, seek, printing, blocking file read or synchronous reader acknowledgement on the render path. Avoid per-sample division and resampling. Preallocate counters and event storage. Ensure profiling itself never writes a log to the music disk during play.

A [WhatIFF hardware comparison](https://whatiff.info/ag4web/?ag=WhatIFF_3.14_2024_Aug/WhatIFF-Issue-3.14.guide) reported SysInfo rates of 1.04 MB/s on a stock A1200 and 1.84 MB/s on a TF1260 A1200 using motherboard IDE. At 1.84 MB/s, 4 KiB represents about 2.2 ms of transfer time and 16 KiB about 8.9 ms. These estimates assume sequential transfers at the quoted rate. Neither predicts how long the renderer actually stalls. Filesystem overhead, device scheduling, fragmentation and cache state all matter.

| If measurements show… | First change to test |
|---|---|
| Long frames coincide with reads, queue stays healthy | Halve the request to 2 KiB and the normal interval to 25 ms. Keep the same refill capacity. |
| Excessive request overhead, short tail latencies | Try 8 KiB every 100 ms. Measure the worst frames before accepting it. |
| Ring empties while the reader is ready but unscheduled | Check process priorities, lengthy scheduling exclusions and timer dispatch. |
| Ring empties during occasional long seeks | Raise normal occupancy or capacity. Check fragmentation and concurrent asset loads. |
| Paula gaps with plenty of queued PCM | Measure reply-to-resubmit time, audio lock holds and interrupt masking. Try larger DMA slots. |
| Only the first frame after a track change stalls | Check synchronous opens, allocation, flush acknowledgements and uncapped prefill. |

## 6. Handle scene changes and failure

- **Source selection.** Suggested modes are `auto`, `cd`, `wav` and `off` for optional soundtrack playback. In auto mode prefer a track from a complete extended WAV set, then CD32 WAVs, then a track from a partial extended WAV set. Use a recognised physical disc for scenes with no usable WAV, then existing behaviour. Explicit WAV mode skips drive probing. Scan at initialisation or on explicit rescan. Cache availability so menus and per-frame updates never touch the filesystem.
- **One scene owner.** Keep the current selection even when a source disappears. Have `cd_music_update()` report ownership during priming, playback, recovery and mute. A failed track or unsupported selection relinquishes ownership so existing frontend music can resume. Prevent concurrent resident and streamed playback. Keep the existing volume setting and apply the combined gain once.
- **Switches.** Increment a generation ID on replacement or stop. Discard stale completions, flush old music writes on the Paula task and invalidate queued old blocks. Let any in-flight DOS read finish in its own block. Reuse that block only after the reader releases it. Never wait for the disk in the frame loop. Coalesce rapid requests to the latest selection.
- **Mute and pause.** Preserve current scene semantics. At zero volume stop disk activity, release Paula voices safely and keep logical ownership. Restart the selected track on unmute, matching the current CD restart approach. Check pause, restart, death and return-to-menu behaviour against physical CD playback.
- **Media events.** In auto mode, keep the local track playing through CD insertion and ejection. Use the disc for a scene with no usable WAV. Recheck available sources after losing a disc in use. Remember failed WAVs for the session.
- **Shutdown.** Signal cancellation, wake all waiters and drain or abort outstanding audio writes. Have the reader close its own file and acknowledge termination after its last shared-memory access. Wait for both owners to release their resources before freeing queues, signals, ports or code. Keep shutdown waits outside gameplay. Test a quit while the reader is blocked in DOS.

## 7. Benchmark and release criteria

### Isolate the cost

Run the same route with identical settings and SFX in each case. Record hardware, accelerator clock, IDE controller, filesystem, card, screen mode, executable and compiler options. Use the actual AGA and RTG binaries. Emulation is useful for correctness but cannot establish motherboard IDE timing.

| Run | Enabled work | What the comparison measures |
|---|---|---|
| A | SFX only, optional music off | Current gameplay baseline |
| B | Same stream queue and Paula path, fed by a short looping PCM buffer in Fast RAM | Audio scheduling, conversion and changed SFX voice count |
| C | Same PCM via the real file reader | Incremental file I/O cost relative to B |
| D | Physical CD with SFX, if available | Existing player experience with four SFX voices |

For B, use the same queue, block cadence and DMA sizes as C. Use a sufficiently large file in C to avoid benchmarking only the filesystem cache. For an additional isolated disk test, feed a discard queue at the same rate with all four SFX voices available.

Start from the repository's [Amiga benchmark options](https://github.com/retro-foundry/Alien-Breed-HD/blob/main/README-AMIGA.md). These commands select the workload. Select A/B/C separately with the proposed development controls. Leave sound enabled.

```sh
AB3D-AGA --benchmark 720 --level 1 --route --hit-flash --fire --fixed-ticks
AB3D-AGA --benchmark 240 --level 3 --water-drop --turn --fixed-ticks
```

Confirm the chosen backend, nonzero submitted music slots and actual bytes consumed. Keep audio on wall-clock time even with fixed game ticks. Measure at least five paired runs per configuration, alternate the order, separate cold starts from warm runs and collect at least 10,000 gameplay frames per configuration for tail analysis. Include one continuous run through a complete track loop and 30 minutes of mixed gameplay.

### Instrument in RAM

- Record wall-clock presentation intervals and CPU-side frame duration separately. Report median, p95, p99, worst frame and missed display deadlines. Count frames over 1.5× the baseline median. Keep loads and scene transitions in a separate report.
- Timestamp each read start and finish, bytes transferred, queue occupancy, scheduled versus actual reader wake and generation. Distinguish elapsed DOS time from CPU time. Correlate slow frames with overlapping reads and compare against B.
- Extend `amiga_audio_report()` with minimum ready bytes after priming, longest refill gap, minimum queued DMA slots, reply-to-resubmit latency, starvation events, silence frames, SFX replacements and device errors. Track maximum `audio_lock` hold and wait times. Print after the timed run.
- Use a fixed-size event ring and aggregate histograms. Preserve a short trace around the worst frames. Check instrumentation overhead with tracing disabled.

### Proposed pass criteria

1. Zero unexpected silence, underruns, stale audio or device errors in normal testing. Memory use remains bounded across 100 scene changes. No lost SFX channels after playback stops.
2. Initial performance targets for C versus B are at most 3% median and 5% p99 frame-time regression, with no recurring read-related hitch. Report C versus A as the total player cost. Treat thresholds as tuning goals until real hardware establishes baseline variation.
3. Inject 100 ms, 500 ms and 1 s reader stalls from normal occupancy. Playback should continue. Force a stall beyond available PCM and verify silence, clean recovery and uninterrupted rendering. Separately delay the Paula task to exercise DMA starvation.
4. Test malformed headers, odd-sized chunks, truncated data, mono, non-block-aligned endings, short loops, one-shot tails, missing tracks, insufficient channels, muted startup, CD insertion/ejection and shutdown during a read.
5. Confirm the soundtrack is optional. A machine with no WAV directory and no CD drive must still start and play normally.

## Delivery order

1. Extract the PCM parser and implement the memory-fed benchmark source. Test queue wrap, partial blocks and generation changes without hardware.
2. Connect the DOS reader and stream a single level. Collect A/B/C traces on hardware before optimising conversion or increasing buffer sizes.
3. Integrate track selection, volume, fallback, transitions and shutdown. Add the player-facing directory and conversion instructions to the Amiga README.
4. Tune request size, timing and DMA slot length one variable at a time. Ship defaults with the measured frame-time and dropout results for both builds.

## Technical references

- [AmigaOS 3 CreateNewProc autodoc](https://developer.amigaos3.net/autodocs/dos.library/CreateNewProc.html) covers process setup and inherited DOS context.
- [Amiga asynchronous I/O documentation](https://www.theflatnet.de/pub/cbm/amiga/AmigaDevDocs/asyncio.html) describes overlapping file reads with processing if a packet-based reader becomes necessary.
- [Amiga Hardware Reference Manual, third edition](https://www.ikod.se/wp-content/uploads/2020/08/Amiga_Hardware_Reference_Manual_3rd_Edition.pdf#page=280) covers Paula audio location, period and DMA registers.
