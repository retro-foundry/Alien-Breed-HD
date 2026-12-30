(() => {
    const archiveName = 'Alien-Breed-3D_Amiga-CD32_EN.zip';
    const status = document.getElementById('cd-music-status');
    const enable = document.getElementById('cd-music-enable');
    let setLayout;
    const layoutReady = new Promise(resolve => { setLayout = resolve; });
    let archive;
    let track = 0;
    let volume = 1;
    let dropId = 0;
    let decode;
    let player;
    let messageTimer;

    function message(text, timeout = 0) {
        clearTimeout(messageTimer);
        status.textContent = text;
        if (timeout) messageTimer = setTimeout(() => { status.textContent = ''; }, timeout);
    }

    async function read(file, offset, length) {
        if (offset < 0 || offset + length > file.size)
            throw new Error('The ZIP is truncated.');
        return new DataView(await file.slice(offset, offset + length).arrayBuffer());
    }

    async function trackIndex(file, layout) {
        if (file.size < 22 || file.size > 0xffffffff)
            throw new Error('Expected a CD32 ZIP archive.');
        const tailStart = Math.max(0, file.size - 65535 - 22);
        const tail = await read(file, tailStart, file.size - tailStart);
        let end = tail.byteLength - 22;
        for (; end >= 0; --end) {
            if (tail.getUint32(end, true) === 0x06054b50 &&
                end + 22 + tail.getUint16(end + 20, true) === tail.byteLength) break;
        }
        if (end < 0 || tail.getUint32(end + 4, true) !== 0 ||
            tail.getUint16(end + 8, true) !== tail.getUint16(end + 10, true))
            throw new Error('Expected a single ZIP archive.');
        const count = tail.getUint16(end + 10, true);
        const size = tail.getUint32(end + 12, true);
        const offset = tail.getUint32(end + 16, true);
        if (size > 1024 * 1024 || offset + size > tailStart + end)
            throw new Error('Invalid ZIP directory.');
        const directory = await read(file, offset, size);
        const tracks = new Map();
        const text = new TextDecoder();
        let cueFound = false;
        let pos = 0;
        for (let i = 0; i < count; ++i) {
            if (pos + 46 > size || directory.getUint32(pos, true) !== 0x02014b50)
                throw new Error('Invalid ZIP entry.');
            const nameLength = directory.getUint16(pos + 28, true);
            const next = pos + 46 + nameLength + directory.getUint16(pos + 30, true) +
                directory.getUint16(pos + 32, true);
            if (next > size) throw new Error('Incomplete ZIP entry.');
            const name = text.decode(new Uint8Array(directory.buffer, pos + 46, nameLength));
            if (name === 'Alien Breed 3D (Europe).cue')
                cueFound = directory.getUint32(pos + 16, true) === 0xb2fe7e26;
            const match = /^Alien Breed 3D \(Europe\) \(Track ([1-6])\)\.bin$/.exec(name);
            if (match) {
                const number = Number(match[1]);
                const info = layout[number - 1];
                const method = directory.getUint16(pos + 10, true);
                const compressed = directory.getUint32(pos + 20, true);
                const localOffset = directory.getUint32(pos + 42, true);
                if (tracks.has(number) || (directory.getUint16(pos + 8, true) & 1) ||
                    directory.getUint16(pos + 34, true) !== 0 ||
                    directory.getUint32(pos + 24, true) !== info.size ||
                    (method !== 0 && method !== 8) || (method === 0 && compressed !== info.size) ||
                    !compressed || compressed > info.size + 1024 * 1024 || localOffset + 30 > offset)
                    throw new Error('A CD32 track has an invalid ZIP entry.');
                tracks.set(number, { ...info, method, compressed, localOffset });
            }
            pos = next;
        }
        if (!cueFound || tracks.size !== layout.length)
            throw new Error(`Use ${archiveName} with its six BIN files and CUE.`);
        return { file, tracks, directoryOffset: offset };
    }

    function wavHeader(size) {
        const bytes = new Uint8Array(44);
        const view = new DataView(bytes.buffer);
        const text = new TextEncoder();
        bytes.set(text.encode('RIFF'), 0);
        view.setUint32(4, size + 36, true);
        bytes.set(text.encode('WAVEfmt '), 8);
        view.setUint32(16, 16, true);
        view.setUint16(20, 1, true);
        view.setUint16(22, 2, true);
        view.setUint32(24, 44100, true);
        view.setUint32(28, 44100 * 4, true);
        view.setUint16(32, 4, true);
        view.setUint16(34, 16, true);
        bytes.set(text.encode('data'), 36);
        view.setUint32(40, size, true);
        return bytes;
    }

    async function decodeTrack(source, number, signal) {
        const entry = source.tracks.get(number);
        const local = await read(source.file, entry.localOffset, 30);
        if (local.getUint32(0, true) !== 0x04034b50 || (local.getUint16(6, true) & 1) ||
            local.getUint16(8, true) !== entry.method)
            throw new Error('Invalid CD32 track header.');
        const start = entry.localOffset + 30 + local.getUint16(26, true) + local.getUint16(28, true);
        if (start + entry.compressed > source.directoryOffset)
            throw new Error('Incomplete CD32 track.');
        const compressed = source.file.slice(start, start + entry.compressed);
        let raw = compressed;
        if (entry.method === 8) {
            const inflate = new DecompressionStream('deflate-raw');
            let length = 0;
            const bound = new TransformStream({
                transform(chunk, controller) {
                    length += chunk.byteLength;
                    if (length > entry.size) throw new Error('Invalid CD32 track size.');
                    controller.enqueue(chunk);
                }
            });
            raw = await new Response(compressed.stream().pipeThrough(inflate, { signal })
                .pipeThrough(bound, { signal })).blob();
        }
        if (raw.size !== entry.size) throw new Error('Incomplete CD32 track.');
        return new Blob([wavHeader(raw.size - entry.skip), raw.slice(entry.skip)], { type: 'audio/wav' });
    }

    function stop() {
        if (decode) decode.abort();
        decode = undefined;
        if (player) {
            const { audio, url } = player;
            player = undefined;
            audio.pause();
            audio.removeAttribute('src');
            audio.load();
            URL.revokeObjectURL(url);
        }
        enable.hidden = true;
    }

    async function startAudio(current) {
        if (!current || current.starting || !current.audio.paused) return;
        current.starting = true;
        try {
            await current.audio.play();
            if (current !== player) return;
            enable.hidden = true;
            message(`CD music playing · Track ${track}`, 3500);
        } catch (error) {
            if (current !== player) return;
            if (error.name === 'NotAllowedError') {
                enable.hidden = false;
                message('Click to enable CD music.');
            } else {
                stop();
                message('CD music playback failed.', 6000);
                console.warn('[CD]', error);
            }
        } finally {
            current.starting = false;
        }
    }

    async function switchTrack() {
        stop();
        if (!archive || !track) {
            if (archive) message('CD soundtrack loaded.', 3500);
            return;
        }
        const controller = new AbortController();
        decode = controller;
        const number = track;
        message(`Reading CD track ${number}…`);
        try {
            const wav = await decodeTrack(archive, number, controller.signal);
            if (decode !== controller) return;
            const url = URL.createObjectURL(wav);
            const audio = new Audio(url);
            audio.loop = true;
            audio.volume = volume;
            player = { audio, url, starting: false };
            startAudio(player);
        } catch (error) {
            if (decode !== controller) return;
            message(`Could not read CD track ${number}. ${error.message}`, 6000);
            console.warn('[CD]', error);
        } finally {
            if (decode === controller) decode = undefined;
        }
    }

    function allowDrop(event) {
        if (Array.from(event.dataTransfer.types).includes('Files')) {
            event.preventDefault();
            event.dataTransfer.dropEffect = 'copy';
        }
    }

    async function drop(event) {
        if (!event.dataTransfer.files.length) return;
        event.preventDefault();
        const files = Array.from(event.dataTransfer.files);
        const file = files.find(item => item.name.toLowerCase() === archiveName.toLowerCase())
            || files.find(item => item.name.toLowerCase().endsWith('.zip'));
        const id = ++dropId;
        if (!file) {
            message(`Drop ${archiveName} onto the game window.`, 6000);
            return;
        }
        message('Reading the CD32 ZIP…');
        try {
            const source = await trackIndex(file, await layoutReady);
            if (id !== dropId) return;
            archive = source;
            switchTrack();
        } catch (error) {
            if (id === dropId) message(error.message, 6000);
        }
    }

    window.addEventListener('dragover', allowDrop);
    window.addEventListener('drop', drop);
    enable.addEventListener('click', () => startAudio(player));
    function resumeAudio() {
        if (!enable.hidden) startAudio(player);
    }
    window.addEventListener('click', resumeAudio);
    window.addEventListener('keydown', resumeAudio);
    window.ab3dCdMusic = {
        init: setLayout,
        play(number) {
            if (track === number) return;
            track = number;
            switchTrack();
        },
        available: () => Boolean(archive),
        playing: () => Boolean(player && !player.audio.paused && !player.starting),
        serving() {
            return (archive && track && volume === 0) || this.playing();
        },
        volume(percent) {
            volume = percent / 100;
            if (player) player.audio.volume = volume;
        },
        shutdown() {
            ++dropId;
            stop();
            archive = undefined;
            window.removeEventListener('dragover', allowDrop);
            window.removeEventListener('drop', drop);
            window.removeEventListener('click', resumeAudio);
            window.removeEventListener('keydown', resumeAudio);
            message('');
        }
    };
})();
