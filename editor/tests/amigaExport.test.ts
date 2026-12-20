import { readFileSync } from 'node:fs';
import { unzipSync } from 'fflate';
import { expect, it } from 'vitest';
import { applyCommand, setExitZone, setZoneProperty } from '../src/model/commands';
import { openLevel } from '../src/model/level';
import { buildPlayableLevel } from '../src/model/playableBuild';
import { encodeAmigaGameLevel, openArchive } from '../src/model/project';
import { finishRoomDraft } from '../src/model/roomCreation';
import { beginRoomDraft, setDraftCorners } from '../src/model/roomSource';
import { isSb, unpackSb } from '../src/model/sb';
import { packSb } from '../src/model/sbPack';
import { originalFiles } from './helpers';

const assembly = readFileSync(new URL('../../amiga/AB3DI.s', import.meta.url), 'utf8');
const exits = [...assembly.split('ENDZONES:')[1]!.split('CLEARKEYBOARD:')[0]!.matchAll(/dc\.w\s+(\d+)/g)].map(match => Number(match[1]));

it.each(exits.map((exit, slot) => ({ exit, slot, level: slot + 1 })))('exports Amiga level $level with original packed files and repacks edited data', ({ exit, slot }) => {
  const original = originalFiles(slot + 1), document = openLevel('Original', original, slot);
  const bytes = encodeAmigaGameLevel(document, exit);
  const entries = unzipSync(bytes), folder = `levels/level_${String.fromCharCode(97 + slot)}/`;
  expect(Object.keys(entries).sort()).toEqual(['INSTALL.txt', `${folder}twolev.bin`, `${folder}twolev.clips`, `${folder}twolev.graph.bin`]);
  expect(openArchive(bytes, 'original-amiga.zip')[0]!.files).toEqual(original);

  const room = document.zones[0]!;
  const edited = applyCommand(document, setZoneProperty(document, room.id, 'brightness', room.brightness === 6 ? 5 : 6));
  const repacked = openArchive(encodeAmigaGameLevel(edited, exit), 'edited-amiga.zip')[0]!.files;
  expect(isSb(repacked.data)).toBe(true);
  expect(unpackSb(repacked.data)).toEqual(edited.files.data);
  expect(repacked.graphics).toEqual(original.graphics);
  expect(repacked.clips).toEqual(original.clips);
});

it('packs all three generated files for a newly drawn room', () => {
  const original = openLevel('New room', originalFiles(1));
  const draft = setDraftCorners(beginRoomDraft(original, original.roomSource, 0),
    [{ x: 20000, z: 20000 }, { x: 20128, z: 20000 }, { x: 20128, z: 20128 }, { x: 20000, z: 20128 }]);
  const edited = applyCommand(original, finishRoomDraft(original, draft));
  const built = buildPlayableLevel(edited, exits[0]!).document;
  const files = openArchive(encodeAmigaGameLevel(built, exits[0]!), 'new-amiga.zip')[0]!.files;
  for (const key of ['data', 'graphics', 'clips'] as const) {
    expect(isSb(files[key])).toBe(true);
    expect(unpackSb(files[key])).toEqual(built.files[key]);
  }
  expect(edited.files).toEqual(original.files);
});

it('rejects port draw groups, custom disabled exits, and files beyond the original allocation', () => {
  const document = openLevel('Original', originalFiles(1)), exit = exits[0]!;
  expect(() => encodeAmigaGameLevel({ ...document, drawGroups: [0, 0] }, exit)).toThrow(/draw groups/);
  expect(() => encodeAmigaGameLevel(applyCommand(document, setExitZone(document, -1)), exit)).toThrow(/exit room 132/);
  expect(() => encodeAmigaGameLevel({ ...document, files: { ...document.files, clips: new Uint8Array(40001) } }, exit)).toThrow(/40001 unpacked bytes/);
  const clips = noisyBytes(18000);
  expect(() => encodeAmigaGameLevel({ ...document, files: { ...document.files, clips } }, exit)).toThrow(/twolev\.clips has \d+ packed bytes.*16000/);
});

it('packs wall overrides as original Amiga resources', () => {
  const document = openLevel('Original', originalFiles(1)), bytes = new Uint8Array(18560).fill(128);
  const archive = unzipSync(encodeAmigaGameLevel({ ...document, wallOverrides: [{ texture: 0, bytes }] }, exits[0]!));
  const wall = archive['includes/walls/GreenMechanic.wad']!;
  expect(isSb(wall)).toBe(true);
  expect(unpackSb(wall)).toEqual(bytes);
});

function noisyBytes(length: number): Uint8Array {
  const bytes = new Uint8Array(length);
  let random = 42;
  for (let index = 0; index < length; index++) {
    random = (Math.imul(random, 1664525) + 1013904223) >>> 0;
    bytes[index] = random >>> 24;
  }
  return bytes;
}

it('encodes overlapping matches and more than one LH6 block', () => {
  const bytes = noisyBytes(90000);
  bytes.fill(220, 85000);
  expect(unpackSb(packSb(bytes))).toEqual(bytes);
});
