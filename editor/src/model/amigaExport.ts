import { BinaryReader } from './binary';
import { sameBytes, type LevelDocument } from './level';
import { isSb } from './sb';
import { packSb } from './sbPack';
import { wallOverrideFiles } from './wallOverrides';

// AB3DI.s PlayTheGame / AllocLevelMemory and includes/AB3DI.i. The
// data and graphics inputs share the clips allocation as a read buffer.
const levelFiles = [
  { key: 'data', name: 'twolev.bin', unpacked: 120000, packed: 40000 },
  { key: 'graphics', name: 'twolev.graph.bin', unpacked: 50000, packed: 40000 },
  { key: 'clips', name: 'twolev.clips', unpacked: 40000, packed: 16000 },
] as const;

function withinLimit(name: string, size: number, limit: number, unit: string): void {
  if (size > limit) throw new Error(`${name} has ${size} ${unit}. The original Amiga game supports ${limit}. Reduce the level detail or use the Alien Breed HD export.`);
}

function validateAmigaLevel(document: LevelDocument, slotExit: number): void {
  if (document.drawGroups?.some((owner, room) => owner !== room))
    throw new Error('This build needs Alien Breed HD draw groups. Divide concave outlines into separate convex rooms before exporting for the original Amiga game.');
  if (!document.zones.some(zone => zone.fileId === slotExit)
    || (document.exitZone !== null && !document.zones.some(zone => zone.id === document.exitZone && zone.fileId === slotExit)))
    throw new Error(`The original Amiga game uses exit room ${slotExit} in slot ${document.playtestSlot + 1}. Choose Original slot exit and retain its room, or choose a slot whose built-in exit matches this build.`);

  const data = new BinaryReader(document.files.data, 'twolev.bin');
  const graphics = new BinaryReader(document.files.graphics, 'twolev.graph.bin');
  const roomSlots = (graphics.i32(12) - 16) / 4;
  // assignclips traverses the data offsets without skipping absent entries.
  if (data.i16(16) + 1 !== roomSlots || document.zones.length !== roomSlots)
    throw new Error('The original Amiga loader requires a complete room table matching the level header. Repair the room table before exporting.');

  // RotateLevelPts, CalcPLR1InLine and the fixed 32-byte visibility bitset.
  withinLimit('The map point table', document.points.length, 800, 'points');
  withinLimit('The object point table', data.i16(20) + 1, 250, 'points');
  withinLimit('The object table', document.objects.length, 250, 'records');
  for (const zone of document.zones) {
    // OrderZones reserves entry zero and writes eight bytes per visible room.
    withinLimit(`Room ${zone.id} visibility`, zone.visibility.length, 199, 'rooms');
    // InsertList and the original collision routines scale IDs as signed words.
    if ([...zone.boundaryIds, ...zone.wallIds].some(line => line > 2047))
      throw new Error(`Room ${zone.id} uses a collision line above index 2047. Reduce the level geometry before exporting for the original Amiga game.`);
  }
  for (const kind of ['door', 'lift'] as const) {
    // DoorRoutine/LiftRoutine store a word per record plus the 999 sentinel.
    const mechanisms = document.mechanisms.filter(item => item.kind === kind);
    withinLimit(`The ${kind} table`, mechanisms.length, 39, 'records');
    if (mechanisms.some(item => item.walls.some(wall => wall.line > 2047)))
      throw new Error(`The ${kind} table uses a collision line above index 2047. Reduce the level geometry before exporting for the original Amiga game.`);
  }
}

export function amigaLevelFiles(document: LevelDocument, slotExit: number): Record<string, Uint8Array> {
  validateAmigaLevel(document, slotExit);
  const files: Record<string, Uint8Array> = {};
  const folder = `levels/level_${String.fromCharCode(97 + document.playtestSlot)}/`;
  for (const { key, name, unpacked, packed } of levelFiles) {
    const raw = document.files[key];
    withinLimit(name, raw.length, unpacked, 'unpacked bytes');
    const original = document.encoded[key];
    const reuseOriginal = isSb(original) && original.length <= packed && sameBytes(raw, document.original[key]);
    const bytes = reuseOriginal ? original : packSb(raw);
    withinLimit(name, bytes.length, packed, 'packed bytes');
    files[`${folder}${name}`] = bytes;
  }
  for (const [path, raw] of Object.entries(wallOverrideFiles(document.wallOverrides))) {
    const bytes = packSb(raw);
    // WallChunk.s LoadWalls reads the entire file into the 32 KiB WorkSpace.
    withinLimit(path, bytes.length, 32768, 'packed bytes');
    files[path] = bytes;
  }
  return files;
}
