import { strFromU8, strToU8, unzipSync, zipSync } from 'fflate';
import { assertPlayableGraphics } from './renderLimits';
import { exportLevel, openLevel, type LevelDocument, type LevelFiles } from './level';
import { decodeLevelSetupDetails, encodeLevelSetup } from './levelSetup';
import { roomSourceSnapshot, restoreRoomSource, sourceMatchesLevel } from './roomSource';
import { restoreSourceStarts, type SourceStart } from './sourceStarts';
import { restoreSourceObjects, validateSourceObjects, type SourceObject } from './sourceObjects';
import { restoreSourceTeleports, type SourceTeleport } from './sourceTeleports';
import { restoreRoomAppearances, validateRoomAppearances, type RoomAppearance } from './roomAppearance';
import { nativeWallSheets, restoreWallOverrides, wallOverrideFiles, type WallOverride } from './wallOverrides';
import { readWallTexture } from './wallTextures';
import { amigaLevelFiles } from './amigaExport';
import { readAmigaLevelDisk } from './amigaDisk';
import { isSb } from './sb';

const MAX_ARCHIVE = 64 * 1024 * 1024;
const MAX_FILE = 16 * 1024 * 1024;
const LEVEL_NAMES = ['twolev.bin', 'twolev.graph.bin', 'twolev.clips', 'twolev.cfg'];
const MANIFEST = 'alien-breed-project.json';
const ROOM_SOURCE = 'room-source.json';
const PLAYER_STARTS = 'player-starts.json';
const OBJECT_PLACEMENTS = 'object-placements.json';
const TELEPORTER_LINKS = 'teleporter-links.json';
const ROOM_APPEARANCES = 'room-appearances.json';
const isDiskImage = (name: string) => /\.adf$/i.test(name);
const archiveEntryName = (path: string) => path.replaceAll('\\', '/').split('/').at(-1)?.toLowerCase() ?? '';
export type ExportTarget = 'hd' | 'amiga';
export interface ProjectCandidate { name: string; folder: string; files: LevelFiles; exportTarget: ExportTarget; playtestSlot: number; exitZone: number | null; roomSourceSnapshot?: unknown; drawGroups?: readonly number[]; sourceStarts?: readonly SourceStart[]; sourceObjects?: readonly SourceObject[]; sourceTeleports?: readonly SourceTeleport[]; roomAppearances?: readonly RoomAppearance[]; wallOverrides?: readonly WallOverride[] }

export function encodeProject(document: LevelDocument): Uint8Array {
  const files = exportLevel(document);
  const walls = document.wallOverrides ? restoreWallOverrides(document.wallOverrides) : undefined;
  const entries: Record<string, Uint8Array> = {
    [MANIFEST]: strToU8(JSON.stringify({ format: 'alien-breed-level-project', version: walls?.some(asset => asset.sourcePng) ? 10 : walls ? 9 : document.roomAppearances ? 8 : document.sourceTeleports ? 7 : document.sourceObjects ? 6 : document.sourceStarts ? 5 : 4, name: document.name, playtestSlot: document.playtestSlot, exitZone: document.exitZone,
      ...(walls ? { wallAssets: walls.map(asset => asset.texture), sourceFiles: [ROOM_SOURCE,
        ...(document.sourceStarts ? [PLAYER_STARTS] : []), ...(document.sourceObjects ? [OBJECT_PLACEMENTS] : []),
        ...(document.sourceTeleports ? [TELEPORTER_LINKS] : []), ...(document.roomAppearances ? [ROOM_APPEARANCES] : []),
        ...(document.drawGroups ? ['level/twolev.cfg'] : [])],
        ...(walls.some(asset => asset.sourcePng) ? { wallSourcePng: walls.filter(asset => asset.sourcePng).map(asset => asset.texture) } : {}) } : {}) })),
    ...Object.fromEntries((walls ?? []).map(asset => [`assets/walls/${asset.texture}.wad`, asset.bytes])),
    ...Object.fromEntries((walls ?? []).filter(asset => asset.sourcePng).map(asset => [`assets/wall-sources/${asset.texture}.png`, asset.sourcePng!])),
    [ROOM_SOURCE]: strToU8(JSON.stringify(roomSourceSnapshot(document.roomSource))),
    ...(document.sourceStarts ? { [PLAYER_STARTS]: strToU8(JSON.stringify(restoreSourceStarts(document.sourceStarts))) } : {}),
    ...(document.sourceObjects ? { [OBJECT_PLACEMENTS]: strToU8(JSON.stringify(validateSourceObjects(document, document.sourceObjects))) } : {}),
    ...(document.sourceTeleports ? { [TELEPORTER_LINKS]: strToU8(JSON.stringify(restoreSourceTeleports(document.sourceTeleports))) } : {}),
    ...(document.roomAppearances ? { [ROOM_APPEARANCES]: strToU8(JSON.stringify(validateRoomAppearances(document, document.roomAppearances))) } : {}),
    'level/twolev.bin': files.data, 'level/twolev.graph.bin': files.graphics, 'level/twolev.clips': files.clips,
    ...(document.drawGroups ? { 'level/twolev.cfg': encodeLevelSetup(document.exitZone, document.drawGroups) } : {}),
  };
  if (Object.values(entries).some(bytes => bytes.length > MAX_FILE) || Object.values(entries).reduce((total, bytes) => total + bytes.length, 0) > MAX_ARCHIVE)
    throw new Error('The project exceeds the 64 MiB source archive limit. Use smaller PNG source images or remove unused overrides.');
  const archive = zipSync(entries, { level: 6 });
  if (archive.length > MAX_ARCHIVE) throw new Error('The compressed project exceeds the 64 MiB archive limit. Use smaller PNG source images.');
  return archive;
}

export function encodeGameLevel(document: LevelDocument): Uint8Array {
  assertPlayableGraphics(document);
  if (!sourceMatchesLevel(document)) throw new Error('This editor version cannot yet compile the changed room outlines or source gameplay edits through Export level. Save project preserves all editable source; game export has been stopped to avoid exporting stale geometry or gameplay.');
  const files = exportLevel(document);
  const folder = `levels/level_${String.fromCharCode(97 + document.playtestSlot)}/`;
  return zipSync({ [`${folder}twolev.bin`]: files.data, [`${folder}twolev.graph.bin`]: files.graphics, [`${folder}twolev.clips`]: files.clips,
    ...wallOverrideFiles(document.wallOverrides),
    [`${folder}twolev.cfg`]: encodeLevelSetup(document.exitZone, document.drawGroups),
    'INSTALL.txt': strToU8(`Alien Breed level slot ${document.playtestSlot + 1}\n\nExtract this ZIP into the game's data directory. It replaces ${folder}\nKeep a copy of the original level before replacing it.\n${document.wallOverrides ? 'This export also replaces shared includes/walls materials. Back up those original files; these sheets affect every level using them.\n' : ''}${document.exitZone === null ? '' : 'Custom exit setup requires the updated Alien Breed port; the original Amiga engine uses its built-in exit.\n'}`) }, { level: 6 });
}

export function encodeAmigaGameLevel(document: LevelDocument, slotExit: number): Uint8Array {
  if (!sourceMatchesLevel(document)) throw new Error('Build the latest editable source before exporting for the original Amiga game.');
  return zipSync({ ...amigaLevelFiles(document, slotExit),
    'INSTALL.txt': strToU8(`Alien Breed 3D for Amiga - level slot ${document.playtestSlot + 1}\n\nBack up the files you are replacing. Extract this ZIP, keeping its paths,\ninto the directory containing the original game's levels folder. For the\nfloppy release, install the levels/ files at the same paths on the level disk.\n${document.wallOverrides?.length ? 'The includes/walls replacements go on the disk or in the installation\nthat holds the original wall files. They affect all levels using them.\n' : ''}`) }, { level: 6 });
}

function candidates(entries: Record<string, Uint8Array>, title: string, fromAmigaDisk = false): ProjectCandidate[] {
  let projectName: string | undefined;
  let projectSlot: number | undefined;
  let projectExit: number | null | undefined;
  let sourceSnapshot: unknown;
  let sourceStarts: readonly SourceStart[] | undefined;
  let sourceObjects: readonly SourceObject[] | undefined;
  let sourceTeleports: readonly SourceTeleport[] | undefined;
  let roomAppearances: readonly RoomAppearance[] | undefined;
  let wallOverrides: readonly WallOverride[] | undefined;
  const wallFiles = Object.entries(entries).filter(([path]) => /^(assets\/walls\/|includes\/walls\/)/i.test(path.replaceAll('\\', '/')));
  const pngFiles = Object.keys(entries).filter(path => /^assets\/wall-sources\//i.test(path.replaceAll('\\', '/')));
  const manifest = entries[MANIFEST];
  if (manifest) {
    if (manifest.length > 16384) throw new Error('The project manifest is too large.');
    let metadata: unknown;
    try { metadata = JSON.parse(strFromU8(manifest)); }
    catch { throw new Error('The project manifest is not valid JSON.'); }
    if (!metadata || typeof metadata !== 'object' || !('format' in metadata) || metadata.format !== 'alien-breed-level-project' || !('version' in metadata) || typeof metadata.version !== 'number' || ![1, 2, 3, 4, 5, 6, 7, 8, 9, 10].includes(metadata.version))
      throw new Error('This project format is not supported by this editor version.');
    if (metadata.version >= 9) {
      let pngSlots: number[] = [];
      if (metadata.version === 10) {
        if (!('wallSourcePng' in metadata) || !Array.isArray(metadata.wallSourcePng) || !metadata.wallSourcePng.length
          || metadata.wallSourcePng.length !== pngFiles.length || new Set(metadata.wallSourcePng).size !== pngFiles.length
          || metadata.wallSourcePng.some(id => typeof id !== 'number' || !Number.isInteger(id) || !nativeWallSheets[id]
            || !entries[`assets/wall-sources/${id}.png`])) throw new Error('The original PNG source list is missing or disagrees with its files.');
        pngSlots = metadata.wallSourcePng as number[];
      } else if (pngFiles.length || 'wallSourcePng' in metadata) throw new Error('Original PNG sources require project format version 10.');
      const sourceNames = [ROOM_SOURCE, PLAYER_STARTS, OBJECT_PLACEMENTS, TELEPORTER_LINKS, ROOM_APPEARANCES, 'level/twolev.cfg'];
      if (!('sourceFiles' in metadata) || !Array.isArray(metadata.sourceFiles) || !metadata.sourceFiles.includes(ROOM_SOURCE)
        || new Set(metadata.sourceFiles).size !== metadata.sourceFiles.length || metadata.sourceFiles.some(name => typeof name !== 'string' || !sourceNames.includes(name))
        || sourceNames.some(name => Boolean(entries[name]) !== (metadata.sourceFiles as unknown[]).includes(name)))
        throw new Error('The project editable source file list is missing or disagrees with its files.');
      if (!('wallAssets' in metadata) || !Array.isArray(metadata.wallAssets) || !metadata.wallAssets.length || metadata.wallAssets.length !== wallFiles.length)
        throw new Error('The project wall asset list is missing or disagrees with its files.');
      wallOverrides = restoreWallOverrides(metadata.wallAssets.map((texture: unknown) => {
        if (typeof texture !== 'number' || !Number.isInteger(texture) || !nativeWallSheets[texture]) throw new Error('Invalid project wall asset slot.');
        const bytes = entries[`assets/walls/${texture}.wad`];
        if (!bytes) throw new Error('A project wall asset file is missing.');
        return { texture, bytes, ...(pngSlots.includes(texture) ? { sourcePng: entries[`assets/wall-sources/${texture}.png`]! } : {}) };
      }));
      if (pngSlots.some(id => !wallOverrides!.some(asset => asset.texture === id))) throw new Error('A PNG source has no matching native wall asset.');
    } else if (wallFiles.length || 'wallAssets' in metadata) throw new Error('Wall assets require project format version 9.');
    if (metadata.version < 9 && (pngFiles.length || 'wallSourcePng' in metadata)) throw new Error('Original PNG sources require project format version 10.');
    if (metadata.version >= 2) {
      if (!('playtestSlot' in metadata) || typeof metadata.playtestSlot !== 'number' || !Number.isInteger(metadata.playtestSlot) || metadata.playtestSlot < 0 || metadata.playtestSlot > 15)
        throw new Error('The project has an invalid game level slot. Choose a slot from 1 to 16.');
      projectSlot = metadata.playtestSlot;
    }
    if (metadata.version >= 3) {
      if (!('exitZone' in metadata) || (metadata.exitZone !== null && (typeof metadata.exitZone !== 'number' || !Number.isInteger(metadata.exitZone) || metadata.exitZone < -1 || metadata.exitZone > 255)))
        throw new Error('The project has an invalid exit zone.');
      projectExit = metadata.exitZone as number | null;
    }
    if (metadata.version >= 4) {
      const roomBytes = entries[ROOM_SOURCE];
      if (!roomBytes || roomBytes.length > MAX_FILE) throw new Error('The editable room source is missing or too large.');
      try { sourceSnapshot = JSON.parse(strFromU8(roomBytes)); }
      catch { throw new Error('The editable room source is not valid JSON.'); }
    } else if (entries[ROOM_SOURCE]) throw new Error('Editable room source requires project format version 4.');
    if (metadata.version >= 5 && (metadata.version === 5 || entries[PLAYER_STARTS])) {
      const startBytes = entries[PLAYER_STARTS];
      if (!startBytes || startBytes.length > 4096) throw new Error('The editable player starts are missing or too large.');
      let value: unknown;
      try { value = JSON.parse(strFromU8(startBytes)); }
      catch { throw new Error('The editable player starts are not valid JSON.'); }
      sourceStarts = restoreSourceStarts(value);
    } else if (entries[PLAYER_STARTS]) throw new Error('Editable player starts require project format version 5.');
    if (metadata.version >= 6 && (metadata.version === 6 || entries[OBJECT_PLACEMENTS])) {
      const objectBytes = entries[OBJECT_PLACEMENTS];
      if (!objectBytes || objectBytes.length > 65536) throw new Error('The editable object placements are missing or too large.');
      let value: unknown;
      try { value = JSON.parse(strFromU8(objectBytes)); }
      catch { throw new Error('The editable object placements are not valid JSON.'); }
      sourceObjects = restoreSourceObjects(value);
    } else if (entries[OBJECT_PLACEMENTS]) throw new Error('Editable object placements require project format version 6.');
    if (metadata.version >= 7 && (metadata.version === 7 || entries[TELEPORTER_LINKS])) {
      const linkBytes = entries[TELEPORTER_LINKS];
      if (!linkBytes || linkBytes.length > 65536) throw new Error('The editable teleporter links are missing or too large.');
      let value: unknown;
      try { value = JSON.parse(strFromU8(linkBytes)); }
      catch { throw new Error('The editable teleporter links are not valid JSON.'); }
      sourceTeleports = restoreSourceTeleports(value);
    } else if (entries[TELEPORTER_LINKS]) throw new Error('Editable teleporter links require project format version 7.');
    if (metadata.version >= 8 && (metadata.version === 8 || entries[ROOM_APPEARANCES])) {
      const appearanceBytes = entries[ROOM_APPEARANCES];
      if (!appearanceBytes || appearanceBytes.length > 65536) throw new Error('The room appearances are missing or too large.');
      let value: unknown;
      try { value = JSON.parse(strFromU8(appearanceBytes)); }
      catch { throw new Error('The room appearances are not valid JSON.'); }
      roomAppearances = restoreRoomAppearances(value);
    } else if (entries[ROOM_APPEARANCES]) throw new Error('Room appearances require project format version 8.');
    if ('name' in metadata && typeof metadata.name === 'string') projectName = metadata.name.slice(0, 200);
  }
  if (!manifest && pngFiles.length) throw new Error('Original PNG sources require a project manifest.');
  if (!manifest && wallFiles.length) wallOverrides = restoreWallOverrides(wallFiles.map(([path, bytes]) => {
    const name = path.replaceAll('\\', '/').toLowerCase();
    const sheet = nativeWallSheets.find(sheet => `includes/walls/${sheet.name}`.toLowerCase() === name);
    if (!sheet) throw new Error('The archive contains an unsupported wall asset path.');
    return { texture: sheet.id, bytes: readWallTexture(bytes, sheet).bytes };
  }));
  const groups = new Map<string, Record<string, Uint8Array>>();
  for (const [name, bytes] of Object.entries(entries)) {
    const path = name.replaceAll('\\', '/');
    if (path.includes('\0') || path.split('/').includes('..')) throw new Error('The archive contains an unsafe file path.');
    const base = archiveEntryName(path);
    if (!LEVEL_NAMES.includes(base)) continue;
    const folder = path.slice(0, path.length - base.length);
    const group = groups.get(folder) ?? {};
    if (group[base]) throw new Error(`The archive contains duplicate ${base} files in the same level.`);
    if (bytes.length > MAX_FILE) throw new Error(`${base} exceeds the 16 MiB level-file limit.`);
    group[base] = bytes;
    groups.set(folder, group);
  }
  const result: ProjectCandidate[] = [];
  for (const [folder, files] of groups) {
    const data = files['twolev.bin'], graphics = files['twolev.graph.bin'], clips = files['twolev.clips'];
    if (!data || !graphics || !clips) throw new Error(`The level in ${folder || 'this selection'} needs all three files: twolev.bin, twolev.graph.bin and twolev.clips.`);
    const letter = /level_([a-p])\/$/i.exec(folder)?.[1];
    const setup = files['twolev.cfg'] ? decodeLevelSetupDetails(files['twolev.cfg']) : undefined, setupExit = setup?.exitZone;
    if (projectExit !== undefined && setupExit !== undefined && projectExit !== setupExit) throw new Error('The project manifest and level setup disagree about the exit zone.');
    // HD exports always include a setup file, even when retaining the stock exit.
    const exportTarget = !manifest && !setup && (fromAmigaDisk || [data, graphics, clips].every(isSb)) ? 'amiga' : 'hd';
    result.push({ name: projectName ?? (letter ? `Level ${letter.toLowerCase().charCodeAt(0) - 96}` : title), folder, files: { data, graphics, clips },
      exportTarget,
      playtestSlot: projectSlot ?? (letter ? letter.toLowerCase().charCodeAt(0) - 97 : 0), exitZone: projectExit !== undefined ? projectExit : setupExit ?? null,
      ...(setup?.drawGroups ? { drawGroups: setup.drawGroups } : {}), ...(sourceSnapshot === undefined ? {} : { roomSourceSnapshot: sourceSnapshot }),
      ...(sourceStarts === undefined ? {} : { sourceStarts }), ...(sourceObjects === undefined ? {} : { sourceObjects }),
      ...(sourceTeleports === undefined ? {} : { sourceTeleports }), ...(roomAppearances === undefined ? {} : { roomAppearances }),
      ...(wallOverrides === undefined ? {} : { wallOverrides }) });
  }
  if (result.length === 0) throw new Error('No game level was found. Open an Amiga level disk (.adf), a level ZIP, an .ab3d project, or all three twolev files together.');
  if (entries[ROOM_SOURCE] && (!manifest || result.length !== 1)) throw new Error('Editable room source must belong to one saved project.');
  if (entries[PLAYER_STARTS] && (!manifest || result.length !== 1)) throw new Error('Editable player starts must belong to one saved project.');
  if (entries[OBJECT_PLACEMENTS] && (!manifest || result.length !== 1)) throw new Error('Editable object placements must belong to one saved project.');
  if (entries[TELEPORTER_LINKS] && (!manifest || result.length !== 1)) throw new Error('Editable teleporter links must belong to one saved project.');
  if (entries[ROOM_APPEARANCES] && (!manifest || result.length !== 1)) throw new Error('Room appearances must belong to one saved project.');
  return result.sort((a, b) => a.folder.localeCompare(b.folder, undefined, { numeric: true }));
}

function diskCandidates(images: readonly [string, Uint8Array][]): ProjectCandidate[] {
  const entries: Record<string, Uint8Array> = {};
  for (const [name, image] of images) {
    for (const [path, bytes] of Object.entries(readAmigaLevelDisk(image, name))) {
      if (Object.hasOwn(entries, path)) throw new Error(`More than one disk contains ${path}. Open one set of disks at a time.`);
      entries[path] = bytes;
    }
  }
  if (Object.keys(entries).length === 0) throw new Error('No game levels were found on these Amiga disks. Select the level disk (Disk 2).');
  return candidates(entries, 'Amiga level', true);
}

export function openArchive(bytes: Uint8Array, name: string): ProjectCandidate[] {
  if (bytes.length > MAX_ARCHIVE) throw new Error('The archive exceeds the 64 MiB import limit.');
  const allowAdf = /\.zip$/i.test(name);
  let extracted = 0;
  let entries: Record<string, Uint8Array>;
  try {
    entries = unzipSync(bytes, { filter(file) {
      const base = archiveEntryName(file.name);
      if (!(allowAdf && isDiskImage(base)) && !LEVEL_NAMES.includes(base) && !/^(assets\/(walls|wall-sources)\/|includes\/walls\/)/i.test(file.name.replaceAll('\\', '/'))
        && ![MANIFEST, ROOM_SOURCE, PLAYER_STARTS, OBJECT_PLACEMENTS, TELEPORTER_LINKS, ROOM_APPEARANCES].includes(file.name)) return false;
      if (file.originalSize > MAX_FILE || (extracted += file.originalSize) > MAX_ARCHIVE)
        throw new Error('The archive contains too much unpacked level data.');
      return true;
    } });
  } catch (error) {
    throw new Error(`Could not open ${name}: ${error instanceof Error ? error.message : 'invalid ZIP data'}`);
  }
  if (allowAdf && !entries[MANIFEST] && !Object.keys(entries).some(path => LEVEL_NAMES.includes(archiveEntryName(path)))) {
    const disks = Object.entries(entries).filter(([path]) => isDiskImage(path));
    if (disks.length) return diskCandidates(disks);
  }
  return candidates(entries, name.replace(/\.(ab3d|zip)$/i, ''));
}

export function decodeProject(bytes: Uint8Array): LevelDocument {
  const projects = openArchive(bytes, 'Recovered project');
  if (projects.length !== 1) throw new Error('A saved project must contain exactly one level.');
  const project = projects[0]!;
  return openProjectCandidate(project);
}

export function openProjectCandidate(project: ProjectCandidate): LevelDocument {
  const document = openLevel(project.name, project.files, project.playtestSlot, project.exitZone, project.drawGroups);
  const restored = { ...document, ...(project.roomSourceSnapshot === undefined ? {} : { roomSource: restoreRoomSource(document, project.roomSourceSnapshot) }),
    ...(project.sourceStarts === undefined ? {} : { sourceStarts: restoreSourceStarts(project.sourceStarts) }),
    ...(project.sourceObjects === undefined ? {} : { sourceObjects: validateSourceObjects(document, project.sourceObjects) }),
    ...(project.sourceTeleports === undefined ? {} : { sourceTeleports: restoreSourceTeleports(project.sourceTeleports) }) };
  return { ...restored, ...(project.roomAppearances === undefined ? {} : { roomAppearances: validateRoomAppearances(restored, project.roomAppearances) }),
    ...(project.wallOverrides === undefined ? {} : { wallOverrides: restoreWallOverrides(project.wallOverrides) }) };
}

export async function readFiles(files: File[]): Promise<ProjectCandidate[]> {
  if (files.length === 1 && /\.(zip|ab3d)$/i.test(files[0]?.name ?? '')) {
    const file = files[0]!;
    if (file.size > MAX_ARCHIVE) throw new Error('The archive exceeds the 64 MiB import limit.');
    return openArchive(new Uint8Array(await file.arrayBuffer()), file.name);
  }
  if (files.some(file => isDiskImage(file.name))) {
    if (!files.every(file => isDiskImage(file.name))) throw new Error('Select the Amiga disk images together, or open the other level files separately.');
    let total = 0;
    const images: [string, Uint8Array][] = [];
    for (const file of files) {
      if (file.size > MAX_FILE || (total += file.size) > MAX_ARCHIVE) throw new Error('The selected Amiga disks exceed the import size limit.');
      images.push([file.name, new Uint8Array(await file.arrayBuffer())]);
    }
    return diskCandidates(images);
  }
  const entries: Record<string, Uint8Array> = {};
  for (const file of files) {
    if (file.size > MAX_FILE) throw new Error(`${file.name} exceeds the 16 MiB level-file limit.`);
    const name = file.webkitRelativePath || file.name;
    if (entries[name]) throw new Error(`More than one file is named ${name}.`);
    entries[name] = new Uint8Array(await file.arrayBuffer());
  }
  return candidates(entries, 'Imported level');
}
