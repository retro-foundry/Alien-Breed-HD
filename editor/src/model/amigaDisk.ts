import { LevelFormatError } from './binary';

const blockSize = 512;
const pointersPerBlock = 72;
const headerBlock = 2, dataBlock = 8, listBlock = 16;
const rootKind = 1, directoryKind = 2, fileKind = -3;
const levelParts = new Set(['twolev.bin', 'twolev.graph.bin', 'twolev.clips']);

function unsigned(block: DataView, word: number): number { return block.getUint32(word * 4); }
function kind(block: DataView): number { return block.getInt32(blockSize - 4); }

/** Read the root, directory hash chains and file blocks of a standard DOS0/1
 * floppy image. The game archives its maps separately inside these files. */
class AmigaDisk {
  readonly root: number;
  private readonly payloadOffset: number;

  constructor(private readonly image: Uint8Array, private readonly name: string) {
    if (image.length !== 901120 && image.length !== 1802240)
      throw new LevelFormatError('expected a standard 880 KiB or 1760 KiB ADF image', name);
    const format = this.block(0).getUint32(0);
    if (format !== 0x444f5300 && format !== 0x444f5301)
      throw new LevelFormatError('expected an AmigaDOS OFS or FFS disk. Select the original level disk image', name);
    this.payloadOffset = format === 0x444f5300 ? 24 : 0;
    // AmigaDOS floppy geometry places the root at the midpoint even on
    // non-bootable disks, whose boot block may omit the root pointer.
    this.root = image.length / blockSize / 2;
  }

  private fail(block: number, message: string): never {
    throw new LevelFormatError(`ADF block ${block} ${message}`, this.name);
  }

  private block(id: number): DataView {
    const offset = id * blockSize;
    if (offset + blockSize > this.image.length) this.fail(id, 'is outside the disk image');
    return new DataView(this.image.buffer, this.image.byteOffset + offset, blockSize);
  }

  private checkedBlock(id: number, type: number): DataView {
    if (id < 2) this.fail(id, 'points into the boot area');
    const block = this.block(id);
    if (unsigned(block, 0) !== type) this.fail(id, 'has the wrong block type');
    let sum = 0;
    for (let word = 0; word < blockSize / 4; word++) sum = (sum + unsigned(block, word)) >>> 0;
    if (sum !== 0) this.fail(id, 'has an invalid checksum');
    return block;
  }

  children(directory: number): Map<string, number> {
    const parent = this.checkedBlock(directory, headerBlock);
    const root = directory === this.root;
    if (kind(parent) !== (root ? rootKind : directoryKind)) this.fail(directory, 'is not a directory');
    if (root && unsigned(parent, 3) !== pointersPerBlock) this.fail(directory, 'has an invalid directory table');
    const seen = new Set<number>(), entries = new Map<string, number>();
    for (let bucket = 0; bucket < pointersPerBlock; bucket++) {
      let id = unsigned(parent, 6 + bucket);
      while (id !== 0) {
        if (seen.has(id)) this.fail(id, 'repeats in a directory chain');
        seen.add(id);
        const child = this.checkedBlock(id, headerBlock);
        if (unsigned(child, 1) !== id || unsigned(child, 125) !== directory) this.fail(id, 'has an invalid directory link');
        const length = child.getUint8(432);
        if (length < 1 || length > 30) this.fail(id, 'has an invalid entry name');
        const name = String.fromCharCode(...new Uint8Array(child.buffer, child.byteOffset + 433, length)).toLowerCase();
        if (entries.has(name)) this.fail(id, 'duplicates a directory entry');
        entries.set(name, id);
        id = unsigned(child, 124);
      }
    }
    return entries;
  }

  file(header: number): Uint8Array {
    const first = this.checkedBlock(header, headerBlock);
    if (kind(first) !== fileKind) this.fail(header, 'is not a regular file');
    const size = unsigned(first, 81), capacity = blockSize - this.payloadOffset;
    if (size === 0 || size > this.image.length) this.fail(header, 'has an invalid file size');
    const bytes = new Uint8Array(size), seen = new Set([header, this.root]);
    let list = first, listId = header, offset = 0, sequence = 1;
    for (;;) {
      const count = unsigned(list, 2);
      if (count < 1 || count > pointersPerBlock || count > Math.ceil((size - offset) / capacity))
        this.fail(listId, 'has an invalid file block count');
      for (let index = 0; index < count; index++) {
        // File data pointers are stored from the end of the table backwards.
        const id = unsigned(list, 77 - index);
        if (id < 2 || seen.has(id)) this.fail(id, 'has an invalid or repeated file data pointer');
        seen.add(id);
        const length = Math.min(capacity, size - offset);
        const block = this.payloadOffset ? this.checkedBlock(id, dataBlock) : this.block(id);
        if (this.payloadOffset && (unsigned(block, 1) !== header || unsigned(block, 2) !== sequence || unsigned(block, 3) !== length))
          this.fail(id, 'does not match the OFS file data sequence');
        bytes.set(new Uint8Array(block.buffer, block.byteOffset + this.payloadOffset, length), offset);
        offset += length;
        sequence++;
      }
      listId = unsigned(list, 126);
      if (!listId) break;
      if (seen.has(listId) || offset === size) this.fail(listId, 'has an invalid or repeated file extension pointer');
      seen.add(listId);
      list = this.checkedBlock(listId, listBlock);
      if (kind(list) !== fileKind || unsigned(list, 1) !== listId || unsigned(list, 125) !== header)
        this.fail(listId, 'does not belong to this file');
    }
    if (offset !== size) this.fail(header, 'has an incomplete file');
    return bytes;
  }
}

export function readAmigaLevelDisk(image: Uint8Array, name: string): Record<string, Uint8Array> {
  const disk = new AmigaDisk(image, name);
  const entries: Record<string, Uint8Array> = {};
  const levels = disk.children(disk.root).get('levels');
  if (levels === undefined) return entries;
  for (const [folder, directory] of disk.children(levels)) {
    if (!/^level_[a-p]$/.test(folder)) continue;
    for (const [filename, block] of disk.children(directory)) {
      if (levelParts.has(filename)) entries[`levels/${folder}/${filename}`] = disk.file(block);
    }
  }
  return entries;
}
