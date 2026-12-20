import { zipSync } from 'fflate';
import { expect, it } from 'vitest';
import { openArchive, readFiles } from '../src/model/project';

const blockSize = 512;
const files = {
  'TwoLev.Bin': Uint8Array.from({ length: 38000 }, (_, index) => index & 255),
  'TWOLEV.GRAPH.BIN': Uint8Array.of(1, 2, 3),
  'twolev.clips': Uint8Array.of(4, 5, 6),
};

function disk(ffs: boolean, hasLevels = true): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(1760 * blockSize);
  const block = (id: number) => new DataView(bytes.buffer, id * blockSize, blockSize);
  const word = (id: number, index: number, value: number) => block(id).setUint32(index * 4, value);
  const checksum = (id: number) => {
    let sum = 0;
    for (let index = 0; index < 128; index++) if (index !== 5) sum += block(id).getUint32(index * 4);
    word(id, 5, -sum);
  };
  word(0, 0, 0x444f5300 + Number(ffs));
  word(880, 0, 2); word(880, 3, 72); word(880, 127, 1);
  const entries = (parent: number, names: string[], first: number, type: number) => {
    names.forEach((name, index) => {
      const id = first + index;
      const hash = [...name.toUpperCase()].reduce((value, char) => (value * 13 + char.charCodeAt(0)) & 2047, name.length) % 72;
      word(id, 0, 2); word(id, 1, id); word(id, 125, parent); word(id, 127, type);
      word(id, 124, block(parent).getUint32((6 + hash) * 4));
      word(parent, 6 + hash, id);
      bytes.set([name.length, ...Array.from(name, char => char.charCodeAt(0))], id * blockSize + 432);
      checksum(id);
    });
    checksum(parent);
  };
  if (!hasLevels) { checksum(880); return bytes; }
  entries(880, ['Levels'], 2, 2);
  entries(2, ['LEVEL_P'], 3, 2);
  entries(3, Object.keys(files), 4, -3);

  let nextBlock = 8;
  Object.values(files).forEach((payload, index) => {
    const header = index + 4, overhead = ffs ? 0 : 24, capacity = blockSize - overhead;
    const count = Math.ceil(payload.length / capacity);
    word(header, 81, payload.length); word(header, 4, nextBlock);
    let table = header;
    for (let part = 0; part < count; part++) {
      if (part === 72) {
        const extension = 7;
        word(header, 126, extension); checksum(header);
        table = extension;
        word(table, 0, 16); word(table, 1, table); word(table, 125, header); word(table, 127, -3);
      }
      const id = nextBlock++, tableIndex = part % 72;
      word(table, 77 - tableIndex, id); word(table, 2, tableIndex + 1);
      const chunk = payload.subarray(part * capacity, (part + 1) * capacity);
      bytes.set(chunk, id * blockSize + overhead);
      if (!ffs) {
        word(id, 0, 8); word(id, 1, header); word(id, 2, part + 1); word(id, 3, chunk.length);
        word(id, 4, part + 1 === count ? 0 : id + 1); checksum(id);
      }
    }
    checksum(table);
  });
  return bytes;
}

it.each([false, true])('imports case-insensitive triplets and extension blocks from an ADF (FFS %s)', async ffs => {
  const candidates = await readFiles([new File([disk(ffs)], 'Level disk.ADF')]);
  expect(candidates).toHaveLength(1);
  expect(candidates[0]).toMatchObject({
    name: 'Level 16', playtestSlot: 15, exitZone: null, exportTarget: 'amiga',
    files: { data: files['TwoLev.Bin'], graphics: files['TWOLEV.GRAPH.BIN'], clips: files['twolev.clips'] },
  });
});

it('imports a ZIP with both original disk roles', () => {
  const candidates = openArchive(zipSync({ 'Disks/Disk 1.adf': disk(false, false), 'Disks/Disk 2.adf': disk(true) }), 'Amiga release.zip');
  expect(candidates.map(candidate => candidate.name)).toEqual(['Level 16']);
});

it('reports a missing level disk and rejects corrupt directory blocks', async () => {
  await expect(readFiles([new File([disk(false, false)], 'Boot disk.adf')])).rejects.toThrow(/Select the level disk/);
  const damaged = disk(true);
  damaged[880 * blockSize + 20] = damaged[880 * blockSize + 20]! ^ 1;
  await expect(readFiles([new File([damaged], 'Damaged.adf')])).rejects.toThrow(/invalid checksum/);
});
