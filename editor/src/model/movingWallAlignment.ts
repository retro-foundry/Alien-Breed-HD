import type { WallSurface } from './surfaces';

type WallOffsets = Pick<WallSurface, 'horizontalOffset' | 'verticalOffset'>;
const signedWord = (value: number) => value << 16 >> 16;

/** Match level.c's authored door alignment. Native door records store the
 * absolute row at their initial height; their controller stores its bias. */
export function doorTextureBase(base: number, wall: WallOffsets, initialHeight: number): number {
  let tile = base >>> 12, row = base & 4095;
  const authoredTile = wall.horizontalOffset & 65535, authoredRow = wall.verticalOffset & 65535;
  const phase = (authoredRow - ((-Math.floor(initialHeight)) & 255)) & 255;
  if (authoredTile && authoredTile !== (tile & 65535)) tile = authoredTile;
  if (phase && (authoredRow || !(row & 255))) row = (row & ~255) | phase;
  return (tile * 4096 + row) | 0;
}

/** Original AMOS lift bases use 4096-byte tiles. Existing HD exports
 * use packed words. Match the authored tile, or the retained row after a
 * tile edit, to identify the legacy alignment. */
export function liftTextureOffsets(base: number, wall: WallOffsets): WallOffsets {
  const legacyTile = base >> 12, legacyRow = base & 4095;
  let tile = signedWord(base >>> 16), row = signedWord(base);
  if (legacyTile === wall.horizontalOffset || legacyTile === (wall.horizontalOffset & 65535)
    || (wall.horizontalOffset && wall.horizontalOffset !== tile && wall.verticalOffset === legacyRow)) {
    tile = signedWord(legacyTile); row = legacyRow;
  }
  return { horizontalOffset: wall.horizontalOffset || tile, verticalOffset: wall.verticalOffset || row };
}
