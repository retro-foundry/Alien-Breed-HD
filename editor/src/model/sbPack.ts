import { BinaryWriter } from './writer';

const dictionarySize = 32768;
const maxMatch = 256;
const maxBlockTokens = 65535;

class BitWriter {
  private pending = 0;
  private count = 0;

  constructor(private readonly output: BinaryWriter) {}

  write(value: number, width: number): void {
    this.pending = (this.pending << width) | value;
    this.count += width;
    while (this.count >= 8) {
      this.count -= 8;
      this.output.byte((this.pending >>> this.count) & 255);
    }
    this.pending &= (1 << this.count) - 1;
  }

  finish(): void {
    if (this.count) this.output.byte(this.pending << (8 - this.count));
  }
}

interface Token { symbol: number; distance: number }

function tokenize(bytes: Uint8Array): Token[] {
  const heads = new Int32Array(65536).fill(-1);
  const previous = new Int32Array(bytes.length);
  const hash = (offset: number) => ((bytes[offset]! * 251 + bytes[offset + 1]!) * 251 + bytes[offset + 2]!) & 65535;
  const tokens: Token[] = [];
  let position = 0;
  while (position < bytes.length) {
    const available = Math.min(maxMatch, bytes.length - position);
    let bestLength = 2, distance = 0;
    if (available >= 3) {
      let candidate = heads[hash(position)]!;
      for (let tries = 0; tries < 64 && candidate >= Math.max(0, position - dictionarySize); tries++) {
        let length = 0;
        while (length < available && bytes[candidate + length] === bytes[position + length]) length++;
        if (length > bestLength) {
          bestLength = length;
          distance = position - candidate - 1;
          if (length === available) break;
        }
        candidate = previous[candidate]!;
      }
    }
    const match = bestLength >= 3;
    tokens.push({ symbol: match ? bestLength + 253 : bytes[position]!, distance });
    const end = position + (match ? bestLength : 1);
    for (; position < end && position + 2 < bytes.length; position++) {
      const bucket = hash(position);
      previous[position] = heads[bucket]!;
      heads[bucket] = position;
    }
    position = end;
  }
  return tokens;
}

function writeTables(bits: BitWriter): void {
  // The code-length alphabet has two one-bit codes (symbols 10 and 11).
  // They describe the 8- and 9-bit lengths in the literal/match alphabet.
  bits.write(12, 5);
  for (let symbol = 0; symbol < 12; symbol++) {
    bits.write(symbol >= 10 ? 1 : 0, 3);
    if (symbol === 2) bits.write(0, 2);
  }
  bits.write(510, 9);
  for (let symbol = 0; symbol < 510; symbol++) bits.write(symbol < 2 ? 0 : 1, 1);

  // All sixteen distance prefixes have four-bit codes.
  bits.write(16, 5);
  for (let prefix = 0; prefix < 16; prefix++) bits.write(4, 3);
}

/** =SB= LH6 stream for UnLHA. Fixed canonical tables keep the encoder small;
 * matches use the original 32 KiB window and may overlap their own output. */
export function packSb(bytes: Uint8Array): Uint8Array {
  if (!bytes.length) throw new Error('Cannot pack an empty =SB= file.');
  const output = new BinaryWriter();
  output.long(0x3d53423d); output.long(bytes.length); const size = output.reserve(4);
  const bits = new BitWriter(output);
  const tokens = tokenize(bytes);
  for (let start = 0; start < tokens.length; start += maxBlockTokens) {
    const end = Math.min(start + maxBlockTokens, tokens.length);
    bits.write(end - start, 16);
    writeTables(bits);
    for (let index = start; index < end; index++) {
      const { symbol, distance } = tokens[index]!;
      bits.write(symbol < 2 ? symbol : symbol + 2, symbol < 2 ? 8 : 9);
      if (symbol < 256) continue;
      const prefix = 32 - Math.clz32(distance);
      bits.write(prefix, 4);
      if (prefix > 1) bits.write(distance - (1 << (prefix - 1)), prefix - 1);
    }
  }
  bits.finish();
  output.patchLong(size, output.offset - 12);
  return output.finish();
}
