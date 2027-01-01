"""Build the shared AGA pens from the game's shaded 0RGB sprite and surface palettes."""
from collections import Counter
from pathlib import Path
import sys

from dos_palette import quantize_palette, words


def array(ctype, name, values):
    rows = [', '.join(map(str, values[i:i+16])) for i in range(0, len(values), 16)]
    return f'static const {ctype} {name}[] = {{\n    ' + ',\n    '.join(rows) + '\n};\n'


def rgb565pc_pens(lookup):
    pens = bytearray(65536)
    for raw in range(65536):
        rgb = ((raw & 255) << 8) | (raw >> 8)
        colour = ((rgb >> 4) & 0xf00) | ((rgb >> 3) & 0xf0) | ((rgb >> 1) & 15)
        pens[raw] = lookup[colour]
    return pens


if __name__ == '__main__':
    output, *sources = map(Path, sys.argv[1:])
    counts = Counter()
    for path in sources:
        raw = path.read_bytes()
        # The sprite tables contain 15 shades of 32 colours. Border, title
        # and 256Palette.pal have different layouts.
        if path.suffix != '.pal' or len(raw) == 15 * 32 * 2:
            counts.update(words(raw))
    pens, lookup = quantize_palette(counts, 192)
    output.write_text(array('uint16_t', 'base_colours', pens)
                      + array('uint8_t', 'base_pen', lookup)
                      + array('uint8_t', 'base_rgb565pc', rgb565pc_pens(lookup)), encoding='ascii')
