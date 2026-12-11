/*
 * Standard AprilTag tag36h11 codebook (first 64 tags, IDs 0..63).
 * Codewords copyright (C) 2013-2016 The Regents of The University of Michigan (APRIL Robotics Lab),
 * BSD 2-clause license.
 *
 * Each codeword encodes 36 bits (6x6 inner grid, row-major MSB -> LSB) inside an 8x8 black border
 * square, surrounded by a 1-cell white quiet zone (10x10 total printed tile).
 */

export const TAG36H11_GRID_BITS = 6;
export const TAG36H11_BLACK_CELLS = 8; // 1-cell black border + 6x6 data + 1-cell black border
export const TAG36H11_TOTAL_CELLS = 10; // includes 1-cell white quiet zone around the black border

export const TAG36H11_CODES: readonly bigint[] = [
  0xd5d628584n, 0xd97f18b49n, 0xdd280910en, 0xe479e9c98n,
  0xebcbca822n, 0xf31dab3acn, 0x056a5d085n, 0x10652e1d4n,
  0x22b1dfeadn, 0x265ad0472n, 0x34fe91b86n, 0x3ff962cd5n,
  0x43a25329an, 0x474b4385fn, 0x4e9d243e9n, 0x5246149aen,
  0x5997f5538n, 0x683bb6c4cn, 0x6be4a7211n, 0x7e3158eean,
  0x81da494afn, 0x858339a74n, 0x8cd51a5fen, 0x9f21cc2d7n,
  0xa2cabc89cn, 0xadc58d9ebn, 0xb16e7dfb0n, 0xb8c05eb3an,
  0xd25ef139dn, 0xd607e1962n, 0xe4aba3076n, 0x2dde6a3dan,
  0x43d40c678n, 0x5620be351n, 0x64c47fa65n, 0x686d7002an,
  0x6c16605efn, 0x6fbf50bb4n, 0x8d06d39dcn, 0x9f53856b5n,
  0xadf746dc9n, 0xbc9b084ddn, 0xd290aa77bn, 0xd9e28b305n,
  0xe4dd5c454n, 0xfad2fe6f2n, 0x181a8151an, 0x26be42c2en,
  0x2e10237b8n, 0x405cd5491n, 0x7742eab1cn, 0x85e6ac230n,
  0x8d388cdban, 0x9f853ea93n, 0xc41ea2445n, 0xcf1973594n,
  0x14a34a333n, 0x31eacd15bn, 0x6c79d2dabn, 0x73cbb3935n,
  0x89c155bd3n, 0x8d6a46198n, 0x91133675dn, 0xa708d89fbn,
];

/** Returns a 6x6 row-major array of 0 (black) / 1 (white) for a tag36h11 ID. */
export function getTag36h11Bits(id: number): Uint8Array {
  const code = TAG36H11_CODES[id];
  if (code === undefined) {
    throw new RangeError(`Unsupported tag36h11 id ${id} (supported: 0..${TAG36H11_CODES.length - 1})`);
  }
  const bits = new Uint8Array(36);
  for (let i = 0; i < 36; i++) {
    const shift = BigInt(35 - i);
    bits[i] = Number((code >> shift) & 1n);
  }
  return bits;
}

/** Rotates a 36-bit bigint (6x6 grid) 90 degrees clockwise. */
export function rotateCode90CW(code: bigint): bigint {
  let out = 0n;
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) {
      // Destination (r, c) comes from source (5 - c, r).
      const srcIdx = (5 - c) * 6 + r;
      const dstIdx = r * 6 + c;
      const bit = (code >> BigInt(35 - srcIdx)) & 1n;
      out |= bit << BigInt(35 - dstIdx);
    }
  }
  return out;
}

/** Computes Hamming distance between two 36-bit bigints. */
export function hammingDistance36(a: bigint, b: bigint): number {
  let x = a ^ b;
  let dist = 0;
  while (x !== 0n) {
    x &= x - 1n;
    dist++;
  }
  return dist;
}

/**
 * Generates an exact-scale SVG string for a single tag36h11 marker.
 * `blackSizeMm` is the physical side length of the 8x8 black border square.
 * Total rendered SVG size including the 1-cell white quiet zone is `blackSizeMm * (10 / 8)`.
 */
export function generateTag36h11Svg(id: number, blackSizeMm: number, includeCaption = false, caption = ''): string {
  const bits = getTag36h11Bits(id);
  const totalMm = (blackSizeMm * TAG36H11_TOTAL_CELLS) / TAG36H11_BLACK_CELLS;
  const topHeaderCells = includeCaption ? 1.15 : 0;
  const bottomCaptionCells = includeCaption ? 1.45 : 0;
  const viewH = TAG36H11_TOTAL_CELLS + topHeaderCells + bottomCaptionCells;
  const mmPerCell = totalMm / TAG36H11_TOTAL_CELLS;
  const totalHeightMm = viewH * mmPerCell;
  const yOff = topHeaderCells;

  const rects: string[] = [
    `<rect x="0" y="0" width="${TAG36H11_TOTAL_CELLS}" height="${viewH.toFixed(2)}" fill="#ffffff"/>`,
  ];

  if (includeCaption) {
    // Clear orientation arrow strictly outside the white quiet zone so tag decoding is untouched.
    rects.push(`<polygon points="5,0.12 4.45,0.82 5.55,0.82" fill="#d97706"/>`);
    rects.push(
      `<text x="5" y="0.92" dx="1.55" text-anchor="start" font-family="monospace" font-weight="700" font-size="0.62" fill="#111111">TOP  #${id}</text>`,
    );
  }

  rects.push(
    `<rect x="1" y="${(yOff + 1).toFixed(2)}" width="${TAG36H11_BLACK_CELLS}" height="${TAG36H11_BLACK_CELLS}" fill="#000000"/>`,
  );

  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) {
      if (bits[r * 6 + c] === 1) {
        rects.push(`<rect x="${c + 2}" y="${(yOff + r + 2).toFixed(2)}" width="1" height="1" fill="#ffffff"/>`);
      }
    }
  }

  if (includeCaption) {
    const label = caption || `tag36h11 #${id} (${blackSizeMm.toFixed(0)} mm)`;
    rects.push(
      `<text x="5" y="${(yOff + 10.9).toFixed(2)}" text-anchor="middle" font-family="monospace" font-size="0.56" fill="#111111">${escapeXml(label)}</text>`,
    );
  }

  return (
    `<svg xmlns="http://www.w3.org/2000/svg" width="${totalMm.toFixed(2)}mm" height="${totalHeightMm.toFixed(2)}mm" viewBox="0 0 ${TAG36H11_TOTAL_CELLS} ${viewH.toFixed(2)}">` +
    rects.join('') +
    `</svg>`
  );
}

/**
 * Renders a tag36h11 marker into an RGBA Uint8ClampedArray (useful for synthetic tests and previews).
 * Returns the pixel buffer plus the exact pixel coordinates of the 4 outer corners of the 8x8 black square.
 */
export function renderTag36h11ToRgba(
  id: number,
  cellPx: number,
): {
  width: number;
  height: number;
  data: Uint8ClampedArray;
  blackCorners: [number, number][];
} {
  const bits = getTag36h11Bits(id);
  const size = TAG36H11_TOTAL_CELLS * cellPx;
  const data = new Uint8ClampedArray(size * size * 4);
  data.fill(255);

  const setCell = (cellRow: number, cellCol: number, val: number) => {
    const y0 = cellRow * cellPx;
    const x0 = cellCol * cellPx;
    for (let y = y0; y < y0 + cellPx; y++) {
      for (let x = x0; x < x0 + cellPx; x++) {
        const idx = (y * size + x) * 4;
        data[idx] = val;
        data[idx + 1] = val;
        data[idx + 2] = val;
        data[idx + 3] = 255;
      }
    }
  };

  // Black 8x8 border inside 1-cell white quiet zone.
  for (let r = 1; r <= 8; r++) {
    for (let c = 1; c <= 8; c++) {
      setCell(r, c, 0);
    }
  }
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) {
      if (bits[r * 6 + c] === 1) {
        setCell(r + 2, c + 2, 255);
      }
    }
  }

  const p0 = cellPx;
  const p1 = 9 * cellPx;
  return {
    width: size,
    height: size,
    data,
    blackCorners: [
      [p0, p0], // top-left
      [p1, p0], // top-right
      [p1, p1], // bottom-right
      [p0, p1], // bottom-left
    ],
  };
}

function escapeXml(str: string): string {
  return str
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&apos;');
}
