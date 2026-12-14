import { BoardPreset, INCH_TO_M, MM_TO_M } from '../types/game';
import { getScanCoasterTags, ScanCoasterVariant } from '../scan/orbitScanner';
import { getTag36h11Bits, TAG36H11_BLACK_CELLS, TAG36H11_TOTAL_CELLS } from './apriltag36h11';
import { getCoasterBaseGuides } from './coasterBaseGuides';

const PT_PER_IN = 72;
const PT_PER_M = PT_PER_IN / INCH_TO_M;
const PT_PER_MM = PT_PER_M * MM_TO_M;

function fmt(n: number): string {
  return n.toFixed(3);
}

function pdfEsc(s: string): string {
  return s.replaceAll('\\', '\\\\').replaceAll('(', '\\(').replaceAll(')', '\\)');
}

function drawPdfEllipse(ops: string[], cx: number, cy: number, rx: number, ry: number): void {
  const kx = 0.55228475 * rx;
  const ky = 0.55228475 * ry;
  ops.push(`${fmt(cx + rx)} ${fmt(cy)} m`);
  ops.push(`${fmt(cx + rx)} ${fmt(cy + ky)} ${fmt(cx + kx)} ${fmt(cy + ry)} ${fmt(cx)} ${fmt(cy + ry)} c`);
  ops.push(`${fmt(cx - kx)} ${fmt(cy + ry)} ${fmt(cx - rx)} ${fmt(cy + ky)} ${fmt(cx - rx)} ${fmt(cy)} c`);
  ops.push(`${fmt(cx - rx)} ${fmt(cy - ky)} ${fmt(cx - kx)} ${fmt(cy - ry)} ${fmt(cx)} ${fmt(cy - ry)} c`);
  ops.push(`${fmt(cx + kx)} ${fmt(cy - ry)} ${fmt(cx + rx)} ${fmt(cy - ky)} ${fmt(cx + rx)} ${fmt(cy)} c S`);
}

function drawPdfCircle(ops: string[], cx: number, cy: number, r: number): void {
  drawPdfEllipse(ops, cx, cy, r, r);
}

function drawPdfCenteredLabel(
  ops: string[],
  x: number,
  y: number,
  text: string,
  fontSizePt: number,
  rgbFill: string,
  whiteHalo = false,
): void {
  const approxWidth = text.length * fontSizePt * 0.58;
  if (whiteHalo) {
    const padX = 1.6;
    const padY = 1.1;
    ops.push('1 1 1 rg');
    ops.push(
      `${fmt(x - approxWidth * 0.5 - padX)} ${fmt(y - fontSizePt * 0.35 - padY)} ${fmt(approxWidth + 2 * padX)} ${fmt(fontSizePt + 2 * padY)} re f`,
    );
  }
  ops.push(`${rgbFill} rg`);
  ops.push(
    `BT /F1 ${fontSizePt.toFixed(1)} Tf ${fmt(x - approxWidth * 0.5)} ${fmt(y - fontSizePt * 0.32)} Td (${pdfEsc(text)}) Tj ET`,
  );
}

function appendCoasterBaseGuidesPdf(
  ops: string[],
  cx: number,
  cy: number,
  ringRadiusMm: number,
  variant: ScanCoasterVariant,
): void {
  const guides = getCoasterBaseGuides(variant);
  const ringR = ringRadiusMm * PT_PER_MM;

  // Full-stage horizontal X & vertical Y centering axes.
  ops.push('[] 0 d 0.6 w 0.80 0.84 0.89 RG');
  ops.push(`${fmt(cx - ringR)} ${fmt(cy)} m ${fmt(cx + ringR)} ${fmt(cy)} l S`);
  ops.push(`${fmt(cx)} ${fmt(cy - ringR)} m ${fmt(cx)} ${fmt(cy + ringR)} l S`);

  // 1. Concentric circular base outlines (solid neutral slate).
  for (const c of guides.circles) {
    ops.push(c.primary ? '[] 0 d 0.72 w 0.28 0.33 0.41 RG' : '[] 0 d 0.45 w 0.58 0.64 0.72 RG');
    drawPdfCircle(ops, cx, cy, c.radiusMm * PT_PER_MM);
  }

  // 2. Elliptical / oval base outlines (dashed steel-blue; major axis L horizontal along X, W along Y = 0 deg).
  for (const e of guides.ellipses) {
    ops.push(e.primary ? '[5.5 3.3] 0 d 0.72 w 0.23 0.43 0.59 RG' : '[4 3.3] 0 d 0.45 w 0.49 0.64 0.76 RG');
    drawPdfEllipse(ops, cx, cy, e.rxMm * PT_PER_MM, e.ryMm * PT_PER_MM);
  }

  // 3. Outer scan-zone ring & center target crosshair inside the smallest (20 mm) circle.
  ops.push('[8 5] 0 d 1.4 w 0.71 0.33 0.04 RG');
  drawPdfCircle(ops, cx, cy, ringR);
  ops.push('[] 0 d 1.0 w 0.71 0.33 0.04 RG');
  const arm = 5.5 * PT_PER_MM;
  ops.push(`${fmt(cx - arm)} ${fmt(cy)} m ${fmt(cx + arm)} ${fmt(cy)} l S`);
  ops.push(`${fmt(cx)} ${fmt(cy - arm)} m ${fmt(cx)} ${fmt(cy + arm)} l S`);

  // 4. Unit FRONT (+X) orientation arrow pointing right along +X (yaw = 0 deg in AR of War).
  const tipX = (variant === 'mini' ? cx + ringR : cx + ringR + 4.2 * PT_PER_MM);
  const baseX = tipX - 3.8 * PT_PER_MM;
  const halfH = 1.9 * PT_PER_MM;
  ops.push('0.71 0.33 0.04 rg');
  ops.push(
    `${fmt(tipX)} ${fmt(cy)} m ${fmt(baseX)} ${fmt(cy + halfH)} l ${fmt(baseX)} ${fmt(cy - halfH)} l f`,
  );
  if (variant !== 'mini') {
    const labelX = cx + ringR + 10.5 * PT_PER_MM;
    drawPdfCenteredLabel(ops, labelX, cy + 2.8 * PT_PER_MM, 'FRONT', 6.5, '0.57 0.25 0.05');
    drawPdfCenteredLabel(ops, labelX, cy - 2.6 * PT_PER_MM, '(+X)', 6.0, '0.57 0.25 0.05');
    const rearX = cx - ringR - 9.5 * PT_PER_MM;
    drawPdfCenteredLabel(ops, rearX, cy, 'REAR (-X)', 5.5, '0.39 0.45 0.55');
  }

  // 5. Haloed size labels along staggered non-overlapping rays (PDF +Y is up).
  for (const c of guides.circles) {
    const lx = cx + c.labelOffsetXMm * PT_PER_MM;
    const ly = cy + c.labelOffsetYMm * PT_PER_MM;
    drawPdfCenteredLabel(
      ops,
      lx,
      ly,
      c.label,
      4.8,
      c.primary ? '0.12 0.16 0.23' : '0.39 0.45 0.55',
      true,
    );
  }
  for (const e of guides.ellipses) {
    const lx = cx + e.labelOffsetXMm * PT_PER_MM;
    const ly = cy + e.labelOffsetYMm * PT_PER_MM;
    drawPdfCenteredLabel(
      ops,
      lx,
      ly,
      e.pdfLabel,
      4.6,
      e.primary ? '0.11 0.31 0.45' : '0.28 0.47 0.62',
      true,
    );
  }
}

function appendAprilTagPdfOps(
  ops: string[],
  cx: number,
  cy: number,
  blackSizeM: number,
  tagId: number,
): { totalPt: number } {
  const blackPt = blackSizeM * PT_PER_M;
  const cellPt = blackPt / TAG36H11_BLACK_CELLS;
  const totalPt = cellPt * TAG36H11_TOTAL_CELLS;

  // 1. Solid white 10x10 cell quiet-zone shield.
  ops.push('1 1 1 rg');
  ops.push(`${fmt(cx - totalPt * 0.5)} ${fmt(cy - totalPt * 0.5)} ${fmt(totalPt)} ${fmt(totalPt)} re f`);

  // 2. Solid black 8x8 border square.
  ops.push('0 0 0 rg');
  ops.push(`${fmt(cx - blackPt * 0.5)} ${fmt(cy - blackPt * 0.5)} ${fmt(blackPt)} ${fmt(blackPt)} re f`);

  // 3. White interior data bits (`r = 0` at top = +Y -> `by = cy + (2 - r) * cellPt`).
  const bits = getTag36h11Bits(tagId);
  ops.push('1 1 1 rg');
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) {
      if (bits[r * 6 + c] === 1) {
        const bx = cx + (c - 3) * cellPt;
        const by = cy + (2 - r) * cellPt;
        ops.push(`${fmt(bx)} ${fmt(by)} ${fmt(cellPt)} ${fmt(cellPt)} re f`);
      }
    }
  }

  return { totalPt };
}

function serializeSinglePagePdf(widthPt: number, heightPt: number, ops: string[]): Uint8Array {
  const streamContent = ops.join('\n') + '\n';
  const enc = new TextEncoder();
  const streamByteLen = enc.encode(streamContent).length;

  const objects = [
    '1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n',
    '2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n',
    `3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${fmt(widthPt)} ${fmt(heightPt)}] /CropBox [0 0 ${fmt(widthPt)} ${fmt(heightPt)}] /TrimBox [0 0 ${fmt(widthPt)} ${fmt(heightPt)}] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n`,
    '4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n',
    `5 0 obj\n<< /Length ${streamByteLen} >>\nstream\n${streamContent}endstream\nendobj\n`,
  ];

  const header = '%PDF-1.4\n';
  let body = header;
  const offsets: number[] = [0];
  let byteCursor = enc.encode(header).length;

  for (const obj of objects) {
    offsets.push(byteCursor);
    body += obj;
    byteCursor += enc.encode(obj).length;
  }

  const xrefOffset = byteCursor;
  let xref = `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (let i = 1; i <= objects.length; i++) {
    xref += `${String(offsets[i]).padStart(10, '0')} 00000 n \n`;
  }
  const trailer = `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`;

  return enc.encode(body + xref + trailer);
}

/**
 * Generates an exact 1:1 true-scale PDF 1.4 vector document (in points, 72 pt/in) for large-format
 * vinyl/fabric banner or blueprint plotting. All AprilTag corners match `getTagBoardCorners()` in
 * board coordinates (+X right, +Y up from bottom-left origin).
 */
export function buildBoardTrueScalePdf(preset: BoardPreset): Uint8Array {
  const widthPt = preset.matWidthM * PT_PER_M;
  const heightPt = preset.matDepthM * PT_PER_M;
  const inchPt = PT_PER_IN;

  const ops: string[] = [];

  // Crisp pure white background across entire MediaBox.
  ops.push('1 1 1 rg');
  ops.push(`0 0 ${fmt(widthPt)} ${fmt(heightPt)} re f`);

  // Subtle 1-inch tabletop grid (thin slate) + heavier 6-inch major lines matching AprilTag spacing.
  const colsIn = preset.matWidthM / INCH_TO_M;
  const rowsIn = preset.matDepthM / INCH_TO_M;
  const isLetter = colsIn <= 14;

  for (let xi = 1; xi < colsIn - 1e-3; xi++) {
    const x = xi * inchPt;
    const major = xi % 6 === 0;
    ops.push(major ? '0.68 0.74 0.82 RG 0.65 w [6 4] 0 d' : '0.86 0.89 0.93 RG 0.35 w [] 0 d');
    ops.push(`${fmt(x)} ${fmt(0)} m ${fmt(x)} ${fmt(heightPt)} l S`);
  }
  for (let yi = 1; yi < rowsIn - 1e-3; yi++) {
    const y = yi * inchPt;
    const major = yi % 6 === 0;
    ops.push(major ? '0.68 0.74 0.82 RG 0.65 w [6 4] 0 d' : '0.86 0.89 0.93 RG 0.35 w [] 0 d');
    ops.push(`0 ${fmt(y)} m ${fmt(widthPt)} ${fmt(y)} l S`);
  }

  // Safe margin border (0.5" inset dashed frame on printer paper; outer trim frame on vinyl/poster banners).
  if (isLetter) {
    ops.push('[4 3] 0 d 0.7 w 0.45 0.52 0.62 RG');
    const inset = 0.5 * inchPt;
    ops.push(`${fmt(inset)} ${fmt(inset)} ${fmt(widthPt - 2 * inset)} ${fmt(heightPt - 2 * inset)} re S`);
  } else {
    ops.push('[] 0 d 1.0 w 0.12 0.16 0.24 RG');
    ops.push(`1.5 1.5 ${fmt(widthPt - 3)} ${fmt(heightPt - 3)} re S`);
  }
  if (preset.playOffsetXM > 0.001 || preset.playOffsetYM > 0.001) {
    ops.push('[10 5] 0 d 1.2 w 0.72 0.40 0.05 RG');
    ops.push(
      `${fmt(preset.playOffsetXM * PT_PER_M)} ${fmt(preset.playOffsetYM * PT_PER_M)} ${fmt(preset.playWidthM * PT_PER_M)} ${fmt(preset.playDepthM * PT_PER_M)} re S`,
    );
  }

  // Subtle Visual SLAM corner cross-ticks at interior grid intersections (outside tag quiet zones).
  ops.push('[] 0 d 0.75 w 0.45 0.52 0.62 RG');
  const tickStep = isLetter ? 1 : 6;
  const gxStart = isLetter ? 2 : 6;
  const gyStart = isLetter ? 2 : 6;
  for (let xi = gxStart; xi <= colsIn - gxStart + 1e-3; xi += tickStep) {
    for (let yi = gyStart; yi <= rowsIn - gyStart + 1e-3; yi += tickStep) {
      const xm = xi * INCH_TO_M;
      const ym = yi * INCH_TO_M;
      const insideTag = preset.tags.some((t) => {
        const halfClear = (t.blackSizeM * TAG36H11_TOTAL_CELLS) / TAG36H11_BLACK_CELLS * 0.5 + 0.006;
        return Math.abs(xm - t.xM) <= halfClear && Math.abs(ym - t.yM) <= halfClear;
      });
      if (insideTag) continue;
      const gx = xi * inchPt;
      const gy = yi * inchPt;
      const arm = isLetter ? 4.0 : 5.5;
      ops.push(`${fmt(gx - arm)} ${fmt(gy)} m ${fmt(gx + arm)} ${fmt(gy)} l S`);
      ops.push(`${fmt(gx)} ${fmt(gy - arm)} m ${fmt(gx)} ${fmt(gy + arm)} l S`);
    }
  }

  // Center objective circle (battlefield origin (0, 0) + alignment axis ticks).
  const cxPlayM = preset.playOffsetXM + preset.playWidthM * 0.5;
  const cyPlayM = preset.playOffsetYM + preset.playDepthM * 0.5;
  const cxPlay = cxPlayM * PT_PER_M;
  const cyPlay = cyPlayM * PT_PER_M;
  const hasCenterTag = preset.tags.some((t) => Math.hypot(t.xM - cxPlayM, t.yM - cyPlayM) < 0.08);
  const ringRIn = isLetter ? 1.5 : 3.0;
  ops.push('[6 4] 0 d 1.0 w 0.55 0.35 0.08 RG');
  drawPdfCircle(ops, cxPlay, cyPlay, ringRIn * inchPt);
  ops.push('[] 0 d 0.9 w 0.45 0.30 0.08 RG');
  const tickInner = (ringRIn + 0.05) * inchPt;
  const tickOuter = (ringRIn + 0.45) * inchPt;
  ops.push(`${fmt(cxPlay - tickOuter)} ${fmt(cyPlay)} m ${fmt(cxPlay - tickInner)} ${fmt(cyPlay)} l S`);
  ops.push(`${fmt(cxPlay + tickInner)} ${fmt(cyPlay)} m ${fmt(cxPlay + tickOuter)} ${fmt(cyPlay)} l S`);
  ops.push(`${fmt(cxPlay)} ${fmt(cyPlay - tickOuter)} m ${fmt(cxPlay)} ${fmt(cyPlay - tickInner)} l S`);
  ops.push(`${fmt(cxPlay)} ${fmt(cyPlay + tickInner)} m ${fmt(cxPlay)} ${fmt(cyPlay + tickOuter)} l S`);
  if (!hasCenterTag) {
    ops.push('[] 0 d 0.6 w 0.75 0.62 0.42 RG');
    drawPdfCircle(ops, cxPlay, cyPlay, (isLetter ? 0.35 : 0.75) * inchPt);
  }

  // Horizontal & Vertical True-Scale Verification Bars strictly inside safe margins & clear of all tags.
  ops.push('[] 0 d 1.4 w 0.05 0.08 0.14 RG 0.05 0.08 0.14 rg');
  const wLabel = Number(colsIn.toFixed(2));
  const hLabel = Number(rowsIn.toFixed(2));
  if (isLetter) {
    const hBarX = 3.5 * inchPt;
    const hBarY = 7.25 * inchPt;
    const hBarLen = 4.0 * inchPt;
    ops.push(`${fmt(hBarX)} ${fmt(hBarY)} m ${fmt(hBarX + hBarLen)} ${fmt(hBarY)} l S`);
    ops.push(`${fmt(hBarX)} ${fmt(hBarY - 5)} m ${fmt(hBarX)} ${fmt(hBarY + 5)} l S`);
    ops.push(`${fmt(hBarX + hBarLen)} ${fmt(hBarY - 5)} m ${fmt(hBarX + hBarLen)} ${fmt(hBarY + 5)} l S`);
    ops.push(`BT /F1 8 Tf ${fmt(hBarX + 12)} ${fmt(hBarY + 7)} Td (${pdfEsc('SCALE CHECK X: 4.00 IN (101.6 mm) - PRINT 100% ACTUAL SIZE')}) Tj ET`);

    const vBarX = 1.05 * inchPt;
    const vBarY = 2.25 * inchPt;
    const vBarLen = 4.0 * inchPt;
    ops.push(`${fmt(vBarX)} ${fmt(vBarY)} m ${fmt(vBarX)} ${fmt(vBarY + vBarLen)} l S`);
    ops.push(`${fmt(vBarX - 5)} ${fmt(vBarY)} m ${fmt(vBarX + 5)} ${fmt(vBarY)} l S`);
    ops.push(`${fmt(vBarX - 5)} ${fmt(vBarY + vBarLen)} m ${fmt(vBarX + 5)} ${fmt(vBarY + vBarLen)} l S`);
    ops.push(`BT /F1 7.5 Tf ${fmt(vBarX + 7)} ${fmt(vBarY + vBarLen * 0.5)} Td (${pdfEsc('SCALE CHECK Y: 4.00 IN')}) Tj ET`);

    ops.push(`0.15 0.22 0.34 rg BT /F1 8 Tf ${fmt(3.4 * inchPt)} ${fmt(0.75 * inchPt)} Td (${pdfEsc(`AR OF WAR - 11" x 8.5" US LETTER · 6" TAG GRID · NO SCALE`)}) Tj ET`);
  } else {
    const hBarX = 4.5 * inchPt;
    const hBarY = 1.05 * inchPt;
    const bar12 = 12.0 * inchPt;
    ops.push(`${fmt(hBarX)} ${fmt(hBarY)} m ${fmt(hBarX + bar12)} ${fmt(hBarY)} l S`);
    ops.push(`${fmt(hBarX)} ${fmt(hBarY - 6)} m ${fmt(hBarX)} ${fmt(hBarY + 6)} l S`);
    ops.push(`${fmt(hBarX + bar12)} ${fmt(hBarY - 6)} m ${fmt(hBarX + bar12)} ${fmt(hBarY + 6)} l S`);
    ops.push(`BT /F1 9 Tf ${fmt(hBarX + 4)} ${fmt(hBarY + 8)} Td (${pdfEsc('SCALE CHECK X: EXACTLY 12.00 IN (304.8 mm) - PRINT 100% ACTUAL SIZE')}) Tj ET`);

    const vBarX = 1.05 * inchPt;
    const vBarY = 6.0 * inchPt;
    const vBar12 = 12.0 * inchPt;
    ops.push(`${fmt(vBarX)} ${fmt(vBarY)} m ${fmt(vBarX)} ${fmt(vBarY + vBar12)} l S`);
    ops.push(`${fmt(vBarX - 6)} ${fmt(vBarY)} m ${fmt(vBarX + 6)} ${fmt(vBarY)} l S`);
    ops.push(`${fmt(vBarX - 6)} ${fmt(vBarY + vBar12)} m ${fmt(vBarX + 6)} ${fmt(vBarY + vBar12)} l S`);
    ops.push(`BT /F1 8 Tf ${fmt(vBarX + 8)} ${fmt(vBarY + vBar12 * 0.5)} Td (${pdfEsc('SCALE CHECK Y: 12.00 IN (304.8 mm)')}) Tj ET`);

    const metaX = 18.0 * inchPt;
    ops.push(`0.15 0.22 0.34 rg BT /F1 9 Tf ${fmt(metaX)} ${fmt(hBarY)} Td (${pdfEsc(`AR OF WAR - ${preset.name.toUpperCase()} (${wLabel}" x ${hLabel}") · MATTE / NO SCALE`)}) Tj ET`);
  }

  // Render every AprilTag with protected solid white quiet zone and exact orientation (+Y = TOP).
  const safeTopLimitPt = isLetter ? heightPt - 0.56 * inchPt : heightPt - 18;
  for (const tag of preset.tags) {
    const cx = tag.xM * PT_PER_M;
    const cy = tag.yM * PT_PER_M;
    const { totalPt } = appendAprilTagPdfOps(ops, cx, cy, tag.blackSizeM, tag.id);

    // Crisp coordinate label strictly outside the 10x10 quiet zone and safe from paper margin.
    const labelY = cy + totalPt * 0.5 + 14 > safeTopLimitPt
      ? cy - totalPt * 0.5 - 11
      : cy + totalPt * 0.5 + 4;
    const xIn = (tag.xM / INCH_TO_M).toFixed(2).replace(/\.00$/, '');
    const yIn = (tag.yM / INCH_TO_M).toFixed(2).replace(/\.00$/, '');
    ops.push('0.1 0.14 0.22 rg');
    ops.push(
      `BT /F1 8 Tf ${fmt(cx - totalPt * 0.5)} ${fmt(labelY)} Td (${pdfEsc(`TAG #${tag.id} (${Math.round(tag.blackSizeM * 1000)}mm) · (${xIn}", ${yIn}")`)}) Tj ET`,
    );
  }

  return serializeSinglePagePdf(widthPt, heightPt, ops);
}

/**
 * Generates an exact 1:1 true-scale PDF 1.4 vector sheet (in points, 72 pt/in) for any 360-degree
 * Scan Coaster (`'full-sheet'`, `'terrain'`, or `'mini'`), with exact US Letter / A4 scaling.
 */
export function buildScanCoasterTrueScalePdf(kind: ScanCoasterVariant = 'full-sheet'): Uint8Array {
  const tags = getScanCoasterTags(kind);
  const isFullSheet = kind === 'full-sheet';
  const isMini = kind === 'mini';

  const widthPt = isFullSheet ? 11 * PT_PER_IN : (isMini ? 215.9 : 279.4) * PT_PER_MM;
  const heightPt = isFullSheet ? 8.5 * PT_PER_IN : (isMini ? 279.4 : 215.9) * PT_PER_MM;
  const cx = widthPt * 0.5;
  const cy = isFullSheet ? heightPt * 0.5 : heightPt * 0.5 + (isMini ? 8 : 5) * PT_PER_MM;

  const ops: string[] = [];
  // Crisp pure white background across entire MediaBox.
  ops.push('1 1 1 rg');
  ops.push(`0 0 ${fmt(widthPt)} ${fmt(heightPt)} re f`);

  if (isFullSheet) {
    // Printer-safe 0.5" (12.7 mm) dashed boundary so corner tags never clip.
    const inset = 0.5 * PT_PER_IN;
    ops.push('[5 3.5] 0 d 0.9 w 0.58 0.64 0.72 RG');
    ops.push(`${fmt(inset)} ${fmt(inset)} ${fmt(widthPt - 2 * inset)} ${fmt(heightPt - 2 * inset)} re S`);

    // Exact 1:1 circular (20-180 mm) & elliptical (40x25-170x105 mm) base outlines + FRONT (+X) orientation arrow.
    appendCoasterBaseGuidesPdf(ops, cx, cy, 95, 'full-sheet');

    // Clear corner-corridor legends strictly outside the 190 mm scan ring.
    drawPdfCenteredLabel(ops, 204 * PT_PER_MM, heightPt - 16.0 * PT_PER_MM, 'CENTER SCAN POINT - 190 mm MAX', 6.2, '0.57 0.25 0.05');
    drawPdfCenteredLabel(ops, 204 * PT_PER_MM, heightPt - 19.6 * PT_PER_MM, 'OVALS: LENGTH ALONG X (0 DEG)', 5.6, '0.23 0.43 0.59');
    drawPdfCenteredLabel(ops, 79 * PT_PER_MM, 20.4 * PT_PER_MM, 'SOLID: ROUND BASE DIA (mm)', 6.0, '0.28 0.33 0.41');
    drawPdfCenteredLabel(ops, 79 * PT_PER_MM, 16.6 * PT_PER_MM, 'DASHED: OVAL BASE LxW (mm)', 6.0, '0.23 0.43 0.59');
    drawPdfCenteredLabel(ops, 200 * PT_PER_MM, 20.4 * PT_PER_MM, 'FACE MODEL RIGHT (+X)', 6.0, '0.57 0.25 0.05');
    drawPdfCenteredLabel(ops, 200 * PT_PER_MM, 16.6 * PT_PER_MM, 'TAGS #36-#39 (222 x 158 mm)', 5.8, '0.01 0.41 0.63');

    // 100 mm vertical scale verification bar along left corridor (clear of corner tags & center circle).
    const vX = 20 * PT_PER_MM;
    const vY0 = cy - 50 * PT_PER_MM;
    const vY1 = cy + 50 * PT_PER_MM;
    ops.push('[] 0 d 1.4 w 0.07 0.07 0.07 RG 0.07 0.07 0.07 rg');
    ops.push(`${fmt(vX)} ${fmt(vY0)} m ${fmt(vX)} ${fmt(vY1)} l S`);
    ops.push(`${fmt(vX - 5)} ${fmt(vY0)} m ${fmt(vX + 5)} ${fmt(vY0)} l S`);
    ops.push(`${fmt(vX - 5)} ${fmt(vY1)} m ${fmt(vX + 5)} ${fmt(vY1)} l S`);
    ops.push(`BT /F1 7.5 Tf 0 1 -1 0 ${fmt(vX + 12)} ${fmt(cy - 92)} Tm (${pdfEsc('VERIFY SCALE: EXACTLY 100 mm (3.94 in)')}) Tj ET`);

    // 50 mm horizontal scale verification bar in top-left clear gap (between #39 and outer scan ring).
    const hY = heightPt - 16.5 * PT_PER_MM;
    const hX0 = 52 * PT_PER_MM;
    const hX1 = 102 * PT_PER_MM;
    ops.push(`${fmt(hX0)} ${fmt(hY)} m ${fmt(hX1)} ${fmt(hY)} l S`);
    ops.push(`${fmt(hX0)} ${fmt(hY - 4)} m ${fmt(hX0)} ${fmt(hY + 4)} l S`);
    ops.push(`${fmt(hX1)} ${fmt(hY - 4)} m ${fmt(hX1)} ${fmt(hY + 4)} l S`);
    ops.push(`BT /F1 7 Tf ${fmt((hX0 + hX1) * 0.5 - 24)} ${fmt(hY - 10)} Td (${pdfEsc('50 mm CHECK')}) Tj ET`);

    // Right corridor sheet spec note.
    ops.push(`0.22 0.29 0.39 rg BT /F1 7 Tf 0 1 -1 0 ${fmt(widthPt - 20 * PT_PER_MM)} ${fmt(cy - 102)} Tm (${pdfEsc('FULL-SHEET 360 COASTER - 11" x 8.5" - PRINT 100% ACTUAL SIZE')}) Tj ET`);
  } else {
    const ringRadiusMm = isMini ? 39 : 66;
    const boxW = (isMini ? 175 : 228) * PT_PER_MM;
    const boxH = (isMini ? 192 : 182) * PT_PER_MM;
    ops.push('[] 0 d 0.9 w 0.79 0.84 0.89 RG');
    ops.push(`${fmt(cx - boxW * 0.5)} ${fmt(cy - boxH * 0.5)} ${fmt(boxW)} ${fmt(boxH)} re S`);

    appendCoasterBaseGuidesPdf(ops, cx, cy, ringRadiusMm, kind);

    if (isMini) {
      const boxTop = cy + boxH * 0.5;
      const boxLeft = cx - boxW * 0.5;
      const boxRight = cx + boxW * 0.5;
      drawPdfCenteredLabel(ops, boxLeft + 34 * PT_PER_MM, boxTop - 13.5 * PT_PER_MM, 'MINI 360 COASTER', 6.5, '0.57 0.25 0.05');
      drawPdfCenteredLabel(ops, boxLeft + 34 * PT_PER_MM, boxTop - 17.5 * PT_PER_MM, 'TAGS #30-#33 (120 mm)', 5.6, '0.01 0.41 0.63');
      drawPdfCenteredLabel(ops, boxRight - 34 * PT_PER_MM, boxTop - 13.5 * PT_PER_MM, 'FACE UNIT RIGHT (+X)', 6.5, '0.57 0.25 0.05');
      drawPdfCenteredLabel(ops, boxRight - 34 * PT_PER_MM, boxTop - 17.5 * PT_PER_MM, 'OVALS: L ALONG X (0 DEG)', 5.6, '0.23 0.43 0.59');
      drawPdfCenteredLabel(ops, boxLeft + 34 * PT_PER_MM, cy - 58 * PT_PER_MM, 'SOLID: ROUND DIA (mm)', 5.6, '0.28 0.33 0.41');
      drawPdfCenteredLabel(ops, boxRight - 34 * PT_PER_MM, cy - 58 * PT_PER_MM, 'DASHED: OVAL LxW (mm)', 5.6, '0.23 0.43 0.59');
    } else {
      const boxTop = cy + boxH * 0.5;
      drawPdfCenteredLabel(ops, cx, boxTop - 9.5 * PT_PER_MM, 'PLACE PIECE ON CENTER - FACE RIGHT (+X) - OVALS: L ALONG X (0 DEG)', 6.5, '0.57 0.25 0.05');
      drawPdfCenteredLabel(ops, cx, boxTop - 13.5 * PT_PER_MM, 'SOLID: ROUND DIA (mm) - DASHED: OVAL LxW (mm) - TAGS #30-#33 (180x128 mm)', 5.8, '0.28 0.33 0.41');
    }

    const barY = cy - boxH * 0.5 + 6 * PT_PER_MM;
    const barHalf = 50 * PT_PER_MM;
    ops.push('[] 0 d 1.4 w 0.07 0.07 0.07 RG 0.07 0.07 0.07 rg');
    ops.push(`${fmt(cx - barHalf)} ${fmt(barY)} m ${fmt(cx + barHalf)} ${fmt(barY)} l S`);
    ops.push(`${fmt(cx - barHalf)} ${fmt(barY - 4)} m ${fmt(cx - barHalf)} ${fmt(barY + 4)} l S`);
    ops.push(`${fmt(cx + barHalf)} ${fmt(barY - 4)} m ${fmt(cx + barHalf)} ${fmt(barY + 4)} l S`);
    ops.push(`BT /F1 7.5 Tf ${fmt(cx - 72)} ${fmt(barY + 7)} Td (${pdfEsc('VERIFY SCALE: EXACTLY 100 mm (3.94 in)')}) Tj ET`);
  }

  for (const tag of tags) {
    const tx = cx + tag.xM * PT_PER_M;
    const ty = cy + tag.yM * PT_PER_M;
    const { totalPt } = appendAprilTagPdfOps(ops, tx, ty, tag.blackSizeM, tag.id);

    // Keep orientation arrow & ID label clear of paper edges (full-sheet top tags) and clear of the
    // center base guide ring (mini coaster South tag #30).
    const placeBelow = (isFullSheet && tag.yM > 0) || (isMini && tag.yM < 0);
    const triApexY = placeBelow ? ty - totalPt * 0.5 - 1.0 * PT_PER_MM : ty + totalPt * 0.5 + 3.4 * PT_PER_MM;
    const triBaseY = placeBelow ? ty - totalPt * 0.5 - 3.4 * PT_PER_MM : ty + totalPt * 0.5 + 1.0 * PT_PER_MM;
    ops.push('0.71 0.33 0.04 rg');
    ops.push(
      `${fmt(tx)} ${fmt(triApexY)} m ${fmt(tx - 1.6 * PT_PER_MM)} ${fmt(triBaseY)} l ${fmt(tx + 1.6 * PT_PER_MM)} ${fmt(triBaseY)} l f`,
    );
    const labelY = placeBelow ? ty - totalPt * 0.5 - 6.4 * PT_PER_MM : ty + totalPt * 0.5 + 4.4 * PT_PER_MM;
    ops.push('0.06 0.09 0.16 rg');
    ops.push(
      `BT /F1 7.5 Tf ${fmt(tx - 24)} ${fmt(labelY)} Td (${pdfEsc(`TOP #${tag.id} (${Math.round(tag.blackSizeM * 1000)}mm)`)}) Tj ET`,
    );
  }

  return serializeSinglePagePdf(widthPt, heightPt, ops);
}
