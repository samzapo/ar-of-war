import { BoardPreset, INCH_TO_M } from '../types/game';
import { getTag36h11Bits, TAG36H11_BLACK_CELLS, TAG36H11_TOTAL_CELLS } from './apriltag36h11';

const PT_PER_IN = 72;
const PT_PER_M = PT_PER_IN / INCH_TO_M;

function fmt(n: number): string {
  return n.toFixed(3);
}

function pdfEsc(s: string): string {
  return s.replaceAll('\\', '\\\\').replaceAll('(', '\\(').replaceAll(')', '\\)');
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

  // Subtle 1-inch tabletop grid (thin slate) + heavier 6-inch major lines for measurement clarity.
  const colsIn = Math.round(preset.matWidthM / INCH_TO_M);
  const rowsIn = Math.round(preset.matDepthM / INCH_TO_M);
  for (let xi = 1; xi < colsIn; xi++) {
    const x = xi * inchPt;
    const major = xi % 6 === 0;
    ops.push(major ? '0.68 0.74 0.82 RG 0.65 w [6 4] 0 d' : '0.86 0.89 0.93 RG 0.35 w [] 0 d');
    ops.push(`${fmt(x)} ${fmt(0)} m ${fmt(x)} ${fmt(heightPt)} l S`);
  }
  for (let yi = 1; yi < rowsIn; yi++) {
    const y = yi * inchPt;
    const major = yi % 6 === 0;
    ops.push(major ? '0.68 0.74 0.82 RG 0.65 w [6 4] 0 d' : '0.86 0.89 0.93 RG 0.35 w [] 0 d');
    ops.push(`0 ${fmt(y)} m ${fmt(widthPt)} ${fmt(y)} l S`);
  }

  // Playable area boundary + outer trim/crop hairline.
  ops.push('[] 0 d 1.0 w 0.12 0.16 0.24 RG');
  ops.push(`1.5 1.5 ${fmt(widthPt - 3)} ${fmt(heightPt - 3)} re S`);
  if (preset.playOffsetXM > 0.001 || preset.playOffsetYM > 0.001) {
    ops.push('[10 5] 0 d 1.2 w 0.72 0.40 0.05 RG');
    ops.push(
      `${fmt(preset.playOffsetXM * PT_PER_M)} ${fmt(preset.playOffsetYM * PT_PER_M)} ${fmt(preset.playWidthM * PT_PER_M)} ${fmt(preset.playDepthM * PT_PER_M)} re S`,
    );
  }

  // Subtle Visual SLAM corner cross-ticks at 6-inch intersections inside the central play zone
  // (minimal ink, gives visual SLAM rich corner keypoints far from perimeter AprilTags).
  ops.push('[] 0 d 0.75 w 0.45 0.52 0.62 RG');
  for (let xi = 6; xi <= colsIn - 6; xi += 6) {
    for (let yi = 6; yi <= rowsIn - 6; yi += 6) {
      const gx = xi * inchPt;
      const gy = yi * inchPt;
      const arm = 5.5;
      ops.push(`${fmt(gx - arm)} ${fmt(gy)} m ${fmt(gx + arm)} ${fmt(gy)} l S`);
      ops.push(`${fmt(gx)} ${fmt(gy - arm)} m ${fmt(gx)} ${fmt(gy + arm)} l S`);
    }
  }

  // Center objective circle (3" radius + 6" outer ring) at center of playable area.
  const cxPlayM = preset.playOffsetXM + preset.playWidthM * 0.5;
  const cyPlayM = preset.playOffsetYM + preset.playDepthM * 0.5;
  const cxPlay = cxPlayM * PT_PER_M;
  const cyPlay = cyPlayM * PT_PER_M;
  const hasCenterTag = preset.tags.some((t) => Math.hypot(t.xM - cxPlayM, t.yM - cyPlayM) < 0.08);
  const drawCircle = (cx: number, cy: number, r: number) => {
    const k = 0.55228475 * r;
    ops.push(`${fmt(cx + r)} ${fmt(cy)} m`);
    ops.push(`${fmt(cx + r)} ${fmt(cy + k)} ${fmt(cx + k)} ${fmt(cy + r)} ${fmt(cx)} ${fmt(cy + r)} c`);
    ops.push(`${fmt(cx - k)} ${fmt(cy + r)} ${fmt(cx - r)} ${fmt(cy + k)} ${fmt(cx - r)} ${fmt(cy)} c`);
    ops.push(`${fmt(cx - r)} ${fmt(cy - k)} ${fmt(cx - k)} ${fmt(cy - r)} ${fmt(cx)} ${fmt(cy - r)} c`);
    ops.push(`${fmt(cx + k)} ${fmt(cy - r)} ${fmt(cx + r)} ${fmt(cy - k)} ${fmt(cx + r)} ${fmt(cy)} c S`);
  };
  ops.push('[6 4] 0 d 1.0 w 0.55 0.35 0.08 RG');
  drawCircle(cxPlay, cyPlay, 3 * inchPt);
  if (!hasCenterTag) {
    ops.push('[] 0 d 0.6 w 0.75 0.62 0.42 RG');
    drawCircle(cxPlay, cyPlay, 0.75 * inchPt);
  }

  // Horizontal & Vertical True-Scale Verification Bars (12.00" = 304.8 mm) placed cleanly inside open margins.
  ops.push('[] 0 d 1.4 w 0.05 0.08 0.14 RG 0.05 0.08 0.14 rg');
  const hBarX = Math.min(6.0, Math.max(4.5, colsIn * 0.15)) * inchPt;
  const hBarY = Math.min(5.25, Math.max(4.0, rowsIn * 0.18)) * inchPt;
  const bar12 = Math.min(12, Math.max(4, colsIn - 12)) * inchPt;
  ops.push(`${fmt(hBarX)} ${fmt(hBarY)} m ${fmt(hBarX + bar12)} ${fmt(hBarY)} l S`);
  ops.push(`${fmt(hBarX)} ${fmt(hBarY - 6)} m ${fmt(hBarX)} ${fmt(hBarY + 6)} l S`);
  ops.push(`${fmt(hBarX + bar12)} ${fmt(hBarY - 6)} m ${fmt(hBarX + bar12)} ${fmt(hBarY + 6)} l S`);
  ops.push(`BT /F1 9 Tf ${fmt(hBarX + 4)} ${fmt(hBarY + 8)} Td (${pdfEsc('SCALE CHECK X: EXACTLY 12.00 IN (304.8 mm) - PRINT 100% ACTUAL SIZE')}) Tj ET`);

  const vBarX = Math.min(5.25, Math.max(4.0, colsIn * 0.12)) * inchPt;
  const vBarY = Math.max(5.5, Math.min(16.0, rowsIn * 0.5 - 6)) * inchPt;
  const vBar12 = Math.min(12, Math.max(4, rowsIn - 12)) * inchPt;
  ops.push(`${fmt(vBarX)} ${fmt(vBarY)} m ${fmt(vBarX)} ${fmt(vBarY + vBar12)} l S`);
  ops.push(`${fmt(vBarX - 6)} ${fmt(vBarY)} m ${fmt(vBarX + 6)} ${fmt(vBarY)} l S`);
  ops.push(`${fmt(vBarX - 6)} ${fmt(vBarY + vBar12)} m ${fmt(vBarX + 6)} ${fmt(vBarY + vBar12)} l S`);
  ops.push(`BT /F1 8 Tf ${fmt(vBarX + 8)} ${fmt(vBarY + vBar12 * 0.5)} Td (${pdfEsc('SCALE CHECK Y: 12.00 IN (304.8 mm)')}) Tj ET`);

  // Header metadata centered near bottom clear margin.
  const metaX = Math.max(hBarX + bar12 + 18, colsIn * 0.52 * inchPt);
  ops.push(`0.15 0.22 0.34 rg BT /F1 9 Tf ${fmt(metaX)} ${fmt(hBarY)} Td (${pdfEsc(`AR OF WAR - ${preset.name.toUpperCase()} (${colsIn}" x ${rowsIn}") · MATTE / NO SCALE`)}) Tj ET`);

  // Render every AprilTag with protected solid white quiet zone and exact orientation (+Y = TOP).
  for (const tag of preset.tags) {
    const cx = tag.xM * PT_PER_M;
    const cy = tag.yM * PT_PER_M;
    const blackPt = tag.blackSizeM * PT_PER_M;
    const cellPt = blackPt / TAG36H11_BLACK_CELLS;
    const totalPt = cellPt * TAG36H11_TOTAL_CELLS;

    // 1. Solid white 10x10 cell quiet-zone shield (clears underlying grid lines completely).
    ops.push('1 1 1 rg');
    ops.push(`${fmt(cx - totalPt * 0.5)} ${fmt(cy - totalPt * 0.5)} ${fmt(totalPt)} ${fmt(totalPt)} re f`);

    // 2. Solid black 8x8 border square.
    ops.push('0 0 0 rg');
    ops.push(`${fmt(cx - blackPt * 0.5)} ${fmt(cy - blackPt * 0.5)} ${fmt(blackPt)} ${fmt(blackPt)} re f`);

    // 3. White interior data bits (`r = 0` at top = +Y -> `by = cy + (2 - r) * cellPt`).
    const bits = getTag36h11Bits(tag.id);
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

    // 4. Crisp TOP arrow & coordinate label strictly outside the 10x10 quiet zone.
    const labelY = tag.yM * PT_PER_M + totalPt * 0.5 > heightPt - 18
      ? cy - totalPt * 0.5 - 11
      : cy + totalPt * 0.5 + 4;
    const xIn = (tag.xM / INCH_TO_M).toFixed(2).replace(/\.00$/, '');
    const yIn = (tag.yM / INCH_TO_M).toFixed(2).replace(/\.00$/, '');
    ops.push('0.1 0.14 0.22 rg');
    ops.push(
      `BT /F1 8 Tf ${fmt(cx - totalPt * 0.5)} ${fmt(labelY)} Td (${pdfEsc(`TAG #${tag.id} (${Math.round(tag.blackSizeM * 1000)}mm) · (${xIn}", ${yIn}")`)}) Tj ET`,
    );
  }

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
