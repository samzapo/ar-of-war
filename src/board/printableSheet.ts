import { BoardPreset, INCH_TO_M } from '../types/game';
import { getScanCoasterTags, ScanCoasterVariant } from '../scan/orbitScanner';
import { generateTag36h11Svg, getTag36h11Bits, TAG36H11_BLACK_CELLS, TAG36H11_TOTAL_CELLS } from './apriltag36h11';
import { computeTagDimensionSegments } from './boardConfig';

function appendAprilTagSvg(
  elements: string[],
  cxMm: number,
  cyMm: number,
  blackMm: number,
  tagId: number,
): { x0: number; y0: number; totalMm: number } {
  const cellMm = blackMm / TAG36H11_BLACK_CELLS;
  const totalMm = cellMm * TAG36H11_TOTAL_CELLS;
  const x0 = cxMm - totalMm / 2;
  const y0 = cyMm - totalMm / 2;

  elements.push(`<rect x="${x0.toFixed(3)}" y="${y0.toFixed(3)}" width="${totalMm.toFixed(3)}" height="${totalMm.toFixed(3)}" fill="#ffffff"/>`);
  elements.push(`<rect x="${(x0 + cellMm).toFixed(3)}" y="${(y0 + cellMm).toFixed(3)}" width="${blackMm.toFixed(3)}" height="${blackMm.toFixed(3)}" fill="#000000"/>`);

  const bits = getTag36h11Bits(tagId);
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) {
      if (bits[r * 6 + c] === 1) {
        elements.push(
          `<rect x="${(x0 + (c + 2) * cellMm).toFixed(3)}" y="${(y0 + (r + 2) * cellMm).toFixed(3)}" width="${cellMm.toFixed(3)}" height="${cellMm.toFixed(3)}" fill="#ffffff"/>`,
        );
      }
    }
  }
  return { x0, y0, totalMm };
}

/**
 * Opens a clean print-ready window containing exact-scale (mm) fiducial markers and clear
 * center-to-center millimeter spacing dimensions for the chosen board preset.
 * All printable pages use white ink-saver backgrounds so only the fiducials and thin guides use ink.
 */
export function buildPrintableHtml(preset: BoardPreset): string {
  if (preset.id === 'letter-8.5x11') {
    return buildDeskTestSheetHtml(preset);
  }
  return buildCuttingMatTilesHtml(preset);
}

function buildDeskTestSheetHtml(preset: BoardPreset): string {
  const widthMm = preset.matWidthM * 1000;
  const heightMm = preset.matDepthM * 1000;
  const inchMm = INCH_TO_M * 1000;
  const dims = computeTagDimensionSegments(preset);

  const elements: string[] = [];
  // White ink-saver sheet with printer-safe 0.5" (12.7 mm) inner border so edges never clip.
  elements.push(`<rect x="12.7" y="12.7" width="${(widthMm - 25.4).toFixed(2)}" height="${(heightMm - 25.4).toFixed(2)}" fill="none" stroke="#94a3b8" stroke-width="0.35" stroke-dasharray="2 1.5"/>`);

  // Thin 1-inch Warhammer grid lines (light slate ink).
  for (let x = inchMm; x <= widthMm - 0.1; x += inchMm) {
    elements.push(`<line x1="${x.toFixed(2)}" y1="0" x2="${x.toFixed(2)}" y2="${heightMm.toFixed(2)}" stroke="#cbd5e1" stroke-width="0.25"/>`);
  }
  for (let y = inchMm; y <= heightMm - 0.1; y += inchMm) {
    const svgY = heightMm - y;
    elements.push(`<line x1="0" y1="${svgY.toFixed(2)}" x2="${widthMm.toFixed(2)}" y2="${svgY.toFixed(2)}" stroke="#cbd5e1" stroke-width="0.25"/>`);
  }

  // Center objective crosshair at shared battlefield origin (5.5", 4.25").
  elements.push(`<circle cx="${(widthMm / 2).toFixed(2)}" cy="${(heightMm / 2).toFixed(2)}" r="20" fill="none" stroke="#b45309" stroke-width="0.45" stroke-dasharray="2.5 1.8"/>`);
  elements.push(`<line x1="${(widthMm / 2 - 6).toFixed(2)}" y1="${(heightMm / 2).toFixed(2)}" x2="${(widthMm / 2 + 6).toFixed(2)}" y2="${(heightMm / 2).toFixed(2)}" stroke="#b45309" stroke-width="0.45"/>`);
  elements.push(`<line x1="${(widthMm / 2).toFixed(2)}" y1="${(heightMm / 2 - 6).toFixed(2)}" x2="${(widthMm / 2).toFixed(2)}" y2="${(heightMm / 2 + 6).toFixed(2)}" stroke="#b45309" stroke-width="0.45"/>`);

  // Dimension lines in mm between adjacent 6" grid tags.
  for (const seg of dims) {
    const x1 = seg.x1M * 1000;
    const y1 = heightMm - seg.y1M * 1000;
    const x2 = seg.x2M * 1000;
    const y2 = heightMm - seg.y2M * 1000;
    const mx = (x1 + x2) * 0.5;
    const my = (y1 + y2) * 0.5;
    elements.push(`<line x1="${x1.toFixed(2)}" y1="${y1.toFixed(2)}" x2="${x2.toFixed(2)}" y2="${y2.toFixed(2)}" stroke="#0284c7" stroke-width="0.4" stroke-dasharray="2 1.2"/>`);
    elements.push(`<rect x="${(mx - 12).toFixed(2)}" y="${(my - 2.6).toFixed(2)}" width="24" height="5.2" rx="1.2" fill="#ffffff" stroke="#0284c7" stroke-width="0.35"/>`);
    elements.push(`<text x="${mx.toFixed(2)}" y="${(my + 1.1).toFixed(2)}" text-anchor="middle" font-family="monospace" font-weight="700" font-size="2.8" fill="#0369a1">${seg.label}</text>`);
  }

  // Embed exact-scale tag36h11 markers at their board coordinates (SVG Y is inverted from board +Y).
  for (const tag of preset.tags) {
    const cxMm = tag.xM * 1000;
    const cyMm = heightMm - tag.yM * 1000;
    const blackMm = tag.blackSizeM * 1000;
    const { y0, totalMm } = appendAprilTagSvg(elements, cxMm, cyMm, blackMm, tag.id);

    // TOP orientation triangle & label kept >= 14 mm inside every paper edge so nothing ever clips.
    const placeLabelBelow = y0 < 19;
    if (placeLabelBelow) {
      const ly = y0 + totalMm;
      elements.push(`<polygon points="${cxMm.toFixed(2)},${(ly + 1.0).toFixed(2)} ${(cxMm - 1.8).toFixed(2)},${(ly + 3.6).toFixed(2)} ${(cxMm + 1.8).toFixed(2)},${(ly + 3.6).toFixed(2)}" fill="#b45309"/>`);
      elements.push(
        `<text x="${cxMm.toFixed(2)}" y="${(ly + 6.4).toFixed(2)}" text-anchor="middle" font-family="monospace" font-weight="700" font-size="2.7" fill="#0f172a">TOP #${tag.id} (${blackMm.toFixed(0)} mm)</text>`,
      );
    } else {
      elements.push(`<polygon points="${cxMm.toFixed(2)},${(y0 - 3.6).toFixed(2)} ${(cxMm - 1.8).toFixed(2)},${(y0 - 1.0).toFixed(2)} ${(cxMm + 1.8).toFixed(2)},${(y0 - 1.0).toFixed(2)}" fill="#b45309"/>`);
      elements.push(
        `<text x="${cxMm.toFixed(2)}" y="${(y0 - 4.4).toFixed(2)}" text-anchor="middle" font-family="monospace" font-weight="700" font-size="2.7" fill="#0f172a">TOP #${tag.id} (${blackMm.toFixed(0)} mm)</text>`,
      );
    }
  }

  // Thin 100 mm calibration ruler bar centered horizontally inside the open upper margin (>= 20 mm from top edge).
  const barX = (widthMm - 100) / 2;
  const barY = 23;
  elements.push(`<line x1="${barX.toFixed(2)}" y1="${barY.toFixed(2)}" x2="${(barX + 100).toFixed(2)}" y2="${barY.toFixed(2)}" stroke="#111111" stroke-width="0.6"/>`);
  elements.push(`<line x1="${barX.toFixed(2)}" y1="${(barY - 2).toFixed(2)}" x2="${barX.toFixed(2)}" y2="${(barY + 2).toFixed(2)}" stroke="#111111" stroke-width="0.6"/>`);
  elements.push(`<line x1="${(barX + 100).toFixed(2)}" y1="${(barY - 2).toFixed(2)}" x2="${(barX + 100).toFixed(2)}" y2="${(barY + 2).toFixed(2)}" stroke="#111111" stroke-width="0.6"/>`);
  elements.push(
    `<text x="${(barX + 50).toFixed(2)}" y="${(barY - 2.6).toFixed(2)}" text-anchor="middle" font-family="monospace" font-weight="700" font-size="2.9" fill="#111111">VERIFY PRINT SCALE: EXACTLY 100 mm (3.94 in)</text>`,
  );

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>AR of War — ${preset.name} (100% Scale · US Letter)</title>
<style>
  @page { size: letter landscape; margin: 0; }
  body { margin: 0; font-family: system-ui, sans-serif; background: #fff; color: #111; }
  .header { display: flex; justify-content: space-between; align-items: center; padding: 6px 12px; font-size: 11px; border-bottom: 1px solid #e2e8f0; }
  .btn { padding: 6px 12px; font-weight: 600; cursor: pointer; }
  svg.sheet { display: block; width: ${widthMm.toFixed(2)}mm; height: ${heightMm.toFixed(2)}mm; }
  @media print { .no-print { display: none; } }
</style>
</head>
<body>
  <div class="header no-print">
    <div><strong>AR of War — ${preset.name}</strong> · 100% Scale US Letter Landscape (tags >= 0.56" inside all edges). Print at <strong>100% / Actual Size</strong> (disable "Fit to Page").</div>
    <button class="btn" onclick="window.print()">Print 100% Scale</button>
  </div>
  <svg class="sheet" xmlns="http://www.w3.org/2000/svg" width="${widthMm.toFixed(2)}mm" height="${heightMm.toFixed(2)}mm" viewBox="0 0 ${widthMm.toFixed(2)} ${heightMm.toFixed(2)}">
    ${elements.join('\n    ')}
  </svg>
</body>
</html>`;
}

function buildCuttingMatTilesHtml(preset: BoardPreset): string {
  const dims = computeTagDimensionSegments(preset);
  const tiles = preset.tags
    .map((tag) => {
      const xMm = (tag.xM * 1000).toFixed(1);
      const yMm = (tag.yM * 1000).toFixed(1);
      const xIn = (tag.xM / INCH_TO_M).toFixed(1);
      const yIn = (tag.yM / INCH_TO_M).toFixed(1);
      const blackMm = tag.blackSizeM * 1000;
      const svg = generateTag36h11Svg(
        tag.id,
        blackMm,
        true,
        `(${xMm}mm, ${yMm}mm) · (${xIn}", ${yIn}")`,
      );
      return `<div class="tile">${svg}</div>`;
    })
    .join('\n');

  // Ink-saver white-background placement schematic showing exact center-to-center mm spacing!
  const mapW = 175;
  const mapH = (mapW * preset.matDepthM) / preset.matWidthM;
  const sx = mapW / preset.matWidthM;
  const sy = mapH / preset.matDepthM;
  const schematic: string[] = [
    `<rect x="0" y="0" width="${mapW}" height="${mapH.toFixed(1)}" fill="#ffffff" stroke="#1e293b" stroke-width="0.5"/>`,
    `<rect x="${(preset.playOffsetXM * sx).toFixed(1)}" y="${(mapH - (preset.playOffsetYM + preset.playDepthM) * sy).toFixed(1)}" width="${(preset.playWidthM * sx).toFixed(1)}" height="${(preset.playDepthM * sy).toFixed(1)}" fill="none" stroke="#b45309" stroke-width="0.6" stroke-dasharray="2 1"/>`,
  ];

  for (const seg of dims) {
    const x1 = seg.x1M * sx;
    const y1 = mapH - seg.y1M * sy;
    const x2 = seg.x2M * sx;
    const y2 = mapH - seg.y2M * sy;
    const mx = (x1 + x2) * 0.5;
    const my = (y1 + y2) * 0.5;
    schematic.push(`<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#0284c7" stroke-width="0.45"/>`);
    schematic.push(`<text x="${mx.toFixed(1)}" y="${(my - 1).toFixed(1)}" text-anchor="middle" font-family="monospace" font-size="3.1" font-weight="700" fill="#0369a1">${seg.label}</text>`);
  }

  for (const tag of preset.tags) {
    const cx = tag.xM * sx;
    const cy = mapH - tag.yM * sy;
    schematic.push(`<rect x="${(cx - 4.5).toFixed(1)}" y="${(cy - 4.5).toFixed(1)}" width="9" height="9" rx="1" fill="#ffffff" stroke="#b45309" stroke-width="0.6"/>`);
    schematic.push(`<polygon points="${cx.toFixed(1)},${(cy - 4.1).toFixed(1)} ${(cx - 1.6).toFixed(1)},${(cy - 2.1).toFixed(1)} ${(cx + 1.6).toFixed(1)},${(cy - 2.1).toFixed(1)}" fill="#b45309"/>`);
    schematic.push(`<text x="${cx.toFixed(1)}" y="${(cy + 2.4).toFixed(1)}" text-anchor="middle" font-family="monospace" font-size="3.6" font-weight="700" fill="#0f172a">#${tag.id}</text>`);
  }

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>AR of War — ${preset.name} Calibration Tags (US Letter / A4)</title>
<style>
  @page { size: letter portrait; margin: 10mm; }
  body { font-family: system-ui, sans-serif; color: #111; margin: 0; background: #fff; }
  .toolbar { padding: 10px 0 12px; border-bottom: 1px solid #ddd; margin-bottom: 10px; font-size: 13px; }
  .grid { display: flex; flex-wrap: wrap; gap: 5mm; margin-top: 8mm; }
  .tile { border: 0.35mm dashed #888; padding: 1.5mm; break-inside: avoid; }
  .scale-bar { margin: 6px 0 10px; display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }
  .schematic { margin: 6px 0 10px; }
  @media print { .no-print { display: none; } }
</style>
</head>
<body>
  <div class="toolbar no-print">
    <strong>${preset.name}</strong> — Print at <strong>100% / Actual Size</strong> (no scaling).
    Align the <strong>▲ TOP</strong> arrow toward the North (+Y) edge of your cutting mat and center each tag at its printed <code>(X mm, Y mm)</code> coordinate.
    <button onclick="window.print()" style="margin-left:12px;padding:6px 12px;font-weight:600;cursor:pointer;">Print Tags</button>
  </div>
  <div class="scale-bar">
    <svg xmlns="http://www.w3.org/2000/svg" width="104mm" height="9mm" viewBox="0 0 104 9">
      <line x1="2" y1="3" x2="102" y2="3" stroke="#111" stroke-width="0.7"/>
      <line x1="2" y1="1" x2="2" y2="5" stroke="#111" stroke-width="0.7"/>
      <line x1="102" y1="1" x2="102" y2="5" stroke="#111" stroke-width="0.7"/>
      <text x="52" y="8.2" text-anchor="middle" font-family="monospace" font-size="3.1" font-weight="700">VERIFY SCALE: EXACTLY 100 mm</text>
    </svg>
  </div>
  <div class="schematic">
    <div style="font-size:11px;margin-bottom:4px;font-weight:600;">Placement Map — Center-to-Center Millimeter Spacing (▲ TOP points North / +Y)</div>
    <svg xmlns="http://www.w3.org/2000/svg" width="${mapW}mm" height="${mapH.toFixed(1)}mm" viewBox="0 0 ${mapW} ${mapH.toFixed(1)}">
      ${schematic.join('\n      ')}
    </svg>
  </div>
  <div class="grid">
    ${tiles}
  </div>
</body>
</html>`;
}

export function openPrintableCalibrationSheet(preset: BoardPreset): void {
  const html = buildPrintableHtml(preset);
  openOrDownloadHtml(html, `ar-of-war-${preset.id}-tags.html`);
}

/**
 * Generates an ink-saver, white-background 1-page 100% scale printable 360-degree Fiducial Scan Coaster:
 *  - Mini Coaster: Portrait 175 x 192 mm (4 cardinal tags #30..#33 at r = 60 mm, 80 mm center stage)
 *  - Terrain Coaster: Landscape 228 x 182 mm (4 corner tags #30..#33 at +/-90 mm x +/-64 mm, 140 mm open center)
 *  - Full-Sheet Coaster: Full US Letter Landscape 279.4 x 215.9 mm (4 corner tags #36..#39 at furthest 0.5" printable corners,
 *    center scan point crosshair, 190 mm max scan circle / >216 mm corner-tag clearance)
 */
export function buildScanCoasterHtml(kind: ScanCoasterVariant): string {
  if (kind === 'full-sheet') {
    return buildFullSheetScanCoasterHtml();
  }
  const tags = getScanCoasterTags(kind);
  const isMini = kind === 'mini';
  const widthMm = isMini ? 175 : 228;
  const heightMm = isMini ? 192 : 182;
  const pageOrient = isMini ? 'letter portrait' : 'letter landscape';

  const cx = widthMm / 2;
  // Slightly above vertical center so the 100 mm verification ruler sits cleanly underneath.
  const cy = isMini ? 88 : 86;
  const ringRadiusMm = isMini ? 39 : 66;
  const spacingText = isMini
    ? 'CARDINAL TAG SPACING: 120 mm (28 mm tags)'
    : 'CORNER TAG SPACING: 180 mm x 128 mm (30 mm tags)';

  const els: string[] = [
    // White ink-saver page with thin outline only!
    `<rect x="0.3" y="0.3" width="${(widthMm - 0.6).toFixed(1)}" height="${(heightMm - 0.6).toFixed(1)}" fill="#ffffff" stroke="#cbd5e1" stroke-width="0.4"/>`,
    // Center target circle & crosshair for placing the mini / terrain.
    `<circle cx="${cx}" cy="${cy}" r="${ringRadiusMm}" fill="none" stroke="#b45309" stroke-width="0.6" stroke-dasharray="3 2"/>`,
    `<line x1="${cx - 10}" y1="${cy}" x2="${cx + 10}" y2="${cy}" stroke="#b45309" stroke-width="0.35"/>`,
    `<line x1="${cx}" y1="${cy - 10}" x2="${cx}" y2="${cy + 10}" stroke="#b45309" stroke-width="0.35"/>`,
    `<text x="${cx}" y="${cy + ringRadiusMm - 4}" text-anchor="middle" font-family="monospace" font-weight="700" font-size="3.1" fill="#92400e">PLACE ${isMini ? 'MINIATURE' : 'TERRAIN PIECE'} HERE (CENTER)</text>`,
    `<text x="${cx}" y="${cy - ringRadiusMm + 6}" text-anchor="middle" font-family="monospace" font-size="2.7" fill="#0369a1">${spacingText}</text>`,
  ];

  // Center-to-center mm dimension guides between coaster tags.
  if (isMini) {
    els.push(`<line x1="${cx - 60}" y1="${cy}" x2="${cx + 60}" y2="${cy}" stroke="#0284c7" stroke-width="0.3" stroke-dasharray="2 1.5" opacity="0.5"/>`);
  } else {
    els.push(`<line x1="${cx - 90}" y1="${cy - 64}" x2="${cx + 90}" y2="${cy - 64}" stroke="#0284c7" stroke-width="0.3" stroke-dasharray="2 1.5" opacity="0.5"/>`);
    els.push(`<line x1="${cx - 90}" y1="${cy - 64}" x2="${cx - 90}" y2="${cy + 64}" stroke="#0284c7" stroke-width="0.3" stroke-dasharray="2 1.5" opacity="0.5"/>`);
  }

  for (const tag of tags) {
    const tx = cx + tag.xM * 1000;
    const ty = cy - tag.yM * 1000;
    const blackMm = tag.blackSizeM * 1000;
    const { y0, totalMm } = appendAprilTagSvg(els, tx, ty, blackMm, tag.id);

    els.push(`<polygon points="${tx.toFixed(2)},${(y0 - 2.8).toFixed(2)} ${(tx - 1.5).toFixed(2)},${(y0 - 0.6).toFixed(2)} ${(tx + 1.5).toFixed(2)},${(y0 - 0.6).toFixed(2)}" fill="#b45309"/>`);
    els.push(`<text x="${tx.toFixed(2)}" y="${(y0 + totalMm + 3.0).toFixed(2)}" text-anchor="middle" font-family="monospace" font-weight="700" font-size="2.6" fill="#0f172a">#${tag.id}</text>`);
  }

  // Ink-friendly thin 100 mm verification ruler along bottom edge.
  const barY = heightMm - 6;
  els.push(`<line x1="${(cx - 50).toFixed(2)}" y1="${barY.toFixed(2)}" x2="${(cx + 50).toFixed(2)}" y2="${barY.toFixed(2)}" stroke="#111111" stroke-width="0.6"/>`);
  els.push(`<line x1="${(cx - 50).toFixed(2)}" y1="${(barY - 2).toFixed(2)}" x2="${(cx - 50).toFixed(2)}" y2="${(barY + 2).toFixed(2)}" stroke="#111111" stroke-width="0.6"/>`);
  els.push(`<line x1="${(cx + 50).toFixed(2)}" y1="${(barY - 2).toFixed(2)}" x2="${(cx + 50).toFixed(2)}" y2="${(barY + 2).toFixed(2)}" stroke="#111111" stroke-width="0.6"/>`);
  els.push(`<text x="${cx}" y="${(barY - 2.4).toFixed(2)}" text-anchor="middle" font-family="monospace" font-weight="700" font-size="2.8" fill="#111111">VERIFY SCALE: EXACTLY 100 mm (3.94 in)</text>`);

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>AR of War — 360° ${isMini ? 'Miniature' : 'Terrain'} Scan Coaster (US Letter / A4 · 100% Scale)</title>
<style>
  @page { size: ${pageOrient}; margin: 10mm; }
  body { margin: 0; font-family: system-ui, sans-serif; color: #111; background: #fff; }
  .bar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4mm; font-size: 12px; }
  @media print { .no-print { display: none; } }
</style>
</head>
<body>
  <div class="bar no-print">
    <div><strong>360° ${isMini ? 'Miniature' : 'Terrain'} Scan Coaster</strong> (${widthMm}×${heightMm} mm · fits standard US Letter &amp; A4, ink-saver white) — Print at <strong>100% / Actual Size</strong>.</div>
    <button onclick="window.print()" style="padding:6px 12px;font-weight:600;cursor:pointer;">Print 100% Scale</button>
  </div>
  <svg xmlns="http://www.w3.org/2000/svg" width="${widthMm}mm" height="${heightMm}mm" viewBox="0 0 ${widthMm} ${heightMm}">
    ${els.join('\n    ')}
  </svg>
</body>
</html>`;
}

function buildFullSheetScanCoasterHtml(): string {
  const tags = getScanCoasterTags('full-sheet');
  const widthMm = 11 * INCH_TO_M * 1000; // 279.40 mm
  const heightMm = 8.5 * INCH_TO_M * 1000; // 215.90 mm
  const cx = widthMm / 2; // 139.70 mm
  const cy = heightMm / 2; // 107.95 mm
  const safeInsetMm = 0.5 * INCH_TO_M * 1000; // 12.70 mm

  const els: string[] = [
    // Printer-safe 0.5" (12.7 mm) inner outline so corner tags (#36..#39) never clip on home printers.
    `<rect x="${safeInsetMm.toFixed(2)}" y="${safeInsetMm.toFixed(2)}" width="${(widthMm - 2 * safeInsetMm).toFixed(2)}" height="${(heightMm - 2 * safeInsetMm).toFixed(2)}" fill="#ffffff" stroke="#94a3b8" stroke-width="0.35" stroke-dasharray="2 1.5"/>`,
    // Subtle 130 mm reference base ring (Onager Dunecrawler / large walker) + 190 mm maximum scan ring.
    `<circle cx="${cx.toFixed(2)}" cy="${cy.toFixed(2)}" r="65" fill="none" stroke="#cbd5e1" stroke-width="0.35" stroke-dasharray="2 1.5"/>`,
    `<text x="${cx.toFixed(2)}" y="${(cy + 61.5).toFixed(2)}" text-anchor="middle" font-family="monospace" font-size="2.3" fill="#64748b">130 mm Ø</text>`,
    `<circle cx="${cx.toFixed(2)}" cy="${cy.toFixed(2)}" r="95" fill="none" stroke="#b45309" stroke-width="0.6" stroke-dasharray="3.2 2"/>`,
    // Center scan point target bullseye & crosshair right at exact sheet center (139.70, 107.95).
    `<circle cx="${cx.toFixed(2)}" cy="${cy.toFixed(2)}" r="6" fill="none" stroke="#b45309" stroke-width="0.5"/>`,
    `<circle cx="${cx.toFixed(2)}" cy="${cy.toFixed(2)}" r="1.4" fill="#b45309"/>`,
    `<line x1="${(cx - 8.5).toFixed(2)}" y1="${cy.toFixed(2)}" x2="${(cx + 8.5).toFixed(2)}" y2="${cy.toFixed(2)}" stroke="#b45309" stroke-width="0.45"/>`,
    `<line x1="${cx.toFixed(2)}" y1="${(cy - 8.5).toFixed(2)}" x2="${cx.toFixed(2)}" y2="${(cy + 8.5).toFixed(2)}" stroke="#b45309" stroke-width="0.45"/>`,
    `<text x="${cx.toFixed(2)}" y="${(cy + 13.0).toFixed(2)}" text-anchor="middle" font-family="monospace" font-weight="700" font-size="2.8" fill="#92400e">CENTER SCAN POINT</text>`,
    `<text x="${cx.toFixed(2)}" y="${(cy - 75.0).toFixed(2)}" text-anchor="middle" font-family="monospace" font-weight="700" font-size="2.7" fill="#92400e">MAX SCAN ZONE: 190 mm Ø (216 mm CLEAR)</text>`,
    `<text x="${cx.toFixed(2)}" y="${(cy + 76.0).toFixed(2)}" text-anchor="middle" font-family="monospace" font-size="2.5" fill="#0369a1">PLACE MODEL ON CENTER · TAGS #36-#39 (222 × 158 mm)</text>`,
  ];

  for (const tag of tags) {
    const tx = cx + tag.xM * 1000;
    const ty = cy - tag.yM * 1000;
    const blackMm = tag.blackSizeM * 1000;
    const { y0, totalMm } = appendAprilTagSvg(els, tx, ty, blackMm, tag.id);

    // Keep orientation arrow & ID label strictly inward (inside 12.7 mm safe border) and pointing North (+Y).
    const placeBelow = y0 < 19;
    if (placeBelow) {
      const ly = y0 + totalMm;
      els.push(`<polygon points="${tx.toFixed(2)},${(ly + 1.0).toFixed(2)} ${(tx - 1.6).toFixed(2)},${(ly + 3.4).toFixed(2)} ${(tx + 1.6).toFixed(2)},${(ly + 3.4).toFixed(2)}" fill="#b45309"/>`);
      els.push(`<text x="${tx.toFixed(2)}" y="${(ly + 6.2).toFixed(2)}" text-anchor="middle" font-family="monospace" font-weight="700" font-size="2.5" fill="#0f172a">TOP #${tag.id} (${blackMm.toFixed(0)} mm)</text>`);
    } else {
      els.push(`<polygon points="${tx.toFixed(2)},${(y0 - 3.4).toFixed(2)} ${(tx - 1.6).toFixed(2)},${(y0 - 1.0).toFixed(2)} ${(tx + 1.6).toFixed(2)},${(y0 - 1.0).toFixed(2)}" fill="#b45309"/>`);
      els.push(`<text x="${tx.toFixed(2)}" y="${(y0 - 4.2).toFixed(2)}" text-anchor="middle" font-family="monospace" font-weight="700" font-size="2.5" fill="#0f172a">TOP #${tag.id} (${blackMm.toFixed(0)} mm)</text>`);
    }
  }

  // 100 mm vertical scale bar along left corridor (x = 20 mm, completely clear of #39/#36 & 190 mm ring).
  const vX = 20;
  const vY0 = cy - 50;
  const vY1 = cy + 50;
  els.push(`<line x1="${vX.toFixed(2)}" y1="${vY0.toFixed(2)}" x2="${vX.toFixed(2)}" y2="${vY1.toFixed(2)}" stroke="#111111" stroke-width="0.6"/>`);
  els.push(`<line x1="${(vX - 2).toFixed(2)}" y1="${vY0.toFixed(2)}" x2="${(vX + 2).toFixed(2)}" y2="${vY0.toFixed(2)}" stroke="#111111" stroke-width="0.6"/>`);
  els.push(`<line x1="${(vX - 2).toFixed(2)}" y1="${vY1.toFixed(2)}" x2="${(vX + 2).toFixed(2)}" y2="${vY1.toFixed(2)}" stroke="#111111" stroke-width="0.6"/>`);
  els.push(
    `<text x="${(vX + 4.5).toFixed(2)}" y="${cy.toFixed(2)}" transform="rotate(-90 ${(vX + 4.5).toFixed(2)} ${cy.toFixed(2)})" text-anchor="middle" font-family="monospace" font-weight="700" font-size="2.7" fill="#111111">VERIFY SCALE: EXACTLY 100 mm (3.94 in)</text>`,
  );

  // 50 mm horizontal scale bar in top-left clear gap (between #39 and 190 mm scan ring).
  const hY = 16.5;
  els.push(`<line x1="52" y1="${hY}" x2="102" y2="${hY}" stroke="#111111" stroke-width="0.6"/>`);
  els.push(`<line x1="52" y1="${hY - 1.6}" x2="52" y2="${hY + 1.6}" stroke="#111111" stroke-width="0.6"/>`);
  els.push(`<line x1="102" y1="${hY - 1.6}" x2="102" y2="${hY + 1.6}" stroke="#111111" stroke-width="0.6"/>`);
  els.push(`<text x="77" y="${hY + 4.0}" text-anchor="middle" font-family="monospace" font-weight="700" font-size="2.5" fill="#111111">50 mm CHECK</text>`);

  // Right corridor sheet spec note.
  const rX = widthMm - 20;
  els.push(
    `<text x="${rX.toFixed(2)}" y="${cy.toFixed(2)}" transform="rotate(-90 ${rX.toFixed(2)} ${cy.toFixed(2)})" text-anchor="middle" font-family="monospace" font-size="2.4" fill="#334155">FULL-SHEET 360° SCAN COASTER · 11&quot;×8.5&quot; · PRINT 100% ACTUAL SIZE</text>`,
  );

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>AR of War — Full-Sheet 360° Scan Coaster (US Letter 11" × 8.5" · 100% Scale)</title>
<style>
  @page { size: letter landscape; margin: 0; }
  body { margin: 0; font-family: system-ui, sans-serif; color: #111; background: #fff; }
  .bar { display: flex; justify-content: space-between; align-items: center; padding: 6px 12px; font-size: 11px; border-bottom: 1px solid #e2e8f0; gap: 10px; }
  .btn { padding: 6px 12px; font-weight: 600; cursor: pointer; }
  svg.sheet { display: block; width: ${widthMm.toFixed(2)}mm; height: ${heightMm.toFixed(2)}mm; }
  @media print { .no-print { display: none; } }
</style>
</head>
<body>
  <div class="bar no-print">
    <div><strong>Full-Sheet 360° Scan Coaster</strong> (11&quot;×8.5&quot; / ${widthMm.toFixed(1)}×${heightMm.toFixed(1)} mm · tags #36–#39 at furthest 0.5&quot; printable corners, 190 mm center scan stage). Print at <strong>100% / Actual Size</strong> (disable &quot;Fit to Page&quot;).</div>
    <button class="btn" onclick="window.print()">Print 100% Scale</button>
  </div>
  <svg class="sheet" xmlns="http://www.w3.org/2000/svg" width="${widthMm.toFixed(2)}mm" height="${heightMm.toFixed(2)}mm" viewBox="0 0 ${widthMm.toFixed(2)} ${heightMm.toFixed(2)}">
    ${els.join('\n    ')}
  </svg>
</body>
</html>`;
}

export function openPrintableScanCoaster(kind: ScanCoasterVariant): void {
  const html = buildScanCoasterHtml(kind);
  openOrDownloadHtml(html, `ar-of-war-scan-coaster-${kind}.html`);
}

function openOrDownloadHtml(html: string, filename: string): void {
  const popup = window.open('', '_blank');
  if (!popup) {
    const blob = new Blob([html], { type: 'text/html' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    return;
  }
  popup.document.open();
  popup.document.write(html);
  popup.document.close();
}
