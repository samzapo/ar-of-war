import { BoardPreset, INCH_TO_M } from '../types/game';
import { generateTag36h11Svg, getTag36h11Bits, TAG36H11_BLACK_CELLS, TAG36H11_TOTAL_CELLS } from './apriltag36h11';

/**
 * Opens a clean print-ready window containing exact-scale (mm) fiducial markers for the chosen board.
 * - For `desk-test-letter`: renders the entire 10x7" grid + 6 tags + 100mm scale bar on ONE landscape page.
 * - For full 40k cutting mats: renders cut-out 60mm tiles (48mm black square) labeled with their exact
 *   cutting-mat inch coordinates so every remote player tapes them at identical spots.
 */
export function buildPrintableHtml(preset: BoardPreset): string {
  if (preset.id === 'desk-test-letter') {
    return buildDeskTestSheetHtml(preset);
  }
  return buildCuttingMatTilesHtml(preset);
}

function buildDeskTestSheetHtml(preset: BoardPreset): string {
  const widthMm = preset.matWidthM * 1000;
  const heightMm = preset.matDepthM * 1000;
  const inchMm = INCH_TO_M * 1000;

  const elements: string[] = [];
  elements.push(`<rect x="0" y="0" width="${widthMm.toFixed(2)}" height="${heightMm.toFixed(2)}" fill="#16181d" stroke="#000" stroke-width="0.4"/>`);

  // 1-inch Warhammer grid lines.
  for (let x = 0; x <= widthMm + 0.1; x += inchMm) {
    elements.push(`<line x1="${x.toFixed(2)}" y1="0" x2="${x.toFixed(2)}" y2="${heightMm.toFixed(2)}" stroke="#6d7686" stroke-width="0.25"/>`);
  }
  for (let y = 0; y <= heightMm + 0.1; y += inchMm) {
    const svgY = heightMm - y;
    elements.push(`<line x1="0" y1="${svgY.toFixed(2)}" x2="${widthMm.toFixed(2)}" y2="${svgY.toFixed(2)}" stroke="#6d7686" stroke-width="0.25"/>`);
  }

  // Center objective crosshair.
  elements.push(`<circle cx="${(widthMm / 2).toFixed(2)}" cy="${(heightMm / 2).toFixed(2)}" r="20" fill="none" stroke="#e5a93c" stroke-width="0.4" stroke-dasharray="2 1.5"/>`);

  // Embed exact-scale tag36h11 markers at their board coordinates (SVG Y is inverted from board +Y).
  for (const tag of preset.tags) {
    const cxMm = tag.xM * 1000;
    const cyMm = heightMm - tag.yM * 1000;
    const blackMm = tag.blackSizeM * 1000;
    const cellMm = blackMm / TAG36H11_BLACK_CELLS;
    const totalMm = cellMm * TAG36H11_TOTAL_CELLS;
    const x0 = cxMm - totalMm / 2;
    const y0 = cyMm - totalMm / 2;

    elements.push(`<rect x="${x0.toFixed(3)}" y="${y0.toFixed(3)}" width="${totalMm.toFixed(3)}" height="${totalMm.toFixed(3)}" fill="#ffffff"/>`);
    elements.push(`<rect x="${(x0 + cellMm).toFixed(3)}" y="${(y0 + cellMm).toFixed(3)}" width="${blackMm.toFixed(3)}" height="${blackMm.toFixed(3)}" fill="#000000"/>`);

    const bits = getTag36h11Bits(tag.id);
    for (let r = 0; r < 6; r++) {
      for (let c = 0; c < 6; c++) {
        if (bits[r * 6 + c] === 1) {
          elements.push(
            `<rect x="${(x0 + (c + 2) * cellMm).toFixed(3)}" y="${(y0 + (r + 2) * cellMm).toFixed(3)}" width="${cellMm.toFixed(3)}" height="${cellMm.toFixed(3)}" fill="#ffffff"/>`,
          );
        }
      }
    }
    elements.push(
      `<text x="${cxMm.toFixed(2)}" y="${(y0 + totalMm + 3.2).toFixed(2)}" text-anchor="middle" font-family="monospace" font-size="2.6" fill="#e2e8f0">#${tag.id} ${tag.label}</text>`,
    );
  }

  // 100 mm calibration ruler bar along the center bottom.
  const barX = widthMm / 2 - 50;
  const barY = heightMm - 8;
  elements.push(`<rect x="${barX.toFixed(2)}" y="${barY.toFixed(2)}" width="100" height="2.2" fill="#e5a93c"/>`);
  elements.push(
    `<text x="${(widthMm / 2).toFixed(2)}" y="${(barY - 1.5).toFixed(2)}" text-anchor="middle" font-family="monospace" font-size="3" fill="#e5a93c">VERIFY SCALE: THIS BAR MUST MEASURE EXACTLY 100 mm (3.94 in)</text>`,
  );

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>AR of War — Desk Test Mat (100% Scale)</title>
<style>
  @page { size: landscape; margin: 8mm; }
  body { margin: 0; font-family: system-ui, sans-serif; background: #fff; color: #111; }
  .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4mm; font-size: 11px; }
  .btn { padding: 6px 12px; font-weight: 600; cursor: pointer; }
  @media print { .no-print { display: none; } }
</style>
</head>
<body>
  <div class="header no-print">
    <div><strong>AR of War — Desk Test Mat (10x7")</strong> · Print at <strong>100% / Actual Size</strong> (disable "Fit to Page").</div>
    <button class="btn" onclick="window.print()">Print 100% Scale</button>
  </div>
  <svg xmlns="http://www.w3.org/2000/svg" width="${widthMm.toFixed(2)}mm" height="${heightMm.toFixed(2)}mm" viewBox="0 0 ${widthMm.toFixed(2)} ${heightMm.toFixed(2)}">
    ${elements.join('\n    ')}
  </svg>
</body>
</html>`;
}

function buildCuttingMatTilesHtml(preset: BoardPreset): string {
  const tiles = preset.tags
    .map((tag) => {
      const xIn = (tag.xM / INCH_TO_M).toFixed(1);
      const yIn = (tag.yM / INCH_TO_M).toFixed(1);
      const blackMm = tag.blackSizeM * 1000;
      const svg = generateTag36h11Svg(tag.id, blackMm, true, `#${tag.id} (${xIn}", ${yIn}")`);
      return `<div class="tile">${svg}</div>`;
    })
    .join('\n');

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>AR of War — ${preset.name} Perimeter Tags</title>
<style>
  @page { margin: 10mm; }
  body { font-family: system-ui, sans-serif; color: #111; margin: 0; }
  .toolbar { padding: 10px 0 14px; border-bottom: 1px solid #ddd; margin-bottom: 12px; font-size: 13px; }
  .grid { display: flex; flex-wrap: wrap; gap: 4mm; }
  .tile { border: 0.3mm dashed #888; padding: 1mm; break-inside: avoid; }
  .scale-bar { margin: 8px 0 14px; }
  @media print { .no-print { display: none; } }
</style>
</head>
<body>
  <div class="toolbar no-print">
    <strong>${preset.name}</strong> — Print at <strong>100% / Actual Size</strong> (no scaling).
    Cut along dashed lines and center each tag at the printed <code>(X", Y")</code> inch tick on your LuxDesk cutting mat.
    <button onclick="window.print()" style="margin-left:12px;padding:6px 12px;font-weight:600;cursor:pointer;">Print Tags</button>
  </div>
  <div class="scale-bar">
    <svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="8mm" viewBox="0 0 100 8">
      <rect x="0" y="0" width="100" height="3" fill="#000"/>
      <text x="50" y="7" text-anchor="middle" font-family="monospace" font-size="3">VERIFY SCALE: EXACTLY 100 mm</text>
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
  const popup = window.open('', '_blank');
  if (!popup) {
    // Fallback download if popup blocked.
    const blob = new Blob([html], { type: 'text/html' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `ar-of-war-${preset.id}-tags.html`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    return;
  }
  popup.document.open();
  popup.document.write(html);
  popup.document.close();
}
