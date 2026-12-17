#!/usr/bin/env node
// Draw an SVG rate-distortion chart from `rdtx rd` markdown output (stdin or a file).
// Usage: rdtx rd --material brick_wall_09 [--tsnc ...] | node tools/rd-chart.mjs out.svg
// No dependencies, no Python. Curves are coloured by the `curve` column of the table.
import { readFileSync, writeFileSync } from 'node:fs';

const args = process.argv.slice(2);
if (args.length !== 2) {
  console.error('usage: node tools/rd-chart.mjs OUT.svg [RD_TABLE.txt]  (table from stdin when omitted)');
  process.exit(2);
}
const [out, input] = args;
const text = input ? readFileSync(input, 'utf8') : readFileSync(0, 'utf8');

const rows = [];
for (const line of text.split('\n')) {
  if (!line.startsWith('|')) continue;
  const cells = line.split('|').slice(1, -1).map((c) => c.trim());
  if (cells.length < 5 || cells[0] === 'curve' || /^-+/.test(cells[0])) continue;
  const bytes = Number(cells[2].replace(/,/g, ''));
  const psnr = Number(cells[3]);
  const p99 = Number(cells[4]);
  const flip = cells[5] === '-' || cells[5] === undefined ? null : Number(cells[5]);
  if (!Number.isFinite(bytes) || bytes <= 0 || !Number.isFinite(psnr) || !Number.isFinite(p99)) continue;
  rows.push({ curve: cells[0], point: cells[1], bytes, psnr, p99, flip });
}
if (!rows.length) {
  console.error('rd-chart: no table rows found');
  process.exit(1);
}

const mat = text.match(/^material\s+(\S+)\s+\|\s+(\d+x\d+)/m);
const subtitle = mat ? ` · ${mat[1]} · ${mat[2].replace("x", "×")} · 13 channels` : "";
const colors = [
  ['TSNC', '#e8590c'],
  ['BC5', '#7048e8'],
  ['BC1', '#1971c2'],
];
const colorOf = (curve) => (colors.find(([k]) => curve.includes(k)) || ['', '#2f9e44'])[1];
const curves = [...new Set(rows.map((r) => r.curve))];
const series = curves.map((c) => ({
  name: c,
  color: colorOf(c),
  pts: rows.filter((r) => r.curve === c).sort((a, b) => a.bytes - b.bytes),
}));

const W = 1180, H = 470, ML = 66, MR = 22, MT = 58, MB = 54, GAP = 78;
const PW = (W - ML - MR - GAP) / 2, PH = H - MT - MB;
const allBytes = rows.map((r) => r.bytes);
const x0 = Math.log10(Math.min(...allBytes)) - 0.08;
const x1 = Math.log10(Math.max(...allBytes)) + 0.08;
const x = (b) => ML + ((Math.log10(b) - x0) / (x1 - x0)) * PW;

function niceTicks(min, max, count = 5) {
  const span = max - min || 1;
  const step0 = span / count;
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count) || mag * 10;
  const start = Math.floor(min / step) * step;
  const end = Math.ceil(max / step) * step;
  const out = [];
  for (let v = start; v <= end + step * 0.001; v += step) out.push(Number(v.toFixed(6)));
  return { ticks: out, min: start, max: end };
}
const byteTicks = [1024 * 1024, 1e6, 2e6, 3e6, 5e6, 7e6, 10e6, 15e6, 20e6, 30e6].filter((b) => {
  const lo = 10 ** x0, hi = 10 ** x1;
  return b >= lo && b <= hi;
});
const mbLabel = (b) => (b >= 1e6 && b % 1e6 === 0 ? `${b / 1e6} MB` : `${(b / 1e6).toFixed(1)} MB`);

const panels = [
  { key: 'psnr', title: 'PSNR, all 13 channels (dB, higher is better)', pad: 0.6 },
  { key: 'p99', title: 'Normal p99 error (deg, lower is better)', pad: 1.5 },
];

let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="system-ui,-apple-system,Segoe UI,Adwaita Sans,sans-serif">\n`;
svg += `<rect width="${W}" height="${H}" rx="10" fill="#ffffff"/>\n`;
svg += `<text x="${ML}" y="30" font-size="19" font-weight="700" fill="#1a1a1a">Rate-distortion${subtitle}</text>\n`;
svg += `<g font-size="11" fill="#444">`;
let lx = ML;
for (const s of series) {
  svg += `<circle cx="${lx + 5}" cy="45" r="4.5" fill="${s.color}"/><text x="${lx + 15}" y="49">${s.name}</text>`;
  lx += 26 + s.name.length * 6.6;
}
svg += `</g>\n`;

for (let pi = 0; pi < panels.length; pi++) {
  const p = panels[pi];
  const px = ML + pi * (PW + GAP);
  const vals = rows.map((r) => r[p.key]);
  const t = niceTicks(Math.min(...vals) - p.pad * 0.2, Math.max(...vals) + p.pad);
  const y = (v) => MT + PH - ((v - t.min) / (t.max - t.min)) * PH;
  svg += `<text x="${px + PW / 2}" y="${MT - 12}" text-anchor="middle" font-size="13" font-weight="600" fill="#333">${p.title}</text>\n`;
  for (const v of t.ticks) {
    const yy = y(v);
    svg += `<line x1="${px}" y1="${yy.toFixed(1)}" x2="${px + PW}" y2="${yy.toFixed(1)}" stroke="#e6e6e6" stroke-width="1"/>\n`;
    svg += `<text x="${px - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#555">${v}</text>\n`;
  }
  for (const b of byteTicks) {
    const xx = px + ((Math.log10(b) - x0) / (x1 - x0)) * PW;
    svg += `<line x1="${xx.toFixed(1)}" y1="${MT}" x2="${xx.toFixed(1)}" y2="${MT + PH}" stroke="#f0f0f0" stroke-width="1"/>\n`;
    svg += `<text x="${xx.toFixed(1)}" y="${MT + PH + 18}" text-anchor="middle" font-size="11" fill="#555">${mbLabel(b)}</text>\n`;
  }
  svg += `<line x1="${px}" y1="${MT}" x2="${px}" y2="${MT + PH}" stroke="#999"/>\n`;
  svg += `<line x1="${px}" y1="${MT + PH}" x2="${px + PW}" y2="${MT + PH}" stroke="#999"/>\n`;
  svg += `<text x="${px + PW / 2}" y="${MT + PH + 38}" text-anchor="middle" font-size="12" fill="#444">bundle size (log scale)</text>\n`;
  for (const s of series) {
    const pts = s.pts.map((r) => {
      const xx = px + ((Math.log10(r.bytes) - x0) / (x1 - x0)) * PW;
      return [xx, y(r[p.key]), r];
    });
    if (pts.length > 1) {
      svg += `<path d="${pts.map((q, i) => `${i ? 'L' : 'M'}${q[0].toFixed(1)},${q[1].toFixed(1)}`).join(' ')}" fill="none" stroke="${s.color}" stroke-width="2" opacity="0.85"/>\n`;
    }
    for (const [xx, yy, r] of pts) {
      svg += `<circle cx="${xx.toFixed(1)}" cy="${yy.toFixed(1)}" r="4.2" fill="${s.color}" stroke="#fff" stroke-width="1.2"/><title>${r.curve} ${r.point}: ${mbLabel(r.bytes)}, PSNR ${r.psnr} dB, normal p99 ${r.p99} deg${r.flip === null ? '' : `, FLIP ${r.flip}`}</title>\n`;
    }
    if (s.name.startsWith('TSNC')) {
      for (const [xx, yy, r] of pts) {
        svg += `<text x="${(xx + 7).toFixed(1)}" y="${(yy - 6).toFixed(1)}" font-size="10" fill="${s.color}">${r.point.toUpperCase()}</text>\n`;
      }
    }
  }
}
svg += `</svg>\n`;
writeFileSync(out, svg);
console.log(`wrote ${out}: ${rows.length} points, curves: ${curves.join(', ')}`);
