#!/usr/bin/env node
/**
 * Shape-preservation probe for a generated 3D DOTS viewer page.
 *
 * The library embeds only the `1x` geometry and derives `2x`/`4x` in the
 * browser.  That transform is allowed to make the model *denser*, never to
 * change its shape: no vertex may leave the base wireframe, no edge may span
 * across the model, and nothing may be drawn outside the `1x` silhouette.
 *
 * This probe renders the same camera at several densities and measures exactly
 * those invariants, so "the model got ugly when the point count multiplied" is
 * a number instead of an opinion:
 *
 *   bboxDevPct    how far the dense bounding box drifts from `1x` (of the bbox diagonal)
 *   maxEdgeRatio  longest dense edge / longest base edge
 *   strayEdges    dense edges longer than 3x the base 99th-percentile edge
 *   spillPct      % of dense lit pixels farther than 3 px from any `1x` lit pixel
 *   missingPct    % of `1x` lit pixels the dense frame fails to cover
 *
 * Usage:
 *   node tools/shape_probe.mjs --url file:///abs/viewer.html --densities 1,2,4
 *
 * Exit code 0 means every density preserved the base shape.
 */

import { writeFileSync } from 'node:fs';
import {
  Cdp,
  browserWebSocket,
  findChrome,
  launchBrowser,
  openViewer,
  sleep
} from './lib/probe_cdp.mjs';

const SPILL_PX = 3;

function parseArgs(argv) {
  const args = {
    url: null,
    json: null,
    densities: [1, 2, 4],
    width: 1280,
    height: 720,
    frames: 0,
    settle: 500,
    timeout: 45000,
    chrome: null,
    gpu: true
  };
  for (let i = 2; i < argv.length; i += 1) {
    const key = argv[i];
    const next = argv[i + 1];
    const take = () => {
      i += 1;
      return next;
    };
    switch (key) {
      case '--url': args.url = take(); break;
      case '--json': args.json = take(); break;
      case '--densities':
        args.densities = take()
          .split(',')
          .map(Number)
          .filter((value) => Number.isFinite(value) && value > 0);
        break;
      case '--width': args.width = Number(take()); break;
      case '--height': args.height = Number(take()); break;
      case '--frame': args.frames = Number(take()); break;
      case '--settle': args.settle = Number(take()); break;
      case '--timeout': args.timeout = Number(take()); break;
      case '--chrome': args.chrome = take(); break;
      case '--no-gpu': args.gpu = false; break;
      default: break;
    }
  }
  return args;
}

/* Installed once in the page: mask capture, chamfer distance transform and
   wireframe statistics over the *rendered* geometry. */
const PAGE_HELPERS = `
window.__SHAPE = window.__SHAPE || {};
window.__shapeCaptureMask = function () {
  const V = window.__C3D_VIEWER;
  const gl = V.renderer.getContext();
  const width = gl.drawingBufferWidth;
  const height = gl.drawingBufferHeight;
  V.renderer.render(V.scene, V.camera);
  const pixels = new Uint8Array(width * height * 4);
  gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
  const mask = new Uint8Array(width * height);
  let lit = 0;
  let minX = width;
  let maxX = -1;
  let minY = height;
  let maxY = -1;
  for (let i = 0; i < width * height; i += 1) {
    const o = i * 4;
    if (pixels[o] + pixels[o + 1] + pixels[o + 2] > 30) {
      mask[i] = 1;
      lit += 1;
      const x = i % width;
      const y = (i - x) / width;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }
  let coveragePct = 0;
  if (lit > 0) {
    const box = (maxX - minX + 1) * (maxY - minY + 1);
    coveragePct = Math.round((lit / box) * 1000) / 10;
  }
  return { width, height, mask, lit, coveragePct };
};

/* Two-pass 3x3 chamfer distance (in pixels) to the nearest set pixel. */
window.__shapeDistance = function (mask, width, height) {
  const big = 1e6;
  const dist = new Float32Array(width * height);
  for (let i = 0; i < mask.length; i += 1) dist[i] = mask[i] ? 0 : big;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const i = y * width + x;
      let d = dist[i];
      if (d === 0) continue;
      if (x > 0) d = Math.min(d, dist[i - 1] + 1);
      if (y > 0) d = Math.min(d, dist[i - width] + 1);
      if (x > 0 && y > 0) d = Math.min(d, dist[i - width - 1] + 1.4142);
      if (x + 1 < width && y > 0) d = Math.min(d, dist[i - width + 1] + 1.4142);
      dist[i] = d;
    }
  }
  for (let y = height - 1; y >= 0; y -= 1) {
    for (let x = width - 1; x >= 0; x -= 1) {
      const i = y * width + x;
      let d = dist[i];
      if (d === 0) continue;
      if (x + 1 < width) d = Math.min(d, dist[i + 1] + 1);
      if (y + 1 < height) d = Math.min(d, dist[i + width] + 1);
      if (x + 1 < width && y + 1 < height) d = Math.min(d, dist[i + width + 1] + 1.4142);
      if (x > 0 && y + 1 < height) d = Math.min(d, dist[i + width - 1] + 1.4142);
      dist[i] = d;
    }
  }
  return dist;
};

/* Convex hull of the base silhouette, rasterised back into a mask. Interior
   gap-filling is *inside* the hull and legitimate; anything outside it is
   geometry the base frame never described. */
window.__shapeHullMask = function (mask, width, height) {
  const pts = [];
  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    for (let x = 0; x < width; x += 1) {
      if (mask[row + x]) pts.push([x, y]);
    }
  }
  if (pts.length < 3) return mask.slice();
  pts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [];
  for (const p of pts) {
    while (
      lower.length >= 2 &&
      cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0
    ) lower.pop();
    lower.push(p);
  }
  const upper = [];
  for (let i = pts.length - 1; i >= 0; i -= 1) {
    const p = pts[i];
    while (
      upper.length >= 2 &&
      cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0
    ) upper.pop();
    upper.push(p);
  }
  const hull = lower.slice(0, -1).concat(upper.slice(0, -1));
  const out = new Uint8Array(mask.length);
  for (let y = 0; y < height; y += 1) {
    const xs = [];
    for (let i = 0; i < hull.length; i += 1) {
      const a = hull[i];
      const b = hull[(i + 1) % hull.length];
      if ((a[1] <= y && b[1] > y) || (b[1] <= y && a[1] > y)) {
        xs.push(a[0] + ((y - a[1]) * (b[0] - a[0])) / (b[1] - a[1]));
      }
    }
    xs.sort((p, q) => p - q);
    for (let i = 0; i + 1 < xs.length; i += 2) {
      const from = Math.max(0, Math.ceil(xs[i]));
      const to = Math.min(width - 1, Math.floor(xs[i + 1]));
      for (let x = from; x <= to; x += 1) out[y * width + x] = 1;
    }
  }
  return out;
};

window.__shapeGeom = function (samples) {
  const V = window.__C3D_VIEWER;
  const geometry = V.geometry;
  const position = geometry.getAttribute('position');
  const index = geometry.index;
  const points = position.array;
  const idx = index ? index.array : new Uint32Array(0);
  const pointCount = position.count;
  const segCount = idx.length / 2;
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < pointCount; i += 1) {
    for (let a = 0; a < 3; a += 1) {
      const v = points[i * 3 + a];
      if (v < min[a]) min[a] = v;
      if (v > max[a]) max[a] = v;
    }
  }
  const step = Math.max(1, Math.floor(segCount / samples));
  const lengths = [];
  let zeroLength = 0;
  let maxEdge = 0;
  for (let s = 0; s < segCount; s += step) {
    const a = idx[s * 2];
    const b = idx[s * 2 + 1];
    if (a === b) continue;
    const dx = points[a * 3] - points[b * 3];
    const dy = points[a * 3 + 1] - points[b * 3 + 1];
    const dz = points[a * 3 + 2] - points[b * 3 + 2];
    const length = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (!(length > 0)) { zeroLength += 1; continue; }
    lengths.push(length);
    if (length > maxEdge) maxEdge = length;
  }
  lengths.sort((x, y) => x - y);
  const at = (q) => (lengths.length ? lengths[Math.min(lengths.length - 1, Math.floor(q * lengths.length))] : 0);
  return {
    pointCount,
    edgeCount: segCount,
    bbox: { min, max },
    sampledEdges: lengths.length,
    zeroLength,
    edgeP50: at(0.5),
    edgeP95: at(0.95),
    edgeP99: at(0.99),
    edgeMax: maxEdge
  };
};
`;

async function run(settings) {
  const chromePath = findChrome(settings.chrome);
  const port = 9330 + Math.floor(Math.random() * 200);
  const chrome = await launchBrowser(settings, chromePath, port);
  let cdp = null;
  const metrics = {
    ok: false,
    url: settings.url,
    chrome: chromePath,
    errors: [],
    densities: {}
  };
  try {
    const wsUrl = await browserWebSocket(port);
    cdp = await Cdp.connect(wsUrl);
    metrics.readyMs = await openViewer(settings, cdp);
    await cdp.evaluate(PAGE_HELPERS);

    if (settings.frames > 0) {
      await cdp.evaluate(`window.__C3D_VIEWER.setFrame(${settings.frames})`);
    }
    await cdp.evaluate('window.__C3D_VIEWER.setPlaying(false)');

    const densityList = settings.densities.slice().sort((a, b) => a - b);
    let base = null;
    for (const density of densityList) {
      const measured = await cdp.evaluate(`(async () => {
        const $ = window.__C3D_VIEWER;
        const nextFrame = () => new Promise((resolve) =>
          requestAnimationFrame(() => requestAnimationFrame(resolve)));
        $.setDensity(${density});
        await nextFrame();
        const geom = window.__shapeGeom(120000);
        const shot = window.__shapeCaptureMask();
        window.__SHAPE.last = shot;
        const counts = $.counts;
        const surface = $.surface;
        return {
          geom,
          counts,
          surface,
          lit: shot.lit,
          coveragePct: shot.coveragePct,
          width: shot.width,
          height: shot.height
        };
      })()`, { awaitPromise: true });

      const state = await cdp.evaluate(`(() => {
        const shot = window.__SHAPE.last;
        window.__SHAPE['mask' + ${density}] = shot;
        return { width: shot.width, height: shot.height };
      })()`);

      metrics.densities[density] = {
        ...measured,
        maskSize: state
      };

      if (Math.abs(density - 1) < 1e-9) {
        base = measured;
        await cdp.evaluate(`(() => {
          const shot = window.__SHAPE.last;
          const hull = window.__shapeHullMask(shot.mask, shot.width, shot.height);
          window.__SHAPE.refMask = shot.mask;
          window.__SHAPE.refDistance = window.__shapeDistance(shot.mask, shot.width, shot.height);
          window.__SHAPE.hullDistance = window.__shapeDistance(hull, shot.width, shot.height);
          window.__SHAPE.refW = shot.width;
          window.__SHAPE.refH = shot.height;
        })()`);
      }
      await sleep(settings.settle);
    }

    if (!base) throw new Error('density 1x was not measured; it is the shape reference');

    const baseDiag = Math.hypot(
      base.geom.bbox.max[0] - base.geom.bbox.min[0],
      base.geom.bbox.max[1] - base.geom.bbox.min[1],
      base.geom.bbox.max[2] - base.geom.bbox.min[2]
    );
    const strayLimit = base.geom.edgeP99 * 3;

    for (const density of densityList) {
      const entry = metrics.densities[density];
      const geom = entry.geom;
      let bboxDev = 0;
      for (let a = 0; a < 3; a += 1) {
        bboxDev = Math.max(
          bboxDev,
          Math.abs(geom.bbox.min[a] - base.geom.bbox.min[a]),
          Math.abs(geom.bbox.max[a] - base.geom.bbox.max[a])
        );
      }
      entry.bboxDevPct = baseDiag > 0 ? Math.round((bboxDev / baseDiag) * 10000) / 100 : 0;
      entry.maxEdgeRatio = base.geom.edgeMax > 0 ? Math.round((geom.edgeMax / base.geom.edgeMax) * 100) / 100 : 0;

      const stray = await cdp.evaluate(`(() => {
        const V = window.__C3D_VIEWER;
        const points = V.geometry.getAttribute('position').array;
        const idx = V.geometry.index ? V.geometry.index.array : new Uint32Array(0);
        let count = 0;
        let worst = 0;
        for (let s = 0; s < idx.length / 2; s += 1) {
          const a = idx[s * 2];
          const b = idx[s * 2 + 1];
          if (a === b) continue;
          const dx = points[a * 3] - points[b * 3];
          const dy = points[a * 3 + 1] - points[b * 3 + 1];
          const dz = points[a * 3 + 2] - points[b * 3 + 2];
          const length = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (length > ${strayLimit}) {
            count += 1;
            if (length > worst) worst = length;
          }
        }
        return { count, worst };
      })()`);
      entry.strayEdges = stray.count;
      entry.strayWorst = Math.round(stray.worst * 1000) / 1000;

      const spill = await cdp.evaluate(`(() => {
        const shot = window.__SHAPE['mask' + ${density}];
        const hull = window.__SHAPE.hullDistance;
        const refMask = window.__SHAPE.refMask;
        let lit = 0;
        let spilled = 0;
        let worst = 0;
        for (let i = 0; i < shot.mask.length; i += 1) {
          if (!shot.mask[i]) continue;
          lit += 1;
          const d = hull[i];
          if (d > ${SPILL_PX}) {
            spilled += 1;
            if (d > worst) worst = d;
          }
        }
        const denseDistance = window.__shapeDistance(shot.mask, shot.width, shot.height);
        let refLit = 0;
        let missing = 0;
        for (let i = 0; i < refMask.length; i += 1) {
          if (!refMask[i]) continue;
          refLit += 1;
          if (denseDistance[i] > ${SPILL_PX}) missing += 1;
        }
        return { lit, spilled, worst, refLit, missing };
      })()`);
      entry.spillPct = spill.lit ? Math.round((spill.spilled / spill.lit) * 10000) / 100 : 0;
      entry.spillWorstPx = Math.round(spill.worst * 10) / 10;
      entry.missingPct = spill.refLit ? Math.round((spill.missing / spill.refLit) * 10000) / 100 : 0;

      const clean =
        entry.bboxDevPct <= 1.5 &&
        entry.maxEdgeRatio <= 2.0 &&
        entry.strayEdges === 0 &&
        entry.spillPct <= 1.0 &&
        entry.spillWorstPx <= 8 &&
        entry.missingPct <= 2.0;
      entry.preservesShape = clean;
    }

    metrics.base = {
      pointCount: base.geom.pointCount,
      edgeCount: base.geom.edgeCount,
      edgeP50: base.geom.edgeP50
    };
    metrics.ok = true;
    metrics.preservesShape = Object.values(metrics.densities).every(
      (entry) => entry.preservesShape
    );
  } catch (error) {
    metrics.errors.push(String(error.message || error));
  } finally {
    try {
      if (cdp) await cdp.send('Browser.close', {}, false);
    } catch {
      // ignore
    }
    await sleep(120);
    if (!chrome.killed) chrome.kill();
  }
  return metrics;
}

const settings = parseArgs(process.argv);
if (!settings.url) {
  console.error('missing --url');
  process.exit(2);
}

const metrics = await run(settings);
const text = JSON.stringify(metrics, null, 2);
if (settings.json) writeFileSync(settings.json, text, 'utf-8');
console.log(text);
process.exit(metrics.ok && metrics.preservesShape ? 0 : 1);
