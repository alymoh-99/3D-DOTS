#!/usr/bin/env node
/**
 * Headless probe for a generated 3D DOTS viewer page.
 *
 * Loads a viewer HTML file in headless Chrome over the DevTools protocol,
 * optionally switches the detail level, measures real rendered FPS and WebGL
 * buffer counters, and captures a PNG screenshot.  Everything is printed as a
 * single JSON object on stdout so a Python driver can fold it into benchmark
 * records.
 *
 * Usage:
 *   node tools/viewer_probe.mjs --url file:///abs/viewer.html \
 *        --density 4 --out assets/viewer.png --width 1600 --height 900
 *
 * Exit code 0 means the page rendered a WebGL scene and produced metrics.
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

function parseArgs(argv) {
  const args = {
    url: null,
    out: null,
    json: null,
    density: null,
    frame: 0,
    width: 1600,
    height: 900,
    settle: 1200,
    timeout: 45000,
    measure: 1600,
    chrome: null,
    gpu: true,
    coverage: true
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
      case '--out': args.out = take(); break;
      case '--json': args.json = take(); break;
      case '--density': args.density = Number(take()); break;
      case '--frame': args.frame = Number(take()); break;
      case '--width': args.width = Number(take()); break;
      case '--height': args.height = Number(take()); break;
      case '--settle': args.settle = Number(take()); break;
      case '--timeout': args.timeout = Number(take()); break;
      case '--measure': args.measure = Number(take()); break;
      case '--chrome': args.chrome = take(); break;
      case '--no-gpu': args.gpu = false; break;
      case '--no-coverage': args.coverage = false; break;
      default: break;
    }
  }
  return args;
}

async function run(settings) {
  const chromePath = findChrome(settings.chrome);
  const port = 9330 + Math.floor(Math.random() * 200);
  const chrome = await launchBrowser(settings, chromePath, port);
  let cdp = null;
  const metrics = {
    ok: false,
    chrome: chromePath,
    gpuRequested: settings.gpu,
    density: settings.density,
    errors: []
  };
  try {
    const wsUrl = await browserWebSocket(port);
    cdp = await Cdp.connect(wsUrl);
    metrics.readyMs = await openViewer(settings, cdp);

    metrics.gl = await cdp.evaluate(`(() => {
      const gl = window.__C3D_VIEWER.renderer.getContext();
      const debug = gl.getExtension('WEBGL_debug_renderer_info');
      return {
        vendor: debug ? gl.getParameter(debug.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR),
        renderer: debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
        version: gl.getParameter(gl.VERSION),
        maxTexture: gl.getParameter(gl.MAX_TEXTURE_SIZE)
      };
    })()`);

    if (Number.isFinite(settings.density) && settings.density > 0) {
      metrics.densityResult = await cdp.evaluate(`(() => {
        const started = performance.now();
        const ok = window.__C3D_VIEWER.setDensity(${settings.density});
        return { ok, ms: Math.round(performance.now() - started) };
      })()`);
      metrics.transformMs = metrics.densityResult?.ms ?? null;
    }
    if (Number.isFinite(settings.frame) && settings.frame > 0) {
      await cdp.evaluate(`window.__C3D_VIEWER.setFrame(${settings.frame})`);
    }
    metrics.counts = await cdp.evaluate('window.__C3D_VIEWER.counts');
    metrics.surface = await cdp.evaluate('window.__C3D_VIEWER.surface');

    await sleep(settings.settle);

    metrics.fps = await cdp.evaluate(
      `(() => new Promise((resolve) => {
        let frames = 0;
        const started = performance.now();
        const step = () => {
          frames += 1;
          const elapsed = performance.now() - started;
          if (elapsed < ${settings.measure}) requestAnimationFrame(step);
          else resolve(Math.round((frames * 1000) / elapsed * 10) / 10);
        };
        requestAnimationFrame(step);
      }))()`,
      { awaitPromise: true }
    );
    metrics.fpsSmooth = await cdp.evaluate('window.__C3D_VIEWER.fps');
    metrics.counts = await cdp.evaluate('window.__C3D_VIEWER.counts');
    metrics.surface = await cdp.evaluate('window.__C3D_VIEWER.surface');
    metrics.memory = await cdp.evaluate(
      `(() => {
        const info = performance.memory ? {
          usedJSHeapMB: Math.round(performance.memory.usedJSHeapSize / 1048576),
          totalJSHeapMB: Math.round(performance.memory.totalJSHeapSize / 1048576)
        } : null;
        return info;
      })()`
    );

    if (settings.coverage) {
      metrics.coverage = await cdp.evaluate(`(() => {
        const viewer = window.__C3D_VIEWER;
        const renderer = viewer.renderer;
        const gl = renderer.getContext();
        renderer.render(viewer.scene, viewer.camera);
        const width = gl.drawingBufferWidth;
        const height = gl.drawingBufferHeight;
        const pixels = new Uint8Array(width * height * 4);
        gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
        let lit = 0;
        let minX = width;
        let maxX = -1;
        let minY = height;
        let maxY = -1;
        const rowLit = new Uint32Array(height);
        const rowFirst = new Int32Array(height).fill(-1);
        const rowLast = new Int32Array(height).fill(-1);
        for (let y = 0; y < height; y += 1) {
          for (let x = 0; x < width; x += 1) {
            const o = (y * width + x) * 4;
            if (pixels[o] + pixels[o + 1] + pixels[o + 2] <= 30) continue;
            lit += 1;
            rowLit[y] += 1;
            if (rowFirst[y] < 0) rowFirst[y] = x;
            rowLast[y] = x;
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
        if (lit === 0) return { lit: 0 };
        let maxGap = 0;
        let gapsOver4 = 0;
        let rowsWithContent = 0;
        for (let y = 0; y < height; y += 1) {
          if (rowLit[y] < 2) continue;
          rowsWithContent += 1;
          let run = 0;
          let biggest = 0;
          for (let x = rowFirst[y]; x <= rowLast[y]; x += 1) {
            const o = (y * width + x) * 4;
            if (pixels[o] + pixels[o + 1] + pixels[o + 2] <= 30) {
              run += 1;
              if (run > biggest) biggest = run;
            } else {
              run = 0;
            }
          }
          if (biggest > maxGap) maxGap = biggest;
          if (biggest > 4) gapsOver4 += 1;
        }
        const box = (maxX - minX + 1) * (maxY - minY + 1);
        return {
          width,
          height,
          lit,
          bbox: [minX, minY, maxX, maxY],
          coveragePct: Math.round((lit / box) * 1000) / 10,
          rowMaxGapPx: maxGap,
          rowsWithGapsOver4: gapsOver4,
          rowsWithContent
        };
      })()`);
    }

    if (settings.out) {
      const shot = await cdp.send('Page.captureScreenshot', {
        format: 'png',
        captureBeyondViewport: false
      });
      writeFileSync(settings.out, Buffer.from(shot.data, 'base64'));
      metrics.screenshot = settings.out;
    }
    metrics.elementCount = await cdp.evaluate(
      'window.__C3D_VIEWER.geometry.index ? window.__C3D_VIEWER.geometry.index.count : 0'
    );
    metrics.ok = metrics.counts.points > 0;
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
if (settings.out) settings.out = settings.out.replace(/\\/g, '/');

const metrics = await run(settings);
const text = JSON.stringify(metrics, null, 2);
if (settings.json) writeFileSync(settings.json, text, 'utf-8');
console.log(text);
process.exit(metrics.ok ? 0 : 1);
