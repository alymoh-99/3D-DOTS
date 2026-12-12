/**
 * Shared headless-Chrome plumbing for the repository's viewer probes.
 *
 * Chrome is driven over the DevTools protocol with a plain WebSocket, so the
 * tools need no npm dependencies and no Playwright/Puppeteer install.
 */

import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

export const CHROME_CANDIDATES = [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
];

export function findChrome(explicit) {
  if (explicit && existsSync(explicit)) return explicit;
  for (const candidate of CHROME_CANDIDATES) {
    if (existsSync(candidate)) return candidate;
  }
  throw new Error('no Chrome/Edge binary found; pass --chrome <path>');
}

export const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export class Cdp {
  constructor(ws) {
    this.ws = ws;
    this.nextId = 1;
    this.pending = new Map();
    this.sessionId = null;
    ws.addEventListener('message', (event) => {
      let message;
      try {
        message = JSON.parse(event.data);
      } catch {
        return;
      }
      if (message.id && this.pending.has(message.id)) {
        const { resolve, reject } = this.pending.get(message.id);
        this.pending.delete(message.id);
        if (message.error) reject(new Error(message.error.message));
        else resolve(message.result);
      }
    });
    ws.addEventListener('close', () => {
      for (const { reject } of this.pending.values()) {
        reject(new Error('devtools socket closed'));
      }
      this.pending.clear();
    });
  }

  static async connect(url, timeoutMs = 15000) {
    const started = Date.now();
    for (;;) {
      try {
        const ws = new WebSocket(url);
        await new Promise((resolve, reject) => {
          ws.addEventListener('open', resolve, { once: true });
          ws.addEventListener('error', reject, { once: true });
        });
        return new Cdp(ws);
      } catch (error) {
        if (Date.now() - started > timeoutMs) throw error;
        await sleep(200);
      }
    }
  }

  send(method, params = {}, useSession = true) {
    const id = this.nextId++;
    const payload = { id, method, params };
    if (useSession && this.sessionId) payload.sessionId = this.sessionId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify(payload));
      setTimeout(() => {
        if (this.pending.has(id)) {
          this.pending.delete(id);
          reject(new Error(`devtools timeout: ${method}`));
        }
      }, 120000);
    });
  }

  async evaluate(expression, { awaitPromise = false } = {}) {
    const result = await this.send('Runtime.evaluate', {
      expression,
      returnByValue: true,
      awaitPromise
    });
    if (result.exceptionDetails) {
      throw new Error(
        result.exceptionDetails.exception?.description ||
        result.exceptionDetails.text ||
        'evaluation failed'
      );
    }
    return result.result?.value;
  }
}

export async function launchBrowser(settings, chromePath, port) {
  const profileDir = mkdtempSync(join(tmpdir(), '3ddots-probe-'));
  const args = [
    '--headless=new',
    `--remote-debugging-port=${port}`,
    `--user-data-dir=${profileDir}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-extensions',
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows',
    '--mute-audio',
    '--hide-scrollbars',
    '--force-device-scale-factor=1',
    `--window-size=${settings.width},${settings.height}`,
    'about:blank'
  ];
  if (settings.gpu) {
    args.push(
      '--enable-gpu',
      '--ignore-gpu-blocklist',
      '--enable-webgl',
      '--use-angle=d3d11',
      '--enable-unsafe-swiftshader'
    );
  } else {
    args.push('--disable-gpu', '--enable-unsafe-swiftshader');
  }
  return spawn(chromePath, args, {
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true
  });
}

export async function browserWebSocket(port) {
  const started = Date.now();
  for (;;) {
    try {
      const response = await fetch(`http://127.0.0.1:${port}/json/version`);
      const body = await response.json();
      if (body.webSocketDebuggerUrl) return body.webSocketDebuggerUrl;
    } catch {
      // Chrome is still starting.
    }
    if (Date.now() - started > 20000) {
      throw new Error('devtools endpoint did not come up');
    }
    await sleep(150);
  }
}

/** Attach a fresh tab to *url* and wait for ``window.__C3D_READY``. */
export async function openViewer(settings, cdp) {
  const { targetId } = await cdp.send('Target.createTarget', { url: settings.url }, false);
  const attached = await cdp.send(
    'Target.attachToTarget',
    { targetId, flatten: true },
    false
  );
  cdp.sessionId = attached.sessionId;
  await cdp.send('Runtime.enable');
  await cdp.send('Page.enable');

  const readyStarted = Date.now();
  let ready = false;
  while (Date.now() - readyStarted < settings.timeout) {
    try {
      ready = await cdp.evaluate('Boolean(window.__C3D_READY)');
    } catch {
      // Page is still navigating.
    }
    if (ready) break;
    await sleep(250);
  }
  if (!ready) {
    const detail = await cdp
      .evaluate(
        'document.getElementById("fallback") && !document.getElementById("fallback").hidden ? "fallback shown" : "not ready"'
      )
      .catch(() => 'not ready');
    throw new Error(`viewer did not become ready (${detail})`);
  }
  return Date.now() - readyStarted;
}
