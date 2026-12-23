// Drive the chat page in headless Chrome at 390x844, send one prompt, wait
// for the streamed reply, and save a screenshot + JSON proof.
//
// Usage:
//   node tools/boot-ai/tests/browser_chat.mjs <url> <screenshot.png> <result.json> [prompt]
// Set CHROME to the Chrome/Chromium executable if it is not in the default
// Windows/Linux location.
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const [url, shotPath, resultPath, promptArg] = process.argv.slice(2);
if (!url || !shotPath || !resultPath) {
  console.error("usage: node browser_chat.mjs <url> <screenshot.png> <result.json> [prompt]");
  process.exit(2);
}
const prompt = promptArg || "In two short sentences, greet someone using a local AI on a phone.";
const chrome = process.env.CHROME || [
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
  "google-chrome",
  "chromium",
  "chromium-browser",
].find((p) => p.includes(":\\") ? fs.existsSync(p) : true);

const port = 9333;
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "bootai-chrome-"));
const chromeArgs = [
  "--headless=new",
  "--disable-gpu",
  "--hide-scrollbars",
  "--no-first-run",
  "--no-default-browser-check",
  "--disable-extensions",
  "--disable-background-networking",
  "--remote-debugging-port=" + port,
  "--remote-allow-origins=*",
  "--user-data-dir=" + profile,
  "--window-size=390,844",
  "about:blank",
];
const child = spawn(chrome, chromeArgs, { stdio: ["ignore", "pipe", "pipe"] });
let chromeErr = "";
child.stderr.on("data", (d) => { chromeErr += d.toString(); });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function getTarget() {
  for (let i = 0; i < 100; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${port}/json/list`);
      const list = await r.json();
      const page = list.find((t) => t.type === "page" && t.webSocketDebuggerUrl);
      if (page) return page;
    } catch (_) {}
    await sleep(150);
  }
  throw new Error("Chrome did not open the debug port. " + chromeErr.slice(-400));
}

function connect(wsUrl) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(wsUrl);
    let seq = 0;
    const pending = new Map();
    const listeners = [];
    ws.addEventListener("open", () => resolve({
      send(method, params = {}) {
        const id = ++seq;
        ws.send(JSON.stringify({ id, method, params }));
        return new Promise((res, rej) => pending.set(id, { res, rej }));
      },
      on(fn) { listeners.push(fn); },
      close() { try { ws.close(); } catch (_) {} },
    }));
    ws.addEventListener("error", (e) => reject(new Error("ws error: " + (e.message || "unknown"))));
    ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(ev.data.toString());
      if (msg.id && pending.has(msg.id)) {
        const { res, rej } = pending.get(msg.id);
        pending.delete(msg.id);
        if (msg.error) rej(new Error(msg.error.message || JSON.stringify(msg.error)));
        else res(msg.result);
      } else {
        for (const fn of listeners) fn(msg);
      }
    });
  });
}

async function evaluate(cdp, expression) {
  const r = await cdp.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.text || "evaluate failed");
  return r.result ? r.result.value : undefined;
}

let code = 1;
try {
  const target = await getTarget();
  const cdp = await connect(target.webSocketDebuggerUrl);
  const requests = [];
  cdPOn: {
    cdp.on((msg) => {
      if (msg.method === "Network.requestWillBeSent") requests.push(msg.params.request.url);
    });
  }
  await cdp.send("Page.enable");
  await cdp.send("Runtime.enable");
  await cdp.send("Network.enable");
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: 390, height: 844, deviceScaleFactor: 1, mobile: true,
  });
  await cdp.send("Page.navigate", { url });
  for (let i = 0; i < 100; i++) {
    const ready = await evaluate(cdp, "document.readyState === 'complete' && !!document.getElementById('text')");
    if (ready) break;
    await sleep(100);
  }
  // Wait for the page to report the model ready.
  let statusText = "";
  for (let i = 0; i < 50; i++) {
    statusText = await evaluate(cdp, "document.getElementById('status').textContent");
    if (statusText && statusText.includes("ready")) break;
    await sleep(200);
  }
  const viewport = await evaluate(cdp, "({w: window.innerWidth, h: window.innerHeight, dpr: window.devicePixelRatio})");
  await evaluate(cdp, `(() => {
    const t = document.getElementById('text');
    t.value = ${JSON.stringify(prompt)};
    document.getElementById('composer').requestSubmit();
    return true;
  })()`);

  const snapshots = [];
  const runStates = [];
  let lastRunState = "";
  let reply = "";
  let done = false;
  for (let i = 0; i < 600; i++) {
    const st = await evaluate(cdp, `(() => {
      const bubbles = [...document.querySelectorAll('.msg.assistant')];
      const last = bubbles[bubbles.length - 1];
      const rs = document.querySelector('.msg.run-state');
      return {
        reply: last ? last.textContent : '',
        busy: document.getElementById('send').classList.contains('stop'),
        status: document.getElementById('status').textContent,
        run: rs ? rs.textContent : '',
      };
    })()`);
    if (st.run && st.run !== lastRunState) {
      lastRunState = st.run;
      runStates.push({ t_ms: i * 200, text: st.run });
    }
    if (st.reply && st.reply !== reply) {
      reply = st.reply;
      snapshots.push({ t_ms: i * 200, chars: reply.length, text: reply.slice(0, 80) });
    }
    if (!st.busy && reply) { done = true; break; }
    await sleep(200);
  }
  if (!done) throw new Error("Reply did not finish. Last text: " + reply.slice(0, 200));
  await sleep(300);
  const finalText = await evaluate(cdp, "document.getElementById('chat').innerText");
  const pageTitle = await evaluate(cdp, "document.title");
  const shot = await cdp.send("Page.captureScreenshot", { format: "png", fromSurface: true });
  fs.writeFileSync(shotPath, Buffer.from(shot.data, "base64"));
  fs.writeFileSync(resultPath, JSON.stringify({
    url, prompt, reply, done, viewport, page_title: pageTitle,
    status_text: statusText, stream_snapshots: snapshots, run_states: runStates,
    requests, screenshot: path.basename(shotPath), final_text: finalText,
  }, null, 2) + "\n");
  await cdp.send("Browser.close").catch(() => {});
  cdp.close();
  console.log("ok: reply chars=" + reply.length + " snapshots=" + snapshots.length + " requests=" + requests.length);
  console.log("reply: " + reply.replace(/\s+/g, " ").slice(0, 300));
  console.log("screenshot: " + shotPath);
  code = 0;
} catch (err) {
  console.error("FAILED: " + (err && err.stack ? err.stack : err));
  console.error("chrome stderr tail: " + chromeErr.slice(-500));
} finally {
  try { child.kill(); } catch (_) {}
  await sleep(300);
  try { fs.rmSync(profile, { recursive: true, force: true }); } catch (_) {}
  process.exit(code);
}
