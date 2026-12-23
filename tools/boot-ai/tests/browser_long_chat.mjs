// Drive the chat page in headless Chrome through two turns of a long
// conversation (page keeps history, so turn 2 sends turn 1 + reply + turn 2).
// After each reply the script runs SAMPLE_CMD (if set) and prints its output.
//
// Usage:
//   SAMPLE_CMD='ssh ...' node browser_long_chat.mjs <url> <turn1_sentences> <turn2_sentences> <result.json> [screenshot.png]
// Set CHROME to the Chrome/Chromium executable if it is not in the default
// Windows/Linux location.
import { spawn, execSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const [url, n1Arg, n2Arg, resultPath, shotPath] = process.argv.slice(2);
if (!url || !n1Arg || !n2Arg || !resultPath) {
  console.error("usage: node browser_long_chat.mjs <url> <turn1_sentences> <turn2_sentences> <result.json> [screenshot.png]");
  process.exit(2);
}
const n1 = Number(n1Arg), n2 = Number(n2Arg);
const sentences = [
  "The phone runs a local model with no internet and serves one chat at a time.",
  "Memory is tight on the device, so the expert pager keeps a small cache in RAM.",
  "Long conversations grow the context and the KV cache, which can push memory low.",
  "Watch the available memory, the swap used, and the low memory killer after each turn.",
  "The quick brown fox jumps over the lazy dog while the hotspot stays up.",
  "Every reply streams to the page over the local Wi-Fi link in small pieces.",
  "The boot script starts the model, the proxy, and the hotspot after every reboot.",
  "A watchdog checks the model server every thirty seconds and restarts it if it dies.",
];
function makePrompt(n) {
  const lines = [];
  for (let i = 0; i < n; i++) lines.push(sentences[i % sentences.length]);
  return "Here is some text. Reply with exactly one word: OK.\n\n" + lines.join(" ");
}
const prompts = [makePrompt(n1), makePrompt(n2)];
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
const child = spawn(chrome, [
  "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
  "--no-default-browser-check", "--disable-extensions", "--disable-background-networking",
  "--remote-debugging-port=" + port, "--remote-allow-origins=*",
  "--user-data-dir=" + profile, "--window-size=390,844", "about:blank",
], { stdio: ["ignore", "pipe", "pipe"] });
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
    ws.addEventListener("open", () => resolve({
      send(method, params = {}) {
        const id = ++seq;
        ws.send(JSON.stringify({ id, method, params }));
        return new Promise((res, rej) => pending.set(id, { res, rej }));
      },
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
  await cdp.send("Page.enable");
  await cdp.send("Runtime.enable");
  await cdp.send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  await cdp.send("Page.navigate", { url });
  for (let i = 0; i < 100; i++) {
    if (await evaluate(cdp, "document.readyState === 'complete' && !!document.getElementById('text')")) break;
    await sleep(100);
  }
  for (let i = 0; i < 50; i++) {
    const s = await evaluate(cdp, "document.getElementById('status').textContent");
    if (s && s.includes("ready")) break;
    await sleep(200);
  }
  const turns = [];
  for (let t = 0; t < 2; t++) {
    const prompt = prompts[t];
    const startMs = Date.now();
    await evaluate(cdp, `(() => {
      const el = document.getElementById('text');
      el.value = ${JSON.stringify(prompt)};
      document.getElementById('composer').requestSubmit();
      return true;
    })()`);
    let reply = "";
    let done = false;
    const runStates = [];
    let lastRun = "";
    for (let i = 0; i < 7200; i++) {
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
      if (st.run && st.run !== lastRun) { lastRun = st.run; runStates.push({ t_ms: i * 250, text: st.run }); }
      if (st.reply) reply = st.reply;
      if (!st.busy && reply) { done = true; break; }
      await sleep(250);
    }
    if (!done) throw new Error(`Turn ${t + 1} did not finish. Last text: ` + reply.slice(0, 200));
    const seconds = Math.round((Date.now() - startMs) / 1000);
    let sample = "";
    if (process.env.SAMPLE_CMD) {
      try { sample = execSync(process.env.SAMPLE_CMD, { encoding: "utf8", timeout: 30000 }).trim(); }
      catch (e) { sample = "SAMPLE_CMD failed: " + (e.message || e); }
    }
    turns.push({ turn: t + 1, prompt_chars: prompt.length, reply: reply.slice(0, 200), seconds, sample, run_states: runStates });
    console.log(`turn ${t + 1}: chars=${prompt.length} seconds=${seconds} reply=${JSON.stringify(reply.slice(0, 80))}`);
    console.log("SAMPLE after turn " + (t + 1) + ":\n" + sample);
  }
  if (shotPath) {
    const shot = await cdp.send("Page.captureScreenshot", { format: "png", fromSurface: true });
    fs.writeFileSync(shotPath, Buffer.from(shot.data, "base64"));
  }
  fs.writeFileSync(resultPath, JSON.stringify({ url, turns, screenshot: shotPath || null }, null, 2) + "\n");
  await cdp.send("Browser.close").catch(() => {});
  cdp.close();
  console.log("ok: two turns done");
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
