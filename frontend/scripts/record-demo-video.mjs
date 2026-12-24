// Records the VisionForge demo video from a running `visionforge gui`.
//
// Driven by scripts/record_demo_video.py, which starts the server in a throwaway
// work folder, builds the small dataset and turns the frames this script saves
// into the MP4 and the GIF. Uses the Chrome already installed on the machine
// (channel "chrome"), as the e2e suite does; set VF_DEMO_CHANNEL="" for
// Playwright's chromium.
//
//   node scripts/record-demo-video.mjs --base-url http://127.0.0.1:PORT \
//        --out DIR --dataset FOLDER --gradcam-dir FOLDER
//
// The story is one idea, "from the click to the compared result":
//   1. the Data step with the dataset already loaded (also the thumbnail);
//   2. a model, and the replicates strategy with several seeds;
//   3. train: the curves draw themselves (the wait is sped up in the edit);
//   4. the replicate set: mean and 95% confidence interval over the seeds;
//   5. Grad-CAM on images of one of those runs; the last frame holds.
//
// It films stop-motion: every frame is a real screenshot of the real GUI, saved
// with how long it stays on screen in the video. Moves and scrolls take one frame
// per step; waits for the training are filmed live and sped up. `frames.json`
// lists the frames in order; the Python side encodes them. (Playwright's own
// recordVideo is not used: it needs a Playwright ffmpeg build that this machine
// does not have, and its screencast is softer than these frames.)
import { chromium, expect } from "@playwright/test";
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";

const { values } = parseArgs({
  allowNegative: true, // --no-captions
  options: {
    "base-url": { type: "string" },
    out: { type: "string" },
    dataset: { type: "string" },
    "gradcam-dir": { type: "string" },
    epochs: { type: "string", default: "6" },
    seeds: { type: "string", default: "5" },
    // Layout size in CSS pixels. The frames are --frame-width wide (1920) because
    // the device scale factor is frame-width / width (1.5 at 1280x720). A narrower
    // layout is the same as zooming the page in, but the training sheet is taller
    // than 600 px and is clipped by a window shorter than 720 px.
    viewport: { type: "string", default: "1280x720" },
    "frame-width": { type: "string", default: "1920" },
    captions: { type: "boolean", default: true },
    // Development: reuse the replicate set the history already holds instead of
    // training, to rehearse the last scenes without the GPU.
    "no-train": { type: "boolean", default: false },
    // Stop after this scene (1 to 5), for rehearsals.
    "until-scene": { type: "string", default: "5" },
  },
});
const baseURL = values["base-url"];
const outDir = values.out;
const dataset = values.dataset;
const gradcamDir = values["gradcam-dir"];
if (!baseURL || !outDir || !dataset || !gradcamDir) {
  console.error("usage: record-demo-video.mjs --base-url URL --out DIR --dataset FOLDER --gradcam-dir FOLDER");
  process.exit(2);
}
const [VW, VH] = values.viewport.split("x").map(Number);
const FRAME_W = Number(values["frame-width"]);
const SCALE = FRAME_W / VW;
const untilScene = Number(values["until-scene"]);
const channel = process.env.VF_DEMO_CHANNEL ?? "chrome";

const framesDir = path.join(outDir, "frames");
mkdirSync(framesDir, { recursive: true });

// Fixed pauses (ms of video time): the viewer has to follow each action.
const STEP_MS = 40; // one frame of a move or a scroll
const PAUSE_MS = 320; // after an action, before the next
const READ_MS = 700; // when there is something to read
const TRAIN_SPEED = 20; // the training wait is played this many times faster

const frames = [];
// Where each scene ends, and the frames that show each scene best (the stills the
// Python side saves as PNG).
const sceneMarks = {};
const stills = {};
let page;

async function shot(durMs) {
  const name = `${String(frames.length).padStart(5, "0")}.jpg`;
  await page.screenshot({ path: path.join(framesDir, name), type: "jpeg", quality: 93 });
  frames.push({ file: name, dur: durMs });
}

/** Films `ms` of real time, sped up by `speed`; stops early when `until()` is true. */
async function live(ms, speed = 1, until = null, before = null) {
  const t0 = Date.now();
  let last = t0;
  while (Date.now() - t0 < ms) {
    if (until && (await until())) break;
    if (before) await before();
    await shot(0);
    const now = Date.now();
    frames[frames.length - 1].dur = (now - last) / speed;
    last = now;
  }
}

const ease = (u) => (u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2);
let mouse = { x: VW * 0.5, y: VH * 0.5 };

async function glide(x1, y1, ms = 330) {
  const n = Math.max(3, Math.round(ms / STEP_MS));
  const { x: x0, y: y0 } = mouse;
  for (let i = 1; i <= n; i += 1) {
    const u = ease(i / n);
    await page.mouse.move(x0 + (x1 - x0) * u, y0 + (y1 - y0) * u);
    await shot(STEP_MS);
  }
  mouse = { x: x1, y: y1 };
}

/** Moves the visible cursor to the element, clicks, and shows the result. */
async function click(locator, { pause = PAUSE_MS, travel = 330 } = {}) {
  await locator.waitFor();
  // Out of the safe band (under the header or behind the bottom bar): scroll first.
  let box = await locator.boundingBox();
  if (box && (box.y + box.height > VH - 110 || box.y < 40) && !(await inFixedLayer(locator))) {
    await scrollTo(locator, { top: 170, ms: 360 });
    box = await locator.boundingBox();
  }
  if (!box) throw new Error("element has no box");
  if (box.y + box.height / 2 > VH - 6) {
    // Clipped by the window: no visible travel, but the click still has to happen.
    await locator.click();
    await shot(pause);
    return;
  }
  await glide(box.x + Math.min(box.width * 0.5, 80), box.y + box.height * 0.5, travel);
  await page.mouse.down();
  await page.evaluate(() => window.__vfRipple?.());
  await shot(STEP_MS * 2);
  await page.mouse.up();
  await shot(STEP_MS * 2);
  await shot(pause);
}

/** True inside a dialog (the training sheet, the history), which has its own scroll. */
const inFixedLayer = (locator) =>
  locator.evaluate((el) => {
    for (let n = el; n && n !== document.body; n = n.parentElement) {
      if (getComputedStyle(n).position === "fixed" && !n.id.startsWith("vf-demo")) return true;
    }
    return false;
  });

/** Scrolls the nearest scrollable ancestor of `locator` so it sits `top` px under the container's top. */
async function scrollTo(locator, { top = 24, ms = 600 } = {}) {
  const handle = await locator.elementHandle();
  const plan = await handle.evaluate((el, top) => {
    let c = el.parentElement;
    while (c && c !== document.body && c !== document.documentElement) {
      const o = getComputedStyle(c).overflowY;
      if ((o === "auto" || o === "scroll") && c.scrollHeight > c.clientHeight + 1) break;
      c = c.parentElement;
    }
    const root = !c || c === document.body || c === document.documentElement;
    const box = root ? document.scrollingElement : c;
    const top0 = root ? 0 : c.getBoundingClientRect().top;
    const delta = el.getBoundingClientRect().top - top0 - top;
    window.__vfScroll = box;
    return { from: box.scrollTop, to: Math.max(0, box.scrollTop + delta) };
  }, top);
  const n = Math.max(2, Math.round(ms / STEP_MS));
  for (let i = 1; i <= n; i += 1) {
    const v = plan.from + (plan.to - plan.from) * ease(i / n);
    await page.evaluate((y) => window.__vfScroll.scrollTo({ top: y, behavior: "instant" }), v);
    await shot(STEP_MS);
  }
}

async function caption(text, where = "bottom") {
  if (!values.captions) return;
  await page.evaluate(([t, w]) => window.__vfCaption?.(t, w), [text, where]);
}

// The cursor and the caption are drawn into the page, so the screenshots carry them.
// The GUI's CSP blocks <style> elements, so everything is set through the CSSOM.
const overlay = (k) => {
  const css = (el, rules) => Object.assign(el.style, rules);
  const cursor = document.createElement("div");
  css(cursor, {
    position: "fixed", left: "0", top: "0", width: "26px", height: "26px", zIndex: "2147483647",
    pointerEvents: "none", transform: "translate(-100px,-100px)", filter: "drop-shadow(0 2px 3px rgba(0,0,0,.35))",
  });
  cursor.innerHTML =
    '<svg viewBox="0 0 24 24" width="26" height="26"><path d="M3 2l7.5 19 2.6-7.9L21 10.6z" fill="#111" stroke="#fff" stroke-width="1.6" stroke-linejoin="round"/></svg>';
  const ripple = document.createElement("div");
  css(ripple, {
    position: "fixed", zIndex: "2147483646", pointerEvents: "none", width: "14px", height: "14px",
    margin: "-7px 0 0 -7px", borderRadius: "50%", border: "3px solid #e11d48", opacity: "0",
  });
  const cap = document.createElement("div");
  css(cap, {
    position: "fixed", left: "50%", zIndex: "2147483645", pointerEvents: "none", transform: "translateX(-50%)",
    maxWidth: "86vw", padding: `${Math.round(9 * k)}px ${Math.round(20 * k)}px`, borderRadius: "999px", background: "rgba(17,24,39,.93)", color: "#fff",
    font: `600 ${Math.round(19 * k)}px/1.25 system-ui,Segoe UI,sans-serif`, letterSpacing: ".01em", textAlign: "center",
    boxShadow: "0 6px 24px rgba(0,0,0,.25)", opacity: "0", transition: "opacity .25s", whiteSpace: "nowrap",
  });
  let x = -100;
  let y = -100;
  addEventListener("mousemove", (e) => {
    x = e.clientX;
    y = e.clientY;
    cursor.style.transform = `translate(${x}px,${y}px)`;
  }, true);
  window.__vfHideCursor = () => {
    cursor.style.display = "none";
  };
  window.__vfRipple = () => {
    css(ripple, { left: `${x + 3}px`, top: `${y + 3}px` });
    ripple.animate(
      [{ opacity: 0.9, transform: "scale(.6)" }, { opacity: 0, transform: "scale(3.2)" }],
      { duration: 500, easing: "ease-out" },
    );
  };
  window.__vfCaption = (text, where) => {
    if (!text) {
      cap.style.opacity = "0";
      return;
    }
    cap.textContent = text;
    css(cap, where === "top" ? { top: "14px", bottom: "auto" } : { top: "auto", bottom: "98px" });
    cap.style.opacity = "1";
  };
  const attach = () => document.documentElement.append(cursor, ripple, cap);
  if (document.documentElement) attach();
  else addEventListener("DOMContentLoaded", attach);
};

const browser = await chromium.launch({ channel: channel || undefined, args: ["--disable-gpu"] });
const context = await browser.newContext({
  viewport: { width: VW, height: VH },
  deviceScaleFactor: SCALE,
  baseURL,
  // The GUI follows the browser's language: English for the video.
  locale: "en-US",
});
page = await context.newPage();
page.setDefaultTimeout(30_000);
await page.addInitScript(() => localStorage.setItem("vf.tour.seen", "1"));
await page.addInitScript(overlay, VW / 1024);

const nav = () => page.getByRole("navigation", { name: /configuration steps/i });
const step = (label) => nav().getByRole("button", { name: label });
const sheet = page.locator("[data-tour='training-sheet']");
const history = page.getByTestId("history-overlay");

// ---- Setup, not filmed: enter, load the dataset, set the epochs. ----
await page.goto("/");
const nameField = page.getByRole("textbox", { name: "Your name" });
await expect(async () => {
  if (await nameField.isVisible()) {
    await nameField.fill("Demo", { timeout: 1_000 });
    await page.getByRole("button", { name: /Enter/ }).click({ timeout: 1_000 });
  }
  await expect(page.getByLabel("Dataset base folder", { exact: true }).first()).toBeVisible({ timeout: 1_000 });
}).toPass({ timeout: 60_000 });
// The greeting that fills the screen on every load fades out in about four seconds.
await page.waitForTimeout(5_000);
await page.getByLabel("Dataset base folder", { exact: true }).first().fill(dataset);
await expect(page.getByText(/Splits detected/)).toBeVisible();
await step("Training").click();
const epochs = page.getByLabel("Epochs", { exact: true }).first();
await epochs.fill(values.epochs);
await epochs.press("Enter");
await expect(page.getByLabel("Epochs", { exact: true }).first()).toHaveValue(values.epochs);
if (values.seeds !== "5") {
  // Rehearsals only: another number of seeds, set here so the filmed click on
  // "Replicates" finds it already typed.
  await step("Strategy").click();
  await page.getByRole("button", { name: "Replicates", exact: true }).click();
  const count = page.getByLabel("Replicates", { exact: true }).first();
  await count.fill(values.seeds);
  await count.press("Enter");
  await expect(count).toHaveValue(values.seeds);
}
await step("Data").click();
await expect(step("Data")).toHaveAttribute("aria-current", "step");
// The window scrolls so the dataset sits under the title: what the viewer reads.
await page.evaluate(() => document.fonts.ready);
await page.waitForTimeout(1_200);
await page.mouse.move(VW * 0.62, VH * 0.42);
mouse = { x: VW * 0.62, y: VH * 0.42 };
await page.evaluate(() => document.scrollingElement.scrollTo({ top: 0, behavior: "instant" }));

// ---- Scene 1: the dataset is loaded; this frame is the thumbnail. ----
// The window is scrolled so the dataset (path, splits found) sits under the title
// and above the bottom bar: the first frame shows the loaded data in the interface.
const t0 = Date.now();
const SCROLL_DATA = Math.round(215 * (VW / 1024));
await page.evaluate((y) => document.scrollingElement.scrollTo({ top: y, behavior: "instant" }), SCROLL_DATA);
await page.waitForTimeout(400);
await caption("VisionForge · Flowers-102, 20 classes", "top");
await page.waitForTimeout(500); // the caption fades in: the first frame must have it whole
await shot(2000);
stills.dataset = frames.length - 1;

/** A neat click target: the first button whose whole text is `text`. */
const buttonText = (text) => page.locator("button", { hasText: new RegExp(`^\s*${text}\s*$`) });

async function scene2() {
  // Scroll to the step content, then pick a model and the replicates strategy.
  await scrollTo(page.getByText("Step 1 of 6", { exact: false }).first(), { top: 40, ms: 440 });
  await caption("Pick a model", "top");
  await click(step("Model"), { pause: 200 });
  await click(buttonText("resnet18").first(), { pause: 420 });
  await click(buttonText("resnet18").last(), { pause: 200 });
  await click(step("Strategy"), { pause: 200 });
  await caption(`Replicates · ${values.seeds} seeds`, "top");
  await click(page.getByRole("button", { name: "Replicates", exact: true }), { pause: PAUSE_MS });
  await shot(READ_MS);
  stills.strategy = frames.length - 1;
}

async function scene3() {
  await caption("Train", "top");
  await click(step("Review"), { pause: 300 });
  await click(page.locator("[data-tour='train']"), { pause: 0 });
  await sheet.waitFor();
  // The sheet is taller than the window: keep it scrolled to its top (title, progress, curves).
  const top = () =>
    sheet.evaluate((el) => {
      for (let n = el; n; n = n.parentElement) if (n.scrollHeight > n.clientHeight + 1 && n.scrollTop > 0) n.scrollTop = 0;
    });
  await caption("");
  await live(600, 1, null, top);
  await click(sheet.getByRole("tab", { name: "Results" }), { pause: 0 });
  await caption(`${values.seeds} seeds trained live · sped up ${TRAIN_SPEED}x`, "bottom");
  const done = () => sheet.getByText("training complete", { exact: true }).isVisible();
  // The wait is real, filmed as it happens and played faster (the edit).
  const trainFrom = frames.length;
  const trainT0 = Date.now();
  await live(300_000, TRAIN_SPEED, done, top);
  console.log(`training: ${((Date.now() - trainT0) / 1000).toFixed(0)} s on screen`);
  stills.training = Math.round(trainFrom + (frames.length - trainFrom) * 0.7);
  await top();
  await caption("");
  await shot(500);
}

async function scene4() {
  if (!values["no-train"]) {
    await click(sheet.getByRole("button", { name: /View results/ }), { pause: 500 });
  } else {
    await click(page.locator("[data-tour='history']"), { pause: 500 });
    await click(history.getByText(/_rep$/).first(), { pause: 600 });
  }
  await expect(history.getByText("Aggregate per metric")).toBeVisible();
  await caption("Mean ± 95% confidence interval", "top");
  await scrollTo(history.getByText("Aggregate per metric"), { top: 10, ms: 600 });
  await shot(2000);
  stills.comparison = frames.length - 1;
  await scrollTo(history.getByText("Seeds", { exact: true }).first(), { top: 10, ms: 440 });
  await shot(800);
}

async function scene5() {
  await caption("Grad-CAM: where the model looks", "top");
  await click(history.locator("tr", { hasText: /^\s*42/ }).getByText(/^open$/i), { pause: 500 });
  await expect(history.getByRole("button", { name: "Grad-CAM" })).toBeVisible();
  await scrollTo(history.getByRole("button", { name: "Grad-CAM" }), { top: 120, ms: 440 });
  await click(history.getByRole("button", { name: "Grad-CAM" }), { pause: 300 });
  const folder = history.getByPlaceholder(/datasets\/samples/);
  await click(folder, { pause: 100 });
  await folder.fill(gradcamDir);
  await shot(120);
  await click(history.getByRole("button", { name: /Generate Grad-CAM/i }), { pause: 300 });
  const maps = history.getByText(/maps generated/);
  await live(60_000, 8, () => maps.isVisible());
  await scrollTo(maps, { top: 20, ms: 440 });
  await glide(VW * 0.97, VH * 0.45, 220);
  await page.evaluate(() => window.__vfHideCursor?.());
  await caption("");
  await shot(2000);
  stills.gradcam = frames.length - 1;
}

const videoSeconds = () => frames.reduce((s, f) => s + f.dur, 0) / 1000;
async function scenes() {
  let last = videoSeconds();
  const mark = (n) => {
    sceneMarks[n] = frames.length;
    console.log(`scene ${n}: ${(videoSeconds() - last).toFixed(1)} s`);
    last = videoSeconds();
  };
  mark(1);
  if (untilScene >= 2) await scene2();
  mark(2);
  if (untilScene >= 3 && !values["no-train"]) await scene3();
  mark(3);
  if (untilScene >= 4) await scene4();
  mark(4);
  if (untilScene >= 5) await scene5();
  mark(5);
}
try {
  await scenes();
} finally {
  writeFileSync(path.join(outDir, "frames.json"), JSON.stringify({ frames, sceneMarks, stills, viewport: [VW, VH], scale: SCALE, frameWidth: FRAME_W, frameHeight: Math.round(VH * SCALE) }, null, 1));
}

const total = frames.reduce((s, f) => s + f.dur, 0);
console.log(`frames: ${frames.length}, video time: ${(total / 1000).toFixed(1)} s, wall: ${((Date.now() - t0) / 1000).toFixed(0)} s`);

await context.close();
await browser.close();
