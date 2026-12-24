// Encodes the frames of the demo video with the Chrome already installed on the
// machine, because no ffmpeg is needed (or present): Chrome ships an H.264
// encoder (WebCodecs) and a VP9 recorder (MediaRecorder).
//
// Driven by scripts/record_demo_video.py:
//
//   node scripts/encode-demo-video.mjs --mode h264 --frames-dir DIR --plan plan.json --out OUT
//   node scripts/encode-demo-video.mjs --mode webm --frames-dir DIR --plan plan.json --out OUT
//
// plan.json is {"width", "height", "fps", "runs": [{"file", "count"}]}: every
// run is one image shown for `count` frames of the video.
//
// h264 writes OUT (the encoded frames, one after the other) and OUT.json (the
// codec description and the size and key flag of each frame); the Python side
// puts them in an MP4. webm writes the finished file to OUT, recorded in real
// time.
import { chromium } from "@playwright/test";
import { createReadStream, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import path from "node:path";
import { parseArgs } from "node:util";

const { values } = parseArgs({
  options: {
    mode: { type: "string" },
    "frames-dir": { type: "string" },
    plan: { type: "string" },
    out: { type: "string" },
    // Average bit rate of the H.264 stream; the frames are mostly still, so this is generous.
    bitrate: { type: "string", default: "9000000" },
  },
});
const { mode, plan: planFile, out } = values;
const framesDir = values["frames-dir"];
if (!["h264", "webm"].includes(mode ?? "") || !framesDir || !planFile || !out) {
  console.error("usage: encode-demo-video.mjs --mode h264|webm --frames-dir DIR --plan FILE --out FILE");
  process.exit(2);
}
const plan = JSON.parse(readFileSync(planFile, "utf8"));

// The frames are served from a local port: an image from a file:// page taints
// the canvas, and a VideoFrame cannot be made from it.
const server = createServer((req, res) => {
  const name = decodeURIComponent((req.url ?? "/").split("?")[0]).replace(/^\/+/, "");
  if (name === "") {
    res.writeHead(200, { "content-type": "text/html" }).end("<!doctype html><title>encode</title>");
    return;
  }
  const file = path.join(framesDir, path.basename(name));
  res.writeHead(200, { "content-type": "image/jpeg" });
  createReadStream(file).on("error", () => res.end()).pipe(res);
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const origin = `http://127.0.0.1:${server.address().port}`;

const browser = await chromium.launch({ channel: process.env.VF_DEMO_CHANNEL ?? "chrome", args: ["--disable-gpu"] });
const page = await browser.newPage();
await page.goto(origin);

async function encodeH264() {
  const result = await page.evaluate(
    async ({ plan, origin, bitrate }) => {
      const { width, height, fps, runs } = plan;
      const config = {
        codec: "avc1.640028", // High profile, level 4.0: 1080p25
        width,
        height,
        bitrate,
        framerate: fps,
        avc: { format: "avc" },
        latencyMode: "quality",
        hardwareAcceleration: "prefer-software",
      };
      const support = await VideoEncoder.isConfigSupported(config);
      if (!support.supported) throw new Error("this Chrome has no H.264 encoder for " + JSON.stringify(config));
      const chunks = [];
      let description = null;
      const encoder = new VideoEncoder({
        output: (chunk, meta) => {
          if (meta?.decoderConfig?.description) description = new Uint8Array(meta.decoderConfig.description);
          const data = new Uint8Array(chunk.byteLength);
          chunk.copyTo(data);
          chunks.push({ key: chunk.type === "key", ts: chunk.timestamp, data });
        },
        error: (e) => {
          throw e;
        },
      });
      encoder.configure(config);
      const frameUs = Math.round(1_000_000 / fps);
      let index = 0;
      for (const run of runs) {
        const img = new Image();
        img.src = `${origin}/${run.file}`;
        await img.decode();
        if (img.naturalWidth !== width || img.naturalHeight !== height) {
          throw new Error(`${run.file} is ${img.naturalWidth}x${img.naturalHeight}, expected ${width}x${height}`);
        }
        const bitmap = await createImageBitmap(img);
        for (let k = 0; k < run.count; k += 1) {
          const frame = new VideoFrame(bitmap, { timestamp: index * frameUs, duration: frameUs });
          // A key frame every two seconds (the seek points of the MP4).
          encoder.encode(frame, { keyFrame: index % (fps * 2) === 0 });
          frame.close();
          index += 1;
          while (encoder.encodeQueueSize > 8) await new Promise((r) => setTimeout(r, 2));
        }
        bitmap.close();
      }
      await encoder.flush();
      encoder.close();
      const total = chunks.reduce((n, c) => n + c.data.length, 0);
      const joined = new Uint8Array(total);
      let at = 0;
      for (const c of chunks) {
        joined.set(c.data, at);
        at += c.data.length;
      }
      const b64 = (bytes) => {
        let s = "";
        for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
        return btoa(s);
      };
      // The stream must be in decoding order = display order (no B-frames), or the MP4 needs a ctts table.
      for (let i = 1; i < chunks.length; i += 1) {
        if (chunks[i].ts <= chunks[i - 1].ts) throw new Error("the encoder reordered frames; not supported");
      }
      return {
        description: b64(description),
        sizes: chunks.map((c) => c.data.length),
        keys: chunks.map((c) => (c.key ? 1 : 0)),
        data: b64(joined),
        frames: chunks.length,
      };
    },
    { plan, origin, bitrate: Number(values.bitrate) },
  );
  writeFileSync(out, Buffer.from(result.data, "base64"));
  writeFileSync(
    `${out}.json`,
    JSON.stringify({
      description: result.description,
      sizes: result.sizes,
      keys: result.keys,
      width: plan.width,
      height: plan.height,
      fps: plan.fps,
    }),
  );
  console.log(`h264: ${result.frames} frames, ${(Buffer.byteLength(result.data, "base64") / 1e6).toFixed(1)} MB`);
}

async function encodeWebm() {
  const b64 = await page.evaluate(
    async ({ plan, origin }) => {
      const { width, height, fps, runs } = plan;
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d");
      const stream = canvas.captureStream(0);
      const track = stream.getVideoTracks()[0];
      const recorder = new MediaRecorder(stream, { mimeType: "video/webm;codecs=vp9", videoBitsPerSecond: 8_000_000 });
      const parts = [];
      recorder.ondataavailable = (e) => e.data.size && parts.push(e.data);
      const stopped = new Promise((resolve) => (recorder.onstop = resolve));
      // Decode every image first, so the recording runs at the video's own pace.
      const bitmaps = [];
      for (const run of runs) {
        const img = new Image();
        img.src = `${origin}/${run.file}`;
        await img.decode();
        bitmaps.push(await createImageBitmap(img));
      }
      recorder.start(1000);
      const t0 = performance.now();
      let shown = 0;
      for (let i = 0; i < runs.length; i += 1) {
        ctx.drawImage(bitmaps[i], 0, 0);
        track.requestFrame();
        shown += runs[i].count;
        const wait = t0 + (shown * 1000) / fps - performance.now();
        if (wait > 0) await new Promise((r) => setTimeout(r, wait));
      }
      await new Promise((r) => setTimeout(r, 300));
      recorder.stop();
      await stopped;
      const blob = new Blob(parts, { type: "video/webm" });
      const bytes = new Uint8Array(await blob.arrayBuffer());
      let s = "";
      for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
      return btoa(s);
    },
    { plan, origin },
  );
  writeFileSync(out, Buffer.from(b64, "base64"));
  console.log(`webm: ${(Buffer.byteLength(b64, "base64") / 1e6).toFixed(1)} MB`);
}

try {
  if (mode === "h264") await encodeH264();
  else await encodeWebm();
} finally {
  await browser.close();
  server.close();
}
