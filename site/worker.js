// Web worker: runs the net (ONNX Runtime Web, WebAssembly) and the rules/search from engine.js,
// so the page stays responsive while Maia thinks.
'use strict';
// ort/ is filled from the onnxruntime-web npm package by tools/build_site.js (npm run build)
importScripts('ort/ort.wasm.min.js', 'engine.js');
ort.env.wasm.wasmPaths = new URL('ort/', self.location.href).href;
ort.env.wasm.numThreads = 1;     // GitHub Pages is not cross-origin isolated, so no wasm threads

let session = null, hist = 2, loading = null;

async function download(url) {
  const r = await fetch(url, {cache: 'no-cache'});
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const total = +r.headers.get('Content-Length') || 0;
  if (!r.body) return new Uint8Array(await r.arrayBuffer());
  const reader = r.body.getReader(), parts = []; let got = 0, last = 0;
  for (;;) {
    const {done, value} = await reader.read(); if (done) break;
    parts.push(value); got += value.length;
    if (got - last > 400000) { last = got; postMessage({type: 'progress', got, total}); }
  }
  const buf = new Uint8Array(got); let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; }
  return buf;
}

async function load(src) {
  const bytes = src.bytes ? new Uint8Array(src.bytes) : await download(src.url);
  const s = await ort.InferenceSession.create(bytes, {executionProviders: ['wasm'], graphOptimizationLevel: 'all'});
  // history depth: try the published meta first, else probe the input width
  let h = src.hist;
  if (h === undefined) {
    for (const cand of [2, 1, 0, 3, 4]) {
      try { await run(s, new Float32Array(4 * (1 + cand) * 100), cand, 4, 4); h = cand; break; } catch (e) {}
    }
    if (h === undefined) throw new Error('This ONNX file does not take MaiaDraughts board planes.');
  }
  session = s; hist = h;
  return {hist: h};
}

async function run(s, x, h, mb, ob) {
  const r = await s.run({
    x: new ort.Tensor('float32', x, [1, 4 * (1 + h), 10, 10]),
    mb: new ort.Tensor('int64', BigInt64Array.from([BigInt(mb)]), [1]),
    ob: new ort.Tensor('int64', BigInt64Array.from([BigInt(ob)]), [1]),
  });
  return {policy: r.policy.data, wdl: r.wdl.data};
}
const infer = (x, h, mb, ob) => run(session, x, h, mb, ob);

onmessage = async ({data: m}) => {
  try {
    if (m.type === 'load') {
      loading = load(m.src); const r = await loading; loading = null;
      postMessage({type: 'loaded', id: m.id, ...r});
    } else if (m.type === 'state') {
      if (m.req.predict !== false) { if (loading) await loading; if (!session) throw new Error('The net is not loaded.'); }
      postMessage({type: 'state', id: m.id, state: await Maia.state(m.req, infer, hist)});
    }
  } catch (e) {
    loading = null;
    postMessage({type: 'error', id: m.id, error: String(e && e.message || e)});
  }
};
