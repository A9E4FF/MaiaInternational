// Builds the static site into _site/: the files in site/ plus the ONNX Runtime Web files it needs.
//   npm run build            -> _site/
//   npm run serve            -> build, then serve _site/ on http://localhost:8000/
'use strict';
const fs = require('fs'), path = require('path');
const ROOT = path.join(__dirname, '..'), OUT = path.join(ROOT, '_site');
const ORT = path.join(ROOT, 'node_modules', 'onnxruntime-web', 'dist');
const ORT_FILES = ['ort.wasm.min.js', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'];

fs.rmSync(OUT, {recursive: true, force: true});
fs.cpSync(path.join(ROOT, 'site'), OUT, {recursive: true});
fs.mkdirSync(path.join(OUT, 'ort'));
for (const f of ORT_FILES) {
  if (!fs.existsSync(path.join(ORT, f))) { console.error(`missing ${f}: run npm install first`); process.exit(1); }
  fs.copyFileSync(path.join(ORT, f), path.join(OUT, 'ort', f));
}
fs.writeFileSync(path.join(OUT, '.nojekyll'), '');
console.log('built _site/');

if (process.argv.includes('--serve')) {
  const http = require('http'), port = +process.env.PORT || 8000;
  const types = {'.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json',
    '.wasm': 'application/wasm', '.onnx': 'application/octet-stream'};
  http.createServer((req, res) => {
    const p = path.join(OUT, decodeURIComponent(req.url.split('?')[0]).replace(/\/$/, '/index.html'));
    if (!p.startsWith(OUT) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) { res.writeHead(404); return res.end(); }
    res.writeHead(200, {'Content-Type': types[path.extname(p)] || 'application/octet-stream', 'Content-Length': fs.statSync(p).size});
    fs.createReadStream(p).pipe(res);
  }).listen(port, () => console.log(`http://localhost:${port}/`));
}
