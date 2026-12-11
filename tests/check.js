// Compares the JavaScript engine (site/engine.js) with the Python reference cases from make_cases.py.
//   node tests/check.js [tests/cases.json.gz]   (or npm test)
// Needs onnxruntime-node (npm install) when the cases include net predictions.
'use strict';
const fs = require('fs'), path = require('path');
const M = require('../site/engine.js');
const file = process.argv[2] || path.join(__dirname, 'cases.json.gz');
const raw = fs.readFileSync(file), C = JSON.parse((file.endsWith('.gz') ? require('zlib').gunzipSync(raw) : raw).toString('utf8'));
let fails = 0, checks = 0;
const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);
function check(ok, what) { checks++; if (!ok && ++fails <= 15) console.log('MISMATCH', what); }

// 1. move generation and play on random positions (same moves, same order)
let nmoves = 0, ncap = 0;
for (const [i, c] of C.positions.entries()) {
  const L = M.gen(c.b.slice(), c.w);
  nmoves += L.length; if (L.length && L[0][1].length) ncap++;
  check(eq(L, c.moves), `gen position ${i}: ${JSON.stringify(c.b)} ${c.w}\n  js ${JSON.stringify(L)}\n  py ${JSON.stringify(c.moves)}`);
  c.after.forEach((a, k) => check(eq(M.play(c.b, c.moves[k], c.w), a), `play position ${i} move ${k}`));
}
console.log(`movegen: ${C.positions.length} positions (${ncap} with captures), ${nmoves} moves`);

// 2. FMJD game-end rules
let ends = 0;
for (const [i, e] of (C.outcomes || []).entries()) {
  const hist = e.hist;
  e.res.forEach((r, k) => {
    const o = M.outcome(hist.slice(0, k + 2), e.moves.slice(0, k + 1));
    if (o) ends++;
    check(eq(o, r), `outcome endgame ${i} ply ${k + 1}: js ${JSON.stringify(o)} py ${JSON.stringify(r)}`);
  });
}
// three-fold repetition: kings shuffling back and forth
{
  const b = new Array(51).fill(0); b[28] = 2; b[23] = 4; b[46] = 1; b[5] = 3;
  let hist = [[b, true]], moves = [], cur = b, w = true;
  const seq = [[[28, 33], []], [[23, 19], []], [[33, 28], []], [[19, 23], []]];
  let res = null;
  for (let r = 0; r < 3 && !res; r++) for (const m of seq) {
    cur = M.play(cur, m, w); w = !w; hist.push([cur, w]); moves.push(m);
    res = M.outcome(hist, moves); if (res) break;
  }
  check(res && /three times/.test(res[1]) && moves.length === 8, `three-fold repetition: ${JSON.stringify(res)} after ${moves.length}`);
}
console.log(`game end: ${(C.outcomes || []).length} endgames, ${ends} finished by the rules`);

// 3. full state() along random games, with the ONNX net when the cases have predictions
(async () => {
  let infer = async () => { throw new Error('no net'); }, maxdp = 0, maxdw = 0, nstates = 0;
  const meta = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'site', 'model.json'), 'utf8'));
  if (C.net && C.model !== meta.saved) {
    console.log(`net predictions not compared: the cases were made with the checkpoint saved ${C.model}, site/model.onnx is from ${meta.saved} (run tests/make_cases.py again)`);
    C.net = false;
  }
  if (C.net) {
    const ort = require('onnxruntime-node');
    const sess = await ort.InferenceSession.create(path.join(__dirname, '..', 'site', 'model.onnx'));
    infer = async (x, hist, mb, ob) => {
      const r = await sess.run({x: new ort.Tensor('float32', x, [1, 4 * (1 + hist), 10, 10]),
        mb: new ort.Tensor('int64', BigInt64Array.from([BigInt(mb)]), [1]), ob: new ort.Tensor('int64', BigInt64Array.from([BigInt(ob)]), [1])});
      return {policy: r.policy.data, wdl: r.wdl.data};
    };
  }
  for (const [gi, g] of C.games.entries()) for (const s of g.samples) {
    const req = {moves: g.moves.slice(0, s.ply), rating: s.rating, opp: s.opp, predict: C.net};
    const js = await M.state(req, infer, 2), py = s.state; nstates++;
    for (const k of ['board', 'white', 'legal', 'labels', 'over']) check(eq(js[k], py[k]), `state ${k} game ${gi} ply ${s.ply}: js ${JSON.stringify(js[k])} py ${JSON.stringify(py[k])}`);
    if (C.net && py.pred) {
      const pj = new Map(js.pred.map(x => [x.i, x.p]));
      for (const x of py.pred) maxdp = Math.max(maxdp, Math.abs(pj.get(x.i) - x.p));
      py.wdl.forEach((v, k) => { maxdw = Math.max(maxdw, Math.abs(js.wdl[k] - v)); });
      check(js.pred[0].i === py.pred[0].i || Math.abs(js.pred[0].p - py.pred[0].p) < 2e-3, `top move game ${gi} ply ${s.ply}`);
    }
  }
  console.log(`state: ${nstates} positions from ${C.games.length} games` + (C.net ? `, max probability difference ${maxdp.toExponential(1)}, wdl ${maxdw.toExponential(1)}` : ''));
  check(maxdp < 5e-3 && maxdw < 5e-3, 'net output within 0.5%');
  console.log(fails ? `${fails} of ${checks} checks FAILED` : `all ${checks} checks passed`);
  process.exit(fails ? 1 : 0);
})();
