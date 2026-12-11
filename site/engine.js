/* MaiaDraughts in the browser: rules, net encoding and the tactical check.
   A JavaScript port of fastgen.py, sparring.py (labels, replay, FMJD draw rules, state) and the
   rating-scaled tactical search described in TACTICS_REPORT.md.
   Board: array of 51 ints, index 1..50. 0 empty, 1 white man, 2 white king, 3 black man, 4 black king.
   Move: [path, captured] with path = [from, ..., to]. Runs in a web worker (worker.js) and in Node (tests). */
(function (root) {
'use strict';

// ------------------------------------------------------------------ move generation (fastgen.py)
const DIRS = [[-1, -1], [-1, 1], [1, -1], [1, 1]];
const rcOf = s => { const r = Math.floor((s - 1) / 5), c = (s - 1) % 5; return [r, r % 2 === 0 ? 2 * c + 1 : 2 * c]; };
const SQ = new Map();
for (let s = 1; s <= 50; s++) { const [r, x] = rcOf(s); SQ.set(r * 16 + x, s); }
const at = (r, x) => (r >= 0 && r < 10 && x >= 0 && x < 10) ? (SQ.get(r * 16 + x) || 0) : 0;
const NB = [], RAY = [];
for (let s = 0; s <= 50; s++) { NB.push([0, 0, 0, 0]); RAY.push([[], [], [], []]); }
for (let s = 1; s <= 50; s++) {
  const [r, x] = rcOf(s);
  DIRS.forEach(([dr, dx], k) => {
    NB[s][k] = at(r + dr, x + dx);
    let rr = r + dr, xx = x + dx; const ray = [];
    while (at(rr, xx)) { ray.push(at(rr, xx)); rr += dr; xx += dx; }
    RAY[s][k] = ray;
  });
}

function start() {
  const b = new Array(51).fill(0);
  for (let s = 1; s <= 20; s++) b[s] = 3;
  for (let s = 31; s <= 50; s++) b[s] = 1;
  return b;
}

// Same moves in the same order as fastgen.gen (captures: depth-first with a stack, longest only, deduped).
function gen(b, white) {
  const isOwn = white ? (p => p === 1 || p === 2) : (p => p === 3 || p === 4);
  const isOpp = white ? (p => p === 3 || p === 4) : (p => p === 1 || p === 2);
  let caps = [], best = 0;
  for (let s = 1; s <= 50; s++) {
    const p = b[s];
    if (!isOwn(p)) continue;
    const king = p === 2 || p === 4;
    b[s] = 0;
    const stack = [[s, [s], []]];
    while (stack.length) {
      const [cur, path, cap] = stack.pop(); let found = false;
      for (let k = 0; k < 4; k++) {
        if (king) {
          const ray = RAY[cur][k]; let i = 0;
          while (i < ray.length && b[ray[i]] === 0) i++;
          if (i >= ray.length || !isOpp(b[ray[i]]) || cap.includes(ray[i])) continue;
          const t = ray[i]; let j = i + 1;
          while (j < ray.length && b[ray[j]] === 0) {
            found = true; stack.push([ray[j], path.concat(ray[j]), cap.concat(t)]); j++;
          }
        } else {
          const t = NB[cur][k];
          if (!t || !isOpp(b[t]) || cap.includes(t)) continue;
          const l = NB[t][k];
          if (!l || b[l] !== 0) continue;
          found = true; stack.push([l, path.concat(l), cap.concat(t)]);
        }
      }
      if (!found && cap.length) {
        if (cap.length > best) { best = cap.length; caps = [[path, cap]]; }
        else if (cap.length === best) caps.push([path, cap]);
      }
    }
    b[s] = p;
  }
  if (caps.length) {
    const seen = new Set(), out = [];
    for (const m of caps) {
      const key = m[0][0] + ':' + m[0][m[0].length - 1] + ':' + m[1].slice().sort((a, c) => a - c).join(',');
      if (!seen.has(key)) { seen.add(key); out.push(m); }
    }
    return out;
  }
  const mv = [], fw = white ? [0, 1] : [2, 3];
  for (let s = 1; s <= 50; s++) {
    const p = b[s];
    if (!isOwn(p)) continue;
    if (p === 2 || p === 4) {
      for (let k = 0; k < 4; k++) for (const t of RAY[s][k]) { if (b[t]) break; mv.push([[s, t], []]); }
    } else {
      for (const k of fw) { const t = NB[s][k]; if (t && b[t] === 0) mv.push([[s, t], []]); }
    }
  }
  return mv;
}

function play(b, m, white) {
  b = b.slice(); const [path, cap] = m; let p = b[path[0]]; b[path[0]] = 0;
  for (const c of cap) b[c] = 0;
  const t = path[path.length - 1];
  if (white && p === 1 && t <= 5) p = 2;
  if (!white && p === 3 && t >= 46) p = 4;
  b[t] = p; return b;
}

// ------------------------------------------------------------------ game logic (sparring.py)
const sameSet = (a, c) => a.length === c.length && a.every(x => c.includes(x));
function same(m, mv) {
  const [path, cap] = mv;
  return m[0][0] === path[0] && m[0][m[0].length - 1] === path[path.length - 1] && sameSet(m[1], cap) &&
    (path.length <= 2 || path.join() === m[0].join());
}
function counts(b) { const c = [0, 0, 0, 0, 0]; for (let s = 1; s <= 50; s++) c[b[s]]++; return c; }
function labels(L) {
  return L.map(([path, cap]) => {
    if (!cap.length) return `${path[0]}-${path[path.length - 1]}`;
    const amb = L.filter(o => o[1].length && o[0][0] === path[0] && o[0][o[0].length - 1] === path[path.length - 1]).length > 1;
    return amb ? path.join('x') : `${path[0]}x${path[path.length - 1]}`;
  });
}
function replay(moves) {
  let b = start(), w = true; const hist = [[b, w]], labs = [];
  moves.forEach((mv, ply) => {
    const L = gen(b, w), k = L.findIndex(m => same(m, mv));
    if (k < 0) throw new Error(`illegal move ${JSON.stringify(mv)} at ply ${ply + 1}`);
    labs.push(labels(L)[k]);
    b = play(b, L[k], w); w = !w; hist.push([b, w]);
  });
  return [hist, labs];
}
function outcome(hist, moves) {
  const [b, w] = hist[hist.length - 1];
  if (!gen(b, w).length) return [w ? '0-2' : '2-0', `${w ? 'White' : 'Black'} has no move left.`];
  const key = h => h[0].join('') + (h[1] ? 'W' : 'B'), k0 = key(hist[hist.length - 1]);
  if (hist.filter(h => key(h) === k0).length >= 3) return ['1-1', 'Draw: the same position appeared three times.'];
  let n = 0;
  for (let i = moves.length - 1; i >= 0; i--) {
    const pb = hist[i][0], mv = moves[i];
    if (mv[1].length || pb[mv[0][0]] === 1 || pb[mv[0][0]] === 3) break;
    n++;
  }
  if (n >= 50) return ['1-1', 'Draw: 25 king moves each without a capture or a man move.'];
  const c = counts(b);
  const configPlies = () => {
    let k = 0;
    for (let i = hist.length - 1; i >= 0; i--) { if (counts(hist[i][0]).join() !== c.join()) break; k++; }
    return k - 1;
  };
  for (const [[mm, mk], [om, ok]] of [[[c[1], c[2]], [c[3], c[4]]], [[c[3], c[4]], [c[1], c[2]]]]) {
    if (om === 0 && ok === 1 && mk >= 1) {
      if (mm + mk === 3 && configPlies() >= 32) return ['1-1', 'Draw: three pieces against one king, not won within 16 moves.'];
      if (mm + mk <= 2 && configPlies() >= 10) return ['1-1', 'Draw: not won within 5 moves with two pieces or fewer against one king.'];
    }
  }
  return null;
}

// ------------------------------------------------------------------ net encoding (maia_draughts.py)
const BIN_EDGES = [1800, 1900, 2000, 2100, 2200, 2300, 2400];
function ratingBin(e) { if (e <= 0) return 0; let k = 0; while (k < BIN_EDGES.length && BIN_EDGES[k] <= e) k++; return k + 1; }
const SWAP = [0, 3, 4, 1, 2];
function view(b, white) {
  const v = new Array(50);
  for (let i = 0; i < 50; i++) v[i] = white ? b[i + 1] : SWAP[b[50 - i]];
  return v;
}
// history: [[board, white], ...], last = current. Every plane is in the current mover's frame.
function planes(history, hist) {
  const x = new Float32Array(4 * (1 + hist) * 100), white = history[history.length - 1][1];
  for (let h = 0; h <= hist; h++) {
    if (history.length - 1 - h < 0) break;
    const v = view(history[history.length - 1 - h][0], white);
    for (let i = 0; i < 50; i++) if (v[i]) {
      const [r, c] = rcOf(i + 1);
      x[(4 * h + v[i] - 1) * 100 + r * 10 + c] = 1;
    }
  }
  return x;
}
const policyIndex = (m, white) => {
  const tr = q => white ? q - 1 : 50 - q;
  return tr(m[0][0]) * 50 + tr(m[0][m[0].length - 1]);
};
// logits: Float32Array(2500). Same as sparring.Net.predict: moves sharing one from/to slot split it.
function moveProbs(L, logits, white) {
  const idx = L.map(m => policyIndex(m, white)), cnt = new Map();
  for (const i of idx) cnt.set(i, (cnt.get(i) || 0) + 1);
  const lg = idx.map(i => logits[i]), mx = Math.max(...lg);
  const pr = lg.map((l, j) => Math.exp(l - mx) / cnt.get(idx[j])), z = pr.reduce((a, c) => a + c, 0);
  return pr.map(p => p / z);
}
const softmax = v => { const mx = Math.max(...v), e = v.map(x => Math.exp(x - mx)), z = e.reduce((a, c) => a + c, 0); return e.map(x => x / z); };

// ------------------------------------------------------------------ tactical check (TACTICS_REPORT.md)
// Depth and weight per rating band, [max rating of the band, depth, weight]. weight = log odds cut per man lost.
const LEVELS = [[1799, 2, 1.5], [1899, 3, 2], [1999, 3, 2.5], [2099, 4, 3], [2199, 5, 4], [2299, 5, 5], [2399, 6, 6], [1e9, 7, 7]];
// NODE_LIMIT / TIME_LIMIT: the Python version stops at 250,000 positions (about 4-5 s); JavaScript is about
// ten times faster, so the browser gets a larger position budget for about the same thinking time.
const MAN = 100, KING = 300, DEAD = 25, NODE_LIMIT = 2500000, TIME_LIMIT = 5000, WIN = 100000, MAX_PLY = 64;
const level = rating => { for (const l of LEVELS) if (rating <= l[0]) return {depth: l[1], weight: l[2]}; return {depth: 7, weight: 7}; };

// Material first, plus 1 per row a man has advanced. From white's point of view.
function evaluate(b) {
  let s = 0;
  for (let q = 1; q <= 50; q++) {
    const p = b[q]; if (!p) continue;
    const row = Math.floor((q - 1) / 5);
    if (p === 1) s += MAN + (9 - row); else if (p === 2) s += KING;
    else if (p === 3) s -= MAN + row; else s -= KING;
  }
  return s;
}
class Abort extends Error {}
function search(rootB, white, maxDepth, nodeLimit = NODE_LIMIT, timeLimit = TIME_LIMIT) {
  let nodes = 0; const t0 = Date.now();
  function negamax(b, w, depth, alpha, beta, ply) {
    if (++nodes > nodeLimit || (nodes & 4095) === 0 && Date.now() - t0 > timeLimit) throw new Abort();
    const L = gen(b, w);
    if (!L.length) return -WIN + ply;
    const forced = L[0][1].length > 0;
    if (depth <= 0 && !forced && L.length > 1 || ply >= MAX_PLY) return w ? evaluate(b) : -evaluate(b);
    const nd = L.length === 1 ? depth : depth - 1;   // a forced move or a capture costs no depth past the horizon
    let best = -Infinity;
    for (const m of L) {
      const v = -negamax(play(b, m, w), !w, nd, -beta, -alpha, ply + 1);
      if (v > best) best = v;
      if (v > alpha) alpha = v;
      if (alpha >= beta) break;
    }
    return best;
  }
  const L = gen(rootB, white);
  let scores = null, depthDone = 0;
  for (let d = 1; d <= maxDepth; d++) {
    try {
      // every root move gets an exact score (full window), so the blend sees how much each one loses
      scores = L.map(m => -negamax(play(rootB, m, white), !white, d - 1, -Infinity, Infinity, 1));
      depthDone = d;
    } catch (e) { if (e instanceof Abort) break; throw e; }
  }
  return {scores, depth: depthDone, nodes, ms: Date.now() - t0};
}
// Blend the net's probabilities with the search: logit = log p + weight * min(0, (score - best + DEAD) / MAN).
function blend(probs, scores, weight) {
  const best = Math.max(...scores);
  const lg = probs.map((p, i) => Math.log(Math.max(p, 1e-12)) + weight * Math.min(0, (scores[i] - best + DEAD) / MAN));
  return softmax(lg);
}

// ------------------------------------------------------------------ state, like sparring.state()
// infer(x Float32Array, hist, mb, ob) -> Promise<{policy: Float32Array(2500), wdl: [l, d, w] logits}>
async function state(req, infer, hist) {
  const moves = (req.moves || []).map(m => [m[0].slice(), m[1].slice()]);
  const [H, labs] = replay(moves);
  const [b, w] = H[H.length - 1];
  const L = gen(b, w), lab = labels(L);
  const out = {
    board: Array.from({length: 50}, (_, i) => 'ewWbB'[b[i + 1]]).join(''), white: w,
    legal: L.map((m, i) => ({path: m[0], cap: m[1], label: lab[i]})), labels: labs, over: null,
  };
  const o = outcome(H, moves);
  if (o) out.over = {result: o[0], reason: o[1]};
  if (req.predict !== false && L.length) {
    const rating = +req.rating || 2000, opp = +req.opp || rating;
    const r = await infer(planes(H.slice(-(hist + 1)), hist), hist, ratingBin(rating), ratingBin(opp));
    const net = moveProbs(L, r.policy, w);
    let p = net;
    if (req.tactics && L.length > 1) {
      const lv = level(rating), s = search(b, w, req.depth || lv.depth);
      if (s.scores) {
        const best = Math.max(...s.scores);
        p = blend(net, s.scores, lv.weight);
        out.search = {depth: s.depth, nodes: s.nodes, ms: s.ms, weight: lv.weight,
          loss: s.scores.map(v => Math.min(0, Math.round((v - best) / 10) / 10)),
          netTop: net.indexOf(Math.max(...net))};
      }
    }
    out.pred = p.map((x, i) => ({i, p: x, net: net[i]})).sort((a, c) => c.p - a.p);
    out.wdl = softmax(Array.from(r.wdl));
  }
  return out;
}

const api = {start, gen, play, same, labels, replay, outcome, counts, ratingBin, view, planes, policyIndex,
  moveProbs, evaluate, search, blend, level, state, LEVELS, NB, RAY};
if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Maia = api;
})(typeof self !== 'undefined' ? self : this);
