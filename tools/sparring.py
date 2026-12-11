"""Sparring board for MaiaDraughts: play International Draughts (10x10) against the human-like net.

    python sparring.py               (or double-click Sparring.bat on Windows)
    python sparring.py --port 8765 --no-browser

Starts a small web server on this computer only (127.0.0.1) and opens the board in your browser.
Close the console window (or press Ctrl+C, or Stop server in the page) to stop it.
MaiaSparring.exe starts this without a console and with --idle-exit, so it stops once the page is closed.

Checkpoints: every *.pt file in this folder and in its checkpoints/, runs/ or any direct subfolder is
offered in the page. "Newest" always follows the most recently written file, and a file that changes on
disk is reloaded before the next move, so new checkpoints from training show up without a restart.
"""
import sys, os, json, time, glob, argparse, threading, webbrowser, socket
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import fastgen as F
from maia_draughts import MaiaDraughts, rating_bin, RC

START_POS = 'W' + 'b' * 20 + 'e' * 10 + 'w' * 20


# ---------------------------------------------------------------- checkpoints
def find_checkpoints():
    pats = [os.path.join(HERE, '*.pt'), os.path.join(HERE, '*', '*.pt'), os.path.join(HERE, '*', '*', '*.pt')]
    files = sorted({os.path.abspath(f) for p in pats for f in glob.glob(p)}, key=os.path.getmtime, reverse=True)
    return files


def _state_dict(obj):
    if isinstance(obj, dict):
        for k in ('model', 'state_dict', 'model_state_dict', 'net'):
            if k in obj and isinstance(obj[k], dict): return obj[k], obj
    return obj, {}


class Net:
    """One loaded checkpoint. Architecture is read from the weights, so files from runs of another size load too."""
    def __init__(self, path):
        raw = torch.load(path, map_location='cpu', weights_only=False)
        sd, meta = _state_dict(raw)
        sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
        sd = {k[10:] if k.startswith('_orig_mod.') else k: v for k, v in sd.items()}
        planes, ch = sd['stem.0.weight'].shape[1], sd['stem.0.weight'].shape[0]
        blocks = len({k.split('.')[1] for k in sd if k.startswith('blocks.')})
        emb = sd['me.weight'].shape[1]
        self.hist = planes // 4 - 1
        self.model = MaiaDraughts(planes=planes, blocks=blocks, ch=ch, emb=emb)
        self.model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
        self.model.eval()
        self.path, self.mtime = path, os.path.getmtime(path)
        step = meta.get('step') if isinstance(meta, dict) else None
        self.desc = f'{blocks} blocks x {ch} ch' + (f', step {step}' if step else '')

    def predict(self, history, rating, opp):
        """history: list of (board, white_to_move), last is current. Returns ranked [(p, index of move in F.gen order)], wdl for mover."""
        b, white = history[-1]; L = F.gen(b, white)
        if not L: return [], None
        x = np.zeros((1, 4 * (1 + self.hist), 10, 10), dtype=np.float32)
        for h in range(self.hist + 1):
            if len(history) - 1 - h < 0: break
            hb, _ = history[-1 - h]
            v = view(hb, white)
            for i, p in enumerate(v):
                if p: x[0, 4 * h + p - 1, RC[i, 0], RC[i, 1]] = 1
        tr = (lambda q: q - 1) if white else (lambda q: 50 - q)
        idx = [tr(m[0][0]) * 50 + tr(m[0][-1]) for m in L]
        with torch.no_grad():
            p, v = self.model(torch.from_numpy(x), torch.tensor(rating_bin([rating])), torch.tensor(rating_bin([opp])))
        lg = p[0, idx].numpy().astype(np.float64)
        # moves sharing from/to (different capture routes) share one policy slot: split it between them
        cnt = {}
        for i in idx: cnt[i] = cnt.get(i, 0) + 1
        pr = np.exp(lg - lg.max()) / np.array([cnt[i] for i in idx]); pr /= pr.sum()
        wdl = torch.softmax(v[0], -1).numpy()  # loss, draw, win for the mover
        return sorted(zip(pr.tolist(), range(len(L))), key=lambda t: -t[0]), wdl.tolist()  # (p, index into F.gen order)


def view(b, white):
    if white: return [b[s] for s in range(1, 51)]
    sw = {0: 0, 1: 3, 2: 4, 3: 1, 4: 2}; return [sw[b[s]] for s in range(50, 0, -1)]


class Engines:
    def __init__(self):
        self.lock = threading.Lock(); self.cache = {}

    def get(self, choice):
        files = find_checkpoints()
        if not files: raise RuntimeError('No .pt checkpoint found next to sparring.py')
        path = files[0] if choice in (None, '', 'newest') else os.path.join(HERE, choice)
        if not os.path.isfile(path): path = files[0]
        n = self.cache.get(path)
        try:
            if n is None or os.path.getmtime(path) != n.mtime:
                time.sleep(0.2 if n else 0)  # a file being written right now: give the trainer a moment
                n = Net(path); self.cache = {path: n}
                print(f'Loaded {os.path.relpath(path, HERE)} ({n.desc})', flush=True)
        except Exception as e:
            if n is None: raise RuntimeError(f'Could not load {os.path.relpath(path, HERE)}: {e}')
            print(f'Kept the previous copy of {os.path.relpath(path, HERE)}: {e}', flush=True)
        return n


ENG = Engines()
LIFE = {'seen': None}  # last ping from an open page


# ---------------------------------------------------------------- game logic
def same(m, mv):
    path, cap = mv
    return m[0][0] == path[0] and m[0][-1] == path[-1] and set(m[1]) == set(cap) and (len(path) <= 2 or tuple(path) == tuple(m[0]))


def counts(b):
    c = [0] * 5
    for s in range(1, 51): c[b[s]] += 1
    return c


def labels(L):
    """PDN notation; captures that share from and to squares get the full route."""
    out = []
    for m in L:
        path, cap = m
        if not cap: out.append(f'{path[0]}-{path[-1]}'); continue
        amb = sum(1 for o in L if o[1] and o[0][0] == path[0] and o[0][-1] == path[-1]) > 1
        out.append('x'.join(map(str, path)) if amb else f'{path[0]}x{path[-1]}')
    return out


def replay(moves):
    b, w = F.start(), True; hist = [(b, w)]; labs = []; caps = []
    for mv in moves:
        L = F.gen(b, w)
        k = next((i for i, m in enumerate(L) if same(m, mv)), None)
        if k is None: raise ValueError(f'illegal move {mv} at ply {len(labs) + 1}')
        labs.append(labels(L)[k]); caps.append(list(L[k][1]))
        b = F.play(b, L[k], w); w = not w; hist.append((b, w))
    return hist, labs


def outcome(hist, moves):
    """FMJD end-of-game rules. Returns (result, reason) or None."""
    b, w = hist[-1]
    if not F.gen(b, w):
        return ('0-2' if w else '2-0'), f'{"White" if w else "Black"} has no move left.'
    key = lambda h: (tuple(h[0]), h[1])
    if sum(1 for h in hist if key(h) == key(hist[-1])) >= 3:
        return '1-1', 'Draw: the same position appeared three times.'
    # 25 moves each with only king moves and no captures
    n = 0
    for i in range(len(moves) - 1, -1, -1):
        pb = hist[i][0]; mv = moves[i]
        if mv[1] or pb[mv[0][0]] in (1, 3): break
        n += 1
    if n >= 50: return '1-1', 'Draw: 25 king moves each without a capture or a man move.'
    # endgame rules: 3 pieces with a king vs 1 king -> 16 moves each; 2 or fewer vs 1 king -> 5 moves each
    c = counts(b)
    def config_plies():
        k = 0
        for i in range(len(hist) - 1, -1, -1):
            cc = counts(hist[i][0])
            if cc != c: break
            k += 1
        return k - 1
    for (mm, mk), (om, ok) in (((c[1], c[2]), (c[3], c[4])), ((c[3], c[4]), (c[1], c[2]))):
        if (om, ok) == (0, 1) and mk >= 1:
            if mm + mk == 3 and config_plies() >= 32:
                return '1-1', 'Draw: three pieces against one king, not won within 16 moves.'
            if mm + mk <= 2 and config_plies() >= 10:
                return '1-1', 'Draw: not won within 5 moves with two pieces or fewer against one king.'
    return None


def state(req):
    moves = [(tuple(m[0]), tuple(m[1])) for m in req.get('moves', [])]
    hist, labs = replay(moves)
    b, w = hist[-1]
    L = F.gen(b, w); lab = labels(L)
    out = {
        'board': ''.join('ewWbB'[b[s]] for s in range(1, 51)), 'white': w,
        'legal': [{'path': list(m[0]), 'cap': list(m[1]), 'label': l} for m, l in zip(L, lab)],
        'labels': labs, 'over': None,
    }
    o = outcome(hist, moves)
    if o: out['over'] = {'result': o[0], 'reason': o[1]}
    if req.get('predict', True) and L:
        net = ENG.get(req.get('ckpt'))
        rating = int(req.get('rating', 2000)); opp = int(req.get('opp', 0)) or rating
        with ENG.lock:
            ranked, wdl = net.predict(hist[-(net.hist + 1):], rating, opp)
        out['pred'] = [{'i': i, 'p': p} for p, i in ranked]
        out['wdl'] = wdl
        out['ckpt'] = {'file': os.path.relpath(net.path, HERE).replace('\\', '/'), 'desc': net.desc,
                       'when': time.strftime('%Y-%m-%d %H:%M', time.localtime(net.mtime))}
    return out


def info():
    files = find_checkpoints()
    return {'checkpoints': [{'file': os.path.relpath(f, HERE).replace('\\', '/'),
                             'when': time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(f)))} for f in files]}


# ---------------------------------------------------------------- web server
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype='application/json'):
        data = body if isinstance(body, bytes) else body.encode('utf-8')
        self.send_response(code); self.send_header('Content-Type', ctype + '; charset=utf-8')
        self.send_header('Content-Length', str(len(data))); self.send_header('Cache-Control', 'no-store'); self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ('/', '/index.html'):
            return self.send(200, open(os.path.join(HERE, 'sparring.html'), 'rb').read(), 'text/html')
        if self.path == '/api/info': return self.send(200, json.dumps(info()))
        if self.path == '/api/ping':
            LIFE['seen'] = time.time(); return self.send(200, '{"app": "maia-sparring"}')
        if self.path == '/api/quit':
            self.send(200, '{}'); threading.Thread(target=self.server.shutdown, daemon=True).start(); return
        self.send(404, '{}')

    def do_POST(self):
        try:
            n = int(self.headers.get('Content-Length', 0))
            req = json.loads(self.rfile.read(n) or b'{}')
            if self.path == '/api/state': return self.send(200, json.dumps(state(req)))
            self.send(404, '{}')
        except Exception as e:
            self.send(400, json.dumps({'error': str(e)}))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=8765); ap.add_argument('--no-browser', action='store_true')
    ap.add_argument('--idle-exit', type=float, default=0, help='stop when no page has pinged for this many seconds (used by the .exe launcher)')
    a = ap.parse_args()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    ENG.get('newest')
    srv = None
    for port in [a.port] + [0]:
        try: srv = ThreadingHTTPServer(('127.0.0.1', port), H); break
        except OSError: continue
    url = f'http://127.0.0.1:{srv.server_address[1]}/'
    print(f'MaiaDraughts sparring board: {url}\nClose this window or press Ctrl+C to stop.', flush=True)
    if not a.no_browser: threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    if a.idle_exit > 0:
        started = time.time()
        def watch():
            while True:
                time.sleep(5)
                last = LIFE['seen'] or started
                if time.time() - last > a.idle_exit + (60 if LIFE['seen'] is None else 0):
                    print('No open board page, stopping.', flush=True); srv.shutdown(); return
        threading.Thread(target=watch, daemon=True).start()
    try: srv.serve_forever()
    except KeyboardInterrupt: pass


if __name__ == '__main__':
    main()
