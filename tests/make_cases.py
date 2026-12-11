"""Reference cases from the Python engine for tests/check.js.

    python tests/make_cases.py --ckpt path/to/model.pt [--games 300] [--positions 20000] && gzip -f tests/cases.json

Run it again after a new export (the net predictions are compared too), then npm test.

1. Random positions (men and kings scattered on the board): fastgen.gen output, in order, and play() results.
2. Random games played to the end: sparring.state() for many plies (legal moves, labels, FMJD game end and,
   with --ckpt, the net's move probabilities).
"""
import argparse, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'tools'))
import fastgen as F

ap = argparse.ArgumentParser(); ap.add_argument('--ckpt'); ap.add_argument('--games', type=int, default=300)
ap.add_argument('--positions', type=int, default=20000); ap.add_argument('--out', default=os.path.join(HERE, 'cases.json'))
a = ap.parse_args(); R = random.Random(1)

pos = []
for _ in range(a.positions):
    b = [0] * 51; n = R.randint(2, 30); kp = R.choice([0, 0.1, 0.3, 0.7])
    for s in R.sample(range(1, 51), n):
        white = R.random() < .5; king = R.random() < kp
        if not king and (white and s <= 5 or not white and s >= 46): king = True
        b[s] = (2 if king else 1) if white else (4 if king else 3)
    w = R.random() < .5; L = F.gen(b, w)
    pos.append({'b': b, 'w': w, 'moves': [[list(p), list(c)] for p, c in L],
                'after': [F.play(b, m, w) for m in L[:3]]})

games = []
if a.games:
    import sparring as S
    if a.ckpt:
        net = S.Net(a.ckpt); S.ENG.get = lambda choice: net
    for gi in range(a.games):
        b, w = F.start(), True; moves = []; rating = R.choice([1700, 1900, 2100, 2300, 2500]); opp = R.choice([0, 1600, 2000, 2400])
        samples = []
        for ply in range(400):
            L = F.gen(b, w)
            # prefer king moves late in the game so the king-move and endgame draw rules come up
            if ply in (0, 3, 17) or R.random() < .06 or not L:
                st = S.state({'moves': moves, 'rating': rating, 'opp': opp, 'predict': bool(a.ckpt)})
                samples.append({'ply': ply, 'rating': rating, 'opp': opp, 'state': st})
            if not L: break
            kings = [m for m in L if b[m[0][0]] in (2, 4)]
            m = R.choice(kings) if kings and R.random() < .8 else R.choice(L)
            moves.append((tuple(m[0]), tuple(m[1]))); b = F.play(b, m, w); w = not w
            if len(moves) % 8 == 0 or len(moves) > 60:
                hist, _ = S.replay(moves)
                if S.outcome(hist, moves): break
        st = S.state({'moves': moves, 'rating': rating, 'opp': opp, 'predict': bool(a.ckpt)})
        samples.append({'ply': len(moves), 'rating': rating, 'opp': opp, 'state': st})
        games.append({'moves': [[list(p), list(c)] for p, c in moves], 'samples': samples})
# 3. FMJD draw rules on sparse king endgames (not reachable quickly from the start position by random play)
ends3 = []
if a.games:
    for _ in range(a.games * 3):
        b = [0] * 51; nw = R.randint(1, 4); nb = R.randint(1, 4)
        for i, s in enumerate(R.sample(range(6, 46), nw + nb)):
            b[s] = (2 if R.random() < .9 else 1) if i < nw else (4 if R.random() < .9 else 3)
        w = R.random() < .5; hist = [(b, w)]; moves = []; res = []
        for ply in range(200):
            L = F.gen(b, w)
            if not L: break
            m = R.choice(L); moves.append((tuple(m[0]), tuple(m[1]))); b = F.play(b, m, w); w = not w; hist.append((b, w))
            o = S.outcome(hist, moves); res.append(list(o) if o else None)
            if o: break
        ends3.append({'hist': [[h[0], h[1]] for h in hist], 'moves': [[list(p), list(c)] for p, c in moves], 'res': res})
import time
model = time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(a.ckpt))) if a.ckpt else None  # = 'saved' in site/model.json
json.dump({'outcomes': ends3, 'positions': pos, 'games': games, 'net': bool(a.ckpt), 'model': model}, open(a.out, 'w'))
ends = {}
for g in games:
    o = g['samples'][-1]['state']['over']; k = o['reason'].split(':')[0] if o else 'unfinished'; ends[k] = ends.get(k, 0) + 1
for e in ends3:
    o = e['res'][-1] if e['res'] else None; k = o[1].split(',')[0] if o else 'unfinished'; ends[k] = ends.get(k, 0) + 1
print(f'{len(pos)} positions, {len(games)} games, game ends: {ends}')
