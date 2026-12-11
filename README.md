# MaiaDraughts sparring board (browser version)

Play International Draughts (10×10) against MaiaDraughts, a net that plays like a human of the rating you pick.
Everything runs in your browser: the net with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/),
the rules and the tactical check in a web worker. No server, nothing to install. GitHub Pages serves the files.

The layout and features are those of the local sparring board (`sparring.html` / `sparring.py`):
rating sliders, "most likely" or "varied" move choice, what Maia expects, take back, flip, PDN download.
New here: the net loads once (about 17 MB), and "Load .onnx file…" tries a checkpoint from your computer
without publishing it.

## Layout

| Path | What |
|---|---|
| `site/index.html` | the page (same look as `sparring.html`) |
| `site/engine.js` | rules and move generation (port of `fastgen.py`), FMJD draw rules, labels, net encoding (port of `sparring.py`), tactical search |
| `site/worker.js` | web worker: runs the ONNX net and `engine.js` |
| `site/model.onnx`, `site/model.json` | the published net and its description |
| `tools/export_onnx.py` | `.pt` checkpoint → `site/model.onnx` + `site/model.json` |
| `tools/build_site.js` | builds `_site/` (site + ONNX Runtime Web files from npm) |
| `tests/` | the JavaScript engine is checked against the Python one |
| `.github/workflows/pages.yml` | test, build and publish on every push to `main` |

## Publish a new checkpoint

    pip install torch numpy onnx onnxruntime
    python tools/export_onnx.py E:\path\to\model.pt --check
    python tests/make_cases.py --ckpt E:\path\to\model.pt && gzip -f tests/cases.json   (optional: refreshes the net check)
    git add site/model.onnx site/model.json tests/cases.json.gz
    git commit -m "New net" && git push

The architecture (blocks, channels, history) is read from the checkpoint. Weights are stored as float16
(the training checkpoints are float16 too), the maths runs in float32. Pushing to `main` republishes the site
within a minute or two. Without the `make_cases.py` step the tests still check the rules, and skip the net comparison.

## Try it on your computer

    npm install
    npm run serve        → http://localhost:8000/
    npm test             → compares engine.js with the Python reference cases

## Checks

`npm test` replays reference cases made by `tests/make_cases.py` from the Python code:
move generation and `play` on 6,000 random positions (men and kings, many with multi-captures), in the same order;
the FMJD game-end rules on 360 random king endgames; and the full board state (legal moves, PDN labels, game end,
the net's move probabilities and outcome guess) along 120 random games. The net's probabilities match PyTorch to about 1e-4.

## Tactical check

As in the local board: a short alpha-beta search (material first, man 100, king 300, +1 per row advanced; captures
are always searched to the end, a forced move costs no depth) scores every legal move, and the net's probabilities
are blended with it: `logit = log p + weight × min(0, score − best + 0.25 man)`. Depth and weight follow Maia's rating
(`LEVELS` in `site/engine.js`): 1700 → depth 2, weight 1.5; up to 2400+ → depth 7, weight 7. It runs only for Maia's
own move, so browsing through the game stays fast. JavaScript is about ten times faster than the Python search, so the
browser gets a budget of 2.5 million positions or 5 seconds per move.
