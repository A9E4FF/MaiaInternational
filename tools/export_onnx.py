"""Export a MaiaDraughts checkpoint (.pt) to ONNX for the browser version of the sparring board.

    python tools/export_onnx.py path/to/model.pt            (writes site/model.onnx and site/model.json)
    python tools/export_onnx.py path/to/model.pt --out site --check

Needs: torch, numpy, onnx (and onnxruntime for --check). The architecture (blocks, channels, history)
is read from the weights, so checkpoints of any size from maia_draughts.py work.

ONNX inputs:  x  float32[N, 4*(1+hist), 10, 10]  board planes in the mover's frame (see site/engine.js)
              mb int64[N]  mover rating bin, ob int64[N]  opponent rating bin (maia_draughts.rating_bin)
ONNX outputs: policy float32[N, 2500] logits over from*50+to (mover's frame), wdl float32[N, 3] logits (loss, draw, win)
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
from maia_draughts import MaiaDraughts, BIN_EDGES


def load(path):
    raw = torch.load(path, map_location='cpu', weights_only=False)
    sd, meta = raw, {}
    if isinstance(raw, dict):
        for k in ('model', 'state_dict', 'model_state_dict', 'net'):
            if k in raw and isinstance(raw[k], dict): sd, meta = raw[k], raw; break
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    sd = {k[10:] if k.startswith('_orig_mod.') else k: v for k, v in sd.items()}
    planes, ch = sd['stem.0.weight'].shape[1], sd['stem.0.weight'].shape[0]
    blocks = len({k.split('.')[1] for k in sd if k.startswith('blocks.')})
    emb = sd['me.weight'].shape[1]
    m = MaiaDraughts(planes=planes, blocks=blocks, ch=ch, emb=emb)
    m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
    m.eval()
    step = meta.get('step') if isinstance(meta, dict) else None
    return m, dict(planes=planes, hist=planes // 4 - 1, blocks=blocks, channels=ch, emb=emb, step=step)


def half_storage(m):
    """Store large float32 weights as float16 and cast them back to float32 when the model loads.
    Halves the download; the arithmetic stays float32 (training checkpoints are float16 anyway)."""
    from onnx import helper, numpy_helper, TensorProto
    g = m.graph; casts = []
    for init in g.initializer:
        if init.data_type != TensorProto.FLOAT: continue
        arr = numpy_helper.to_array(init)
        if arr.size < 1024: continue
        name = init.name; h = numpy_helper.from_array(arr.astype(np.float16), name + '__fp16')
        init.CopyFrom(h)
        casts.append(helper.make_node('Cast', [name + '__fp16'], [name], to=TensorProto.FLOAT, name=name + '__cast'))
    nodes = casts + list(g.node)
    del g.node[:]; g.node.extend(nodes)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('ckpt')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(HERE), 'site'))
    ap.add_argument('--fp32', action='store_true', help='store weights as float32 (twice the download; default float16 storage, float32 maths)')
    ap.add_argument('--check', action='store_true', help='compare ONNX Runtime with PyTorch on random inputs')
    a = ap.parse_args()
    model, info = load(a.ckpt)
    os.makedirs(a.out, exist_ok=True)
    onnx_path = os.path.join(a.out, 'model.onnx')
    x = torch.zeros(1, info['planes'], 10, 10); mb = torch.tensor([4]); ob = torch.tensor([4])
    kw = dict(input_names=['x', 'mb', 'ob'], output_names=['policy', 'wdl'], opset_version=17,
              dynamic_axes={'x': {0: 'n'}, 'mb': {0: 'n'}, 'ob': {0: 'n'}, 'policy': {0: 'n'}, 'wdl': {0: 'n'}})
    try: torch.onnx.export(model, (x, mb, ob), onnx_path, dynamo=False, **kw)
    except TypeError: torch.onnx.export(model, (x, mb, ob), onnx_path, **kw)
    # keep everything in one file (no external .data next to it)
    import onnx
    m = onnx.load(onnx_path, load_external_data=True)
    if not a.fp32: half_storage(m)
    onnx.save_model(m, onnx_path, save_as_external_data=False)
    if os.path.exists(onnx_path + '.data'): os.remove(onnx_path + '.data')
    meta = dict(info, bins=BIN_EDGES, source=os.path.basename(a.ckpt),
                saved=time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(a.ckpt))),
                exported=time.strftime('%Y-%m-%d %H:%M'), bytes=os.path.getsize(onnx_path))
    json.dump(meta, open(os.path.join(a.out, 'model.json'), 'w'), indent=1)
    print(f'wrote {onnx_path} ({meta["bytes"] / 1e6:.1f} MB): {info["blocks"]} blocks x {info["channels"]} ch, history {info["hist"]}')
    if a.check:
        import onnxruntime as ort
        s = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        rng = np.random.default_rng(0); worst = 0.0
        for n in (1, 7):
            xx = (rng.random((n, info['planes'], 10, 10)) < .15).astype(np.float32)
            b1 = rng.integers(0, 9, n); b2 = rng.integers(0, 9, n)
            p, v = s.run(None, {'x': xx, 'mb': b1, 'ob': b2})
            with torch.no_grad(): tp, tv = model(torch.from_numpy(xx), torch.from_numpy(b1), torch.from_numpy(b2))
            worst = max(worst, float(np.abs(p - tp.numpy()).max()), float(np.abs(v - tv.numpy()).max()))
        print(f'ONNX Runtime vs PyTorch: max abs difference {worst:.2e}')
        if worst > 1e-3: sys.exit('mismatch')


if __name__ == '__main__':
    main()
