"""Maia-style human move model for International Draughts (10x10).
Data: the .npy directory made by pack_positions.py (or build_positions.py shards).
  python maia_draughts.py train --data positions_npy --out run1 [--steps 200000 --batch 1024 --blocks 6 --channels 128]
  python maia_draughts.py eval  --data positions_npy --ckpt run1/model.pt
Design (see the plan doc): side-to-move board planes + 2 history positions, mover and opponent
FMJD rating-bin embeddings that modulate every residual block, policy over from*50+to (masked to legal moves),
win/draw/loss value head.
"""
import argparse,os,time,json
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

# ---------- data ----------
def _coords():
    rc=np.zeros((50,2),dtype=np.int64)
    for i in range(50):
        r=i//5; c=i%5; rc[i]=(r, 2*c+1 if r%2==0 else 2*c)
    return rc
RC=_coords()
BIN_EDGES=[1800,1900,2000,2100,2200,2300,2400]   # bin 0 = unknown, 1 = <1800, ..., 8 = 2400+
NBINS=len(BIN_EDGES)+2
def rating_bin(e):
    e=np.asarray(e); b=np.searchsorted(BIN_EDGES,e,side='right')+1
    return np.where(e<=0,0,b)
class Positions:
    def __init__(s,path,in_ram=True):
        # in_ram: read everything into memory (about 6.6 GB); random batches from a memory map are disk-bound
        s.a={k[:-4]:np.load(os.path.join(path,k),mmap_mode=None if in_ram else 'r') for k in os.listdir(path) if k.endswith('.npy')}
        s.n=len(s.a['move'])
    def idx(s,split,min_legal=1):
        sp=np.asarray(s.a['split']); ok=sp==split
        if min_legal>1:
            p=np.asarray(s.a['legal_ptr']); ok&=(p[1:]-p[:-1])>=min_legal
        return np.nonzero(ok)[0]
    def batch(s,rows,hist=2):
        rows=np.sort(rows); a=s.a; B=len(rows)
        x=np.zeros((B,4*(1+hist),10,10),dtype=np.float32)
        game=np.asarray(a['game'][rows])
        for h in range(hist+1):
            src=rows-h; valid=(src>=0)
            if h: valid&=np.asarray(a['game'][np.maximum(src,0)])==game
            bd=np.asarray(a['board'][np.maximum(src,0)]).astype(np.int64)
            if h%2==1:   # previous position is from the opponent's view: rotate and swap colours
                bd=bd[:,::-1]; bd=np.where(bd==0,0,np.where(bd<=2,bd+2,bd-2))
            bi,si=np.nonzero((bd>0)&valid[:,None])
            x[bi,4*h+bd[bi,si]-1,RC[si,0],RC[si,1]]=1
        ptr=np.asarray(a['legal_ptr']); st,en=ptr[rows],ptr[rows+1]; ln=en-st
        rid=np.repeat(np.arange(B),ln); off=np.arange(ln.sum())-np.repeat(np.cumsum(ln)-ln,ln)
        lm=np.asarray(a['legal'][st.repeat(ln)+off]).astype(np.int64)
        mask=np.zeros((B,2500),dtype=bool); mask[rid,lm]=True
        return dict(x=torch.from_numpy(x),mask=torch.from_numpy(mask),
            move=torch.from_numpy(np.asarray(a['move'][rows]).astype(np.int64)),
            mb=torch.from_numpy(rating_bin(np.asarray(a['mover_elo'][rows]))),
            ob=torch.from_numpy(rating_bin(np.asarray(a['opp_elo'][rows]))),
            res=torch.from_numpy(np.asarray(a['result'][rows]).astype(np.int64)),
            nlegal=torch.from_numpy(ln))

# ---------- model ----------
class Block(nn.Module):
    def __init__(s,c,e):
        super().__init__()
        s.c1=nn.Conv2d(c,c,3,padding=1,bias=False); s.b1=nn.BatchNorm2d(c)
        s.c2=nn.Conv2d(c,c,3,padding=1,bias=False); s.b2=nn.BatchNorm2d(c)
        s.film=nn.Linear(e,2*c)
    def forward(s,x,z):
        g,b=s.film(z).chunk(2,-1)
        y=Fn.relu(s.b1(s.c1(x)))
        y=s.b2(s.c2(y))*(1+g[:,:,None,None])+b[:,:,None,None]
        return Fn.relu(x+y)
class MaiaDraughts(nn.Module):
    def __init__(s,planes=12,blocks=6,ch=128,emb=64):
        super().__init__()
        s.me=nn.Embedding(NBINS,emb); s.oe=nn.Embedding(NBINS,emb)
        s.stem=nn.Sequential(nn.Conv2d(planes,ch,3,padding=1,bias=False),nn.BatchNorm2d(ch),nn.ReLU())
        s.blocks=nn.ModuleList([Block(ch,2*emb) for _ in range(blocks)])
        s.pol=nn.Conv2d(ch,32,1); s.pfc=nn.Linear(32*100,2500)
        s.val=nn.Conv2d(ch,4,1); s.vfc=nn.Sequential(nn.Linear(400+2*emb,128),nn.ReLU(),nn.Linear(128,3))
    def forward(s,x,mb,ob):
        z=torch.cat([s.me(mb),s.oe(ob)],-1); h=s.stem(x)
        for blk in s.blocks: h=blk(h,z)
        p=s.pfc(Fn.relu(s.pol(h)).flatten(1))
        v=s.vfc(torch.cat([Fn.relu(s.val(h)).flatten(1),z],-1))
        return p,v

def losses(model,bt,dev):
    p,v=model(bt['x'].to(dev),bt['mb'].to(dev),bt['ob'].to(dev))
    p=p.masked_fill(~bt['mask'].to(dev),-1e9)
    mv=bt['move'].to(dev); lp=Fn.cross_entropy(p,mv)
    res=bt['res'].to(dev); known=res>=-1
    lv=Fn.cross_entropy(v[known],(res[known]+1)) if known.any() else p.sum()*0
    acc=(p.argmax(-1)==mv).float()
    return lp,lv,acc

def evaluate(model,D,rows,dev,bs=2048):
    model.eval(); stats={}
    with torch.no_grad():
        for i in range(0,len(rows),bs):
            bt=D.batch(rows[i:i+bs]); _,_,acc=losses(model,bt,dev)
            for b,a in zip(bt['mb'].tolist(),acc.tolist()):
                s=stats.setdefault(b,[0,0]); s[0]+=a; s[1]+=1
    model.train()
    tot=sum(v[0] for v in stats.values())/max(1,sum(v[1] for v in stats.values()))
    names=['unknown','<1800']+[f'{e}-{e+99}' for e in BIN_EDGES[:-1]]+['2400+']
    return tot,{names[k]:(round(v[0]/v[1],4),v[1]) for k,v in sorted(stats.items())}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--data',required=True)
    ap.add_argument('--out',default='run'); ap.add_argument('--ckpt'); ap.add_argument('--steps',type=int,default=200000)
    ap.add_argument('--batch',type=int,default=1024); ap.add_argument('--blocks',type=int,default=6)
    ap.add_argument('--channels',type=int,default=128); ap.add_argument('--lr',type=float,default=1e-3)
    ap.add_argument('--eval_every',type=int,default=5000); ap.add_argument('--eval_n',type=int,default=100000)
    ap.add_argument('--threads',type=int,default=os.cpu_count())
    a=ap.parse_args(); dev='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(a.threads)
    D=Positions(a.data); rng=np.random.default_rng(0)
    val=D.idx(1,min_legal=2); val=rng.choice(val,min(a.eval_n,len(val)),replace=False)
    model=MaiaDraughts(blocks=a.blocks,ch=a.channels).to(dev)
    if a.cmd=='eval':
        model.load_state_dict(torch.load(a.ckpt,map_location=dev)); print(evaluate(model,D,np.sort(val),dev)); return
    tr=D.idx(0); os.makedirs(a.out,exist_ok=True)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=a.lr,total_steps=a.steps,pct_start=0.02)
    print(f'{dev}: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params, {len(tr)} train positions')
    t0=time.time()
    import threading,queue
    q=queue.Queue(maxsize=8)
    def producer(seed):
        r=np.random.default_rng(seed)
        while True: q.put(D.batch(r.choice(tr,a.batch)))
    for w in range(2): threading.Thread(target=producer,args=(w+1,),daemon=True).start()
    json.dump(dict(blocks=a.blocks,channels=a.channels,hist=2,bins=BIN_EDGES),open(os.path.join(a.out,'config.json'),'w'))
    for step in range(1,a.steps+1):
        bt=q.get()
        lp,lv,acc=losses(model,bt,dev); loss=lp+lv
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step%100==0: print(f'step {step} policy {lp.item():.3f} value {lv.item():.3f} acc {acc.mean().item():.3f} {time.time()-t0:.0f}s',flush=True)
        if step%a.eval_every==0 or step==a.steps:
            tot,per=evaluate(model,D,np.sort(val),dev); print('VAL top-1 (>=2 legal moves)',round(tot,4),json.dumps(per),flush=True)
            torch.save(model.state_dict(),os.path.join(a.out,'model.pt'))
if __name__=='__main__': main()
