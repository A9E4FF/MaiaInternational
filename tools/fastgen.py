"""Fast International draughts move generation. Board: list of 51 ints, index 1..50.
0 empty, 1 white man, 2 white king, 3 black man, 4 black king. Moves: (path tuple, captured tuple)."""
DIRS=[(-1,-1),(-1,1),(1,-1),(1,1)]
def _rc(s):
    r=(s-1)//5; c=(s-1)%5; return r,(2*c+1 if r%2==0 else 2*c)
_SQ={_rc(s):s for s in range(1,51)}
NB=[[0]*4 for _ in range(51)]
RAY=[[()]*4 for _ in range(51)]
for s in range(1,51):
    r,x=_rc(s)
    for k,(dr,dx) in enumerate(DIRS):
        NB[s][k]=_SQ.get((r+dr,x+dx),0)
        ray=[]; rr,xx=r+dr,x+dx
        while (rr,xx) in _SQ: ray.append(_SQ[(rr,xx)]); rr+=dr; xx+=dx
        RAY[s][k]=tuple(ray)
def start():
    b=[0]*51
    for s in range(1,21): b[s]=3
    for s in range(31,51): b[s]=1
    return b
def gen(b,white):
    own=(1,2) if white else (3,4); opp=(3,4) if white else (1,2)
    caps=[]; best=0
    for s in range(1,51):
        p=b[s]
        if p not in own: continue
        king=p in (2,4)
        b[s]=0
        stack=[(s,(s,),())]
        while stack:
            cur,path,cap=stack.pop(); found=False
            for k in range(4):
                if king:
                    ray=RAY[cur][k]; i=0
                    while i<len(ray) and b[ray[i]]==0: i+=1
                    if i>=len(ray) or b[ray[i]] not in opp or ray[i] in cap: continue
                    t=ray[i]; j=i+1
                    while j<len(ray) and b[ray[j]]==0:
                        found=True; stack.append((ray[j],path+(ray[j],),cap+(t,))); j+=1
                else:
                    t=NB[cur][k]
                    if not t or b[t] not in opp or t in cap: continue
                    l=NB[t][k]
                    if not l or b[l]!=0: continue
                    found=True; stack.append((l,path+(l,),cap+(t,)))
            if not found and cap:
                if len(cap)>best: best=len(cap); caps=[(path,cap)]
                elif len(cap)==best: caps.append((path,cap))
        b[s]=p
    if caps:
        # dedupe identical (from,to,captured set)
        seen=set(); out=[]
        for m in caps:
            key=(m[0][0],m[0][-1],frozenset(m[1]))
            if key not in seen: seen.add(key); out.append(m)
        return out
    mv=[]; fw=(0,1) if white else (2,3)
    for s in range(1,51):
        p=b[s]
        if p not in own: continue
        if p in (2,4):
            for k in range(4):
                for t in RAY[s][k]:
                    if b[t]: break
                    mv.append(((s,t),()))
        else:
            for k in fw:
                t=NB[s][k]
                if t and b[t]==0: mv.append(((s,t),()))
    return mv
def play(b,m,white):
    b=b[:]; path,cap=m; p=b[path[0]]; b[path[0]]=0
    for c in cap: b[c]=0
    t=path[-1]
    if white and p==1 and t<=5: p=2
    if not white and p==3 and t>=46: p=4
    b[t]=p; return b
