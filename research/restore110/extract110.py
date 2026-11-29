from common110 import *
import gzip
from collections import defaultdict
R=B/'mqft_restore86_20261127';R90=B/'mqft_restore90_20261128'
def one(r):
 f=B/r['path'];assert sha(f)==r['sha256'] and f.stat().st_size==r['bytes']
 with gzip.open(f,'rt') as z:q=__import__('json').load(z)
 j=q['input'];tr=q['trace'];es=tr['events'];b=len(es);g=r['family'];N=225 if g==2 else 81
 assert b==r.get('budget',128) and j['seed']==r['seed'] and j['core']==r['core'] and j['rep']==r['rep']
 cs={c['k']:c for c in tr['cuts']};assert set(cs)=={k for k in [4,8,16,32,64,128] if k<=b}
 pr=np.array(cs[4]['prior']);legal=np.flatnonzero(pr>0);assert set(legal)==set(range(N))-set(j['moves']);src=j['sources'];assert len(src)==2 and set(src)<=set(legal)
 A=np.array([e['actions'][0] for e in es]);Z=np.array([e['root_value'] for e in es]);hit=np.isin(A,src)
 n=np.zeros(N,int);w=np.zeros(N);s2=np.zeros(N);err={};states=[];probs=[];waves=[];ps=[];lp=0.;ids=[];depth=[]
 for t in range(0,b+1,4):
  Q=np.divide(w.astype(np.float32),n.astype(np.float32),out=np.zeros(N,np.float32),where=n>0)
  score=Q+np.float32(1.4)*pr.astype(np.float32)*np.sqrt(np.float32(t))/(np.float32(1)+n.astype(np.float32))
  sc=score[legal].astype(float);p=np.exp((sc-sc.max())*10/3);p/=p.sum();p0=float(p[np.isin(legal,src)].sum())
  if t and t%8==0:
   m=w.sum()/t;v=s2.sum()/t-m*m;ck(err,'variance',v,np.mean((Z[:t]-m)**2));assert -1e-10<=v<=1+1e-10
   c=n[src].sum()/t;states.append([3*np.digitize(c,[1/16,1/4])+np.digitize(m,[-.2,.2]),p0,max(0.,v),c,m,float(p@((sc-p@sc)**2)),float(np.sum(p*p)),len(set(A[:t])),float(np.mean(depth))])
  if t==b:break
  for k in range(t,t+4):
   e=es[k];l=e['root_selection']['law'];a=np.asarray(l['actions']);s=np.asarray(l['scores']);q0=np.asarray(l['p']);ix=np.argsort(a)
   assert np.array_equal(a[ix],legal) and all(l['active']) and l['kind']=='iid' and l['proposal']=='p' and l['beta_p']==10/3 and l['beta_q']==10/3 and l['logit_h']==0 and l['t']==k and e['complete_seq']==k
   assert e['phase']==t//4+1 and e['root_selection']['clock']==2*t+k-t and e['root_backup_clock']==2*t+4+k-t
   ck(err,'root_score',s,score[a],3e-6);v0=np.exp((s-s.max())*10/3);v0/=v0.sum();ck(err,'softmax',v0,q0,2e-12);ck(err,'frozen_wave',q0[ix],p,2e-7)
   pick=l['picked'];assert a[pick]==A[k] and np.searchsorted(np.cumsum(q0),l['u'],side='right')==pick
   lp+=math.log(q0[pick]);ck(err,'path_log',lp,l['log_p_path'],1e-9)
   pa=e['actions'];assert len(pa)>=1 and len(set(pa))==len(pa) and not set(pa)&set(j['moves']) and all(0<=x<N for x in pa)
   assert Z[k]==(-1)**len(pa)*e['leaf_value'] and abs(Z[k])<=1+1e-9
   # Verify terminal and evaluator identities on newly acquired traces and compatibility controls.
   if r.get('stage')==110:
    L=15 if g==2 else 9;bx=np.zeros(N,np.int8)
    for i,ac in enumerate(j['moves']):bx[ac]=1+i%2
    terminal=False
    for i,ac in enumerate(pa):
     assert bx[ac]==0 and not terminal;bx[ac]=1+(len(j['moves'])+i)%2
     yy,xx=divmod(ac,L);col=bx[ac];won=False
     for dy,dx in [(1,0),(0,1),(1,1),(1,-1)]:
      nn=1
      for sg in [-1,1]:
       y,x=yy+sg*dy,xx+sg*dx
       while 0<=y<L and 0<=x<L and bx[y*L+x]==col:nn+=1;y+=sg*dy;x+=sg*dx
      won|=nn>=5
     terminal=won or np.all(bx!=0)
    assert bool(e['terminal'])==terminal
    if terminal:assert e['eval_id'] is None and e['leaf_value']==(-1 if won else 0)
    else:
     i=e['eval_id'];assert i is not None;rec=tr['evaluations'][i];assert rec['state_hash']==e['leaf_hash'] and rec['side']==(-1)**(len(j['moves'])+len(pa)) and rec['delivered' if g==2 else 'value']==e['leaf_value'];ids.append(i)
   depth.append(len(pa))
   if k==t:probs.append(float(q0[np.isin(a,src)].sum()))
  for k in range(t,t+4):n[A[k]]+=1;w[A[k]]+=Z[k];s2[A[k]]+=Z[k]**2
  waves.append([int(hit[t:t+4].sum()),float(Z[t:t+4].sum())])
  if t+4 in cs:
   c=cs[t+4];assert np.array_equal(c['n'],n) and np.array_equal(c['prior'],pr);ck(err,'cut_w',c['w'],w);ck(err,'cut_s2',c['s2'],s2)
 if r.get('stage')==110:assert sorted(ids)==list(range(1,len(tr['evaluations'])))
 # Record actual sector p rather than reconstruction at nonterminal clocks.
 for i,v in enumerate(states[:-1]):
  ck(err,'next_p',v[1],probs[2*(i+1)],2e-7);v[1]=probs[2*(i+1)]
 return dict(r),np.array(states),np.array(waves),np.array(probs),A,Z,err
def reduce(rows,name):
 out=[];e={}
 with cf.ProcessPoolExecutor(max_workers=8) as pool:
  for i,r in enumerate(pool.map(one,rows,chunksize=8)):
   out.append(r)
   if (i+1)%576==0:print(name,i+1,flush=True)
 for x in out:
  for k,v in x[-1].items():e[k]=max(e.get(k,0.),v)
 # split actual budgets; no prefix reused as independent B64 history.
 groups={}
 for b in sorted({len(x[4]) for x in out}):
  rr=[x for x in out if len(x[4])==b];M=np.array([[x[0][k] for k in ['group','family','core','stage','rep']] for x in rr]);F,W,P,A,Z=map(np.stack,zip(*(x[1:-1] for x in rr)))
  groups[b]=(M,F,W,P,A,Z)
  np.savez_compressed(S/f'{name}_B{b}.npz',meta=M,features=F,waves=W,prob=P,actions=A,marks=Z)
 dump(S/f'{name}_AUDIT.json',dict(raw_receipts=rows,checks=e,arrays={str(b):sha(S/f'{name}_B{b}.npz') for b in groups}))
 print(name,'COMPLETE',len(rows),e,flush=True)
 return groups
def main():
 src={};a=read(pin(86,'AUDIT86.json',src));q=read(pin(90,'PATH90.json',src));p=pin(86,'WAVES86.npz',src);p90=pin(90,'PATH90.npz',src);p102=pin(102,'STATE102.npz',src)
 rows=a['raw_receipts'];assert len(rows)==7488 and {r['path']:r['sha256'] for r in rows}=={r['path']:r['sha256'] for r in q['raw_receipts']}
 M,F,W,P,A,Z=reduce(rows,'HISTORY110')[128]
 with np.load(p) as z:assert np.array_equal(M,z['meta']) and np.array_equal(W[:,:,0],z['count']) and np.max(abs(W[:,:,1]-z['mark']))<1e-14 and np.max(abs(P-z['prob']))<1e-14
 with np.load(p90) as z:assert np.array_equal(M,z['meta']) and np.array_equal(A,z['actions']) and np.array_equal(Z,z['marks'])
 with np.load(p102) as z:assert np.array_equal(M,z['meta']) and np.array_equal(F[:,:,0],z['state'])
 dump(S/'HISTORY_SOURCE110.json',src)
if __name__=='__main__':main()
