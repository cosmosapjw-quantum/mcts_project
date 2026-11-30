from base61 import *
import torch,time,sys,platform
from torch import nn
from torch.nn import functional as F
from numpy.lib.stride_tricks import sliding_window_view
R=B/'mqft_restore60_20261126'
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
PER=np.array([np.rot90(g,k).ravel() for g in (np.arange(81).reshape(9,9),np.fliplr(np.arange(81).reshape(9,9))) for k in range(4)])
class BoardNet(nn.Module):
 def __init__(self):
  super().__init__();self.body=nn.Sequential(nn.Conv2d(2,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,16,3,padding=1),nn.ReLU());self.policy=nn.Conv2d(16,1,1);self.value=nn.Sequential(nn.Flatten(),nn.Linear(1296,24),nn.ReLU(),nn.Linear(24,1),nn.Tanh())
 def forward(self,x):
  h=self.body(x);l=self.policy(h).flatten(1);return l.masked_fill(x.sum(1).flatten(1).bool(),-1e9),self.value(h).flatten()
def ck(e,k,a,b,tol=1e-9):
 d=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));e[k]=max(e.get(k,0.),d);assert d<tol,(k,d)
def ent(p):
 return -np.sum(p*np.log(np.where(p>0,p,1)),axis=-1)
@torch.no_grad()
def pred(m,x):
 ps=[];vs=[]
 for i in range(0,len(x),256):
  l,v=m(torch.from_numpy(np.ascontiguousarray(x[i:i+256])));ps.append(torch.softmax(l,1).numpy().astype(np.float64));vs.append(v.numpy().astype(np.float64))
 return np.concatenate(ps),np.concatenate(vs)
def direct(state,x):
 w={k:v.detach().numpy().astype(np.float64) for k,v in state.items()}
 a=x.astype(np.float64)
 for i in [0,2,4]:
  win=sliding_window_view(np.pad(a,((0,0),(0,0),(1,1),(1,1))),(3,3),axis=(2,3))
  a=np.maximum(np.einsum('ncyxij,ocij->noyx',win,w[f'body.{i}.weight'])+w[f'body.{i}.bias'][None,:,None,None],0)
 l=np.einsum('ncyx,oc->noyx',a,w['policy.weight'][:,:,0,0]).reshape(-1,81)+w['policy.bias'];l=np.where(x.sum(1).reshape(-1,81)>0,-np.inf,l);p=np.exp(l-l.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
 v=np.maximum(a.reshape(len(a),-1)@w['value.1.weight'].T+w['value.1.bias'],0);v=np.tanh(v@w['value.3.weight'].T+w['value.3.bias']).ravel()
 return p,v
def metric(p,v,y,z,e):
 h=ent(y.astype(np.float64));p0=np.where(y>0,p,1);assert np.min(p0)>0
 ce=-np.sum(y*np.log(p0),1);kl=np.sum(y*np.log(np.where(y>0,y,1)/p0),1);ck(e,'CE_KL',ce,h+kl);assert np.min(kl)>-1e-7
 return np.stack([ce,h,kl,(v-z)**2,np.sum((p-y)**2,1),ce+(v-z)**2],1)
def game_means(a,g):return np.stack([a[g==k].mean(0) for k in np.unique(g)])
def ci_boot(a,seed):
 a=np.asarray(a);rng=np.random.default_rng(seed);n=len(a);v=a[rng.integers(0,n,(10000,n))].mean(1);return np.stack([a.mean(0),*np.quantile(v,[.025,.975],axis=0)]).tolist()
def main():
 t=time.monotonic();a=read(S/'TRAINING108.json');e={};models=[];rows=[];out={};line=[]
 for g,r in enumerate(a['lineage']):
  p=R/'checkpoints'/f'g{g}.pt';b=p.with_suffix('.bin');assert sha(p)==r['checkpoint_sha'] and sha(b)==r['weights_sha'];c=torch.load(p,weights_only=True,map_location='cpu');m=BoardNet();m.load_state_dict(c['model']);m.eval()
  arr=np.concatenate([v.detach().numpy().ravel() for v in c['model'].values()]).astype('<f4');assert arr.tobytes()==b.read_bytes() and len(arr)==36114 and c['parent_sha256']==r['parent_sha']
  if g:
   assert c['parent_sha256']==a['lineage'][g-1]['checkpoint_sha'] and c['generation']==g and c['steps']==[0,300,300,800][g] and c['dataset_sha256']==sha(R/f'SELF{g}_VERIFIED.json')
   assert c['registration_sha256']==sha(R/('SCALE_REGISTRATION.json' if g==3 else 'REGISTRATION.json'))
   opt=c['optimizer'];steps=sorted({int(v['step'].item()) for v in opt['state'].values()});assert steps==[[0],[300],[600],[1400]][g]
  else:steps=sorted({int(v['step'].item()) for v in c['optimizer']['state'].values()}) if 'optimizer' in c else []
  line.append(dict(generation=g,parameter_count=len(arr),optimizer_steps_in_checkpoint=steps,checkpoint_sha=sha(p),weights_sha=sha(b),parent_sha=c['parent_sha256']));models.append((m,c['model']))
 counts=0;direct_n=0
 for i in [1,2,3]:
  with np.load(S/f'VAL{i}_108.npz') as f:x=f['x'];y=f['pi'];z=f['z'];game=f['game'];safe=f['safe']
  assert safe.all()
  met=[];raw=[]
  for g,(m,state) in enumerate(models):
   pp=[];vv=[]
   for perm in PER:
    xx=x.reshape(-1,2,81)[:,:,perm].reshape(-1,2,9,9);p,v=pred(m,xx);p=p[:,np.argsort(perm)];pp.append(p);vv.append(v);counts+=len(x)
   pp=np.array(pp);vv=np.array(vv);pm=pp.mean(0);vm=vv.mean(0);ck(e,'probability_norm',pp.sum(2),1,1e-6);assert not pp[:,x.sum(1).reshape(-1,81)>0].any()
   m0=metric(pp[0],vv[0],y,z,e);m1=metric(pm,vm,y,z,e);mo=np.array([metric(p,v,y,z,e) for p,v in zip(pp,vv)]).mean(0);gap=mo-m1
   assert np.min(gap[:,[0,2,3,4,5]])>-1e-7
   ck(e,'value_ensemble_Jensen',gap[:,3],vv.var(0));ck(e,'Brier_ensemble_Jensen',gap[:,4],np.sum(pp.var(0),1))
   # Jensen regret for policy mixture = sum pi (log avg p - mean log p)
   qp=np.where(y[None]>0,pp,1);qa=np.where(y>0,pm,1);ck(e,'policy_ensemble_Jensen',gap[:,0],np.sum(y*(np.log(qa)-np.log(qp).mean(0)),1))
   p,v=direct(state,x[:16]);ck(e,'independent_numpy_policy',p,pp[0,:16],2e-6);ck(e,'independent_numpy_value',v,vv[0,:16],5e-6);direct_n+=len(p)
   # direct original model same heldout endpoints; keep dataset identity.
   score=game_means(m0,game).mean(0)
   if g in [i-1,i]:
    target=next(c['validation'] for c in a['cuts'] if c['generation']==i and c['step']==(0 if g==i-1 else [0,300,300,800][i]));ck(e,'archived_validation_endpoint',score[[0,3,5]],[target[k] for k in ['policy_loss','value_loss','total_loss']],2e-6)
   met.append(np.stack([m0,m1,mo]));raw.append(np.stack([vv[0],vm]))
   rows.append(dict(dataset=i,checkpoint=g,games=len(np.unique(game)),positions=len(x),single_ci=ci_boot(game_means(m0,game),108000+i*100+g),ensemble_ci=ci_boot(game_means(m1,game),108000+i*100+g),mean_orientation_ci=ci_boot(game_means(mo,game),108000+i*100+g),ensemble_gain_over_single_ci=ci_boot(game_means(m0-m1,game),108010+i*100+g),jensen_gap_ci=ci_boot(game_means(gap,game),108020+i*100+g),mean_policy_TV=float(np.mean(.5*abs(pp[0]-pm).sum(1))),mean_abs_value=float(np.mean(abs(vv[0]-vm)))))
  met=np.array(met);out[f'M{i}']=met;out[f'V{i}']=np.array(raw);out[f'G{i}']=game
  # all checkpoint-pair contrasts on exactly the same game blocks
  for g in range(1,4):
   for h in range(g):
    delta=game_means(met[h,0]-met[g,0],game)
    next(r for r in rows if r['dataset']==i and r['checkpoint']==g).setdefault('vs',{})[str(h)]=ci_boot(delta,108030+i*100+g*4+h)
 np.savez_compressed(S/'EVALUATION108.npz',**out)
 dump(S/'EVALUATION108.json',dict(status='PASS_SCOPED',rows=rows,lineage=line,fields=['CE','target_H','KL','value_MSE','target_Brier','total'],orientation_evaluations=counts,independent_numpy_positions=direct_n,checks=e,software=dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,platform=platform.platform()),array_sha=sha(S/'EVALUATION108.npz'),elapsed_s=time.monotonic()-t,scope='All four preserved models on fixed three R60 validation cohorts, unknown R23 overlap, same game weights, post hoc audit not new external population. D4 arithmetic ensemble is a comparator only.'))
 print('EVAL',counts,direct_n,e,flush=True)
 for r in rows:print('FIXED',r['dataset'],r['checkpoint'],r['single_ci'][0],r['ensemble_ci'][0],flush=True)
if __name__=='__main__':main()
