from common117 import *
from scipy.optimize import minimize
from scipy.special import xlogy
# Simulator independently specifies a dimensionless generator ratio and preparation visibility.
def acquire():
 rng=np.random.default_rng(1170001);data=[]
 for batch in range(4):
  for d in [.25,.6,1.1]:
   for axis in [0,1]:
    p=(1+.82*(math.cos(1.37*d) if axis==0 else math.sin(1.37*d)))/2
    data.append(dict(batch=batch,d=d,axis=axis,n=4096,plus=int(rng.binomial(4096,p))))
 dump(S/'RAMSEY_SHOTS117.json',dict(rows=data,scope='Software Ramsey reference only, independently seeded binomial samples; no physical quantum hardware.'))
def fit(rows):
 a=np.array([[r[k] for k in ['d','axis','n','plus']] for r in rows])
 d,ax,n,y=a.T
 def prob(v):k,V=v;return (1+V*np.where(ax==0,np.cos(k*d),np.sin(k*d)))/2
 def obj(v):
  p=prob(v);return -np.sum(xlogy(y,p)+xlogy(n-y,1-p))
 r=minimize(obj,[1.1,.75],method='L-BFGS-B',bounds=[(.2,2.5),(.3,.99)]);assert r.success
 k,V=r.x;p=prob(r.x);a1=np.where(ax==0,-np.sin(k*d),np.cos(k*d));a2=np.where(ax==0,np.cos(k*d),np.sin(k*d));D=np.stack([V*d*a1/2,a2/2],1);F=D.T@((n/(p*(1-p)))[:,None]*D);cov=np.linalg.inv(F)
 return dict(kappa=float(k),visibility=float(V),fisher=F.tolist(),SE=np.sqrt(np.diag(cov)).tolist(),NLL=float(r.fun),success=bool(r.success))
if __name__=='__main__':
 acquire();r=read(S/'RAMSEY_SHOTS117.json')['rows'];out=fit(r);out['shots']=sum(x['n'] for x in r);out['leave_one_batch_out']=[fit([x for x in r if x['batch']!=i]) for i in range(4)];out['hbar_over_A0']=1/out['kappa'];out['scope']='Estimated ratio in independent simulated Ramsey reference, not measurement of physical hbar. Simulator truth kappa1.37 V.82 retained in acquisition code.';dump(S/'CALIBRATION117.json',out);print(out,flush=True)
