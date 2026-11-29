from thermo121 import *
from fractions import Fraction as Fr
def scalar(e):
 f=lambda x,b:1/(1+math.exp(b*x))
 hot=[];cold=[];mid=[];w=[]
 for d in e[1:]:
  h=f(d,bh);c=f(d,bc);q=f(d,b0);hot.append(h);cold.append(c);mid.append(q);w.append((q-c)/(h-c) if abs(h-c)>1e-13 else (bc-b0)/(bc-bh))
 q0=f(e[0],b0);qf=f(e[-1],b0)
 df=(math.log1p(math.exp(-b0*e[0]))-math.log1p(math.exp(-b0*e[-1])))/b0
 forward=[];reverse=[];work=[];Qh=[];Qc=[];sigma=[]
 for x in itertools.product((0,1),repeat=5):
  for a in itertools.product((0,1),repeat=4):
   p=q0 if x[0] else 1-q0;r=qf if x[-1] else 1-qf
   W=0.;h=0.;c=0.
   for j,k in enumerate(a):
    z=hot[j] if k==0 else cold[j];u=w[j] if k==0 else 1-w[j]
    p*=u*(z if x[j+1] else 1-z);r*=u*(z if x[j] else 1-z)
    W+=(e[j+1]-e[j])*x[j];Q=e[j+1]*(x[j+1]-x[j])
    if k==0:h+=Q
    else:c+=Q
   forward.append(p);reverse.append(r);work.append(W);Qh.append(h);Qc.append(c);sigma.append(math.log(p)-math.log(r))
 return tuple(map(np.array,(forward,reverse,work,Qh,Qc,sigma)))
def main():
 summary=json.load(open(S/'SUMMARY121.json'));assert sha(S/'PATHS121.npz')==summary['paths_sha']
 data=np.load(S/'PATHS121.npz');codes=data['codes'];p=data['probabilities'];ctx=json.load(open(S/'NATIVE121.json'))['contexts']
 assert codes.shape==(192,2,4096) and p.shape==(192,2,512)
 assert np.max(codes)<512
 rows=list(csv.DictReader(open(S/'PROTOCOLS121.csv')));assert len(rows)==192
 checks={};scalar_n=0;sample_n=0;max_covar=0.
 def ck(k,d,tol=1e-10):
  d=float(abs(d));checks[k]=max(checks.get(k,0.),d);assert d<tol,(k,d)
 for i,z in enumerate(ctx):
  for j,lams in enumerate(([-.6,-.3,0.,.3,.6],[0.,.6,0.,-.6,0.])):
   ix=2*i+j;r=rows[ix];e=E*(z['gap0']-np.array(lams));assert r['id']==z['id'];d=calc(e)
   ck('probability_F',np.max(abs(d['PF']-p[ix,0])));ck('probability_R',np.max(abs(d['PR']-p[ix,1])))
   f,b=codes[ix];Xf=XX[f];Xb=XX[b];Af=AA[f];Ab=AA[b]
   for direction,xx,aa,ind,sign in [('F',Xf,Af,f,1),('R',Xb,Ab,b,-1)]:
    w=sign*np.sum(xx[:,:-1]*np.diff(e),1);heat=sign*(xx[:,1:]-xx[:,:-1])*e[1:];h=np.sum(heat*(aa==0),1);c=np.sum(heat*(aa==1),1);u=sign*(xx[:,-1]*e[-1]-xx[:,0]*e[0]);ck('sample_first_law',np.max(abs(w+h+c-u)))
    s=b0*(w-sign*d['df'])+(b0-bh)*h+(b0-bc)*c;ck('sample_full_entropy',np.max(abs(s-sign*d['sig'][ind])))
    v=np.exp(-s);ck('sample_full_mean',v.mean()-float(r['sample_full_'+direction]));ck('sample_full_ESS',v.sum()**2/(v@v)-float(r['sample_full_'+direction+'_ESS']),1e-8)
    sample_n+=len(ind)
   if i in (0,12,24,36,48,60,72,84):
    f0,b0p,w,h,c,s=scalar(e)
    for k,x,y in [('F',f0,d['PF']),('R',b0p,d['PR']),('W',w,d['W']),('Qh',h,d['qh']),('Qc',c,d['qc']),('sigma',s,d['sig'])]:ck('scalar_'+k,np.max(abs(x-y)))
    mu=math.fsum(float(x*y) for x,y in zip(f0,s));ck('scalar_full_mean',mu-float(r['mean_entropy_full']))
    ss=np.stack([w,h,c]);means=ss@f0;cc=np.einsum('in,n,jn->ij',ss-means[:,None],f0,ss-means[:,None]);ck('scalar_covariance',np.max(abs(cc-np.array(d['metrics']['covariance']))));scalar_n+=512
 # rational control of stationary heat and hidden entropy.
 h,q,c=Fr(2,5),Fr(1,3),Fr(1,5);w=(q-c)/(h-c);J=w*(h-q)
 assert w==Fr(2,3) and J==Fr(2,45) and (1-w)*(c-q)==-J
 # near-zero identifiability and fixed mixture third derivative contradiction.
 assert mix(0.)[0]==(bc-b0)/(bc-bh)
 assert ((bc-b0)/(bc-bh)*bh**3+(b0-bh)/(bc-bh)*bc**3)>b0**3
 # independent calibration score and energy LS from raw data
 cal=json.load(open('CALIBRATION121.json'));m=np.load(S/'ENERGY_METER121.npz');x=m['delta_lambda'];y=m['work']
 est=-math.fsum(float(a*b) for a,b in zip(x,y))/math.fsum(float(a*a) for a in x)
 ck('energy_calibration',est-cal['energy_star_estimate'])
 for r in cal['baths']:
  e=np.array(cal['gaps']);n=cal['shots_per_gap'];a=np.array(r['calibration_counts']);pr=fermi(e,r['estimate'])
  ck('calibration_score_per_shot',np.sum(e*(n*pr-a))/(n*len(e)))
 out=dict(status='PASS_BOUNDED',scalar_marked_paths_per_direction=scalar_n,sample_paths_checked=sample_n,rational_control=dict(hot_fraction=str(w),hot_heat=str(J),cold_heat=str(-J),entropy='(2/45)*log(8/3)'),checks=checks)
 dump('AUDIT121.json',out);print('AUDIT',json.dumps(out),flush=True)
if __name__=='__main__':main()
