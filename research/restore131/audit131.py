from rg131 import *
from fractions import Fraction as Q
from itertools import product
from collections import Counter,defaultdict
def main():
 st=time.monotonic();count=Counter();err=defaultdict(float)
 def ck(k,a,b,tol=1e-9):
  e=float(np.max(abs(np.asarray(a,float)-np.asarray(b,float)),initial=0));err[k]=max(err[k],e);assert e<=tol,(k,e,tol)
 c=read(S/'COMPUTATION131.json');assert all(sha(S/k)==h for k,h in c['files'].items())
 for r in R['input_receipts']:
  p=B/r['path'];m=B/r['manifest'];assert sha(p)==r['sha256'] and sha(m)==r['manifest_sha'] and read(m)['files'][p.relative_to(m.parent).as_posix()]==r['sha256'];count['source_receipts']+=1
 cross=read(S/'SOURCE_CROSSWALK131.json');assert sha(S/'SOURCE_CROSSWALK131.json')==R['crosswalk_sha']
 for r in cross['items']:assert sha(S/r['file'])==r['span_sha'];count['source_spans']+=1
 assert sha(S/'source_spans/guide_RG.txt')==cross['guide']['span_sha']
 # exact decimation of finite ring with rational Boltzmann weights: exp K=2, exp H=3/2.
 E=Q(2);F=Q(3,2);A=[[E*F,1/E],[1/E,E/F]]
 def mul(a,b):return [[sum(a[i][k]*b[k][j] for k in range(len(a))) for j in range(len(b[0]))] for i in range(len(a))]
 A2=mul(A,A);A4=mul(A2,A2);A6=mul(A4,A2)
 for n,a in [(2,A2),(4,A4),(6,A6)]:
  z=Q(0)
  for w in product([0,1],repeat=n):
   z+=math.prod(A[w[i]][w[(i+1)%n]] for i in range(n));count['exact_ring_words']+=1
  assert z==sum(a[i][i] for i in range(2))
 assert mul(A2,mul(A2,A2))==mul(mul(A2,A),mul(A2,A))
 # Exact cross-interaction witness: finite middle-row enumeration, no rounded logs.
 s=list(product([1,-1],repeat=4));bond=lambda a:sum(a[i]*a[(i+1)%4] for i in range(4))
 def weight(a,b):
  z=Q(0)
  for t in s:
   z+=Q(2)**(bond(t)+sum((x+y)*u for x,y,u in zip(a,b,t)));count['middle_row_words']+=1
  return Q(2)**((bond(a)+bond(b))//2)*z
 T=[[weight((i,1,1,1),(1,j,1,1)) for j in [1,-1]] for i in [1,-1]]
 assert T==[[Q(66631),Q(35513,8)],[Q(35513,8),Q(4981,16)]]
 ratio=T[0][0]*T[1][1]/(T[0][1]*T[1][0]);assert ratio==Q(78091532,74186657) and ratio!=1
 # Verify oneD rows via explicit eigenvalues and magnetization formula.
 with (S/'CHAIN_RG131.csv').open() as f:rows=list(csv.DictReader(f))
 for r in rows:
  K,H=float(r['K0']),float(r['H0']);b=int(r['block']);z=math.sqrt(math.sinh(H)**2+math.exp(-4*K));l=(math.cosh(H)-z)/(math.cosh(H)+z);m=math.sinh(H)/z
  ck('chain_analytic_ratio',l**b,float(r['r']));ck('chain_m',m,float(r['m']));ck('chain_gap',-b*math.log(l),float(r['gap']))
  ck('chain_m_invariance',math.sinh(float(r['H']))/math.sqrt(math.sinh(float(r['H']))**2+math.exp(-4*float(r['K']))),m)
  count['chain_rows']+=1
 # Independently recover normalized T powers via spectral basis, log projection by orthogonal moments.
 z=np.load(S/'BLOCK_STATES131.npz');rr=list(csv.DictReader(open(S/'STRIP_BLOCK131.csv')))
 def orth_proj(t,L):
  a,b,m=sp(L);u=(b[:,None]+b[None,:])/2;v=a@a.T;w=np.log(t)
  assert abs(u.mean())<1e-12 and abs(v.mean())<1e-12 and abs((u*v).mean())<1e-12
  cx=(u*w).mean()/(u*u).mean();cy=(v*w).mean()/(v*v).mean();res=w-w.mean()-cx*u-cy*v
  return norm(dense(L,cx,cy)),cx,cy,res
 for i,r in enumerate(rr):
  L=int(r['L']);K=float(r['K']);b=int(r['b']);ki=R['projection_K'].index(K);k=f'L{L}_k{ki}';t=z[k+'_T'];e,u=np.linalg.eigh(t);P=np.outer(u[:,-1],u[:,-1]);q=(u*e**b)@u.T;pr,cx,cy,res=orth_proj(q,L)
  ck('blocking_power',np.linalg.norm(q-P),float(r['projector_distance']));ck('spectral_distance',np.linalg.norm(q-P),float(r['spectral_pred_distance']))
  ck('project_coeff',[cx,cy],[float(r['Kx_eff']),float(r['Ky_eff'])]);ck('project_RMS',np.sqrt(np.mean(res**2)),float(r['log_rms']));ck('pair_tv',tv(pair(q),pair(pr)),float(r['pair_TV']))
  if b==2:
   ck('stored_T2',q,z[k+'_T2']);ck('stored_project2',pr,z[k+'_project2'])
   a=orth_proj((u*e**4)@u.T,L)[0];p=orth_proj(pr@pr,L)[0];ck('projected_composition',tv(pair(a),pair(p)),float(r['composition_pair_TV']))
  count['strip_block_rows']+=1
 # Different Walsh-Hadamard tensor contraction and dense small-grid benchmark.
 def had(x):
  a=np.array(x,float,copy=True);h=1
  while h<len(a):
   v=a.reshape(-1,2*h);l=v[:,:h].copy();r=v[:,h:].copy();v[:,:h]=l+r;v[:,h:]=l-r;h*=2
  return a
 def independent(L,x,y):
  a,b,m=sp(L);N=len(a);D=np.exp(x*(b-L)/2);t=math.exp(-2*y);w=np.array([i.bit_count() for i in range(N)]);e=(1+t)**(L-w)*(1-t)**w
  def mat(v):return D*had(e*had(D*v))/N
  vals=[];vec=[]
  for sign in [1,-1]:
   def ex(v):return np.r_[v,sign*v[::-1]]/np.sqrt(2)
   def apply(v):
    z=mat(ex(v));return (z[:N//2]+sign*z[N//2:][::-1])/np.sqrt(2)
   op=LinearOperator((N//2,N//2),matvec=apply,dtype=float)
   v,u=eigsh(op,k=1,which='LA',v0=np.linspace(2,1,N//2),tol=1e-13);vals.append(v[0]);vec.append(ex(u[:,0]))
  l0,lo=vals;psi=vec[0];g=-math.log1p((lo-l0)/l0)
  return g,float(psi**2@abs(m/L)),float(psi**2@(m*m/L)),float((vec[1]@(a[:,0]*psi))**2)
 grid=list(csv.DictReader(open(S/'PHASE_GRID131.csv')));lookup={}
 for r in grid:
  L=int(r['L']);x,y=float(r['Kx']),float(r['Ky']);v=independent(L,x,y);g=float(r['spin_gap'])
  ck('walsh_gap_relative',v[0]/g,1,5e-9);ck('walsh_order',v[1:], [float(r[k]) for k in ['row_abs_m','row_chi','spin_overlap']],1e-9)
  lookup[x,y,L]=v[0];count['grid_walsh_cases']+=1
  if L<=8 and y in [.2,.45,.7]:
   ev,u=np.linalg.eigh(dense(L,x,y));parity=np.sum(u*u[::-1],0);lo=ev[parity<-.9].max()
   ck('dense_gap',math.log(ev[-1]/lo),g,1e-9);count['grid_dense_cases']+=1
 for r in read(S/'CROSSINGS131.json'):
  x,y,L,ll=r['Kx'],r['Ky'],r['L'],r['L2'];assert r['unique']
  a,b=r['brackets'][0];f=lambda k:ll*independent(ll,x,k)[0]-L*independent(L,x,k)[0]
  assert (ll*lookup[x,a,ll]-L*lookup[x,a,L])*(ll*lookup[x,b,ll]-L*lookup[x,b,L])<0
  y2=brentq(f,a,b,xtol=1e-12);ck('independent_crossing',y,y2,1e-10)
  h=R['FD'][1];d1=L*(independent(L,x,y+h)[0]-independent(L,x,y-h)[0])/(2*h);d2=ll*(independent(ll,x,y+h)[0]-independent(ll,x,y-h)[0])/(2*h)
  ck('independent_y_t',math.log(abs(d2/d1))/math.log(2),r['inverse_nu_fine'],1e-7);count['crossing_readbacks']+=1
 # Independent native scalar collision (exact), and historical cpuct five size means.
 n=read(S/'NATIVE_RG131.json');a=list(map(lambda x:Q(str(x)),n['native_scalar_collision']['p']));b=list(map(lambda x:Q(str(x)),n['native_scalar_collision']['q']))
 assert sorted(a)==sorted(b)
 def coarse(x):return [sum(x[(y+dy)*4+x0+dx] for dy in range(2) for dx in range(2)) for y in [0,2] for x0 in [0,2]]
 assert sum(abs(x-y) for x,y in zip(coarse(a),coarse(b)))/2==Q(3,8)
 cp=stage(76,'CRITICAL76.json')['aux'];rows=[z for z in cp if z['kind']=='cpuct'];assert len(rows)==15
 for g in n['cpuct']:
  a=[z for z in rows if z['c']==g['c']];assert len(a)==5
  for k in ['capacity','entropy','top','chi_top','top_pair_abs']:ck('cpuct_mean',np.mean([z['means'][k] for z in a]),g[k])
 # Preserve finite-size error and actual cpuct CI per size.
 write(S/'CPUCT131.csv',[dict(L=z['L'],c=z['c'],capacity=z['means']['capacity'],capacity_lo=z['ci']['capacity'][1],capacity_hi=z['ci']['capacity'][2],top=z['means']['top'],top_lo=z['ci']['top'][1],top_hi=z['ci']['top'][2],entropy=z['means']['entropy']) for z in rows])
 count['cpuct_groups']=len(rows)
 out=dict(status='PASS_SCOPED_SAME_AGENT_AUDIT',counts=dict(count),checks=dict(err),exact_cross_ratio=str(ratio),exact_block_weights=[[str(x) for x in v] for v in T],scope='Independent Fraction controls, spectral powers, orthogonal log regression, Walsh tensor contraction, dense comparisons and all finite-grid crossing checks; same agent, no native physical RG certification.',files={'CPUCT131.csv':sha(S/'CPUCT131.csv')},inputs={k:sha(S/k) for k in ['REGISTRATION.json','COMPUTATION131.json','NATIVE_RG131.json','CROSSINGS131.json','STRIP_BLOCK131.csv','BLOCK_STATES131.npz','PHASE_GRID131.csv']},seconds=time.monotonic()-st)
 dump(S/'AUDIT131.json',out);print('AUDIT',json.dumps(out),flush=True)
if __name__=='__main__':main()
