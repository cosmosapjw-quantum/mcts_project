from reconstruct129 import *
from fractions import Fraction as Q
from itertools import product
from collections import defaultdict,Counter
import zipfile,subprocess
from PIL import Image
def main():
 st=time.monotonic();err=defaultdict(float);cnt=Counter()
 def ck(k,a,b,tol=1e-10):
  e=float(np.max(np.abs(np.asarray(a,float)-np.asarray(b,float)),initial=0));err[k]=max(err[k],e);assert e<=tol,(k,e,tol)
 x=read(S/'RECONSTRUCTION129.json');p=read(S/'PANEL_DATA129.json');pm=read(S/'PLOT_MANIFEST129.json');cross=read(S/'SOURCE_CROSSWALK129.json');orig=read(S/'ORIGINAL_SOURCE129.json');acc={z['id']:z for z in read(stage(79,'ITEM_ACCEPTANCE79.json'))['items']}
 assert all(sha(S/k)==h for k,h in {**x['files'],**pm['sources']}.items())
 for r in read(S/'INPUT_RECEIPTS129.json')['files']:
  assert sha(B/r['path'])==r['sha256'] and sha(B/r['manifest'])==r['manifest_sha256']
  man=read(B/r['manifest']);assert man['files'][Path(r['path']).relative_to(Path(r['manifest']).parent).as_posix()]==r['sha256'];cnt['published_inputs']+=1
 for r in cross['items']:
  z=next(a for a in orig['items'] if a['id']==r['id'])
  with zipfile.ZipFile(orig['archives'][z['archive']]['path']) as f:b=f.read(z['member'])
  s='\n'.join(b.decode().splitlines()[r['lines'][0]-1:r['lines'][1]])
  assert hashlib.sha256(b).hexdigest()==r['member_sha'] and hashlib.sha256(s.encode()).hexdigest()==r['span_sha']==acc[r['id']]['original_source']['span_sha']==sha(S/r['file'])
  assert r['acceptance']==acc[r['id']]['final_acceptance'];cnt['source_spans']+=1
 # Exact small uniform occupancy words, normalized fraction moments.
 for n in [2,3,4]:
  for t in [0,1,2,4]:
   mean=second=Q(0)
   for word in product(range(n),repeat=t):
    a=Q(len(set(word)),n);prob=Q(1,n**t);mean+=prob*a;second+=prob*a*a;cnt['exact_uniform_words']+=1
   q=Q(n-1,n);a0=1-q**t;cov=Q(n-2,n)**t-q**(2*t)
   va=(n*a0*(1-a0)+n*(n-1)*cov)/n**2
   assert mean==a0 and second-mean*mean==va
   a,v,lim,bd=uniform(n,t);ck('uniform_exact',[mean,va],[a,v]);cnt['exact_uniform_cases']+=1
 # Independent exact variance objective: nonaligned constant curves have zero loss.
 def variance(v):
  m=sum(v)/len(v);return sum((x-m)**2 for x in v)/len(v)
 for j in [0,1,2,3]:
  vs=[list(map(Q,[0,1,3])),list(map(Q,[2,4,7]))]
  y=sum(variance([L**j*v for v in vs[i]]) for i,L in enumerate([2,3]))
  z=sum(variance([L**j*(v+10*i) for v in vs[i]]) for i,L in enumerate([2,3]))
  assert y==z and y==sum(L**(2*j)*variance(vs[i]) for i,L in enumerate([2,3]))
  if j:assert y>prev
  prev=y;cnt['legacy_exact_cases']+=1
 assert variance([Q(1)]*4)+variance([Q(4)]*4)==0
 # Independent aggregation from the immutable wave rows.
 w=rows(stage(122,'NATIVE_WAVES122.csv'));paths=rows(stage(122,'NATIVE_PATHS122.csv'));end={z['id']:z for z in paths}
 d=defaultdict(list)
 for z in paths:d[int(z['L']),int(z['beta_index']),0].append((int(z['core']),0.,int(z['n'])))
 seen={}
 for z in w:
  L,bi,n,c,t,k=[int(z[v]) for v in ['L','beta_index','n','core','t','K_after']]
  t+=int(z['width']);d[L,bi,t].append((c,k/n,n));key=z['id']
  if key not in seen or seen[key][0]<t:seen[key]=(t,k)
 for k,(t,v) in seen.items():
  assert int(end[k]['budget'])==t and int(end[k]['final_K'])==v;cnt['endpoint_readbacks']+=1
 for z in rows(S/'DISCOVERY_CURVES129.csv'):
  key=tuple(int(z[v]) for v in ['L','bi','t']);a=d.pop(key);n=a[0][2];assert len(a)==16
  t=int(z['t']);m=np.array([sum(v for c,v,_ in a if c==g)/2 for g in range(8)])
  ck('block_mean',m.mean(),float(z['mean']));ck('block_se',m.std(ddof=1)/np.sqrt(8),float(z['se']));ck('block_values',m,json.loads(z['block_values']))
  q=np.longdouble(1)-np.longdouble(1)/n;u=1-q**t
  cov=(1-np.longdouble(2)/n)**t-q**(2*t);vv=(n*u*(1-u)+n*(n-1)*cov)/n**2
  ck('longdouble_null',[u,vv],[float(z['null']),float(z['null_variance'])])
  assert float(z['null'])-float(z['limit'])<=float(z['finite_bound'])+1e-14
  cnt['curve_readbacks']+=1
 assert not d
 cut=rows(S/'DISCOVERY_CUTS129.csv');assert len(cut)==60
 for z in cut:
  assert float(z['rho'])==int(z['t'])/int(z['n'])
  if z['target_rho']!='terminal':assert 0<=float(z['target_rho'])-float(z['rho'])<4/int(z['n'])+1e-12
  else:assert int(z['t'])==int(z['B'])
  cnt['cut_readbacks']+=1
 # Independent R106 array reduction, not only summary values.
 a=np.load(stage(106,'PHASE106.npz'))
 for z in p['phase106']:
  L=z['L'];M=a[f'M{L}'];V=a[f'V{L}'];F=a[f'F{L}'];m=(M[:,0]==2)&(M[:,2]==1)&(M[:,3]==z['bi'])&(M[:,5]==64)&(M[:,6]==1.4)&(M[:,7]==64)
  ix=[m&(M[:,1]==g) for g in range(8)];assert all(k.sum()==2 for k in ix)
  v=np.array([V[k].mean(0) for k in ix]);f=np.array([F[k].mean(0) for k in ix])
  for j,k in [(4,'entropy'),(5,'beta2F'),(15,'native_surprisal'),(12,'Xentropy_norm'),(2,'Fisher')]:
   ck('R106_array_mean',v[:,j].mean(),z['actual'][k][0]);cnt['phase_field_readbacks']+=1
  ck('R106_frozen_curve',f[:,:,5].mean(0),z['frozen_beta2F'][0]);cnt['phase_groups']+=1
 # Recompute old model comparisons without fitting.
 g87=read(stage(87,'CRITICAL87.json'));g99=read(stage(99,'FITS99.json'));m=rows(S/'MODEL_COMPARISON129.csv')
 z87=sum(z['errors']['critical']<min(z['errors']['smooth'],z['errors']['crossover']) for z in g87['gates'])
 z99=sum(z['RMSE']['critical_width']<min(z['RMSE'][k] for k in ['smooth','crossover','entropy_shift']) for z in g99['comparisons'])
 assert z87==0 and z99==12 and len(m)==56
 assert p['models']['R87_common']==sum(bool(z['common_brackets']) for z in g87['crossings'])==0
 cnt['model_comparisons']=len(m)
 # Exact primary reference scaling arithmetic.
 n=Q(31501,50000);e=Q(3627,100000);q=[n,e,n*(1+e)/2,n*(2-e),2-3*n,(1+e)/2,2-e]
 ref=rows(S/'ISING_REFERENCE129.csv');ck('reference_exact',q,[float(r['reference']) for r in ref])
 assert all(r['guide_disjoint']=='True' for r in ref[:5])
 assert [abs(2-d) for d in range(1,5)]==[1,0,1,2]
 for f in pm['figures']:
  a=S/'plots'/(f['figure']+'.png');b=a.with_suffix('.pdf')
  assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
  with Image.open(a) as im:im.verify()
  subprocess.run(['pdfinfo',str(b)],check=True,stdout=subprocess.DEVNULL)
  z=Path('/tmp/mqft_r129_render')/(f['figure']+'.png')
  with Image.open(z) as im:im.verify()
  cnt['plot_pairs']+=1
 out=dict(status='PASS_SCOPED_SAME_AGENT_AUDIT',counts=dict(cnt),checks=dict(err),visual_qa='All six PDFs rendered via pdftoppm, same-agent contact sheet reviewed; Q15 tick density corrected and final Q15 PDF raster reviewed. No independent reviewer.',inputs={k:sha(S/k) for k in ['REGISTRATION.json','RECONSTRUCTION129.json','PANEL_DATA129.json','PLOT_MANIFEST129.json','SOURCE_CROSSWALK129.json','INPUT_RECEIPTS129.json']},seconds=time.monotonic()-st,scope='Separate exact arithmetic and independent table/array readbacks, not a new native campaign or independent expert proof review.')
 dump(S/'AUDIT129.json',out);print('AUDIT',json.dumps(out),flush=True)
if __name__=='__main__':main()
