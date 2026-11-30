from thermal132 import *
def main():
 ctx=read(S/'CONTEXTS132.json')['contexts'];f=read(S/'FDT132.json')['rows'];x={(z['context'],z['lambdaA']):z for z in f}
 errs={'correlation':0.,'dynamic_linear_response':0.,'dynamic_finite_secant':0.,'native_feature_rank':0.};rows=list(csv.DictReader(open(S/'DYNAMIC_FDT132.csv')))
 for z in rows:
  i,l,k=int(z['context']),float(z['lambdaA']),int(z['k']);a=x[i,l];factor=(1-R['work_refresh'])**k
  for key,ref in [('correlation',factor*a['cov'][0][0]),('linear_response',(1-factor)*a['response'][0][0]),('finite_secant',(1-factor)*a['finite_secant'])]:
   err=abs(float(z[key])-ref);kk={'correlation':'correlation','linear_response':'dynamic_linear_response','finite_secant':'dynamic_finite_secant'}[key];errs[kk]=max(errs[kk],err)
 for i,z in enumerate(R['raw_receipts']):
  with gzip.open(B/z['path'],'rt') as f0:t=json.load(f0)['trace']
  c=next(c for c in t['cuts'] if c['k']==16);l=next(e['root_selection']['law'] for e in t['events'] if e['root_selection']['law']['t']==16);a=l['actions'];F=np.float32
  # scalar FP32 reconstruction and independent all-pair maximum-area test
  v=np.array([[-2*float(F(c['w'][j])/F(c['n'][j])) if c['n'][j]>0 else 0.,-2*float(F(1.4)*F(c['prior'][j])*F(4)/(F(1)+F(c['n'][j])))] for j in a]);v-=v[0];d=np.abs(v[:,0,None]*v[None,:,1]-v[:,1,None]*v[None,:,0]);rec=ctx[i];k=[a.index(j) for j in rec['actions']]
  assert k[0]==0 and abs(d.max()-rec['det'])<1e-10
  assert np.max(abs(v[k]-np.stack([rec['A'],rec['B']],1)))<1e-10
 assert max(errs.values())<1e-9
 d=read(S/'WORK132.json')['cases'];c=read(S/'CYCLES132.json')['cases'];agg=[]
 for M in R['M']:
  r=[z for z in d if z['M']==M]
  agg.append(dict(M=M,contexts=len(r),mean_df=float(np.mean([z['df'] for z in r])),mean_diss_F=float(np.mean([z['F']['mean']-z['df'] for z in r])),mean_diss_R=float(np.mean([z['R']['mean']+z['df'] for z in r])),mean_var_F=float(np.mean([z['F']['var'] for z in r])),mean_ESS_fraction_F=float(np.mean([z['ess_fraction_F'] for z in r])),mean_cov=float(np.mean([z['covAB'] for z in r])),F_in2se=sum(z['sampleF']['JE']['within2se'] for z in r),R_in2se=sum(z['sampleR']['JE']['within2se'] for z in r),F_min_ESS=min(z['sampleF']['JE']['ess'] for z in r),R_min_ESS=min(z['sampleR']['JE']['ess'] for z in r)))
 # Forward periodic boundary; reverse end generally differs. Preserve reverse log ratio, not its total EP.
 re=[]
 for z in c:
  e,ops=cycle_ops(z['kind'],z['M'],z['rh'],z['rc']);rv=reverse_ops(e,ops);p=z['p0']
  for k,e,b,r in rv:
   if k=='Q':p=(1-r)*p+r*float(expit(-b*e))
  re.append(dict(id=z['id'],reverse_end_p=p,reverse_end_delta=p-z['p0'],reverse_boundary_scope='Reverse log ratio uses prescribed initial p0 also in conjugate F boundary. Not reverse total entropy unless reverse marginal closes.'))
 dump(S/'SUPPLEMENT132.json',dict(status='PASS_SCOPED',dynamic_checks=errs,dynamic_rows=len(rows),context_max_area_readbacks=len(ctx),work_by_M=agg,cycle_F_IFT_2se=sum(z['F']['IFT']['within2se'] for z in c),cycle_R_IFT_2se=sum(z['R']['IFT']['within2se'] for z in c),reverse_cycle_endpoint=re,source_seed_values=len({z['seed'] for z in R['raw_receipts']}),scope='Descriptive equal context means, 12 distinct underlying seed values; not independent geometry ensemble. Independent reference seed streams. Reverse cycle boundary explicitly distinguished.'))
 print('SUPPLEMENT',len(rows),errs,agg)
if __name__=='__main__':main()
