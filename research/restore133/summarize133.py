from phase133 import *
def main():
 p=read(S/'PATHS133.json')['rows'];n=read(S/'NOISE133.json')['rows'];a=read(S/'AUDIT133.json');c=read(S/'COMPUTATION133.json');cal=read(S/'CALIBRATION_READBACK133.json');assert a['status']=='PASS_SCOPED_SAME_AGENT_AUDIT' and all(sha(S/k)==v for k,v in c['files'].items())
 def stats(x):
  a=np.asarray(x,float);return dict(mean=float(a.mean()),min=float(a.min()),max=float(a.max()))
 rec={k:stats([r[k] for r in p]) for k in ['rank','action_mean','action_var','common_pinching_TV','common_pinching_TD','common_pinching_q0','deterministic_subsequence_TV','deterministic_q0_0','deterministic_q0_pi2']}
 rec['curvature']=stats([r['euclidean']['curvature'] for r in p])
 g=[]
 for kind in ['common','independent']:
  for s in R['sigma_d']:
   q=[r for r in n if r['kind']==kind and r['sigma']==s];assert len(q)==144
   row={k:stats([r[k] for r in q]) for k in ['TV_limit','TD_limit','bound','TV_full_dephase','TV_calibration','TV_calibration95_max']}
   row.update(kind=kind,sigma=s,contexts=len(q),mean_NLL=np.mean([r['NLL'] for r in q],0).tolist(),wins_vs_no_noise=sum(r['NLL'][0]<r['NLL'][2] for r in q),wins_vs_full_dephase=sum(r['NLL'][0]<r['NLL'][3] for r in q),wins_vs_limit=sum(r['NLL'][0]<r['NLL'][4] for r in q))
   g.append(row)
 e=[]
 for lam in R['lambda_inv_action']:
  q=[r for r in csv.DictReader(open(S/'EUCLIDEAN133.csv')) if float(r['lambda_inv_action'])==lam];assert len(q)==144
  row={k:stats([float(r[k]) for r in q]) for k in ['error0','error1','error2','coefficient']}
  row.update(lambda_inv_action=lam,one_better=sum(float(r['error1'])<float(r['error0']) for r in q),two_better=sum(float(r['error2'])<float(r['error1']) for r in q))
  e.append(row)
 dump(S/'SUPPLEMENT133.json',dict(status='PASS_SCOPED',record=rec,noise_groups=g,euclidean_groups=e,action_degeneracies=[int((A==v).sum()) for v in range(-4,5)],calibration_ratio=cal['frozen']['kappa'],scope='Equal-weight descriptions of actual frozen contexts, not independent geometry inference; simulated noisy marginal shots, no physical hbar. Retain all approximate failures.'))
 print('SUMMARY',rec,'noise wins',[(z['kind'],z['sigma'],z['wins_vs_no_noise'],z['wins_vs_full_dephase']) for z in g])
if __name__=='__main__':main()
