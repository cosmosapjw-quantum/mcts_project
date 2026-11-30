from pulse127 import *
from scipy.stats import t as student
def main():
 st=time.monotonic();p=read(S/'PULSE127.json');assert all(sha(S/k)==h for k,h in p['files'].items())
 m=read(S/'PULSE_META127.json');d=np.load(S/'PULSE_PATHS127.npz')
 ix={(z['family'],z['core'],z['rep'],z['arm']):i for i,z in enumerate(m)}
 ix=np.array([[[[ix[g,c,r,a] for a in range(3)] for r in range(16)] for c in range(16)] for g in range(3)])
 a={k:d[k][ix] for k in d.files};crit=float(student.ppf(.975,15));rows=[];checks=collections.defaultdict(float)
 def ck(k,x,y,tol=1e-9):
  e=float(np.max(abs(x-y),initial=0));checks[k]=max(checks[k],e);assert e<=tol,(k,e)
 def stt(x):
  v=x.mean(1);return float(v.mean()),float(v.std(ddof=1)/4),v.tolist()
 def add(g,kind,t,k,X):
  z=dict(family=g,kind=kind,clock=t,mode=MODES[k])
  for name,x in X.items():
   mu,se,bl=stt(x);z.update({name+'_mean':mu,name+'_se':se,name+'_blocks':json.dumps(bl)})
  z['excess_pointwise_nonzero']=abs(z['excess_mean'])>crit*z['excess_se']
  z['control_LR_SE_reduced']=z['control_LR_se']<z['raw_LR_se']
  z['control_score_SE_reduced']=z['control_score_se']<z['raw_score_se']
  rows.append(z)
 for g in range(3):
  l=(a['LR'][g,:,:,0,0]-a['LR'][g,:,:,0,1])/(2*H);s=a['score'][g,:,:,0]
  for k in range(len(MODES)):
   actual=a['imm'][g,:,:, :,k];ref=a['ref_i'][g,:,:,:,k]
   rs=a['ref_sec_i'][g,:,:,0,k];rder=a['ref_der_i'][g,:,:,0,k]
   direct=(actual[:,:,1]-actual[:,:,2])/(2*H);ck('immediate_ref_secant',rs,(ref[:,:,1]-ref[:,:,2])/(2*H))
   add(g,'immediate',36,k,dict(direct=direct,reference=rs,excess=direct-rs,drift=np.zeros_like(rs),innovation=np.zeros_like(rs),initial_noise=direct-rs,raw_LR=l*actual[:,:,0],control_LR=rs,raw_score=s*actual[:,:,0],control_score=rder,reference_derivative=rder))
  for j,t in enumerate(T):
   for kind in ['delayed','cumulative']:
    for k in range(len(MODES)):
     F=a['delay'][g,:,:,:,j,k].copy();H36=a['H36'][g,:,:,:,j,k].copy();D=a['D'][g,:,:,:,j,k];M=a['M'][g,:,:,:,j,k];ref=a['ref_d'][g,:,:,:,j,k].copy()
     rs=a['ref_sec_d'][g,:,:,0,j,k].copy();rder=a['ref_der_d'][g,:,:,0,j,k].copy()
     if kind=='cumulative':
      F+=a['imm'][g,:,:,:,k];H36+=a['imm'][g,:,:,:,k];ref+=a['ref_i'][g,:,:,:,k];rs+=a['ref_sec_i'][g,:,:,0,k];rder+=a['ref_der_i'][g,:,:,0,k]
     diff=lambda x:(x[:,:,1]-x[:,:,2])/(2*H)
     direct=diff(F);ds=diff(D);ms=diff(M);initial=diff(H36-ref);ex=direct-rs
     ck('response_decomposition',ex,ds+ms+initial);ck('reference_secant',rs,diff(ref))
     add(g,kind,int(t),k,dict(direct=direct,reference=rs,excess=ex,drift=ds,innovation=ms,initial_noise=initial,raw_LR=l*F[:,:,0],control_LR=rs+l*D[:,:,0],raw_score=s*F[:,:,0],control_score=rder+s*D[:,:,0],reference_derivative=rder))
 write(S/'PULSE_RESPONSE127.csv',rows)
 over=[]
 for g in range(3):
  lr=a['LR'][g,:,:,0];lr2=a['LR2'][g,:,:,0];score=a['score'][g,:,:,0];ps=a['ps'][g,:,:,0]
  ess=lr.sum(1)**2/(lr*lr).sum(1);pop=1/lr2
  over.append(dict(family=g,source_unseen_fraction=float(np.mean([x['source_unseen'] for x in m if x['family']==g and x['arm']==0])),sample_core_ess_mean=ess.mean(0).tolist(),sample_core_ess_min=ess.min(0).tolist(),conditional_population_ess_fraction_mean=pop.mean((0,1)).tolist(),LR_mean=lr.mean((0,1)).tolist(),score_mean=float(score.mean()),score_sq_minus_bracket=float(np.mean(score**2-4*ps*(1-ps)))))
 dump(S/'PULSE_OVERLAP127.json',over)
 selected=[r for r in rows if r['kind']=='delayed' and r['clock']==128 and r['mode'] in ['total','source','r1_2','r3_4','r5plus']]
 active=[r for r in rows if r['kind']=='delayed' and r['clock']>36]
 nondeg=[r for r in rows if not (r['kind']=='delayed' and r['clock']==36)]
 out=dict(status='PASS_SCOPED',response_rows=len(rows),nondegenerate_rows=len(nondeg),delayed_rows=len(active),pointwise_excess_nonzero=sum(r['excess_pointwise_nonzero'] for r in nondeg),delayed_final_primary_rows=len(selected),delayed_final_primary_nonzero=sum(r['excess_pointwise_nonzero'] for r in selected),controlled_lr_se_reduced=sum(r['control_LR_SE_reduced'] for r in active),controlled_score_se_reduced=sum(r['control_score_SE_reduced'] for r in active),checks=dict(checks),overlap=over,files={k:sha(S/k) for k in ['PULSE_RESPONSE127.csv','PULSE_OVERLAP127.json']},seconds=time.monotonic()-st,scope='Retrospective 16 matched geometry blocks, 16 reps, nominal pointwise t15, not simultaneous or population claims; control removes analytically integrated reference and postpulse innovation in expectation.')
 dump(S/'EVALUATION127.json',out);print('EVAL',json.dumps(out),flush=True)
 for r in selected:
  print('FINAL',r['family'],r['mode'],*[round(r[k+'_mean'],6) for k in ['direct','reference','excess','drift','innovation','initial_noise','raw_LR','control_LR']], 'SE',round(r['excess_se'],6),round(r['raw_LR_se'],6),round(r['control_LR_se'],6),r['excess_pointwise_nonzero'])
if __name__=='__main__':main()
