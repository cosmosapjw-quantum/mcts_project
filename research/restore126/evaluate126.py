from spatial126 import *
from scipy.stats import t as student
def stats(x):
 x=np.asarray(x,float);return dict(mean=float(x.mean()),se=float(x.std(ddof=1)/np.sqrt(len(x))),blocks=x.tolist())
def main():
 st=time.monotonic();q=read(S/'SPATIAL126.json');assert all(sha(S/k)==h for k,h in q['files'].items())
 meta=read(S/'PATH_META126.json');d=np.load(S/'SPATIAL_PATHS126.npz');ix={(r['L'],r['beta_index'],r['h'],r['core'],r['rep']):i for i,r in enumerate(meta)}
 assert len(ix)==560
 groups=[];covs=[];responses=[];resblocks=[];checks={};tcrit=float(student.ppf(.975,7))
 def ck(k,x,y,tol=1e-9):
  e=float(np.max(abs(np.asarray(x)-np.asarray(y))));checks[k]=max(checks.get(k,0),e);assert e<=tol,(k,e)
 keys=sorted({k[:3] for k in ix});assert len(keys)==35
 for L,bi,h in keys:
  rr=[]
  for core in range(8):
   a,b=[ix[L,bi,h,core,j] for j in range(2)];B0=meta[a]['budget'];assert meta[b]['budget']==B0 and meta[a]['seed']!=meta[b]['seed']
   ck('within_geometry_reference',d['H0'][a],d['H0'][b]);ck('within_geometry_refcov',d['C0'][a],d['C0'][b])
   v={k:(d[k][a]-d[k][b])/math.sqrt(2*B0) for k in ['F','D','M']}
   outer=lambda x,y:np.outer(v[x],v[y])
   A=(d['A'][a]+d['A'][b])/(2*B0);C0=d['C0'][a]/B0
   C=outer('F','F');DD=outer('D','D');MM=outer('M','M');X=outer('D','M')+outer('M','D')
   ck('paired_covariance_decomp',C,DD+MM+X)
   rr.append(dict(C=C,DD=DD,MM=MM,X=X,A=A,C0=C0,meanF=(d['F'][a]+d['F'][b])/2,meanD=(d['D'][a]+d['D'][b])/2,meanM=(d['M'][a]+d['M'][b])/2,diag_resid=((d['M'][a]**2-np.diag(d['A'][a]))+(d['M'][b]**2-np.diag(d['A'][b])))/(2*B0),wave_resid=(d['resid'][a]+d['resid'][b])/(2*B0),localJ=(d['J'][a]+d['J'][b])/2))
  for j,name in enumerate(MODES):
   r=dict(L=L,beta_index=bi,h=h,mode=name)
   for k in ['C','DD','MM','X','A','C0']:
    for u,vv in stats([z[k][j,j] for z in rr]).items():r[k+'_'+u]=vv if u!='blocks' else json.dumps(vv)
   for k in ['meanF','meanD','meanM','diag_resid','wave_resid','localJ']:
    for u,vv in stats([z[k][j] for z in rr]).items():r[k+'_'+u]=vv if u!='blocks' else json.dumps(vv)
   for k in ['diag_resid','wave_resid']:
    r[k+'_pointwise_excludes_zero']=abs(r[k+'_mean'])>tcrit*r[k+'_se']
   covs.append(r)
  # average x/y variances, retaining block pairing rather than pooling dimensions
  for name,idx0 in [('low',[1,2]),('high',[3,4])]:
   r=dict(L=L,beta_index=bi,h=h,mode=name)
   for k in ['C','DD','MM','X','A','C0']:
    for u,vv in stats([np.diag(z[k])[idx0].mean() for z in rr]).items():r[k+'_'+u]=vv if u!='blocks' else json.dumps(vv)
   for k in ['meanF','meanD','meanM','diag_resid','wave_resid','localJ']:
    for u,vv in stats([z[k][idx0].mean() for z in rr]).items():r[k+'_'+u]=vv if u!='blocks' else json.dumps(vv)
   for k in ['diag_resid','wave_resid']:r[k+'_pointwise_excludes_zero']=abs(r[k+'_mean'])>tcrit*r[k+'_se']
   covs.append(r)
  groups.append(dict(L=L,beta_index=bi,h=h,matrices={k:np.mean([z[k] for z in rr],axis=0).tolist() for k in ['C','DD','MM','X','A','C0']},block_count=8))
 for L in [13,15,17,19,21]:
  for bi in [1,2]:
   rr=[]
   for core in range(8):
    b=np.array([ix[L,bi,0.,core,r] for r in range(2)])
    mi=np.array([ix[L,bi,-.5,core,r] for r in range(2)]);pl=np.array([ix[L,bi,.5,core,r] for r in range(2)])
    assert all(meta[x]['seed']==meta[y]['seed']==meta[z]['seed'] and meta[x]['source']==meta[y]['source']==meta[z]['source'] for x,y,z in zip(b,mi,pl))
    R0=(d['H0'][pl]-d['H0'][mi]).mean(0);Robs=(d['F'][pl]-d['F'][mi]).mean(0)
    RD=(d['D'][pl]-d['D'][mi]).mean(0);RM=(d['M'][pl]-d['M'][mi]).mean(0)
    ck('secant_decomp',Robs,R0+RD+RM)
    sm=np.array([meta[j]['score'] for j in b]);lmi=np.array([meta[j]['lr_minus'] for j in b]);lpl=np.array([meta[j]['lr_plus'] for j in b]);lr=((lpl-lmi)[:,None]*d['F'][b]).mean(0)
    score=(d['F'][b[0]]-d['F'][b[1]])*(sm[0]-sm[1])/2
    rr.append(dict(R0=R0,Robs=Robs,RD=RD,RM=RM,excess=Robs-R0,LR=lr,LR_minus_actual=lr-Robs,score=score,localJ=d['J'][b].mean(0),essmi=lmi.sum()**2/(lmi@lmi),esspl=lpl.sum()**2/(lpl@lpl),lrmi=float(lmi.mean()),lrpl=float(lpl.mean())))
   for j,name in enumerate(MODES):
    r=dict(L=L,beta_index=bi,mode=name)
    for k in ['R0','Robs','RD','RM','excess','LR','LR_minus_actual','score','localJ']:
     s=stats([z[k][j] for z in rr]);r.update({k+'_'+u:vv if u!='blocks' else json.dumps(vv) for u,vv in s.items()})
    for k in ['essmi','esspl','lrmi','lrpl']:r[k]=float(np.mean([z[k] for z in rr]))
    r['excess_pointwise_excludes_zero']=abs(r['excess_mean'])>tcrit*r['excess_se']
    responses.append(r)
 write(S/'SPATIAL_COV126.csv',covs);write(S/'SPATIAL_RESPONSE126.csv',responses);dump(S/'SPATIAL_MATRICES126.json',groups)
 w=d['wave'];a=w[:,10]>0
 # count source response and conditional discovery variance unequal where w>1
 gap=w[a,8]-w[a,7];assert np.min(gap)>=-1e-12
 out=dict(status='PASS_SCOPED',groups=len(groups),covariance_rows=len(covs),response_rows=len(responses),tcrit=tcrit,checks=checks,source_unseen_waves=int(a.sum()),source_J_minus_C_max=float(gap.max()),source_J_minus_C_mean=float(gap.mean()),source_J_minus_C_positive=int((gap>1e-12).sum()),pointwise_wave_residual_nonzero=sum(r['wave_resid_pointwise_excludes_zero'] for r in covs),pointwise_endpoint_residual_nonzero=sum(r['diag_resid_pointwise_excludes_zero'] for r in covs),pointwise_excess_response_nonzero=sum(r['excess_pointwise_excludes_zero'] for r in responses),files={f:sha(S/f) for f in ['SPATIAL_COV126.csv','SPATIAL_RESPONSE126.csv','SPATIAL_MATRICES126.json']},seconds=time.monotonic()-st,scope='Eight geometry blocks, nominal pointwise t7 diagnostics, no simultaneous or population inference. Low/high open DCT mode averages, not a correlation length.')
 dump(S/'EVALUATION126.json',out);print('EVALUATION',out)
 for r in covs:
  if r['L']==21 and r['h']==0 and r['mode'] in ['total','low','high']:print('COV',r['beta_index'],r['mode'],*[r[k+'_mean'] for k in ['C','DD','MM','X','A','C0']],r['meanD_mean'])
 for r in responses:
  if r['L']==21 and r['mode'] in ['total','source','r1_2','r3_4','r5plus']:print('RESP',r['beta_index'],r['mode'],*[r[k+'_mean'] for k in ['Robs','R0','RD','RM','LR','score','localJ']],r['excess_se'],r['essmi'],r['esspl'])
if __name__=='__main__':main()
