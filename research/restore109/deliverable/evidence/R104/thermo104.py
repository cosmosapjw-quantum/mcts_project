from common104 import *
R85=B/'mqft_restore85_20261127';R100=B/'mqft_restore100_20261129'
def anneal(a,b,K,w,e):
 # rows of conditional record distributions, positive support; dimensionless energies -ln probability.
 a=np.atleast_2d(a);b=np.atleast_2d(b);w=np.asarray(w);assert a.shape==b.shape and len(a)==len(w) and a.min()>0 and b.min()>0
 la=np.log(a);lb=np.log(b);v=a.copy();l=la;d=0.;W=float(w@H(a));Q=0.;rows=[[W,Q,float(w@H(a))]]
 for j in range(1,K+1):
  z=(1-j/K)*la+(j/K)*lb;z-=logsumexp(z,axis=1)[:,None];p=np.exp(z)
  # mean work for quench and heat for refresh, separate from entropy-bound formula
  W+=float(w@np.sum(v*(l-z),axis=1));Q+=float(w@np.sum((v-p)*z,axis=1));d+=float(w@KL(v,p));v=p;l=z
  rows.append([W,Q,float(w@H(v))])
 W-=float(w@H(v));rows.append([W,Q,float(w@H(v))]);bound=float(w@(H(a)-H(b)))
 ck(e,'memory_target',v,b);ck(e,'memory_work_bound',W,bound+d);ck(e,'memory_first_law',W+Q,0);assert d>=-1e-10
 return dict(W=W,Q=Q,bound=bound,diss=d,stages=rows)
def feedback(c,row,old,F,R,e):
 u=np.array(c['e0']);v=np.array(c['em']);g=np.array(c['group']);p=gib(u);pi=gib(v);n=len(p);m=len(v);eps=row['eps'];alpha=row['alpha'];M=np.full((n,m),eps/m);M[np.arange(n),g]+=1-eps
 joint=p[:,None]*M;pm=joint.sum(0);a=(joint/pm).T;b=(1-alpha)*a+alpha*pi;end=pm@b;j1=b.T*pm
 I0=info(joint);I1=info(j1);W=float(pm@np.sum((a-b)*(v-u),1));Q=float(pm@np.sum((b-a)*v,1));DE=float((end-p)@u)
 sr=float(pm@(KL(a,pi)-KL(b,pi)));df=float(KL(end,p));ck(e,'feedback_first_law',W+Q,DE);ck(e,'feedback_info_balance',BETA*W+I0,sr+df+I1)
 ck(e,'R91_feedback',[W,Q,DE,I0,I1,sr,df],[row[k] for k in ['W','Q','DE','I0','I1','sigma_rel','D_final']]);assert min(sr,df,I0,I1)>-1e-10
 # exact reverse support from reverse endpoint marginal, no fake mirror
 supp=float(np.sum(pm[:,None]*((1-alpha)*p+alpha*pi)*(M.T>0)));ck(e,'reverse_support',supp,row['exact_ift'])
 i,k,j=F.T;ii,kk,jj=R.T
 wf=v[k,i]-u[i]+u[j]-v[k,j];qf=v[k,j]-v[k,i];inf=np.log(M[i,k]/pm[k]);sig=BETA*wf+inf
 wr=v[kk,jj]-u[jj]+u[ii]-v[kk,ii];qr=v[kk,ii]-v[kk,jj];rs=M[ii,kk]>0
 ck(e,'F_first_law',wf+qf,u[j]-u[i]);ck(e,'R_first_law',wr+qr,u[ii]-u[jj])
 wt=np.exp(-sig);ck(e,'R85_sample',[wf.mean(),qf.mean(),wt.mean(),rs.mean(),wr.mean(),qr.mean()],[old[k] for k in ['mc_work','mc_heat','mc_ift','mc_reverse_support','mc_reverse_work','mc_reverse_heat']],1e-8)
 logf=np.log(p[i])+np.log(M[i,k])+np.log((1-alpha)*(i==j)+alpha*pi[k,j]);logr=np.log(pm[k])+np.log(p[j])+np.log((1-alpha)*(i==j)+alpha*pi[k,i]);ck(e,'feedback_sample_log_ratio',logf-logr,sig)
 # original feedback Hamiltonian stages, plus initial measurement and reset states kept in same joint law.
 U0=float(p@u);Uq=float(np.sum(joint.T*v));Ur=float(pm@np.sum(b*v,1));Uend=float(end@u)
 stages=[[U0,float(H(p)),float(H(pm)),I0,0,0],[Uq,float(H(p)),float(H(pm)),I0,float(np.sum(joint.T*(v-u))),0],[Ur,float(H(end)),float(H(pm)),I1,float(np.sum(joint.T*(v-u))),Q],[Uend,float(H(end)),float(H(pm)),I1,W,Q],[U0,float(H(p)),float(H(pm)),0,W,Q+float((p-end)@u)]]
 # last stage is system-only restoration after memory reset; Q column excludes memory heat.
 hq=np.full(m,.05/(m-1));hq[0]=.95;stages[-1][2]=float(H(hq));qr0=np.broadcast_to(hq,(n,m));post=j1/end[:,None]
 hmc=float(p@H(M));hm=float(H(pm));hmy=float(end@H(post));ck(e,'initial_conditional_entropy',hm-hmc,I0);ck(e,'terminal_conditional_entropy',hm-hmy,I1)
 meas_bound=float(H(hq))-hmc;side_bound=hmy-float(H(hq));blind_bound=hm-float(H(hq));ck(e,'reset_bound_saving',blind_bound-side_bound,I1)
 ck(e,'reversible_cycle_bound',meas_bound+BETA*W+side_bound,sr+df)
 rr=[]
 for K in KS:
  side=anneal(post,qr0,K,end,e);blind=anneal(pm,hq,K,[1.],e)
  ck(e,'side_bound',side['bound'],side_bound);ck(e,'blind_bound',blind['bound'],blind_bound)
  ck(e,'finite_reset_saving',blind['W']-side['W'],I1+blind['diss']-side['diss'])
  meas=None if eps==0 else anneal(qr0,M,K,p,e)
  if meas is not None:
   ck(e,'measurement_bound',meas['bound'],meas_bound)
   Wtot=meas['W']+BETA*W+side['W'];Btot=meas['W']+BETA*W+blind['W'];Qtot=meas['Q']+BETA*(Q+float((p-end)@u))+side['Q'];Bq=meas['Q']+BETA*(Q+float((p-end)@u))+blind['Q']
   ck(e,'closed_side_first_law',Wtot+Qtot,0);ck(e,'closed_blind_first_law',Btot+Bq,0)
   ck(e,'closed_side_EP',Wtot,sr+df+meas['diss']+side['diss']);ck(e,'closed_blind_EP',Btot,sr+df+I1+meas['diss']+blind['diss']);assert min(Wtot,Btot)>-1e-10
  else:Wtot=Btot=Qtot=Bq=None
  rr.append(dict(K=K,measurement=None if meas is None else {k:meas[k] for k in ['W','Q','bound','diss']},side={k:side[k] for k in ['W','Q','bound','diss']},blind={k:blind[k] for k in ['W','Q','bound','diss']},Wtotal_side=Wtot,Wtotal_blind=Btot,Qtotal_side=Qtot,Qtotal_blind=Bq,finite_reset_saving=blind['W']-side['W'],measurement_stages=meas['stages'] if meas is not None else None,side_stages=side['stages'],blind_stages=blind['stages']))
 return dict(protocol=c['protocol'],family=c['family'],core=c['core'],eps=eps,alpha=alpha,n=n,m=m,I0=I0,I1=I1,W=W,Q=Q,DE=DE,sigma_rel=sr,D_final=df,measurement_bound=meas_bound,side_bound=side_bound,blind_bound=blind_bound,exact_support=supp,IFT=float(wt.mean()),sample_reverse_support=float(rs.mean()),ess=float(wt.sum()**2/(wt@wt)),sample_work_heat_cov=float(np.cov(wf,qf,ddof=0)[0,1]),work_heat_mean=[float(wf.mean()),float(qf.mean())],stages=stages,reset=rr)
def driven(c,old,indices,e):
 u=np.array(c['e0']);v=np.array(c['em'][0]);mid=.5*(u+v);p,pm,p1=map(gib,[u,mid,v]);r=old['refresh'];n=len(u)
 # work depends on i,j; exact heat mean from final marginal; work-heat covariance via conditional final mean.
 A=(1-r)*np.eye(n)+r*pm;f=p[:,None]*A;w=(mid-u)[:,None]+(v-mid)[None,:];qmean=mid[None,:]-mid[:,None]+r*((p1@v)-v[None,:])
 W=float(np.sum(f*w));Q=float(np.sum(f*qmean));cov=float(np.sum(f*(w-W)*(qmean-Q)));ck(e,'R100_mean_W_Q',[W,Q],[old['forward_cumulants'][0],old['mean_heat']]);df=old['df']
 rr=[]
 for k,sign in [(0,1),(1,-1)]:
  i,j,k0=indices[k].T
  if sign==1:
   W0=mid[i]-u[i]+v[j]-mid[j];Q0=mid[j]-mid[i]+v[k0]-v[j];D=v[k0]-u[i]
  else:
   # reverse stored i,j,k in forward orientation (end,start order reversed in process)
   W0=-(mid[i]-u[i]+v[j]-mid[j]);Q0=mid[i]-mid[j]+v[j]-v[k0];D=u[i]-v[k0]
  ck(e,'R100_sample_first_law',W0+Q0,D);wt=np.exp(-BETA*(W0-sign*df));a=old['F' if sign==1 else 'R'][-1];ck(e,'R100_sample_IFT',np.log(wt.mean()),a['log_IFT']);ck(e,'R100_sample_W',W0.mean(),old['sample_work_means'][k])
  hist,xe,ye=np.histogram2d(W0,Q0,bins=20);assert hist.sum()==len(W0)
  rr.append(dict(W=float(W0.mean()),Q=float(Q0.mean()),cov=float(np.cov(W0,Q0,ddof=0)[0,1]),sample_first_law=float(np.max(abs(W0+Q0-D))),logIFT=float(np.log(wt.mean())),ESS=float(wt.sum()**2/(wt@wt)),hist=hist.tolist(),W_edges=xe.tolist(),Q_edges=ye.tolist()))
 return dict(context=old['context'],refresh=r,exact_W=W,exact_Q=Q,exact_cov=cov,rows=rr,stages=old['stages'],df=df)
def main():
 t=time.monotonic();src={};err={};b=read(pin(85,'BRANCH_ENERGY85.json',src));a=read(pin(91,'THERMAL91.json',src));o=read(pin(85,'THERMAL85.json',src));s=pin(85,'THERMAL_SAMPLES85.npz',src);d=read(pin(100,'THERMAL100.json',src));ss=pin(100,'THERMAL_SAMPLES100.npz',src);assert sha(s)==o['raw_array_sha'] and sha(ss)==d['array_sha']
 raw={r['path']:r['sha256'] for r in b['raw_receipts']};assert len(raw)==2448
 with cf.ThreadPoolExecutor(max_workers=6) as pool:assert dict(pool.map(rehash,raw.items()))==raw
 C=b['contexts'];ix={(x['protocol'],x['family'],x['core']):x for x in C};assert len(ix)==104
 rows=[];dv=[]
 with np.load(s) as z:
  F=z['forward'];R=z['reverse'];assert F.shape==(832,2048,3)
  for i,(x,y) in enumerate(zip(a['cases'],o['cases'])):
   k=tuple(x[k] for k in ['protocol','family','core']);assert all(x[k0]==y[k0] for k0 in ['protocol','family','core','eps','alpha'])
   rows.append(feedback(ix[k],x,y,F[i],R[i],err))
   if (i+1)%104==0:print('FEEDBACK',i+1,flush=True)
 with np.load(ss) as z:
  A=z['indices'];assert A.shape==(312,2,4096,3)
  for x,v in zip(d['cases'],A):dv.append(driven(C[x['context']],x,v,err))
 assert len(rows)==832 and len(dv)==312
 dump(S/'THERMO104.json',dict(status='PASS_SCOPED',cases=rows,driven=dv,feedback_cases=832,finite_cycle_cases=624*4,singular_measurement_cases=208*4,reset_cases=832*4*2,driven_cases=312,archived_feedback_samples=832*2*2048,archived_driven_samples=312*2*4096,raw_receipts=raw,source_hashes=src,checks=err,elapsed_s=time.monotonic()-t,scope='Explicit matched classical reference measurement, feedback, reset and final Gibbs restoration. Finite measurement only full support; no native physical work/bath/controller cost.'))
 print('THERMO',err,flush=True)
if __name__=='__main__':main()
