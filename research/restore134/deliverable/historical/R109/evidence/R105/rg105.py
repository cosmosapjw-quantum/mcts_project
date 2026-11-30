from common105 import *
import gzip
LS=[13,15,17,19,21];BS=[1,2,4,8,16,32];HS=[16,32,64];LAM=np.array([0.,.25,.5,.75,.95])
R87=B/'mqft_restore87_20261128'
FIELDS=['chi_A','chi_X','chi_innov','chi_cross','KL_A','KL_X','H_A','H_X','relative_PR_A','relative_PR_X','block_PR_A','block_PR_X','Q_mean','mark_var_total','mark_var_between','mark_var_within','nblocks','detail_A','detail_X','detail_innov','detail_mark','KL_loss_A','KL_loss_X','lift_TV_A','lift_TV_X']
DEC=['conditional_KL','conditional_TV','full_forecast_KL','coarse_forecast_KL']
def kl(p,q):
 mask=p>0;return float(np.sum(p[mask]*np.log(p[mask]/q[mask])))
def blocks(L,legal):
 y,x=np.divmod(legal,L);out=[]
 for b in BS:
  lab=(y//b)*((L+b-1)//b)+x//b;_,a=np.unique(lab,return_inverse=True);u=np.bincount(a)/len(a);out.append((a,u))
 return out
def agg(x,a,n):return np.bincount(a,weights=x,minlength=n)
def control(e):
 p=np.ones(16)/32;p[[0,2,8,10]]=5/32
 q=np.ones(16)/32;q[[0,1,4,5]]=5/32;u=np.ones(16)/16;g=blocks(4,np.arange(16))[1][0]
 ck(e,'scalar_collision_entropy',H(p),H(q));ck(e,'scalar_collision_chi',np.sum((p-u)**2/u),np.sum((q-u)**2/u))
 a=agg(p,g,4);b=agg(q,g,4);ck(e,'collision_TV',.5*abs(a-b).sum(),.375)
 return dict(p=p.tolist(),q=q.tolist(),H=float(H(p)),chi2=float(np.sum((p-u)**2/u)),coarse_p=a.tolist(),coarse_q=b.tolist(),TV=.375)
def one(arg):
 L,r=arg;f=B/r['path'];assert f.stat().st_size==r['bytes'] and sha(f)==r['sha256']
 with gzip.open(f,'rt') as z:_,row,end=map(json.loads,z)
 tr=row['trace'];sp=tr['spec'];h=r['budget'];beta=sp['root_law']['beta_p'][0];assert sp['budget']==h==end['backups'] and sp['seed']==r['seed'] and beta==[0.,10/3,8.,16.,math.log(L*L)][r['beta_index']]
 es=sorted(tr['replicas'][0]['events'],key=lambda e:e['root_selection']['clock']);assert len(es)==h
 legal=np.flatnonzero(np.array(tr['root']['board'])==0);n=len(legal);e={};P=[];act=[];mark=[]
 for j,ev in enumerate(es):
  law=ev['root_selection']['law'];a=np.array(law['actions']);o=np.argsort(a);p=np.array(law['p'])[o];s=np.array(law['scores'])[o];assert np.array_equal(a[o],legal) and law['t']==j and a[law['picked']]==ev['actions'][0] and all(law['active']) and law['logit_h']==0
  ck(e,'raw_probability',p,soft(beta*s));P.append(p);act.append(int(np.searchsorted(legal,ev['actions'][0])));z=ev['root_value'];assert z==(-1)**len(ev['actions'])*ev['leaf_value'];mark.append(z)
 P=np.array(P);act=np.array(act);mark=np.array(mark);G=blocks(L,legal);out=[];ref=[]
 for H0 in HS:
  if H0>h:continue
  A=P[:H0].mean(0);X=np.bincount(act[:H0],minlength=n)/H0;S1=agg(mark[:H0]/H0,act[:H0],n);S2=agg(mark[:H0]**2/H0,act[:H0],n);Q=np.divide(S1,X,out=np.zeros(n),where=X>0);mu=float(mark[:H0].mean());vv=float(np.mean((mark[:H0]-mu)**2));rows=[];lifts=[]
  for a,u in G:
   m=len(u);p=agg(A,a,m);x=agg(X,a,m);s1=agg(S1,a,m);s2=agg(S2,a,m);q=np.divide(s1,x,out=np.zeros(m),where=x>0)
   ca=float(np.sum((p-u)**2/u));cx=float(np.sum((x-u)**2/u));ce=float(np.sum((x-p)**2/u));cr=float(2*np.sum((p-u)*(x-p)/u));ck(e,'chi_split',cx,ca+ce+cr)
   bv=float(np.sum(x*(q-mu)**2));wv=float(np.sum(s2-x*q*q));ck(e,'mark_variance',vv,bv+wv);ck(e,'mark_mean',s1.sum(),mu)
   assert wv>=-1e-10 and bv>=-1e-10
   # reconstruct piecewise constant probability on original support.
   pa=p[a]/(n*u[a]);xx=x[a]/(n*u[a]);rr=(p/u)[a];rx=(x/u)[a];de=rx-rr
   ck(e,'lift_mass',pa.sum(),1);ck(e,'lift_X_mass',xx.sum(),1)
   ck(e,'lift_chi',ca,np.mean((rr-1)**2));ck(e,'KL_lift',kl(A,pa),kl(A,np.ones(n)/n)-kl(p,u));ck(e,'KL_lift_X',kl(X,xx),kl(X,np.ones(n)/n)-kl(x,u))
   # direct independent marks from observed draws (not aggregating S1/S2).
   lab=a[act[:H0]];ck(e,'mark_between_direct',bv,np.mean((q[lab]-mu)**2));ck(e,'mark_within_direct',wv,np.mean((mark[:H0]-q[lab])**2))
   rows.append([ca,cx,ce,cr,kl(p,u),kl(x,u),float(H(p)),float(H(x)),1/(1+ca),1/(1+cx),1/float(p@p),1/float(x@x),mu,vv,bv,wv,m,0,0,0,0,0,0,.5*abs(A-pa).sum(),.5*abs(X-xx).sum()])
   lifts.append((rr,rx,de,q[a],p,x,u,lab))
  for j in range(5):
   z0,z1=lifts[j:j+2];v0,v1=rows[j:j+2]
   for k,idx in [(0,0),(1,1),(2,2)]:
    detail=float(np.mean((z0[k]-z1[k])**2));v0[17+k]=detail;ck(e,'orthogonal_detail',v0[idx]-v1[idx],detail);ck(e,'orthogonal_inner',np.mean((z0[k]-z1[k])*(z1[k]-(1 if k<2 else 0))),0)
   dm=float(np.mean((z0[3][act[:H0]]-z1[3][act[:H0]])**2));v0[20]=dm;ck(e,'mark_detail',v0[14]-v1[14],dm)
   v0[21]=v0[4]-v1[4];v0[22]=v0[5]-v1[5];assert min(v0[21:23])>-1e-9
   # independently nested coarse map (every child lies within one parent)
   a,u=G[j];b,w=G[j+1];ix=np.zeros(len(u),int);ix[a]=b;assert np.array_equal(ix[a],b)
   ck(e,'nested_A',agg(z0[4],ix,len(w)),z1[4]);ck(e,'nested_X',agg(z0[5],ix,len(w)),z1[5])
  v=np.asarray(rows);ck(e,'chi_telescope',v[:-1,17:20].sum(0),v[0,:3]);ck(e,'mark_telescope',v[:-1,20].sum(),v[0,14]);ck(e,'KL_telescope',v[:-1,21:23].sum(0),v[0,4:6])
  out.append(v);full=np.zeros((3,L*L));full[:,legal]=[A,X,Q];ref.append(full)
 # decoder with actual future coarse mass explicitly supplied; also unconditional forecast separate.
 dec=None
 if h==64:
  AA=[P[:16].mean(0),np.bincount(act[:16],minlength=n)/16];YY=[P[16:].mean(0),np.bincount(act[16:],minlength=n)/48]
  dec=np.empty((4,2,2,len(LAM),4))
  for j,(a,u) in enumerate(G[1:5]):
   for k,z in enumerate(AA):
    zB=agg(z,a,len(u));ref=1/(n*u[a]);prior=np.divide(z,zB[a],out=ref.copy(),where=zB[a]>0)
    ck(e,'early_conditional_norm',agg(prior,a,len(u)),1)
    for t,y in enumerate(YY):
     yB=agg(y,a,len(u))
     for l,lam in enumerate(LAM):
      c=(1-lam)*ref+lam*prior;q=yB[a]*c;qb=(1-lam)*u+lam*zB;full=qb[a]*c
      k0=kl(y,q);k1=kl(y,full);kc=kl(yB,qb);ck(e,'decoder_KL_chain',k1,k0+kc);ck(e,'decoder_coarse_mass',agg(q,a,len(u)),yB);ck(e,'forecast_mass',full.sum(),1)
      dec[j,k,t,l]=[k0,.5*abs(y-q).sum(),k1,kc]
 return [r[x] for x in ['cohort','core','arm','beta_index','rep','budget']],out,dec,e,legal,act,mark,P
def main():
 t=time.monotonic();src={};err={};m=read(B/'mqft_restore98_20261128'/'RUN_MANIFEST98.json');raw=m['prior_raw_receipts'];assert len(raw)==4320
 for n,f in [(77,'ORIGINAL_RG_AUDIT77.json'),(77,'CLOSURE77.json'),(87,'ERRATUM86.json'),(98,'SUMMARY98.json'),(99,'FITS99.json'),(102,'SUMMARY102.json'),(103,'SUMMARY103.json')]:pin(n,f,src)
 p=pin(103,'MEASURE103.npz',src);p0=pin(98,'RG98.npz',src);old=np.load(p);rg=np.load(p0);arr={};groups=[];recs={};count=0;draws=0;dc=0
 for L in LS:
  a=R87/f'AUDIT_L{L}.json';k=str(a.relative_to(B));assert sha(a)==m['inputs'][k];src[k]=sha(a);rs=read(a)['raw_receipts'];assert len(rs)==864
  M=[];V=[];DM=[];DV=[];ix={tuple(x):i for i,x in enumerate(old[f'M{L}'])};rgi={tuple(x):i for i,x in enumerate(rg[f'M{L}'])};ind=old[f'Z{L}'];RV=rg[f'V{L}']
  with cf.ProcessPoolExecutor(max_workers=10) as pool:
   for r,z in zip(rs,pool.map(one,[(L,r) for r in rs],chunksize=3)):
    mm,vs,dec,e,legal,act,mark,P=z;assert raw[r['path']]==r['sha256'];recs[r['path']]=r['sha256'];draws+=len(act)
    for k0,v in e.items():err[k0]=max(err.get(k0,0.),v)
    for h,v in zip([h for h in HS if h<=mm[-1]],vs):
     meta=mm+[h];i=ix[tuple(meta)];j=rgi[tuple(meta)];A=P[:h].mean(0);X=np.bincount(act[:h],minlength=len(legal))/h;s1=agg(mark[:h]/h,act[:h],len(legal));Q=np.divide(s1,X,out=np.zeros(len(legal)),where=X>0)
     ck(err,'R103_A',A,ind[i,0,legal]);ck(err,'R103_X',X,ind[i,1,legal]);ck(err,'R103_Q',Q,ind[i,2,legal]);ck(err,'R98_KL',v[:,4:6],RV[j,:,:2]);M.append(meta);V.append(v);count+=1
    if dec is not None:DM.append(mm);DV.append(dec);dc+=1
  M=np.array(M);V=np.array(V);DM=np.array(DM);DV=np.array(DV);assert V.shape==(2080,6,len(FIELDS)) and DV.shape==(608,4,2,2,5,4)
  arr.update({f'M{L}':M,f'V{L}':V,f'DM{L}':DM,f'DV{L}':DV})
  for co,arm,bi,bud,h in sorted(set(tuple(x[[0,2,3,5,6]]) for x in M)):
   ii=np.all(M[:,[0,2,3,5,6]]==[co,arm,bi,bud,h],1);root=np.stack([V[ii&(M[:,1]==c)].mean(0) for c in range(8)]);groups.append(dict(L=L,cohort=int(co),arm=int(arm),bi=int(bi),budget=int(bud),h=int(h),reps=int(ii.sum()/8),ci=ci(root).tolist()))
  print('RG L',L,count,draws,dc,flush=True)
 assert recs==raw and count==10400 and draws==215040 and dc==3040 and len(groups)==400
 np.savez_compressed(S/'RG105.npz',**arr)
 dump(S/'RG105.json',dict(status='PASS_SCOPED',paths=4320,draws=draws,prefixes=count,scale_rows=count*6,decoder_paths=dc,groups=groups,fields=FIELDS,decoder_fields=DEC,scales=BS,lambda_grid=LAM.tolist(),control=control(err),checks=err,raw_receipts=raw,source_hashes=src,array_sha=sha(S/'RG105.npz'),elapsed_s=time.monotonic()-t,scope='Exact nested density and marked moment hierarchy; conditional decoder oracle coarse mass, separate full forecast. Not physical RG fixed point.'))
 print('DONE',err,flush=True)
if __name__=='__main__':main()
