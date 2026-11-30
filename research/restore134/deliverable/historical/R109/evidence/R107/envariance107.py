from record107 import *
def main():
 r=read(S/'RECORD107.json');a=read(S/'INDEPENDENT107.json');q=read(S/'SUMMARY107.json');err={};p=pin(95,'JOINT95.npz',a['source_hashes']);rows=[]
 with np.load(p) as z:D={k:z[k] for k in z.files}
 ix={(int(g),int(c),pr,mo):i for i,(g,c,pr,mo) in enumerate(D['meta'])}
 for v in r['rows']:
  g,c,pr,mo,d,xi,s=[v[k] for k in ['family','core','protocol','mode','depth','xi','success']];n=d+1;J=D['J'+str(d)][ix[g,c,pr,mo]];bits=np.arange(2**n)//2;mask=np.array([[int(i^j).bit_count() for j in bits] for i in bits]);J=J*xi**mask
  e,u=np.linalg.eigh(J);assert e.min()>-1e-10
  amp=u*np.sqrt(np.maximum(e,0));ck(err,'purification_reduction',amp@adj(amp),J);vals=[]
  for ptr in [d,0]:
   perm=[ptr]+[i for i in range(n) if i!=ptr];A0=amp.reshape([2]*n+[2**n]).transpose(perm+[n]).reshape(2,-1)
   U,L,V=np.linalg.svd(A0,full_matrices=False);ck(err,'schmidt_reconstruction',(U*L)@V,A0);ck(err,'schmidt_spectrum',L**2,np.linalg.eigvalsh(A0@adj(A0))[::-1])
   A1=np.outer(U[:,1],V[1])*L[0]+np.outer(U[:,0],V[0])*L[1]
   residual=float(np.linalg.norm(A0-A1));ck(err,'compensated_swap',residual,np.sqrt(2)*abs(L[0]-L[1]))
   P=np.array([np.exp(.7j),np.exp(-.7j)]);A2=(U*(L*P))@(P.conj()[:,None]*V);ck(err,'compensated_phase',A2,A0)
   vals.append([float(L[0]**2),float(L[1]**2),residual,float(abs(np.vdot(A0,A1))**2),float(abs(L[0]**2-L[1]**2)<1e-10)])
  rows.append(dict(family=g,core=c,protocol=pr,mode=mo,depth=d,xi=xi,success=s,values=vals))
 assert len(rows)==5184
 groups=[]
 for pr,mo,d,xi in product(['native_repeat','pair_diagnostic'],['plus81','minus81','eraseplus81','base81'],[1,2,3],[0.,.5,1.]):
  v=[x for x in rows if (x['protocol'],x['mode'],x['depth'],x['xi'])==(pr,mo,d,xi)];assert len(v)==72
  x=np.array([r['values'] for r in v]);groups.append(dict(protocol=pr,mode=mo,depth=d,xi=xi,ci=ci(x.reshape(3,24,2,5).mean(0)).tolist()))
 dump(S/'ENVARIANCE107.json',dict(status='PASS_SCOPED',rows=rows,groups=groups,pointers=['system','first_record'],fields=['lambda0','lambda1','swap_residual','swap_fidelity','degenerate_spectrum'],checks=err,scope='Declared purification bipartition, Schmidt swap and phases, not actual native or Z-pointer envariance.'))
 q['counts']['schmidt_cases']=2*len(rows);a['counts']=q['counts'];a['checks'].update(err);a['independence']+='; explicit spectral purification and SVD compensated swap/phase checks';dump(S/'SUMMARY107.json',q);dump(S/'INDEPENDENT107.json',a)
 print('SCHMIDT',2*len(rows),err,flush=True)
 for v in groups:
  if v['mode']=='plus81' and v['depth']==3 and v['xi']==1.:print(v['protocol'],v['ci'][0],flush=True)
if __name__=='__main__':main()
