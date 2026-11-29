from record107 import *
from sequence107 import dist,compare
from itertools import product
def direct_red(a,keep,n):
 rest=[i for i in range(n) if i not in keep];d=2**len(keep);e=2**len(rest);idx=np.empty((d,e),int)
 for i,j in product(range(d),range(e)):
  v=[0]*n
  for k,l in enumerate(keep):v[l]=(i>>(len(keep)-1-k))&1
  for k,l in enumerate(rest):v[l]=(j>>(len(rest)-1-k))&1
  idx[i,j]=sum(x<<(n-1-k) for k,x in enumerate(v))
 return sum(a[np.ix_(idx[:,k],idx[:,k])] for k in range(e))
def main():
 t=time.monotonic();a=read(S/'RECORD107.json');b=read(S/'SEQUENCE107.json');src=a['source_hashes']|b['source_hashes'];raw=a['raw_receipts']|b['raw_receipts'];err={}
 assert len(raw)==4184 and len(set(a['raw_receipts'])&set(b['raw_receipts']))==3456 and all(sha(B/k)==v for k,v in src.items())
 p=pin(95,'JOINT95.npz',src)
 with np.load(p) as z:D={k:z[k] for k in z.files}
 ix={(int(g),int(c),p,m):i for i,(g,c,p,m) in enumerate(D['meta'])};ncheck=0;counts=[];groups=[]
 for row in a['rows']:
  g,c,p,m,d,x,s=[row[k] for k in ['family','core','protocol','mode','depth','xi','success']]
  if d!=3:continue
  J=D['J3'][ix[g,c,p,m]];n=4;b0=np.arange(16)//2;dist0=np.array([[int(i^j).bit_count() for j in b0] for i in b0]);J=J*x**dist0
  for f in row['fragments']:
   ptr=0 if f['pointer']=='first_record' else 3;fs=f['fragment'];k=len(fs)
   if k!=(2 if ptr==0 else 3):continue
   A=direct_red(J,[ptr]+fs,n);v=f['values'];d0=2**k;P0=A[:d0,:d0];P1=A[d0:,d0:];p0=np.trace(P0).real;p1=np.trace(P1).real
   ck(err,'independent_pointer_p',p0,v[1]);ck(err,'coherence_block_svd',svdvals(A[:d0,d0:]).sum(),v[6]);projs=[[],[]];errs=[];eq=[]
   for j in range(k):
    U=direct_red(P0,[j],k);V=direct_red(P1,[j],k);delta=U-V;w=np.linalg.eigh(delta)[1];projs[0].append(np.outer(w[:,1],w[:,1].conj()));projs[1].append(np.outer(w[:,0],w[:,0].conj()));errs.append((1-svdvals(delta).sum())/2)
    if min(p0,p1)>1e-15:eq.append(.5*svdvals(U/p0-V/p1).sum())
   cand=np.zeros_like(A);v0=kron(projs[0]);v1=kron(projs[1]);cand[:d0,:d0]=p0*v0;cand[d0:,d0:]=p1*v1
   ck(err,'independent_allcorrect',np.trace(P0@v0).real+np.trace(P1@v1).real,v[11]);ck(err,'independent_candidate',.5*svdvals(A-cand).sum(),v[10]);ck(err,'independent_local_Bayes',max(max(errs),0),v[7]);ck(err,'independent_SBS_lower',max(v[6],max(max(errs),0)),v[9]);ncheck+=1
   if eq:ck(err,'independent_eq_separation',min(eq),v[8])
 assert ncheck==3456
 for pr,mode,d,xi,ptr in product(['native_repeat','pair_diagnostic'],['plus81','minus81','eraseplus81','base81'],[1,2,3],[0.,.5,1.],['first_record','system_Z']):
  rs=[r for r in a['rows'] if (r['protocol'],r['mode'],r['depth'],r['xi'])==(pr,mode,d,xi)];k=d-1 if ptr=='first_record' else d
  if not k:continue
  for size in range(1,k+1):
   z=np.array([f['values'] for r in rs for f in r['fragments'] if f['pointer']==ptr and len(f['fragment'])==size]);assert len(z)==72*math.comb(k,size)
   # Match core indices across the three families, retaining 24 blocks rather than counting 72 as independent.
   assert [(r['family'],r['core']) for r in rs]==[(g,c) for g in range(3) for c in range(24)]
   zz=z.reshape(3,24,-1,z.shape[1]).mean((0,2));groups.append(dict(protocol=pr,mode=mode,depth=d,xi=xi,pointer=ptr,size=size,n=len(z),root_blocks=24,ci=ci(zz).tolist(),nondegenerate=int((z[:,0]>1e-6).sum()),nondegenerate_SBS_lb_gt01=int(((z[:,0]>1e-6)&(z[:,9]>.1)).sum()),nondegenerate_SBS_lb_gt001=int(((z[:,0]>1e-6)&(z[:,9]>.01)).sum()),mean_abs_consensus_product_error=float(abs(z[:,11]-z[:,13]).mean())))
 assert len(groups)==216
 # Complete sequence identity: cumulative measures are convex mixtures, TV comparison mechanically diluted.
 with np.load(S/'SEQUENCE107.npz') as z:
  M=z['meta'];A=z['code'];depth=z['depth'];C=z['cumulative'];W=z['disjoint'];assert sha(S/'SEQUENCE107.npz')==b['array_sha'];check=0;third=[];t3=np.full((len(A),4,2),np.nan)
  for i,seq in enumerate(A):
   for j in range(1,4):
    u=dist(seq[:32*j]);v=dist(seq[32*j:32*(j+1)]);w=dist(seq[:32*(j+1)]);tv=compare(u,v)[1];ck(err,'cumulative_TV_dilution',compare(w,u)[1],tv/(j+1));ck(err,'sequence_saved_cumulative_TV',compare(w,u)[1],C[i,j,7]);ck(err,'sequence_saved_disjoint_JS',compare(v,dist(seq[32*(j-1):32*j]))[0],W[i,j,6]);check+=1
   for j in range(4):
    x=seq[32*j:32*(j+1)];x=x[x%226!=0];t3[i,j,0]=len(x);t3[i,j,1]=max(dist(x).values()) if len(x) else np.nan
   if np.all(t3[i,[0,3],0]>0):
    x=seq[:32];x=x[x%226!=0];y=seq[-32:];y=y[y%226!=0];third.append([*M[i].tolist(),*compare(dist(x),dist(y))])
  assert check==10368
  valid=[]
  for g,ar in product(range(3),range(6)):
   q=M[:,0]==g;q&=M[:,3]==ar;v=t3[q];tt=[x for x in third if (x[0],x[3])==(g,ar)]
   valid.append(dict(family=g,arm=ar,paths=int(q.sum()),depth3_counts=np.sum(v[:,:,0],0).astype(int).tolist(),windows_nonempty=np.count_nonzero(v[:,:,0],axis=0).tolist(),mean_peak_defined=[float(np.nanmean(v[:,j,1])) if np.isfinite(v[:,j,1]).any() else None for j in range(4)],early_late_both_nonempty=len(tt),conditional_JS_mean=float(np.mean(np.asarray(tt)[:,4])) if tt else None,conditional_TV_mean=float(np.mean(np.asarray(tt)[:,5])) if tt else None))
  seq_summary=[]
  for g in b['groups']:
   x=np.array(g['ci'])[0];r=np.array(g['heldout_ci'])[0];seq_summary.append(dict(family=g['family'],arm=g['arm'],final_cumulative=x[0,-1].tolist(),final_disjoint=x[1,-1].tolist(),heldout=r.tolist(),depth3=next(v for v in valid if (v['family'],v['arm'])==(g['family'],g['arm']))))
 # Prior authenticated evidence plus new actual comparison. No new re-execution of older fits.
 for stage,f0 in [(101,'QUANTUM101.npz'),(87,'CRITICAL87.json'),(99,'FITS99.json'),(76,'ORIGINAL_CLAIM_AUDIT76.json')]:pin(stage,f0,src)
 p=read(pin(103,'SUMMARY103.json',src));q=read(pin(104,'SUMMARY104.json',src));r=read(pin(106,'SUMMARY106.json',src));v=read(pin(101,'SUMMARY101.json',src));bar=read(pin(88,'BARRIER88.json',src));rsp=read(pin(93,'RESPONSE93.json',src));old96=read(pin(96,'SUMMARY96.json',src));p68=read(B/'mqft_restore68_20261126'/'RUN_MANIFEST68.json')
 # provenance of historical manifest, whose internal audit/campaign hashes already pinned.
 src[str((B/'mqft_restore68_20261126'/'RUN_MANIFEST68.json').relative_to(B))]=sha(B/'mqft_restore68_20261126'/'RUN_MANIFEST68.json')
 risk=[x for x in bar['paths'] if x['eligible']];heights=[x['height'] for x in risk if x.get('height') is not None]
 panels=[
 dict(panel='authentic temperature',id='L03',source='R103 SUMMARY103.json',status='CORRECTED_ALGORITHMIC',value=p['counts']['R87_identified'],unit='identified conditional score slopes',limit='No physical T; 4320 flat initial selections.'),
 dict(panel='scaling discovery',id='L04',source='R103 SUMMARY103.json; R106 SUMMARY106.json',status='CORRECTED_FINITE',value=p['counts']['scaling_models'],unit='bounded slope scaling fits',limit='No universal scaling; prior held-size comparison negative.'),
 dict(panel='measurement quality',id='L05',source='R103 SUMMARY103.json',status='CORRECTED_TYPED',value=p['counts']['projection_cases'],unit='full-support projections',limit='Do not sum unlike units.'),
 dict(panel='thermodynamics',id='L06',source='R104 SUMMARY104.json',status='CORRECTED_REFERENCE',value=q['counts']['finite_cycles'],unit='full-support reference cycle conditions',limit='No native physical bath/work.'),
 dict(panel='critical phenomena',id='L07',source='R106 SUMMARY106.json; R87 CRITICAL87.json; R99 FITS99.json',status='PARTIAL',value=0,unit='physical critical points identified',limit='Frozen peaks not critical; exponent not identified.'),
 dict(panel='information thermodynamics',id='L08',source='R104 SUMMARY104.json',status='CORRECTED_NATIVE_AND_REFERENCE',value=q['counts']['native_draws'],unit='actual schedule label selections',limit='Native information not work; reference feedback distinct.'),
 dict(panel='decoherence',id='L09',source='R101 SUMMARY101.json',status='CORRECTED_DECLARED_Q',value=v['counts']['local_events'],unit='history-conditioned declared channel events',limit='No native physical coherence.'),
 dict(panel='tunneling',id='L10',source='R88 BARRIER88.json',status='CORRECTED_NATIVE_RISK',value=sum(x.get('event',False) for x in risk),unit='observed eligible barrier hits',limit='Not quantum tunneling; 3071 eligible risk paths.'),
 dict(panel='entanglement',id='L11',source='R101 SUMMARY101.json; R107 RECORD107.json',status='CORRECTED_DECLARED_Q',value=v['counts']['system_record_NPT'],unit='declared system-record NPT cases',limit='No observed native entanglement.'),
 dict(panel='cross validations',id='L12',source='R68 AUDIT68.json; R107 SEQUENCE107.json',status='CORRECTED_SCOPED',value=78,unit='completed archived games',limit='2 failed; external independent search same evaluator family, unmatched wall cost.')]
 # Additional original subordinate reports crosswalk, keep historical acceptance states.
 import csv
 qm={r['id']:r for r in csv.DictReader(open(B/'mqft_restore106_20261129'/'QUALITY_MATRIX106.csv'))}
 sub=[dict(id=k,state=('CORRECTED_SCOPED_R107' if k in ['L15','L19'] else qm[k]['corrected_output_state']),scope=({'L15':'Declared record information, SBS distance and joint readout; native physical objectivity unresolved.','L19':'Actual disjoint and cumulative visited path stability; declared pointer controls, physical envariance unresolved.'}.get(k,qm[k]['latest_scope']))) for k in ['L13','L14','L15','L16','L17','L18','L19','L20']]
 cv=dict(panels=panels,subreports=sub,game_groups=b['game_groups'],external_identity=p68['external'],registered_games=80,completed=78,failed=2,native_searches=853,external_moves=471,barrier=dict(registered=len(bar['paths']),eligible=len(risk),hits=sum(x.get('event',False) for x in risk),height_mean=float(np.mean(heights)),unit='declared score landscape barrier'),temperature=dict(R87_identified=p['counts']['R87_identified'],R87_flat=p['counts']['R87_flat'],R79_identified=p['counts']['R79_identified'],physical_T=0),critical_points=0,scope='Original ten panels each typed, partial/blocked preserved; authentic same-evaluator external search archival comparison; no new experiments.')
 dump(S/'COMPREHENSIVE107.json',cv)
 counts=dict(raw_receipts=len(raw),native_paths=b['paths'],native_backups=b['draws'],forced_diagnostic_receipts=648,archived_games=80,complete_games=78,record_states=a['states'],fragment_cases=a['fragment_cases'],independent_full_fragment_checks=ncheck,sequence_TV_checks=check,depth3_events=b['depth_counts'][2],depth3_early_late_valid=len(third),heldout_root_arm_conditions=len(b['heldout']),physical_SBS_certified=0,physical_envariance_certified=0)
 dump(S/'SUMMARY107.json',dict(status='PASS_SCOPED',counts=counts,groups=groups,sequence=seq_summary,game_groups=b['game_groups'],panels=panels,control=a['controls'],scope='Declared finite SBS interval and joint readouts, actual sequence robustness and typed comprehensive report.'))
 dump(S/'INDEPENDENT107.json',dict(status='PASS_SCOPED',counts=counts,checks={**a['checks'],**b['checks'],**err},raw_receipts=raw,source_hashes=src,software=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()),independence='Independent explicit bit-index reductions, SVD bounds and product Born readouts, all sequence TV mixture identities, independent raw R68 legality/terminal reconstruction; same agent.'))
 print('COUNTS',counts,'CHECKS',err,flush=True)
 for v in groups:
  if (v['mode'],v['depth'],v['xi'],v['pointer'],v['size'])==('plus81',3,1.,'system_Z',3):print('SBS',v,flush=True)
 for v in seq_summary:
  if v['arm']==0:print('SEQ',v,flush=True)
 print('CV',cv['barrier'],cv['game_groups'],flush=True)
if __name__=='__main__':main()
