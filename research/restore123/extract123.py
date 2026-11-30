from common123 import *
import gzip,collections,platform,sys
start=time.monotonic()
for k,h in R['source_hashes'].items():assert sha(B/k)==h
with (O/'NATIVE_WAVES122.csv').open() as f:
    ref={(r['id'],int(r['t'])):r for r in csv.DictReader(f) if int(r['t']) in R['clocks']}
assert len(ref)==480
train=[];targets=[];prefixes=[];arrays={};err=collections.defaultdict(float);count=collections.Counter()
def ck(k,a,b,tol=1e-10):
    e=float(np.max(np.abs(np.asarray(a,dtype=float)-np.asarray(b,dtype=float))));err[k]=max(err[k],e);assert e<=tol,(k,e)
for idx,rc in enumerate(R['raw_receipts']):
    f=B/rc['path'];assert sha(f)==rc['sha256'] and f.stat().st_size==rc['bytes']
    with gzip.open(f,'rt') as z:header,row,end=map(json.loads,z)
    tr=row['trace'];sp=tr['spec'];rep=tr['replicas'][0]
    es=sorted(rep['events'],key=lambda e:e['root_selection']['clock'])
    assert sp['budget']==rc['budget']==len(es) and end['backups']==len(es) and end['status']=='root_complete'
    assert sp['root_law']['kind']=='iid' and sp['root_law']['proposal']=='p' and sp['root_law']['logit_h']==0
    assert sp['evaluator']=='rapfi_nnue_lookahead_v1'
    legal=np.flatnonzero(np.array(tr['root']['board'])==0);n=len(legal);inv={a:i for i,a in enumerate(legal)}
    pr=np.zeros(n)
    for edge in rep['cuts'][0]['edges']:pr[inv[edge['action']]]=edge['prior']
    assert np.all(pr>0) and abs(pr.sum()-1)<2e-6
    priorbin=pbin(pr);N=np.zeros(n,np.int32);W=np.zeros(n);c=sp['c_puct'];beta=sp['root_law']['beta_p'][0];bi=rc['beta_index']
    assert [e['root_selection']['law']['t'] for e in es]==list(range(len(es)))
    phases=collections.OrderedDict()
    for t,e in enumerate(es):phases.setdefault(e['phase'],[]).append(t)
    assert [len(x) for x in phases.values()]==[1,1,2]+[4]*((len(es)-4)//4)
    active={}
    for ix in phases.values():
        t=ix[0];w=len(ix);assert N.sum()==t
        Q=W.astype(np.float32)/np.maximum(N,1).astype(np.float32)
        gb=int(bins(W.sum()/max(t,1)));sc=sector(N);qb=bins(Q);s=score(N,W,pr,c,t);p=soft(s,beta)
        ac=[inv[e['actions'][0]] for e in (es[j] for j in ix)]
        marks=[float(es[j]['root_value']) for j in ix]
        assert all(-1<=z<=1 for z in marks)
        keys=[int(code_key(bi,sc[a],qb[a],priorbin[a],gb)) for a in ac]
        if rc['core'] in R['fit_cores']:
            train.extend([(k,z,idx,t) for k,z in zip(keys,marks)])
        if t in R['clocks']:
            assert w==4 and t+16<=len(es)
            law=es[t]['root_selection']['law'];aa=[inv[a] for a in law['actions']]
            ck('native_fp32_score',s[aa],law['scores'],1e-5);ck('native_p',p[aa],law['p'])
            for j in ix:
                l=es[j]['root_selection']['law'];assert l['actions']==law['actions'];ck('frozen_p',l['p'],law['p'])
            key=f'x{idx:03d}_t{t}';U=N==0
            arrays[key+'_N']=N.copy();arrays[key+'_W']=W.copy();arrays[key+'_pr']=pr.copy()
            arrays[key+'_p']=p.copy();arrays[key+'_legal']=legal
            r=ref[rc['id'],t];assert int(r['K_before'])==int((~U).sum())
            prefixes.append(dict(key=key,idx=idx,id=rc['id'],L=rc['L'],core=rc['core'],rep=rc['rep'],beta_index=bi,beta=beta,n=n,budget=len(es),t=t,c=c,initial_K=int((~U).sum()),mean_ref=float(r['D_mean']),var_ref=float(r['D_variance'])))
            active[t]=dict(key=key,idx=idx,core=rc['core'],beta_index=bi,L=rc['L'],t=t,initial_K=int((~U).sum()),waves=[])
        # Only outcome extraction. Forecast program will never load this target file.
        for t0,a in list(active.items()):
            if t0<=t<t0+16:
                D=len({j for j in ac if N[j]==0})
                a['waves'].append(dict(t=t,new_distinct=D,marks=marks,keys=keys,prewave_novelty=[bool(N[j]==0) for j in ac]))
        for a,z in zip(ac,marks):N[a]+=1;W[a]+=z
        for t0,a in list(active.items()):
            if t+w==t0+16:
                assert len(a['waves'])==4
                a['D']=[sum(x['new_distinct'] for x in a['waves'][:h]) for h in R['horizons']]
                assert a['D'][-1]==int((N>0).sum())-a['initial_K']
                targets.append(a);del active[t0]
        count['waves']+=1
    assert not active and sha(f)==rc['sha256']
    count['histories']+=1;count['events']+=len(es)
    if (idx+1)%48==0:print('EXTRACT',idx+1,flush=True)
assert count==dict(histories=240,events=66240,waves=17040)
assert len(train)==33120 and len(prefixes)==len(targets)==480
assert {p['key'] for p in prefixes}=={a['key'] for a in targets}
np.savez_compressed(S/'PREFIX_STATES123.npz',**arrays)
np.savez_compressed(S/'DEVELOPMENT_MARKS123.npz',key=np.array([x[0] for x in train],np.int32),mark=np.array([x[1] for x in train],float),idx=np.array([x[2] for x in train],np.int32),t=np.array([x[3] for x in train],np.int32))
dump(S/'PREFIXES123.json',prefixes);dump(S/'TARGETS123.json',targets)
dump(S/'EXTRACT123.json',dict(status='PASS_SCOPED',counts=dict(count),training_marks=len(train),prefixes=len(prefixes),checks=dict(err),raw_receipts_verified=240,files={f:sha(S/f) for f in ['PREFIX_STATES123.npz','DEVELOPMENT_MARKS123.npz','PREFIXES123.json','TARGETS123.json']},seconds=time.monotonic()-start,python=sys.version,numpy=np.__version__))
print('EXTRACT COMPLETE',dict(count),dict(err),time.monotonic()-start,flush=True)
