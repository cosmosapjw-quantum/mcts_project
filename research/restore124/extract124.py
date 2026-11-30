from pathlib import Path
import sys,collections,gzip
import numpy as np
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore123_20261130'
sys.path.insert(0,str(O))
import common123 as C
from acquire124 import R,sha,read,dump
def write(name,rows):C.csvout(S/name,rows)
def audit_eval(ev):
    sc=np.array(ev['nnue_scores'],float);z=np.exp((sc[:,1]-sc[:,1].max())/32.);p=(1-1e-6)*z/z.sum()+1e-6/len(z);pro=dict(zip(sc[:,0].astype(int),p))
    err=0.;ve=0.
    for a in ev['samples']:
        assert a['plies']==1
        err=max(err,abs(np.log(pro[a['actions'][0]])-a['log_path_prob']))
        if not a['terminal']:
            wdl=a['nnue_wdl'];v=np.float32(ev['side']*(wdl[0]-wdl[1])/sum(wdl))
            ve=max(ve,abs(float(v)-a['value']))
    assert err<1e-10 and ve<1e-7
    residual=abs(float(np.float32(sum(x['value'] for x in ev['samples'])/len(ev['samples'])))-ev['value'])
    assert residual==0
    return err,ve,residual
def main():
    f=read(S/'FIELD_RECEIPT124.json');ac=read(S/'ACQUISITION124.json')
    assert sha(S/'FIELD_RECEIPT124.json')==ac['field_receipt_sha']
    field=np.full((4,169,4),np.nan);policy={};hashes={};terminal={};field_rows=[];errs=collections.defaultdict(float);samples=0
    for rc in f['rows']:
        path=S/rc['path'];assert sha(path)==rc['sha256']
        with gzip.open(path,'rt') as a:
            for line in a:
                z=__import__('json').loads(line);j=z['job'];g,act,k=(j[t] for t in ['g','a','rep']);assert np.isnan(field[g,act,k])
                field[g,act,k]=z['mark'];key=(g,act)
                h=z['child']['state_hash'];assert hashes.get(key,h)==h;hashes[key]=h
                terminal[key]=z['child']['terminal']
                if not terminal[key]:
                    e=next(x for x in z['trace']['replicas'][0]['evaluations'] if x['id']==0);assert e['state_hash']==h and e['side']==-1 and z['mark']==-e['value'];assert policy.get(key,e['nnue_scores'])==e['nnue_scores'];policy[key]=e['nnue_scores']
                    for n,x in zip(['sample_logp','sample_value','aggregate_value'],audit_eval(e)):errs[n]=max(errs[n],x)
                    samples+=4
                else:assert z['trace'] is None
    assert np.isfinite(field).sum()==2544
    for g in range(4):
        for act in np.flatnonzero(np.isfinite(field[g,:,0])):
            x=field[g,act];field_rows.append(dict(g=g,action=act,mean=float(x.mean()),sd=float(x.std(ddof=1)),negative_fraction=float((x<0).mean()),terminal=terminal[(g,act)]))
    write('FIELD_ACTIONS124.csv',field_rows)
    np.savez_compressed(S/'FIELD124.npz',mark=field)
    ker=np.load(O/'MARK_KERNEL123.npz');prefix=[];arr={};targets=[];markrows=[];count=collections.Counter();firstmarks=[];rawseeds=set()
    for idx,rc in enumerate(ac['native_receipts']):
        p0=S/rc['path'];assert sha(p0)==rc['sha256']
        with gzip.open(p0,'rt') as f:z=__import__('json').load(f)
        j=z['job'];g=j['g'];tr=z['trace'];rep=tr['replicas'][0];es=sorted(rep['events'],key=lambda x:x['root_selection']['clock'])
        evs={e['id']:e for e in rep['evaluations']};legal=np.array(tr['root']['legal'],int);assert len(legal)==159
        ix={a:i for i,a in enumerate(legal)};pr=np.zeros(159)
        for e in rep['cuts'][0]['edges']:pr[ix[e['action']]]=e['prior']
        N=np.zeros(159,np.int32);W=np.zeros(159);c=float(tr['spec']['c_puct']);pb=C.pbin(pr);assert abs(pr.sum()-1)<2e-6
        phases=collections.OrderedDict()
        for i,e in enumerate(es):phases.setdefault(e['phase'],[]).append(e)
        assert [len(x) for x in phases.values()]==[1,1,2]+[4]*19
        assert len(es)==80 and j['seed'] not in rawseeds;rawseeds.add(j['seed'])
        active={};seen=set()
        for w,es0 in phases.items():
            t=int(N.sum());width=len(es0);score=C.score(N,W,pr,c,t);p=C.soft(score,j['beta'])
            Q=W.astype(np.float32)/np.maximum(N,1).astype(np.float32);gb=int(C.bins(W.sum()/max(t,1)));sc=C.sector(N);qb=C.bins(Q)
            for j0,e in enumerate(es0):
                l=e['root_selection']['law'];inds=[ix[a] for a in l['actions']]
                d=float(np.max(abs(score[inds]-l['scores'])));dv=float(np.max(abs(p[inds]-l['p'])));assert d<1e-6 and dv<1e-10
                errs['native_score']=max(errs['native_score'],d);errs['native_probability']=max(errs['native_probability'],dv)
                assert l['t']==t+j0 and l['actions'][l['picked']]==e['actions'][0]
            if t in R['clocks']:
                k=f'x{idx:02d}_t{t}';arr[k+'_N']=N.copy();arr[k+'_W']=W.copy();arr[k+'_pr']=pr.copy();arr[k+'_legal']=legal.copy();arr[k+'_p']=p.copy()
                x=dict(key=k,idx=idx,g=g,t=t,c=c,beta=j['beta'],beta_index=j['beta_index'],rep=j['rep'],n=159,initial_K=int((N>0).sum()))
                prefix.append(x);active[t]=dict(key=k,waves=[])
            D=set()
            for e in es0:
                a=e['actions'][0];i=ix[a];m=float(e['root_value']);first=a not in seen;unseen=N[i]==0
                assert first==unseen or (not first and unseen)
                if unseen:D.add(a)
                if first:
                    assert len(e['actions'])==1 and unseen
                    if terminal[(g,a)]:assert e['terminal'] and m==field[g,a,0]
                    else:
                        assert not e['terminal'];ev=evs[e['eval_id']]
                        assert ev['state_hash']==hashes[(g,a)] and ev['nnue_scores']==policy[(g,a)] and m==-ev['value']
                        for name,x in zip(['sample_logp','sample_value','aggregate_value'],audit_eval(ev)):errs[name]=max(errs[name],x)
                    count['first_ever']+=1
                if unseen:
                    count['wave_start_unseen']+=1
                    if not first:count['same_wave_repeated']+=1
                key=int(C.code_key(j['beta_index'],sc[i],qb[i],pb[i],gb))
                if first:
                    vals=field[g,a];mu=float(vals.mean());ng=float((vals<0).mean());em=float(ker['mean'][key]);en=float(ker['negative'][key])
                    # Post-outcome diagnostics. First-ever rows only, source-matched field; no fit.
                    markrows.append(dict(g=g,beta_index=j['beta_index'],rep=j['rep'],clock=t,action=a,terminal=int(e['terminal']),observed=m,field_mean=mu,empirical_mean=em,field_negative=ng,empirical_negative=en,negative=int(m<0),field_error=mu-m,empirical_error=em-m,field_mse=(mu-m)**2,empirical_mse=(em-m)**2,field_brier=(ng-(m<0))**2,empirical_brier=(en-(m<0))**2))
                seen.add(a)
            for st,x in list(active.items()):
                if st<=t<st+16:x['waves'].append(len(D))
            for e in es0:
                i=ix[e['actions'][0]];N[i]+=1;W[i]+=e['root_value']
            for st,x in list(active.items()):
                if t+width==st+16:
                    assert len(x['waves'])==4
                    x['D']=[sum(x['waves'][:h]) for h in R['horizons']]
                    targets.append(x);del active[st]
            count['waves']+=1
        assert not active and N.sum()==80
        for ed in rep['cuts'][-1]['edges']:
            i=ix[ed['action']];assert N[i]==ed['n'] and W[i]==ed['w']
        count['histories']+=1;count['events']+=80
    assert len(prefix)==len(targets)==32 and count['events']==1280
    dump(S/'PREFIXES124.json',prefix);np.savez_compressed(S/'PREFIX_STATES124.npz',**arr);dump(S/'TARGETS124.json',targets);write('FIRST_MARKS124.csv',markrows)
    out=dict(status='PASS_SCOPED',counts=dict(count),field_samples=samples,field_actions=len(field_rows),checks=dict(errs),files={k:sha(S/k) for k in ['FIELD124.npz','FIELD_ACTIONS124.csv','PREFIXES124.json','PREFIX_STATES124.npz','TARGETS124.json','FIRST_MARKS124.csv']})
    dump(S/'EXTRACT124.json',out);print('EXTRACT',out,flush=True)
if __name__=='__main__':main()
