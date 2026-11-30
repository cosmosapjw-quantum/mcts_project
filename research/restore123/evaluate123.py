from common123 import *
from scipy.stats import t as student
import collections
def smoothed(p,cap):
    q=np.asarray(p,float).copy()
    assert np.min(q)>=0 and np.max(q[cap+1:],initial=0)<1e-12
    q[:cap+1]=(1-R['smoothing'])*q[:cap+1]+R['smoothing']/(cap+1)
    assert abs(q.sum()-1)<1e-10
    return q
def blockagg(rr,field):
    vals=[np.mean([r[field] for r in rr if r['core']==c]) for c in sorted(set(r['core'] for r in rr))]
    se=float(np.std(vals,ddof=1)/np.sqrt(len(vals))) if len(vals)>1 else 0.
    return float(np.mean(vals)),se,[float(x) for x in vals]
def aggregate(rr):
    cores=sorted(set(r['core'] for r in rr))
    assert len(cores)==4 and len({sum(r['core']==c for r in rr) for c in cores})==1
    fields=['bias','base_bias','mae','base_mae','logloss','base_logloss','delta_logloss','rps','base_rps','smoothing_shift','base_smoothing_shift','zero_raw_hit','base_zero_raw_hit']
    out={}
    for k in fields:
        m,se,blocks=blockagg(rr,k);out[k]=dict(mean=m,se=se,blocks=blocks)
    # Each context has two independent batches. Half-difference is an estimate of
    # the numerical noise of their averaged forecast; quadrature across contexts.
    # For nonlinear log score this is diagnostic, not a rigorous tail bound.
    mc_bias=float(np.sqrt(sum(r['half_bias']**2 for r in rr))/len(rr))
    mc_loss=float(np.sqrt(sum(r['half_loss']**2 for r in rr))/len(rr))
    b=out['bias'];d=out['delta_logloss'];tcrit=float(student.ppf(.975,len(cores)-1))
    finite=abs(b['mean'])+2*mc_bias<=.05 and d['mean']<0
    robust=abs(b['mean'])+tcrit*b['se']+2*mc_bias<=.05 and d['mean']+tcrit*d['se']+2*mc_loss<0
    return dict(contexts=len(rr),cores=cores,metrics=out,mc_bias_se=mc_bias,mc_logloss_se=mc_loss,tcrit=tcrit,finite_gate=bool(finite),robust_gate=bool(robust),bias_upper_abs=abs(b['mean'])+tcrit*b['se']+2*mc_bias,logloss_upper=d['mean']+tcrit*d['se']+2*mc_loss)
def main():
    start=time.monotonic();f=read(S/'FORECAST_RECEIPT123.json');ex=read(S/'EXTRACT123.json');fit=read(S/'FIT123.json')
    assert sha(S/'FORECAST123.npz')==f['output_sha'] and all(sha(S/k)==v for k,v in f['inputs'].items())
    assert sha(S/'TARGETS123.json')==ex['files']['TARGETS123.json']
    assert fit['kernel_sha']==sha(S/'MARK_KERNEL123.npz') and fit['histories']==120 and fit['fit_core']==R['fit_cores']
    x=read(S/'PREFIXES123.json');targets={r['key']:r for r in read(S/'TARGETS123.json')};data=np.load(S/'FORECAST123.npz');ker=np.load(S/'MARK_KERNEL123.npz')
    assert len(x)==len(targets)==480 and list(data['key'])==[r['key'] for r in x]
    assert data['baseline'].shape==data['candidate'].shape==(480,3,17)
    rows=[];mark_rows=[];maxmass=0.
    for i,a in enumerate(x):
        target=targets[a['key']];assert all(a[k]==target[k] for k in ['core','beta_index','L','t','initial_K'])
        split='validation' if a['core'] in R['validation_cores'] else 'development'
        for j,h in enumerate(R['horizons']):
            y=target['D'][j];cap=min(4*h,a['n']-a['initial_K']);assert a['initial_K']>0 and 0<=y<=cap
            p0=data['baseline'][i,j];p1=data['candidate'][i,j]
            s0=smoothed(p0,cap);s1=smoothed(p1,cap);k=np.arange(17);Y=(k>=y).astype(float)
            maxmass=max(maxmass,abs(p0.sum()-1),abs(p1.sum()-1))
            mu0,va0=stats(p0);mu1,va1=stats(p1)
            assert abs(mu1-mu0)<1e-12 if h==1 or a['beta_index']==0 else True
            d0=-math.log(s0[y]);d1=-math.log(s1[y])
            if a['beta_index']>0 and h>1:
                b=data['hist'][i,:,j]/R['particles_per_batch'];assert np.array_equal(p1,b.mean(0))
                hm=float((b[0]-b[1])@k/2/(4*h));hl=float((-math.log(smoothed(b[0],cap)[y])+math.log(smoothed(b[1],cap)[y]))/2)
            else:hm=hl=0.;assert np.array_equal(p0,p1)
            rows.append(dict(key=a['key'],split=split,core=a['core'],rep=a['rep'],L=a['L'],n=a['n'],beta_index=a['beta_index'],beta=a['beta'],clock=a['t'],horizon=h,draws=4*h,observed=y,base_mean=mu0,candidate_mean=mu1,base_var=va0,candidate_var=va1,bias=(mu1-y)/(4*h),base_bias=(mu0-y)/(4*h),mae=abs(mu1-y)/(4*h),base_mae=abs(mu0-y)/(4*h),logloss=d1,base_logloss=d0,delta_logloss=d1-d0,rps=float(np.sum((np.cumsum(p1)-Y)**2)),base_rps=float(np.sum((np.cumsum(p0)-Y)**2)),half_bias=hm,half_loss=hl,raw_candidate_prob=float(p1[y]),raw_base_prob=float(p0[y]),zero_raw_hit=int(p1[y]==0),base_zero_raw_hit=int(p0[y]==0),smoothing_shift=(d1+math.log(p1[y])) if p1[y]>0 else 0.,base_smoothing_shift=(d0+math.log(p0[y])) if p0[y]>0 else 0.,initial_K=a['initial_K']))
        if split=='validation':
            # Post-forecast teacher-forced diagnosis only. True states in target file
            # are never read by forecast123.py.
            for w in target['waves']:
                for mark,code,new in zip(w['marks'],w['keys'],w['prewave_novelty']):
                    code=int(code);mu=float(ker['mean'][code]);sd=float(ker['sd'][code]);ng=float(ker['negative'][code])
                    mark_rows.append(dict(key=a['key'],core=a['core'],L=a['L'],beta_index=a['beta_index'],clock=a['t'],wave=(w['t']-a['t'])//4+1,novelty=int(new),code=code,pool_level=int(ker['level'][code]),observed=mark,expected=mu,sd=sd,negative=int(mark<0),expected_negative=ng,residual=mu-mark,squared_error=(mu-mark)**2))
    assert len(rows)==1440 and len(mark_rows)==3840
    validation=[r for r in rows if r['split']=='validation'];assert len(validation)==720
    groups=[];sizes=[]
    for bi in range(3):
        for h in R['horizons']:
            rr=[r for r in validation if r['beta_index']==bi and r['horizon']==h]
            d=aggregate(rr);d.update(beta_index=bi,horizon=h,interpretation='EXACT_CONTROL' if bi==0 or h==1 else ('ROBUST_SCOPED' if d['robust_gate'] else 'FINITE_COHORT_ONLY' if d['finite_gate'] else 'FAIL_FINITE_GATE'))
            groups.append(d)
            for L in [13,15,17,19,21]:
                rr0=[r for r in rr if r['L']==L];z=aggregate(rr0);z.update(beta_index=bi,horizon=h,L=L);sizes.append(z)
    mg=[]
    for bi in range(3):
        for nov in (0,1):
            rr=[r for r in mark_rows if r['beta_index']==bi and r['novelty']==nov]
            if not rr:continue
            ms={k:dict(mean=blockagg(rr,k)[0],se=blockagg(rr,k)[1]) for k in ['observed','expected','residual','negative','expected_negative','squared_error','sd']}
            mg.append(dict(beta_index=bi,novelty=nov,events=len(rr),metrics=ms,scope='teacher-forced conditional diagnostic; equal core means, event counts not independent'))
    csvout(S/'VALIDATION_ROWS123.csv',rows);csvout(S/'MARK_DIAGNOSTICS123.csv',mark_rows)
    out=dict(status='COMPLETE_FINITE_PREDICTIVE_DISCRIMINATOR',counts=dict(prefixes=480,validation_prefixes=240,validation_comparisons=720,teacher_forced_marks=len(mark_rows),fit_marks=33120,particle_paths=f['particle_paths'],draws=f['simulated_draws'],histories=240,events=66240,waves=17040),groups=groups,size_groups=sizes,mark_groups=mg,max_pmf_normalization=float(maxmass),raw_zero_hits=int(sum(r['zero_raw_hit'] for r in validation)),base_zero_hits=int(sum(r['base_zero_raw_hit'] for r in validation)),smoothing_shift_max_abs=max(abs(r['smoothing_shift']) for r in validation),base_smoothing_shift_max_abs=max(abs(r['base_smoothing_shift']) for r in validation),max_half_logloss= max(abs(r['half_loss']) for r in validation),finite_passes=sum(g['finite_gate'] for g in groups if g['beta_index'] and g['horizon']>1),robust_passes=sum(g['robust_gate'] for g in groups if g['beta_index'] and g['horizon']>1),inputs={'FORECAST123.npz':sha(S/'FORECAST123.npz'),'TARGETS123.json':sha(S/'TARGETS123.json'),'MARK_KERNEL123.npz':sha(S/'MARK_KERNEL123.npz'),'REGISTRATION.json':sha(S/'REGISTRATION.json')},outputs={k:sha(S/k) for k in ['VALIDATION_ROWS123.csv','MARK_DIAGNOSTICS123.csv']},seconds=time.monotonic()-start,scope='Retrospective heldout from fitting only. Four geometry blocks; nominal pointwise intervals and MC half-difference diagnostics; no prospective population claim.')
    dump(S/'EVALUATION123.json',out)
    for g in groups:
        print('BETA',g['beta_index'],'H',g['horizon'],'bias',g['metrics']['bias']['mean'],'base_bias',g['metrics']['base_bias']['mean'],'delta_loss',g['metrics']['delta_logloss']['mean'],'blockSE',g['metrics']['delta_logloss']['se'],'MC',g['mc_logloss_se'],'MAE',g['metrics']['mae']['mean'],g['interpretation'])
    print('MARK_GROUPS',json.dumps(mg));print('EVALUATED',out['finite_passes'],out['robust_passes'],out['raw_zero_hits'],out['base_zero_hits'],out['seconds'])
if __name__=='__main__':main()
