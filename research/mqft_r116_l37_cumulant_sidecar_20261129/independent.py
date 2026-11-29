# Alternate direct scalar implementation, no exact exp on certified blocks.
import csv,gzip,json,math,hashlib,time
from pathlib import Path
import numpy as np
S=Path(__file__).resolve().parent
def scalar(z,g,eps):
    # independent algorithm: Python grouping; math.fsum, no numpy group reductions
    parts={}
    for a,k in zip(z,g):parts.setdefault(k,[]).append(float(a))
    keys=sorted(parts);logw=[];counts=[0]*4
    cap=2*math.atanh(eps)
    for k in keys:
        x=parts[k];n=len(x);mean=math.fsum(x)/n;r=max(x)-min(x)
        if r*r/8<=cap:
            val=mean;i=0
        elif r**3/24<=cap:
            val=mean+math.fsum((v-mean)**2 for v in x)/(2*n);i=1
        elif r**4/96<=cap:
            val=mean+math.fsum((v-mean)**2 for v in x)/(2*n)+math.fsum((v-mean)**3 for v in x)/(6*n);i=2
        else:
            m=max(x);val=m+math.log(math.fsum(math.exp(v-m) for v in x)/n);i=3
        logw.append(math.log(n)+val);counts[i]+=1
    m=max(logw);w=[math.exp(v-m) for v in logw];den=math.fsum(w)
    return {k:v/den for k,v in zip(keys,w)},counts
def main():
    rr=json.loads((S/'RAW_RECEIPTS.json').read_text())
    rows=list(csv.DictReader((S/'ROWS.csv').open()));index={(r['raw_id'],int(r['t']),int(r['b'])):r for r in rows}
    mx=0.;frac=0.;nt=0;sc=0
    for j in rr:
        if j['core'] not in (6,7):continue
        p=S.parent/j['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==j['sha256']
        with gzip.open(p,'rt') as f:hd,x,end=map(json.loads,f)
        es=sorted(x['trace']['replicas'][0]['events'],key=lambda e:e['root_selection']['clock'])
        for t in [0,4,len(es)-4]:
            law=es[t]['root_selection']['law'];L=j['L'];actions=law['actions'];z=[law['beta_p']*s+law['logit_h']*(a==law['source']) for a,s in zip(actions,law['scores'])]
            for b in (2,4,8,16):
                g=[(a//L//b,a%L//b) for a in actions];ref={}
                for k,v in zip(g,law['p']):ref.setdefault(k,[]).append(v)
                ref={k:math.fsum(v) for k,v in ref.items()}
                row=index[(j['id'],t,b)]
                for eps in (.01,.05):
                    res,counts=scalar(z,g,eps);tv=.5*math.fsum(abs(res[k]-ref[k]) for k in res)
                    mx=max(mx,abs(tv-float(row[f'hybrid_tv{int(eps*100)}'])));frac=max(frac,abs(counts[3]/len(res)-float(row[f'hybrid_exact{int(eps*100)}'])))
                    assert tv<=eps+1e-12 and mx<1e-10 and frac<1e-12
                    nt+=1
                    sc+=counts[3]
    result={'status':'PASS','comparison_cases':nt,'max_tv_disagreement':mx,'max_fallback_fraction_disagreement':frac,'exact_fallback_blocks':sc,'scope':'same-agent alternate scalar implementation with no exact logsumexp on certified blocks; not independent researcher review'}
    (S/'INDEPENDENT.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
