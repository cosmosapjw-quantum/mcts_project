from wave118 import *
from scipy.integrate import quad_vec
from math import factorial
def merge(pb,mm,vv,g):
    n=g.max()+1;pn=np.bincount(g,pb,minlength=n);m=np.zeros((n,5));v=np.zeros_like(m)
    for b in range(n):
        idx=g==b;p=pb[idx]/pn[b];a=mm[idx];vs=vv[idx]
        for k in range(5):
            e,c=moments(p,a-a[:,:1],k)
            m[b,k]=a[:,0].sum()+e.sum()
            v[b,k]=c.sum()+np.sum(binom(p,k)*vs[:,:k+1])
    return pn,m,v
def integral(p,u):
    # Laplace transform of 1/S; product coefficient for multinomial count.
    # Rescale all positive weights by expected total to give dimensionless integration variable.
    e,_=moments(p,u-u[:,:1],4);scale=(u[:,0]+e).sum();u=u/scale
    co=np.stack([p**k/factorial(k) for k in range(5)],1);n=len(p)
    def f(t):
        a=co*np.exp(-t*u)
        pre=np.zeros((n+1,5));suf=np.zeros_like(pre);pre[0,0]=suf[n,0]=1.
        for j in range(n):pre[j+1]=np.convolve(pre[j],a[j])[:5]
        for j in range(n-1,-1,-1):suf[j]=np.convolve(suf[j+1],a[j])[:5]
        # coefficient of product with one factor replaced by u*a
        c=np.stack([np.convolve(pre[j],suf[j+1])[:5] for j in range(n)])
        return 24*np.sum(c[:,::-1]*a*u,axis=1)
    val,err=quad_vec(f,0,np.inf,epsabs=2e-11,epsrel=2e-11)
    return val,float(err)
def cumulant(p,u,g,eps=.01):
    # Weighted law over (action, local occupancy); probability mass within block = Binomial/|B|.
    z=np.log(u);r=[];exact=0;counts=binom(p,4)
    for i in range(g.max()+1):
        idx=g==i;v=z[idx].ravel();m=counts[idx].ravel()/idx.sum();ok=m>0;v=v[ok];m=m[ok]
        assert abs(m.sum()-1)<1e-12
        mu=m@v;d=v-mu;rng=v.max()-v.min()
        bounds=[rng*rng/8,rng**3/24,rng**4/96]
        approx=[mu,mu+m@(d*d)/2,mu+m@(d*d)/2+m@(d*d*d)/6]
        k=next((i for i,x in enumerate(bounds) if x<=2*math.atanh(eps)),3)
        if k==3:val=math.log(m@np.exp(v));exact+=1
        else:val=approx[k]
        r.append(math.log(idx.sum())+val)
    return soft(np.array(r)),exact/len(r)
def main():
    arr=np.load(S/'TABLES118.npz');rows=list(csv.DictReader((S/'ROWS118.csv').open()));idx={(r['id'],int(r['b'])):r for r in rows}
    ss=json.loads((Q/'WAVE113.json').read_text())['states'];errs={};out=[];cases=0;quad=[]
    def ck(k,v,tol=1e-10):errs[k]=max(errs.get(k,0.),float(abs(v)));assert abs(v)<tol,(k,v)
    for st in ss:
        a,p,u,ui,zt,actual,_=extract(st);sid=f"g{st['family']}_c{st['core']:02d}_t{st['clock']}"
        prev=None
        e,c=moments(p,u-u[:,:1],4);e+=u[:,0];r,q,raw,cv2=forecast(e,c)
        for b in (1,2,4,8,16):
            cells,g,G=groupmap(a,b)
            p0=arr[sid+f'_b{b}_block_p'];m=arr[sid+f'_b{b}_table_mean'];v=arr[sid+f'_b{b}_table_var']
            if prev is not None:
                oc,op,om,ov=prev;lookup={tuple(x):i for i,x in enumerate(cells)}
                gg=np.array([lookup[tuple(x//2)] for x in oc])
                pp,mm,vv=merge(op,om,ov,gg)
                ck('table_tower_p',np.max(abs(pp-p0)));ck('table_tower_mean',np.max(abs(mm-m)));ck('table_tower_var',np.max(abs(vv-v)));cases+=1
            prev=(cells,p0,m,v)
            h,fraction=cumulant(p,u,g);a0=arr[sid+f'_b{b}_mean'];annealed=G@r
            e0=tv(h,annealed);e1=tv(h,a0);bound=min(1.,.01+math.sqrt(cv2)/2)
            ck('cumulant_excess',max(0,e0-.01));ck('combined_bound_excess',max(0,e1-bound))
            out.append(dict(id=sid,b=b,annealed_approx_tv=e0,predictive_tv=e1,bound=bound,fallback_fraction=fraction))
        if st['core'] in (0,8):
            val,err=integral(p,u);G=groupmap(a,1)[2];ref=arr[sid+'_b1_mean'];qerr=tv(G@val,ref);ck('laplace_quadrature_tv',qerr,5e-10);ck('laplace_norm',val.sum()-1,5e-10)
            quad.append(dict(id=sid,quadrature_est_error=err,tv=qerr))
            print('QUAD',sid,qerr,err,flush=True)
    with (S/'CUMULANT118.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
    dump('INDEPENDENT118.json',dict(status='PASS_BOUNDED',table_tower_cases=cases,quadrature_cases=len(quad),quadrature=quad,weighted_cumulant_rows=len(out),max_weighted_cumulant_tv=max(r['annealed_approx_tv'] for r in out),max_combined_predictive_tv=max(r['predictive_tv'] for r in out),checks=errs,scope='Same-agent independent Laplace coefficient quadrature, nested table merge, weighted cumulant bridge. Quadrature estimated numerical error; exact finite enumeration reference.'))
    print('INDEPENDENT',cases,len(quad),errs,flush=True)
if __name__=='__main__':main()
