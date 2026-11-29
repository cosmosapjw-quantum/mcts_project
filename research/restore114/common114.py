from base61 import *
from scipy.special import logsumexp,xlogy,expit
from scipy.stats import t as student
import time,sys,platform
BETA=10/3;KS=[1,4,16,64];EPS=[0.,.05,.2,1.];ALPHAS=[.25,1.]
def ck(e,k,a,b,tol=1e-9):
 d=float(np.max(abs(np.asarray(a)-np.asarray(b))));e[k]=max(e.get(k,0.),d);assert d<tol,(k,d)
def pin(stage,f,src):
 p=next(B.glob(f'mqft_restore{stage}_20*'));m=read(p/f'RUN_MANIFEST{stage}.json');k=str((p/f).relative_to(B));h=m['files'][f];assert sha(p/f)==h;src[k]=h;return p/f
def rehash(x):k,h=x;assert sha(B/k)==h,k;return k,h
def H(p):return -np.sum(xlogy(p,p),axis=-1)
def KL(p,q):return np.sum(xlogy(p,p)-xlogy(p,q),axis=-1)
def gib(e):return np.exp(-BETA*e-logsumexp(-BETA*e,axis=-1,keepdims=True))
def soft(z):return np.exp(z-logsumexp(z,axis=-1,keepdims=True))
def ci(a):
 a=np.asarray(a);m=a.mean(0);w=student.ppf(.975,len(a)-1)*a.std(0,ddof=1)/np.sqrt(len(a));return np.stack([m,m-w,m+w])
def info(j):
 a=j.sum(1);b=j.sum(0);return float(H(a)+H(b)-H(j.ravel()))
