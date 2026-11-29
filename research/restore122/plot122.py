from control122 import S,sha,dump,ctmc
import json,csv,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from scipy.stats import t as student
from PIL import Image
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":170,"pdf.fonttype":42})
C=json.loads((S/"CONTROL122.json").read_text())
N=json.loads((S/"NATIVE122.json").read_text())
B=json.loads((S/"BONUS122.json").read_text())
rows=list(csv.DictReader((S/"CONTROL_CASES122.csv").open()))
for r in rows:
    for k in ("n","B","width"):r[k]=int(r[k])
    for k in ("rho","alpha","theta","mean","variance","p_one","scaled_mean","log_r"):r[k]=float(r[k])
    if r["critical_tv"]:r["critical_tv"]=float(r["critical_tv"])
pmfs=np.load(S/"CONTROL_DISTRIBUTIONS122.npz")
out=S/"plots";out.mkdir(exist_ok=True)
figs=[];cols=["#126c9b","#d87914","#238b57","#974f9d","#56606c"]
def save(fig,name,items,scope):
    fig.savefig(out/(name+".png"),bbox_inches="tight")
    fig.savefig(out/(name+".pdf"),bbox_inches="tight")
    plt.close(fig)
    im=Image.open(out/(name+".png"));im.verify()
    figs.append(dict(figure=name,items=items,scope=scope,png_sha=sha(out/(name+".png")),pdf_sha=sha(out/(name+".pdf"))))
def grid(ax):
    ax.grid(alpha=.2)
def choose(kind,**kw):
    return sorted([r for r in rows if r["kind"]==kind and all(r[k]==v for k,v in kw.items())],key=lambda r:r["n"])
fig,ax=plt.subplots(2,2,figsize=(11.5,8),layout="constrained")
for c,a in zip(cols,[.5,1.,1.5,2.,2.5]):
    r=choose("scaling",rho=1.,alpha=a,width=1)
    ax[0,0].loglog([x["n"] for x in r],[x["mean"] for x in r],"-o",color=c,label=fr"$\alpha={a:g}$")
    g=[x for x in C["simulation"] if x["alpha"]==a]
    ax[0,0].errorbar([x["n"] for x in g],[x["mean"] for x in g],yerr=[2*x["se"] for x in g],fmt="s",color=c,ms=4)
    if a<2:
        ax[0,1].plot([x["n"] for x in r],[x["scaled_mean"] for x in r],"-o",color=c,label=fr"$\alpha={a:g}$ exact")
        ax[0,1].errorbar([x["n"] for x in g],[x["scaled_mean"] for x in g],yerr=[2*x["scaled_se"] for x in g],fmt="s",color=c,ms=4)
ax[0,0].set(xlabel="legal action count n",ylabel=r"$E[K_B]$",title="A  Exact finite law + geometric sampling")
ax[0,0].legend(ncol=2)
ax[0,1].axhline(math.sqrt(2),color="black",ls=":",label=r"limit $\sqrt{2}$")
ax[0,1].set(xscale="log",xlabel="n",ylabel=r"$E[K_B]/n^{1-\alpha/2}$",title="B  Slow finite-size corrections retained")
ax[0,1].legend(fontsize=9)
for ax0,a,lim in [(ax[1,0],2.,math.exp(-1)),(ax[1,1],2.5,1.)]:
    r=choose("scaling",rho=1.,alpha=a,width=1)
    ax0.semilogx([x["n"] for x in r],[x["p_one"] for x in r],"-o",label="exact")
    g=[x for x in C["simulation"] if x["alpha"]==a]
    pp=np.array([x["p_one"] for x in g])
    ax0.errorbar([x["n"] for x in g],pp,yerr=2*np.sqrt(pp*(1-pp)/8192),fmt="s",label="8192 samples / point")
    ax0.axhline(lim,color="black",ls=":",label="limit")
    ax0.set(xlabel="n",ylabel=r"$P(K_B=1)$",title=fr"$\alpha={a:g}$; positive mark q=1, B=n")
    ax0.legend(fontsize=9)
for a in ax.flat:grid(a)
fig.suptitle("RESTORE122 | Adaptive discovery control (declared model, not spatial criticality)",fontsize=14)
save(fig,"adaptive_discovery_scaling",["L07","L28","Q14"],"Exact finite model and independently sampled holding times; finite-size corrections, no fitted spatial exponents.")
fig,ax=plt.subplots(1,3,figsize=(14,4.5),layout="constrained")
theta=np.linspace(-2,2,200)
ax[0].plot(theta,np.exp(-np.exp(-theta)),color="black",label="limit")
for c,n in zip(cols,[32,128,512,2048]):
    r=sorted([r for r in rows if r["kind"]=="critical" and r["rho"]==1 and r["n"]==n and r["width"]==4],key=lambda r:r["theta"])
    ax[0].plot([x["theta"] for x in r],[x["p_one"] for x in r],"o--",color=c,ms=4,label=f"n={n}")
for c,th in zip(cols,[-2.,0.,2.]):
    for w,ls in [(1,"-"),(4,"--")]:
        r=choose("critical",rho=1.,theta=th,width=w)
        ax[1].loglog([x["n"] for x in r],[x["critical_tv"] for x in r],ls+"o",color=c,ms=4,label=fr"$\theta={th:g},w={w}$")
q,_=ctmc(1.,0.)
ax[2].plot(np.arange(1,8),q[:7],"k-o",label="continuous-time limit")
for c,n in zip(cols,[32,2048]):
    r=choose("critical",rho=1.,theta=0.,width=4)
    r=next(x for x in r if x["n"]==n)
    ax[2].plot(np.arange(1,8),pmfs[r["key"]][1:8],"s--",color=c,label=f"n={n}, w=4")
ax[0].set(xlabel=r"$\theta=\beta q-2\log n$",ylabel=r"$P(K_B=1)$",title="A  Prespecified critical window, B=n")
ax[1].set(xlabel="n",ylabel="total variation to limit",title="B  Full distribution convergence")
ax[2].set(xlabel="discovered action count k",ylabel=r"$P(K_B=k)$",title="C  Finite random limit at theta=0")
for a in ax:grid(a);a.legend(fontsize=8)
fig.suptitle("Budget-dependent discovery collapse | singleton startup; no exponent fitting",fontsize=14)
save(fig,"discovery_critical_window",["L07","L17","Q15"],"Defined critical window of adaptive discovery count; 3D source means visualization, not an assumed physical dimension.")
fig,ax=plt.subplots(2,2,figsize=(11,7.7),layout="constrained")
for a,aa in [(1,ax[0,0]),(2,ax[0,1])]:
    r=choose("scaling",rho=1.,alpha=float(a),width=4)
    r=[x for x in r if x["n"] in [128,512]]
    aa.plot([x["n"] for x in r],[x["mean"] for x in r],"k:o",label="c=0 exact, w=4")
    for c,prior in zip(cols,["uniform","cosine"]):
        ln=[x for x in B["lanes"] if x["alpha"]==a and x["prior"]==prior]
        aa.errorbar([x["n"] for x in ln],[x["actual_K"]["mean"] for x in ln],yerr=[2*x["actual_K"]["se"] for x in ln],fmt="-s",color=c,label=f"c=1.4 {prior}")
    aa.set(xlabel="n",ylabel=r"$E[K_B]$",title=fr"$\alpha={a}$: bonus corrections are finite")
for c,prior in zip(cols,["uniform","cosine"]):
    ln=[x for x in B["lanes"] if x["alpha"]==2 and x["prior"]==prior]
    ax[1,0].errorbar([x["n"] for x in ln],[x["P_K1"] for x in ln],yerr=[2*x["P_K1_se"] for x in ln],fmt="-s",color=c,label=f"bonus {prior}")
    for a,ls in [(1,"-"),(2,"--")]:
        ln=[x for x in B["lanes"] if x["alpha"]==a and x["prior"]==prior]
        ax[1,1].plot([x["n"] for x in ln],[x["delta"] for x in ln],ls+"o",color=c,label=fr"{prior}, $\alpha={a}$")
r=choose("scaling",rho=1.,alpha=2.,width=4);r=[x for x in r if x["n"] in [128,512]]
ax[1,0].plot([x["n"] for x in r],[x["p_one"] for x in r],"k:o",label="c=0 exact")
ax[1,0].axhline(math.exp(-1),color="gray",ls=":",label="limit")
ax[1,0].set(xlabel="n",ylabel=r"$P(K_B=1)$",title="C  Pointwise sampling error bars: 2 SE")
ax[1,1].set(xlabel="n",ylabel=r"$\delta_n=\beta c C\sqrt{B}/n$",title="D  Small-bonus limit not yet reached")
for a in ax.flat:grid(a);a.legend(fontsize=9)
fig.suptitle("Diffuse-prior bonus control | 8192 paths; 2,621,440 draws checked, zero violations",fontsize=13)
save(fig,"diffuse_bonus_control",["L07","Q14","Q31"],"Actual software categorical simulation; exact law comparison and per-draw discovery coupling. Not native engine performance.")
fig,ax=plt.subplots(2,3,figsize=(14,8),layout="constrained")
names=["beta=0","beta=10/3","beta=log n"]
for bi,col in enumerate(cols[:3]):
    gs=sorted([g for g in N["groups"] if g["beta_index"]==bi],key=lambda g:g["L"])
    ns=[g["n"][0] for g in gs]
    def vals(k):return [g["metrics"][k]["mean"] for g in gs]
    def ses(k):return [g["metrics"][k]["geometry_block_se"] for g in gs]
    ax[0,0].errorbar(ns,vals("final_K"),yerr=ses("final_K"),fmt="-o",color=col,label=names[bi])
    cr=[r for r in rows if r["kind"]=="native_sized_q1" and ((bi==0 and r["log_r"]==0) or (bi==1 and abs(r["log_r"]-10/3)<1e-10) or (bi==2 and abs(r["log_r"]-math.log(r["n"]))<1e-10))]
    cr=sorted(cr,key=lambda r:r["n"])
    ax[0,0].plot([x["n"] for x in cr],[x["mean"] for x in cr],":",color=col)
    ax[1,1].errorbar(ns,vals("martingale"),yerr=np.array(ses("martingale"))*student.ppf(.975,7),fmt="-o",color=col,label=names[bi])
    ax[1,2].errorbar(ns,vals("Jensen_gap_sum"),yerr=ses("Jensen_gap_sum"),fmt="-o",color=col,label=names[bi])
    if bi>0:
        ax[0,1].errorbar(ns,vals("time_mean_q_eff"),yerr=ses("time_mean_q_eff"),fmt="-o",color=col,label=names[bi])
        ax[1,0].errorbar(ns,vals("marks_negative_fraction"),yerr=ses("marks_negative_fraction"),fmt="-o",color=col,label=names[bi])
gs=sorted([g for g in N["groups"] if g["beta_index"]==2],key=lambda g:g["L"])
ax[0,2].errorbar([g["n"][0] for g in gs],[g["metrics"]["n_prior_max"]["mean"] for g in gs],
 yerr=[g["metrics"]["n_prior_max"]["geometry_block_se"] for g in gs],fmt="-o",color=cols[2])
ax[0,2].axhline(1.5,color="black",ls=":",label="diffuse control C=1.5")
ax[0,1].axhline(1,color="black",ls=":",label="constant q=1 control")
ax[1,1].axhline(0,color="black",lw=.8)
titles=["A  Actual K vs c=0, q=1 control (dotted)","B  State-dependent sector identity","C  Native prior concentration","D  Negative actual backup marks","E  Discovery martingale residual","F  Unseen-weight heterogeneity"]
ys=[r"$E[K_B]$ (1 geometry-block SE)",r"time-averaged $q_{\rm eff}$",r"$n\max_i\pi_i$","fraction",r"$K_B-\sum E[D|\mathcal{F}]$ (95% pointwise)","summed Jensen gap (1 SE)"]
for a,title,y in zip(ax.flat,titles,ys):
    a.set(xlabel="legal action count n",ylabel=y,title=title);grid(a)
    if a is not ax[0,2]:a.legend(fontsize=8)
ax[0,2].legend(fontsize=8)
fig.suptitle("Actual native transfer test | 240 histories, 17,040 waves; 8 geometry blocks, 2 replicas",fontsize=14)
save(fig,"native_discovery_transfer",["L07","L17","L28","Q14","Q15","Q31"],"Finite native conditions fail automatic constant-positive-mark/diffuse-small-bonus transfer; no asymptotic native impossibility.")
sources={f:sha(S/f) for f in ["CONTROL122.json","CONTROL_CASES122.csv","CONTROL_DISTRIBUTIONS122.npz","NATIVE122.json","BONUS122.json","plot122.py"]}
dump(S/"PLOT_MANIFEST122.json",dict(status="GENERATED_AND_STRUCTURALLY_CHECKED",figures=figs,sources=sources,count=4,
 uncertainty="Model sampling:2 SE. Native panels1 SE except martingale pointwise t7 95%; no simultaneous coverage claim.",
 visual_qa="pending parent image inspection"))
print(json.dumps({"plot_pairs":len(figs),"figures":[x["figure"] for x in figs]}))
