# RESTORE122 independent limit review

Reviewer: /root/limit_reviewer. Base execution commit: 29d2eea8976ff47b4d17efd6d184a44881ca5573. Scientific authority remains RESTORE69. Date: 2026-11-30 KST.

## Verdict and scope

**proved as written under the explicit hypotheses below.** This is a direct independent derivation of the declared discovery control, not a proof of native spatial criticality or a physical thermodynamic phase transition. The normalized statement is: for fixed q>0, rho>0, alpha>0, n actions, beta=alpha log(n)/q, all unvisited scores zero, all visited scores exactly q, and independent categorical draws, the number K_B of distinct actions at B=floor(rho n) has the three regimes stated below. Sequential updates are exact. Quiescent updates with bounded width, a singleton first wave, and a nonnegative exploration bonus with diffuse prior preserve the limits.

The phase score is frozen until its wave completes. A pending first visit is counted in K immediately but receives q only after that wave. This distinction is essential. All scores and beta are in reciprocal algorithmic score units; no physical energy, temperature, k_B or hbar is inferred.

Review provenance: fresh native delegated derivation, same model family; supplied mathematical claim but no production implementation was used in the exact control. R6 is complete. C9 production-code review is pending availability of the parent implementation and belongs to this same bounded review pass.

## Dependency map

Score update + categorical law -> exact discovery probability -> independent geometric waiting times -> moments -> LLN / critical holding-time limit / supercritical first-discovery bound.

Frozen-wave chronology -> conditional novelty probability -> common-uniform count sandwich -> mesoscopic limit. Critical limit additionally requires a rare-multiple-discovery argument; the O(width) sandwich alone is insufficient.

Diffuse-prior bonus bound -> conditional odds inequalities -> perturbed sequential count sandwich. This controls discovery counts; it does not imply small total variation between full path measures.

## 1. Exact sequential law and moments

Let r=exp(beta q)>=1. If k actions have been visited, their total weight is rk and the unvisited total is n-k. Thus

p_k=(n-k)/(n-k+rk),  k=0,...,n.

K_0=0 and K_1=1. The time T_k of the kth distinct action is

T_k=1+sum_{j=1}^{k-1} G_j,

where G_j are independent geometric variables on {1,2,...} with success probabilities p_j. Independence follows by constructing each holding interval from its own consecutive disjoint block of iid uniforms; the state has no other dependence affecting p_j.

Writing a_j=rj/(n-j), one gets

E T_k=k+sum a_j,
Var T_k=sum (a_j+a_j^2).

In particular

P(K_B=1)=[r/(r+n-1)]^(B-1), B>=1.

At n=1 the process is already absorbed at1; the large-n statements exclude this trivial case. At q=0, alpha=0 cannot be inserted into the positive-alpha asymptotics: the correct r=1 occupancy limit is K_(rho n)/n -> 1-exp(-rho).

## 2. Mesoscopic discovery, 0<alpha<2

Put a=1-alpha/2 in (0,1), r=n^alpha and k=floor(x n^a), x>0. Uniformly over j<k=o(n),

sum j/(n-j) = k(k-1)/(2n) [1+O(k/n)],
sum j^2/(n-j)^2 = k(k-1)(2k-1)/(6n^2) [1+O(k/n)].

Consequently E T_k/n -> x^2/2, while

Var(T_k)/n^2 = O(n^-1+n^(-1+alpha/2)) -> 0.

Chebyshev plus {K_B>=k}={T_k<=B}, evaluated at x just below/above sqrt(2rho), proves

K_floor(rho n)/n^(1-alpha/2) -> sqrt(2rho) in probability.

No Gaussian fluctuation limit, expectation convergence, or endpoint-occupancy entropy theorem is being claimed here. A fitted finite-size slope is not needed for this proof.

## 3. Critical window and supercritical behavior

Let r=n^2 exp(z), fixed real z. For each fixed j,

n p_j -> exp(-z)/j,

so G_j/n converges to an exponential holding time of rate exp(-z)/j. Joint convergence holds for any finite collection because the G_j are independent. The limiting pure birth chain starts from1 and has rates lambda_j=exp(-z)/j.

Tightness is not supplied merely by its mean hitting times. Instead p_j<=p_1 and n p_1 is bounded, so K_B-1 is stochastically dominated by Binomial(B-1,p_1), a tight family. Rates of the limit are at most exp(-z), hence no explosion. These observations close the finite-dimensional hitting-time inversion. In particular

P(K_floor(rho n)=1) -> exp[-rho exp(-z)].

For alpha>2, P(K_B>=2)<= (B-1)p_1 <= rho n^2/r ->0. Thus K_B ->1 in probability.

The budget exponent matters: the exact no-second-discovery probability has its crossover at r of order n B, not at the frozen one-step r of order n. This is an algorithmic finite-budget discovery mechanism.

## 4. Frozen waves: exact coupling and its limitations

For c=0, current distinct count K and phase-start count K0 obey K0<=K<=K0+w-1. Pending-new actions still have weight1, so conditional probability that the next draw is previously unseen is

p_wave=(n-K)/[n+(r-1)K0].

Let S denote a sequential process at the same draw count and drive novelty indicators by a common uniform. If K=S, then p_wave>=p_seq(S). If K=S+w-1, K0>=S, so p_wave<=p_seq(S). Increments are in {0,1}; induction therefore gives

K_seq <= K_wave <= K_seq+w-1

pathwise under this coupling for r>=1. This proves the mesoscopic law because n^(1-alpha/2)->infinity.

At alpha=2, an O(w) error would be material and cannot prove equality of finite limiting laws. A separate argument is necessary and available. Once K>=1, a bounded wave has discovery probability per draw O(1/n), uniformly over K in a fixed finite set. Probability of two or more new discoveries in one wave is O(n^-2); over O(n) draws it vanishes. The count is tight by the sandwich. After a discovery the phase-refresh delay is at most w-1 draws, negligible on the n clock. Holding-time hazards therefore converge to exp(-z)/K, yielding the same critical pure birth law. The same bound handles the supercritical regime.

**Singleton start is required for the limit to start at1.** If the initial wave has widthw before any q update, almost all w initial selections are distinct as n grows; the critical process then starts atw. For n=1000,w=4 the probability of four distinct initial actions is0.994010994. Native startup1,1,2,4,... meets the singleton requirement.

## 5. Uniform and general diffuse priors

Let pi_i>=0, sum pi_i=1, max pi_i<=C/n with C fixed, and

u_i(t)=c sqrt(t) pi_i/(1+N_i), c>=0 bounded.

For t<=B, 0<=beta u_i<=delta_n=beta c C sqrt(B)/n ->0. For a fixed wave, write a_i=exp(beta u_i) in [1,exp(delta_n)]. Visited-before-wave actions have weight r a_i; phase-start unvisited actions have weight a_i.

For **uniform** priors, unvisited bonuses are equal and visited bonuses no larger, yielding the sharper comparison r exp(-delta_n) through r. For **general diffuse** priors, the safe range is r exp(-delta_n) through r exp(delta_n).

The within-wave novelty probability is generally not exactly a frozen two-weight formula in the nonuniform-prior case. The correct comparison uses odds. At current K, phase-start K0, the nonnovel weight is at most exp(delta_n)[(K-K0)+r K0] <= exp(delta_n) rK, while novel weight is at least n-K. At equality with a lower sequential chain of r_plus=r exp(delta_n), its novelty probability is therefore no smaller than that chain's. At upper boundary K=S+w-1, K0>=S, the nonnovel weight is at least (K-K0)+rK0 >=rS, while novel weight is at most exp(delta_n)(n-K)<=exp(delta_n)(n-S). Hence novelty probability is no larger than the sequential r_minus=r exp(-delta_n) chain at S.

Provided r_minus>=1 (true eventually for fixed alpha>0), a common-uniform construction gives

K_seq(r_plus) <= K_bonus_wave <= K_seq(r_minus)+w-1.

Both r_plus/n^alpha and r_minus/n^alpha tend to1. The sequential moment proof and critical hazard proof are stable under these multiplicative factors. Thus the three regimes survive this bounded diffuse-prior bonus. Do not extend this result to arbitrary concentrated priors or history-dependent Q marks.

## 6. Independent native-wave novelty moments

For a fixed legal distribution p and phase-start unseen subset U, w iid draws give J distinct members of U. Let S_a=sum_{i in U}p_i^a. Then

E J=sum_{i in U}[1-(1-p_i)^w].

For ordered distinct i,j, joint-hit probability equals

1-(1-p_i)^w-(1-p_j)^w+(1-p_i-p_j)^w.

Expansion cancels every pure power, giving

E[J(J-1)] =
sum_{a,b>=1,a+b<=w} (-1)^(a+b) w!/[a!b!(w-a-b)!] (S_a S_b-S_(a+b)).

This is conditional on the actually frozen wave distribution. It is valid with nonuniform priors and arbitrary prior mark history; no birth-process closure is needed. Variance is E[J(J-1)]+EJ-(EJ)^2. Stable numerical evaluation should avoid cancellation for tiny p; the finite w<=4 polynomial or pairwise positive hit probabilities can cross-check the result.

## 7. Finite exact controls actually executed

Remote command: python3 from stdin on cosmosapjw, process2669889, observed exit0. Python version/platform are recorded in REVIEW122.json.

Fifteen complete enumeration cases:
- (n,r)=(3,1),(3,9),(4,2),(4,9),(5,9);
- schedules six singleton draws, (1,1,2,2), and (1,1,4);
- all n^6 ordered action words per case, total75,825 words.

Each path probability was constructed directly from the set of previously visited actions at each wave start. Its distribution of final distinct counts was compared in exact Fraction arithmetic to a separately implemented positive-Stirling transition kernel:

P(D=d|k,w)= (n-k)_d / (rk+n-k)^w
 sum_{ell=d}^w binom(w,ell)(rk)^(w-ell) S(ell,d).

Every normalization and every entry agreed exactly. For all five singleton cases the no-second-discovery probability also agreed with [r/(r+n-1)]^5. 6,624 exact rational boundary inequalities were checked for n=2,...,11; r=1,2,9,100; w=1,...,5; and all admissible K,K0.

For n5,r9,B6 singleton, the distribution over K0,...,5 is:
0;59049/371293;505263420/891474493;420059313720/1672474723829;570289612680/25160636229911;3478792/9534155449.
Its mean is63654032400246349/29765032659984713.

These finite controls support implementation of the exact formulas. The asymptotic proof above, rather than finite enumeration, carries the all-n statement.

## 8. Obligation matrix and next boundary

| Obligation | Status | Evidence/limit |
|---|---|---|
| Sequential law and geometric moments | passed | direct derivation, exact action-word control |
| 0<alpha<2 discovery LLN | passed | waiting-time concentration and inversion |
| Critical holding times and tightness | passed | geometric limit, binomial domination |
| Alpha>2 collapse to one discovery | passed | exact first holding interval |
| Bounded-wave count sandwich | passed | boundary-preserving coupling, rational checks |
| Critical-wave extension | passed | rare multiple births, tightness, vanishing delay |
| Diffuse-prior bounded bonus | passed | conditional odds sandwich, delta_n->0 |
| Arbitrary concentrated prior | out of scope | max pi_i<=C/n is required |
| Arbitrary history-dependent native Q | out of scope | exact constant-mark hypothesis required |
| Physical temperature, quantum phase or spatial universality | out of scope | no physical identification follows |
| Production implementation | not addressed yet | same review pass C9 on parent code |

No new strong no-go is admitted. Exact claim is a constructed control and a comparison lemma. Original residual critical obligations remain open unless separate native evidence meets their own definitions. Drift watchdog: the material risk was transporting a discovery threshold to physical spatial criticality or treating the bounded-wave sandwich alone as a critical-law proof; the corrected scope and rare-birth derivation close those issues.

skill_context_used: physmath-research-loop1.3.0 SKILL.md; THEORY_LOOP.md R6; POLICY_INTEGRATION.md; mathbox proof-audit SKILL.md. No recursive delegation; no canonical project edit, Git publication, deletion or backup operation by this reviewer.

## Exact-control reproduction source

~~~python
from fractions import Fraction as F
from itertools import product
from math import comb
def stir(l,j):
    if l==j==0:return 1
    if l==0 or j==0:return 0
    return stir(l-1,j-1)+j*stir(l-1,j)
def kernel(n,r,k,w):
    z=r*k+n-k;v=[]
    for d in range(min(w,n-k)+1):
        num=sum(F(comb(w,l)*(r*k)**(w-l)*stir(l,d))
                for l in range(d,w+1))
        fall=1
        for i in range(d):fall*=n-k-i
        v.append(num*fall/z**w)
    assert sum(v)==1
    return v
def dp(n,r,sched):
    v=[F(0)]*(n+1);v[0]=F(1)
    for w in sched:
        vv=[F(0)]*(n+1)
        for k in range(n+1):
            for d,p in enumerate(kernel(n,r,k,w)):vv[k+d]+=v[k]*p
        v=vv
    return v
def direct(n,r,sched):
    v=[F(0)]*(n+1)
    for a in product(range(n),repeat=sum(sched)):
        known=set();p=F(1);t=0
        for w in sched:
            frozen=set(known);z=r*len(frozen)+n-len(frozen)
            for x in a[t:t+w]:p*=F(r if x in frozen else 1,z)
            known.update(a[t:t+w]);t+=w
        v[len(known)]+=p
    return v
cases=words=checks=0
for n,r in [(3,1),(3,9),(4,2),(4,9),(5,9)]:
    for sched in [[1]*6,[1,1,2,2],[1,1,4]]:
        v=dp(n,r,sched)
        assert v==direct(n,r,sched)
        if sched==[1]*6:assert v[1]==F(r,r+n-1)**5
        cases+=1;words+=n**6
for n in range(2,12):
    for r in [1,2,9,100]:
        for w in range(1,6):
            for K in range(n+1):
                for K0 in range(max(0,K-w+1),K+1):
                    pw=F(n-K,n+(r-1)*K0)
                    assert pw>=F(n-K,n+(r-1)*K);checks+=1
                    j=K-(w-1)
                    if j>=0:
                        assert K0>=j and pw<=F(n-j,n+(r-1)*j)
                        checks+=1
print(cases,words,checks)
# Expected: 15 75825 6624
~~~
