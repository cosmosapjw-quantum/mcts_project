# RESTORE122 — Adaptive discovery limits and the native transfer test

Scientific authority: RESTORE69. Execution parent: RESTORE121, main commit `29d2eea8976ff47b4d17efd6d184a44881ca5573`. Date: 2026-11-30 KST.

This stage addresses the original critical/scaling outputs L07, L17, L28, Q14, Q15 and Q31 through a controlled adaptive limit and an explicit comparison with preserved native histories. Its exact model is a root selection process with a declared constant return. The native evidence tests that model's applicability rather than assuming it. Original physical-critical, quantum and thermal obligations are retained.

The full registered contract is [THEORY_REGISTERED122.md](THEORY_REGISTERED122.md) with its hash in [REGISTRATION.json](REGISTRATION.json). Independent mathematical review is [REVIEW122.md](REVIEW122.md); final implementation review is [C9_AUDIT122.md](C9_AUDIT122.md). The two scoped results admitted for integration are `SCALE-ADAPTIVE-DISCOVERY-86` and `SCALE-NATIVE-DISCOVERY-87`. Their scope is stated below.

## 1. Research position and conventions

R115 treated a diffuse fixed-width adjacency interaction and a separately declared extensive Gibbs reference. R116 proved a fixed-beta high-bonus depletion result for a much broader bounded-mark native-law extension, and acquired native histories at joint size/budget scales. That fixed-beta result does not settle a limit in which beta increases as log n. R122 supplies a solvable adaptive mechanism in this missing regime.

The thermal continuation from R121 was examined first. The reviewed original archives, study proposals and registered data contain algorithmic energy/temperature proxies, synthetic reverse data and proposed hardware profiling, but no independent physical system/controller Hamiltonian calibration, reservoir-resolved heat or implemented microscopic reverse ensemble. [THERMAL_SOURCE_AUDIT122.md](THERMAL_SOURCE_AUDIT122.md) gives the exact source mapping. This is a source-bounded external-input blocker, not an impossibility theorem. It justifies the authorized pivot without another software fluctuation-theorem experiment.

Let n be the number of legal root actions; b counts completed or explicitly indexed selections; B is the selection budget. Neither n nor B is a physical volume or time by definition. On actual boards n differs from L² because some sites are occupied. The width w is the number of selections made with a frozen root state in one wave.

A backup mark q has algorithmic score units. The selector beta is nonnegative and has inverse-score units, so beta q is dimensionless. We do not identify beta with 1/(k_B T). In the formulas below c_sel is the exploration coefficient, not the speed of light. There is no physical energy, hbar, quantum gap, metric tensor or spatial dynamics in the scalar control. All logarithms are natural.

For the controlled process, the initial counts are zero and **every** mark is the same prescribed q>0. Thus Q_i=0 for unvisited actions and Q_i=q once visited. The condition is an explicit model intervention; it is not inferred from native histories. Define

\[
r=\exp(\beta q)\geq1,\qquad
K_b=\#\{i:N_i(b)>0\}.
\]

The mean-field state K is exactly sufficient for the c_sel=0 control. It is generally insufficient for actual heterogeneous native marks.

## 2. Exact sequential process and finite computation

With immediate count/value refresh and c_sel=0, visited actions have weight r and unvisited actions weight 1. Therefore, for 0≤k<n,

\[
p_k=\Pr(K_{b+1}=k+1\mid K_b=k)
=\frac{n-k}{n-k+rk},\qquad
\Pr(K_{b+1}=k\mid K_b=k)=1-p_k.
\]

K_0=0, K_1=1, and k=n is absorbing. Every finite n,B probability is analytic in finite beta. The large-n transition discussed below is a singular joint limit, not a nonanalyticity at finite n.

Write T_k for the first selection index at which K reaches k. Independence of fresh random draws and the constant hazard while K=j give independent geometric holding times G_j on {1,2,...}, with success probability p_j:

\[
T_k=1+\sum_{j=1}^{k-1}G_j.
\]

The general first-passage representation for pure-birth chains is established background; see Jim van Mechelen, *A Markovian Perspective on the Classical Occupancy Problem with a Generalization to Pure Birth Processes*, arXiv:2307.01223v1, Section 3.2 Eq. (3.7) and Section 3.3.2 Proposition 5 ([primary PDF](https://arxiv.org/pdf/2307.01223)). The present transition probability and logarithmic-feedback limits are derived here. No literature-priority claim is made. [EXTERNAL_EVIDENCE122.json](EXTERNAL_EVIDENCE122.json) records the retrieval, including correction of an erroneous author attribution in a secondary search result.

Since a geometric variable has mean 1/p and variance (1-p)/p², define A_j=rj/(n-j) to obtain

\[
\mathbb E T_k=k+r\sum_{j=1}^{k-1}\frac{j}{n-j},\qquad
\operatorname{Var}(T_k)
=\sum_{j=1}^{k-1}(A_j+A_j^2).
\]

The leading 1 in T_k is essential. The exact no-second-discovery probability is

\[
\Pr(K_B=1)=
\left(\frac{r}{r+n-1}\right)^{B-1}\quad(B\geq1).
\]

Consequently, for budgets other than B proportional to n, the suppression scale is r of order nB, not automatically n². This survival calculation is an exact finite observable, separate from a fitted exponent.

## 3. Fixed-r extensive occupancy limit

Take B=floor(rho n), with rho>0 fixed and r finite. For k=floor(xn), 0<x<1, Riemann sums give

\[
\frac{\mathbb E T_k}{n}
\longrightarrow
x+r\int_0^x\frac{y}{1-y}\,dy
=(1-r)x-r\log(1-x)=F_r(x).
\]

Each summand of Var(T_k) is bounded uniformly for j≤xn, so Var(T_k)=O(n). Chebyshev's inequality implies T_floor(xn)/n→F_r(x) in probability. Since

\[
F'_r(x)=\frac{1+(r-1)x}{1-x}>0,\qquad
F_r(0)=0,\qquad F_r(x)\to\infty\text{ as }x\uparrow1,
\]

there is a unique x_r(rho) in (0,1) with F_r(x)=rho. Monotonic inversion of hitting times yields

\[
K_{\lfloor\rho n\rfloor}/n
\xrightarrow{\Pr}x_r(\rho).
\]

At r=1 this reduces to the classical occupancy fraction 1-exp(-rho), consistent with the R116 uniform-selector control. This proof does not exchange the fixed-r and r→infinity limits.

## 4. Logarithmic selector scaling

Now impose beta q=alpha log n and r=n^alpha with alpha>0 fixed. The feedback matters: every newly discovered action joins the favored group, so its multiplicity is random and evolving.

### 4.1 Mesoscopic discovery for 0<alpha<2

Let m_n=n^(1-alpha/2) and k_n=floor(xm_n), x>0. Then k_n/n→0 and

\[
\begin{aligned}
\frac{\mathbb E T_{k_n}}n
&=\frac{k_n}{n}
+\frac{n^\alpha}{n^2}
  \sum_{j=1}^{k_n-1}\frac{j}{1-j/n}
\longrightarrow \frac{x^2}{2},\\
\frac{\operatorname{Var}(T_{k_n})}{n^2}
&=O(n^{-1})
+\left(\frac{x^3}{3}+o(1)\right)n^{\alpha/2-1}
\longrightarrow0.
\end{aligned}
\]

The sum approximations are uniform because the largest j/n in the sum vanishes. For any x_-<sqrt(2rho)<x_+, the probability that T_floor(x_-m_n) exceeds B, or that T_floor(x_+m_n) is below B, tends to zero. Hence

\[
\boxed{
K_{\lfloor\rho n\rfloor}/n^{1-\alpha/2}
\xrightarrow{\Pr}\sqrt{2\rho}
}\quad(0<\alpha<2).
\]

This is a discovery exponent for the declared model. It is not a spatial critical exponent.

At a completed update the next-selection probabilities are r/Z on visited actions and 1/Z on unvisited ones, Z=n+(r-1)K_B. Since rK_B/n diverges in probability, the visited sector carries asymptotically all mass. Therefore p_max~1/K_B. For its **conditional selector entropy**,

\[
H(p_B)=\log Z-\frac{rK_B}{Z}\log r,
\qquad
H(p_B)/\log n\xrightarrow{\Pr}1-\alpha/2.
\]

This formula concerns the next-selection law. It neither identifies the entropy of the realized endpoint visit fractions with H(p_B), nor supplies a new quantum entropy result.

### 4.2 Critical window

Hold theta fixed and set beta q=2 log n+theta. For any fixed k≥1,

\[
np_k\to\frac{e^{-\theta}}k,\qquad
G_k/n\Rightarrow {\rm Exp}(e^{-\theta}/k).
\]

For example, the latter follows directly from the geometric survival:
Pr(G_k/n>t)=(1-p_k)^floor(nt)→exp[-e^(-theta)t/k].
The holding times remain independent, so

\[
T_m/n\Rightarrow e^\theta
\sum_{k=1}^{m-1}kE_k
\]

for fixed m, where E_k are independent unit-rate exponentials. The finite-n hazard is decreasing in k and bounded by p_1=O(1/n), so births over floor(rho n) draws are dominated by a binomial count with a tight Poisson limit. This establishes tightness without assuming deterministic waiting times. The limiting process is nonexplosive because its rates lambda_k=e^(-theta)/k are bounded.

Thus K_floor(rho n) converges to a pure-birth process started at 1, evaluated at algorithmic time rho, with rates

\[
\boxed{\lambda_k=e^{-\theta}/k.}
\]

In particular,

\[
\boxed{
\Pr(K_B=1)\longrightarrow
\exp[-\rho e^{-\theta}]
}.
\]

The collapse coordinate theta=beta q−2 log n is specified by the model before computation. No fitted native exponent or physical temperature is used.

### 4.3 Supercritical discovery suppression

For alpha>2, the union bound and exact first holding time give

\[
\Pr(K_B\geq2)
\leq(B-1)p_1
\sim\rho n^{2-\alpha}\to0.
\]

Therefore K_B→1 in probability. The initially discovered action remains the only discovered action with probability approaching one. Its conditional probability tends to one because r/n→infinity.

A frozen comparison with one permanently favored action would balance that action's weight against n ordinary actions at r of order n. The adaptive process creates new favored actions whenever a discovery occurs, shifting the finite-budget discovery-suppression scale to r of order n² at B proportional to n. This feedback mechanism is the substantive result. Neither construction implies an Ising universality class.

## 5. Quiescent waves and actual startup

Within a c_sel=0 wave, let k0 be the number discovered at wave start and K the number discovered so far. A newly chosen action is still weighted as unvisited until the wave ends. The probability of a new action at the next draw is

\[
p_{\rm wave}=\frac{n-K}{n+(r-1)k_0}.
\]

Since k0≤K≤k0+w−1, a common-discovery-uniform coupling with the sequential chain satisfies, at every draw,

\[
K_{\rm seq}\leq K_{\rm wave}\leq K_{\rm seq}+w-1.
\]

To prove the lower ordering, consider equal current counts: the wave denominator is no larger, so its discovery hazard is no smaller. To prove the upper ordering, consider a gap w−1: then k0≥K_seq and the wave hazard is no larger than the sequential hazard. At intermediate integer gaps, a single increment cannot violate either boundary. This yields the mesoscopic limit for any bounded maximum wave width.

The critical-window process requires more than an O(w) count comparison. With at least one discovered action and bounded theta, the probability of a discovery at any draw is O(1/n), uniformly over the current count. A bounded wave contains two or more discoveries with probability O(w²/n²). Summing over O(n) draws makes the probability of any such double event tend to zero. Score-refresh delay is at most w draws, or o(1) on the rescaled n-draw clock. The process therefore has the same exponential holding-time limit.

This conclusion assumes a singleton first wave. Starting with an unupdated width-w wave would create multiple free discoveries and alter the limiting initial condition. The implementation uses the registered native startup 1,1,2,4,..., not a width-four replacement for the first four draws.

An exact wave kernel can be written as

\[
\Pr(D=d\mid k,w)=
{n-k\choose d}Z_k^{-w}
\sum_{j=0}^{d}(-1)^{d-j}{d\choose j}(rk+j)^w.
\]

For stable finite computation, the implementation instead uses a positive recursion. If d distinct new actions have appeared after a partial wave, the next draw repeats a previously allowed action with total weight rk+d and discovers another action with weight n-k-d. Dividing these by Z_k produces the positive transition within the wave. Propagating the count PMF across the prescribed waves gives the exact finite law to roundoff. Complete action-word enumeration provides an independent check.

## 6. Diffuse-prior exploration bonus

Restore the root score

\[
s_i=Q_i+
u_i,\qquad
u_i=\frac{c_{\rm sel}\sqrt b\,\pi_i}{1+N_i},
\]

where c_sel is fixed, nonnegative and bounded, pi is normalized and nonnegative, and pi_max≤C/n for a constant C independent of n. The constant mark q is still required. At b≤B,

\[
0\leq u_i\leq c_{\rm sel}C\sqrt B/n,
\qquad
\delta_n=\beta c_{\rm sel}C\sqrt B/n.
\]

For B proportional to n and beta=O(log n), delta_n→0. Visited-to-unvisited weight ratios are bounded by r exp(±delta_n). At a completed update, the discovery hazard is therefore bracketed by the sequential pure-birth hazards using r_+=r exp(delta_n) and r_-=r exp(-delta_n).

Within a wave, partition currently seen actions into k0 old visited actions and d newly discovered but unrefreshed actions. Relative to unvisited weights, old weights are at most r exp(delta_n) and new weights at most exp(delta_n)≤r exp(delta_n), giving the lower hazard p_K(r_+). Enlarging the unseen numerator back to its wave-start set and using the smallest old relative weight gives the upper hazard p_k0(r_-). The same ordering argument yields

\[
K_{{\rm seq},r_+}
\leq K_{\rm bonus,wave}
\leq K_{{\rm seq},r_-}+w-1.
\]

Squeezing proves the same leading mesoscopic scaling; in the critical window the perturbation merely shifts theta by ±delta_n→0, and the rare-double-birth argument still applies. The supercritical suppression follows from the corresponding upper hazard.

This controls **discovery counts**. It does not claim that full-path total variation tends to zero. A small per-step perturbation, accumulated over O(n) draws, would need a separate full-path argument. The uniform prior bound and the constant positive mark are meaningful hypotheses; finite native data must not silently inherit them.

## 7. Exact native discovery observables

For a genuine native quiescent wave, freeze its recorded root probabilities p_i and let U be the actions unvisited at wave start. Let D be the number of distinct new actions discovered within this wave. Conditional iid selection within the wave gives

\[
\mathbb E[D\mid\mathcal F]
=\sum_{i\in U}\bigl[1-(1-p_i)^w\bigr].
\]

For S_a=sum_{i in U}p_i^a,

\[
\mathbb E[D(D-1)\mid\mathcal F]
=
\sum_{\substack{a,b\geq1\\a+b\leq w}}
(-1)^{a+b}
\frac{w!}{a!b!(w-a-b)!}
(S_aS_b-S_{a+b}).
\]

This follows from the pair-hit probability
1−(1−p_i)^w−(1−p_j)^w+(1−p_i−p_j)^w
for ordered distinct pairs. Subtracting the square of the mean after adding the mean gives Var(D|F). The independent C9 check uses positive multinomial pair-hit sums rather than the production power-sum formula.

With m=|U| and P_U=sum_U p_i, concavity of 1−(1-p)^w gives

\[
\mathbb E[D\mid\mathcal F]
\leq m\{1-(1-P_U/m)^w\}.
\]

Thus matching only P_U does not match discovery over a whole wave: unvisited probability heterogeneity changes repeated hits.

Across waves, M=K_B−sum_wave E(D|F) is a martingale sum, with predictable bracket A=sum_wave Var(D|F). The ensemble identities E M=0 and E M²=E A do not demand exact equality in a finite sample. In the L21,beta0 cohort, the stored block statistic M²-A is -48.5679364 +/-8.6289968 SE; its nominal pointwise interval excludes zero. This observed second-moment discrepancy is retained and not certified as an empirical moment match. Nor is Var(K_B)=E A generally valid, because its predictable drift is itself history-dependent.

For 0<K<n, the state-dependent identity

\[
r_{\rm eff}=
\frac{K^{-1}\sum_{i\in V}e^{\beta s_i}}
{(n-K)^{-1}\sum_{i\in U}e^{\beta s_i}},
\qquad
P_U=\frac{n-K}{n-K+Kr_{\rm eff}}
\]

recovers one-draw discovery exactly. Re-estimating r_eff from each current state is not an autonomous recursive model. Boundary states K=0,n use direct probabilities.

Finally, writing Delta_i=s_max−s_i and D(beta)=sum_i exp(-beta Delta_i),

\[
p_{\max}=1/D(\beta),\qquad
\sum_i p_i^2=D(2\beta)/D(\beta)^2.
\]

These gap-partition identities are useful stable diagnostics; they neither add information to p nor establish a large-n native score-tail law.

## 8. Executed computation and independent validation

[CONTROL122.json](CONTROL122.json), [CONTROL_CASES122.csv](CONTROL_CASES122.csv) and [CONTROL_DISTRIBUTIONS122.npz](CONTROL_DISTRIBUTIONS122.npz) contain 144 scaling cases, 120 critical-window cases and 15 native-sized constant-q controls. Independent geometric simulations contain 122,880 paths at n=256,4096,65536, drawing 54,187,250 holding times.

The n=2048,rho=1 sequential values of E K_B/n^(1-alpha/2) are 1.2025963, 1.3855189 and 1.4594642 for alpha=.5,1,1.5. Their limit is sqrt(2); the sizable alpha=.5 finite-size correction is retained. At theta=0,rho=1 the total-variation distance to the continuous-time limit decreases from .02882988 at n32 to .000449097 at n2048. These finite comparisons support the specified convergence mechanism without changing its asymptotic assumptions.

[BONUS122.json](BONUS122.json) records 8,192 full categorical control paths, 2,621,440 draws, q=1,c_sel=1.4, n128/512, alpha1/2 and two diffuse priors. Every draw satisfied the registered coupling inequality. Normalization error was at most 2.4425e-15; 192 factorization controls agreed within 5.5512e-17. These are declared software experiments, not new native searches.

[NATIVE122.json](NATIVE122.json), [NATIVE_PATHS122.csv](NATIVE_PATHS122.csv) and [NATIVE_WAVES122.csv](NATIVE_WAVES122.csv) replay 240 actual R116 histories: 66,240 events and 17,040 waves. Native float32 root scores and frozen-wave chronology matched exactly; probability identities agreed within 1.1e-14. The 15 L/beta groups comprise eight geometry blocks with two replicas each. Their reported SE treats geometry blocks as the sampling units; matching across beta preserves dependence between conditions.

The constant-mark transfer is not supported by those inputs: all 240 histories have nonzero within-history mark standard deviation, and 230 contain negative marks. Group-mean n*pi_max increases from 61.9267 at L13 to 223.7590 at L21. These observations do not prove an asymptotic impossibility, but they do not certify the constant-mark, uniformly diffuse-prior, small-bonus hypotheses used above. At L21, the mean actual discovery counts for beta0,10/3,log n are 261.1875,223.125,126.125; the corresponding fixed-q1,c_sel0 controls predict 261.4065,90.7191,27.5782. The beta0 agreement is the appropriate null; the nonzero-beta discrepancies remain evidence against automatic transfer.

C9 independently checked 252 exact wave-kernel rows, 50,550 full action words, 30 edge cases, 15 high-precision continuous-time reference conditions, all geometric samples, 20 waves reopened from 15 registered native histories, 702,391 unordered native pairs and all 8,192 stored bonus endpoints. The verdict is PASS_SCOPED_C9. It certifies the registered implementation and finite assertions, not native spatial criticality. Two small-n/labeling defects were repaired and selectively rechecked; the audit records them.

## 9. Claim disposition and continuation

SCALE-ADAPTIVE-DISCOVERY-86 is derived, independently checked and computationally verified for the declared control: exact finite laws, log-beta discovery regimes, bounded-wave startup and diffuse-bonus transfer under stated hypotheses.

SCALE-NATIVE-DISCOVERY-87 is implementation-verified finite native evidence: exact conditional novelty moments, gap/sector identities and explicit failure of automatic constant-q transfer in the examined traces. It is not a universal negative theorem about native criticality.

The original six critical/scaling outputs remain unresolved at their native-science scope. Q15's “3D” denotes a visualization in the source and does not impose a three-dimensional physical lattice. Its critical-collapse and universality-inference requirements are still open. Q31's quantum gap and other physical observables are not replaced by discovery counts. No new strong no-go is proposed.

The constructive next step is a heterogeneous-mark and concentrated-prior extension with a predictive state law, tested on held-out whole histories. It must predict future sector evolution, not insert the observed r_eff at every future wave. An actual physical thermal/action branch can resume when independently calibrated system/reservoir and reverse-protocol data are available. The original ZIP/mcts_study outputs remain the final deliverable; this stage is a controlled intermediate result.

Drift watchdog: source proxies were kept distinct from physical metrology; the scalar control was kept distinct from the native engine; finite count scaling was kept distinct from spatial universality; no selector-strength optimization, training or repetitive reference-only scan was introduced. The correction is an explicit model, exact observable and native applicability test.
