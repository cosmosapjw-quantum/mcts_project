# R122 critical construction: adaptive discovery threshold

Execution parent: RESTORE121 main 29d2eea8976ff47b4d17efd6d184a44881ca5573.
Scientific authority: RESTORE69; original ZIP and mcts_study goals retained.
Owner: native child /root/critical_constructor, bounded R2–R5. No native engine runs, shared-file changes, Git changes or publication in this lane.

## Evidence reuse and actual new question

Read RESTORE115 THEORY.md, RESTORE116 THEORY.md and BONUS_THEOREM_CONTRACT116.md, plus original source spans in ORIGINAL_SOURCE121.json. Input hashes and the exact small control are in CRITICAL_CONSTRUCTION122.json.

R115 established a diffuse fixed-width adjacency-tilt limit and an explicitly separate extensive Gibbs reference. R116 established fixed-beta high-bonus depletion, vanishing maximum endpoint mass and H(X)/log n→1 for B~rho n under bounded marks, together with 800 native size/budget paths. Its log-beta measurements do not prove a log-beta asymptotic law. Repeating an Ising reference or another unconstrained native size/beta scan would not remove that gap.

The new calculable question is how the number of discovered actions changes its own multiplicity when every newly visited action acquires a fixed positive mean score. This differs from a frozen two-level softmax because the size of the high-score class grows through the selection dynamics itself.

Original correspondence: L07/L17/L28 concern critical phenomena or exponent inference; Q14 includes dynamic relaxation as well as static exponents; Q15 concerns 3D visualization of scaling collapse and universality comparison; Q31 includes effective action, entropy, gap, correlation and susceptibility. The present mechanism gives a finite-budget discovery scaling law and a mathematically fixed collapse coordinate. It does not supply spatial Ising exponents, a physical temperature, an energy gap or the other missing native obligations. The word “3D” in Q15's function name refers to its plot, not by itself a 3D physical model.

## Three genuinely different routes

1. **Adaptive discovery process (selected).** Preserve the root score rule Q=0 before a first visit and Q=mean marks afterward, but declare every root mark to equal a fixed q>0. Initially take c=0, then bound diffuse-prior bonuses. The count K of discovered actions is an exact sufficient state in the ideal sequential control. Its hitting-time law is explicit. A finite-budget threshold can therefore be derived before numerical runs.
2. **General frozen score-tail criterion (supporting diagnostic).** At any actually replayed native state define gaps Delta_i=s_max-s_i and D_n(a)=sum_i n^(-a Delta_i). At beta=a log n, p_max=1/D_n(a) exactly. If bins of gap Delta have n^{Sigma(Delta)+o(1)} entries under a suitable uniform complexity limit, log D_n/log n approaches sup_Delta[ Sigma(Delta)-a Delta]. This is only a conditional static variational statement. An exponent zero does not distinguish D_n bounded from D_n→infinity subpolynomially. Native score-complexity convergence and feedback remain unresolved.
3. **General martingale CLT for adaptive occupancy (deferred).** A CLT would require limiting predictable brackets, Lindeberg control and a closed law for the predictable occupancy. R116 already decomposed innovation and feedback but did not establish deterministic bracket convergence. Relabeling those empirical covariances as a CLT is insufficient; a new feedback closure is required.

The selected route is constructive and falsifiable without asserting a general native critical point.

## Exact scalar process

Let n≥2 legal actions be exchangeable in the control. There are B selections, q is a fixed positive score (0<q≤1 if retaining bounded root marks), and beta has inverse-score units. Thus beta q is dimensionless; beta is not 1/(k_B T) without independent physical calibration. Root marks are all q, so Q_i=q after the first visit and Q_i=0 before it. Set r=exp(beta q)≥1.

With sequential update, K_b is the number of distinct selected actions after b draws, K_0=0 and K_1=1. Conditional on K_b=k,

p_k = P(K_{b+1}=k+1 | K_b=k) = (n-k)/(n-k+r k).

Each visited action has probability r/Z_k and each unvisited action 1/Z_k, where Z_k=n+(r-1)k. This is the exact root softmax control, not a fitted equation for arbitrary native returns.

Let T_k be the draw index when K first equals k. Independent holding times G_j have geometric support {1,2,...} and success probability p_j. Then

T_k = 1 + sum_{j=1}^{k-1} G_j,
E T_k = k + r sum_{j=1}^{k-1} j/(n-j),
Var T_k = sum_{j=1}^{k-1} [ r j/(n-j) + (r j/(n-j))^2 ].

The first draw must be included. For example n=3,r=4 gives E T_2=4 and Var T_2=6.

For fixed finite r and B/n→rho>0, Riemann sums and variance control give K_B/n→x in probability, where x∈(0,1) uniquely solves

rho = (1-r)x - r log(1-x).

Its derivative is (1+(r-1)x)/(1-x)>0. At r=1, x=1-exp(-rho), recovering the previously checked coupon law.

## Log-beta regime and the feedback-shifted threshold

Write beta q=alpha log n, so r=n^alpha. Fix rho>0 and B=floor(rho n).

### 0<alpha<2

Set k_n=floor(x n^{1-alpha/2}) with x>0. Since k_n/n→0,

E T_{k_n}/n → x²/2,

while

Var T_{k_n}/n²
 = O(n^-1) + (x³/3+o(1)) n^{alpha/2-1} →0.

The mean follows from sum j~k²/2 and uniform 1/(1-j/n)=1+o(1). For any x below/above sqrt(2rho), Chebyshev and monotonicity of hitting times bound the probabilities K_B below/above k_n. Therefore

K_B / n^{1-alpha/2} → sqrt(2rho)  in probability.

The scale exponent is not an Ising exponent. It describes action discovery under this declared self-consistent return law.

At the final conditional law, unvisited total probability tends to zero, while the visited mass is approximately uniform over K_B actions. Hence

p_max ~ 1/K_B,
H(p_B)/log n → 1-alpha/2.

Here H(p_B) is entropy of the next-selection law. This statement must not be substituted for the entropy of the realized endpoint visit fractions without a separate proof.

### alpha=2 and its finite-size window

More generally let beta q = 2 log n + theta, with fixed theta. For every fixed k≥1,

n p_k → exp(-theta)/k,
G_k/n ⇒ Exp(rate exp(-theta)/k).

For fixed m, the independent finite sum gives

T_m/n ⇒ exp(theta) sum_{k=1}^{m-1} k E_k,

where E_k are independent unit-rate exponentials. Tightness follows, for example, because the expected limiting waiting time to reach m grows as m²/2 and the rates are nonexplosive; finite-n upper-rate comparison also bounds counts by a Poisson process after the first draw. Thus K_floor(rho n) converges to a pure-birth process started at 1 with rates exp(-theta)/k.

An immediately testable consequence is

P(K_B=1) = (1-p_1)^{B-1} → exp[-rho exp(-theta)].

The scaling coordinate theta=beta q−2 log n is fixed by the exact process. No exponent fit is needed to make the critical-window PMF collapse.

### alpha>2

P(K_B≥2) ≤ (B-1)p_1 ~ rho n^{2-alpha} →0.

Thus K_B→1 in probability with a singleton first wave. Conditional selection concentrates on the first discovered action. In the same law with the high-score set frozen at one action, the softmax competition would cross at alpha=1; adaptive discovery creates a growing favored set and shifts the finite-budget threshold to alpha=2. This is the mechanism, rather than another finite-size curve fit.

## Bounded quiescent wave width

For c=0, hold all scores fixed over each wave of at most w draws and only incorporate discoveries at the wave boundary, as in the registered native chronology. Let k0 be the distinct count at wave start and K the count after some draws within that wave. Then k0≤K≤k0+w−1 and the next discovery probability is

p_wave = (n-K)/[n+(r-1)k0].

A common-uniform coupling with the sequential birth process proves

K_sequential(b) ≤ K_wave(b) ≤ K_sequential(b)+w−1

at every draw. At equality of the counts, p_wave≥p_K, so the lower ordering is preserved. At gap w−1, k0≥K_sequential and p_wave≤p_{K_sequential}, so the upper gap cannot grow. At intermediate integer gaps a single increment cannot violate either bound.

Therefore the 0<alpha<2 leading scaling is unchanged for fixed w. For the critical window, once k≥1, the probability of two discoveries within one wave is O(w²/n²); over O(n) draws it vanishes. The O(w) delay in refreshing a newly visited score also vanishes on the n-draw time scale. With a singleton first wave, the limiting birth process is the same. For alpha>2, no second discovery has probability (1-p_1)^{B-1}, irrespective of later bounded wave scheduling. Starting instead with w simultaneous unupdated initial draws creates up to w free discoveries and changes the limiting initial state; use actual startup widths 1,1,2,4,... explicitly.

An exact wave transition for d new distinct actions is

P(D=d|k,w) =
binom(n-k,d) Z_k^(-w)
sum_{j=0}^d (-1)^(d-j) binom(d,j) (r k+j)^w.

Use this inclusion-exclusion formula for exact checks; a positive occupancy recursion is numerically safer in production. For n=3,k=1,r=4,w=2, the exact probabilities of d=0,1,2 are (4/9,1/2,1/18). Direct enumeration of all 9 ordered outcomes agrees exactly.

## Extension to bounded exploration bonus under a diffuse prior

Retain deterministic mark q, normalized nonnegative prior pi, bounded c≥0, and pi_max≤C/n for a constant C. For every selection t≤B,

0≤u_i(t)=c sqrt(t) pi_i/(1+N_i(t))≤c C sqrt(B)/n.

Let delta_n=beta c C sqrt(B)/n. In the log-beta regimes delta_n→0. At a completed update, visited/unvisited total weights lie between their c=0 values and exp(delta_n) times those values. Therefore the discovery hazard lies between the pure-birth hazards with r_+=r exp(delta_n) and r_-=r exp(-delta_n). For the finite log-beta regimes, r_-≥1 eventually.

The same bound can include within-wave lag. If d=K-k0 new actions have appeared inside the wave, the unboosted/new and boosted/old groups have sizes d and k0. The lower discovery hazard is at least p_K(r_+): relative to the numerator, old weights are bounded by r exp(delta_n), while new unboosted weights are bounded by exp(delta_n)≤r exp(delta_n). The upper hazard is at most p_{k0}(r_-), since enlarging the unvisited numerator to n-k0 and reducing old relative weights only increases it. Thus one can couple

K_seq,r+ ≤ K_native_control ≤ K_seq,r- + w−1.

Squeezing transfers the subcritical leading coefficient, critical-window law and supercritical freezing limit because delta_n→0. This is a discovery-count comparison, not a claim that full-path total variation vanishes. Small per-step differences alone would not justify full-path equivalence.

The diffuse-prior hypothesis is substantive and must be measured in native traces. Nor is a common deterministic positive mark implied by the native value evaluator. If all visited means merely lie in [q_-,q_+] with q_->0, analogous hazards bound the process between r=exp(beta q_+) and r=exp(beta q_-), but do not yield a single exact exponent unless the spread is controlled.

## Native discrimination and executable contract

Reuse R116 actual raw histories and registered size-specific sources. Before applying the model, replay Q,N and prior at selected wave times and verify:
- the true new-action mass sum_{N_i=0} p_i;
- variation and signs of visited Q_i and of new backup marks;
- n pi_max and delta_n for the actual prior;
- native startup schedule and quiescent wave semantics.

For the declared equal-mark control, implement both exact scalar birth propagation/independent holding times and full category/count wave simulation. Verify original versus reduced new-action probabilities without fitting q from held-out endpoints. Fixed q and beta are registered controls. The exact wave PMF provides an orthogonal finite-size check; the hitting-time moments provide a second algebraic control.

For native states, a count-only model predicts d(k) from k,n and fixed r. Two histories with equal k and different visited Q generally have different discovery mass, so K is not generally a native sufficient state. Report the actual discrepancy; avoid fitting a separate q_eff at every state and claiming prediction. A useful trace diagnostic is the exact score-gap partition D_n, but its value on finite traces does not establish the asymptotic complexity hypothesis.

Suggested figures are a genuine finite-size prediction check of K/n^(1-alpha/2), the preregistered theta-window PMF/survival collapse, exact width/bonus controls and a native assumption/discovery-hazard comparison. Keep predicted exponents and native empirical slopes separate.

## Status, remaining obligation and watchdog

Derived: exact sequential law, hitting-time formulas, fixed-r limit, logarithmic regimes, bounded-width coupling and diffuse-prior extension. Numerically checked in this lane: one rational wave control by complete enumeration, exact hitting-time mean/variance. The production runs, native replay, independent mathematical/code review and literature comparison belong to the parent lanes and have not been claimed here.

No original item acceptance, spatial critical point or physical temperature is inferred by this note. The original critical limit remains open for heterogeneous adaptive native returns and actual prior scaling. This construction removes a concrete uncertainty in R116—feedback can shift the naive frozen score threshold—and supplies a new controlled prediction rather than a repeated size scan.

Drift watchdog: object = log-beta finite-size interpretation; defect = treating a frozen softmax favored set as an adaptive one, or calling a declared control native data; impact = wrong threshold and false critical inference; smallest correction = exact discovery process plus actual native assumption checks. The positive next action is the registered computation and comparison, not another policy audit.

Skill context used: physmath-research-loop 1.3.0 SKILL.md, THEORY_LOOP.md R2–R5 and POLICY_INTEGRATION.md; mathbox research-program 4.0.0 SKILL.md. Direct derivations and exact small arithmetic are distinct from external-literature and implementation verification. No novelty claim is made.


## Parent integration supplement: exact native discovery moments

For a quiescent wave of width w, freeze the actual category probabilities p_i and let U be the actions unvisited at wave start, m=|U|, and P_U=sum_U p_i. Let D count distinct new actions within the wave. Then

E D = sum_{i in U} [1-(1-p_i)^w].

For S_a=sum_U p_i^a and a,b≥1 with a+b≤w,

E[D(D-1)] =
sum_{a,b≥1; a+b≤w} (-1)^(a+b)
[w!/(a! b! (w-a-b)!)] [S_a S_b-S_{a+b}],

and Var D=E[D(D-1)]+E D-(E D)^2. This follows by expanding the exact ordered-pair probability 1-(1-p_i)^w-(1-p_j)^w+(1-p_i-p_j)^w; it is an observable of the genuine frozen native wave, without an equal-mark assumption.

Concavity of f(p)=1-(1-p)^w gives E D≤m[1-(1-P_U/m)^w], with equality for uniform unvisited probabilities (or w=1). Thus two models with the same one-draw discovery mass need not agree on wave discovery because heterogeneity changes duplicate probability. This is a concrete additional native transfer discriminator.

For K>0 and n-K>0, r_eff=[sum_V exp(beta s_i)/K]/[sum_U exp(beta s_i)/(n-K)] gives P_U=(n-K)/(n-K+r_eff K) exactly. It is a state-dependent identity; a fresh r_eff fitted at each wave supplies no recursive closure. Compute with stabilized log-sums. At K=0 or K=n use the direct mass, not undefined ratios. These moments are to be verified by the parent's independent enumeration/implementation checks.
