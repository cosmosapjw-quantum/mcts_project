# RESTORE122 C9 independent implementation review

Reviewer: /root/limit_reviewer. This completes the same bounded pass that produced REVIEW122.md; it is not a new recursive audit cycle.

**Verdict: implementation and finite assertions verified in the registered ranges (PASS_SCOPED_C9).** The controlled discovery limit remains a mathematical construction. This review does not certify native spatial criticality, physical thermodynamics, or transport of the constant-positive-mark hypothesis to actual native histories.

## Changes reviewed and repaired

The parent applied two targeted changes before this final run:

1. birth_pmf now truncates the possible discovery increment at min(width,n). This repairs valid small-n calls that previously produced incompatible negative array slices, without affecting registered n>=32 production cases.
2. mesoscopic_limit is null outside genuine scaling rows with0<alpha<2. This removes an inapplicable sqrt(2rho) label from alpha0, critical/supercritical and native-sized finite controls.

Both repairs were verified on the final source hashes recorded in C9_AUDIT122.json. All production hashes and outputs were checked before and after the audit.

A separate reviewer-reference issue was diagnosed and corrected: an80-digit positive uniformization sum can round slightly above1, so requiring 1-sum(weights)>=0 is invalid. The final implementation uses a positive analytic omitted-Poisson-tail bound and an absolute rounding residual. This did not require a production-code change or a relaxed scientific comparison tolerance.

## Independent checks actually run

| Surface | Scope | Result |
|---|---|---|
| Finite wave kernel |252rows, n2,3,4,5,9; r1,2,9; widths1,2,4; every starting count | Positive-Stirling exact Fraction comparison, max absolute error2.220446049250313e-16 |
| Complete path PMF |10cases,50,550 complete action words | Direct per-action path multiplication, max error1.6653345369377348e-16 |
| Edge cases |30cases: n1,2,3; B0,1,2,3,8; widths1,4 | Normalization, support, singleton absorption all verified |
| Production coverage |144scaling+120critical+15native-sized cases | Cartesian grid identities and distinct NPZ keys verified |
| CT critical reference |15rho/theta combinations | Independent positive uniformization at80decimal digits vs SciPy expm, max error1.3100631690576847e-14 |
| Geometric sampling |All122,880 sample records, plus exact n256 comparison in5alpha cases | Sample-summary equality; mean absolute z maximum0.7571392858706667; KS maximum0.005828816047464658 |
| Native conditional novelty |15original histories rehashed/reopened;20registered waves | Raw probability mismatch0;702,391 unordered action pairs evaluated by positive multinomial joint-hit probabilities |
| Native novelty moments |20wave cases | Mean error1.3322676295501878e-15; variance error1.6889267762110194e-14; factorial-second-moment error8.881784197001252e-15 |
| Native degenerate controls |24finite exact enumeration cases | Empty/full unseen sets, deterministic action and widths1,2,4; max error9.43689570931383e-16 |
| Native serialization/telescoping |240histories,66,240events,17,040wave rows | Exact output joins; predicted-mean and bracket sum discrepancy0 |
| Bonus coupling endpoints |All8,192 recorded endpoints | Zero violations of lower<=actual<=upper+3 |
| Bonus comparison-chain marginals |16exact sequential distributions | Maximum KS0.02916093970322009; maximum absolute mean z1.3300876290269361 |

The geometric and comparison-chain tests are sampling diagnostics conditional on the declared iid random generator, not deterministic accuracy theorems for sampled means. Their registered sample sizes were retained. No observed residual or negative result was deleted.

## Independent algorithms and trust boundary

- Exact PMF checks enumerate full action words and use frozen visited sets, separate from the production count recursion.
- CT checks use positive uniformization and Poisson weights, separate from the matrix exponential.
- Native pair checks evaluate the probability of both actions being hit as a positive sum over multinomial counts. This differs from both the production power-sum polynomial and its producer-side inclusion-exclusion check.
- The20native audit waves are matched to15freshly reopened original gzip histories by exact registered SHA256, action probabilities and independently reconstructed previously visited sets.
- The full240-history native replay was performed by native122.py. This reviewer reuses that producer evidence outside the selected15histories; no duplicate full campaign was run.
- The bonus code was inspected for frozen phase weights, within-wave seen-set updates, two-uniform categorical factorization, independent comparison-chain marginals, and completed-count updates. The producer checked2,621,440individual coupled draws. This reviewer independently checked all stored endpoints and16marginal distributions; it does not claim a second full simulation.
- State-dependent native r_eff/q_eff identities are diagnostics. They are not autonomous predictive closures. Actual history-dependent marks and concentrated native priors remain outside the constant-mark diffuse-prior theorem.

## Execution and artifacts

Command, from the stage directory:

~~~bash
OPENBLAS_NUM_THREADS=1 python3 audit122.py
~~~

Observed final process2699302 completed with exit0, runtime6.44s. Internal control audit3.229523212998174s and native/bonus extension2.9279879060341045s. Python3.12.3, NumPy2.4.2, mpmath1.3.0; exact environment versions are recorded in the JSON.

Reproducible source: audit122.py.
Results, input identities, exact case descriptions and residuals: C9_AUDIT122.json.
Prior independent mathematics and75,825exact R6action-word controls: REVIEW122.md and REVIEW122.json.

There is no remaining current-implementation blocker. No further optional review is needed for this registered finite cycle. Parent publication, backup and original-obligation admission remain separate responsibilities.

skill_context_used: physmath-research-loop1.3.0 CODING_LOOP.md C9, THEORY_LOOP.md R6, POLICY_INTEGRATION.md; mathbox proof-audit. No recursive delegation, Git mutation, publication, backup or deletion was performed by this reviewer.
