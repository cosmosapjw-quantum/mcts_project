"""Final editorial integration; no scientific recomputation."""
from pathlib import Path
import json
S=Path(__file__).resolve().parent
for name in ('THEORY.md','RESULTS_KO.md'):
 p=S/name
 p.write_text(p.read_text().replace(chr(92)+chr(96),chr(96)))
p=S/'THEORY.md';t=p.read_text()
t=t.replace('A backup mark q has algorithmic score units. The selector beta has inverse-score units,','A backup mark q has algorithmic score units. The selector beta is nonnegative and has inverse-score units,')
t=t.replace('where c_sel is fixed and bounded, pi is normalized and nonnegative,','where c_sel is fixed, nonnegative and bounded, pi is normalized and nonnegative,')
t=t.replace('The ensemble identities E M=0 and E M²=E A do not demand exact equality in a finite sample.','The ensemble identities E M=0 and E M²=E A do not demand exact equality in a finite sample. In the L21,beta0 cohort, the stored block statistic M²-A is -48.5679364 +/-8.6289968 SE; its nominal pointwise interval excludes zero. This observed second-moment discrepancy is retained and not certified as an empirical moment match.')
p.write_text(t)
p=S/'RESULTS_KO.md';t=p.read_text()
old='다음 계산의 핵심은 **실제 mark 이질성과 prior 집중을 포함한 미래 discovery law**이다. 양·음의 mark sector와 평균값 갱신을 명시한 축약 state를 구성하고, 관측한 \\(r_{\\rm eff}\\)를 매번 대입하는 방식과 구별하여 다음 wave 및 여러 wave를 예측해야 한다. whole-history held-out 검증에서 \\(K\\)-only baseline과 비교하고, 어떤 state 정보가 실제로 필요한지 판정하는 것이 현재 결과에 직접 이어지는 최소 작업이다. 새 크기 격자만 더 돌리거나 또 다른 Ising reference를 계산하는 것만으로는 이 의무가 해결되지 않는다.'
new='다음 계산의 핵심은 **실제 mark 이질성과 prior 집중을 포함한 미래 discovery law**이다. [NEXT_DYNAMICS.md](NEXT_DYNAMICS.md)에 따라 첫 bridge는 action별 실제 prior와 정확한 root update를 유지하고, 미래 return의 조건부 law만 명시적으로 근사한다. 완결 clock 16/64에서 1·2·4 wave를 예측하며 같은 prefix의 frozen-state continuation과 비교한다. core 0–3으로 모형을 고정하고 4–7을 fit에서 제외한 검증에 사용한다. 이 자료의 집계는 이미 R122에서 보았으므로 새로 취득한 prospective 검증이라고 부르지 않는다. 관측한 미래 \\(r_{\\rm eff}\\), Q 또는 return을 예측에 대입하지 않는다. 예측 draw 수의 0.05를 오차 목표로 두고 beta·horizon별 proper-score 개선도 따로 판정한다. 한 후보와 baseline을 검증한 뒤 실패 원인을 보존하고 멈춘다.'
assert old in t
p.write_text(t.replace(old,new))
p=S/'DRIFT_WATCHDOG.md';t=p.read_text()
needle='| Audit growth |'
row='| Native empirical moment | L21,beta0 has M²-A = -48.5679364 +/-8.6289968 block SE; its nominal pointwise interval excludes zero. | Exact conditional formulas do not establish that every finite native sample moment agrees with its ensemble identity. | Preserve this second-moment discrepancy in the data, summary and results. Claim87 admits exact conditional computations and finite transfer diagnostics, not all-moment empirical agreement; small-cohort uncertainty is not silently treated as a general statistical guarantee. |\n'
assert needle in t
p.write_text(t.replace(needle,row+needle))
p=S/'SUMMARY122.json';q=json.loads(p.read_text())
n=json.loads((S/'NATIVE122.json').read_text())
g=next(g for g in n['groups'] if g['L']==21 and g['beta_index']==0)
q['preserved_empirical_discrepancy']=dict(condition=dict(L=21,n=415,beta=0),statistic='M^2 - predictable_bracket',
 mean=g['metrics']['martingale_square_minus_bracket']['mean'],
 geometry_block_se=g['metrics']['martingale_square_minus_bracket']['geometry_block_se'],
 disposition='Nominal pointwise t7 interval excludes zero. Preserved finite-cohort second-moment discrepancy; no empirical all-moment PASS or new physical claim. Independent review verifies conditional identities and implementation, not population calibration.')
p.write_text(json.dumps(q,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
print('Final documentation integrated; finite-cohort discrepancy preserved and R123 aligned to NEXT_DYNAMICS.md.')
