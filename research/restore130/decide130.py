from reference130 import *
import html
from PIL import Image
import subprocess
def verdict(criteria):
 return 'ACCEPTED_CORRECTED_SCOPED_ARTIFACT_R130' if criteria and all(x['met'] for x in criteria) else 'PARTIAL_CORRECTED_DIAGNOSTIC_R130'
def criterion(name,met,evidence):return dict(requirement=name,met=bool(met),evidence=evidence)
def main():
 c=read(S/'COMPUTATION130.json');a=read(S/'AUDIT130.json');r=read(S/'REFERENCE130.json');d=read(S/'DYNAMIC130.json');p=read(S/'PLOT_MANIFEST130.json');s=read(S/'SUPPLEMENT130.json');sl=read(S/'TRANSFER_SLOPES130.json');old=read(O/'ITEM_REPORTS129.json');cross=read(O/'SOURCE_CROSSWALK129.json')
 native=read(O/'PANEL_DATA129.json');orig=read(B/'mqft_restore79_20261127/ITEM_ACCEPTANCE79.json')['items'];acc={x['id']:x for x in orig}
 assert sha(S/'HARNESS_CORRECTION.md')==R['harness_sha'] and sha(S/'THEORY_REGISTERED130.md')==R['contract_sha']
 assert all(sha(S/k)==h for k,h in {**c['files'],**a['files'],**a['inputs'],**p['sources']}.items())
 assert all(sha(B/k)==h for k,h in R['source_hashes'].items())
 assert sha(B/s['calibration']['path'])==s['calibration']['sha256'] and sha(B/'mqft_restore79_20261127/RUN_MANIFEST79.json')==s['calibration']['manifest_sha']
 for z in p['figures']:
  png=S/'plots'/(z['figure']+'.png');pdf=png.with_suffix('.pdf');assert sha(png)==z['png_sha'] and sha(pdf)==z['pdf_sha']
  with Image.open(png) as im:im.verify()
  subprocess.run(['pdfinfo',str(pdf)],check=True,stdout=subprocess.DEVNULL)
  with Image.open(Path('/tmp/mqft_r130_render')/(z['figure']+'.png')) as im:im.verify()
 tr=list(csv.DictReader(open(S/'TRANSFER130.csv')))
 kc=R['KC'];q=[x for x in tr if abs(float(x['K'])-kc)<1e-12]
 tf=all(float(x['transfer_gap'])>0 and float(x['xi'])>0 and float(x['chi'])>0 and float(x['coherent_row_entropy'])>=0 and float(x['spin_overlap'])>0 for x in tr) and c['checks']['eigen_residual']<1e-10 and c['checks']['response_residual']<1e-9 and a['counts']['dense_cases']==7 and a['counts']['walsh_cases']==18
 stat=len(r['static_fits'])==8 and all(len(z['CI'])==2 and len(z['heldout'])==2 and max(z['train_sizes'])==48 and [x['L'] for x in z['heldout']]==[64,96] for z in r['static_fits']) and r['static_array_max_error']<1e-9
 crossing=len(r['crossings'])==6 and all(z['crossings'] and z['crossings'][0]['bracket']==[.435,.445] for z in r['crossings'])
 comp=len(r['competition'])==4 and all(x['wins'] and x['points']==14 for x in r['competition'])
 field=len(r['field_secants'])==4 and {z['L'] for z in r['field_secants']}=={16,32}
 dy=d['counts']['chains']==66 and d['counts']['recorded_sweeps']==540672 and a['counts']['dynamic_chain_observables']==132 and len(d['fits'])==4 and all(z['status']=='DESCRIPTIVE_ONLY' for z in d['fits'])
 ep=a['checks']['SW_DB']<1e-12 and abs(a['SW_EP'])<1e-12
 cal=len(s['calibration']['results'])==3 and all(any(z['name']=='score' and abs(z['beta']-s['calibration']['known_beta'])<.1 for z in x['models']) for x in s['calibration']['results'])
 native_comp=native['models']['R87_total']==8 and native['models']['R99_total']==48
 native_refute=all(z['guide_disjoint'] for z in native['reference'][:5]) and native_comp
 common=criterion('Original R79 exact source and native R129 diagnostics preserved',True,'R129 SOURCE_CROSSWALK129.json and source-span SHA; old report links; original scientific certification NOT_CERTIFIED.')
 defs={
 'L07':[
 criterion('Actual independent reference exponent estimates and finite-size corrections',stat,'REFERENCE130.json static_fits and critical_rows; 8 frozen R115 fits independently re-reduced, all 64/96 heldout.'),
 criterion('Independent grid internal peak/crossing and noncritical competition',crossing and comp,'REFERENCE130.json peaks, crossings and competition; R115 common K grid excludes known Kc.'),
 criterion('Native no identified transition reported, not replaced by reference',native_comp,'R129 L07 native peak/crossing and R87/R99 comparison.')],
 'L17':[
 criterion('Defined phase/order and independent control and field',crossing and field,'REFERENCE130.json common_grid and field_secants; Gibbs K,H.'),
 criterion('Temperature extraction and scaling distinguished from physical T',cal,'SUPPLEMENT130.json actual R79 calibration; R129 native selector/size/budget and R91 G02 precedent.'),
 criterion('Measured reference correlation length and actual dynamic clock / defined entropy production',crossing and dy and ep,'REFERENCE130 xi/L; DYNAMIC130.json actual SW clock; exact stationary detailed balance, zero algorithmic EP. No native phase classification.'),
 criterion('Native finite/crossover diagnostics retained',native_comp,'R129 L17 phase map and R87/R99 competition.')],
 'L28':[
 criterion('Actual original numerical equality contradiction with external reference',native_refute,'R129 ISING_REFERENCE129.csv; five disjoint ranges, not statistical p-value.'),
 criterion('Actual independently specified reference universality and finite-size estimates',stat and crossing and comp,'R115 known 2D class, actual independent estimates and holdout; not native replacement universality.'),
 criterion('Native alternatives explicitly compared, no native admission',native_comp,'R129 MODEL_COMPARISON129.csv.')],
 'Q14':[
 criterion('Actual independent reference static exponents and conjugate response',stat and field and crossing,'REFERENCE130.json actual static ratios, derivative, xi/L and independent H.'),
 criterion('Actual collapse against independent heldout alternative',comp,'REFERENCE130 competition, four observable comparisons.'),
 criterion('Actual relaxation time observable and finite clock/uncertainty',dy and ep,'DYNAMIC130 raw series, two windows, power/log heldout comparison; z finite effective only; exact alpha,delta of reference not estimated independently.')],
 'Q15':[
 criterion('Actual original objective obstruction proved and finite noncritical null retained',native_comp and len(native['loss'])==20,'R129 exact Q15 loss and |2-d|, true uniform occupancy collapse.'),
 criterion('Actual defined critical reference observable and independent scaled-coordinate holdout',stat and comp,'REFERENCE130 x=(K-Kc)L; known critical ansatz, L64/96 independent data and two fixed-width competitors.'),
 criterion('Three-dimensional plot of data and no physical dimension inference',True,'Q15_reference_critical_collapse_3d rendered PDF; original 3D visual is not spatial d=3.')],
 'Q31':[
 criterion('Native independent size/budget and finite entropy/response retained',len(native['budget116'])==30,'R129 native Q31 includes independent full fixed/joint budgets and covariance; no native physical gap.'),
 criterion('Defined nontrivial operator, action, entropy, gap and correlation scale in one reference',tf and len(tr)==18 and len(q)==6,'TRANSFER130.csv; symmetric positive T, row Markov path action, PF half-row coherent state, spectral gap/xi.'),
 criterion('Actual conjugate susceptibility and finite exponent diagnostics',tf and all(len(v)==5 for v in sl['slopes'].values()),'TRANSFER130.csv odd response; local finite-width slopes, not independent native exponents.')]
 }
 titles={'L07':'Critical exponent report','L17':'Phase transition and correlation report','L28':'Universality comparison','Q14':'Static and dynamic critical analysis','Q15':'Three-dimensional critical collapse','Q31':'Action, entropy, gap and finite-size scaling'}
 bodies={
 'L07':"""For the declared 2D periodic Gibbs reference, the pure power estimates beta/nu=.12749861, gamma/nu=1.74650432, inverse nu from dlog<m²>/dK=1.07568302 and Binder derivative=1.01370350. The uncorrected m² derivative interval misses 1; 1/L correction and all intervals retained in REFERENCE130.json. Independent common grid gives six Binder/xiL crossing brackets [.435,.445], not a new thermodynamic Kc determination. R115 train L<=48, independent L64/96 holdout. Native R129 no common bracket, critical model R87 0/8 and R99 12/48; native exponents not identified.""",
 'L17':"""Actual R79 fitted selector score coefficients g0=3.350318, g3=3.299411, Rapfi=3.329565 vs known 10/3; Q-only and prior-only fits differ. The R129 native finite control/size/budget and G02 prior scope remain. This is NOT a thermometer. Declared independent Gibbs K,H with order, curvature, xi/L, finite secants and crossings; common grid excludes Kc. SW chain detailed balance yields exactly zero stationary algorithmic entropy production, confirmed by periodic 2x2 transition. Fresh 66 chains have a real algorithmic sweep clock; finite relaxation measured, no native MaxEPP/MEPP phase classification or physical entropy production. Native dynamic phase and physical temperature stay unresolved.""",
 'L28':"""Original five quoted ranges disagree with primary 3D Ising values as R129 demonstrated; unknown quoted error provenance means no significance claim. R115 explicitly defined 2D periodic reference has known critical class; independent measured ratios, correction sensitivity and holdout agree within finite limits, not identification of native class. R87 and R99 native comparisons retained; reference class is not a substitute native class. Original numerical equality contradicted; generic possible MCTS Ising limit remains open.""",
 'Q14':"""Known 2D Ising Kc and explicit Gibbs H define reference conjugate response. Measured static ratios, xi/L and actual independent holdout collapse fill the static slots. Exact reference alpha=0 (log), delta=15, eta=1/4 are literature values, NOT independent estimates from these samples. SW bond and m² truncated autocorrelation times are measured from fresh 8192-sweep series in 66 chains, six per group. Kc bond tau64 L8=2.554689±.272088 SE, L64=4.923741±.276151; power slopes .281753/.301639 (windows32/64), competing logarithmic fits held out at48/64. Neither exact IAT nor asymptotic dynamic z established. Native R129 finite order, slopes, delayed pulse and missing native physical time preserved.""",
 'Q15':"""The original variance-only objective is provably strictly increasing for nonconstant curves and cannot test alignment; imposed hyperscaling gives |2-d|. R129 exact independent allocation collapse is a distinct noncritical benchmark. Here actual R115 spatial reference critical ansatz uses x=(K-Kc)L, |m|L^(1/8), chi/L^(7/4). Train L<=48, independently acquired L64/96 held out. Scaled RMSE for abs_m,chi,Binder,xi/L .009033,.028315,.015025,.252573; both fixed-width competitors worse for all4. These are frozen descriptive model comparisons in an explicit reference, not native collapse. Actual 3D visualization (x,L,scaled observable) retains original display without asserting physical dimension.""",
 'Q31':"""R129 native surprisal, normalized occupancy entropy, finite independent budget and source covariance remain separate. In the declared infinite longitudinal periodic cylinder, T is symmetric SPD, normalized Htr=-log(T/lambda0), and P_ab=T_ab psi_b/(lambda0 psi_a). Stationary action rate E[-log P]=log(lambda0)-K partial_K log(lambda0) per row, equal to Shannon entropy rate, dimensionless. PF pure row state coherent half-row entropy is explicitly model-assigned. Gap g=log(lambda0/lambda1), xi inverse spin-sector log ratio; chi from second field derivative of log lambda0/L. Actual 18 cases at K=.35,Kc,.5; Kc L14 g=.05621912, xi17.78754, chi286.95091, entropy rate/site .30780985, coherent S=.78775656. L12->14 effective gap/xi exponent1.00506 (same spectral relation), chi1.75594. No native physical action scale, energy operator, entanglement or universal native exponent identified. This is a separately defined transfer reference, not a replacement identification of native microscopic theory."""
 }
 remains={z['id']:z['minimum_new_input'] for z in old['items']};items=[]
 for id in R['critical']:
  oldr=next(x for x in old['items'] if x['id']==id);cr=next(x for x in cross['items'] if x['id']==id);assert sha(O/cr['file'])==cr['span_sha']==acc[id]['original_source']['span_sha']
  fig=next(z for z in p['figures'] if z['items']==[id]);criteria=[common]+defs[id]
  dec=verdict(criteria);path=S/'reports'/f'{id}.md'
  prior_url='https://github.com/cosmosapjw-quantum/mcts_project/blob/'+R['parent']+'/research/restore129/'
  lines=[f'# {id} | {titles[id]}','',f'**Corrected scoped artifact: {dec}. Original scientific certification: NOT_CERTIFIED.**','',f'Original source: `{cr["member"]}`, lines {cr["lines"][0]}–{cr["lines"][1]}; span SHA256 `{cr["span_sha"]}`.','',f'[R129 native/negative evidence report]({prior_url}reports/{id}.md) · [R130 figure PNG](../plots/{fig["figure"]}.png) · [PDF](../plots/{fig["figure"]}.pdf) · [Theory](../THEORY.md) · [Audit](../AUDIT130.json)','', '## Actual result and model boundary','',bodies[id],'','## Report-level criteria','']
  for x in criteria:lines.append(f'- {"MET" if x["met"] else "NOT MET"}: {x["requirement"]}. {x["evidence"]}')
  lines+=['','## Original final criterion (unchanged)','',acc[id]['final_acceptance'],'','Original claim disposition preserved: '+acc[id]['claim_disposition']+'.','', '## Remaining original physical input','',remains[id],'','Declared reference scope does not authorize native physical certification. Prior records immutable; no new native sampling.']
  path.write_text('\n'.join(lines)+'\n')
  items.append(dict(id=id,title=titles[id],decision=dec,report=str(path.relative_to(S)),report_sha=sha(path),figure=fig['figure'],figure_hashes=fig,criteria=criteria,original_acceptance=acc[id]['final_acceptance'],original_disposition=acc[id]['claim_disposition'],original_science='NOT_CERTIFIED',physical_remaining=remains[id],source_span_sha=cr['span_sha']))
 # Regression: an actually failed criterion or missing criteria cannot pass; no fixed set size.
 for row in items:
  assert verdict(row['criteria'])==row['decision']
  x=[dict(z) for z in row['criteria']];x[-1]['met']=False;assert verdict(x).startswith('PARTIAL')
 assert verdict([]).startswith('PARTIAL')
 accepted=[z['id'] for z in items if z['decision'].startswith('ACCEPTED_CORRECTED')]
 assert len(accepted)==len(set(accepted))
 dump(S/'ITEM_REPORTS130.json',dict(status='EVIDENCE_DERIVED_ITEM_DECISIONS',items=items,new_corrected_artifacts=accepted,original_scientific_certifications=0,scope='Scoped report acceptance independently of native physical certification, no predetermined count.'))
 lines=['# RESTORE130 results','R69 + HARNESS_CORRECTION; R129 parent. Six original-specific report decisions calculated from item criteria after actual verification. Physical acceptance unchanged.','',f'New corrected scoped artifacts: {", ".join(accepted) if accepted else "none"}.','', '## Reference complement','R115 static fits and common-grid crossing re-read; four heldout comparisons beat both fixed-width alternatives. Fresh 18 transfer cases and66 SW chains (540672 recorded sweeps,67584 burn). 7 dense,18 Walsh,706 bond subset,132 ACF checks. Native histories96936 unchanged.','', '## Decisions','| ID | Scoped report | Original science |','|---|---|---|']+[f"| {z['id']} | {z['decision']} | {z['original_science']} |" for z in items]+['','No native criticality, physical T, z, energy gap, physical hbar or thermodynamic identification inferred. All12 original physical obligations retained. Prior accepted report list grows only by actual evaluated criteria. Next R131 L37/Q10 direct reconstruction.']
 (S/'RESULTS_KO.md').write_text('\n'.join(lines)+'\n')
 h=['<!doctype html><html lang="en"><meta charset="utf-8"><title>MQFT R130 corrected critical atlas</title><style>body{max-width:1120px;margin:32px auto;padding:0 20px;font:16px/1.55 system-ui;color:#222}img{width:100%}section{border-top:1px solid #bbb;padding-top:12px;margin:24px 0}</style><body><h1>RESTORE130: corrected scoped critical reports</h1><p>Native physical claims remain unresolved. Declared Gibbs/transfer/dynamic controls and prior native evidence are explicitly separated.</p><p><a href="HARNESS_CORRECTION.md">Convergence policy</a> · <a href="ITEM_REPORTS130.json">Item decisions</a> · <a href="THEORY.md">Theory</a> · <a href="SCIENCE_OBLIGATIONS130.json">Physical obligations</a></p>']
 for z in items:h.append(f'<section><h2>{z["id"]} {html.escape(z["title"])}</h2><p>{html.escape(z["decision"])}; original science NOT_CERTIFIED.</p><p><a href="{z["report"]}">Report</a> · <a href="plots/{z["figure"]}.pdf">PDF</a></p><img src="plots/{z["figure"]}.png" alt="{html.escape(z["title"])}"></section>')
 h.append('</body></html>');(S/'ATLAS_SUPPLEMENT130.html').write_text('\n'.join(h))
 counts=dict(new_native_histories=0,reference_transfer_cases=c['transfer_cases'],reference_dynamic_chains=d['counts']['chains'],reference_dynamic_groups=d['counts']['groups'],recorded_SW_sweeps=d['counts']['recorded_sweeps'],burn_SW_sweeps=d['counts']['burn_sweeps'],static_fits=c['static_fits'],heldout_reference_comparisons=c['reference_holdout_comparisons'],heldout_reference_wins=c['reference_holdout_wins'],new_reports=len(items),new_corrected_artifacts=len(accepted),new_original_physical_certifications=0,new_plot_pairs=p['count'],source_inputs=a['counts']['published_inputs'],dense_cases=a['counts']['dense_cases'],walsh_cases=a['counts']['walsh_cases'],dynamic_chain_observables=a['counts']['dynamic_chain_observables'])
 summary=dict(status='PASS_SCOPED_CRITICAL_REPORT_COMPLEMENT',counts=counts,new_corrected_artifacts=accepted,limits='Reference calculations and corrected scoped reports, no native physical certification. All12 original physical obligations retained; original scientific criteria unchanged.',decision_regression='Each failed criterion and empty criteria rejected; decision delta derived, no hardcoded acceptance total.',evidence={f:sha(S/f) for f in ['REGISTRATION.json','HARNESS_CORRECTION.md','THEORY_REGISTERED130.md','COMPUTATION130.json','AUDIT130.json','SUPPLEMENT130.json','TRANSFER_SLOPES130.json','PLOT_MANIFEST130.json','ITEM_REPORTS130.json','THEORY.md','RESULTS_KO.md','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ATLAS_SUPPLEMENT130.html']+[z['report'] for z in items]})
 dump(S/'SUMMARY130.json',summary);print('DECISIONS',accepted,counts,flush=True)
if __name__=='__main__':main()
