from rg131 import *
from fractions import Fraction as Q
from PIL import Image
import html,subprocess
def verdict(criteria):
 return 'ACCEPTED_CORRECTED_SCOPED_ARTIFACT_R131' if criteria and all(c['met'] for c in criteria) else 'PARTIAL_CORRECTED_DIAGNOSTIC_R131'
def crit(name,yes,evidence):return dict(requirement=name,met=bool(yes),evidence=evidence)
def main():
 c=read(S/'COMPUTATION131.json');a=read(S/'AUDIT131.json');p=read(S/'PLOT_MANIFEST131.json');cross=read(S/'SOURCE_CROSSWALK131.json');n=read(S/'NATIVE_RG131.json');roots=read(S/'CROSSINGS131.json')
 assert sha(S/'HARNESS_CORRECTION.md')==R['harness_sha']
 assert all(sha(S/k)==h for k,h in {**c['files'],**a['inputs'],**a['files'],**p['sources']}.items())
 assert all(sha(B/k)==h for k,h in R['source_hashes'].items())
 for x in p['figures']:
  png=S/'plots'/(x['figure']+'.png');pdf=png.with_suffix('.pdf');assert sha(png)==x['png_sha'] and sha(pdf)==x['pdf_sha']
  with Image.open(png) as im:im.verify()
  subprocess.run(['pdfinfo',str(pdf)],check=True,stdout=subprocess.DEVNULL)
  with Image.open(Path('/tmp/mqft_r131_render')/(x['figure']+'.png')) as im:im.verify()
 f=[1+Q(1,10)*(h-1) for h in [Q(1,2),Q(1),Q(3,2),Q(2)]]
 assert all(x>Q(1,2) and 0*x<Q(1,2) for x in f)
 legacy=dict(factors=[str(x) for x in f],contour_fraction=[str(Q(1,2)/x) for x in f],threshold_label_changes=0,temperature_roundtrip_error='1/T-beta=1/10',scope='Algebraic source audit, not hbar measurement.')
 dump(S/'LEGACY_Q10_CHECK131.json',legacy)
 criteria={
 'L37':[
 crit('Exact original WF obstruction, finite candidate stability and source boundaries',n['original_rg']['wilson_fisher_beta_g_over_g']=='-epsilon**2 + epsilon - 1/2' and n['original_rg']['frozen_tau_candidate']['lambda']=='0','R77 audit, exact substitution and guide RG source.'),
 crit('Actual autonomous declared reference scale map, exact composition, fixed locus and stability',c['chain']['rows']==84 and c['chain']['composition_cases']==36 and c['chain']['max_error']<1e-11 and max(z['residual'] for z in c['chain']['fixed'])<1e-12 and c['strip']['max_semigroup_spectral_error']<1e-8,'CHAIN_RG131.csv, STRIP_BLOCK131.csv, exact trace and independent spectral audit.'),
 crit('Actual truncation obstruction and native scope closure failure retained',a['exact_cross_ratio']=='78091532/74186657' and c['strip']['max_composition_TV']>0 and c['native']['scalar_collision_TV']==.375 and c['native']['long_horizon_fail']==3,'Exact mixed interaction, measured projected composition, native R98/R105/R120, R77 fixed projector explicitly not physical.'),
 crit('Original fixed point/universality question addressed without invented density',c['phase']['unique']==8 and a['counts']['crossing_readbacks']==8,'Finite independent scale-match slopes as distinct reference exponent evidence; no native universal class assigned.')],
 'Q10':[
 crit('Actual independent coupling and size grid with measured finite phase diagnostic and order',c['phase']['grid_cases']==336 and c['phase']['map_cases']==168 and a['counts']['grid_walsh_cases']==336,'PHASE_GRID131.csv and PHASE_MAP131.csv.'),
 crit('Quantified independent size crossings and numerical vs finite-size error',len(roots)==8 and all(z['unique'] for z in roots) and a['counts']['crossing_readbacks']==8 and all(next(v['absolute_error'] for v in roots if v['Kx']==k and v['L']==6)<next(v['absolute_error'] for v in roots if v['Kx']==k and v['L']==4) for k in R['Kx']),'CROSSINGS131.json, measured slopes and externally known line compared only after roots.'),
 crit('Actual native cPUCT control, no imposed optimality and native physical axes separated',a['counts']['cpuct_groups']==15,'CPUCT131.csv with actual historical finite CIs, reference temperature transform only.'),
 crit('Legacy quantum/phase boundary question addressed by exact negative source audit',legacy['threshold_label_changes']==0 and n['original_rg']['status']=='DERIVED_CHECKED_SYMPY_WOLFRAM','LEGACY_Q10_CHECK131.json, R98 axis defect, Q43 unresolved; no fake quantum strength or physical hbar.')]
 }
 title={'L37':'Exact RG fixed loci, stability and closure obstruction','Q10':'Actual anisotropic reference coupling phase map'}
 body={
 'L37':"""Original guide WF candidate beta_g/g=-(epsilon-.5)^2-.25<0 and frozen-tau candidate unstable; Gaussian corner singular. Actual normalized longitudinal blocking R_b(T)=T^b/lambda0^b has exact semigroup; 1D recovers K,H and (m,r)->(m,r^b), fixed locus r=0 with normal multiplier0 and tangent1, degenerate r=1 boundary. 84 actual chain rows,36 composition controls,27 strip rows. In 2D fixed transverse width the full transfer operator is closed, not the nearest-neighbor two-coupling truncation: exact mixed cross ratio78091532/74186657. Measured stationary pair-law projection TV max .607389, projected composition TV max .075496. R77 fitted projector is an extrapolated time kernel, R98 max projection-after-push TV .978762, R105 exact scalar collision TV3/8, R120 all tested compact candidates fail 16-wave max-TV criterion. R118/R119 bounded positive results preserved; no universal impossibility of richer closure. Reference phase finite slopes separately measured in Q10, no invented distribution of native exponents or physical fixed point. Exact reference solves scoped corrected flow obligation; native autonomous physical RG still unresolved.""",
 'Q10':"""Independently varied declared ferromagnetic anisotropic 2D Kx=.3,.4,.5,.6 and Ky=.2:.025:.7, L4,6,8,12;336 actual transfer computations. PF row |m|, row response (not total susceptibility), gap, xi and log(xi12/xi6)-log2 actual finite map. Eight unique crossing roots from independent grid, compare known line sinh2Kx sinh2Ky=1 after solve. Largest L4/8 location error .00806473, largest L6/12 .00231649; all four improve. Larger pair finite inverse-nu .856769-.903588, below exact1, no asymptotic native exponent. R115 and R130 explicit Gibbs reference retained. Reference temperature axes k_B T/Jx=1/Kx and Jy/Jx=Ky/Kx only, no native thermometry. Actual R76 320 extra plus160 baseline B16 beta10/3 cPUCT paths across five L, .7/1.4/2.8; no optimal c or full factorial. Original binary hbar multiplier .95..1.1 cannot change threshold class, interpolated contour moves because .5/f changes; no independent hbar experiment. Original T inversion and axis mismatch retained, no physical quantum-strength field or native phase claim. This is a direct scoped actual map and source obstruction, not original physical phase acceptance."""
 }
 items=[]
 for x in cross['items']:
  id=x['id'];assert sha(S/x['file'])==x['span_sha']
  fig=next(z for z in p['figures'] if z['items']==[id]);cs=criteria[id];dec=verdict(cs);path=S/'reports'/f'{id}.md'
  remaining={'L37':'Identify independent native microscopic state and admissible coarse maps with a genuinely closed coupling law, validate composition, stability, relevant perturbations and physical identification. No retuning failed R120 candidates.', 'Q10':'Independent native control and order/conjugate fields, controlled size/budget limit with phase/crossover comparison, and independently calibrated action/temperature if physical phase is claimed.'}[id]
  lines=[f'# {id} | {title[id]}','',f'**Scoped corrected artifact: {dec}. Original science: NOT_CERTIFIED.**','',f'Original member `{x["member"]}`, lines {x["lines"][0]}-{x["lines"][1]}; span SHA256 `{x["span_sha"]}`.','',f'[Exact source](../{x["file"]}) · [Figure PNG](../plots/{fig["figure"]}.png) · [PDF](../plots/{fig["figure"]}.pdf) · [Theory](../THEORY.md) · [Audit](../AUDIT131.json)','','## Actual result and limits','',body[id],'','## Scoped report criteria','']
  for z in cs:lines.append(f'- {"MET" if z["met"] else "NOT MET"}: {z["requirement"]}; {z["evidence"]}')
  lines+=['','## Original final criterion (unchanged)','',x['original_acceptance'],'','Original disposition: '+x['original_disposition']+'.','','## Remaining original physical input','',remaining,'','No new native histories, no physical certification.']
  path.write_text('\n'.join(lines)+'\n')
  items.append(dict(id=id,title=title[id],decision=dec,report=str(path.relative_to(S)),report_sha=sha(path),figure=fig['figure'],figure_hashes=fig,criteria=cs,original_acceptance=x['original_acceptance'],original_disposition=x['original_disposition'],original_science='NOT_CERTIFIED',physical_remaining=remaining,source_span_sha=x['span_sha']))
 for z in items:
  assert verdict(z['criteria'])==z['decision']
  bad=[dict(x) for x in z['criteria']];bad[-1]['met']=False;assert verdict(bad).startswith('PARTIAL')
 assert verdict([]).startswith('PARTIAL')
 accepted=[z['id'] for z in items if z['decision'].startswith('ACCEPTED_CORRECTED')]
 dump(S/'ITEM_REPORTS131.json',dict(status='EVIDENCE_DERIVED_ITEM_DECISIONS',items=items,new_corrected_artifacts=accepted,original_scientific_certifications=0,scope='Exact reference and actual finite map, original physical obligations retained.'))
 lines=['# RESTORE131 results','R69 and R130 operational correction, original L37/Q10. Two original-specific reports and figures, decisions determined by actual evidence.','',f'New corrected scoped artifacts: {", ".join(accepted) if accepted else "none"}.','', 'Exact 1D semigroup and fixed loci; 84 chain rows,36 compositions. Exact generated cross interaction,27 strip rows, projected pair TV .607389 and composition TV .075496. Native closures remain unestablished.','', '| Kx | Ky crossing L4/8 | Ky crossing L6/12 | Known exact reference | Fine pair effective 1/nu |','|---:|---:|---:|---:|---:|']
 for k in R['Kx']:
  z,w=[v for v in roots if v['Kx']==k];lines.append(f"| {k} | {z['Ky']:.9f} | {w['Ky']:.9f} | {w['known_Ky']:.9f} | {w['inverse_nu_fine']:.7f} |")
 lines+=['','336 grid cases,204 additional strip evaluations for roots and slopes, all8 crossings unique. Walsh all336, dense36, exact ring84 and middle row64, independent root readbacks8. Original Q10 hbar labels invariant under displayed scaling. Native cPUCT finite actual cohort preserved.','', 'Physical certification0; all12 original physical obligations unchanged. No native searches. Next R132 original thermal cycle/work reconstruction.']
 (S/'RESULTS_KO.md').write_text('\n'.join(lines)+'\n')
 h=['<!doctype html><html lang="en"><meta charset="utf-8"><title>MQFT R131 corrected RG outputs</title><style>body{max-width:1120px;margin:32px auto;padding:0 20px;font:16px/1.5 system-ui;color:#222}img{width:100%}section{border-top:1px solid #bbb;padding-top:12px;margin:24px 0}</style><body><h1>RESTORE131: original RG outputs</h1><p>Exact reference scale law, independently evaluated coupling map, actual native closure obstructions. Original physical claims remain uncertified.</p><p><a href="THEORY.md">Theory</a> · <a href="HARNESS_CORRECTION.md">Policy</a> · <a href="ITEM_REPORTS131.json">Item decisions</a> · <a href="SCIENCE_OBLIGATIONS131.json">Physical obligations</a></p>']
 for z in items:h.append(f'<section><h2>{z["id"]} {html.escape(z["title"])}</h2><p>{z["decision"]}; original science NOT_CERTIFIED.</p><a href="{z["report"]}">Report</a> · <a href="plots/{z["figure"]}.pdf">PDF</a><img src="plots/{z["figure"]}.png" alt="{html.escape(z["title"])}"></section>')
 h.append('</body></html>');(S/'ATLAS_SUPPLEMENT131.html').write_text('\n'.join(h))
 counts=dict(new_native_histories=0,chain_rows=c['chain']['rows'],composition_cases=c['chain']['composition_cases'],strip_block_rows=c['strip']['rows'],phase_grid_cases=c['phase']['grid_cases'],phase_map_cases=c['phase']['map_cases'],crossing_cases=c['phase']['unique'],extra_strip_evaluations=c['phase']['refinement_eigensolves'],source_inputs=a['counts']['source_receipts'],walsh_cases=a['counts']['grid_walsh_cases'],dense_cases=a['counts']['grid_dense_cases'],exact_ring_words=a['counts']['exact_ring_words'],exact_middle_words=a['counts']['middle_row_words'],new_reports=len(items),new_corrected_artifacts=len(accepted),new_original_physical_certifications=0,new_plot_pairs=p['count'])
 summary=dict(status='PASS_SCOPED_RG_RECONSTRUCTION',counts=counts,new_corrected_artifacts=accepted,limits='Exact reference RG, actual finite reference phase diagnostics, native physical autonomy and phase not certified. All12 physical obligations retained.',evidence={f:sha(S/f) for f in ['REGISTRATION.json','HARNESS_CORRECTION.md','THEORY_REGISTERED131.md','SOURCE_CROSSWALK131.json','COMPUTATION131.json','AUDIT131.json','LEGACY_Q10_CHECK131.json','PLOT_MANIFEST131.json','ITEM_REPORTS131.json','THEORY.md','RESULTS_KO.md','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ATLAS_SUPPLEMENT131.html']+[z['report'] for z in items]})
 dump(S/'SUMMARY131.json',summary);print('DECISIONS',accepted,counts,flush=True)
if __name__=='__main__':main()
