from common115 import *
import html,csv
from html.parser import HTMLParser
O=B/'mqft_restore109_20261129';R=B/'mqft_restore114_20261129'
orig=read(S/'ORIGINAL_SOURCE115.json');m=read(S/'PLOT_MANIFEST115.json');s=read(S/'SUMMARY115.json');a=read(O/'deliverable/tables/ITEMS109.json')['items'];qm={r['id']:r for r in csv.DictReader((R/'QUALITY_MATRIX114.csv').open())}
url='https://github.com/cosmosapjw-quantum/mcts_project/blob/fecfb0033d3423639420fef5f1660b84420a6010/research/restore109/deliverable/'
prevurl='https://github.com/cosmosapjw-quantum/mcts_project/blob/ea7c5e79126d59828f7a4ca56beeb9cbd1faa1ff/research/restore114/'
ids=sorted({k for f in m['figures'] for k in f['ids']});accepted=['Q02','Q30']
scopes={
'Q02':'Actual independent spatial coupling/source and size controls, exact native frozen-wave tilt and Poissonized K0 bridge, declared spatial Gibbs order/response/capacity and periodic reference correlation length and peaks. Reference criticality is not native phase or calibrated physical temperature.',
'Q30':'Actual critical finite-size collapse of explicit uniform periodic Gibbs special case, pre-specified scaling variable, independent L64/96 holdout and two fixed-width competitors, exact native-field bridge and contrasting native fixed-width limit. No claim of native adaptive critical collapse.'}
criteria={
'Q02':[('Independent L and control','Common K grid on L12/24/48/96 excluding Kc; independent H controls L16/32; 120 actual native-field contexts, all L13..21.'),('Order, response, capacity','Actual cluster-chain samples, exact Gibbs derivatives and independent small enumeration; dimensionless K and H; no inferred native T.'),('Correlation length and peaks with controlled limit','Periodic uniform reference xi2nd, common-grid Binder and xi crossings, sampled capacity and chi_abs peaks; exact 2D limit from literature; open native graphs not assigned physical xi.'),('Native correspondence and falsification','Actual 800 frozen p fields and exact K0 Poissonized occupancy; finite-wave local interaction dilute limit, Jensen bias and native-field response mismatch.')],
'Q30':[('Defined critical microscopic law','Explicit uniform periodic zero-field special case of declared spatial Gibbs family; exact Kc and critical exponents of that reference.'),('Actual independent heldout sizes','Fit L8..48, predict L64/96; all observed collapse curves retained; known Kc is preregistered not blind discovery.'),('Competing noncritical models','Fixed-width cubic and 7-knot spline with 1/L terms, holdout RMSE for order, susceptibility, Binder and xi/L; critical model wins all four.'),('No false native scaling','Native fixed-width exact TV asymptotic and actual p-field nonuniformity distinguish from reference; physical native universality remains open.')]}
e=html.escape
def page(t,b):return '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+e(t)+'</title><style>body{font:16px/1.6 system-ui;max-width:1150px;margin:auto;padding:24px;color:#203648}img{max-width:100%}table{border-collapse:collapse;width:100%}td,th{border:1px solid #cbd5df;padding:8px;vertical-align:top;text-align:left}.scope{background:#f3f5f7;padding:12px}a{color:#176b94}</style><main>'+b+'</main></html>\n'
def fig(f):
 n=e(f['figure']);return '<figure><img src="plots/'+n+'.png" alt="'+n+'"><figcaption>'+n+' · <a href="plots/'+n+'.pdf">PDF</a><p>'+e(f['scope'])+'</p></figcaption></figure>'
rows=[];acc={}
for k in ids:
 x=next(v for v in a if v['id']==k);fs=[f for f in m['figures'] if k in f['ids']]
 rows.append(dict(id=k,original_atlas_url=url+'items/'+k+'.html',original_status=x['status'],current_status='CORRECTED_SCOPED_ARTIFACT' if k in accepted else qm[k]['corrected_output_state'],current_canonical=k+'_CANONICAL115.html' if k in accepted else None,R115_scope=scopes.get(k,'Supplementary spatial interaction or reference FSS diagnostic. Original residual acceptance unchanged.'),plots=[f['figure'] for f in fs]))
 if k not in accepted:continue
 r=next(x for x in orig['items'] if x['id']==k)
 acc[k]=dict(id=k,original_acceptance=qm[k]['final_acceptance'],decision='ACCEPTED_CORRECTED_SCOPED_ARTIFACT_R115',original_science='NOT_CERTIFIED',criteria=[dict(requirement=u,evidence=v) for u,v in criteria[k]],scope=scopes[k],remaining='Native adaptive spatial critical limit, physical temperature and universality not established; reference results do not identify them.',source=r,canonical_page=k+'_CANONICAL115.html',figures=fs)
 dump(S/(k+'_ACCEPTANCE115.json'),acc[k])
 body='<h1>'+k+' · Canonical corrected spatial scaling report</h1><p class="scope">'+e(scopes[k])+'</p><p><a href="ATLAS_SUPPLEMENT115.html">Current overlay</a> · <a href="'+url+'items/'+k+'.html">Immutable R109</a> · <a href="'+k+'_ACCEPTANCE115.json">Acceptance</a></p><h2>Original obligation</h2><p>'+e(acc[k]['original_acceptance'])+'</p><h2>Actual results</h2>'+''.join(fig(f) for f in fs)
 body+='<h2>Acceptance evidence</h2><table><tr><th>Criterion</th><th>Evidence</th></tr>'+''.join('<tr><td>'+e(u)+'</td><td>'+e(v)+'</td></tr>' for u,v in criteria[k])+'</table><p>'+e(acc[k]['remaining'])+'</p>'
 body+='<h2>Reproducible evidence</h2><p><a href="THEORY.md">Theory</a> · <a href="WAVE115.json">Exact frozen wave</a> · <a href="MC_STATS115.json">MC statistics</a> · <a href="COMMON_GRID115.json">Independent common grid</a> · <a href="SCALING115.json">Heldout scaling</a> · <a href="SUMMARY115.json">Summary</a> · <a href="INDEPENDENT115.json">Checks</a> · <a href="ORIGINAL_SOURCE115.json">Original source</a></p>'
 (S/(k+'_CANONICAL115.html')).write_text(page(k+' spatial scaling',body))
assert set(acc)==set(accepted)
dump(S/'ATLAS_SUPPLEMENT115.json',dict(status='CANONICAL_Q02_Q30_OVERLAY',parent_atlas_sha=read(O/'RELEASE_PACKAGE109.json')['sha256'],prior_overlay=prevurl+'ATLAS_SUPPLEMENT114.html',items=rows,figures=m['figures'],acceptance=acc,summary_sha=sha(S/'SUMMARY115.json'),theory_sha=sha(S/'THEORY.md'),scope='Immutable R109 atlas, Q36 R114 and Q02/Q30 R115 canonical replacements; physical native certification remains zero.'))
body='<h1>MQFT R115 · Spatial control and critical limit</h1><p class="scope">108 corrected scoped reports; 13 original residual obligations. R115 reference criticality is not native criticality.</p><p><a href="'+url+'index.html">Immutable R109</a> · <a href="'+prevurl+'ATLAS_SUPPLEMENT114.html">R114 overlay</a> · <a href="'+prevurl+'Q36_CANONICAL114.html">Q36 canonical</a> · <a href="Q02_CANONICAL115.html">Q02 canonical</a> · <a href="Q30_CANONICAL115.html">Q30 canonical</a> · <a href="THEORY.md">Theory</a> · <a href="RESULTS_KO.md">Results</a></p>'+''.join(fig(f) for f in m['figures'])+'<h2>Current crosswalk</h2><table><tr><th>ID</th><th>Current report</th><th>R115 evidence</th></tr>'
for r in rows:
 link=r['current_canonical'] or r['original_atlas_url'];body+='<tr><td>'+e(r['id'])+'</td><td><a href="'+e(link)+'">'+e(r['current_status'])+'</a></td><td>'+e(r['R115_scope'])+'</td></tr>'
body+='</table><p><a href="SUMMARY115.json">Summary</a> · <a href="INDEPENDENT115.json">Checks</a></p>'
(S/'ATLAS_SUPPLEMENT115.html').write_text(page('MQFT R115 overlay',body))
class Links(HTMLParser):
 def __init__(self):super().__init__();self.links=[]
 def handle_starttag(self,t,attrs):self.links.extend(v for k,v in attrs if k in ('href','src') and v)
n=0;ext=0
for f in ['ATLAS_SUPPLEMENT115.html','Q02_CANONICAL115.html','Q30_CANONICAL115.html']:
 p=Links();p.feed((S/f).read_text())
 for l in p.links:
  if l.startswith('https://'):ext+=1
  else:assert (S/l).is_file(),l;n+=1
dump(S/'ATLAS_SUPPLEMENT_VERIFY115.json',dict(status='PASS_LOCAL_LINKS',items=len(rows),local_links=n,external_pinned_links=ext,html_sha=sha(S/'ATLAS_SUPPLEMENT115.html'),canonical={k:sha(S/(k+'_CANONICAL115.html')) for k in acc}))
print('ATLAS',len(rows),n,ext,flush=True)
