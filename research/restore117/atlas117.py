from common117 import *
import html,csv
from html.parser import HTMLParser
O=B/'mqft_restore109_20261129';R=B/'mqft_restore116_20261129'
orig=read(S/'ORIGINAL_SOURCE117.json');m=read(S/'PLOT_MANIFEST117.json');a=read(O/'deliverable/tables/ITEMS109.json')['items'];qm={r['id']:r for r in csv.DictReader((R/'QUALITY_MATRIX116.csv').open())}
url='https://github.com/cosmosapjw-quantum/mcts_project/blob/fecfb0033d3423639420fef5f1660b84420a6010/research/restore109/deliverable/'
prevurl='https://github.com/cosmosapjw-quantum/mcts_project/blob/c22993c690a64ea1d6da561d4d0f1f2cc94ad0d9/research/restore116/'
ids=sorted({k for f in m['figures'] for k in f['ids']});assert len(ids)==9
scope='Executed declared regenerative native-prefix replay with independent environment-switch and system-reset event probabilities on controller ticks, exact stationary kernel and resolved spectral modes, actual native prefix observables and independent MC. Not intrinsic native or physical relaxation.'
rows=[]
for k in ids:
 x=next(v for v in a if v['id']==k);fs=[f for f in m['figures'] if k in f['ids']]
 rows.append(dict(id=k,original_atlas_url=url+'items/'+k+'.html',original_status=x['status'],current_status='CORRECTED_SCOPED_ARTIFACT' if k=='L44' else qm[k]['corrected_output_state'],current_canonical='L44_CANONICAL117.html' if k=='L44' else None,R117_scope=scope if k=='L44' else ('Actual frozen-instrument amplitude, software phase-ratio calibration and auxiliary scalar Laplace; physical action scale not identified.' if k=='Q43' else 'Supplementary declared model evidence, original acceptance unchanged.'),plots=[f['figure'] for f in fs]))
source=next(r for r in orig['items'] if r['id']=='L44')
acc=dict(id='L44',original_acceptance=qm['L44']['final_acceptance'],decision='ACCEPTED_CORRECTED_SCOPED_ARTIFACT_R117',original_science='NOT_CERTIFIED',scope=scope,remaining='Intrinsic unmodified native growing-tree relaxation, physical system/environment clock and autonomous memory closure remain unidentified.',criteria=[
 dict(requirement='Explicit actual algorithmic clock and independent environment/system event control',evidence='clock117.py: q/r independent coin streams per controller tick; 4-backup-prefix age increments, cap103; actual32 native R116 records.'),
 dict(requirement='Stationary regime, resolved relaxation scales without exponential assumption',evidence='Exact pi, sparse6656-state kernel, eigenfunctions and spectral recurrence; 16-state exact Jordan countercontrol.'),
 dict(requirement='Actual execution and independent measurement',evidence='36 streams,4718592 controller ticks; lag1 coverage25/27 and rates17/18; exact MC intervals and misses.'),
 dict(requirement='Actual native observable projection and limitations',evidence='Prefix count, occupancy and mark ACF/integrated tau with tail bounds, distinct core libraries, no intrinsic physical tau or closure inference.')],source=source,canonical_page='L44_CANONICAL117.html',figures=[f for f in m['figures'] if 'L44' in f['ids']])
dump(S/'L44_ACCEPTANCE117.json',acc)
dump(S/'ATLAS_SUPPLEMENT117.json',dict(status='CANONICAL_L44_OVERLAY_Q43_PARTIAL',parent_atlas_sha=read(O/'RELEASE_PACKAGE109.json')['sha256'],prior_overlay=prevurl+'ATLAS_SUPPLEMENT116.html',items=rows,figures=m['figures'],acceptance=acc,summary_sha=sha(S/'SUMMARY117.json'),theory_sha=sha(S/'THEORY.md'),scope='Immutable R109 and previous canonical replacements, L44 declared replay report, Q43 partial. No final native physical certification.'))
e=html.escape
def page(t,b):return '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+e(t)+'</title><style>body{font:16px/1.6 system-ui;max-width:1150px;margin:auto;padding:24px;color:#203648}img{max-width:100%}table{border-collapse:collapse;width:100%}td,th{border:1px solid #cbd5df;padding:8px;vertical-align:top;text-align:left}.scope{background:#f3f5f7;padding:12px}a{color:#176b94}</style><main>'+b+'</main></body></html>\n'
def fig(f):
 n=e(f['figure']);return '<figure><img src="plots/'+n+'.png" alt="'+n+'"><figcaption>'+n+' · <a href="plots/'+n+'.pdf">PDF</a><p>'+e(f['scope'])+'</p></figcaption></figure>'
b='<h1>L44 · Canonical scoped algorithmic relaxation report</h1><p class="scope">'+e(scope)+'</p><p><a href="ATLAS_SUPPLEMENT117.html">Current overlay</a> · <a href="'+url+'items/L44.html">Immutable R109 item</a> · <a href="L44_ACCEPTANCE117.json">Acceptance</a></p><h2>Original obligation</h2><p>'+e(acc['original_acceptance'])+'</p>'+''.join(fig(f) for f in acc['figures'])+'<h2>Acceptance evidence</h2><table><tr><th>Criterion</th><th>Evidence</th></tr>'
b+=''.join('<tr><td>'+e(x['requirement'])+'</td><td>'+e(x['evidence'])+'</td></tr>' for x in acc['criteria'])+'</table><p>'+e(acc['remaining'])+'</p><p><a href="THEORY.md">Theory</a> · <a href="CLOCK117.json">Kernel and MC results</a> · <a href="CLOCK_LIBRARY117.npz">Actual prefix data</a> · <a href="INDEPENDENT117.json">Checks</a> · <a href="clock117.py">Executable replay</a> · <a href="ORIGINAL_SOURCE117.json">Original source</a></p>'
(S/'L44_CANONICAL117.html').write_text(page('L44 algorithmic relaxation',b))
body='<h1>MQFT R117 · Path interference and regenerative clocks</h1><p class="scope">109 corrected scoped reports, 12 original residual obligations. Q43 remains partial; L44 scoped algorithmic replay only.</p><p><a href="'+url+'index.html">Immutable R109</a> · <a href="'+prevurl+'ATLAS_SUPPLEMENT116.html">Prior overlay and canonicals</a> · <a href="L44_CANONICAL117.html">L44 canonical</a> · <a href="THEORY.md">Theory</a> · <a href="RESULTS_KO.md">Results</a></p>'+''.join(fig(f) for f in m['figures'])+'<h2>Current crosswalk</h2><table><tr><th>ID</th><th>Current report</th><th>R117 evidence</th></tr>'
for r in rows:body+='<tr><td>'+e(r['id'])+'</td><td><a href="'+e(r['current_canonical'] or r['original_atlas_url'])+'">'+e(r['current_status'])+'</a></td><td>'+e(r['R117_scope'])+'</td></tr>'
body+='</table><p><a href="PHASE117.json">Finite phase model</a> · <a href="CALIBRATION117.json">Software calibration</a> · <a href="CLOCK117.json">Clock results</a> · <a href="SUMMARY117.json">Summary</a> · <a href="INDEPENDENT117.json">Checks</a></p>'
(S/'ATLAS_SUPPLEMENT117.html').write_text(page('MQFT R117 overlay',body))
class Links(HTMLParser):
 def __init__(self):super().__init__();self.links=[]
 def handle_starttag(self,t,attrs):self.links.extend(v for k,v in attrs if k in ('href','src') and v)
n=ext=0
for f in ['ATLAS_SUPPLEMENT117.html','L44_CANONICAL117.html']:
 p=Links();p.feed((S/f).read_text())
 for l in p.links:
  if l.startswith('https://'):ext+=1
  else:assert (S/l).is_file(),l;n+=1
dump(S/'ATLAS_SUPPLEMENT_VERIFY117.json',dict(status='PASS_LOCAL_LINKS',items=len(rows),local_links=n,external_pinned_links=ext,html_sha=sha(S/'ATLAS_SUPPLEMENT117.html'),canonical_L44_sha=sha(S/'L44_CANONICAL117.html')))
print('ATLAS',len(rows),n,ext,flush=True)
