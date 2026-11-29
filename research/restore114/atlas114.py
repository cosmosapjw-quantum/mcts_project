from common114 import *
import html
from html.parser import HTMLParser
O=B/'mqft_restore109_20261129';a=read(O/'deliverable/tables/ITEMS109.json')['items'];m=read(S/'PLOT_MANIFEST114.json');r=read(S/'SUMMARY114.json');orig=read(S/'ORIGINAL_SOURCE114.json')
ids=sorted({k for f in m['figures'] for k in f['ids']})
url='https://github.com/cosmosapjw-quantum/mcts_project/blob/fecfb0033d3423639420fef5f1660b84420a6010/research/restore109/deliverable/'
rows=[]
scope='Actual declared spatial entanglement scaling, exact fixed-wave multinomial lift, separately Poissonized coherent spatial qubit preparations, actual spectra and independent geometry; no native physical coherence certification.'
for x in a:
 if x['id'] not in ids:continue
 k=x['id'];q=k=='Q36'
 rows.append(dict(id=k,original_atlas_url=url+'items/'+k+'.html',original_scope=x['scope'],original_status=x['status'],current_status='CORRECTED_SCOPED_ARTIFACT' if q else x['status'],current_canonical='Q36_CANONICAL114.html' if q else None,R114_scope=scope if q else 'Supplementary same-diagonal identification or transfer obstruction; original item acceptance unchanged.',plots=[f['figure'] for f in m['figures'] if k in f['ids']]))
assert len(rows)==len(ids) and sum(x['current_canonical'] is not None for x in rows)==1
q=next(x for x in rows if x['id']=='Q36')
src=next(x for x in orig['items'] if x['id']=='Q36')
accept=dict(id='Q36',original_acceptance='Actual entanglement entropy scaling across declared subsystem area/volume, separate visit entropy and finite clock.',decision='ACCEPTED_CORRECTED_SCOPED_ARTIFACT_R114',original_science='NOT_CERTIFIED',criteria=[
 dict(requirement='Explicit spatial subsystem factorization, complex PSD state and declared dynamics',evidence='THEORY.md; SPATIAL114.json; site Fock lift and site qubit pure controlled phase preparations.'),
 dict(requirement='Actual native-data correspondence, distinct finite clock and visit entropy',evidence='800 R87 raw rehash; exact p at h32, A64/X64, native H separate. Fock multinomial diagonal exact; Poissonized reference distinct.'),
 dict(requirement='Independent size/cut geometry and actual area/volume competition',evidence='L13..21 native fields and even L8..48 reference; rectangles with independently varied area/volume; 22400 cuts; L21 held out.'),
 dict(requirement='Spectrum and complex/dephased controls',evidence='Pair eigenvalues and tensor spectra; SVD/PT, 62 dense qubit and14 Fock cuts; fixed phase probe and same diagonal; mixed separable dephase.'),
 dict(requirement='Original six panels replaced, no mock entropy or universal native claim',evidence='Q36_entropy_scaling_actual_spatial_states PNG/PDF; defined independent gapless/gapped chain; geometric slopes not critical exponents.'),
],scope=scope,remaining='Native physical coherence and critical/continuum entanglement remain unmeasured; the corrected declared-model report does not certify them.',source=src,canonical_page='Q36_CANONICAL114.html',figures=[f for f in m['figures'] if 'Q36' in f['ids']])
assert len(accept['figures'])==2 and r['Q36_acceptance']=='ACCEPTED_CORRECTED_SCOPED'
dump(S/'Q36_ACCEPTANCE114.json',accept)
dump(S/'ATLAS_SUPPLEMENT114.json',dict(status='CANONICAL_Q36_REPLACEMENT_OVERLAY',parent_atlas_sha=read(O/'RELEASE_PACKAGE109.json')['sha256'],items=rows,figures=m['figures'],summary_sha=sha(S/'SUMMARY114.json'),theory_sha=sha(S/'THEORY.md'),acceptance=accept,scope='Immutable R109 atlas plus current Q36 canonical replacement. Other item dispositions unchanged.'))
e=html.escape
def page(title,body):
 return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+e(title)+'</title><style>body{font:16px/1.6 system-ui;max-width:1150px;margin:auto;padding:24px;color:#203648}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eff3f6;padding:14px}figure{margin:24px 0}img{max-width:100%}table{border-collapse:collapse;width:100%}td,th{border:1px solid #cbd5df;padding:9px;vertical-align:top;text-align:left}a{color:#176b94}h2{border-bottom:1px solid #cbd5df}.scope{background:#f3f5f7;padding:12px}</style></head><body><main>'+body+'</main></body></html>\n'
def fig(f):
 n=e(f['figure']);return '<figure><img src="plots/'+n+'.png" alt="'+n+'"><figcaption>'+n+' · <a href="plots/'+n+'.pdf">PDF</a><br>'+e(f['scope'])+'</figcaption></figure>'
qbody='<h1>Q36 · Spatial entanglement scaling (R114 canonical corrected report)</h1><p class="scope">'+e(scope)+'</p><p><a href="ATLAS_SUPPLEMENT114.html">Current atlas overlay</a> · <a href="'+e(q['original_atlas_url'])+'">Immutable original R109 item</a> · <a href="Q36_ACCEPTANCE114.json">Exact acceptance and evidence</a></p><h2>Original obligation</h2><p>'+e(accept['original_acceptance'])+'</p><p>Original source '+e(src['archive']+' / '+src['member']+' / '+str(src['source_lines']))+'</p><h2>Canonical results</h2>'
qbody+=''.join(fig(f) for f in accept['figures'])
qbody+='<h2>Acceptance evidence</h2><table><tr><th>Criterion</th><th>Evidence</th></tr>'+''.join('<tr><td>'+e(x['requirement'])+'</td><td>'+e(x['evidence'])+'</td></tr>' for x in accept['criteria'])+'</table><p>'+e(accept['remaining'])+'</p>'
qbody+='<h2>Reproducible computation</h2><p><a href="THEORY.md">Theory</a> · <a href="SPATIAL114.json">Actual state/cut results and spectra</a> · <a href="SUMMARY114.json">Summary and held-out fits</a> · <a href="INDEPENDENT114.json">Verification</a> · <a href="spatial114.py">Code</a> · <a href="ORIGINAL_SOURCE114.json">Exact source</a></p>'
(S/'Q36_CANONICAL114.html').write_text(page('Q36 spatial entanglement',qbody))
body='<h1>MQFT R114 · Blocker-directed current atlas overlay</h1><p>RESTORE69 authority; R109 immutable atlas. 106 corrected scoped reports, 15 outstanding original items; physical native certification remains 0. Two overstrong original claims receive negative dispositions, not positive physical identification.</p><p><a href="'+e(url+'index.html')+'">Original atlas</a> · <a href="Q36_CANONICAL114.html">New canonical Q36</a> · <a href="BLOCKER_AUDIT114.json">All 16 prior residual contracts</a> · <a href="THEORY.md">Theory</a> · <a href="RESULTS_KO.md">Results</a></p><h2>New figures</h2>'+''.join(fig(f) for f in m['figures'])+'<h2>Item crosswalk</h2><table><tr><th>ID</th><th>Historical R109</th><th>Current status</th><th>R114 evidence</th></tr>'
for x in rows:
 body+='<tr><td>'+e(x['id'])+'</td><td><a href="'+e(x['original_atlas_url'])+'">'+e(x['original_status'])+'</a></td><td>'+('<a href="Q36_CANONICAL114.html">'+e(x['current_status'])+'</a>' if x['current_canonical'] else e(x['current_status']))+'</td><td>'+e(x['R114_scope'])+'</td></tr>'
body+='</table><p><a href="TRANSFER114.json">Transfer counterexample</a> · <a href="RECORD114.json">Same-record nonidentification</a> · <a href="SUMMARY114.json">Summary</a> · <a href="INDEPENDENT114.json">Verification</a></p>'
(S/'ATLAS_SUPPLEMENT114.html').write_text(page('MQFT R114 current overlay',body))
(S/'ATLAS_SUPPLEMENT114.md').write_text('# R114 current atlas overlay\n\n[Original immutable R109 atlas]('+url+'index.html) · [Q36 canonical replacement](Q36_CANONICAL114.html) · [R114 overlay](ATLAS_SUPPLEMENT114.html) · [Exact criteria](Q36_ACCEPTANCE114.json).\n')
class Links(HTMLParser):
 def __init__(self):super().__init__();self.l=[]
 def handle_starttag(self,t,attrs):self.l.extend(v for k,v in attrs if k in ('href','src') and v)
n=0;ext=0
for f in ['ATLAS_SUPPLEMENT114.html','Q36_CANONICAL114.html']:
 p=Links();p.feed((S/f).read_text())
 for l in p.l:
  if l.startswith('https://'):ext+=1
  else:assert (S/l).is_file(),l;n+=1
dump(S/'ATLAS_SUPPLEMENT_VERIFY114.json',dict(status='PASS_LOCAL_LINKS',items=len(rows),local_links=n,external_pinned_links=ext,html_sha=sha(S/'ATLAS_SUPPLEMENT114.html'),canonical_Q36_sha=sha(S/'Q36_CANONICAL114.html'),scope='Local links verified; historical R109 item links pinned. New canonical Q36 replaces current acceptance view, not archived R109 bytes.'))
print('ATLAS',len(rows),n,ext,flush=True)
