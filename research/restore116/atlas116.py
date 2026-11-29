from common116 import *
import html,csv
from html.parser import HTMLParser
O=B/'mqft_restore109_20261129';R=B/'mqft_restore115_20261129'
m=read(S/'PLOT_MANIFEST116.json');a=read(O/'deliverable/tables/ITEMS109.json')['items'];qm={r['id']:r for r in csv.DictReader((R/'QUALITY_MATRIX115.csv').open())}
url='https://github.com/cosmosapjw-quantum/mcts_project/blob/fecfb0033d3423639420fef5f1660b84420a6010/research/restore109/deliverable/'
prevurl='https://github.com/cosmosapjw-quantum/mcts_project/blob/dd89a7085da831d5d7d26cc053b67301487e221c/research/restore115/'
ids=sorted({k for f in m['figures'] for k in f['ids']});e=html.escape
rows=[]
for k in ids:
 x=next(v for v in a if v['id']==k);fs=[f for f in m['figures'] if k in f['ids']]
 rows.append(dict(id=k,original_atlas_url=url+'items/'+k+'.html',original_status=x['status'],current_status=qm[k]['corrected_output_state'],R116_scope='Actual native joint size/budget, high-bonus depletion or local-source response. Original critical acceptance unchanged.',plots=[f['figure'] for f in fs]))
assert len(rows)==7
dump(S/'ATLAS_SUPPLEMENT116.json',dict(status='ADDITIVE_NATIVE_JOINT_LIMIT_OVERLAY',parent_atlas_sha=read(O/'RELEASE_PACKAGE109.json')['sha256'],prior_overlay=prevurl+'ATLAS_SUPPLEMENT115.html',items=rows,figures=m['figures'],summary_sha=sha(S/'SUMMARY116.json'),theory_sha=sha(S/'THEORY.md'),scope='Immutable R109 atlas and prior canonical replacements, R116 additive evidence; no new original acceptance or physical certification.'))
def page(t,b):return '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+e(t)+'</title><style>body{font:16px/1.6 system-ui;max-width:1150px;margin:auto;padding:24px;color:#203648}img{max-width:100%}table{border-collapse:collapse;width:100%}td,th{border:1px solid #cbd5df;padding:8px;vertical-align:top;text-align:left}.scope{background:#f3f5f7;padding:12px}a{color:#176b94}</style><main>'+b+'</main></html>\n'
def fig(f):
 n=e(f['figure']);return '<figure><img src="plots/'+n+'.png" alt="'+n+'"><figcaption>'+n+' · <a href="plots/'+n+'.pdf">PDF</a><p>'+e(f['scope'])+'</p></figcaption></figure>'
body='<h1>MQFT R116 · Native joint size/budget and high-bonus depletion</h1><p class="scope">108 corrected scoped reports; 13 original residual obligations. Fixed-beta asymptotic theorem does not establish or exclude all native spatial criticality.</p><p><a href="'+url+'index.html">Immutable R109</a> · <a href="'+prevurl+'ATLAS_SUPPLEMENT115.html">R115 overlay and canonicals</a> · <a href="THEORY.md">Theory</a> · <a href="RESULTS_KO.md">Results</a></p>'+''.join(fig(f) for f in m['figures'])+'<h2>Current crosswalk</h2><table><tr><th>ID</th><th>Current report</th><th>R116 evidence</th></tr>'
for r in rows:body+='<tr><td>'+e(r['id'])+'</td><td><a href="'+e(r['original_atlas_url'])+'">'+e(r['current_status'])+'</a></td><td>'+e(r['R116_scope'])+'</td></tr>'
body+='</table><p><a href="SUMMARY116.json">Summary</a> · <a href="FINITE_SIZE116.json">Heldout comparison</a> · <a href="CONTROLS116.json">Exact controls</a> · <a href="INDEPENDENT116.json">Checks</a> · <a href="ORIGINAL_SOURCE116.json">Original sources</a></p>'
(S/'ATLAS_SUPPLEMENT116.html').write_text(page('MQFT R116 overlay',body))
class Links(HTMLParser):
 def __init__(self):super().__init__();self.links=[]
 def handle_starttag(self,t,attrs):self.links.extend(v for k,v in attrs if k in ('href','src') and v)
p=Links();p.feed((S/'ATLAS_SUPPLEMENT116.html').read_text());n=ext=0
for l in p.links:
 if l.startswith('https://'):ext+=1
 else:assert (S/l).is_file(),l;n+=1
dump(S/'ATLAS_SUPPLEMENT_VERIFY116.json',dict(status='PASS_LOCAL_LINKS',items=len(rows),local_links=n,external_pinned_links=ext,html_sha=sha(S/'ATLAS_SUPPLEMENT116.html')))
print('ATLAS',len(rows),n,ext,flush=True)
