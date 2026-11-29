from common113 import *
import html
O=B/'mqft_restore109_20261129';a=read(O/'deliverable/tables/ITEMS109.json')['items'];ids=['L16','L37','L38','L39','L40','L41','L42','L43','L44','L48','L49'];m=read(S/'PLOT_MANIFEST113.json');r=read(S/'SUMMARY113.json');url='https://github.com/cosmosapjw-quantum/mcts_project/blob/fecfb0033d3423639420fef5f1660b84420a6010/research/restore109/deliverable/'
rows=[]
for x in a:
 if x['id'] in ids:rows.append(dict(id=x['id'],original_atlas_url=url+'items/'+x['id']+'.html',original_scope=x['scope'],original_status=x['status'],R113_scope='Exact conditional branch replay and one-wave law; finite-dimensional marked closure unresolved.',plots=[f['figure'] for f in m['figures'] if x['id'] in f['ids']]))
assert len(rows)==11
dump(S/'ATLAS_SUPPLEMENT113.json',dict(status='SUPPLEMENT_NO_ACCEPTANCE_CHANGE',parent_atlas_sha=read(O/'RELEASE_PACKAGE109.json')['sha256'],items=rows,figures=m['figures'],summary_sha=sha(S/'SUMMARY113.json'),theory_sha=sha(S/'THEORY.md'),scope='Additive R113 report; original R109 portable atlas remains immutable.'))
e=html.escape
body='<h1>MQFT R113 | Exact local branch replay and conditional wave law</h1><p>RESTORE69 authority. Replayed 1344 historical native histories and 48 exact 9x9 conditional wave laws; compact autonomous closure still open. No physical time or optimizer claim. R109 original atlas remains immutable.</p>'
body+='<h2>Revised research chapter</h2><pre>'+e((S/'THEORY.md').read_text())+'</pre><h2>Numerical results</h2><pre>'+e((S/'RESULTS_KO.md').read_text())+'</pre>'
for f in m['figures']:
 name=f['figure'];body+=f'<figure><img src="plots/{name}.png" alt="{name}"><figcaption>{name} · <a href="plots/{name}.pdf">PDF</a></figcaption></figure>'
body+='<h2>Original-item crosswalk</h2><table><tr><th>ID</th><th>Prior atlas</th><th>R113 evidence</th></tr>'
for x in rows:body+='<tr><td>'+e(x['id'])+'</td><td><a href="'+e(x['original_atlas_url'])+'">'+e(x['original_status'])+'</a></td><td>'+e(x['R113_scope'])+'</td></tr>'
body+='</table><p><a href="SUMMARY113.json">Summary</a> · <a href="REPLAY113.json">Exact branch replay</a> · <a href="WAVE113.json">Exact conditional wave law</a> · <a href="INDEPENDENT113.json">Verification</a></p>'
(S/'ATLAS_SUPPLEMENT113.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>MQFT R113 supplement</title><style>body{font:16px/1.6 system-ui;color:#203648;max-width:1130px;margin:auto;padding:25px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eff3f6;padding:15px}figure{margin:20px 0}img{max-width:100%}table{border-collapse:collapse}td,th{padding:10px;border:1px solid #cbd5df}a{color:#176b94}h2{border-bottom:1px solid #cbd5df}</style><main>'+body+'</main></html>\n')
(S/'ATLAS_SUPPLEMENT113.md').write_text('# R113 original research atlas supplement\n\n[Original R109 atlas]('+url+'index.html) · [R113 supplement](ATLAS_SUPPLEMENT113.html) · [Theory](THEORY.md) · [Results](RESULTS_KO.md).\n\n'+ '\n'.join('- ['+x['id']+']('+x['original_atlas_url']+'): '+x['R113_scope'] for x in rows)+'\n')
from html.parser import HTMLParser
class Links(HTMLParser):
 def __init__(self):super().__init__();self.l=[]
 def handle_starttag(self,t,attrs):
  self.l.extend(v for k,v in attrs if k in ('src','href') and v)
p=Links();p.feed((S/'ATLAS_SUPPLEMENT113.html').read_text());local=[v for v in p.l if not v.startswith('https://')];assert all((S/v).is_file() for v in local)
dump(S/'ATLAS_SUPPLEMENT_VERIFY113.json',dict(status='PASS_LOCAL_LINKS',items=len(rows),local_links=len(local),external_original_item_links=len(p.l)-len(local),html_sha=sha(S/'ATLAS_SUPPLEMENT113.html'),scope='Offline local links checked, original immutable Git item links are pinned; no full atlas repack.'))
print('ATLAS SUPPLEMENT',len(rows),len(local),flush=True)
