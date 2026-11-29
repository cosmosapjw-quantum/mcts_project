from common111 import *
import html
O=B/'mqft_restore109_20261129';a=read(O/'deliverable/tables/ITEMS109.json')['items'];ids=['L16','L37','L38','L39','L40','L41','L42','L43','L44','L48','L49'];m=read(S/'PLOT_MANIFEST111.json');r=read(S/'SUMMARY111.json');url='https://github.com/cosmosapjw-quantum/mcts_project/blob/fecfb0033d3423639420fef5f1660b84420a6010/research/restore109/deliverable/'
rows=[]
for x in a:
 if x['id'] in ids:rows.append(dict(id=x['id'],original_atlas_url=url+'items/'+x['id']+'.html',original_scope=x['scope'],original_status=x['status'],R111_scope='Continuous selector and projected marked-path prediction; approximate downstream support and exact marked closure unresolved.',plots=[f['figure'] for f in m['figures'] if x['id'] in f['ids']]))
assert len(rows)==11
dump(S/'ATLAS_SUPPLEMENT111.json',dict(status='SUPPLEMENT_NO_ACCEPTANCE_CHANGE',parent_atlas_sha=read(O/'RELEASE_PACKAGE109.json')['sha256'],items=rows,figures=m['figures'],summary_sha=sha(S/'SUMMARY111.json'),theory_sha=sha(S/'THEORY.md'),scope='Additive R111 report; original R109 portable atlas remains immutable.'))
e=html.escape
body='<h1>MQFT R111 | Continuous selector and marked-path closure</h1><p>RESTORE69 authority. Prospective actual 768 fixed-root histories. Exact initial selector, projected path likelihood and autonomous C/M/D forecasts; exact marked closure still open. No physical time or optimizer claim. R109 original atlas remains immutable.</p>'
body+='<h2>Revised research chapter</h2><pre>'+e((S/'THEORY.md').read_text())+'</pre><h2>Numerical results</h2><pre>'+e((S/'RESULTS_KO.md').read_text())+'</pre>'
for f in m['figures']:
 name=f['figure'];body+=f'<figure><img src="plots/{name}.png" alt="{name}"><figcaption>{name} · <a href="plots/{name}.pdf">PDF</a></figcaption></figure>'
body+='<h2>Original-item crosswalk</h2><table><tr><th>ID</th><th>Prior atlas</th><th>R111 evidence</th></tr>'
for x in rows:body+='<tr><td>'+e(x['id'])+'</td><td><a href="'+e(x['original_atlas_url'])+'">'+e(x['original_status'])+'</a></td><td>'+e(x['R111_scope'])+'</td></tr>'
body+='</table><p><a href="SUMMARY111.json">Summary</a> · <a href="PATH111.json">Projected path scores</a> · <a href="ROLLOUT111.json">Autonomous endpoint forecasts</a> · <a href="INDEPENDENT111.json">Verification</a></p>'
(S/'ATLAS_SUPPLEMENT111.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>MQFT R111 supplement</title><style>body{font:16px/1.6 system-ui;color:#203648;max-width:1110px;margin:auto;padding:25px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eff3f6;padding:15px}figure{margin:20px 0}img{max-width:100%}table{border-collapse:collapse}td,th{padding:10px;border:1px solid #cbd5df}a{color:#176b94}h2{border-bottom:1px solid #cbd5df}</style><main>'+body+'</main></html>\n')
(S/'ATLAS_SUPPLEMENT111.md').write_text('# R111 original research atlas supplement\n\n[Original R109 atlas]('+url+'index.html) · [R111 supplement](ATLAS_SUPPLEMENT111.html) · [Theory](THEORY.md) · [Results](RESULTS_KO.md).\n\n'+ '\n'.join('- ['+x['id']+']('+x['original_atlas_url']+'): '+x['R111_scope'] for x in rows)+'\n')
from html.parser import HTMLParser
class Links(HTMLParser):
 def __init__(self):super().__init__();self.l=[]
 def handle_starttag(self,t,attrs):
  self.l.extend(v for k,v in attrs if k in ('src','href') and v)
p=Links();p.feed((S/'ATLAS_SUPPLEMENT111.html').read_text());local=[v for v in p.l if not v.startswith('https://')];assert all((S/v).is_file() for v in local)
dump(S/'ATLAS_SUPPLEMENT_VERIFY111.json',dict(status='PASS_LOCAL_LINKS',items=len(rows),local_links=len(local),external_original_item_links=len(p.l)-len(local),html_sha=sha(S/'ATLAS_SUPPLEMENT111.html'),scope='Offline local links checked, original immutable Git item links are pinned; no full atlas repack.'))
print('ATLAS SUPPLEMENT',len(rows),len(local),flush=True)
