from common109 import *
import html,re,csv,collections
D=S/'deliverable';A=read(D/'tables/ITEMS109.json')['items'];C=read(D/'tables/CLAIMS109.json');I=read(S/'INTEGRATION109.json')['counts'];R=read(S/'BRIDGE109.json')['summary']
def esc(x):return html.escape(str(x),quote=True)
def link(path,label=None):return f'<a href="{esc(path)}">{esc(label or path)}</a>'
def local(p,pre=''):return pre+p
def ev(e,pre=''):
 return link(pre+e['embedded'],Path(e['path']).name+' (included)') if e['embedded'] else link(e['git_url'],Path(e['path']).name+' (external pinned)')
def para(x):return '<p>'+esc(x)+'</p>'
def page(title,body,pre=''):
 return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+esc(title)+'</title><link rel="stylesheet" href="'+pre+'style.css"></head><body><header><a class="brand" href="'+pre+'index.html">MQFT / RESTORE109</a><nav>'+link(pre+'study.html','Research synthesis')+' '+link(pre+'claims.html','Claims')+' '+link(pre+'reproduce.html','Reproduction')+' '+link(pre+'tables/ITEMS109.csv','CSV')+'</nav></header><main>'+body+'</main><footer>RESTORE69 scientific authority · RESTORE109 scoped reconstruction · original hypotheses not globally certified.</footer></body></html>\n'
def write(p,s):q=D/p;q.parent.mkdir(parents=True,exist_ok=True);q.write_text(s)
def table(head,rows):
 return '<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+v+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def listlinks(xs):return '<ul>'+''.join('<li>'+x+'</li>' for x in xs)+'</ul>'
def fig(f,pre):
 return '<figure><a href="'+esc(pre+f['png'])+'"><img loading="lazy" src="'+esc(pre+f['png'])+'" alt="'+esc(f['name'])+'"></a><figcaption>R'+str(f['stage'])+' · '+esc(f['name'])+' · '+link(pre+f['pdf'],'PDF')+'<br>'+esc(f['scope'])+'</figcaption></figure>'
write('style.css','''*{box-sizing:border-box}body{margin:0;font:16px/1.6 system-ui,-apple-system,sans-serif;color:#172b3a;background:#f6f8fa}header{display:flex;justify-content:space-between;align-items:center;gap:20px;flex-wrap:wrap;padding:16px max(24px,calc((100vw - 1180px)/2));background:#132b3e;color:white}header a{color:white;text-decoration:none}nav{display:flex;gap:16px;flex-wrap:wrap;font-size:.9rem}.brand{font-weight:750;letter-spacing:.05em}main{max-width:1180px;margin:auto;padding:32px 24px 70px}h1{font-size:2.2rem;line-height:1.2;letter-spacing:-.03em;margin:.2em 0 .5em}h2{font-size:1.4rem;margin-top:2em;border-bottom:1px solid #d5e0e7;padding-bottom:8px}h3{font-size:1.05rem}a{color:#075784;overflow-wrap:anywhere}.lede{font-size:1.08rem;color:#394f61;max-width:940px}.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:16px;margin:22px 0 30px}.metric{border-top:3px solid #396784;background:white;padding:16px}.metric b{font-size:2rem;display:block;line-height:1.2}.metric span{font-size:.86rem;color:#486074}.filters{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:15px 0}input,select{font:inherit;border:1px solid #abbac5;background:white;color:#172b3a;padding:8px 12px;border-radius:4px}input{flex:1;min-width:220px}.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;background:white;font-size:.92rem}th,td{padding:10px 12px;text-align:left;vertical-align:top;border-bottom:1px solid #dbe3e8}th{background:#e8eff4;color:#223e51}tr[hidden]{display:none}.status{font-size:.79rem;font-weight:650}.partial{color:#855214}.scoped{color:#245b47}.figures{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}figure{margin:0;background:white;border:1px solid #d9e2e9;padding:12px}figure img{width:100%;height:auto}figcaption{font-size:.85rem;color:#3b5264;overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.55 ui-monospace,monospace;padding:14px;background:#e8eff4;border-radius:4px}code{font:13px ui-monospace,monospace;overflow-wrap:anywhere}details{background:white;border-bottom:1px solid #dbe3e8;padding:12px 14px}summary{cursor:pointer;font-weight:650}.note{border-left:3px solid #ab7e31;padding:8px 15px;background:#fffdf5}.back{font-size:.86rem;color:#486074}footer{padding:18px 24px;text-align:center;background:#e8eff4;color:#42596a;font-size:.82rem} @media(max-width:600px){main{padding:20px 14px}h1{font-size:1.8rem}header{padding:12px 14px}}@media print{header,footer,.filters{display:none}main{padding:0;max-width:none}figure{break-inside:avoid}a{color:inherit}}''')
claim_lookup={c['id']:c for c in C['historical_claims']+C['new_claims']}
for x in A:
 k=x['id'];p=x['source'];body='<div class="back">'+link('../index.html','← Atlas')+' / '+esc(x['owner'])+' / R'+str(x['stage'])+'</div><h1>'+esc(k+' · '+x['label'])+'</h1>'
 body+='<p class="status '+('scoped' if x['residual'] is None else 'partial')+'">'+esc(x['status'])+' · Original science: NOT CERTIFIED</p>'
 body+='<h2>Original scientific request</h2>'+para(x['acceptance'])+'<p>'+esc(p['archive']+' : '+p['member']+' : lines '+'–'.join(map(str,p['source_lines'])))+'</p>'+para('Source member SHA-256: '+p['member_sha'])+'<p>'+link('../'+p['excerpt_path'],'Read exact original span')+'</p>'
 body+='<h2>Corrected observable and result</h2>'+para(x['method'])+para(x['result'])+'<h3>Scope and non-claims</h3>'+para(x['scope'])
 if x['residual']:
  v=x['residual'];body+='<div class="note"><b>Unresolved physical obligation</b>'+para(v['gap'])+para('Reopen when: '+v['resume'])+'</div>'
 body+='<h2>Canonical figures from R'+str(x['stage'])+'</h2><div class="figures">'+''.join(fig(f,'../') for f in x['figures'])+'</div>'
 if x['animations']:
  body+='<h2>Original animation counterparts</h2><div class="figures">'+''.join('<figure><a href="'+esc('../'+a['path'])+'"><img loading="lazy" src="'+esc('../'+a['path'])+'" alt="'+esc(a['id']+' animation')+'"></a><figcaption>'+str(a['frames'])+' distinct validated frames · '+link('../'+a['path'],'GIF file')+'</figcaption></figure>' for a in x['animations'])+'</div>'
 if x['supplementary']:body+='<h2>Supplementary evidence (not replacement acceptance)</h2><div class="figures">'+''.join(fig(f,'../') for f in x['supplementary'])+'</div>'
 if x['claims'] or x['supplementary_claims']:
  body+='<h2>Linked claims</h2>'+listlinks([link('../claims.html#'+c, c)+' — '+esc(claim_lookup[c]['status']) for c in x['claims']+x['supplementary_claims']])
 body+='<h2>Proof, numerical evidence and reproduction</h2>'+listlinks([ev(x['theory'],'../'),ev(x['results'],'../'),ev(x['receipt'],'../'),link('../reproduce.html#R'+str(x['stage']),'Exact historical command and input manifest')])+para('Historical command (not rerun as part of this integration): '+str(x['historical_command']))
 write('items/'+k+'.html',page(k+' · '+x['label'],body,'../'))
# Table search across real scope, status, names and route.
body='<h1>MQFT: reconstructed research atlas</h1><p class="lede">Original ZIP and mcts_study deliverable, reconstructed under RESTORE69. Each row leads to an actual result and exact original source. Scientific claims, corrected reports, and unresolved physical identifications remain distinct.</p>'
body+='<div class="metrics">'+''.join(f'<div class="metric"><b>{v}</b><span>{esc(k)}</span></div>' for k,v in [('Original obligations',121),('Corrected scoped',105),('Unresolved physical',16),('Selected PNG/PDF pairs',I['selected_pairs']),('Animations',I['selected_animations']),('Open science claims',6)])+'</div>'
body+='<p class="note">This atlas is not a positive certification of all original hypotheses. The original physics certification count remains zero. Actual archived results and declared reference models are explicitly labelled in each report.</p>'
body+='<h2>Read the revised research study</h2><p>'+link('study.html','Integrated eight-section research synthesis')+' · '+link('study/REVISED_MQFT_STUDY.md','Markdown')+' · '+link('study/STUDY_CORPUS.csv','Original study corpus and chapter crosswalk')+'</p><p>'+link('claims.html','70 historical + 2 new scoped scientific subclaims, 6 open')+' · '+link('reproduce.html','Reproduction map for 30 historical stages')+'</p>'
body+='<h2>Original item atlas</h2><div class="filters"><input id="query" aria-label="Search item or scope" placeholder="Search ID, source function, route or scientific scope"><select id="status" aria-label="Acceptance"><option value="">All acceptance states</option><option value="CORRECTED_SCOPED_ARTIFACT">Corrected scoped</option><option value="PARTIAL_PHYSICAL_OBLIGATION">Unresolved physical</option></select><select id="route" aria-label="Research route"><option value="">All routes</option>'+''.join('<option>'+esc(k)+'</option>' for k in sorted(set(x['route'] for x in A)))+'</select><span id="count">121 items</span></div>'
body+='<div class="table-wrap"><table><thead><tr><th>Item</th><th>Original request / corrected scope</th><th>Route</th><th>Acceptance</th><th>Evidence</th></tr></thead><tbody>'
for x in A:
 search=' '.join([x['id'],x['label'],x['scope'],x['acceptance'],x['route'],x['owner'],x['source']['member']])
 body+='<tr data-text="'+esc(search.lower())+'" data-status="'+esc(x['status'])+'" data-route="'+esc(x['route'])+'"><td>'+link('items/'+x['id']+'.html',x['id'])+'</td><td><b>'+esc(x['label'])+'</b><br>'+esc(x['scope'])+'</td><td>'+esc(x['route'])+'</td><td class="status '+('partial' if x['residual'] else 'scoped')+'">'+('Partial' if x['residual'] else 'Corrected scoped')+'</td><td>R'+str(x['stage'])+'<br>'+str(len(x['figures']))+' figures'+(' · '+str(len(x['animations']))+' GIF' if x['animations'] else '')+'</td></tr>'
body+='</tbody></table></div><script>const q=document.getElementById("query"),s=document.getElementById("status"),r=document.getElementById("route"),rows=[...document.querySelectorAll("tr[data-text]")];function filter(){let n=0;for(const a of rows){a.hidden=!(a.dataset.text.includes(q.value.toLowerCase())&&(!s.value||a.dataset.status===s.value)&&(!r.value||a.dataset.route===r.value));if(!a.hidden)n++}document.getElementById("count").textContent=n+" items"};[q,s,r].forEach(a=>a.addEventListener("input",filter));filter();</script>'
write('index.html',page('MQFT research atlas',body))
# Plain-text mathematical prose is kept readable offline without remote MathJax.
syn=(D/'study/REVISED_MQFT_STUDY.md').read_text().splitlines();body=''
for l in syn:
 if l.startswith('# '):body+='<h1>'+esc(l[2:])+'</h1>'
 elif l.startswith('## '):body+='<h2>'+esc(l[3:])+'</h2>'
 elif l.strip():body+=para(l)
body+='<h2>Original source study crosswalk</h2><p>'+link('study/STUDY_CORPUS.csv','All 60 original members')+' · '+link('tables/ORIGINAL_SOURCES109.json','Original archive identities and source spans')+'</p>'
sr=list(csv.DictReader(open(D/'study/STUDY_CORPUS.csv')));rows=[]
for r in sr:
 if not r['synthesis_sections']:continue
 p='study/source_sections/'+r['member'].removeprefix('mcts_study/').replace('/','__')+'.json'
 rows.append([esc(r['member']),esc(r['synthesis_sections']),link(p,'Exact section headings and source lines')])
body+=table(['Core document','Synthesis section(s)','Source'],rows)+'<p>'+link('evidence/R109/THEORY.md','New correlation bridge derivation')+' · '+link('evidence/R109/BRIDGE109.json','Actual bridge results')+'</p><div class="figures">'+''.join(fig(f,'') for f in read(D/'tables/PLOT_SELECTION109.json')['figures'] if f['stage']==109)+'</div>'
write('study.html',page('Revised MQFT study',body))
body='<h1>Scientific claim ledger</h1><p class="lede">Historical status preserved verbatim. Relative paths from R90 are resolved within their recorded stage; no historical claim was rewritten. New finite bridge claims are separate from original report acceptance.</p>'
for c in sorted(C['historical_claims']+C['new_claims'],key=lambda x:(not x['status'].startswith('OPEN'),x['stage'],x['id'])):
 evs=[ev(v) for v in c.get('canonical_evidence',[])] if c['stage']<109 else [link(p) for p in c['evidence']]
 body+='<details id="'+esc(c['id'])+'" '+('open' if c['status'].startswith('OPEN') else '')+'><summary>'+esc(c['id']+' · '+c['status']+' · R'+str(c['stage']))+'</summary>'+para(c['claim'])+para('Scope: '+c['limit'])+'<p>Original items: '+', '.join(link('items/'+k+'.html',k) for k in c['items'])+'</p>'+listlinks(evs)+'</details>'
body+='<script>function openHash(){if(location.hash){const d=document.getElementById(decodeURIComponent(location.hash.slice(1)));if(d)d.open=true}}window.addEventListener("hashchange",openHash);openHash();</script>'
write('claims.html',page('Scientific claim ledger',body))
body='<h1>Reproduction and preservation</h1><p class="lede">The offline atlas contains result images, selected evidence, source excerpts and exact manifests. It does not contain all raw histories, checkpoint binaries, original ZIPs or executable environments. Viewing the atlas and reproducing simulations are distinct operations.</p>'
body+='<div class="note"><b>Historical reruns not executed in R109.</b>'+para('The historical commands below are recorded evidence, not a guarantee that commands can be rerun in place. Work in a separate scratch copy with exact sources, recorded environment, raw files and manifest identities. Some historical scripts assume output paths are absent or use original registrations.')+'</div>'
body+='<p>Use '+link('verify_release.py','verify_release.py')+' with <code>python3 verify_release.py</code> from the extracted atlas for byte and local-link verification. '+link('tables/RAW_AVAILABILITY109.csv','Raw reference availability')+' enumerates recorded hashes; local presence does not mean a fresh raw rehash.</p>'
body+=para('Original execution storage cleanup: 85107 historical raw copies archive-only, exact indexed paths and archive member hashes preserved in MQFT_EXECUTION_CLEANUP_20261129. Use its restore_archived_data.py only on requested exact paths. No such rehydration needed in R109.')
body+='<h2>Historical commands and manifests</h2>'
for s in I0['stages'] if False else read(S/'INTEGRATION109.json')['stages']:
 n=s['stage'];p=f'evidence/R{n}/RUN_MANIFEST{n}.json'
 body+='<details id="R'+str(n)+'"><summary>RESTORE'+str(n)+' · '+esc(s['commit'][:12])+'</summary>'+para(s['historical_command'])+para('Raw references local '+str(s['raw_local'])+', archive-only '+str(s['raw_archive_only'])+', unresolved '+str(s['raw_missing'])+'; manifest input fields '+str(s['historical_inputs']))+'<p>'+link(p,'Exact manifest')+' · '+link(f'evidence/R{n}/PUBLICATION_RECEIPT.json','Historical publication receipt')+'</p></details>'
body+='<h2>Source and evidence registry</h2><p>'+link('tables/EVIDENCE_REGISTRY109.json','1024 historical file identities and inclusion policy')+' · '+link('tables/PLOT_SELECTION109.json','Canonical plot/animation manifest')+' · '+link('tables/ORIGINAL_SOURCES109.json','Original source spans')+'</p>'
write('reproduce.html',page('Reproduction and preservation',body))
write('README.md',f'''# MQFT upgraded research atlas · RESTORE109

Open **index.html** in any browser after extraction. Everything required to view all 121 item pages and selected plots is local. No web service, server or JavaScript framework is needed; JavaScript only filters rows and opens claim sections.

- {I['corrected']}/121 corrected scoped reports; {I['partial']} unresolved physical obligations. Six open scientific claims; original final scientific certification 0.
- {I['selected_pairs']} selected static PNG/PDF pairs (including the two new R109 pairs), 9 validated GIFs. Historic plots are not counted again as newly generated.
- Original source excerpts for 94 functions and 27 guide labels; all 60 original study members inventoried, 24 core text documents mapped to the new eight-section study.
- 30 historical published run manifests and exact commands; evidence registry contains {I['evidence_files']} historical file identities, {I['embedded_evidence']} selected embedded historical files.
- All 31,496 raw reference paths from the selected historical manifests were locally present during integration; this is presence, not a fresh rehash or an embedded dataset. R109 actually rehashed 4,184 raw receipts for the new correlation calculation.

## Reading
1. index.html → item ID, original requirement, corrected scientific result, canonical plots, source and reproduction.
2. study.html / study/REVISED_MQFT_STUDY.md → integrated theory, methods, results and remaining conditions.
3. claims.html → scoped and unresolved claims, precise evidence; tables/SCIENCE_OBLIGATIONS108.json gives 16 original physical acceptance contracts.
4. reproduce.html → historical command, run manifest, source paths and raw availability. Large files not embedded are linked to the pinned Git revision, subject to repo access. Historical commands are **not** safe to blindly rerun in the original worktree; use a scratch copy and exact data.

Run `python3 verify_release.py` in this directory for offline byte and link checks. If Python Pillow is installed, the verifier also checks animated frame identities. No claim of full historical re-execution or independent peer review.

RESTORE69 remains the authority. Original three ZIP archives are unchanged. This atlas is a scoped reconstructed research deliverable, not a replacement for the original archives or a proof of all physical hypotheses.
''')
print('HTML',len(A),'item pages',flush=True)
