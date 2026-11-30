#!/usr/bin/env python3
"""Render the current atlas from atlas134.py's collected evidence."""
from pathlib import Path
import html,json
S=Path('/home/cosmosapjw/quantum/research/reboot_20261120/mqft_restore134_20261130')
D=S/'deliverable'
read=lambda p:json.loads(p.read_text())
def esc(v):return html.escape(str(v),quote=True)
data=read(D/'tables/ITEMS134.json');items=data['items'];stats=data['counts']
claims=read(D/'tables/CLAIMS134.json')['claims'];obligations=read(D/'tables/PHYSICAL_OBLIGATIONS134.json')
CSS='''*{box-sizing:border-box}body{font-family:system-ui,-apple-system,sans-serif;margin:0;color:#172b3a;background:#f4f7fa;line-height:1.6}a{color:#075581;text-underline-offset:.18em}a:focus,button:focus,input:focus,select:focus{outline:3px solid #ad5610;outline-offset:3px}header{background:#112f43;color:white;padding:1.2rem max(5vw,1rem)}header a{color:#ecf5ff}nav{display:flex;gap:1.5rem;flex-wrap:wrap}.brand{font-size:1.2rem;font-weight:750}main{max-width:1200px;margin:auto;padding:2rem 1.4rem 5rem}h1{line-height:1.2;font-size:clamp(1.7rem,4vw,2.6rem)}h2{margin-top:2.5rem;color:#123e54}h3{line-height:1.3}.eyebrow{font-size:.9rem;color:#466177}.intro{max-width:80ch;font-size:1.06rem}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:1rem;margin:1.6rem 0}.card{background:white;border:1px solid #ccdce5;border-radius:.5rem;padding:1rem}.card strong{display:block;font-size:1.7rem;color:#14526b}.note{border-left:4px solid #b8702b;background:#fff5e7;padding:1rem;margin:1.4rem 0}.badge{background:#e0f0ed;color:#164f47;font-size:.85rem;padding:.2rem .5rem;border-radius:.3rem}.filters{display:flex;gap:1rem;flex-wrap:wrap;background:#e7eef4;padding:1rem;margin:1rem 0}label{display:flex;flex-direction:column;font-weight:650}input,select{font:inherit;padding:.5rem;border:1px solid #718b9f;border-radius:.25rem;max-width:100%}input{width:330px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:white}caption{text-align:left;font-weight:bold;padding:.7rem}th,td{text-align:left;border-bottom:1px solid #cfdae3;padding:.75rem;vertical-align:top}th{background:#e2ebf2}td code,code{overflow-wrap:anywhere}.small{font-size:.88rem;color:#4b5c68}.muted{color:#4b5c68}figure{margin:1.3rem 0;background:white;border:1px solid #cbd9e2;padding:1rem}img{width:100%;height:auto;display:block}figcaption{font-size:.92rem;padding-top:.65rem}details{background:white;border:1px solid #ccdae4;border-radius:.4rem;padding:1rem;margin:.8rem 0}summary{cursor:pointer;font-weight:650}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:.88rem;padding:.7rem;background:#e8eef3}dl{display:grid;grid-template-columns:minmax(130px,20%) 1fr;gap:.55rem 1rem}dt{font-weight:650}dd{margin:0;overflow-wrap:anywhere}.skip{position:absolute;top:-100px;left:1rem}.skip:focus{top:.5rem;background:white;color:#111;padding:.5rem}footer{max-width:1200px;margin:auto;padding:1rem;color:#4b5c68}button{font:inherit;padding:.6rem;cursor:pointer}.hidden{display:none}@media(max-width:600px){main{padding:1.4rem .8rem 3rem}dl{grid-template-columns:1fr}dd{margin-bottom:.6rem}th,td{padding:.5rem}nav{gap:.8rem}.filters{display:block}label{margin-bottom:.8rem}}'''
(D/'style.css').write_text(CSS)
def shell(title,body,level=0):
    p='../'*level
    return '<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+esc(title)+' · MQFT RESTORE134</title><link rel="stylesheet" href="'+p+'style.css"></head><body><a class="skip" href="#content">본문으로 건너뛰기</a><header><a class="brand" href="'+p+'index.html">MQFT · 최종 교정 산출물</a><nav aria-label="주 메뉴"><a href="'+p+'index.html">121개 정본</a><a href="'+p+'study.html">연구 종합</a><a href="'+p+'claims.html">주장과 남은 의무</a><a href="'+p+'reproduce.html">재현 경로</a></nav></header><main id="content">'+body+'</main><footer>RESTORE69 + R130 하네스 교정 · 실행 근거 RESTORE133 · 현재 통합 RESTORE134</footer></body></html>'
def reflink(ref,label,prefix=''):
    if ref.get('embedded'):return '<a href="'+prefix+esc(ref['embedded'])+'">'+esc(label)+'</a>'
    if ref.get('git_url'):return '<a href="'+esc(ref['git_url'])+'">'+esc(label)+' (고정 커밋)</a>'
    return esc(label)+' · '+esc(ref.get('source_relative_B',''))+' (대형 원자료; 경로와 해시로 식별)'
(D/'items').mkdir(exist_ok=True)
for i in items:
    ident=i['id'];src=i['original_source']
    body=f'<p class="eyebrow"><a href="../index.html">정본 목록</a> / {esc(i["owner"])} / {esc(i["route"])}</p><h1>{ident} · {esc(i["label"])}</h1><p><span class="badge">교정 범위 산출물 승인</span> · 정본 근거 R{i["canonical_stage"]}</p>'
    body+='<h2>원래 질문</h2><p>'+esc(i['original_acceptance'])+'</p><h2>교정 결과와 적용 범위</h2><p>'+esc(i['scope'])+'</p>'
    body+='<p>'+reflink(i['canonical_report'],'승인된 상세 보고서','../')+' · '+reflink(i['canonical_receipt'],'승인 결정 원문','../')+' · '+reflink(i['theory'],'유도·가정','../')+' · '+reflink(i['results'],'계산 결과','../')+'</p>'
    reportpath=D/i['canonical_report']['embedded']
    if reportpath.suffix=='.md':
        rt=reportpath.read_text()
        chunks=rt.split('## Actual result and model boundary')
        if len(chunks)>1:summary=chunks[1].split('\n## ')[0].strip()
        else:
            chunks=rt.split('## Actual result')
            summary=chunks[1].split('\n## ')[0].strip() if len(chunks)>1 else i['result']
        body+='<p>'+esc(summary)+'</p><details><summary>상세 보고서 원문</summary><pre>'+esc(rt)+'</pre></details>'
    body+='<div class="note"><strong>원래 물리적 최종 판정: NOT_CERTIFIED.</strong><p>'+esc(i['remaining'])+'</p></div>'
    if i['physical_priority_obligation']:body+='<h3>물리 연구 재개 조건</h3><p>'+esc(i['physical_obligation']['resume'])+'</p>'
    body+='<h2>정본 그림</h2>'
    for f in i['figures']:
        body+='<figure><a href="../'+esc(f['pdf'])+'"><img loading="lazy" src="../'+esc(f['png'])+'" alt="'+esc(ident+' '+f['name']+'; '+(f.get('scope') or i['scope']))+'"></a><figcaption>'+esc(f['name'])+' · R'+str(f['stage'])+' · <a href="../'+esc(f['pdf'])+'">PDF</a> · <a href="../'+esc(f['png'])+'">PNG</a><br>'+esc(f.get('scope') or i['scope'])+'</figcaption></figure>'
    if i['animations']:
        body+='<h3>애니메이션</h3><p>링크를 선택하면 실제 계산을 사용한 GIF를 연다.</p><ul>'
        for a in i['animations']:body+='<li><a href="../'+esc(a['path'])+'">'+esc(Path(a['path']).name)+'</a> · '+str(a.get('frames',''))+' frames · '+esc(a.get('scope','Declared model animation; scope in the canonical report.'))+'</li>'
        body+='</ul>'
    body+='<h2>원전과 identity</h2><dl>'
    for key,val in [('원전 종류',src['source_kind']),('Archive',src['archive']),('Member',src['member']),('Archive SHA-256',src['archive_sha']),('Member SHA-256',src['member_sha']),('원문 위치',src['source_lines']),('표시 발췌 SHA-256',src['display_excerpt_sha256']),('원문 span SHA-256',src['original_source_record'].get('span_sha') or '가이드 표지: 함수 span 없음')]:body+='<dt>'+esc(key)+'</dt><dd>'+esc(val)+'</dd>'
    body+='</dl><p><a href="../'+esc(src['excerpt_path'])+'">원문 발췌</a> · <a href="../'+i['historical_page']+'">보존된 R109 항목</a></p><p class="small">'+esc(src['identity_note'])+'</p>'
    body+='<h2>연결된 주장</h2><p>'+(' · '.join('<a href="../claims.html#'+esc(c)+'">'+esc(c)+'</a>' for c in i['claim_ids']) or '이 항목은 승인 보고서와 원전에서 직접 추적한다.')+'</p>'
    body+='<details><summary>재현 명령과 해시</summary><p>역사적 실행의 기록이다. 재실행은 격리된 복원 사본에서 정확한 입력을 준비하여 수행한다.</p><pre>'+esc(json.dumps(i['historical_command'],ensure_ascii=False,indent=2))+'</pre><pre>'+esc(json.dumps({'report':i['canonical_report'],'acceptance':i['canonical_receipt']},ensure_ascii=False,indent=2))+'</pre></details>'
    (D/f'items/{ident}.html').write_text(shell(ident,body,1))
body='<p class="eyebrow">원래 ZIP · mcts_study → 승인 근거 → 정본 산출물</p><h1>MQFT 교정 연구 아틀라스</h1><p class="intro">원래 121개 산출물을 승인된 보고서·그림·원전·계산 근거에 연결했다. 105개 기존 정본과 16개 명시적 승인 대체본을 통합했다. 실제 MCTS 기록, 선언된 참조 모형, 원래 물리적 해석은 각 항목에 구분해 기록했다.</p><div class="cards">'
for val,label in [(121,'교정 범위 산출물'),(138,'승인된 범위 주장'),(12,'남은 우선 물리 의무'),(4,'OPEN 주장'),(932,'누적 생성 plot 쌍')]:body+=f'<div class="card"><strong>{val}</strong>{label}</div>'
body+='</div><div class="note">교정 산출물의 승인과 원래 물리적 가설의 인증은 별개다. 12개 물리 의무와 4개 OPEN 주장은 서로 중첩된다. 원래 물리적 최종 인증은 0개이며, 이번 통합에서 새 과학 plot이나 주장을 생성하지 않았다.</div><p><a href="tables/ITEMS134.csv">항목표 CSV</a> · <a href="tables/ITEMS134.json">정본 JSON</a> · <a href="historical/R109/index.html">보존된 R109 아틀라스</a></p>'
body+='<div class="filters"><label>검색<input id="query" type="search" placeholder="ID, 관측량, 결과, 원전"></label><label>분류<select id="family"><option value="">전체 G/L/Q</option><option>G</option><option>L</option><option>Q</option></select></label><label>연구축<select id="route"><option value="">전체 연구축</option>'+''.join('<option>'+esc(r)+'</option>' for r in sorted({i['route'] for i in items}))+'</select></label><label>물리 의무<select id="obligation"><option value="">전체 항목</option><option value="yes">우선 물리 의무 12개</option></select></label></div><p id="count" aria-live="polite">121개 항목</p><div class="scroll"><table id="catalog"><caption>원래 산출물별 승인된 정본</caption><thead><tr><th scope="col">ID</th><th scope="col">원래 산출물</th><th scope="col">정본</th><th scope="col">교정 결과·범위</th></tr></thead><tbody>'
for i in items:
    searchable=' '.join([i['id'],i['label'],i['route'],i['scope'],i['original_source']['member']]).lower()
    body+='<tr data-family="'+i['id'][0]+'" data-route="'+esc(i['route'])+'" data-obligation="'+('yes' if i['physical_priority_obligation'] else 'no')+'" data-search="'+esc(searchable)+'"><th scope="row"><a href="items/'+i['id']+'.html">'+i['id']+'</a></th><td>'+esc(i['label'])+'<br><span class="small">'+esc(i['route'])+'</span></td><td>R'+str(i['canonical_stage'])+'<br><span class="badge">승인</span>'+('<br><span class="small">물리 의무 유지</span>' if i['physical_priority_obligation'] else '')+'</td><td>'+esc(i['scope'])+'</td></tr>'
body+='</tbody></table></div><script>const inputs=["query","family","route","obligation"].map(x=>document.getElementById(x));function filter(){let[q,f,r,o]=inputs.map(x=>x.value.toLowerCase());let n=0;document.querySelectorAll("#catalog tbody tr").forEach(x=>{let ok=(!q||x.dataset.search.includes(q))&&(!f||x.dataset.family.toLowerCase()===f)&&(!r||x.dataset.route.toLowerCase()===r)&&(!o||x.dataset.obligation===o);x.hidden=!ok;if(ok)n++});document.getElementById("count").textContent=n+"개 항목"}inputs.forEach(x=>x.addEventListener("input",filter));</script>'
(D/'index.html').write_text(shell('정본 목록',body))
body='<h1>주장과 남은 물리적 의무</h1><p>승인된 범위 주장 138개, OPEN 4개, 이전의 제한된 부정 판정 2개를 원문 그대로 구분한다. 이 분류는 121개 산출물 승인과 별도다.</p><p><a href="tables/CLAIMS134.json">현재 주장 JSON</a> · <a href="tables/PHYSICAL_OBLIGATIONS134.json">원래 물리 의무 JSON</a></p><h2>물리 연구를 다시 시작할 조건</h2>'
for ob in obligations['items']:body+='<details><summary><a href="items/'+ob['id']+'.html">'+ob['id']+'</a> · '+esc(ob['gap'])+'</summary><p>'+esc(ob['original_acceptance'])+'</p><p><strong>재개:</strong> '+esc(ob['resume'])+'</p></details>'
body+='<h2>현재 주장 원문</h2>'
for c in sorted(claims,key=lambda c:(0 if c['status'].startswith('OPEN') else 1 if c['status'].startswith('REFUTED') else 2,c['id'])):
    body+='<details id="'+esc(c['id'])+'"><summary>'+esc(c['id'])+' · '+esc(c['status'])+'</summary><p>'+esc(c['claim'])+'</p><p><strong>범위:</strong> '+esc(c.get('limit',''))+'</p><p>항목: '+' · '.join('<a href="items/'+x+'.html">'+x+'</a>' for x in c.get('items',[]))+'</p><ul>'
    for e in c['resolved_evidence']:body+='<li>'+reflink(e,Path(e['source_relative_B']).name)+'<br><span class="small">SHA-256 '+e['sha256']+'</span></li>'
    body+='</ul></details>'
(D/'claims.html').write_text(shell('주장과 의무',body))
body='<h1>mcts_study 연구 종합</h1><p>원래 연구 corpus 60개 member의 identity와 24개 핵심 문서의 절·제목 대응을 보존했다. R109의 여덟 연구 절은 기초 종합으로 유지하고, 이후의 승인 결과를 아래 정본에 연결한다.</p><p><a href="historical/R109/study/REVISED_MQFT_STUDY.md">기초 연구 종합 원문</a> · <a href="historical/R109/study.html">24개 핵심 문서 절 대응</a> · <a href="historical/R109/study/STUDY_CORPUS.csv">60개 corpus CSV</a></p>'
sections=[
('유한 경로법칙과 작용','선택 확률의 정규화된 조건부 곱과 무차원 통계 작용, 실제 기록에 대응하는 생성함수·공분산·제약된 유효작용을 사용한다. Q43은 유한 복소 경로 진폭, 독립 소프트웨어 비율 보정, 위상 평균과 스칼라 Laplace 보정을 승인된 범위에서 제공한다.',['L16','Q21','Q32','Q43']),
('통계량과 온도 해석','방문 분포, 선택 확률, Shannon 정보, 점수 단위와 조건부 선택 척도를 분리한다. 독립적인 물리 에너지·온도 표준이 없는 관계는 점수 또는 선언된 참조 모형의 관계로 남는다.',['G01','G02','G03','L03','L04','L05']),
('공간 스케일과 임계성','실제 유한 크기·예산 진단과 명시적 Gibbs 참조 모형의 임계 결과를 함께 보존한다. R130–131의 교정 보고서는 독립 참조 지수·상관·위상 지도와 원래 native 전이의 남은 조건을 명시한다.',['L07','L17','L28','Q02','Q10','Q14','Q15','Q30','Q31']),
('재규격화·closure·기억','선언된 coarse map의 정확한 구조, 잘못된 고정점 후보의 제한된 반례, native 투영의 closure 실패를 보존한다. L44는 실제 controller tick에서 실행한 regenerative replay의 척도를 제시한다.',['L37','L39','L40','L43','L44']),
('비평형 사이클과 요동','R132는 유한 선언 모형의 실제 Otto/Carnot형 사이클, 독립 역방향 프로토콜, 일 분포와 선형 응답을 재산출했다. 원래 native Hamiltonian·열욕·계측의 물리적 식별은 별도 의무다.',['Q04','Q06','Q19','Q20']),
('복소 기록·정보·얽힘','정의된 PSD 상태와 subsystem에 대한 계산을 사용한다. Q36의 실제 공간 상태와 절단 기하, 측정·조건화·coherence의 구분을 보존하며 고전 기록만으로 물리 coherence를 인증하지 않는다.',['L15','Q35','Q36','Q37','Q40','Q45']),
('실제 탐색·학습·응용','실제 native 기록과 세대별 self-play·대조 탐색의 한정된 성과를 사용한다. 선언된 양자 모형의 계산 가능성과 같은 비용의 탐색 효용은 다른 판정이다.',['L31','L32','Q22','Q23','Q28']),
('현재 수렴과 재개','121개 교정 산출물은 정본으로 대응된다. 12개 우선 물리 의무, 4개 OPEN 주장, 2개 이전 부정 판정은 원문 조건과 함께 보존된다. 새로운 독립 물리 입력이 마련되면 해당 주장만 다시 연다.',['L07','L37','Q06','Q43'])]
for title,text,ids in sections:body+='<section><h2>'+esc(title)+'</h2><p>'+esc(text)+'</p><p>'+' · '.join('<a href="items/'+i+'.html">'+i+'</a>' for i in ids)+'</p></section>'
body+='<p>각 주장의 정확한 식·조건·수치 범위·원자료는 <a href="claims.html">현재 주장 원장</a>과 항목별 정본에 있다. 이 종합은 새로운 이론이나 원래 가설의 인증을 추가하지 않는다.</p>'
(D/'study.html').write_text(shell('연구 종합',body))
body='<h1>재현과 복원 경로</h1><p>아틀라스는 네트워크 없이 열 수 있다. 현재 정본의 원전·보고서·그림과 선택된 계산 근거를 포함하며, 대형 원자료는 정확한 경로·해시와 추적 가능한 경우 고정 커밋으로 연결한다.</p><h2>오프라인 검증</h2><pre>python3 verify_atlas.py</pre><p>121개 ID의 유일한 대응, 105+16 승인 선택, 94개 함수 범위와 27개 가이드 표지, 이미지 파일, 해시와 내부 링크를 확인한다. 이 검사는 원래 물리적 가설의 인증을 수행하지 않는다.</p><h2>역사적 계산 재실행</h2><p><a href="historical/R109/reproduce.html">R109에서 보존한 원래 실행 명령·입력표</a>. 이후 정본의 명령은 각 항목의 재현 절에 있다. 원래 절대 경로를 사용하는 스크립트는 격리된 복원 사본에 맞는 입력 바인딩이 필요하며 live checkout에서 맹목적으로 재실행하지 않는다.</p><h2>현재 단계 복원 검증</h2><p>RESTORE134 상위 패키지의 복원 스크립트와 영수증이 백업에서 Git 이력·현재 tree·선택된 근거를 복구하고 audit133.py를 재실행한 범위를 기록한다. 이 아틀라스의 존재만으로 전량 원자료 재실행을 주장하지 않는다.</p><p><a href="tables/ITEMS134.json">정본 원전·코드 연결</a> · <a href="tables/CLAIMS134.json">주장별 실제 근거 identity</a></p>'
(D/'reproduce.html').write_text(shell('재현 경로',body))
(D/'README.md').write_text('# MQFT canonical research atlas · RESTORE134\n\nOpen index.html. This portable atlas preserves the immutable R109 atlas once under historical/R109 and maps every original ID to 105 preserved accepted items plus 16 explicit accepted replacements.\n\nRun python3 verify_atlas.py for byte, identity, link and basic image checks. This package is a viewing and selected-evidence atlas; full historical raw computation is not embedded. Parent RESTORE134 restoration receipts state the independently tested recovery/replay scope.\n\nCounts/source mappings: tables/ITEMS134.json. Claims: tables/CLAIMS134.json. Remaining physical obligations: tables/PHYSICAL_OBLIGATIONS134.json. Original source excerpts: 94 functions + 27 guide labels; mcts_study: 60 members and 24 core section maps retained.\n\nNo new scientific plot or claim admitted by this integration. Corrected reports 121, scoped claims 138, OPEN 4, prior negative dispositions 2, priority physical obligations 12, original physical certifications 0. Counts are distinct semantic layers.\n')
data=read(S/'atlas_data134.json');data['status']='PAGES_BUILT_AWAITING_VERIFICATION';data['render_command']='python3 atlas_render134.py';(S/'atlas_data134.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
print('ATLAS_PAGES_BUILT',len(items),json.dumps(stats))
