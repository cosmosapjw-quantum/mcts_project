#!/usr/bin/env python3
"""Offline verifier for the final canonical atlas; never changes scientific status."""
from pathlib import Path
import csv,hashlib,json,sys
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
from collections import Counter
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
class Links(HTMLParser):
    def __init__(self):super().__init__();self.urls=[];self.ids=set();self.images=[];self.h1=0;self.lang=None;self.main=False
    def handle_starttag(self,t,attrs):
        d=dict(attrs)
        for k in ['href','src']:
            if k in d:self.urls.append(d[k])
        if 'id' in d:self.ids.add(d['id'])
        if t=='img':self.images.append(d)
        if t=='h1':self.h1+=1
        if t=='html':self.lang=d.get('lang')
        if t=='main':self.main=True
def main():
    checks={};fail=[]
    def check(ok,msg):
        if not ok:fail.append(msg)
    m=read(ROOT/'RELEASE_MANIFEST.json')
    for name,v in m['files'].items():
        p=ROOT/name;check(p.is_file(),f'missing:{name}')
        if p.is_file():check(sha(p)==v['sha256'],f'byte_identity:{name}')
    checks['manifest_files']=len(m['files'])
    data=read(ROOT/'tables/ITEMS134.json');items=data['items'];ids=[i['id'] for i in items]
    original=read(ROOT/'evidence/R79/ITEM_ACCEPTANCE79.json')['items'];omap={i['id']:i for i in original}
    cat=list(csv.DictReader((ROOT/'evidence/R69/ORIGINAL_TARGET_CATALOG.csv').open()))
    check(len(ids)==len(set(ids))==121,'item_count_or_duplicate')
    check(set(ids)==set(i['id'] for i in cat)==set(omap),'original_id_coverage')
    old=read(ROOT/'historical/R109/tables/ITEMS109.json')['items'];oldmap={i['id']:i for i in old}
    overrides={'Q36':114,'Q02':115,'Q30':115,'L44':117,'L07':130,'L17':130,'L28':130,'Q14':130,'Q15':130,'Q31':130,'L37':131,'Q10':131,'Q06':132,'Q19':132,'Q20':132,'Q43':133}
    check(set(overrides)=={i['id'] for i in old if i['status']!='CORRECTED_SCOPED_ARTIFACT'},'override_set')
    image_checks=[];figures={};animations={}
    for i in items:
        ident=i['id'];check(i['original_acceptance']==omap[ident]['final_acceptance'],f'original_criterion_changed:{ident}')
        check(i['original_science']=='NOT_CERTIFIED',f'physical_promotion:{ident}')
        check(i['corrected_status']=='ACCEPTED_CORRECTED_SCOPED_ARTIFACT',f'artifact_status:{ident}')
        check(i['canonical_stage']==overrides.get(ident,oldmap[ident]['stage']),f'canonical_selection:{ident}')
        check(bool(i['figures']),f'no_figure:{ident}')
        for key in ['canonical_report','canonical_receipt','theory','results']:
            e=i[key]
            if e.get('embedded'):check(sha(ROOT/e['embedded'])==e['sha256'],f'{key}_identity:{ident}')
        src=i['original_source'];check(sha(ROOT/src['excerpt_path'])==src['display_excerpt_sha256'],f'excerpt:{ident}')
        for f in i['figures']:
            for ext in ['png','pdf']:
                p=ROOT/f[ext];check(p.is_file() and sha(p)==f[ext+'_sha'],f'figure_identity:{ident}:{f[ext]}')
            figures[f['png']]=f
        for a in i['animations']:animations[a['path']]=a
    try:
        from PIL import Image,ImageSequence
        for name,f in figures.items():
            with Image.open(ROOT/name) as im:
                check(im.format=='PNG',f'png_format:{name}');check(min(im.size)>0,f'png_dimensions:{name}');im.verify()
            p=ROOT/f['pdf'];raw=p.read_bytes();check(raw.startswith(b'%PDF-') and b'%%EOF' in raw[-1024:],f'pdf_structure:{f["pdf"]}')
        for name,a in animations.items():
            with Image.open(ROOT/name) as im:
                check(im.format=='GIF',f'gif_format:{name}');check(im.n_frames==a['frames'],f'gif_frames:{name}')
                frame_hash=[hashlib.sha256(frame.convert('RGB').tobytes()).hexdigest() for frame in ImageSequence.Iterator(im)]
                if a.get('frame_rgb_sha256'):check(frame_hash==a['frame_rgb_sha256'],f'gif_rgb_identity:{name}')
        checks['image_decoding']='PIL PNG/GIF all selected; PDF header/EOF only'
    except ImportError:
        checks['image_decoding']='NOT_RUN_PIL_UNAVAILABLE'
    checks['canonical_png_pdf_pairs']=len(figures);checks['canonical_gifs']=len(animations)
    claims=read(ROOT/'tables/CLAIMS134.json');cs=claims['claims'];cids=[c['id'] for c in cs]
    check(len(cids)==len(set(cids))==144,'claim_ids')
    counts=Counter('accepted' if c['status'].startswith('ACCEPTED') else 'open' if c['status'].startswith('OPEN') else 'negative' if c['status'].startswith('REFUTED') else 'unknown' for c in cs)
    check(counts=={'accepted':138,'open':4,'negative':2},'claim_status_counts')
    evidence_occurrences=0;missing_links=[]
    for c in cs:
        check(set(c.get('items',[]))<=set(ids),f'claim_item:{c["id"]}')
        for e in c['resolved_evidence']:
            evidence_occurrences+=1
            if e.get('embedded'):check(sha(ROOT/e['embedded'])==e['sha256'],f'claim_evidence:{c["id"]}:{e["embedded"]}')
            else:check(bool(e.get('source_relative_B') and e.get('sha256')),f'claim_evidence_missing_identity:{c["id"]}')
    ob=read(ROOT/'tables/PHYSICAL_OBLIGATIONS134.json')
    check(len(ob['items'])==12,'physical_obligation_count')
    check(set(ob['open_claims'])=={c['id'] for c in cs if c['status'].startswith('OPEN')},'open_claim_set')
    check(set(ob['negative_dispositions'])=={c['id'] for c in cs if c['status'].startswith('REFUTED')},'negative_set')
    for x in ob['items']:check(x['original_acceptance']==omap[x['id']]['final_acceptance'],f'obligation_criterion:{x["id"]}')
    check(len(claims['bare_reference_resolutions'])==6,'bare_reference_count')
    for r in claims['bare_reference_resolutions']:check(r['resolved'].startswith('mqft_restore90_20261128/'),'bare_reference_resolution')
    checks['claim_evidence_occurrences']=evidence_occurrences
    parsers={}
    for p in ROOT.rglob('*.html'):
        q=Links();q.feed(p.read_text());parsers[p.resolve()]=q
    links=0;external=0;fragments=0
    for p,q in parsers.items():
        for url in q.urls:
            u=urlsplit(url)
            if u.scheme or u.netloc:external+=1;continue
            target=(p.parent/unquote(u.path)).resolve() if u.path else p
            check(target.is_relative_to(ROOT),f'link_outside:{p.relative_to(ROOT)}:{url}')
            check(target.is_file(),f'broken_link:{p.relative_to(ROOT)}:{url}');links+=1
            if u.fragment and target.suffix=='.html':
                fragments+=1;check(target in parsers and unquote(u.fragment) in parsers[target].ids,f'fragment:{p.relative_to(ROOT)}:{url}')
    current_pages=[ROOT/'index.html',ROOT/'study.html',ROOT/'claims.html',ROOT/'reproduce.html']+list((ROOT/'items').glob('*.html'))
    for p in current_pages:
        q=parsers[p.resolve()];check(q.lang=='ko' and q.main and q.h1==1,f'page_structure:{p.name}')
        for img in q.images:check(bool(img.get('alt')),f'missing_alt:{p.name}')
    checks.update(html_files=len(parsers),local_html_links=links,local_fragments=fragments,external_links_not_network_checked=external,
                  current_pages=len(current_pages),claim_status_counts=dict(counts),item_ids=sorted(ids),counts=data['counts'])
    result={'status':'PASS_SCOPED' if not fail else 'FAIL','failures':fail,'checks':checks,
            'limitations':['External network URLs not requested or checked; local evidence bytes checked.',
             'PDF integrity checked by header/EOF; scientific figure content reused with immutable hashes.',
             'Full historical simulation and original physical hypotheses not tested by this atlas verifier.']}
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if not fail else 1
if __name__=='__main__':sys.exit(main())
