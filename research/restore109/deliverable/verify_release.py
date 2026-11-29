"""Offline integrity and navigation verifier; not a physical or simulation rerun."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
import hashlib,json,csv,collections,sys
D=Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads((D/p).read_text())
class Parser(HTMLParser):
 def __init__(self):super().__init__(convert_charrefs=True);self.links=[];self.ids=set();self.duplicate=[]
 def handle_starttag(self,t,attrs):
  for k,v in attrs:
   if not v:continue
   if k in ('href','src'):self.links.append(v)
   if k=='id':
    if v in self.ids:self.duplicate.append(v)
    self.ids.add(v)
def main():
 m=read('RELEASE_MANIFEST.json');actual={p.relative_to(D).as_posix() for p in D.rglob('*') if p.is_file() and p.name!='RELEASE_MANIFEST.json' and '__pycache__' not in p.parts};assert set(m['files'])==actual
 for k,v in m['files'].items():
  p=D/k;assert p.is_file() and not p.is_symlink() and sha(p)==v['sha256'] and p.stat().st_size==v['bytes'],k
 items=read('tables/ITEMS109.json')['items'];c=read('tables/CLAIMS109.json');p=read('tables/PLOT_SELECTION109.json');assert len(items)==len({x['id'] for x in items})==121
 assert sum(x['status']=='CORRECTED_SCOPED_ARTIFACT' for x in items)==105 and sum(x['residual'] is not None for x in items)==16 and all(x['final_science']=='NOT_CERTIFIED' for x in items)
 assert sum(x['status'].startswith('OPEN') for x in c['historical_claims'])==6 and len(c['historical_claims'])==76 and len(c['new_claims'])==2
 assert len(p['figures'])==len({x['png_sha'] for x in p['figures']})==161 and len(p['animations'])==9
 for x in items:
  assert sha(D/x['source']['excerpt_path'])==x['source']['excerpt_sha']
  assert x['figures']
  assert (D/'items'/f'{x["id"]}.html').is_file()
  for f in x['figures']+x['supplementary']:
   assert f in p['figures'] and sha(D/f['png'])==f['png_sha'] and sha(D/f['pdf'])==f['pdf_sha']
  for a in x['animations']:assert a in p['animations']
 for f in p['figures']:
  assert sha(D/f['png'])==f['png_sha'] and sha(D/f['pdf'])==f['pdf_sha']
  with (D/f['png']).open('rb') as z:assert z.read(8)==b'\x89PNG\r\n\x1a\n'
  with (D/f['pdf']).open('rb') as z:assert z.read(5)==b'%PDF-'
 optional=False;frames=0
 try:
  from PIL import Image
  optional=True
 except ImportError:pass
 for a in p['animations']:
  f=D/a['path'];assert sha(f)==a['sha256']
  if optional:
   with Image.open(f) as im:
    assert im.n_frames==a['frames'];hs=[]
    for j in range(im.n_frames):im.seek(j);hs.append(hashlib.sha256(im.convert('RGB').tobytes()).hexdigest())
    assert hs==a['frame_rgb_sha256'] and len(set(hs))==len(hs);frames+=len(hs)
 pars={}
 for p0 in D.rglob('*.html'):
  a=Parser();a.feed(p0.read_text());assert not a.duplicate,(p0,a.duplicate);pars[p0.resolve()]=a
 nlinks=external=0
 for f,a in pars.items():
  for l in a.links:
   u=urlsplit(l)
   if u.scheme in ('https','http'):external+=1;continue
   assert not u.scheme and not u.netloc and not u.query,(f,l)
   t=(f.parent/unquote(u.path)).resolve() if u.path else f;assert t.is_relative_to(D) and t.is_file(),(f,l,t)
   if u.fragment and t.suffix=='.html':assert unquote(u.fragment) in pars[t].ids,(f,l)
   nlinks+=1
 assert len(pars)==125
 result=dict(status='PASS_OFFLINE_INTEGRITY',files=len(actual),bytes=sum(v['bytes'] for v in m['files'].values()),items=len(items),selected_static_pairs=len(p['figures']),animations=len(p['animations']),frames_checked=frames,frame_decoder_available=optional,html_pages=len(pars),local_links=nlinks,external_links_not_opened=external,scope='Byte identity, source/item counts and navigation; no re-execution or peer review.')
 print(json.dumps(result,indent=2,sort_keys=True))
if __name__=='__main__':main()
