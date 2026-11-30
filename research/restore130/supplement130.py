from reference130 import *
from scipy.stats import t
def main():
 d=read(S/'DYNAMIC_COMPARISON130.json');prior=read(pin(U/'MC_STATS115.json'))['rows'];new=read(S/'DYNAMIC130.json')['groups']
 for x in d:
  p=next(z for z in prior if z['role']=='uniform' and z.get('x')==0 and z['L']==x['L'])
  f='bond' if x['observable']=='bond' else 'chi';n=1 if f=='bond' else x['L']**2
  v=p['ci'][f];a=next(z['metrics']['mean'] for z in new if z['L']==x['L'] and abs(z['K']-R['KC'])<1e-12 and z['observable']==x['observable'])
  oldse=(v[2]-v[1])/(2*t.ppf(.975,3)*n);se=math.hypot(oldse,a['se'])
  x.update(prior_SE=oldse,fresh_SE=a['se'],combined_SE=se,difference_over_combined_SE=(x['fresh']-x['prior'])/se)
 # Additional historical calibration only, after registered calculation. No new fit or gate.
 a=B/'mqft_restore79_20261127';m=read(a/'RUN_MANIFEST79.json');p=a/'CALIBRATION79.json'
 assert sha(p)==m['files'][p.name]
 z=read(p)
 summary=[]
 for q in z['results']:
  summary.append(dict(family=q['family'],models=[dict(name=v.get('model',v.get('name')),beta=v['beta'],conditional_KL=v['conditional_KL']) for v in q['models']]))
 dump(S/'SUPPLEMENT130.json',dict(status='ADDITIONAL_DESCRIPTIVE_CHECK',combined_differences=d,max_standardized_diff=max(abs(x['difference_over_combined_SE']) for x in d),calibration=dict(path=str(p.relative_to(B)),sha256=sha(p),manifest_sha=sha(a/'RUN_MANIFEST79.json'),known_beta=z['known_beta'],results=summary),scope='Independent mean difference/combined estimated SE descriptive, no t-test or stationarity claim. R79 historical calibration separately authenticated; added after registered production, no scientific gate changed.'))
 print('SUPPLEMENT',max(abs(x['difference_over_combined_SE']) for x in d),[(x['family'],[(a['name'],a['beta']) for a in x['models']]) for x in summary])
if __name__=='__main__':main()
