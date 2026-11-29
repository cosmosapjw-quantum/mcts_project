from policies113 import *
from collections import Counter,defaultdict
def one(r):
 j,tr=raw(r);m=tuple(j['moves']);g=r['family'];hist=defaultdict(list);n=Counter();w=defaultdict(float);s2=defaultdict(float);d=Counter();mx=Counter();out=[]
 es=tr['events']
 for h in range(0,len(es),4):
  k=Counter()
  for e in es[h:h+4]:
   path=tuple(e['actions']);a=path[0];z=float(e['root_value']);k[a]+=1;rank=k[a]
   base=(g,m,a,rank);local=tuple(hist[a]);state=(n[a],w[a].hex(),s2[a].hex(),d[a],mx[a])
   out.append((base,h,local,state,path,z))
  for e in es[h:h+4]:
   path=e['actions'];a=path[0];z=float(e['root_value']);n[a]+=1;w[a]+=z;s2[a]+=z*z;d[a]+=min(len(path),4);mx[a]=max(mx[a],min(len(path),4))
  for a,v in k.items():hist[a].append(v)
 return out
def main():
 t=time.monotonic();tables=[{}, {}, {}, {}];counts=[Counter() for _ in tables];witness=[None]*len(tables);maxgap=[-1.]*len(tables)
 for r in REG['rows']:
  for base,h,local,state,path,z in one(r):
   keys=[base+(local,),base+(state[0],),base+(state,),base+(h,state)]
   result=(path,z);ref=dict(raw_path=r['path'],h=h,history=list(local),state=list(state),path=list(path),mark=z,rank=base[-1],family=base[0],opening=list(base[1]),action=base[2])
   for j,key in enumerate(keys):
    c=tables[j].setdefault(key,{});counts[j]['events']+=1
    for y,(cnt,first) in c.items():
     counts[j]['pairs']+=cnt
     if y!=result:
      counts[j]['path_or_mark_mismatch']+=cnt;counts[j]['path_mismatch']+=cnt*int(y[0]!=path);counts[j]['mark_mismatch']+=cnt*int(y[1]!=z)
      gap=abs(y[1]-z)
      if gap>maxgap[j]:maxgap[j]=gap;witness[j]=dict(a=first,b=ref,mark_gap=gap)
     if first['h']!=h:counts[j]['different_clock_pairs_to_first_rep']+=cnt # descriptive; not exact all cross-clock pairs
    if result in c:c[result]=(c[result][0]+1,c[result][1])
    else:c[result]=(1,ref)
 labels=['local_positive_wave_multiplicity_history','local_count_only','local_N_W_S2_capped_depth_sum_max','same_clock_local_N_W_S2_capped_depth_sum_max']
 assert counts[0]['path_or_mark_mismatch']==0
 rows=[]
 for j,k in enumerate(labels):
  rows.append(dict(label=k,groups=len(tables[j]),multiple_output_groups=sum(len(v)>1 for v in tables[j].values()),counts=dict(counts[j]),max_mark_gap=maxgap[j] if maxgap[j]>=0 else 0.,witness=witness[j]))
 dump(S/'LOCAL_STATE113.json',dict(status='PASS_SCOPED',rows=rows,seconds=time.monotonic()-t,scope='Post-replay constructive reduction: given exact opening/evaluator/root action and within-wave local rank, positive per-branch multiplicity history ignoring empty waves is sufficient under source premises. Exact local-stat collision tests on sampled actual histories, not independent pair trials or full-tree root law. No train/test fit.'))
 print('LOCAL',rows,flush=True)
if __name__=='__main__':main()
