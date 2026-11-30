from wave125 import *
import csv
def main():
 rows=list(csv.DictReader(open(S/'WAVE_CASES125.csv')))
 data=np.load(S/'WAVE_PMFS125.npz');rr=[]
 for r in rows:
  if float(r['alpha'])!=2 or r['schedule']=='seq':continue
  om,lam,rho=[float(r[k]) for k in ('omega','lam','rho')];mode=r['schedule'];L=data[r['key']+'_limit'];seq=data[r['key']+'_seq'];pm=startup_moments(om,mode)[3]
  v=float(L[:-1][I==1].sum());u=float(seq[:-1][I==1].sum());pred=(1-pm)*math.exp(-lam*om*rho);pred_seq=math.exp(-lam*om*rho)
  assert abs(v-pred)<=L[-1]+2e-13 and abs(u-pred_seq)<=seq[-1]+2e-13
  lower=pm*math.exp(-lam*om*rho);d=float(r['limit_seq_joint_tv'])
  assert d+L[-1]+seq[-1]+1e-13>=lower
  rr.append(dict(key=r['key'],f=float(r['f']),rho=rho,theta=float(r['theta']),schedule=mode,multi=pm,p_plus1_wave=pred,p_plus1_seq=pred_seq,joint_tv_lower=lower,capped_joint_tv=d,residual_wave=abs(v-pred),residual_seq=abs(u-pred_seq)))
 write(S/'CRITICAL_DISCRIMINATOR125.csv',rr)
 dump(S/'COROLLARY125.json',dict(status='PASS_SCOPED',scope='Post-theory corollary; no change to registered cases or gates. I(t) marginal pure birth rate lambda*omega/i. Distinguishes critical laws even when P(total=1) matches.',cases=len(rr),max_residual=max(max(r['residual_wave'],r['residual_seq']) for r in rr),file_sha=sha(S/'CRITICAL_DISCRIMINATOR125.csv')))
 print('COROLLARY',len(rr))
if __name__=='__main__':main()
