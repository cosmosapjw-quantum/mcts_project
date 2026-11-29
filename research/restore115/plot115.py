from common115 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
W=read(S/'WAVE115.json');M=read(S/'MC_STATS115.json');D=read(S/'SUMMARY115.json');G=read(S/'NATIVE_FIELD115.json')['groups'];R=read(S/'SCALING115.json')
KC=read(S/'MC_PLAN115.json')['KC'];U=[r for r in M['rows'] if r['role']=='uniform'];F=[r for r in M['rows'] if r['role']=='field_control'];figs=[]
def save(f,n,ids,scope):
 f.tight_layout();p=S/'plots'/n;f.savefig(str(p)+'.png',dpi=150);f.savefig(str(p)+'.pdf');plt.close(f)
 a=Path(str(p)+'.png');b=Path(str(p)+'.pdf')
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True);figs.append(dict(figure=n,ids=ids,png_sha=sha(a),pdf_sha=sha(b),scope=scope))
def curves(ax,key,yscale='linear',scale=0,coord='K'):
 for L in [8,12,16,24,32,48,64,96]:
  q=sorted([r for r in U if r['L']==L and r['obs'][key] is not None],key=lambda r:r[coord]);x=np.array([r[coord] for r in q]);y=np.array([r['obs'][key] for r in q])/L**scale
  ax.plot(x,y,'o',ms=3,label=f'L={L}',alpha=.85,ls='--' if L>=64 else '-')
 ax.set_yscale(yscale)
 ax.set_xlabel('Spatial coupling K' if coord=='K' else '(K−Kc) L')
 if coord=='K':ax.axvline(KC,color='gray',ls=':',lw=1)
f,ax=plt.subplots(2,2,figsize=(12,8));f.suptitle('Fixed-width native-conditioned spatial interaction: dilute limit, not a collective transition')
a=ax[0,0]
for b,label in [(0,'beta=0'),(1,'beta=10/3'),(3,'beta=16')]:
 q=[r for r in D['wave_groups'] if r['beta']==b];z=np.array([r['TV_rare_ci'] for r in q]);x=[r['L'] for r in q];a.errorbar(x,z[:,0,0],yerr=[z[:,0,0]-z[:,1,0],z[:,2,0]-z[:,0,0]],marker='o',label=label,capsize=3)
a.set(xlabel='Actual board side L',ylabel='TV(K=1 vs K=0, H=0)',title='800 native fields, geometry-block intervals');a.legend()
a=ax[0,1];q=D['uniform_wave'];x=[r['L'] for r in q];a.loglog(x,[r['rare'] for r in q],'o-',label='P(adjacent pair ≥1)');a.loglog(x,[r['TV'] for r in q],'s-',label='TV');a.loglog(x,24/np.array(x)**2,':',label='24/L²');a.set(xlabel='Uniform all-legal L',ylabel='Probability / TV',title='Exact finite-width reference');a.legend()
a=ax[1,0];a.plot(x,[r['scaled_TV'] for r in q],'o-',label='L² TV');a.axhline(q[-1]['leading_scaled_TV'],ls=':',c='gray',label='24(e−1)');a.plot(x,[r['scaled_rare'] for r in q],'s-',label='L² P(A>0)');a.axhline(24,ls=':',c='gray');a.set(xlabel='L',ylabel='Scaled probability / TV',title='Controlled dilute limit at K=1');a.legend()
a=ax[1,1]
for b in [0,1,3]:
 q=[r for r in W['rows'] if r['L']==21 and r['beta']==b];K=sorted(set(z['K'] for z in q[0]['results']))
 a.plot(K,[np.mean([z['cov'][0][0] for r in q for z in r['results'] if z['K']==k and z['H']==0]) for k in K],'o-',label=f'beta index {b}')
a.set(xlabel='K',ylabel='Var(A)',title='Exact finite conjugate response at L21');a.legend()
save(f,'critical_native_width4_contact_limit',['L07','L17','L28','Q02','Q10','Q14','Q30','Q31'],'Exact native frozen-wave marginal tilt; local interaction disappears in diffuse fixed-width limit, not all adaptive joint L/B limits.')
f,ax=plt.subplots(2,3,figsize=(15,8));f.suptitle('Q02 | Order, response and critical control in the declared spatial Gibbs extension')
curves(ax[0,0],'abs_m');ax[0,0].set(ylabel='E|m|',title='Uniform periodic reference: order');ax[0,0].legend(fontsize=7,ncol=2)
curves(ax[0,1],'capacity');ax[0,1].set(ylabel='K² Var(B)/n',title='Coupling capacity (zero field reference)')
curves(ax[0,2],'xiL');ax[0,2].set(ylabel='xi_2nd / L',title='Second-moment correlation length')
a=ax[1,0];q=read(S/'COMMON_GRID115.json');l=np.array([r['L'] for r in q['peaks']]);a.plot(1/l,[r['capacity'] for r in q['peaks']],'o-',label='Capacity grid max');a.plot(1/l,[r['chi_abs'] for r in q['peaks']],'s-',label='|m|-connected grid max')
for fieldname,m0 in [('binder','^'),('xiL','v')]:
 r=[v for v in q['crossings'] if v['observable']==fieldname and len(v['crossings'])==1];a.plot([1/v['L2'] for v in r],[v['crossings'][0]['linear'] for v in r],m0+'--',label=f'{fieldname} crossing')
a.axhline(KC,c='gray',ls=':',label='Exact reference Kc');a.set(xlabel='1/L (larger L for crossing)',ylabel='Coupling K',title='Independent common K grid excluding Kc');a.legend(fontsize=7)
a=ax[1,1];q=[r for r in F if r['L']==32];z=a.scatter([r['K'] for r in q],[r['H'] for r in q],c=[r['obs']['m'] for r in q],cmap='coolwarm',vmin=-1,vmax=1,s=95,edgecolors='black',lw=.3);a.scatter([KC],[0],marker='x',s=70,color='black',label='Kc,H=0');a.set(xlabel='Independent K',ylabel='Independent H',title='Measured finite order field, L32');a.legend(fontsize=7);f.colorbar(z,ax=a,label='E m')
curves(ax[1,2],'chi','log');ax[1,2].set(ylabel='n Var(m)',title='Conjugate susceptibility at H=0')
save(f,'Q02_actual_spatial_control_phase_response',['Q02','L17','Q10','L07'],'Canonical Q02 corrected scoped model: actual Gibbs sampling with explicit native-derived K0 law and independent spatial coupling. Uniform periodic critical point known, not native physical transition.')
f,ax=plt.subplots(2,2,figsize=(12,8));f.suptitle('Q30 | Critical scaling of the controlled reference, held-out L64 and L96')
curves(ax[0,0],'abs_m');ax[0,0].set(ylabel='E|m|',title='Raw data');ax[0,0].legend(fontsize=7,ncol=2)
curves(ax[0,1],'abs_m',scale=-.125,coord='x');ax[0,1].set(ylabel='L^(1/8) E|m|',title='Fixed known scaling variable')
curves(ax[1,0],'chi',scale=1.75,coord='x');ax[1,0].set(ylabel='L^(-7/4) chi',title='Susceptibility collapse')
a=ax[1,1];k=[r['field'] for r in R['collapse']];x=np.arange(4);a.bar(x-.25,[r['RMSE_scaled']['critical'] for r in R['collapse']],.24,label='Critical + 1/L');a.bar(x,[r['RMSE_scaled']['smooth'] for r in R['collapse']],.24,label='Smooth polynomial');a.bar(x+.25,[r['RMSE_scaled'] for r in D['alternative_fixed_width']],.24,label='Fixed-width spline');a.set(xticks=x,xticklabels=['|m|','chi','Binder','xi/L'],yscale='log',ylabel='Held-out RMSE in scaled units',title='Train L<=48, test L64/96');a.legend(fontsize=8)
save(f,'Q30_heldout_controlled_critical_collapse',['Q30','Q14','Q15','L07','L28'],'Canonical Q30 corrected scoped report for declared uniform Gibbs special case, explicit noncritical competitors and held-out sizes. Not native critical collapse or 3D universality.')
f,ax=plt.subplots(2,3,figsize=(15,8));f.suptitle('Native-derived fields vs uniform reference: explicit symmetry bias and response')
a=ax[0,0]
for b in [0,1,3]:
 q=[r for r in D['wave_groups'] if r['beta']==b];a.plot([r['L'] for r in q],[r['mean_native_field_m0'] for r in q],'o-',label=f'beta index {b}')
a.set(xlabel='Actual L',ylabel='Exact mean m at K=0',title='Poissonized native field bias, Jensen');a.legend()
for j,k in enumerate(['m','chi','capacity']):
 a=ax.flat[j+1]
 for b in [0,1,3]:
  q=[r for r in G if r['beta']==b and r['L']==21];i=q[0]['fields'].index(k);z=np.array([r['mean_ci'] for r in q]);a.plot([r['K'] for r in q],z[:,0,i],'o-',label=f'beta index {b}');a.fill_between([r['K'] for r in q],z[:,1,i],z[:,2,i],alpha=.1)
 a.axvline(KC,c='gray',ls=':');a.set(xlabel='K',ylabel=k,title='Native fields, open legal graph L21');a.legend(fontsize=7)
a=ax[1,1];q=D['scaling_fits'];x=np.arange(4)
for j,cor in enumerate([False,True]):
 z=[r for r in q if r['correction']==cor];y=np.array([r['estimate'] for r in z]);c=np.array([r['CI'] for r in z]);a.errorbar(x+(j-.5)*.17,y,yerr=[y-c[:,0],c[:,1]-y],fmt='o',label='1/L correction' if cor else 'Power only',capsize=3)
a.scatter(x,[.125,1.75,1,1],marker='x',c='black',label='Exact 2D reference');a.set(xticks=x,xticklabels=['beta/nu','gamma/nu','1/nu (m²)','1/nu (U)'],ylabel='Estimated exponent',title='Independent training-size fits');a.tick_params(axis='x',rotation=20);a.legend(fontsize=7)
a=ax[1,2];q=R['field_secants']
for L in [16,32]:
 r=[x for x in q if x['L']==L];a.plot([x['H'] for x in r],[x['secant']/x['chi_H0'] for x in r],'o-',label=f'L={L}')
a.axhline(1,c='gray',ls=':');a.set(xlabel='Finite |H|',ylabel='Secant / exact linear-response estimator',title='Field rounding, nonlinear response');a.legend()
save(f,'critical_native_field_bias_and_exponent_controls',['L07','L17','L28','Q02','Q10','Q14','Q31'],'Native-derived conditional Gibbs extension on open legal graphs; explicit occupancy bias and no inferred spontaneous symmetry breaking. Exponents only in uniform periodic special case.')
dump(S/'PLOT_MANIFEST115.json',dict(figures=figs,animations=[],sources={f:sha(S/f) for f in ['WAVE115.json','FIELDS115.json','MC_RUN115.json','MC_STATS115.json','SCALING115.json','NATIVE_FIELD115.json','SUMMARY115.json','INDEPENDENT115.json','ORIGINAL_SOURCE115.json','COMMON_GRID115.json','COMMON_GRID_CHECK115.json']},scope='Four distinct scientific pairs; two candidate canonical corrected reports. No native criticality certification.'))
print('PLOTS',len(figs),flush=True)
