#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#include <omp.h>
using namespace std;
struct Job {int id,L,n,ne,burn,samples,blocks,chain; double K,H; uint64_t seed; vector<int> site;vector<double> field;vector<pair<int,int>> edge;};
struct RNG {uint64_t s; uint64_t next(){uint64_t z=(s+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}double u(){return (next()>>11)*0x1.0p-53;}};
int root(vector<int>&p,int i){while(p[i]!=i){p[i]=p[p[i]];i=p[i];}return i;}
void join(vector<int>&p,vector<int>&sz,int i,int j){i=root(p,i);j=root(p,j);if(i==j)return;if(sz[i]<sz[j])swap(i,j);p[j]=i;sz[i]+=sz[j];}
constexpr int D=20;
vector<array<double,D>> run(const Job&j){
 int n=j.n;RNG rng{j.seed};vector<int>s(n),p(n),sz(n),sg(n);vector<double> f(n),cx(n),sx(n),cy(n),sy(n);
 for(int i=0;i<n;i++){s[i]=j.chain==0?1:j.chain==1?-1:rng.u()<.5?-1:1;double x=2*acos(-1.)*(j.site[i]%j.L)/j.L,y=2*acos(-1.)*(j.site[i]/j.L)/j.L;cx[i]=cos(x);sx[i]=sin(x);cy[i]=cos(y);sy[i]=sin(y);}
 double bond=-expm1(-2*j.K);vector<array<double,D>>out(j.blocks);int per=j.samples/j.blocks;
 for(int t=0;t<j.burn+j.samples;t++){
  iota(p.begin(),p.end(),0);fill(sz.begin(),sz.end(),1);fill(f.begin(),f.end(),0.);
  for(auto [a,b]:j.edge)if(s[a]==s[b]&&rng.u()<bond)join(p,sz,a,b);
  for(int i=0;i<n;i++)f[root(p,i)]+=j.field[i]+j.H;
  for(int i=0;i<n;i++)if(p[i]==i){double v=f[i],pr=v>=0?1/(1+exp(-2*v)):exp(2*v)/(1+exp(2*v));sg[i]=rng.u()<pr?1:-1;}
  for(int i=0;i<n;i++)s[i]=sg[root(p,i)];
  if(t<j.burn)continue;
  double M=0,B=0,X=0,Y=0,U=0,V=0,F=0;
  for(int i=0;i<n;i++){M+=s[i];X+=s[i]*cx[i];Y+=s[i]*sx[i];U+=s[i]*cy[i];V+=s[i]*sy[i];F+=j.field[i]*s[i];}
  for(auto [a,b]:j.edge)B+=s[a]*s[b];
  double m=M/n,b=B/n,m2=m*m,ax=X/n,ay=Y/n,bx=U/n,by=V/n,ff=F/n;
  array<double,D>v{m,abs(m),m2,m2*m2,b,b*b,m*b,m2*b,m2*m2*b,ax,ay,bx,by,ax*ax+ay*ay,bx*bx+by*by,ff,ff*ff,b*ff,m*ff,m*m*m};
  auto &z=out[(t-j.burn)/per];for(int k=0;k<D;k++)z[k]+=v[k]/per;
 }
 return out;
}
int main(int argc,char**argv){
 if(argc!=3)return 2;ifstream in(argv[1]);int N;in>>N;vector<Job>jobs(N);
 for(auto &j:jobs){in>>j.id>>j.L>>j.n>>j.ne>>j.burn>>j.samples>>j.blocks>>j.chain>>j.K>>j.H>>j.seed;j.site.resize(j.n);j.field.resize(j.n);j.edge.resize(j.ne);for(int i=0;i<j.n;i++)in>>j.site[i]>>j.field[i];for(auto &e:j.edge)in>>e.first>>e.second;if(!in||j.K<0||j.samples%j.blocks)return 3;}
 vector<vector<array<double,D>>>out(N);
 #pragma omp parallel for schedule(dynamic)
 for(int k=0;k<N;k++){out[k]=run(jobs[k]);}
 ofstream f(argv[2]);f<<setprecision(17);
 for(int i=0;i<N;i++)for(size_t k=0;k<out[i].size();k++){f<<jobs[i].id<<' '<<k;for(double v:out[i][k])f<<' '<<v;f<<'\n';}
 if(!f)return 4;cerr<<"COMPLETED "<<N<<" chains\n";
}
