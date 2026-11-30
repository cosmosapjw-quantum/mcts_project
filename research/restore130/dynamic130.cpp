#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>
#include <omp.h>
using namespace std;
struct Job {int id,L,chain,burn,samples;double K;uint64_t seed;};
struct RNG {uint64_t s; uint64_t next(){uint64_t z=(s+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}double u(){return (next()>>11)*0x1.0p-53;}};
int root(vector<int>&p,int i){while(p[i]!=i){p[i]=p[p[i]];i=p[i];}return i;}
void join(vector<int>&p,vector<int>&sz,int i,int j){i=root(p,i);j=root(p,j);if(i==j)return;if(sz[i]<sz[j])swap(i,j);p[j]=i;sz[i]+=sz[j];}
vector<int32_t> run(const Job&j){
 int L=j.L,n=L*L;RNG rng{j.seed};vector<int>s(n),p(n),sz(n),sg(n);vector<pair<int,int>>e;e.reserve(2*n);
 for(int y=0;y<L;y++)for(int x=0;x<L;x++){int i=y*L+x;e.emplace_back(i,y*L+(x+1)%L);e.emplace_back(i,((y+1)%L)*L+x);s[i]=j.chain==0?1:j.chain==1?-1:(rng.u()<.5?-1:1);}
 double bond=-expm1(-2*j.K);vector<int32_t>out(2*j.samples);
 for(int t=0;t<j.burn+j.samples;t++){
  iota(p.begin(),p.end(),0);fill(sz.begin(),sz.end(),1);
  for(auto [a,b]:e)if(s[a]==s[b]&&rng.u()<bond)join(p,sz,a,b);
  for(int i=0;i<n;i++)if(p[i]==i)sg[i]=rng.u()<.5?1:-1;
  for(int i=0;i<n;i++)s[i]=sg[root(p,i)];
  if(t<j.burn)continue;
  int M=accumulate(s.begin(),s.end(),0),B=0;for(auto[a,b]:e)B+=s[a]*s[b];
  out[2*(t-j.burn)]=M;out[2*(t-j.burn)+1]=B;
 }
 return out;
}
int main(int argc,char**argv){
 if(argc!=3)return 2;ifstream in(argv[1]);int N;in>>N;vector<Job>jobs(N);
 for(auto&j:jobs){in>>j.id>>j.L>>j.K>>j.chain>>j.seed>>j.burn>>j.samples;if(!in||j.id<0||j.id>=N||j.L<2||j.samples<1||j.K<0)return 3;}
 vector<vector<int32_t>>out(N);
 #pragma omp parallel for schedule(dynamic)
 for(int k=0;k<N;k++)out[k]=run(jobs[k]);
 ofstream f(argv[2],ios::binary);for(int i=0;i<N;i++)f.write(reinterpret_cast<const char*>(out[i].data()),out[i].size()*sizeof(int32_t));
 if(!f)return 4;cerr<<"COMPLETED "<<N<<" chains\n";
}
