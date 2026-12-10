#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
using namespace std;
struct P {int x,y;};
struct Ratio {int s,t,weight;};
struct Level {int k,score;};
int main(int argc,char**argv){
 if(argc!=9 && argc!=10)return 2;
 int inner_radius=argc==10?stoi(argv[9]):-1;
 ifstream in(argv[1]);int p,removed,count;if(!(in>>p>>removed>>count)||removed)return 3;
 int first=stoi(argv[2]),last=stoi(argv[3]),radius=stoi(argv[4]),shard=stoi(argv[5]),workers=stoi(argv[6]),steps=stoi(argv[7]),seed=stoi(argv[8]);
 int h=p/2;vector<P> old(count);for(auto& pt:old)in>>pt.x>>pt.y;
 auto mod=[p](int64_t a){int r=a%p;return r<0?r+p:r;};
 vector<int> inv(p,0),root(p,-1);inv[1]=1;
 for(int i=1;i<p;i++){if(i>1)inv[i]=p-int(int64_t(p/i)*inv[p%i]%p);root[int64_t(i)*i%p]=i;}
 vector<Ratio> ratios;
 for(int t=1;t<=12;t++)for(int s=-t;s<t;s++)if(s&&gcd(s,t)==1)
  ratios.push_back({s,t,10000/(t*t)});
 vector<Level> levels;
 for(int k=2;k<p;k++){int score=0;for(auto [s,t,w]:ratios){
  int delta=mod(int64_t(k-1)*mod(int64_t(s-t)*(s-t)*k-int64_t(s+t)*(s+t)));
  if(root[delta]>=0)score+=w;
 }levels.push_back({k,score});}
 sort(levels.begin(),levels.end(),[](auto a,auto b){return a.score!=b.score?a.score<b.score:a.k<b.k;});
 mt19937 rng(seed);int tried=0,passed=0;
 for(int idx=first+shard;idx<last&&idx<int(levels.size());idx+=workers){
  int k=levels[idx].k; vector<pair<int,int>> pairs;vector<bool> used(p);
  auto put=[&](int i){
   if(!i||used[i]||mod(int64_t(k)*i)==1)return;
   int j=mod(int64_t(i-1)*inv[mod(int64_t(k)*i-1)]);
   if(!j||i==j)return;
   used[i]=used[j]=true;pairs.push_back({i,j});
  };
  // Give simple ratios first chance to block a site.
  for(int t=1;t<=65;t++)for(int s=-t;s<t;s++)if(s&&gcd(s,t)==1){
    int prod=mod(int64_t(k-1)*inv[mod(s*t)]),lin=mod(-int64_t(s+t)*prod);
    int delta=mod(int64_t(lin)*lin-4LL*k*prod),r=root[delta];if(r<0)continue;
    for(int z:{r,-r})put(mod(1LL+s*int64_t(mod(int64_t(lin+z)*inv[mod(2*k)]))));
  }
  if(steps>0 && steps<p/4){
   while(int(pairs.size())<steps)put(1+int(rng()%(p-1)));
  }else{
   vector<int> rest(p-1);iota(rest.begin(),rest.end(),1);shuffle(rest.begin(),rest.end(),rng);
   for(int i:rest)put(i);
  }
  if(steps>0&&int(pairs.size())>steps)pairs.resize(steps);
  struct Pair {int i,j,ix,jx;};vector<Pair> loop;
  for(auto [i,j]:pairs)loop.push_back({i,j,inv[i],inv[j]});
  auto lifts=[&](int u,int ui,int i,int ri,array<P,4>& arr){
   int x=mod(int64_t(i)*u),y=mod(h+int64_t(ri)*ui),sz=0;
   for(int a:{x,x+p})for(int b:{y,y+p})if(!(h<a&&a<=h+p&&h<b&&b<=h+p))arr[sz++]={a,b};return sz;
  };
  for(int dx=-radius;dx<=radius;dx++){
   int u=mod(dx);if(!u)continue;
   int y=h+1+mod(int64_t(k)*inv[u]-1);
   if(abs(y-p)>radius || max(abs(dx),abs(y-p))<=inner_radius)continue;
   int x=p+dx;tried++;bool ok=true;
   for(auto [i,j,ix,jx]:loop){
    array<P,4>A,B;int a=lifts(u,inv[u],i,ix,A),b=lifts(u,inv[u],j,jx,B);
    for(int s=0;s<a&&ok;s++)for(int t=0;t<b;t++)if(int64_t(A[s].x-x)*(B[t].y-y)==int64_t(B[t].x-x)*(A[s].y-y)){ok=false;break;}
    if(!ok)break;
   }
   if(ok){cout<<x<<" "<<y<<"\n";passed++;}
  }
 }
 cerr<<tried<<" tested, "<<passed<<" survived\n";
}
