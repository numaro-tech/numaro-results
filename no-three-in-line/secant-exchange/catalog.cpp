// Recover every occupied pair blocking an offered site, stopping after the third pair.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <utility>
#include <vector>
constexpr int p=65537,n=2*p,h=p/2;
struct Pt {int x,y;};
int mod(int64_t x){int r=x%p;return r<0?r+p:r;}
bool on_frame(int x,int y){return x>=0&&y>=0&&x<n&&y<n&&!(h<x&&x<=h+p&&h<y&&y<=h+p)&&mod(int64_t(x)*(y-h))==1;}
int main(int argc,char**argv){
 if(argc!=2)return 2;
 std::ifstream in(argv[1]);int prime,deleted,count;
 if(!(in>>prime>>deleted>>count)||prime!=p||deleted)return 2;
 std::vector<Pt> extras(count);for(auto& pt:extras)if(!(in>>pt.x>>pt.y))return 2;
 std::vector<int> inv(p),root(p,-1);inv[1]=1;
 for(int a=0;a<p;a++){if(a>1)inv[a]=p-int(int64_t(p/a)*inv[p%a]%p);root[int64_t(a)*a%p]=a;}
 std::vector<std::array<Pt,3>> frame(p);
 for(int a=1;a<p;a++){int i=0,r=(inv[a]+h)%p;for(int x:{a,a+p})for(int y:{r,r+p})if(on_frame(x,y))frame[a][i++]={x,y};if(i!=3)return 2;}
 auto walk=[&](Pt q,int dx,int dy,auto accept){
  int A=mod(int64_t(dx)*dy),B=mod(int64_t(dx)*(q.y-h)+int64_t(dy)*q.x),C=mod(int64_t(q.x)*(q.y-h)-1);
  int roots[2],size=0;
  if(A){int s=root[mod(int64_t(B)*B-4LL*A*C)];if(s<0)return;int v=inv[mod(2*A)];roots[size++]=mod(int64_t(-B+s)*v);if(s)roots[size++]=mod(int64_t(-B-s)*v);}
  else if(B)roots[size++]=mod(-int64_t(C)*inv[B]);
  else if(!C)std::abort();
  for(int j=0;j<size;j++)for(int wrap=-2;wrap<=1;wrap++){int t=roots[j]+wrap*p;int64_t x=q.x+int64_t(t)*dx,y=q.y+int64_t(t)*dy;if(x>=0&&x<n&&y>=0&&y<n&&on_frame(x,y))accept(Pt{int(x),int(y)});}
 };
 std::vector<std::pair<int64_t,Pt>> rays; rays.reserve(count);
 for(Pt q;std::cin>>q.x>>q.y;){
  auto u=mod(q.x),v=mod(q.y-h);if(!u||!v||mod(int64_t(u)*v)==1)return 3;
  std::vector<std::pair<Pt,Pt>> conflicts;
  // Coincident residues in the frame differ by p in one or both coordinates.
  for(auto [dx,dy]:{Pt{1,0},Pt{0,1},Pt{1,1},Pt{1,-1}}){
   std::vector<Pt> points;walk(q,dx,dy,[&](Pt a){points.push_back(a);});
   for(size_t i=0;i<points.size();i++)for(size_t j=0;j<i;j++)
    if(mod(points[i].x-points[j].x)==0 && mod(points[i].y-points[j].y)==0)conflicts.emplace_back(points[i],points[j]);
  }
  rays.clear();
  for(auto e:extras){
   if(conflicts.size()>2)break;
   int dx=e.x-q.x,dy=e.y-q.y,g=std::gcd(dx,dy);if(!g)return 3;if(dx<0||(!dx&&dy<0))g=-g;dx/=g;dy/=g;
   walk(q,dx,dy,[&](Pt a){conflicts.emplace_back(e,a);});
   rays.emplace_back(int64_t(dx)*(2*n+1)+dy,e);
  }
  if(conflicts.size()>2)continue;
  std::sort(rays.begin(),rays.end(),[](auto a,auto b){return a.first<b.first;});
  for(size_t i=1;i<rays.size();i++)if(rays[i].first==rays[i-1].first)conflicts.emplace_back(rays[i].second,rays[i-1].second);
  if(conflicts.size()>2)continue;
  int pole=inv[v],numerator=mod(int64_t(pole)*(pole-u));
  for(int a=1;a<p && conflicts.size()<=2;a++){
   if(a==pole)continue;
   int b=mod(pole+int64_t(numerator)*inv[a>=pole?a-pole:a-pole+p]);if(b<=a)continue;
   for(auto A:frame[a])for(auto B:frame[b])
    if(int64_t(A.x-q.x)*(B.y-q.y)==int64_t(B.x-q.x)*(A.y-q.y))conflicts.emplace_back(A,B);
  }
  if(conflicts.size()<=2){
   std::cout<<q.x<<' '<<q.y;
   for(auto [a,b]:conflicts)std::cout<<' '<<a.x<<' '<<a.y<<' '<<b.x<<' '<<b.y;
   std::cout<<'\n';
  }
 }
}
