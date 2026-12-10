// Preselect offers blocked by at most two secants joining distinct frame residues.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

constexpr int p=65537, h=p/2, side=2*p;
struct Point {int x,y;};
int mod(int64_t x){int residue=x%p;return residue<0?residue+p:residue;}
int main(){
    std::vector<int> inv(p),order(p-1);inv[1]=1;
    for(int a=2;a<p;a++) inv[a]=p-int(int64_t(p/a)*inv[p%a]%p);
    std::vector<std::array<Point,3>> frame(p);
    for(int a=1;a<p;a++){
        int r=(inv[a]+h)%p,count=0;
        for(int x:{a,a+p})for(int y:{r,r+p})
            if(!(h<x && x<=h+p && h<y && y<=h+p)) frame[a][count++]={x,y};
        if(count!=3)return 2;
    }
    std::iota(order.begin(),order.end(),1);
    std::mt19937 rng(823851);std::shuffle(order.begin(),order.end(),rng);
    for(int x,y;std::cin>>x>>y;){
        int u=mod(x),v=mod(y-h);
        if(!u||!v||mod(int64_t(u)*v)==1){std::cout<<x<<' '<<y<<'\n';continue;}
        int pole=inv[v],numerator=mod(int64_t(pole)*(pole-u)),hits=0;
        for(int a:order){
            if(a==pole)continue;
            int b=mod(pole+int64_t(numerator)*inv[a>=pole?a-pole:a-pole+p]);
            if(b<=a)continue;
            for(Point A:frame[a])for(Point B:frame[b])
                if(int64_t(A.x-x)*(B.y-y)==int64_t(B.x-x)*(A.y-y))++hits;
            if(hits>2)break;
        }
        if(hits<=2)std::cout<<x<<' '<<y<<'\n';
    }
}
