// Count double-occupied lines through each offered site for a prefix of directions.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>

struct Point { int x,y; };
int main(int argc, char **argv) {
    if (argc != 7) return 2;
    std::ifstream board(argv[1]), menu(argv[2]);
    int p, removed, count;
    if (!(board >> p >> removed >> count) || removed || !menu) return 2;
    const int radius=std::stoi(argv[3]), shard=std::stoi(argv[4]), workers=std::stoi(argv[5]), cap=std::stoi(argv[6]);
    int n=2*p, h=p/2;
    std::vector<int> inverse(p); inverse[1]=1;
    for(int i=2;i<p;i++) inverse[i]=p-int(int64_t(p/i)*inverse[p%i]%p);
    std::vector<Point> old, offered;
    for(int x=0;x<n;x++) if(x%p) {
        int y=(inverse[x%p]+h)%p;
        for(int v:{y,y+p}) if(!(h<x && x<=h+p && h<v && v<=h+p)) old.push_back({x,v});
    }
    for(int i=0,x,y;i<count;i++) {if(!(board>>x>>y))return 2;old.push_back({x,y});}
    for(int k=0,x,y;menu>>x>>y;k++) if(k%workers==shard) offered.push_back({x,y});
    std::vector<int> live(offered.size()), hits(offered.size()); std::iota(live.begin(),live.end(),0);
    for(int k=1;k<=radius;k++) for(int a=0;a<=k;a++) for(int b=-k;b<=k;b++) {
        if((!a && b<=0)||std::max(a,std::abs(b))!=k||std::gcd(a,b)!=1) continue;
        int offset=std::max(0,-b)*(n-1);
        std::vector<uint8_t> density((a+std::abs(b))*(n-1)+1);
        for(auto q:old) ++density[a*q.x+b*q.y+offset];
        size_t kept=0;
        for(int id: live) {
            auto q=offered[id];
            if(density[a*q.x+b*q.y+offset]>=2) ++hits[id];
            if(hits[id]<=cap) live[kept++]=id;
        }
        live.resize(kept);
    }
    for(int id:live) std::cout<<offered[id].x<<' '<<offered[id].y<<'\n';
}
