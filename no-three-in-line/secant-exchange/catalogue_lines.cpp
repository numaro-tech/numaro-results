// Emit every binding line containing at least two proposed sites and their old neighbors.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>
int main(int argc,char**argv){
    if(argc!=4 && argc!=6)return 2;
    int shard=argc==6?std::stoi(argv[4]):0,workers=argc==6?std::stoi(argv[5]):1;
    if(workers<=0||shard<0||shard>=workers)return 2;
    int side=std::stoi(argv[1]);std::ifstream csv(argv[2]),offers(argv[3]);
    std::string line;std::getline(csv,line);
    std::unordered_set<int64_t> old;
    for(int x,y;csv>>x;){char comma;if(!(csv>>comma>>y)||comma!=',')return 2;old.insert(int64_t(x)*side+y);}
    using P=std::pair<int,int>;std::vector<P> pts;
    while(std::getline(offers,line)){std::istringstream input(line);int x,y;if(!(input>>x>>y))return 2;pts.emplace_back(x,y);}
    std::vector<std::tuple<int,int,int>> dirs;dirs.reserve(pts.size());
    std::vector<P> hits;
    auto inside=[&](int x,int y){return unsigned(x)<unsigned(side)&&unsigned(y)<unsigned(side);};
    for(int i=shard;i<int(pts.size());i+=workers){
        auto [x,y]=pts[i];dirs.clear();
        for(int j=0;j<int(pts.size());++j)if(i!=j){
            int a=pts[j].first-x,b=pts[j].second-y,d=std::gcd(a,b);
            if(a<0||(!a&&b<0))d=-d;
            dirs.emplace_back(a/d,b/d,j);
        }
        std::sort(dirs.begin(),dirs.end());
        for(size_t t=0;t<dirs.size();){
            auto [a,b,j]=dirs[t];size_t e=t+1;
            while(e<dirs.size()&&std::get<0>(dirs[e])==a&&std::get<1>(dirs[e])==b)++e;
            if(i<j){
                hits.clear();
                for(int sign:{-1,1})for(int u=x+sign*a,v=y+sign*b;inside(u,v);u+=sign*a,v+=sign*b)
                    if(old.count(int64_t(u)*side+v))hits.emplace_back(u,v);
                if(hits.size()>2)return 3;
                if(e-t+1+hits.size()>2){
                    std::cout<<e-t+1<<' '<<i;
                    for(size_t s=t;s<e;++s)std::cout<<' '<<std::get<2>(dirs[s]);
                    for(auto [u,v]:hits)std::cout<<' '<<u<<' '<<v;
                    std::cout<<'\n';
                }
            }
            t=e;
        }
    }
}
