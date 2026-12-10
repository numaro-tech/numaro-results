// Filter additions to the centred reciprocal frame using exact modular intersections.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <vector>
struct Point {int x,y;};
struct Direction {int a,b, inv2ab;};
int main(int argc,char**argv){
    if(argc!=7 && argc!=8)return 2;
    std::ifstream input(argv[1]);
    int p,nr,na;
    if(!(input>>p>>nr>>na)||nr)return 2;
    int side=2*p,h=p/2, trials=std::stoi(argv[2]),radius=std::stoi(argv[3]),height=std::stoi(argv[4]);
    std::mt19937 rng(std::stoul(argv[5]));
    std::vector<Point> extras(na),base;
    for(auto &q:extras)input>>q.x>>q.y;
    auto mod=[&](int64_t x){return int((x%p+p)%p);};
    std::vector<int> root(p,-1),inv(p);
    inv[1]=1;
    for(int u=0;u<p;u++){
        root[int64_t(u)*u%p]=u;
        if(u>1)inv[u]=p-int(int64_t(p/u)*inv[p%u]%p);
    }
    auto baseAt=[&](int x,int y){return x>=0&&y>=0&&x<side&&y<side &&
        !(h<x&&x<=h+p&&h<y&&y<=h+p) && mod(int64_t(x)*(y-h))==1;};
    for(int x=0;x<side;x++)if(x%p){
        int y=(inv[x%p]+h)%p;
        for(int v:{y,y+p})if(baseAt(x,v))base.push_back({x,v});
    }
    std::vector<Direction> directions;
    for(int k=1;k<=height;k++)for(int a=1;a<=k;a++)for(int b=-k;b<=k;b++){
        if(b&&std::max(a,std::abs(b))==k&&std::gcd(a,b)==1)
            directions.push_back({a,b,inv[mod(2LL*a*b)]});
    }
    size_t slots=1;
    while(slots<4*(base.size()+extras.size()+2048))slots*=2;
    std::vector<uint64_t> keys(slots);
    std::vector<uint32_t> seen(slots);
    uint32_t generation=0;
    auto exact=[&](int x,int y){
        if(!++generation){std::fill(seen.begin(),seen.end(),0);++generation;}
        auto push=[&](Point q){
            int a=q.x-x,b=q.y-y,d=std::gcd(a,b);
            if(!d)return false;
            if(a<0||(!a&&b<0))d=-d;
            uint64_t key=uint64_t(a/d)*(2*side+1)+int64_t(b/d)+side;
            uint64_t hash=key;
            hash=(hash^(hash>>30))*0xbf58476d1ce4e5b9ULL;
            hash=(hash^(hash>>27))*0x94d049bb133111ebULL;
            size_t pos=(hash^(hash>>31))&(slots-1);
            while(seen[pos]==generation){
                if(keys[pos]==key)return false;
                pos=(pos+1)&(slots-1);
            }
            seen[pos]=generation;keys[pos]=key;return true;
        };
        for(auto q:extras)if(!push(q))return false;
        for(auto q:base)if(!push(q))return false;
        return true;
    };
    struct Ratio {int s,t, invProduct;};
    std::vector<Ratio> ratios;
    for(int k=2;k<=24;k++)for(int s=-k;s<k;s++)for(int t=1;t<=k;t++){
        if(s==0||s>=t||std::max(std::abs(s),t)!=k||std::gcd(s,t)!=1)continue;
        ratios.push_back({s,t,inv[mod(s*t)]});
    }
    int screened=0;
    bool boundary=argc==8&&std::string(argv[7])=="boundary";
    bool menu=argc==8&&!boundary;
    std::ifstream offers;if(menu)offers.open(argv[7]);
    if(boundary)trials=8*p;
    for(int t=0;t<trials;t++){
        int x=p+int(rng()%(2*radius+1))-radius, y=p+int(rng()%(2*radius+1))-radius;
        if(menu){if(!(offers>>x>>y))break;
            if(exact(x,y)){
                extras.push_back({x,y});
                std::cout<<"menu accepted "<<x<<' '<<y<<std::endl;
            }
            continue;
        }
        if(boundary) {
            switch(t/side) {
                case 0:x=0;y=t%side;break;
                case 1:x=t%side;y=h;break;
                case 2:x=t%side;y=h+p;break;
                default:x=p;y=t%side;break;
            }
            if(x!=0&&x!=p&&(x<=h||x>h+p))continue;
            if(y!=h&&y!=h+p&&(y<=h||y>h+p))continue;
            int col=(x==0||x==p)?0:1,row=(y==h||y==h+p)?0:1;
            for(auto q:extras){col+=q.x==x;row+=q.y==y;}
            if(col>=2||row>=2)continue;
        }else if(x<=h||y<=h||x>h+p||y>h+p)continue;
        int xr=x%p,yr=mod(y-h),c=mod(int64_t(xr)*yr-1);
        bool reject=false;
        for(auto dir:directions){
            int a=dir.a,b=dir.b;
            // Each residue root represents all physical points on this ordinary line.
            int v=mod(int64_t(a)*yr+int64_t(b)*xr);
            int disc=mod(int64_t(v)*v-4LL*a*b*c);
            int r=root[disc];
            if(r<0)continue;
            int count=0;
            for(int sign:{1,-1}){
                if(!r&&sign<0)break;
                int u=mod(int64_t(-v+sign*r)*dir.inv2ab);
                for(int s:{u,u-p,u+p,u-2*p}){
                    int64_t X=x+int64_t(a)*s,Y=y+int64_t(b)*s;
                    if(X<0||Y<0||X>=side||Y>=side)continue;
                    if(!(h<X&&X<=h+p&&h<Y&&Y<=h+p))++count;
                }
            }
            if(count>=2){reject=true;break;}
        }
        if(reject)continue;
        // For each spacing ratio solve for the displacement rather than the direction.
        if(yr && c)for(auto ratio:ratios){
            int s=ratio.s,t=ratio.t,product=mod(int64_t(c)*ratio.invProduct);
            int linear=mod(-int64_t(s+t)*product);
            int disc=mod(int64_t(linear)*linear-4LL*yr*xr%p*product);
            int r=root[disc];
            if(r<0)continue;
            for(int sign:{1,-1}){
                if(!r&&sign<0)break;
                int dx=mod(int64_t(linear+sign*r)*inv[mod(2*yr)]);
                if(!dx)continue;
                int dy=mod(int64_t(product)*inv[dx]);
                for(int i=-2;i<=1&&!reject;i++)for(int j=-2;j<=1&&!reject;j++){
                    int a=dx+i*p,b=dy+j*p;
                    if(baseAt(x+s*a,y+s*b)&&baseAt(x+t*a,y+t*b))reject=true;
                }
            }
            if(reject)break;
        }
        if(reject)continue;
        ++screened;
        if(!exact(x,y))continue;
        extras.push_back({x,y});
        std::ofstream out(argv[6]);
        out<<p<<" 0 "<<extras.size()<<'\n';
        for(auto q:extras)out<<q.x<<' '<<q.y<<'\n';
        std::cout<<"trial "<<t<<" checked "<<screened<<" additions "<<extras.size()<<std::endl;
    }
    if(menu){std::ofstream out(argv[6]);out<<p<<" 0 "<<extras.size()<<'\n';for(auto q:extras)out<<q.x<<' '<<q.y<<'\n';}
    std::cout<<"trials "<<trials<<" exact checks "<<screened<<" total "<<base.size()+extras.size()<<std::endl;
}
