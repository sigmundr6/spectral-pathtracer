#pragma once
#include "lookup.h"
#include <vector>
#include <stdexcept>

namespace film {
// Unit-sphere solid angles, edge arc lengths and cell-center arc distances.
// Evaluate each undirected edge once to preserve pairwise flux cancellation.
inline std::vector<Geo> mesh(int n) {
    if(n<2 || n>8192) throw std::invalid_argument("Invalid cubed sphere resolution");
    std::vector<Geo> grid(6*n*n);
    auto angle=[](double u,double v) {
        return std::atan2(u*v,std::sqrt(1+u*u+v*v));
    };
    for(int k=0;k<6*n*n;++k) {
        int f=k/(n*n), i=k%n, j=k/n%n;
        Geo& c=grid[k];
        float x,z;
        center(n,k,x,c.y,z);
        double u0=double(2*i-n)/n, u1=double(2*i+2-n)/n;
        double v0=double(2*j-n)/n, v1=double(2*j+2-n)/n;
        c.area=float(angle(u1,v1)-angle(u0,v1)-angle(u1,v0)+angle(u0,v0));
        for(int e=0;e<4;++e) {
            int idx=cellIndex(n,f,i+(e==1)-(e==0),j+(e==3)-(e==2));
            c.neighbor[e]=idx;
            if(idx>=k) continue;
            Geo& other=grid[idx];
            int rev=0;
            while(rev<4 && other.neighbor[rev]!=k) ++rev;
            if(rev==4) throw std::logic_error("Missing reciprocal edge");
            double fixed=e<2?(e==0?u0:u1):(e==2?v0:v1);
            double r=std::sqrt(1+fixed*fixed);
            double arc=e<2?std::atan2(v1,r)-std::atan2(v0,r)
                          :std::atan2(u1,r)-std::atan2(u0,r);
            c.length[e]=other.length[rev]=float(arc);
            float ox,oy,oz;
            center(n,idx,ox,oy,oz);
            double dx=x-ox, dy=c.y-oy, dz=z-oz;
            c.distance[e]=other.distance[rev]=float(2*std::asin(.5*std::sqrt(dx*dx+dy*dy+dz*dz)));
        }
    }
    return grid;
}
} // namespace film
