#pragma once
#include "lookup.h"
#include <cmath>
#include <cstdio>
#include <vector>

namespace film {
struct Vortex {
    double spin,width;
    bool pair;
};
namespace swirl {
using V=Velocity;
inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline V add(V a,V b,double s){return {a.x+s*b.x,a.y+s*b.y,a.z+s*b.z};}
inline V unit(V a){return add({},a,1./std::sqrt(dot(a,a)));}
inline V axis(bool pair,int side){
    return pair?unit({-.42*side,.12*side,1.}):V{0,0,1};
}
// Surface curl of a Gaussian streamfunction in chord distance.
// Spin is the angular velocity at the center, width is in unit-sphere lengths.
inline void seed(std::vector<V>& v,int n,double radius,Vortex cfg){
    for(int i=0;i<int(v.size());++i){
        float x,y,z; center(n,i,x,y,z);
        V p{x,y,z};
        for(int side=1;side>=(cfg.pair?-1:1);side-=2){
            V a=axis(cfg.pair,side);
            double profile=std::exp((dot(a,p)-1)/(cfg.width*cfg.width));
            v[i]=add(v[i],cross(a,p),side*radius*cfg.spin*profile);
        }
    }
}

// Sample a geodesic ring using the same seam-aware lookup as the renderer.
// The signed line integral includes superposed background flow.
struct Rings {
    int n;
    double radius,angle;
    std::vector<Cell> channel[3];
    Rings(int grid,double r,double w,const std::vector<V>& v):n(grid),radius(r),angle(w){
        for(auto u:v){
            channel[0].push_back({u.x,0});
            channel[1].push_back({u.y,0});
            channel[2].push_back({u.z,0});
        }
    }
    double circulation(V a) const {
        constexpr int samples=128;
        constexpr double tau=6.283185307179586;
        V x=unit(cross(std::abs(a.y)<.9?V{0,1,0}:V{1,0,0},a)),y=cross(a,x);
        double sum=0;
        for(int k=0;k<samples;++k){
            double t=tau*k/samples, c=std::cos(t),s=std::sin(t);
            V p=add(add(add({},a,std::cos(angle)),x,c*std::sin(angle)),y,s*std::sin(angle));
            auto sample=[&](int j){return thickness(channel[j].data(),n,float(p.x),float(p.y),float(p.z));};
            sum+=dot({sample(0),sample(1),sample(2)},add(add({},x,-s),y,c));
        }
        return sum*tau*radius*std::sin(angle)/samples;
    }
    void report(Vortex cfg,int side,double initial) const {
        V origin=axis(cfg.pair,side),best=origin;
        double gamma=circulation(best);
        int sign=initial<0?-1:1;
        // Find a local circulation maximum within two core widths, not a
        // material trajectory. A peak at the search limit may be truncated.
        for(double h=angle*.5;h>angle*.005;h*=.5){
            for(int step=0;step<5;++step){
                V a=best,x=unit(cross(std::abs(a.y)<.9?V{0,1,0}:V{1,0,0},a)),y=cross(a,x);
                double previous=gamma;
                for(int i=-1;i<=1;++i) for(int j=-1;j<=1;++j){
                    if(!i&&!j)continue;
                    V trial=unit(add(add(a,x,i*h),y,j*h));
                    if(dot(trial,origin)<std::cos(2*angle))continue;
                    double value=circulation(trial);
                    if(sign*(value-gamma)>0){best=trial;gamma=value;}
                }
                if(previous==gamma)break;
            }
        }
        double drift=std::acos((std::min)(1.,dot(best,origin)));
        std::printf("[Vortex] side=%d initial=%.10g fixed=%.10g peak=%.10g drift_rad=%.7g x=%.7g y=%.7g z=%.7g\n",
            side,initial,circulation(origin),gamma,drift,best.x,best.y,best.z);
    }
};
} // namespace swirl
} // namespace film
