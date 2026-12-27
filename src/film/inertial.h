#pragma once
#include "data.h"
#include "lookup.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include <stdexcept>

namespace film {
// Conservative starting estimate plus a per-cell device CFL check.
inline double inertialDt(const Config& c,const std::vector<Geo>& grid,float mean,float spin) {
    double r=c.radius;
    double speed=2.*std::abs(spin)*r+std::sqrt(std::abs(c.gravity)*r)
                +std::sqrt(6.*c.elasticity/(1000.*mean))+.01;
    double worst=0;
    for(const Geo& a:grid) {
        double rate=0;
        for(int k=0;k<4;++k){
            double ds=r*a.distance[k];
            rate+=a.length[k]/(a.area*r)*(speed+
                (2.*c.viscosity/1000.+c.diffusion+std::sqrt(4.e-6*c.tension/1000.))/ds);
        }
        worst=(std::max)(worst,rate);
    }
    return .52/worst;
}

inline std::vector<Velocity> rotation(int n,float radius,float spin) {
    std::vector<Velocity> v(6*n*n);
    for(int i=0;i<int(v.size());++i) {
        float x,y,z; center(n,i,x,y,z);
        v[i]={spin*radius*z,0.,-spin*radius*x};
    }
    return v;
}

struct Motion { double energy=0,angular=0,radial=0,mx=0,mz=0; };
inline Motion motion(int n,const std::vector<Geo>& grid,const std::vector<Cell>& cells,
                     const std::vector<Velocity>& velocity,double r) {
    Motion m;
    for(int i=0;i<int(grid.size());++i){
        float x,y,z; center(n,i,x,y,z);
        const auto v=velocity[i];
        double mass=cells[i].h*grid[i].area*r*r*1000.;
        m.energy+=.5*mass*(v.x*v.x+v.y*v.y+v.z*v.z);
        m.angular+=mass*r*(z*v.x-x*v.z);
        m.radial=(std::max)(m.radial,std::abs(x*v.x+y*v.y+z*v.z));
        m.mx+=mass*x; m.mz+=mass*z;
    }
    if(!std::isfinite(m.energy) || m.radial>1.e-6)
        throw std::runtime_error("Invalid tangential film velocity");
    return m;
}
} // namespace film
