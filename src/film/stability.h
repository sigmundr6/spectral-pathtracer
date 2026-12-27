#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "data.h"

namespace film {
// Conservative explicit-step estimate, assuming h and G stay within the
// supplied envelope. Re-evaluate for unusually long runs or changed scales.
inline float stableStep(const Config& c, const Geo* geo,
                        float hMax=2.e-6f, float gMax=2.f) {
    if (!geo || c.count<=0 || !(c.radius>0 && c.viscosity>0 && hMax>0 && gMax>0 &&
         c.tension>=0 && c.elasticity>=0 && c.diffusion>=0 && c.evaporation>=0))
        throw std::invalid_argument("Invalid film configuration");
    double L=0, perimeter=0;
    const double R=c.radius;
    for (int i=0;i<c.count;++i) {
        const Geo& a=geo[i];
        double row=0, length=0;
        for (int k=0;k<4;++k) {
            row+=double(a.length[k])/a.distance[k];
            length+=a.length[k];
        }
        L=(std::max)(L,row/(a.area*R*R));
        perimeter=(std::max)(perimeter,length/(a.area*R));
    }
    // L is the largest absolute diagonal of the discrete Laplacian.
    // Its spectral radius is bounded by 2L. Curvature adds a second
    // Laplacian, with an O(dx^4) restriction on explicit pressure flow.
    const double mobility=(hMax+6.e-5)/(12.*c.viscosity);
    const double capillary=mobility*hMax*hMax*c.tension*(L+1./(R*R));
    const double spreading=2.*mobility*c.elasticity*gMax+c.diffusion;
    const double gravity=mobility*hMax*1000.*std::abs(c.gravity);
    const double rate=(capillary+spreading)*L + gravity*perimeter;
    return float(0.4/(std::max)(rate,0.4));
}
} // namespace film
