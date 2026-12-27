// NVRTC source. The host prepends data.h. All distances and times are SI.
// Fixed spherical mid-surface, two symmetric interfaces, insoluble surfactant.
// A depth-averaged overdamped model closes momentum with effective drag.
// It resolves drainage and spreading, not inertial vortices or shape motion.
namespace film {

extern "C" __global__ void filmLaplace(Config c, const Geo* geo,
                                      const Cell* in, float* lap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.count) return;
    const Geo& a = geo[i];
    float total = 0.f;
    // Two-point flux on the cubed sphere. Nonorthogonal face distortion
    // makes this an approximate Laplacian, especially near cube corners.
    for (int k=0; k<4; ++k)
        total += (in[a.neighbor[k]].h - in[i].h) * (a.length[k]/a.distance[k]);
    lap[i] = total/(a.area*c.radius*c.radius);
}

extern "C" __global__ void filmStep(Config c, const Geo* geo, const Cell* in,
                                   const float* lap, Cell* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.count) return;
    const Geo& a = geo[i];
    const Cell u = in[i];
    float dh = 0.f, dg = 0.f;
    const float r2 = c.radius*c.radius;
    for (int k=0; k<4; ++k) {
        const int j = a.neighbor[k];
        const Cell v = in[j];
        const float h = .5f*(u.h+v.h);
        const float ds = c.radius*a.distance[k];
        // Linearized curvature of radius R+h/2 gives pressure
        // p = -sigma/2 (lap(h)+2h/R^2) up to a constant.
        const float dp = -.5f*c.tension*((lap[j]-lap[i])+2.f*(v.h-u.h)/r2);
        const float dz = c.radius*(geo[j].y-a.y);
        // sigma(G) = sigma0 - E (G-1). Both surfaces pull toward low G.
        // Effective Navier slip of 10 um parametrizes mobility of the
        // partially immobilized interfaces. This is a modeling assumption.
        const float mobility = (h+6.e-5f)/(12.f*c.viscosity);
        const float speed = -mobility*(h*(dp+1000.f*c.gravity*dz)
                                      +2.f*c.elasticity*(v.g-u.g))/ds;
        // Signed swept area normalized by R^2. For each edge the opposite
        // cell computes the negative of this flux. A donor can lose at most
        // 4 * 0.24 of its inventory, even beyond the planned CFL envelope.
        const float swept = speed*c.dt*a.length[k]/c.radius;
        const float diffusion = c.diffusion*c.dt*a.length[k]/(ds*c.radius);
        const float send = .24f*a.area, receive = .24f*geo[j].area;
        const float water = swept*(swept>0.f ? u.h : v.h);
        const float soap = swept*(swept>0.f ? u.g : v.g)+diffusion*(u.g-v.g);
        dh -= fminf(send*u.h, fmaxf(-receive*v.h, water));
        dg -= fminf(send*u.g, fmaxf(-receive*v.g, soap));
    }
    // Evaporation takes water only. This model ends before rupture.
    out[i] = {fmax(0., u.h+dh/a.area-double(c.dt)*c.evaporation), u.g+dg/a.area};
}
} // namespace film
