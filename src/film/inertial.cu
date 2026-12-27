// Depth-integrated surface momentum on a fixed sphere. Positions and velocities
// use world axes, so crossing a cubed-sphere edge requires no chart rotation.
namespace film {
using V=Velocity;
__device__ inline V plusV(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ inline V mulV(V a,double s){return {a.x*s,a.y*s,a.z*s};}
__device__ inline double innerV(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ inline V tangentV(V a,V n){return plusV(a,mulV(n,-innerV(a,n)/innerV(n,n)));}

// Unit outward co-normal of an edge on a great circle. Opposite cells use
// opposite signs, also where the dominant Cartesian axis changes.
__device__ inline V edgeNormal(int i,int k,int n){
    int f=i/(n*n);
    int index=k<2?i%n:i/n%n;
    double u=double(2*(index+(k&1))-n)/n;
    double s=((k&1)?1.:-1.)/sqrt(1+u*u);
    double a=-u*((f&1)?-s:s),b=k<2?s:0.,d=k<2?0.:s;
    return f<2?V{a,b,d}:f<4?V{d,a,b}:V{b,d,a};
}

extern "C" __global__ void inertialStep(Config c,const Geo* grid,const Cell* in,
        const float* lap,Cell* out,const V* velocity,V* next,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=c.count) return;
    float x,y,z;
    center(n,i,x,y,z);
    V normal={x,y,z},u=velocity[i];
    Cell a=in[i];
    const Geo& cell=grid[i];
    const double rho=1000., R=c.radius, nu=c.viscosity/rho;
    double dh=0,dg=0,rate=0;
    V dm={0,-a.h*c.gravity,0};
    for(int k=0;k<4;++k){
        int j=cell.neighbor[k];
        V v=velocity[j],e=edgeNormal(i,k,n);
        Cell b=in[j];
        double ds=R*cell.distance[k], w=cell.length[k]/(R*cell.area);
        double h=.5*(a.h+b.h),g=.5*(a.g+b.g);
        double un=innerV(u,e),vn=innerV(v,e);
        // Linearized Marangoni characteristics. Acoustic upwinding damps
        // compressive jumps without diffusing all tangential shear at wave speed.
        double wave=sqrt(2.*c.elasticity*g/(rho*h));
        double face=.5*(un+vn)-.5*wave*(b.g-a.g)/fmax(g,1.e-15);
        double water=face*(face>=0?a.h:b.h);
        dh-=w*water;
        dg-=w*(face*(face>=0?a.g:b.g)-c.diffusion*(b.g-a.g)/ds);
        V advected=face>=0?u:v;
        dm=plusV(dm,mulV(advected,-w*water));
        // Surface stress, capillary pressure and normal acoustic dissipation.
        double dp=-.5*c.tension*(lap[j]-lap[i]+2.*(b.h-a.h)/(R*R));
        double stress=c.elasticity*(b.g-a.g)/rho+.5*h*(dp/rho-wave*(vn-un));
        dm=plusV(dm,mulV(e,-w*stress));
        // Projected graph viscosity with mass-weighted edge conductance.
        dm=plusV(dm,mulV(plusV(v,mulV(u,-1)),w*nu*h/ds));
        rate+=w*(fabs(face)+wave+sqrt(2.*c.tension*h/rho)/ds+
                      (nu*h/a.h+c.diffusion)/ds);
    }
    double wet=a.h+c.dt*dh;
    double height=wet-c.dt*c.evaporation, soap=a.g+c.dt*dg;
    // Invalid steps propagate to the host rather than clipping conserved fields.
    if(!(rate*c.dt<.85 && height>0 && soap>0 && height<2.e-6 && soap<2.)){
        out[i]={-1.,-1.}; next[i]={}; return;
    }
    out[i]={height,soap};
    // Evaporation removes liquid carrying its local velocity.
    next[i]=tangentV(mulV(plusV(mulV(u,a.h),mulV(dm,c.dt)),1./wet),normal);
    if(c.drag>0){
        // Prescribed crosswind U_x = shear * physical height above equator.
        // Integrate linear air stress exactly over this split substep.
        V wind=tangentV({c.shear*R*y,0,0},normal);
        double blend=-expm1(-c.dt*c.drag/(rho*height));
        next[i]=plusV(mulV(next[i],1-blend),mulV(wind,blend));
    }
}
} // namespace film
