// Shape of a petrol spill on water: a round patch with a swirled outline.
// The gradient noise it uses comes from the earlier team project and is left out.
namespace film_noise {
__device__ float noise(float x,float y); // Withheld: gradient noise, about -1 to 1.
}
// Withheld: noise pattern on a surface, 0 to 1, and the film thickness made from it.
__device__ float perlinMix(gpu::Vec p,gpu::Vec n);
__device__ float perlinThickness(float base,gpu::Vec p,gpu::Vec n);

#ifdef SPILL
__device__ inline float spillFactor(gpu::Vec p,float cx,float cz,float r,float swirl) {
    float qx=(p.x-cx)/r, qy=(p.z-cz)/r;
    if(swirl!=0.f) {
        float wx=qx, wy=qy, f=1.5f, a=swirl;
        #pragma unroll
        for(int k=0;k<4;++k) {
            float dx=film_noise::noise(f*wx+17.3f,f*wy+4.1f);
            float dy=film_noise::noise(f*wx-9.7f, f*wy+31.9f);
            wx+=a*dx;
            wy+=a*dy;
            f*=1.9f;
            a*=0.5f;
        }
        qx=wx;
        qy=wy;
    }
    return fmaxf(0.f,1.f-(qx*qx+qy*qy));
}
#endif
