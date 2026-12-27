// Air / dielectric / air. Thickness and wavelength are in nanometers.
__device__ float airy(float r, float s) {
    float a = r*r, b = 4*a*s*s;
    return b / ((1-a)*(1-a)+b);
}
__device__ float film(float c, float nm, float thickness) {
    const float n=1.33f;
    if (thickness==0) return 0;
    if (c<1e-5f) return 1;
    float q=sqrtf(n*n-1+c*c);
    float s=sinf(6.283185307f*q*thickness/nm);
    return .5f*(airy((c-q)/(c+q),s)+airy((n*n*c-q)/(n*n*c+q),s));
}
struct V { float x,y,z; };
__device__ V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ V operator*(V a,float b){return {a.x*b,a.y*b,a.z*b};}
__device__ float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ V reflect(V d,V n){return d+n*(-2*dot(d,n));}

// Neutral studio environment with two broad light panels.
__device__ float studio(V d){
    float u=(d.x+.48f)/.41f, v=(d.y-.56f)/.18f;
    float key=12.f*expf(-u*u*u*u-v*v*v*v-6*(d.z+.68f)*(d.z+.68f));
    float fill=5.f*expf(-90*(d.x-.76f)*(d.x-.76f)-5*d.y*d.y-8*(d.z+.64f)*(d.z+.64f));
    float rim=1.6f*expf(-55*(d.z-.68f)*(d.z-.68f))*(1+.75f*d.y);
    return .003f+.008f*(1+d.y)+key+fill+rim;
}
__device__ float depth(V p){return 490-215*p.y+28*sinf(9*p.y+2*p.x+1.5f*p.z);}
extern "C" __global__ void check(float* out){
    int i=threadIdx.x;
    out[i]=film((i/16+1)/16.f,390+25*(i%16),475);
}
// One thread per pixel. Split both branches, following internal reflection
// until the remaining energy is negligible or the bounce budget is spent.
extern "C" __global__ void render(float* out,const float* weights,int w,int h,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h) return;
    float x=(2*(i%w+.5f)-w)/h*.38f, y=(h-2*(i/w+.5f))/h*.38f;
    V d=V{x,y,1}*rsqrtf(1+x*x+y*y), o={0,0,-3.2f};
    float b=-dot(o,d), disc=b*b-dot(o,o)+1;
    V rgb={0,0,0};
    if(disc<=0) {
        float l=studio(d);
        rgb={l,l,l};
    } else {
        float c=sqrtf(disc);
        V hit=o+d*(b-c);
        float front=studio(reflect(d,hit));
        for(int k=0;k<count;k++){
            float nm=380+(k+.5f)*400/count;
            float r=film(c,nm,depth(hit)), L=r*front, remaining=1-r;
            V p=hit, ray=d;
            for(int j=0;j<32 && remaining>1e-6f;j++){
                p=p+ray*(-2*dot(p,ray));
                p=p*rsqrtf(dot(p,p));
                float inner=film(c,nm,depth(p));
                L+=remaining*(1-inner)*studio(ray);
                remaining*=inner;
                ray=reflect(ray,p);
                ray=ray*rsqrtf(dot(ray,ray));
            }
            rgb=rgb+V{weights[3*k],weights[3*k+1],weights[3*k+2]}*L;
        }
    }
    out[3*i]=rgb.x; out[3*i+1]=rgb.y; out[3*i+2]=rgb.z;
}
