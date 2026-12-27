// Excerpt of the GPU renderer. General path tracing code that overlaps with university
// coursework is withheld, so this file does not compile. See the README.
// Runtime-compiled CUDA C++. All geometry, distances and directions are world-space.
namespace {
using namespace gpu;
using V = Vec;
constexpr float eps = 1.e-4f, infinityRay = 1.e30f, pi = 3.14159265f;
#define D __device__ inline
D V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
D V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
D V operator*(V a,float b){return {a.x*b,a.y*b,a.z*b};}
#ifndef SPECTRAL_FILM
D V operator*(V a,V b){return {a.x*b.x,a.y*b.y,a.z*b.z};}
#endif
D float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
D V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
D V unit(V v){return v*rsqrtf(fmaxf(1.e-35f,dot(v,v)));}
D float luminance(V v){return dot(v,{.2126f,.7152f,.0722f});}
D float square(float a){return a*a;}

// PCG hash, advanced once per draw. The top 24 bits map to [0,1).
D float uniform(unsigned& seed){
    seed=seed*747796405u+2891336453u;
    unsigned v=((seed>>((seed>>28)+4))^seed)*277803737u;
    return (((v>>22)^v)>>8)*(1.f/16777216.f);
}
// Withheld (overlaps with coursework): low-discrepancy pixel sampler.
D float halton(unsigned i,unsigned base);
// Withheld (overlaps with coursework): cosine-weighted hemisphere sampling.
D V cosineSample(V n,unsigned& seed);

// Air / film / air: sum the internal reflections analytically per polarization.
D float airy(float amplitude,float s){
    float a=square(amplitude), b=4*a*square(s);
    return b/(square(1-a)+b);
}
D float filmBand(float rs,float rp,float phase,float wavelength){
    float s=sinf(phase/wavelength);
    return .5f*(airy(rs,s)+airy(rp,s));
}
using Band = int;
#ifdef SPECTRAL_FILM
using Energy = float;
constexpr Energy one = 1.f;
D float strength(Energy value){return value;}
D Energy source(const Params& p,V rgb,Band band,int offset=0){
    return offset?p.spectra[offset+band]:gpu::radiance(rgb,band);
}
D float indexOfRefraction(const Params& p,const Material& m,Band band){
    return m.iorOffset?p.spectra[m.iorOffset+band]:m.ior;
}
D Energy albedo(const Params& p,V rgb,Band band,int offset){
    return offset?p.spectra[offset+band]:gpu::reflectance(rgb,band);
}
#else
using Energy = V;
constexpr Energy one = {1,1,1};
D float strength(Energy value){return luminance(value);}
D Energy source(const Params&,V rgb,Band,int=0){return rgb;}
D float indexOfRefraction(const Params&,const Material& m,Band){return m.ior;}
D Energy albedo(const Params&,V rgb,Band,int){return rgb;}
#endif

D Energy film(float n,float thickness,float c,Band band){
    if(thickness==0 || n==1) return {};
    float q2=n*n-1+c*c;
    if(q2<=0 || c<1.e-6f) return one;
    float q=sqrtf(q2), rs=(c-q)/(c+q), rp=(n*n*c-q)/(n*n*c+q);
    float phase=2*pi*q*thickness;
#ifdef SPECTRAL_FILM
    return filmBand(rs,rp,phase,(385+10*band)*1.e-9f);
#else
    return {filmBand(rs,rp,phase,620.e-9f),filmBand(rs,rp,phase,550.e-9f),
            filmBand(rs,rp,phase,460.e-9f)};
#endif
}
#ifdef POLARIZED
struct Polar { float q, u, v; V x; };
D Polar unpolarized(V d){
    V x=unit(cross(d,fabsf(d.x)>.9f?V{0,1,0}:V{1,0,0}));
    return {0.f,0.f,0.f,x};
}
D Polar framed(Polar e,V d,V n){
    V s=cross(d,n);
    float l2=dot(s,s);
    if(l2>1.e-12f){
        s=unit(s);
        V y=cross(d*-1.f,e.x);
        float c=dot(s,e.x), w=dot(s,y), d2=c*c+w*w;
        if(d2>1.e-20f){
            float k=1.f/d2, c2=(c*c-w*w)*k, s2=2.f*c*w*k;
            float q=e.q*c2+e.u*s2;
            float u=-e.q*s2+e.u*c2;
            e.q=q; e.u=u; e.x=s;
        }
    }
    return e;
}
D float share(const Polar& e,rough::Mu m){
    return fmaxf(0.f,.5f*((m.s+m.p)+(m.s-m.p)*e.q));
}
D void pass(Polar& e,rough::Mu m,V out){
    float I=share(e,m);
    if(I<=0.f){
        e.q=0.f; e.u=0.f; e.v=0.f;
    }else{
        float inv=1.f/I;
        float q=.5f*((m.s-m.p)+(m.s+m.p)*e.q)*inv;
        float u=(m.gr*e.u+m.gi*e.v)*inv;
        float v=(m.gr*e.v-m.gi*e.u)*inv;
        float len2=q*q+u*u+v*v;
        if(len2>1.f){
            float s=rsqrtf(len2);
            q*=s; u*=s; v*=s;
        }
        e.q=q; e.u=u; e.v=v;
    }
    V xp=e.x-out*dot(e.x,out);
    if(dot(xp,xp)>1.e-20f) e.x=unit(xp);
    else e.x=unit(cross(out,fabsf(out.x)>.9f?V{0,1,0}:V{1,0,0}));
}
D float skyShare(const Params& p,const Polar& e,V d){
    if(p.skyMode==0) return 1.f;
    V a;
    float degree, scale;
    if(p.skyMode==1){
        if(d.y<=0.f) return 1.f;
        a=cross(d,p.sunDirection);
        float g=dot(d,p.sunDirection);
        degree=p.skyDegree*(1.f-g*g)/(1.f+g*g);
        scale=1.f;
    }else{
        a=p.sheetAxis;
        degree=1.f;
        scale=.5f;
    }
    V y=cross(d*-1.f,e.x);
    float ax=dot(a,e.x), ay=dot(a,y), aa=ax*ax+ay*ay;
    if(aa<1.e-20f) return scale;
    float cos2=(ax*ax-ay*ay)/aa;
    float sin2=2.f*ax*ay/aa;
    return fmaxf(0.f,scale*(1.f+degree*(e.q*cos2+e.u*sin2)));
}
D void filmMu(float n,float thickness,float c,Band band,rough::Mu& mr,rough::Mu& mt){
    if(thickness==0.f || n==1.f){
        mr={0.f,0.f,0.f,0.f};
        mt={1.f,1.f,1.f,0.f};
        return;
    }
    float q2=n*n-1.f+c*c;
    if(q2<=0.f || c<1.e-6f){
        mr={1.f,1.f,1.f,0.f};
        mt={0.f,0.f,0.f,0.f};
        return;
    }
    float q=sqrtf(q2), rs=(c-q)/(c+q), rp=(n*n*c-q)/(n*n*c+q);
    float phase=2.f*pi*q*thickness;
    float lambda=(385+10*band)*1.e-9f;
    float ang=2.f*phase/lambda;
    float s=sinf(phase/lambda);
    float a=rs*rs, b=rp*rp;
    rough::Cplx e2={cosf(ang),sinf(ang)};
    rough::Cplx Ds={1.f-a*e2.r,-a*e2.i};
    rough::Cplx Dp={1.f-b*e2.r,-b*e2.i};
    rough::Cplx K=rough::cmul(Ds,{Dp.r,-Dp.i});
    float k2=rough::cnorm(K);
    float mrs=airy(rs,s), mrp=airy(rp,s);
    float mts=fmaxf(0.f,1.f-mrs), mtp=fmaxf(0.f,1.f-mrp);
    float h=4.f*s*s;
    if(k2>1.e-30f){
        rough::Cplx gr=rough::cmul({rs*rp*h,0.f},{K.r/k2,-K.i/k2});
        float gm=rough::cabs(gr), gmax=sqrtf(mrs*mrp);
        if(gm>gmax && gm>0.f) gr={gr.r*(gmax/gm),gr.i*(gmax/gm)};
        mr={mrs,mrp,gr.r,gr.i};
        rough::Cplx gt=rough::cmul({(1.f-a)*(1.f-b),0.f},{K.r/k2,-K.i/k2});
        float gtm=rough::cabs(gt), tmax=sqrtf(mts*mtp);
        if(gtm>tmax && gtm>0.f) gt={gt.r*(tmax/gtm),gt.i*(tmax/gtm)};
        mt={mts,mtp,gt.r,gt.i};
    }else{
        mr={mrs,mrp,sqrtf(mrs*mrp),0.f};
        mt={mts,mtp,sqrtf(mts*mtp),0.f};
    }
}
#endif

D float safeInv(float d){
    return 1.f/(fabsf(d)>1.e-20f?d:copysignf(1.e-20f,d));
}
// Withheld (overlaps with coursework): ray-box test.
D bool boxTest(const V& lo,const V& hi,V o,V inv,float low,float high,float& tn);
// Withheld (overlaps with coursework): ray-triangle test.
D bool triTest(const Triangle& a,V o,V d,float low,float high,float& t);

struct Hit { float t; V n, mn; int mat; float filmThickness; };
// Withheld (overlaps with coursework): sphere, ellipsoid, lens cap and triangle intersection.
D void intersect(const Primitive& a,V o,V d,float low,Hit& hit);

// Index of the nearest primitive hit in [low, high), or -1. Kept apart from
// closest() so that every ray leaves through one point and shades together.
// Withheld (overlaps with coursework): stack-based BVH traversal.
D int nearest(const Params& p,V o,V d,float low,float high);
D Hit closest(const Params& p,V o,V d,float low,float high){
    Hit hit={high,{},{},-1,0.f};
    if(!p.wideNodes) return hit;
    int best=nearest(p,o,d,low,high);
    if(best>=0) intersect(p.primitives[best],o,d,low,hit);
    return hit;
}
// Withheld (overlaps with coursework): environment map lookup.
D Energy environment(const Params& p,V d,Band band);
#ifdef SCATTER
D V deflect(V d,const float* w,unsigned& seed){
    float x=uniform(seed)*64.f;
    int i=min(int(x),63);
    float f=x-float(i);
    float u=w[i]*(1.f-f)+w[i+1]*f;
    float c=1.f-u;
    float s=sqrtf(fmaxf(0.f,u*(2.f-u)));
    float phi=2.f*pi*uniform(seed);
    V t=unit(cross(d,fabsf(d.x)>.9f?V{0,1,0}:V{1,0,0}));
    V b=cross(d,t);
    return unit((t*cosf(phi)+b*sinf(phi))*s+d*c);
}
#endif
#ifdef OPTICS
D Energy picture(const Params& p,V d,Band band){
    if(p.picture && d.z>0.f){
        float x=d.x/d.z, y=d.y/d.z;
        if(fabsf(x)<p.pictureTanX && fabsf(y)<p.pictureTanY){
            float fx=fminf(float(p.pictureWidth-1),fmaxf(0.f,(x/p.pictureTanX*0.5f+0.5f)*p.pictureWidth-0.5f));
            float fy=fminf(float(p.pictureHeight-1),fmaxf(0.f,(y/p.pictureTanY*0.5f+0.5f)*p.pictureHeight-0.5f));
            int i0=int(floorf(fx)), i1=min(i0+1,p.pictureWidth-1);
            int j0=int(floorf(fy)), j1=min(j0+1,p.pictureHeight-1);
            float u=fx-float(i0), v=fy-float(j0);
            int a=j0*p.pictureWidth, b=j1*p.pictureWidth;
            return (source(p,p.picture[a+i0],band)*(1.f-u)+source(p,p.picture[a+i1],band)*u)*(1.f-v)
                 + (source(p,p.picture[b+i0],band)*(1.f-u)+source(p,p.picture[b+i1],band)*u)*v;
        }
    }
    return environment(p,d,band);
}
#endif
D float localThickness(const Params& p,const Material& m,V position,V n,float primThickness){
    if(primThickness>0.f) return primThickness;
    if(m.filmCells) return ::film::thickness(m.filmCells,p.filmResolution,n.x,n.y,n.z);
    if(p.constantThickness>0) return p.constantThickness;
    return perlinThickness(m.thickness,position,n);
}
#ifdef ROUGH
D rough::Vec toRough(V v){return {v.x,v.y,v.z};}
D V fromRough(rough::Vec v){return {v.x,v.y,v.z};}
D void roughFrame(V nl,V& t,V& b){
    t=unit(cross(nl,fabsf(nl.x)>.9f?V{0,1,0}:V{1,0,0}));
    b=cross(nl,t);
}
D V toLocal(V w,V t,V b,V nl){return {dot(w,t),dot(w,b),dot(w,nl)};}
D V toWorld(V w,V t,V b,V nl){return t*w.x+b*w.y+nl*w.z;}
D float roughThickness(const Material& m,V position,V mn){
#ifdef SPILL
    float h=m.swing==0.f?m.thickness:fmaxf(0.f,m.thickness+m.swing*perlinMix(position,mn));
    if(m.spillRadius>0.f)
        h*=spillFactor(position,m.spillX,m.spillZ,m.spillRadius,m.spillSwirl);
    return h;
#else
    if(m.swing==0.f) return m.thickness;
    return fmaxf(0.f,m.thickness+m.swing*perlinMix(position,mn));
#endif
}
D void roughIndices(const Params& p,const Material& m,bool outside,Band band,float& nO,float& nI){
    bool useFront=outside || m.opaque || m.freestanding;
    const float* s=p.spectra+m.opticsOffset;
#ifdef SPECTRAL_FILM
    float n2=s[80+band];
#else
    float n2=s[7]; // 550 nm middle index for RGB refraction geometry.
#endif
    nO=useFront?1.f:n2;
    nI=useFront?n2:1.f;
}
D void roughStack(const Params& p,const Material& m,float thickness,bool outside,float c,Band band,Energy& R,Energy& T,float& nO,float& nI
#ifdef POLARIZED
                   ,rough::Mu& mr,rough::Mu& mt
#endif
){
    bool useFront=outside || m.opaque || m.freestanding;
    const float* s=p.spectra+m.opticsOffset;
#ifdef SPECTRAL_FILM
    float n1=s[band], k1=s[40+band], n2=s[80+band], k2=s[120+band];
    float n0=useFront?1.f:n2;
#ifdef COATING
    rough::RT rt;
    if(m.layers>0){
        rt=rough::coating(n0,useFront?n2:1.f,s+160+band,40,m.layerNm,m.layers,!useFront,c,float(385+10*band));
    }else{
        rough::Cplx N1={n1,k1};
        rough::Cplx N2=useFront?rough::Cplx{n2,k2}:rough::Cplx{1.f,0.f};
        rt=rough::stack(n0,N1,N2,c,thickness,(385+10*band)*1.e-9f,m.opaque!=0);
    }
#else
    rough::Cplx N1={n1,k1};
    rough::Cplx N2=useFront?rough::Cplx{n2,k2}:rough::Cplx{1.f,0.f};
    rough::RT rt=rough::stack(n0,N1,N2,c,thickness,(385+10*band)*1.e-9f,m.opaque!=0);
#endif
    R=rt.r;
    T=rt.t;
#ifdef POLARIZED
    mr=rt.mr;
    mt=rt.mt;
#endif
    nO=n0;
    nI=useFront?n2:1.f;
#else
    float lambdas[3]={620.e-9f,550.e-9f,460.e-9f};
#ifdef COATING
    float lambdasNm[3]={620.f,550.f,460.f};
#endif
    float rv[3], tv[3];
    for(int ch=0;ch<3;++ch){
        float n1=s[ch], k1=s[3+ch], n2=s[6+ch], k2=s[9+ch];
        float n0=useFront?1.f:n2;
#ifdef COATING
        rough::RT rt;
        if(m.layers>0){
            rt=rough::coating(n0,useFront?n2:1.f,s+12+ch,3,m.layerNm,m.layers,!useFront,c,lambdasNm[ch]);
        }else{
            rough::Cplx N1={n1,k1};
            rough::Cplx N2=useFront?rough::Cplx{n2,k2}:rough::Cplx{1.f,0.f};
            rt=rough::stack(n0,N1,N2,c,thickness,lambdas[ch],m.opaque!=0);
        }
#else
        rough::Cplx N1={n1,k1};
        rough::Cplx N2=useFront?rough::Cplx{n2,k2}:rough::Cplx{1.f,0.f};
        rough::RT rt=rough::stack(n0,N1,N2,c,thickness,lambdas[ch],m.opaque!=0);
#endif
        rv[ch]=rt.r;
        tv[ch]=rt.t;
    }
    R={rv[0],rv[1],rv[2]};
    T={tv[0],tv[1],tv[2]};
#ifdef POLARIZED
    mr={};
    mt={};
#endif
    float n2mid=s[7];
    nO=useFront?1.f:n2mid;
    nI=useFront?n2mid:1.f;
#endif
}
#ifdef ROUGH_SPLIT
D float roughPr(const Params& p,const Material& m,float sr,float st){
    float pr=sr/(sr+st);
    if(m.opaque || sr<=0.f || st<=0.f) return pr;
    return fminf(1.f-p.roughSplit,fmaxf(p.roughSplit,pr));
}
#endif
D void roughEval(const Params& p,const Material& m,float thickness,bool outside,V wo,V wi,Band band,Energy& val,float& pdf
#ifdef POLARIZED
                  ,const Polar& e,Polar& eOut
#endif
){
    val={};
    pdf=0.f;
#ifdef POLARIZED
    eOut=e;
#endif
    if(wo.z<=0.f || wi.z==0.f) return;
    if(wi.z>0.f){
        V hv=wo+wi;
        if(dot(hv,hv)<=0.f) return;
        hv=unit(hv);
        if(hv.z<=0.f) return;
        float c=dot(wo,hv);
        if(c<=0.f) return;
        Energy R,T; float nO,nI;
#ifdef POLARIZED
        rough::Mu mr,mt;
        roughStack(p,m,thickness,outside,c,band,R,T,nO,nI,mr,mt);
        Polar f=framed(e,wo*-1.f,hv);
        R=share(f,mr);
        T=share(f,mt);
#else
        roughStack(p,m,thickness,outside,c,band,R,T,nO,nI);
#endif
        float sr=strength(R), st=strength(T), total=sr+st;
        if(total<=0.f) return;
#ifdef ROUGH_SPLIT
        float pr=roughPr(p,m,sr,st);
#else
        float pr=sr/total;
#endif
        if(pr<=0.f) return;
        float Dval=rough::ggxD(toRough(hv),m.alpha);
        float G1o=rough::ggxG1(toRough(wo),m.alpha);
        float G2=rough::ggxG2(toRough(wo),toRough(wi),m.alpha);
        val=R*(Dval*G2/(4.f*wo.z));
        pdf=pr*Dval*G1o/(4.f*wo.z);
#ifdef POLARIZED
        pass(f,mr,wi);
        eOut=f;
#endif
        return;
    }
    if(m.opaque || m.freestanding) return;
    float nO,nI;
    roughIndices(p,m,outside,band,nO,nI);
    V hv=(wo*nO+wi*nI)*-1.f;
    if(dot(hv,hv)<=0.f) return;
    hv=unit(hv);
    if(hv.z<0.f) hv=hv*-1.f;
    if(hv.z==0.f) return;
    float woH=dot(wo,hv), wiH=dot(wi,hv);
    if(woH<=0.f || wiH>=0.f) return;
    float denom=nO*woH+nI*wiH;
    if(denom*denom<=1.e-30f) return;
    Energy R,T; float snO,snI;
#ifdef POLARIZED
    rough::Mu mr,mt;
    roughStack(p,m,thickness,outside,woH,band,R,T,snO,snI,mr,mt);
    Polar f=framed(e,wo*-1.f,hv);
    R=share(f,mr);
    T=share(f,mt);
#else
    roughStack(p,m,thickness,outside,woH,band,R,T,snO,snI);
#endif
    float sr=strength(R), st=strength(T), total=sr+st;
    if(total<=0.f) return;
#ifdef ROUGH_SPLIT
    float pt=1.f-roughPr(p,m,sr,st);
#else
    float pt=1.f-sr/total;
#endif
    if(pt<=0.f) return;
    float J=nI*nI*fabsf(wiH)/(denom*denom);
    float Dval=rough::ggxD(toRough(hv),m.alpha);
    float G1o=rough::ggxG1(toRough(wo),m.alpha);
    float G1i=rough::ggxG1(toRough(wi),m.alpha);
    float eta=nO/nI;
    float common=Dval*G1o*woH/wo.z*J;
    val=T*(common*G1i*eta*eta);
    pdf=pt*common;
#ifdef POLARIZED
    pass(f,mt,wi);
    eOut=f;
#endif
}
D bool roughSample(const Params& p,const Material& m,float thickness,bool outside,V wo,unsigned& seed,Band band,V& wi,Energy& weight,float& pdf,bool& straight
#ifdef POLARIZED
                   ,const Polar& e,Polar& eOut
#endif
){
    straight=false;
    weight={};
    pdf=0.f;
#ifdef POLARIZED
    eOut=e;
#endif
    if(wo.z<=0.f) return false;
    V hv=fromRough(rough::sampleVndf(toRough(wo),m.alpha,uniform(seed),uniform(seed)));
    float c=fmaxf(0.f,dot(wo,hv));
    if(c<=0.f) return false;
    Energy R,T; float nO,nI;
#ifdef POLARIZED
    rough::Mu mr,mt;
    roughStack(p,m,thickness,outside,c,band,R,T,nO,nI,mr,mt);
    Polar f=framed(e,wo*-1.f,hv);
    R=share(f,mr);
    T=share(f,mt);
#else
    roughStack(p,m,thickness,outside,c,band,R,T,nO,nI);
#endif
    float sr=strength(R), st=strength(T), total=sr+st;
    if(total<=0.f) return false;
#ifdef ROUGH_SPLIT
    float pr=roughPr(p,m,sr,st), pt=1.f-pr;
#else
    float pr=sr/total, pt=1.f-pr;
#endif
    if(uniform(seed)<pr){
        if(pr<=0.f) return false;
        wi=unit(hv*(2.f*c)-wo);
        if(wi.z<=0.f) return false;
        float G1o=rough::ggxG1(toRough(wo),m.alpha);
        if(G1o<=0.f) return false;
        float G2=rough::ggxG2(toRough(wo),toRough(wi),m.alpha);
        float Dval=rough::ggxD(toRough(hv),m.alpha);
        weight=R*(G2/(pr*G1o));
        pdf=pr*Dval*G1o/(4.f*wo.z);
#ifdef POLARIZED
        pass(f,mr,wi);
        eOut=f;
#endif
        return strength(weight)>0.f;
    }
    if(pt<=0.f || m.opaque) return false;
    if(m.freestanding){
        wi=wo*-1.f;
        weight=T*(1.f/pt);
        pdf=pt;
        straight=true;
#ifdef POLARIZED
        pass(f,mt,wi);
        eOut=f;
#endif
        return strength(weight)>0.f;
    }
    float eta=nO/nI;
    float ct2=1.f-eta*eta*(1.f-c*c);
    if(ct2<=0.f) return false;
    float ct=sqrtf(ct2);
    wi=unit(hv*(eta*c-ct)-wo*eta);
    if(wi.z>=0.f) return false;
    float G1o=rough::ggxG1(toRough(wo),m.alpha);
    float G1i=rough::ggxG1(toRough(wi),m.alpha);
    float wiH=dot(wi,hv);
    float denom=nO*c+nI*wiH;
    if(denom*denom<=1.e-30f) return false;
    float J=nI*nI*fabsf(wiH)/(denom*denom);
    float Dval=rough::ggxD(toRough(hv),m.alpha);
    weight=T*(G1i*eta*eta/pt);
    pdf=pt*G1o*c*Dval/wo.z*J;
#ifdef POLARIZED
    pass(f,mt,wi);
    eOut=f;
#endif
    return strength(weight)>0.f;
}
D float roughMis(float a,float b){
    if(a<=0.f) return 0.f;
    if(b<=0.f) return 1.f;
    if(a>=b){float r=b/a; return 1.f/(1.f+r*r);}
    float r=a/b; return (r*r)/(1.f+r*r);
}
D bool hitAreaLight(const Light& l,V o,V wi,float& dist){
    if(l.area<=0.f) return false;
    V nL=unit(l.direction);
    float denom=dot(wi,nL);
    if(denom>=0.f) return false;
    float t=dot(l.position-o,nL)/denom;
    if(t<=eps) return false;
    V q=o+wi*t-l.position;
    float xx=dot(l.dimX,l.dimX), xy=dot(l.dimX,l.dimY), yy=dot(l.dimY,l.dimY);
    float det=xx*yy-xy*xy;
    if(det<=0.f) return false;
    float qx=dot(q,l.dimX), qy=dot(q,l.dimY);
    float u=(yy*qx-xy*qy)/det;
    float v=(xx*qy-xy*qx)/det;
    if(fabsf(u)>.5f || fabsf(v)>.5f) return false;
    dist=t;
    return true;
}
#endif
D Energy visibility(const Params& p,V o,V d,float high,Band band
#ifdef ROUGH
                    ,unsigned& seed
#endif
#ifdef POLARIZED
                    ,Polar& e
#endif
){
    Energy trans=one;
    float low=eps;
    while(low<high){
        Hit h=closest(p,o,d,low,high);
        if(h.mat<0) break;
        const Material& m=p.materials[h.mat];
#ifdef ROUGH
        if(m.type==Microfacet){
            if(!m.freestanding) return {};
            float thickness=roughThickness(m,o+d*h.t,h.mn);
            V nl=dot(d,h.n)<0.f?h.n:h.n*-1.f;
            V t,b; roughFrame(nl,t,b);
            V wo=toLocal(d*-1.f,t,b,nl);
            if(wo.z<=0.f) return {};
            V hv=fromRough(rough::sampleVndf(toRough(wo),m.alpha,uniform(seed),uniform(seed)));
            float c=fmaxf(0.f,dot(wo,hv));
            Energy R,T; float nO,nI;
#ifdef POLARIZED
            rough::Mu mr,mt;
            roughStack(p,m,thickness,true,c,band,R,T,nO,nI,mr,mt);
            Polar el={e.q,e.u,e.v,toLocal(e.x,t,b,nl)};
            Polar f=framed(el,wo*-1.f,hv);
            T=share(f,mt);
            pass(f,mt,wo*-1.f);
            e={f.q,f.u,f.v,unit(toWorld(f.x,t,b,nl))};
#else
            roughStack(p,m,thickness,true,c,band,R,T,nO,nI);
#endif
            trans=trans*T;
            if(strength(trans)<=0.f) return {};
            low=nextafterf(h.t+eps,infinityRay);
            continue;
        }
#endif
        if(m.type!=ThinFilm) return {};
        float thickness=localThickness(p,m,o+d*h.t,h.mn,h.filmThickness);
#ifdef POLARIZED
        rough::Mu mr,mt;
        filmMu(indexOfRefraction(p,m,band),thickness,fabsf(dot(d,h.n)),band,mr,mt);
        Polar f=framed(e,d,h.n);
        trans=trans*share(f,mt);
        pass(f,mt,d);
        e=f;
#else
        trans=trans*(one-film(indexOfRefraction(p,m,band),thickness,fabsf(dot(d,h.n)),band));
#endif
        low=nextafterf(h.t+eps,infinityRay);
    }
    return trans;
}

#ifdef SPECTRAL_FILM
D bool hitsSun(const Params& p,V d){
    if(!p.sunOffset) return false;
    V v=d-p.sunDirection;
    return dot(v,v)<=p.sunChord2;
}
#endif

// Withheld (overlaps with coursework): light sampling at matte surfaces.
D Energy direct(const Params& p,V o,V n,unsigned& seed,Band band);

#ifdef ROUGH
// Withheld (overlaps with coursework): light sampling with multiple importance sampling.
D Energy directRough(const Params& p,const Material& m,V o,V nl,V t,V b,float thickness,bool outside,V woLocal,unsigned& seed,Band band
#ifdef POLARIZED
                     ,const Polar& eLocal
#endif
);
#endif

// Sample a BSDF and fold f * abs(cos) / PDF into the throughput.
D bool scatter(const Params& p,const Material& m,V position,V n,V mn,float primThickness,V& d,Energy& beta,unsigned& seed,Band band,bool& transmitted
#ifdef POLARIZED
               ,Polar& e
#endif
){
    transmitted=false;
#ifdef POLARIZED
    V d0=d;
#endif
    float cosine=-dot(d,n), c=fminf(1,fabsf(cosine));
    V reflected=d+n*(2*cosine);
    // Withheld (overlaps with coursework): matte and mirror branches.
    if(m.type==ThinFilm){
        float thickness=localThickness(p,m,position,mn,primThickness);
#ifdef POLARIZED
        rough::Mu mr,mt;
        filmMu(indexOfRefraction(p,m,band),thickness,c,band,mr,mt);
        Polar f=framed(e,d0,n);
        float pr=share(f,mr);
        if(uniform(seed)<pr){
            d=reflected;
            pass(f,mr,unit(d));
            e=f;
        }else{
            transmitted=true;
            pass(f,mt,unit(d));
            e=f;
        }
#else
        Energy r=film(indexOfRefraction(p,m,band),thickness,c,band);
        float pr=strength(r);
        if(uniform(seed)<pr){
            d=reflected;
            beta=beta*r*(1/pr);
        }else{
            transmitted=true;
            beta=beta*(one-r)*(1/(1-pr));
        }
#endif
    }// Withheld (overlaps with coursework): plain glass branch.
    else return false; // emission and CPU microfacet stub
    d=unit(d);
    return strength(beta)>0;
}

D Energy path(const Params& p,V o,V d,unsigned& seed,Band band){
    Energy result={}, beta=one;
#ifdef POLARIZED
    V xp=p.camera.right-d*dot(p.camera.right,d);
    V x0=dot(xp,xp)>1.e-20f?unit(xp):unit(cross(d,fabsf(d.x)>.9f?V{0,1,0}:V{1,0,0}));
    Polar e={p.polarizer?p.polarizerCos:0.f,p.polarizer?p.polarizerSin:0.f,0.f,x0};
    if(p.polarizer) beta=beta*.5f;
#endif
    bool cameraOrDelta=true, seenDiffuse=false;
    for(int depth=1;;depth++){
        Hit h=closest(p,o,d,depth==1 ? p.camera.nearClip : eps,
                            depth==1 ? p.camera.farClip : infinityRay);
#ifdef SCATTER
        if(p.mistOffset){
            bool inGas=h.mat<0;
            if(!inGas){
                const Material& hm=p.materials[h.mat];
                if(hm.type!=Optic){
                    inGas=true;
                }else{
                    const float* hs=p.spectra+hm.opticsOffset;
                    float nSide=(-dot(d,h.n)>0.f)?hs[band]:hs[40+band];
                    if(nSide==1.f) inGas=true;
                }
            }
            if(inGas){
                float t0=0.f, t1=h.mat<0?infinityRay:h.t;
                if(d.z==0.f){
                    if(o.z<p.mistLow || o.z>p.mistHigh) t1=t0;
                }else{
                    float za=(p.mistLow-o.z)/d.z;
                    float zb=(p.mistHigh-o.z)/d.z;
                    t0=fmaxf(t0,fminf(za,zb));
                    t1=fminf(t1,fmaxf(za,zb));
                }
                float sigma=p.spectra[p.mistOffset+band];
                if(t1>t0 && sigma>0.f){
                    float t=-logf(1.f-uniform(seed))/sigma;
                    if(t<t1-t0){
                        if(depth>=p.depth) break;
                        o=o+d*(t0+t);
#ifdef POLARIZED
                        V out=deflect(d,p.spectra+p.mistOffset+40+band*65,seed);
                        Polar f=framed(e,d,out);
                        pass(f,{1.f,1.f,1.f,0.f},out);
                        e=f;
                        d=out;
#else
                        d=deflect(d,p.spectra+p.mistOffset+40+band*65,seed);
#endif
                        cameraOrDelta=true;
                        continue;
                    }
                }
            }
        }
#endif
        if(h.mat<0){
#ifdef OPTICS
#ifdef POLARIZED
            if(cameraOrDelta) result=result+beta*picture(p,d,band)*skyShare(p,e,d);
#else
            if(cameraOrDelta) result=result+beta*picture(p,d,band);
#endif
#else
#ifdef POLARIZED
            if(cameraOrDelta) result=result+beta*environment(p,d,band)*skyShare(p,e,d);
#else
            if(cameraOrDelta) result=result+beta*environment(p,d,band);
#endif
#endif
#ifdef SPECTRAL_FILM
            // Omit diffuse -> specular -> sun caustics to avoid fireflies.
            if(!seenDiffuse && hitsSun(p,d)) result=result+beta*p.spectra[p.sunOffset+band];
#endif
            break;
        }
        const Material& m=p.materials[h.mat];
        if(cameraOrDelta && (depth>1 || p.accumulate || !p.depth))
            result=result+beta*source(p,m.emission,band,m.emissionOffset);
        if(!p.depth || m.type==Emission) break;
        o=o+d*h.t;
        bool prevCameraOrDelta=cameraOrDelta;
#ifdef ROUGH
        if(m.type==Microfacet){
            bool outside=dot(d*-1.f,h.n)>0.f;
            V nl=outside?h.n:h.n*-1.f;
            V t,b; roughFrame(nl,t,b);
            V woLocal=toLocal(d*-1.f,t,b,nl);
            float thickness=roughThickness(m,o,h.mn);
#ifdef POLARIZED
            Polar eLocal={e.q,e.u,e.v,toLocal(e.x,t,b,nl)};
            result=result+beta*directRough(p,m,o,nl,t,b,thickness,outside,woLocal,seed,band,eLocal);
#else
            result=result+beta*directRough(p,m,o,nl,t,b,thickness,outside,woLocal,seed,band);
#endif
            if(depth>=p.depth) break;
            V wiLocal; Energy weight; float pdfB; bool straight=false;
#ifdef POLARIZED
            Polar eOut;
            if(!roughSample(p,m,thickness,outside,woLocal,seed,band,wiLocal,weight,pdfB,straight,eLocal,eOut)) break;
            if(!straight) d=unit(toWorld(wiLocal,t,b,nl));
            e={eOut.q,eOut.u,eOut.v,unit(toWorld(eOut.x,t,b,nl))};
#else
            if(!roughSample(p,m,thickness,outside,woLocal,seed,band,wiLocal,weight,pdfB,straight)) break;
            if(!straight) d=unit(toWorld(wiLocal,t,b,nl));
#endif
            beta=beta*weight;
            cameraOrDelta=straight?(p.hemisphere?true:prevCameraOrDelta):(p.hemisphere?true:false);
            if(strength(beta)<=0.f) break;
            continue;
        }
#endif
#ifdef OPTICS
        if(m.type==Optic){
            if(depth>=p.depth) break;
            float cosine=-dot(d,h.n);
            bool front=cosine>0.f;
            float c=fminf(1.f,fabsf(cosine));
            const float* s=p.spectra+m.opticsOffset;
#ifdef SPECTRAL_FILM
            float nf=s[band], nb=s[40+band], kb=s[80+band];
            float lambdaNm=float(385+10*band);
            const float* layerPtr=m.layers>0?s+120+band:nullptr;
#else
            float nf=1.f, nb=1.f, kb=0.f;
            float lambdaNm=550.f;
            const float* layerPtr=nullptr;
#endif
            float n0=front?nf:nb;
            V nfN=front?h.n:h.n*-1.f;
            V reflected=d+h.n*(2.f*cosine);
            if(m.opaque){
                if(!front) break;
#ifdef POLARIZED
                rough::RT rt=rough::stack(n0,{1.f,0.f},{nb,kb},c,0.f,lambdaNm*1.e-9f,true);
                Polar f=framed(e,d,h.n);
                float R=share(f,rt.mr);
                if(R<=0.f) break;
                d=unit(reflected);
                pass(f,rt.mr,d);
                e=f;
                beta=beta*R;
#else
                float R=rough::stack(n0,{1.f,0.f},{nb,kb},c,0.f,lambdaNm*1.e-9f,true).r;
                if(R<=0.f) break;
                d=unit(reflected);
                beta=beta*R;
#endif
            }else{
                float n2=front?nb:nf;
#ifdef POLARIZED
                rough::RT rt=rough::coating(n0,n2,layerPtr,40,m.layerNm,m.layers,!front,c,lambdaNm);
                Polar f=framed(e,d,h.n);
                float R=share(f,rt.mr);
#else
                float R=rough::coating(n0,n2,layerPtr,40,m.layerNm,m.layers,!front,c,lambdaNm).r;
#endif
                float eta=n0/n2;
                float ct2=1.f-eta*eta*(1.f-c*c);
                if(R>=1.f || ct2<=0.f){
                    d=unit(reflected);
#ifdef POLARIZED
                    pass(f,rt.mr,d);
                    e=f;
#endif
                }else{
                    float pr=R;
                    if(p.opticsSplit>0.f && R>0.f){
                        pr=fmaxf(R,p.opticsSplit);
                        if(pr>1.f-p.opticsSplit) pr=fmaxf(R,1.f-p.opticsSplit);
                    }
                    if(uniform(seed)<pr){
                        d=unit(reflected);
                        if(p.opticsSplit>0.f && R>0.f) beta=beta*(R/pr);
#ifdef POLARIZED
                        pass(f,rt.mr,d);
                        e=f;
#endif
                    }else{
                        float ct=sqrtf(ct2);
                        d=unit(d*eta+nfN*(eta*c-ct));
                        float w=eta*eta;
                        if(p.opticsSplit>0.f && R>0.f) w*=(1.f-R)/(1.f-pr);
                        beta=beta*w;
#ifdef POLARIZED
                        pass(f,rt.mt,d);
                        e=f;
#endif
                    }
                }
            }
            cameraOrDelta=true;
            if(strength(beta)<=0.f) break;
            continue;
        }
#endif
#ifdef SCATTER
        if(m.type==Haze){
            if(depth>=p.depth) break;
            const float* s=p.spectra+m.opticsOffset;
            if(uniform(seed)>=s[band]){
#ifdef POLARIZED
                V out=deflect(d,s+40+band*65,seed);
                Polar f=framed(e,d,out);
                pass(f,{1.f,1.f,1.f,0.f},out);
                e=f;
                d=out;
#else
                d=deflect(d,s+40+band*65,seed);
#endif
            }
            cameraOrDelta=true;
            continue;
        }
#endif
        // Withheld (overlaps with coursework): direct light at matte surfaces, path termination and the next bounce.
        bool transmitted=false;
        if(transmitted) cameraOrDelta=p.hemisphere || prevCameraOrDelta;
    }
    return result;
}
#undef D
} // namespace

extern "C" __global__ void trace(gpu::Params p,
                                 gpu::PixelState* states,
                                 int group,
                                 int groups,
                                 unsigned long long totalTiles,
                                 int sampleBudget){
    unsigned long long localTile=unsigned(blockIdx.x)*4ull+unsigned(threadIdx.x>>5);
    unsigned long long tile=unsigned(group)+localTile*unsigned(groups);
    if(tile>=totalTiles) return;
    unsigned tilesX=(unsigned(p.width)+7u)/8u;
    unsigned tx=unsigned(tile%tilesX);
    unsigned ty=unsigned(tile/tilesX);
    int lane=threadIdx.x&31;
    int px=int(tx*8u+(unsigned(lane)&7u));
    int py=int(ty*4u+(unsigned(lane)>>3));
    if(px>=p.width || py>=p.height) return;
    unsigned long long slot=localTile*32ull+unsigned(lane);
    gpu::PixelState state=states[slot];
    if(state.finished) return;
    int i=py*p.width+px;
    int samples=state.samples;
    unsigned seed, spectralSeed;
    V sum;
    float mean, m2;
    int startBand=0;
    float cycle=0;
    if(samples==0){
        seed=(i+1u)*2654435761u ^ (p.seed*2246822519u);
        sum={};
        mean=0;
        m2=0;
#ifdef SPECTRAL_FILM
        // Independent stream avoids coupling wavelength choice to path length.
        spectralSeed=seed^0x9e3779b9u;
        startBand=0;
        cycle=0;
#else
        spectralSeed=0;
#endif
    }else{
        seed=state.seed;
        sum=state.sum;
        mean=state.mean;
        m2=state.m2;
#ifdef SPECTRAL_FILM
        spectralSeed=state.spectralSeed;
        startBand=state.startBand;
        cycle=state.cycle;
#else
        spectralSeed=0;
#endif
    }
    const gpu::Camera& cam=p.camera;
    int limit=min(p.spp,samples+sampleBudget);
    bool done=false;
    while(samples<limit){
        ++samples;
        // Withheld (overlaps with coursework): camera ray, including the lens.
        V o, d;
#ifdef SPECTRAL_FILM
        // A fresh random rotation and coprime stride distribute even a
        // partial cycle over the spectrum. The marginal PDF is 1/40.
        int step=(samples-1)%40;
        if(step==0) startBand=int(uniform(spectralSeed)*40);
        Band band=(startBand+17*step)%40;
        Energy radiance=path(p,o,unit(d),seed,band);
        if(p.bands) p.bands[40ull*i+band]+=radiance;
        V sample=gpu::weights[band]*(40.f*radiance);
        sum=sum+sample;
        cycle+=luminance(sample);
        if(step!=39) continue;
        float value=cycle/40;
        cycle=0;
        int observations=samples/40;
#else
        V sample=path(p,o,unit(d),seed,0);
        sum=sum+sample;
        float value=luminance(sample);
        int observations=samples;
#endif
        // Withheld (overlaps with coursework): adaptive sampling test.
    }
    if(done || samples>=p.spp){
#ifdef SPECTRAL_FILM
        // Each thread owns its full 40-bin record, pre-zeroed by the host.
        if(p.bands){
            for(int k=0;k<40;k++) p.bands[40ull*i+k]*=40.f/max(samples,1);
        }
#endif
        p.pixels[i]=sum*(1.f/max(samples,1));
        if(p.counts) p.counts[i]=samples;
        state.finished=1;
        states[slot]=state;
        return;
    }
    state.sum=sum;
    state.mean=mean;
    state.m2=m2;
    state.cycle=cycle;
    state.seed=seed;
    state.spectralSeed=spectralSeed;
    state.startBand=startBand;
    state.samples=samples;
    state.finished=0;
    states[slot]=state;
}
