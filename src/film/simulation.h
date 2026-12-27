#pragma once
#include "mesh.h"
#include "stability.h"
#include "inertial.h"
#include "vortex.h"
#include "shape.h"
#include "deform.h"
#include "rupture.h"
#include "refine.h"
#include "droplets.h"
#include "recoil.h"
#include "schedule.h"
#include "surface.h"
#include "cuda/export.h"
#include "cuda/profile.h"
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>

namespace film {
inline std::string model() {
    const char* value=std::getenv("CS184_FILM_MODEL");
    return value ? value : "perlin";
}
inline bool enabled() { return model()=="fluid" || model()=="inertial"; }

inline bool shapeEnabled() {
    const char* value=std::getenv("CS184_FILM_SHAPE");
    if (!value || !*value) return false;
    std::string s=value;
    if (s=="0" || s=="off" || s=="false") return false;
    if (s=="1" || s=="quadrupole" || s=="on" || s=="true") return true;
    throw std::runtime_error("Invalid CS184_FILM_SHAPE setting; expected 0, 1 or quadrupole");
}

inline bool deformEnabled() {
    const char* value=std::getenv("CS184_FILM_DEFORM");
    if (!value || !*value) return false;
    std::string s=value;
    if (s=="0" || s=="off" || s=="false") return false;
    if (s=="1" || s=="mesh" || s=="on" || s=="true") return true;
    throw std::runtime_error("Invalid CS184_FILM_DEFORM setting; expected 0, 1 or mesh");
}

inline bool ruptureEnabled() {
    const char* value=std::getenv("CS184_FILM_RUPTURE");
    if (!value || !*value) return false;
    std::string s=value;
    if (s=="0" || s=="off" || s=="false") return false;
    if (s=="1" || s=="on" || s=="true") return true;
    throw std::runtime_error("Invalid CS184_FILM_RUPTURE setting; expected 0 or 1");
}

inline bool dropletsEnabled() {
    const char* value=std::getenv("CS184_FILM_DROPLETS");
    if (!value || !*value) return false;
    std::string s=value;
    if (s=="0" || s=="off" || s=="false") return false;
    if (s=="1" || s=="on" || s=="true") return true;
    throw std::runtime_error("Invalid CS184_FILM_DROPLETS setting; expected 0 or 1");
}

inline bool dropLogEnabled() {
    const char* value=std::getenv("CS184_FILM_DROP_LOG");
    if (!value || !*value) return false;
    std::string s=value;
    if (s=="0" || s=="off" || s=="false") return false;
    if (s=="1" || s=="on" || s=="true") return true;
    throw std::runtime_error("Invalid CS184_FILM_DROP_LOG setting; expected 0 or 1");
}

inline bool recoilEnabled() {
    const char* value=std::getenv("CS184_FILM_RECOIL");
    if (!value || !*value) return false;
    std::string s=value;
    if (s=="0" || s=="off" || s=="false") return false;
    if (s=="1" || s=="on" || s=="true") return true;
    throw std::runtime_error("Invalid CS184_FILM_RECOIL setting; expected 0 or 1");
}

inline bool airEnabled() {
    const char* value=std::getenv("CS184_FILM_AIR");
    if (!value || !*value) return false;
    std::string s=value;
    if (s=="0" || s=="off" || s=="false") return false;
    if (s=="1" || s=="on" || s=="true") return true;
    throw std::runtime_error("Invalid CS184_FILM_AIR setting; expected 0 or 1");
}

inline bool ventEnabled() {
    const char* value=std::getenv("CS184_FILM_VENT");
    if (!value || !*value) return false;
    std::string s=value;
    if (s=="0" || s=="off" || s=="false") return false;
    if (s=="1" || s=="on" || s=="true") return true;
    throw std::runtime_error("Invalid CS184_FILM_VENT setting; expected 0 or 1");
}

inline bool dropDragEnabled() {
    const char* value=std::getenv("CS184_FILM_DROP_DRAG");
    if (!value || !*value) return false;
    std::string s=value;
    if (s=="0" || s=="off" || s=="false") return false;
    if (s=="1" || s=="on" || s=="true") return true;
    throw std::runtime_error("Invalid CS184_FILM_DROP_DRAG setting; expected 0 or 1");
}

inline int ruptureRefineSetting() {
    const char* text=std::getenv("CS184_FILM_RUPTURE_REFINE");
    if (!text || !*text) return 0;
    for (const char* p=text; *p; ++p) {
        if (*p<'0' || *p>'9')
            throw std::runtime_error("Invalid film setting CS184_FILM_RUPTURE_REFINE; expected integer in [0, 4]");
    }
    char* end=nullptr;
    unsigned long long val=std::strtoull(text,&end,10);
    if (end==text || *end || val>unsigned(refine::kMaxLevel))
        throw std::runtime_error("Invalid film setting CS184_FILM_RUPTURE_REFINE; expected integer in [0, 4]");
    return int(val);
}

inline int deformSubstepsSetting() {
    const char* text=std::getenv("CS184_FILM_DEFORM_SUBSTEPS");
    if (!text || !*text) return 1;
    for (const char* p=text; *p; ++p) {
        if (*p<'0' || *p>'9')
            throw std::runtime_error("Invalid film setting CS184_FILM_DEFORM_SUBSTEPS; expected integer in [1, 16]");
    }
    char* end=nullptr;
    unsigned long long val=std::strtoull(text,&end,10);
    if (end==text || *end || val<1ULL || val>16ULL)
        throw std::runtime_error("Invalid film setting CS184_FILM_DEFORM_SUBSTEPS; expected integer in [1, 16]");
    return int(val);
}

inline uint64_t dropSeedSetting() {
    const char* text=std::getenv("CS184_FILM_DROP_SEED");
    if (!text || !*text) return 1ULL;
    // Reject leading sign or whitespace to ensure a pure nonnegative integer.
    if (text[0]=='-' || text[0]=='+')
        throw std::runtime_error("Invalid film setting CS184_FILM_DROP_SEED; expected nonnegative integer");
    for (const char* p=text; *p; ++p) {
        if (*p<'0' || *p>'9')
            throw std::runtime_error("Invalid film setting CS184_FILM_DROP_SEED; expected nonnegative integer");
    }
    char* end=nullptr;
    unsigned long long val=std::strtoull(text,&end,10);
    if (end==text || *end || val>droplets::kMaxSeed)
        throw std::runtime_error("Invalid film setting CS184_FILM_DROP_SEED; expected integer in [0, 2147483647]");
    return uint64_t(val);
}

inline double doubleSetting(const char* key,double fallback,double low,double high) {
    const char* text=std::getenv(key);
    if (!text) return fallback;
    char* end=nullptr;
    double x=std::strtod(text,&end);
    if (end==text || *end || !std::isfinite(x) || x<low || x>high)
        throw std::runtime_error(std::string("Invalid film setting ")+key);
    return x;
}

inline float setting(const char* key,float fallback,float low,float high) {
    const char* text=std::getenv(key);
    if (!text) return fallback;
    char* end=nullptr;
    float x=std::strtof(text,&end);
    if (end==text || *end || !std::isfinite(x) || x<low || x>high)
        throw std::runtime_error(std::string("Invalid film setting ")+key);
    return x;
}

struct Totals {
    double liquid=0,soap=0,area=0,moment=0;
    double lo=1,hi=0;
};
inline Totals measure(const std::vector<Geo>& geo,const std::vector<Cell>& cells) {
    Totals t;
    for (size_t i=0;i<geo.size();++i) {
        auto u=cells[i];
        if (!(u.h>0 && u.h<=2.e-6f && u.g>=0 && u.g<=2.f))
            throw std::runtime_error("Film dried out or exceeded the stability envelope. Reduce CS184_FILM_SECONDS.");
        double a=geo[i].area;
        t.area+=a;
        t.liquid+=a*u.h;
        t.soap+=a*u.g;
        t.moment+=a*u.h*geo[i].y;
        t.lo=(std::min)(t.lo,u.h);
        t.hi=(std::max)(t.hi,u.h);
    }
    return t;
}

// Fixed sphere, SI units. A smooth deterministic initial perturbation models
// uneven coating at formation. No procedural field is added during evolution.
inline std::vector<Cell> initial(int n,int id,float mean,float variation) {
    std::vector<Cell> cells(6*n*n);
    for (int i=0;i<int(cells.size());++i) {
        float x,y,z;
        center(n,i,x,y,z);
        float phase=2.4f*id;
        float wave=.55f*sinf(5*x+2*y+phase)*cosf(4*z-3*y)
                  +.3f*cosf(7*y-4*x+2*z+phase)+.15f*sinf(11*z+5*x);
        cells[i]={mean*(1+variation*wave),1.f+variation*.08f*sinf(4*z+3*x+phase)};
    }
    return cells;
}

inline void loadStateNpy(const char* path, int& nOut, std::vector<Cell>& cells,
                         double& minNm, double& maxNm, double& meanNm) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error(std::string("Cannot open CS184_FILM_STATE file ")+path);
    const std::streamoff fileSize=file.tellg();
    if (fileSize<10) throw std::runtime_error(std::string("CS184_FILM_STATE file too small: ")+path);
    file.seekg(0);
    unsigned char prefix[10];
    if (!file.read(reinterpret_cast<char*>(prefix),10))
        throw std::runtime_error(std::string("Cannot read CS184_FILM_STATE header: ")+path);
    if (std::memcmp(prefix,"\x93NUMPY\x01\x00",8)!=0)
        throw std::runtime_error(std::string("CS184_FILM_STATE must be NPY v1.0: ")+path);
    const unsigned headerLen=unsigned(prefix[8]) | (unsigned(prefix[9])<<8);
    if (std::streamoff(10)+std::streamoff(headerLen)>fileSize)
        throw std::runtime_error(std::string("CS184_FILM_STATE truncated header: ")+path);
    std::string header(headerLen,'\0');
    if (!file.read(&header[0],std::streamsize(headerLen)))
        throw std::runtime_error(std::string("Cannot read CS184_FILM_STATE header: ")+path);
    auto fieldValue=[&](const char* key)->size_t {
        std::string k1=std::string("'")+key+"'";
        std::string k2=std::string("\"")+key+"\"";
        size_t pos=header.find(k1);
        if (pos==std::string::npos) pos=header.find(k2);
        if (pos==std::string::npos)
            throw std::runtime_error(std::string("CS184_FILM_STATE header missing ")+key);
        pos=header.find(':',pos);
        if (pos==std::string::npos)
            throw std::runtime_error(std::string("CS184_FILM_STATE malformed header field ")+key);
        ++pos;
        while (pos<header.size() && std::isspace(static_cast<unsigned char>(header[pos]))) ++pos;
        return pos;
    };
    const size_t descrPos=fieldValue("descr");
    if (header.compare(descrPos,5,"'<f4'")!=0 && header.compare(descrPos,5,"\"<f4\"")!=0)
        throw std::runtime_error("CS184_FILM_STATE dtype must be '<f4'");
    const size_t orderPos=fieldValue("fortran_order");
    if (header.compare(orderPos,5,"False")!=0)
        throw std::runtime_error("CS184_FILM_STATE fortran_order must be False");
    const size_t shapePos=fieldValue("shape");
    if (shapePos>=header.size() || header[shapePos]!='(')
        throw std::runtime_error("CS184_FILM_STATE malformed shape");
    int f=0, n1=0, n2=0;
    const char* s=header.c_str()+shapePos+1;
    char* end=nullptr;
    f=int(std::strtol(s,&end,10));
    while (end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (!end || *end!=',') throw std::runtime_error("CS184_FILM_STATE shape must be (6, n, n)");
    n1=int(std::strtol(end+1,&end,10));
    while (end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (!end || *end!=',') throw std::runtime_error("CS184_FILM_STATE shape must be (6, n, n)");
    n2=int(std::strtol(end+1,&end,10));
    while (end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (end && *end==',') {
        ++end;
        while (std::isspace(static_cast<unsigned char>(*end))) ++end;
    }
    if (!end || *end!=')' || f!=6 || n1!=n2 || n1<8 || n1>1024)
        throw std::runtime_error("CS184_FILM_STATE shape must be (6, n, n) with n in [8, 1024]");
    const size_t count=size_t(6)*size_t(n1)*size_t(n1);
    const std::streamoff expectedSize=std::streamoff(10)+std::streamoff(headerLen)
                                     +std::streamoff(count*sizeof(float));
    if (fileSize!=expectedSize)
        throw std::runtime_error("CS184_FILM_STATE file size does not match shape");
    std::vector<float> raw(count);
    if (!file.read(reinterpret_cast<char*>(raw.data()),std::streamsize(count*sizeof(float))))
        throw std::runtime_error("CS184_FILM_STATE failed reading thickness data");
    cells.resize(count);
    double lo=1.e30, hi=-1.e30, sum=0.0;
    for (size_t i=0; i<count; ++i) {
        const float nm=raw[i];
        if (!std::isfinite(nm) || !(nm>0.f && nm<=5000.f))
            throw std::runtime_error("CS184_FILM_STATE values must be finite and in (0, 5000] nm");
        lo=(std::min)(lo,double(nm));
        hi=(std::max)(hi,double(nm));
        sum+=double(nm);
        cells[i]={double(nm)*1.e-9,1.0};
    }
    nOut=n1;
    minNm=lo;
    maxNm=hi;
    meanNm=sum/double(count);
}

template<class Device>
void prepare(Device& device, void* module, gpu::HostScene& scene,gpu::Params& params,
             const std::atomic<bool>& running) {
    const bool wantRupture=ruptureEnabled();
    const bool wantDroplets=dropletsEnabled();
    const bool wantDropLog=dropLogEnabled();
    const bool wantRecoil=recoilEnabled();
    const bool wantAir=airEnabled();
    const bool wantVent=ventEnabled();
    const bool wantDropDrag=dropDragEnabled();
    const bool hasSchedule=schedule::isSet();
    const int ruptureRefine=ruptureRefineSetting();
    const bool wantSurface=surface::enabled();
    if (model()=="perlin") {
        if (wantSurface)
            throw std::runtime_error("CS184_FILM_SURFACE requires CS184_FILM_MODEL=fluid");
        if (wantRupture)
            throw std::runtime_error("CS184_FILM_RUPTURE requires fluid or inertial film with CS184_FILM_DEFORM=1");
        if (hasSchedule)
            throw std::runtime_error("CS184_FILM_RUPTURE_LIST requires fluid or inertial film with CS184_FILM_DEFORM=1 and CS184_FILM_RUPTURE=1");
        if (ruptureRefine>0)
            throw std::runtime_error("CS184_FILM_RUPTURE_REFINE requires fluid or inertial film with CS184_FILM_DEFORM=1 and CS184_FILM_RUPTURE=1");
        if (wantDroplets)
            throw std::runtime_error("CS184_FILM_DROPLETS requires fluid or inertial film with CS184_FILM_DEFORM=1 and CS184_FILM_RUPTURE=1");
        if (wantRecoil)
            throw std::runtime_error("CS184_FILM_RECOIL requires fluid or inertial film with CS184_FILM_DEFORM=1 and CS184_FILM_RUPTURE=1");
        if (wantAir)
            throw std::runtime_error("CS184_FILM_AIR requires fluid or inertial film with CS184_FILM_DEFORM=1, CS184_FILM_RUPTURE=1, and CS184_FILM_RECOIL=1");
        if (wantVent)
            throw std::runtime_error("CS184_FILM_VENT requires fluid or inertial film with CS184_FILM_DEFORM=1, CS184_FILM_RUPTURE=1, and CS184_FILM_RECOIL=1");
        if (wantDropDrag)
            throw std::runtime_error("CS184_FILM_DROP_DRAG requires fluid or inertial film with CS184_FILM_DEFORM=1, CS184_FILM_RUPTURE=1, and CS184_FILM_DROPLETS=1");
        return;
    }
    float mean=setting("CS184_FILM_NM",550,100,1000)*1.e-9f;
    if (model()=="constant") {
        if (wantSurface)
            throw std::runtime_error("CS184_FILM_SURFACE requires CS184_FILM_MODEL=fluid");
        if (wantRupture)
            throw std::runtime_error("CS184_FILM_RUPTURE requires fluid or inertial film with CS184_FILM_DEFORM=1");
        if (hasSchedule)
            throw std::runtime_error("CS184_FILM_RUPTURE_LIST requires fluid or inertial film with CS184_FILM_DEFORM=1 and CS184_FILM_RUPTURE=1");
        if (ruptureRefine>0)
            throw std::runtime_error("CS184_FILM_RUPTURE_REFINE requires fluid or inertial film with CS184_FILM_DEFORM=1 and CS184_FILM_RUPTURE=1");
        if (wantDroplets)
            throw std::runtime_error("CS184_FILM_DROPLETS requires fluid or inertial film with CS184_FILM_DEFORM=1 and CS184_FILM_RUPTURE=1");
        if (wantRecoil)
            throw std::runtime_error("CS184_FILM_RECOIL requires fluid or inertial film with CS184_FILM_DEFORM=1 and CS184_FILM_RUPTURE=1");
        if (wantAir)
            throw std::runtime_error("CS184_FILM_AIR requires fluid or inertial film with CS184_FILM_DEFORM=1, CS184_FILM_RUPTURE=1, and CS184_FILM_RECOIL=1");
        if (wantVent)
            throw std::runtime_error("CS184_FILM_VENT requires fluid or inertial film with CS184_FILM_DEFORM=1, CS184_FILM_RUPTURE=1, and CS184_FILM_RECOIL=1");
        if (wantDropDrag)
            throw std::runtime_error("CS184_FILM_DROP_DRAG requires fluid or inertial film with CS184_FILM_DEFORM=1, CS184_FILM_RUPTURE=1, and CS184_FILM_DROPLETS=1");
        params.constantThickness=mean;
        return;
    }
    if (model()=="state") {
        const std::pair<bool,const char*> incompatible[]={
            {wantRupture,"CS184_FILM_RUPTURE"},
            {hasSchedule,"CS184_FILM_RUPTURE_LIST"},
            {ruptureRefine>0,"CS184_FILM_RUPTURE_REFINE"},
            {wantDroplets,"CS184_FILM_DROPLETS"},
            {wantRecoil,"CS184_FILM_RECOIL"},
            {wantAir,"CS184_FILM_AIR"},
            {wantVent,"CS184_FILM_VENT"},
            {wantDropDrag,"CS184_FILM_DROP_DRAG"},
            {shapeEnabled(),"CS184_FILM_SHAPE"},
            {deformEnabled(),"CS184_FILM_DEFORM"},
        };
        for (const auto& check:incompatible)
            if (check.first)
                throw std::runtime_error(std::string(check.second)+" is incompatible with CS184_FILM_MODEL=state");
        const char* statePath=std::getenv("CS184_FILM_STATE");
        if (!statePath || !*statePath)
            throw std::runtime_error("CS184_FILM_STATE is required when CS184_FILM_MODEL=state");
        int n=0;
        std::vector<Cell> cells;
        double minNm=0.0, maxNm=0.0, meanNm=0.0;
        loadStateNpy(statePath,n,cells,minNm,maxNm,meanNm);
        int filmSphereCount=0;
        for (const auto& a:scene.primitives) if (scene.materials[a.material].type==gpu::ThinFilm) {
            if (!a.sphere) throw std::runtime_error("CS184_FILM_STATE requires spherical thin-film primitives");
            ++filmSphereCount;
        }
        if (!filmSphereCount) throw std::runtime_error("No thin-film spheres found for CS184_FILM_STATE");
        params.filmResolution=n;
        auto uploaded=device.upload(cells);
        for (auto& a:scene.primitives) {
            auto mat=scene.materials[a.material];
            if (mat.type!=gpu::ThinFilm) continue;
            mat.filmCells=uploaded;
            a.material=int(scene.materials.size());
            scene.materials.push_back(mat);
        }
        std::printf("[FilmState] n=%d min_nm=%.3f max_nm=%.3f mean_nm=%.3f\n",n,minNm,maxNm,meanNm);
        return;
    }
    if (!enabled()) throw std::runtime_error("Expected perlin, fluid, inertial, constant or state film");
    const bool inertia=model()=="inertial";
    const bool deform=shapeEnabled();
    const bool meshDeform=deformEnabled();
    if (wantSurface) {
        if (inertia)
            throw std::runtime_error("CS184_FILM_SURFACE requires CS184_FILM_MODEL=fluid (inertial is not supported)");
        if (deform)
            throw std::runtime_error("CS184_FILM_SURFACE cannot be combined with CS184_FILM_SHAPE");
        if (meshDeform)
            throw std::runtime_error("CS184_FILM_SURFACE cannot be combined with CS184_FILM_DEFORM");
        if (wantRecoil)
            throw std::runtime_error("CS184_FILM_SURFACE cannot be combined with CS184_FILM_RECOIL");
        if (wantAir)
            throw std::runtime_error("CS184_FILM_SURFACE cannot be combined with CS184_FILM_AIR");
        if (wantVent)
            throw std::runtime_error("CS184_FILM_SURFACE cannot be combined with CS184_FILM_VENT");
        if (wantDropDrag)
            throw std::runtime_error("CS184_FILM_SURFACE cannot be combined with CS184_FILM_DROP_DRAG");
        if (hasSchedule)
            throw std::runtime_error("CS184_FILM_SURFACE cannot be combined with CS184_FILM_RUPTURE_LIST");
        if (ruptureRefine>0)
            throw std::runtime_error("CS184_FILM_SURFACE cannot be combined with CS184_FILM_RUPTURE_REFINE");
        if (wantDroplets && !wantRupture)
            throw std::runtime_error("CS184_FILM_DROPLETS requires CS184_FILM_RUPTURE=1 with CS184_FILM_SURFACE=1");
        surface::prepare(device,module,scene,params,running);
        return;
    }
    if (deform && meshDeform)
        throw std::runtime_error("CS184_FILM_DEFORM and CS184_FILM_SHAPE are mutually exclusive");
    if (wantRupture && !meshDeform)
        throw std::runtime_error("CS184_FILM_RUPTURE requires CS184_FILM_DEFORM=1 (and cannot be combined with CS184_FILM_SHAPE=1)");
    if (hasSchedule && (!wantRupture || !meshDeform))
        throw std::runtime_error("CS184_FILM_RUPTURE_LIST requires CS184_FILM_DEFORM=1 and CS184_FILM_RUPTURE=1");
    if (ruptureRefine>0 && (!wantRupture || !meshDeform))
        throw std::runtime_error("CS184_FILM_RUPTURE_REFINE requires CS184_FILM_DEFORM=1 and CS184_FILM_RUPTURE=1");
    if (wantDroplets && (!wantRupture || !meshDeform))
        throw std::runtime_error("CS184_FILM_DROPLETS requires CS184_FILM_DEFORM=1 and CS184_FILM_RUPTURE=1");
    if (wantRecoil && (!wantRupture || !meshDeform))
        throw std::runtime_error("CS184_FILM_RECOIL requires CS184_FILM_DEFORM=1 and CS184_FILM_RUPTURE=1");
    if (wantAir && (!wantRecoil || !wantRupture || !meshDeform))
        throw std::runtime_error("CS184_FILM_AIR requires CS184_FILM_DEFORM=1, CS184_FILM_RUPTURE=1, and CS184_FILM_RECOIL=1");
    if (wantVent && (!wantRecoil || !wantRupture || !meshDeform))
        throw std::runtime_error("CS184_FILM_VENT requires CS184_FILM_DEFORM=1, CS184_FILM_RUPTURE=1, and CS184_FILM_RECOIL=1");
    if (wantDropDrag && (!wantDroplets || !wantRupture || !meshDeform))
        throw std::runtime_error("CS184_FILM_DROP_DRAG requires CS184_FILM_DEFORM=1, CS184_FILM_RUPTURE=1, and CS184_FILM_DROPLETS=1");
    air::Params airCfg;
    if (wantAir) {
        airCfg.enabled=true;
        airCfg.densityKgM3=doubleSetting("CS184_FILM_AIR_DENSITY",1.2,0.0,10.0);
        const char* caText=std::getenv("CS184_FILM_AIR_CA");
        if (!caText || !*caText) {
            airCfg.followOpening=true;
            airCfg.cA=0.0;
        } else {
            airCfg.followOpening=false;
            airCfg.cA=doubleSetting("CS184_FILM_AIR_CA",0.5,0.0,5.0);
        }
        airCfg.cD=doubleSetting("CS184_FILM_AIR_CD",1.0,0.0,5.0);
        airCfg.stepUs=doubleSetting("CS184_FILM_AIR_STEP_US",25.0,2.0,100.0);
        air::validateParams(airCfg);
    }
    vent::Params ventCfg;
    if (wantVent) {
        ventCfg.enabled=true;
        ventCfg.cD=doubleSetting("CS184_FILM_VENT_CD",0.65,0.1,1.0);
        ventCfg.scale=doubleSetting("CS184_FILM_VENT_SCALE",1.0,0.0,2.0);
        ventCfg.stepUs=doubleSetting("CS184_FILM_VENT_STEP_US",10.0,2.0,100.0);
        vent::validateParams(ventCfg);
    }
    droplets::Params dropletsCfg;
    if (wantDroplets) {
        dropletsCfg.enabled=true;
        dropletsCfg.logDrops=wantDropLog;
        dropletsCfg.fraction=doubleSetting("CS184_FILM_DROP_FRACTION",0.12,0.0,0.5);
        dropletsCfg.seed=dropSeedSetting();
    }
    droplets::DragParams dropDragCfg;
    if (wantDropDrag) {
        dropDragCfg.enabled=true;
        dropDragCfg.scale=doubleSetting("CS184_FILM_DROP_DRAG_SCALE",1.0,0.0,2.0);
        droplets::validateDragParams(dropDragCfg);
    }
    schedule::Config scheduleCfg;
    double scheduleClockMs=0.0;
    rupture::Params ruptureCfg;
    if (hasSchedule) {
        scheduleCfg=schedule::parseFromEnv();
        scheduleClockMs=doubleSetting("CS184_FILM_RUPTURE_MS",0.0,0.0,100000.0);
        ruptureCfg.enabled=true;
        ruptureCfg.elapsedMs=scheduleClockMs;
    } else if (wantRupture) {
        ruptureCfg.enabled=true;
        ruptureCfg.elapsedMs=double(setting("CS184_FILM_RUPTURE_MS",0.f,0.f,100000.f));
        ruptureCfg.seedDir={
            double(setting("CS184_FILM_RUPTURE_X",0.f,-1.e6f,1.e6f)),
            double(setting("CS184_FILM_RUPTURE_Y",0.f,-1.e6f,1.e6f)),
            double(setting("CS184_FILM_RUPTURE_Z",1.f,-1.e6f,1.e6f))
        };
        if (deform::norm(ruptureCfg.seedDir)<=1.e-12)
            throw std::runtime_error("CS184_FILM_RUPTURE_X/Y/Z must specify a non-zero direction vector");
    }
    deform::Params meshCfg;
    if (meshDeform) {
        meshCfg.enabled=true;
        float subdiv=setting("CS184_FILM_DEFORM_SUBDIV",3.f,2.f,4.f);
        if (subdiv!=std::floor(subdiv))
            throw std::runtime_error("CS184_FILM_DEFORM_SUBDIV must be integral");
        meshCfg.subdiv=int(subdiv);
        meshCfg.amp=setting("CS184_FILM_DEFORM_AMP",.35f,-.6f,.6f);
        meshCfg.mode=deform::parseMode(std::getenv("CS184_FILM_DEFORM_MODE"));
        meshCfg.damping=setting("CS184_FILM_DEFORM_DAMPING",.05f,0.f,1.f);
        float iters=setting("CS184_FILM_DEFORM_REMESH_ITERS",3.f,0.f,10.f);
        if (iters!=std::floor(iters))
            throw std::runtime_error("CS184_FILM_DEFORM_REMESH_ITERS must be integral");
        meshCfg.remeshIters=int(iters);
        meshCfg.substeps=deformSubstepsSetting();
        meshCfg.gasDensity=setting("CS184_FILM_GAS_DENSITY",1.2f,0.f,20.f);
    }
    shape::Params shapeCfg;
    if (deform) {
        shapeCfg.enabled=true;
        shapeCfg.q0=setting("CS184_FILM_SHAPE_AMP",0.f,-.25f,.25f);
        shapeCfg.b0=setting("CS184_FILM_BREATH_AMP",0.f,-.05f,.05f);
        shapeCfg.gasDensity=setting("CS184_FILM_GAS_DENSITY",1.2f,0.f,20.f);
        shapeCfg.gasGamma=setting("CS184_FILM_GAS_GAMMA",1.4f,1.f,2.f);
        shapeCfg.ambientPa=setting("CS184_FILM_ATM_PA",101325.f,1000.f,1.e6f);
        shapeCfg.damping=setting("CS184_FILM_SHAPE_DAMPING",0.f,0.f,1.f);
    }
    Vortex vortex{0,.25,false};
    if (inertia) {
        vortex.spin=setting("CS184_FILM_VORTEX",0,-200,200);
        vortex.width=setting("CS184_FILM_WIDTH",.25f,.08f,.6f);
        vortex.pair=setting("CS184_FILM_PAIR",0,0,1)==1;
    }
    float shear=inertia?setting("CS184_FILM_SHEAR",0,-100,100):0;
    float spin=inertia?setting("CS184_FILM_SPIN",vortex.spin||shear?0.f:4.f,-100,100):0;
    float res=setting("CS184_FILM_GRID",32,8,256);
    if (res!=std::floor(res)) throw std::runtime_error("Film grid size must be integral");
    int n=params.filmResolution=int(res);
    double time=setting("CS184_FILM_SECONDS",(inertia || deform || meshDeform)?.1f:30.f,0,600);
    float variation=setting("CS184_FILM_VARIATION",.35f,0,.7f);
    float radius=setting("CS184_FILM_RADIUS_MM",15,1,100)*.001f;
    Config c{6*n*n, radius,0,setting("CS184_FILM_GRAVITY",9.81f,-20,20),
        setting("CS184_FILM_VISCOSITY",.001f,.0001f,1),
        setting("CS184_FILM_TENSION",.03f,0,.1f),
        setting("CS184_FILM_ELASTICITY",inertia?.00025f:.000025f,0,.01f),
        setting("CS184_FILM_DIFFUSION",1.e-9f,0,1.e-6f),
        setting("CS184_FILM_EVAP_NM_S",1.f,0,100)*1.e-9f,
        shear,inertia?setting("CS184_FILM_DRAG",shear?.003f:0.f,0,1):0};
    float largest=0;
    int filmSphereCount=0;
    for (const auto& a:scene.primitives) if (scene.materials[a.material].type==gpu::ThinFilm) {
        if (!a.sphere) throw std::runtime_error("Fluid film requires spherical thin-film primitives");
        largest=(std::max)(largest,a.radius);
        ++filmSphereCount;
    }
    if (!(largest>0)) throw std::runtime_error("No thin-film spheres found");
    if (hasSchedule) schedule::validateIndices(scheduleCfg,filmSphereCount);
    gpu::ScopedTimer gridSetupTimer("film.grid");
    auto& driver=device.driver;
    void *laplace=nullptr,*step=nullptr;
    driver.call("cuModuleGetFunction",&laplace,module,"filmLaplace");
    driver.call("cuModuleGetFunction",&step,module,inertia?"inertialStep":"filmStep");
    auto grid=mesh(n);
    auto geo=device.upload(grid);
    auto lap=device.template allocate<float>(c.count);
    gridSetupTimer.stop();
    std::vector<gpu::Primitive> roomPrimitivesW;
    if (hasSchedule) {
        for (const auto& prim:scene.primitives) {
            if (prim.sphere) continue;
            if (scene.materials[prim.material].type==gpu::ThinFilm) continue;
            roomPrimitivesW.push_back(prim);
        }
    }
    std::vector<gpu::Primitive> deformTriangles;
    std::vector<bool> replacedPrimitive(scene.primitives.size(),false);
    int id=0;
    for (size_t pi=0; pi<scene.primitives.size(); ++pi) {
        auto& a=scene.primitives[pi];
        auto mat=scene.materials[a.material];
        if (mat.type!=gpu::ThinFilm) continue;
        gpu::ScopedTimer gridTimer("film.grid");
        c.radius=radius*(a.radius/largest);
        float speedBound=std::abs(spin)+std::abs(shear)+float(std::abs(vortex.spin)*vortex.width*(vortex.pair?2:1));
        double dt=inertia?inertialDt(c,grid,mean,speedBound):stableStep(c,grid.data());
        double steps=std::ceil(time/dt);
        if (!std::isfinite(steps) || steps>1000000)
            throw std::runtime_error("Film needs over a million steps. Reduce grid size or elapsed time.");
        int count=int(steps);
        c.dt=count ? float(time/count) : 0;
        auto cells=initial(n,id,mean,variation);
        std::vector<Velocity> velocity;
        Velocity *u=nullptr,*v=nullptr;
        Motion initialMotion;
        double gamma[2]={};
        if (inertia) {
            velocity=rotation(n,c.radius,spin);
            if (vortex.spin) swirl::seed(velocity,n,c.radius,vortex);
            if (vortex.spin || shear) {
                swirl::Rings rings(n,c.radius,vortex.width,velocity);
                gamma[0]=rings.circulation(swirl::axis(vortex.pair,1));
                gamma[1]=rings.circulation(swirl::axis(vortex.pair,-1));
            }
            if (std::getenv("CS184_FILM_MARKER")) {
                for (int i=0;i<c.count;++i) {
                    float x,y,z; center(n,i,x,y,z);
                    cells[i]={mean*(1.+.2*x),1.};
                }
            }
            initialMotion=motion(n,grid,cells,velocity,c.radius);
            u=device.upload(velocity);
            v=device.template allocate<Velocity>(cells.size());
        }
        auto before=measure(grid,cells);
        auto in=device.upload(cells);
        auto out=device.template allocate<Cell>(cells.size());
        void* args[]={&c,&geo,&in,&lap,&out,&u,&v,&n};
        const unsigned blocks=(c.count+127)/128;
        auto start=std::chrono::steady_clock::now();
        for (int j=0;j<count;++j) {
            if (!running) return;
            driver.call("cuLaunchKernel",laplace,blocks,1u,1u,128u,1u,1u,0u,(void*)nullptr,args,(void**)nullptr);
            driver.call("cuLaunchKernel",step,blocks,1u,1u,128u,1u,1u,0u,(void*)nullptr,args,(void**)nullptr);
            std::swap(in,out);
            if (inertia) std::swap(u,v);
            if ((j+1)%1024==0) {
                device.download(cells,in);
                measure(grid,cells);
            }
        }
        device.download(cells,in);
        auto after=measure(grid,cells);
        if (inertia) {
            device.download(velocity,u);
            Motion m=motion(n,grid,cells,velocity,c.radius);
            if(vortex.spin || shear) {
                swirl::Rings rings(n,c.radius,vortex.width,velocity);
                if(vortex.spin) {
                    rings.report(vortex,1,gamma[0]);
                    if(vortex.pair) rings.report(vortex,-1,gamma[1]);
                }
                if(shear) std::printf("[Wind] shear=%.7g drag=%.7g equatorial_loop=%.10g\n",
                    shear,c.drag,rings.circulation({0,0,1}));
            }
            double angle=std::atan2(initialMotion.mz*m.mx-initialMotion.mx*m.mz,
                                    initialMotion.mx*m.mx+initialMotion.mz*m.mz);
            std::printf("[Momentum] initial_J=%.10g final_J=%.10g angular_y=%.10g radial=%.8g angle=%.8g\n",
                        initialMotion.energy,m.energy,m.angular,m.radial,angle);
        }
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        double waterError=(after.liquid-before.liquid+time*c.evaporation*before.area)/before.liquid;
        double soapError=after.soap/before.soap-1;
        std::printf("[Film] sphere=%d radius_mm=%.4f seconds=%.4f steps=%d min_nm=%.3f max_nm=%.3f mean_nm=%.3f delta_y=%.8f liquid_error=%.8g soap_error=%.8g ms=%.3f\n",
            id,c.radius*1000,time,count,after.lo*1e9,after.hi*1e9,after.liquid/after.area*1e9,
            after.moment/after.liquid-before.moment/before.liquid,waterError,soapError,ms);
        if (std::abs(waterError)>.001 || std::abs(soapError)>.001)
            throw std::runtime_error("Film conservation error exceeds 0.1 percent");
        gridTimer.stop();
        if (deform) {
            shapeCfg.radius=c.radius;
            shapeCfg.thickness=mean;
            shapeCfg.tension=c.tension;
            auto st=shape::integrate(shapeCfg,time);
            a.scale={float(st.sx),float(st.sy),float(st.sz)};
            std::printf("[Shape] sphere=%d r0_mm=%.4f b=%.8g q=%.8g sx=%.8f sy=%.8f sz=%.8f vol_ratio=%.10g p_pa=%.6f p0_pa=%.6f omega0=%.8g omega2=%.8g energy_err=%.8g\n",
                id,c.radius*1000,st.b,st.q,st.sx,st.sy,st.sz,st.volumeRatio,
                st.pressurePa,st.restPressurePa,st.omega0,st.omega2,st.energyError);
        }
        // Materials can be shared by several spheres. Give each its own state
        // without invalidating the user-facing IDs for native spectral inputs.
        mat.filmCells=in;
        int matId=int(scene.materials.size());
        a.material=matId;
        scene.materials.push_back(mat);
        if (meshDeform) {
            meshCfg.radius=c.radius;
            meshCfg.thickness=mean;
            meshCfg.tension=c.tension;
            deform::Stats dst{};
            meshCfg.sourceLiquid=after.liquid;
            meshCfg.sourceSoap=after.soap;
            // Reuse the same seam-aware interpolant for both evolved fields.
            auto surfactant=cells;
            for (auto& cell:surfactant) cell.h=cell.g;
            auto sampleFn=[&](float sx,float sy,float sz,double& hOut,double& gOut) {
                hOut=double(thickness(cells.data(),n,sx,sy,sz));
                gOut=double(thickness(surfactant.data(),n,sx,sy,sz));
            };
            gpu::ScopedTimer deformTimer("film.deform");
            auto dm=deform::simulate(meshCfg,time,sampleFn,dst);
            deformTimer.stop();
            std::printf("[Deform] sphere=%d r0_mm=%.4f mode=%s verts=%d faces=%d edges=%d nonmanifold=%d splits=%d collapses=%d flips=%d vol_ratio=%.10g vol_err=%.8g area_ratio=%.8g sphericity=%.8g non_ellip=%.8g min_edge=%.6g max_edge=%.6g min_quality=%.6g liquid_err=%.8g soap_err=%.8g min_nm=%.3f max_nm=%.3f mean_nm=%.3f ms=%.3f\n",
                id,c.radius*1000,deform::modeName(meshCfg.mode),dst.verts,dst.faces,dst.edges,
                dst.nonManifold,dst.splits,dst.collapses,dst.flips,
                dst.volumeRatio,dst.volumeError,dst.areaRatio,dst.sphericity,dst.nonEllipsoid,
                dst.minEdge,dst.maxEdge,dst.minQuality,dst.liquidError,dst.soapError,
                dst.minNm,dst.maxNm,dst.meanNm,dst.ms);
            if (dst.nonManifold!=0)
                throw std::runtime_error("Deformable bubble mesh became non-manifold");
            if (std::abs(dst.volumeError)>1.e-6)
                throw std::runtime_error("Deformable bubble volume error exceeds tolerance");
            if (std::abs(dst.liquidError)>1.e-6 || std::abs(dst.soapError)>1.e-6)
                throw std::runtime_error("Deformable bubble conservation error exceeds tolerance");

            gpu::Vec centerW=a.a;
            float scaleW=a.radius;
            const schedule::Entry* schedEntry=hasSchedule ? schedule::find(scheduleCfg,id) : nullptr;
            const double schedStartMs=schedEntry ? schedEntry->startMs : -1.0;
            const double schedElapsedMs=schedEntry ? (scheduleClockMs-schedEntry->startMs) : 0.0;
            const bool runRupture=hasSchedule ? (schedEntry && schedElapsedMs>0.0) : wantRupture;
            if (hasSchedule && !runRupture) {
                std::printf("[Schedule] sphere=%d x=%.9g y=%.9g z=%.9g radius=%.9g start_ms=%.6f elapsed_ms=%.6f close_ms=%.6f state=%s\n",
                    id,double(centerW.x),double(centerW.y),double(centerW.z),double(scaleW),
                    schedStartMs,schedElapsedMs,0.0,"whole");
            }
            if (runRupture) {
                ruptureCfg.radius=c.radius;
                ruptureCfg.tension=c.tension;
                ruptureCfg.seedVertex=-1;
                if (hasSchedule) {
                    ruptureCfg.seedDir=schedEntry->dir;
                    ruptureCfg.elapsedMs=schedElapsedMs;
                }
                deform::Mesh* activeMesh=&dm;
                deform::Mesh refinedMesh;
                if (ruptureRefine>0) {
                    gpu::ScopedTimer refineTimer("film.refine");
                    auto rf=refine::apply(dm,ruptureCfg.seedDir,c.radius,ruptureRefine);
                    refineTimer.stop();
                    const auto& rfs=rf.stats;
                    std::printf("[Refine] sphere=%d level=%d seed_idx=%d valence=%d verts_before=%d verts_after=%d faces_before=%d faces_after=%d patch_radius_m=%.17g first_ring_m=%.17g area_err=%.17g vol_err=%.17g liquid_err=%.17g soap_err=%.17g\n",
                        id,rfs.level,rfs.seedIdx,rfs.valence,rfs.vertsBefore,rfs.vertsAfter,
                        rfs.facesBefore,rfs.facesAfter,rfs.patchRadiusM,rfs.firstRingM,
                        rfs.areaErr,rfs.volErr,rfs.liquidErr,rfs.soapErr);
                    refinedMesh=std::move(rf.mesh);
                    activeMesh=&refinedMesh;
                    ruptureCfg.seedVertex=rfs.seedIdx;
                }
                gpu::ScopedTimer ruptureTimer("film.rupture");
                rupture::ArrivalField schedArrival;
                double closeMs=0.0;
                bool isGone=false;
                double evalMs=ruptureCfg.elapsedMs;
                rupture::Result rr;
                if (hasSchedule) {
                    (void)rupture::validatePreCutMesh(*activeMesh,ruptureCfg);
                    const int schedSeedIdx=ruptureCfg.seedVertex>=0
                        ? ruptureCfg.seedVertex
                        : rupture::selectSeedVertex(*activeMesh,ruptureCfg.seedDir);
                    if (schedSeedIdx<0 || schedSeedIdx>=int(activeMesh->verts.size()))
                        throw std::runtime_error("Rupture seedVertex index is out of range for mesh");
                    schedArrival=rupture::computeArrivalField(*activeMesh,schedSeedIdx,c.radius,c.tension);
                    const double tMaxMs=schedArrival.maxS*1e3;
                    if (schedElapsedMs>=0.5*tMaxMs) {
                        closeMs=schedule::findCloseMs(*activeMesh,ruptureCfg,schedArrival);
                        isGone=(schedElapsedMs>=closeMs);
                    }
                    evalMs=isGone ? closeMs : schedElapsedMs;
                    ruptureCfg.elapsedMs=evalMs;
                    rr=rupture::apply(*activeMesh,ruptureCfg,&schedArrival.times,/*buildRim=*/true);
                    std::printf("[Schedule] sphere=%d x=%.9g y=%.9g z=%.9g radius=%.9g start_ms=%.6f elapsed_ms=%.6f close_ms=%.6f state=%s\n",
                        id,double(centerW.x),double(centerW.y),double(centerW.z),double(scaleW),
                        schedStartMs,schedElapsedMs,closeMs,isGone ? "gone" : "opening");
                } else {
                    rr=rupture::apply(*activeMesh,ruptureCfg);
                }
                ruptureTimer.stop();
                auto replayCfg=ruptureCfg;
                if (hasSchedule) {
                    replayCfg.elapsedMs=evalMs;
                } else if (wantDroplets || wantRecoil) {
                    // Retain the legacy film geometry when disabled, but avoid
                    // float quantization of event/query times for replay and recoil.
                    replayCfg.elapsedMs=doubleSetting("CS184_FILM_RUPTURE_MS",0.0,0.0,100000.0);
                }
                droplets::Result dr;
                if (wantDroplets) {
                    gpu::ScopedTimer dropletsTimer("film.droplets");
                    dropletsCfg.radius=c.radius;
                    dropletsCfg.tension=c.tension;
                    dropletsCfg.gravity=double(c.gravity);
                    dr=droplets::apply(*activeMesh,replayCfg,rr,dropletsCfg,id,
                                       hasSchedule ? &schedArrival.times : nullptr);
                    dropletsTimer.stop();
                }
                recoil::Result rc;
                air::Result airRes;
                vent::Result ventRes;
                if (wantRecoil) {
                    gpu::ScopedTimer recoilTimer("film.recoil");
                    // Preserve the specified acceleration in the double-precision
                    // ballistic solve instead of widening the CUDA grid's float.
                    const double gravity=doubleSetting("CS184_FILM_GRAVITY",9.81,-20.,20.);
                    rc=recoil::apply(*activeMesh,replayCfg,rr,dr,gravity,id,
                                     wantAir ? &airCfg : nullptr,
                                     wantAir ? &airRes : nullptr,
                                     wantVent ? &ventCfg : nullptr,
                                     wantVent ? &ventRes : nullptr);
                    recoilTimer.stop();
                }
                droplets::Particle lastDrop;
                double lastLiquidErr=0.0;
                if (isGone) {
                    const double shedVol=wantDroplets ? dr.stats.shedVolFromRadiiM3 : 0.0;
                    const double shedSoap=wantDroplets ? dr.stats.shedSoap : 0.0;
                    const double lastVol=rr.stats.initVolM3-shedVol;
                    if (!(lastVol>0.0) || !std::isfinite(lastVol))
                        throw std::runtime_error("Last drop has non-positive liquid volume");
                    const double lastSoap=(std::max)(0.0,rr.stats.initSoap-shedSoap);
                    const double R=double(c.radius);
                    const double R2=R*R;
                    deform::V3 weightedPos{};
                    double filmVolSum=0.0;
                    for (const auto& t:rr.film.tris) {
                        const deform::V3& p0=rr.film.verts[t.v[0]];
                        const deform::V3& p1=rr.film.verts[t.v[1]];
                        const deform::V3& p2=rr.film.verts[t.v[2]];
                        const double dV=deform::triAreaPts(p0,p1,p2)*R2*t.h;
                        const deform::V3 centroidM=((p0+p1+p2)/3.0)*R;
                        filmVolSum+=dV;
                        weightedPos=weightedPos+centroidM*dV;
                    }
                    double rimVolSum=rr.stats.rimVolM3;
                    if (!rr.loop.empty() && rimVolSum>0.0) {
                        double perim=0.0;
                        deform::V3 rimWeighted{};
                        const size_t nLoop=rr.loop.size();
                        for (size_t i=0; i<nLoop; ++i) {
                            const deform::V3 pA=rr.film.verts[rr.loop[i]]*R;
                            const deform::V3 pB=rr.film.verts[rr.loop[(i+1)%nLoop]]*R;
                            const double len=deform::norm(pB-pA);
                            rimWeighted=rimWeighted+(pA+pB)*(0.5*len);
                            perim+=len;
                        }
                        if (perim>0.0) {
                            weightedPos=weightedPos+(rimWeighted/perim)*rimVolSum;
                        } else {
                            rimVolSum=0.0;
                        }
                    }
                    const double totalRemVol=filmVolSum+rimVolSum;
                    if (!(totalRemVol>0.0) || !std::isfinite(totalRemVol))
                        throw std::runtime_error("Last drop centre computation encountered non-positive remaining volume");
                    const deform::V3 dispM=wantRecoil ? rc.stats.XM : deform::V3{};
                    lastDrop.id=droplets::encodeLastDropId(id);
                    lastDrop.sphere=id;
                    lastDrop.tick=droplets::kLastDropTick;
                    lastDrop.site=droplets::kLastDropSite;
                    lastDrop.birthS=closeMs*1e-3;
                    lastDrop.volM3=lastVol;
                    lastDrop.massKg=deform::kLiquidDensity*lastVol;
                    lastDrop.soap=lastSoap;
                    lastDrop.radiusM=std::cbrt((3.0*lastVol)/(4.0*deform::kPi));
                    lastDrop.x0M=weightedPos/totalRemVol+dispM;
                    if (wantRecoil) {
                        if (!(rc.stats.attachedMassKg>0.0) || !std::isfinite(rc.stats.attachedMassKg))
                            throw std::runtime_error("Last drop recoil attached mass must be positive and finite");
                        lastDrop.v0Ms=rc.stats.attachedMomKgMs/rc.stats.attachedMassKg;
                    } else {
                        lastDrop.v0Ms=deform::V3{};
                    }
                    lastDrop.xM=lastDrop.x0M;
                    lastDrop.vMs=lastDrop.v0Ms;
                    const double lastVolFromRadius=(4.0/3.0)*deform::kPi
                        *lastDrop.radiusM*lastDrop.radiusM*lastDrop.radiusM;
                    lastLiquidErr=rr.stats.initVolM3>0.0
                        ? ((shedVol+lastVolFromRadius)-rr.stats.initVolM3)/rr.stats.initVolM3
                        : 0.0;
                    if (!std::isfinite(lastLiquidErr) || std::abs(lastLiquidErr)>1.e-6)
                        throw std::runtime_error("Last drop liquid conservation error exceeds 1e-6");
                }
                droplets::DragStats dragStats;
                droplets::LastDropLanding lastLanding;
                const double queryTimeS=isGone ? (schedElapsedMs*1e-3) : (replayCfg.elapsedMs*1e-3);
                const double dropGravity=wantRecoil
                    ? doubleSetting("CS184_FILM_GRAVITY",9.81,-20.,20.)
                    : (wantDroplets ? dropletsCfg.gravity : double(c.gravity));
                std::vector<droplets::RoomTri> roomTrisPhys;
                if (isGone && !roomPrimitivesW.empty()) {
                    const double physFactor=double(c.radius)/double(scaleW);
                    roomTrisPhys.reserve(roomPrimitivesW.size());
                    auto toPhys=[&](const gpu::Vec& p)->deform::V3 {
                        return {
                            (double(p.x)-double(centerW.x))*physFactor,
                            (double(p.y)-double(centerW.y))*physFactor,
                            (double(p.z)-double(centerW.z))*physFactor
                        };
                    };
                    for (const auto& rp:roomPrimitivesW) {
                        roomTrisPhys.push_back({toPhys(rp.a),toPhys(rp.b),toPhys(rp.c)});
                    }
                }
                if (wantDropDrag) {
                    gpu::ScopedTimer dragTimer("film.drag");
                    dragStats=droplets::applyDrag(dr.particles,queryTimeS,dropGravity,dropDragCfg);
                    if (isGone) {
                        lastLanding=droplets::advanceLastDrop(lastDrop,queryTimeS,dropGravity,dropDragCfg,roomTrisPhys);
                    }
                    dragTimer.stop();
                } else if (isGone) {
                    if (wantDroplets) {
                        droplets::advanceAllBallistic(dr.particles,queryTimeS,dropGravity);
                    }
                    lastLanding=droplets::advanceLastDrop(lastDrop,queryTimeS,dropGravity,dropDragCfg,roomTrisPhys);
                }
                const double sceneFactor=double(scaleW)/double(c.radius);
                const deform::V3 dispM=wantRecoil ? rc.stats.XM : deform::V3{};
                auto mapSubstrate=[&](const deform::V3& p)->gpu::Vec {
                    if (wantRecoil) {
                        return {
                            centerW.x+float((p.x*double(c.radius)+dispM.x)*sceneFactor),
                            centerW.y+float((p.y*double(c.radius)+dispM.y)*sceneFactor),
                            centerW.z+float((p.z*double(c.radius)+dispM.z)*sceneFactor)
                        };
                    }
                    return {
                        centerW.x+float(p.x)*scaleW,
                        centerW.y+float(p.y)*scaleW,
                        centerW.z+float(p.z)*scaleW
                    };
                };
                {
                    gpu::ScopedTimer sceneTimer("film.scene");
                    const size_t emitFilm=isGone ? 0 : rr.film.tris.size();
                    const size_t emitRim=isGone ? 0 : rr.rim.tris.size();
                    const size_t emitDrops=dr.particles.size()+(isGone ? 1 : 0);
                    deformTriangles.reserve(deformTriangles.size()+emitFilm+emitRim+emitDrops);
                    if (!isGone) {
                        for (const auto& t:rr.film.tris) {
                            gpu::Primitive tri{};
                            tri.sphere=0;
                            tri.material=matId;
                            tri.a=mapSubstrate(rr.film.verts[t.v[0]]);
                            tri.b=mapSubstrate(rr.film.verts[t.v[1]]);
                            tri.c=mapSubstrate(rr.film.verts[t.v[2]]);
                            const auto& n0=rr.filmNormals[t.v[0]];
                            const auto& n1=rr.filmNormals[t.v[1]];
                            const auto& n2=rr.filmNormals[t.v[2]];
                            tri.na={float(n0.x),float(n0.y),float(n0.z)};
                            tri.nb={float(n1.x),float(n1.y),float(n1.z)};
                            tri.nc={float(n2.x),float(n2.y),float(n2.z)};
                            tri.scale={1.f,1.f,1.f};
                            tri.filmHa=float(rr.filmOptH[t.v[0]]);
                            tri.filmHb=float(rr.filmOptH[t.v[1]]);
                            tri.filmHc=float(rr.filmOptH[t.v[2]]);
                            deformTriangles.push_back(tri);
                        }
                    }
                    if (emitRim>0 || emitDrops>0) {
                        gpu::Material rimMat{};
                        rimMat.type=gpu::Glass;
                        rimMat.reflectance={1.f,1.f,1.f};
                        rimMat.transmittance={1.f,1.f,1.f};
                        rimMat.ior=float(rupture::kRimWaterIor);
                        rimMat.filmCells=nullptr;
                        int rimMatId=int(scene.materials.size());
                        scene.materials.push_back(rimMat);
                        if (!isGone) {
                            for (const auto& rt:rr.rim.tris) {
                                gpu::Primitive tri{};
                                tri.sphere=0;
                                tri.material=rimMatId;
                                tri.a=mapSubstrate(rr.rim.verts[rt[0]]);
                                tri.b=mapSubstrate(rr.rim.verts[rt[1]]);
                                tri.c=mapSubstrate(rr.rim.verts[rt[2]]);
                                const auto& n0=rr.rim.normals[rt[0]];
                                const auto& n1=rr.rim.normals[rt[1]];
                                const auto& n2=rr.rim.normals[rt[2]];
                                tri.na={float(n0.x),float(n0.y),float(n0.z)};
                                tri.nb={float(n1.x),float(n1.y),float(n1.z)};
                                tri.nc={float(n2.x),float(n2.y),float(n2.z)};
                                tri.scale={1.f,1.f,1.f};
                                tri.filmHa=tri.filmHb=tri.filmHc=0.f;
                                deformTriangles.push_back(tri);
                            }
                        }
                        auto pushDropSphere=[&](const droplets::Particle& drop) {
                            gpu::Primitive sp{};
                            sp.sphere=gpu::DropletSphere;
                            sp.material=rimMatId;
                            sp.a={
                                centerW.x+float(drop.xM.x*sceneFactor),
                                centerW.y+float(drop.xM.y*sceneFactor),
                                centerW.z+float(drop.xM.z*sceneFactor)
                            };
                            sp.scale={1.f,1.f,1.f};
                            sp.radius=float(drop.radiusM*sceneFactor);
                            sp.filmHa=sp.filmHb=sp.filmHc=0.f;
                            deformTriangles.push_back(sp);
                        };
                        for (const auto& drop:dr.particles) pushDropSphere(drop);
                        if (isGone) pushDropSphere(lastDrop);
                    }
                }
                const auto& rs=rr.stats;
                std::printf("[Rupture] sphere=%d radius_mm=%.4f rupture_ms=%.4f seed_idx=%d seed_x=%.6f seed_y=%.6f seed_z=%.6f boundary_verts=%d boundary_segs=%d boundary_loops=%d film_faces=%d rim_faces=%d removed_area_m2=%.10g perimeter_m=%.10g geodesic_m=%.10g rim_radius_m=%.10g rim_radius_mm=%.6f init_vol_m3=%.10g retained_vol_m3=%.10g rim_vol_m3=%.10g rim_tube_vol_m3=%.10g rim_mass_kg=%.10g init_soap=%.10g retained_soap=%.10g rim_soap=%.10g liquid_err=%.10g soap_err=%.10g tube_vol_err=%.10g speed_mean_ms=%.6f spatial_res_m=%.10g ms=%.3f\n",
                    id,c.radius*1000,ruptureCfg.elapsedMs,rs.seedIdx,rs.seedPos.x,rs.seedPos.y,rs.seedPos.z,
                    rs.boundaryVerts,rs.boundarySegs,rs.boundaryLoops,rs.filmFaces,rs.rimFaces,
                    rs.removedAreaM2,rs.perimeterM,rs.geodesicM,rs.rimRadiusM,rs.rimRadiusM*1000.0,
                    rs.initVolM3,rs.retainedVolM3,rs.rimVolM3,rs.rimTubeVolM3,rs.rimMassKg,
                    rs.initSoap,rs.retainedSoap,rs.rimSoap,
                    rs.liquidErr,rs.soapErr,rs.tubeVolErr,rs.speedMeanMs,rs.spatialResM,rs.ms);
                if (wantDroplets) {
                    for (const auto& ev:dr.events) {
                        std::printf("[DropEvent] sphere=%d tick=%d time_ms=%.4f perimeter_m=%.17g pre_vol_m3=%.17g rim_radius_m=%.17g growth=%.12g count=%d shed_vol_m3=%.17g shed_soap=%.17g\n",
                            id,ev.tick,ev.timeMs,ev.perimeterM,ev.preShedVolM3,ev.rimRadiusM,
                            ev.growth,ev.countN,ev.shedVolM3,ev.shedSoap);
                    }
                    const auto& ds=dr.stats;
                    std::printf("[Droplets] sphere=%d time_ms=%.4f ticks=%d events=%d particles=%d last_birth_ms=%.4f fraction=%.6g seed=%llu shed_vol_m3=%.10g shed_vol_radii_m3=%.10g shed_mass_kg=%.10g shed_soap=%.10g liquid_err=%.10g soap_err=%.10g replay_ms=%.3f\n",
                        id,ds.timeMs,ds.ticksEvaluated,ds.eventCount,ds.particleCount,ds.lastBirthMs,
                        dropletsCfg.fraction,static_cast<unsigned long long>(dropletsCfg.seed),
                        ds.shedVolM3,ds.shedVolFromRadiiM3,ds.shedMassKg,ds.shedSoap,
                        ds.liquidErr,ds.soapErr,ds.replayMs);
                    if (wantDropDrag) {
                        std::printf("[DropDrag] sphere=%d active=%d scale=%.17g particles=%d max_re=%.17g mean_shortfall_m=%.17g max_shortfall_m=%.17g mean_speed_ratio=%.17g impulse=%.17g,%.17g,%.17g\n",
                            id,dragStats.active?1:0,dragStats.scale,dragStats.particles,
                            dragStats.maxRe,dragStats.meanShortfallM,dragStats.maxShortfallM,
                            dragStats.meanSpeedRatio,
                            dragStats.impulseKgMs.x,dragStats.impulseKgMs.y,dragStats.impulseKgMs.z);
                    }
                    if (dropletsCfg.logDrops) {
                        const char* dropFmt=wantRecoil
                            ? "[Drop] sphere=%d id=%llu tick=%d site=%d birth_s=%.17g radius_m=%.17g vol_m3=%.17g soap=%.17g x0=%.17g,%.17g,%.17g v0=%.17g,%.17g,%.17g x=%.17g,%.17g,%.17g v=%.17g,%.17g,%.17g\n"
                            : "[Drop] sphere=%d id=%llu tick=%d site=%d birth_s=%.10g radius_m=%.10g vol_m3=%.10g soap=%.10g x0=%.12g,%.12g,%.12g v0=%.12g,%.12g,%.12g x=%.12g,%.12g,%.12g v=%.12g,%.12g,%.12g\n";
                        for (const auto& drop:dr.particles) {
                            std::printf(dropFmt,
                                drop.sphere,static_cast<unsigned long long>(drop.id),drop.tick,drop.site,
                                drop.birthS,drop.radiusM,drop.volM3,drop.soap,
                                drop.x0M.x,drop.x0M.y,drop.x0M.z,
                                drop.v0Ms.x,drop.v0Ms.y,drop.v0Ms.z,
                                drop.xM.x,drop.xM.y,drop.xM.z,
                                drop.vMs.x,drop.vMs.y,drop.vMs.z);
                        }
                    }
                    if (std::abs(ds.liquidErr)>1.e-6 || std::abs(ds.soapErr)>1.e-6)
                        throw std::runtime_error("Droplets liquid or surfactant conservation error exceeds tolerance");
                }
                if (wantRecoil) {
                    for (const auto& ev:rc.events) {
                        std::printf("[RecoilEvent] sphere=%d tick=%d birth_s=%.17g count=%d old_mass_kg=%.17g new_mass_kg=%.17g Xb=%.17g,%.17g,%.17g Ub=%.17g,%.17g,%.17g jump_x_m=%.17g jump_u_ms=%.17g\n",
                            id,ev.tick,ev.birthS,ev.countN,ev.oldMassKg,ev.newMassKg,
                            ev.XbM.x,ev.XbM.y,ev.XbM.z,ev.UbMs.x,ev.UbMs.y,ev.UbMs.z,
                            ev.jumpXM,ev.jumpUMs);
                    }
                    const auto& cs=rc.stats;
                    std::printf("[Recoil] sphere=%d time_s=%.17g total_mass_kg=%.17g attached_mass_kg=%.17g detached_mass_kg=%.17g film_mass_kg=%.17g rim_mass_kg=%.17g v_char_ms=%.17g X=%.17g,%.17g,%.17g U=%.17g,%.17g,%.17g Q0=%.17g,%.17g,%.17g Q=%.17g,%.17g,%.17g Qdot=%.17g,%.17g,%.17g attached_mom=%.17g,%.17g,%.17g detached_mom=%.17g,%.17g,%.17g target_mom=%.17g,%.17g,%.17g total_mom=%.17g,%.17g,%.17g target_F=%.17g,%.17g,%.17g total_F=%.17g,%.17g,%.17g mom_err_abs=%.17g mom_err_norm=%.17g F_err_abs=%.17g F_err_norm=%.17g qdot_dt_s=%.17g qdot_stencil=%s\n",
                        id,cs.timeS,cs.totalMassKg,cs.attachedMassKg,cs.detachedMassKg,
                        cs.filmMassKg,cs.rimMassKg,cs.vCharMs,
                        cs.XM.x,cs.XM.y,cs.XM.z,cs.UMs.x,cs.UMs.y,cs.UMs.z,
                        cs.Q0KgM.x,cs.Q0KgM.y,cs.Q0KgM.z,
                        cs.QKgM.x,cs.QKgM.y,cs.QKgM.z,
                        cs.QdotKgMs.x,cs.QdotKgMs.y,cs.QdotKgMs.z,
                        cs.attachedMomKgMs.x,cs.attachedMomKgMs.y,cs.attachedMomKgMs.z,
                        cs.detachedMomKgMs.x,cs.detachedMomKgMs.y,cs.detachedMomKgMs.z,
                        cs.targetMomKgMs.x,cs.targetMomKgMs.y,cs.targetMomKgMs.z,
                        cs.totalMomKgMs.x,cs.totalMomKgMs.y,cs.totalMomKgMs.z,
                        cs.targetFKgM.x,cs.targetFKgM.y,cs.targetFKgM.z,
                        cs.totalFKgM.x,cs.totalFKgM.y,cs.totalFKgM.z,
                        cs.momErrAbs,cs.momErrNorm,cs.fErrAbs,cs.fErrNorm,
                        cs.qdotDtS,cs.qdotStencil.c_str());
                    if (wantAir) {
                        const auto& as=airRes.stats;
                        std::printf("[Air] sphere=%d active=%d density_kgm3=%.17g ca=%.17g cd=%.17g step_us=%.17g steps=%d area_m2=%.17g A_xx=%.17g A_xy=%.17g A_xz=%.17g A_yy=%.17g A_yz=%.17g A_zz=%.17g AU=%.17g,%.17g,%.17g drag=%.17g,%.17g,%.17g drag_work_j=%.17g J=%.17g,%.17g,%.17g B=%.17g,%.17g,%.17g mom_err_norm=%.17g opening=%d alpha_rad=%.17g k_ax=%.17g k_tr=%.17g\n",
                            id,as.active?1:0,as.densityKgM3,as.cA,as.cD,as.stepUs,as.steps,
                            as.areaM2,as.A.xx,as.A.xy,as.A.xz,as.A.yy,as.A.yz,as.A.zz,
                            as.AUKgMs.x,as.AUKgMs.y,as.AUKgMs.z,
                            as.dragN.x,as.dragN.y,as.dragN.z,
                            as.dragWorkJ,
                            as.JKgMs.x,as.JKgMs.y,as.JKgMs.z,
                            as.BKgM.x,as.BKgM.y,as.BKgM.z,
                            as.momErrNorm,
                            as.opening?1:0,as.alphaRad,as.kAx,as.kTr);
                    }
                    if (wantVent) {
                        const auto& vs=ventRes.stats;
                        std::printf("[Vent] sphere=%d active=%d scale=%.17g cd=%.17g step_us=%.17g steps=%d R_m=%.17g V_m3=%.17g q0_pa=%.17g q_pa=%.17g S=%.17g,%.17g,%.17g aperture=%.17g,%.17g,%.17g area_m2=%.17g force_n=%.17g,%.17g,%.17g flow_kgs=%.17g excess_mass_kg=%.17g total_gas_mass_kg=%.17g discharged_mass_kg=%.17g depleted=%d depletion_s=%.17g sound_crossing_s=%.17g H=%.17g,%.17g,%.17g C=%.17g,%.17g,%.17g mom_err_norm=%.17g mass_err_norm=%.17g\n",
                            id,vs.active?1:0,vs.scale,vs.cD,vs.stepUs,vs.steps,
                            vs.radiusM,vs.volumeM3,vs.q0Pa,vs.qPa,
                            vs.S.x,vs.S.y,vs.S.z,
                            vs.aperture.x,vs.aperture.y,vs.aperture.z,
                            vs.areaM2,
                            vs.forceN.x,vs.forceN.y,vs.forceN.z,
                            vs.flowKgS,vs.excessMassKg,vs.totalGasMassKg,vs.dischargedMassKg,
                            vs.depleted?1:0,vs.depletionS,vs.soundCrossingS,
                            vs.H.x,vs.H.y,vs.H.z,
                            vs.C.x,vs.C.y,vs.C.z,
                            vs.momErrNorm,vs.massErrNorm);
                    }
                }
                if (isGone) {
                    if (lastLanding.landed) {
                        std::printf("[LastDrop] sphere=%d birth_ms=%.6f radius_m=%.9g vol_m3=%.17g mass_kg=%.17g x=%.9g,%.9g,%.9g v=%.9g,%.9g,%.9g liquid_err=%.9g landed=1 land_ms=%.6f\n",
                            id,closeMs,lastDrop.radiusM,lastDrop.volM3,lastDrop.massKg,
                            lastDrop.xM.x,lastDrop.xM.y,lastDrop.xM.z,
                            lastDrop.vMs.x,lastDrop.vMs.y,lastDrop.vMs.z,
                            lastLiquidErr,lastLanding.landMs);
                    } else {
                        std::printf("[LastDrop] sphere=%d birth_ms=%.6f radius_m=%.9g vol_m3=%.17g mass_kg=%.17g x=%.9g,%.9g,%.9g v=%.9g,%.9g,%.9g liquid_err=%.9g landed=0 land_ms=-1\n",
                            id,closeMs,lastDrop.radiusM,lastDrop.volM3,lastDrop.massKg,
                            lastDrop.xM.x,lastDrop.xM.y,lastDrop.xM.z,
                            lastDrop.vMs.x,lastDrop.vMs.y,lastDrop.vMs.z,
                            lastLiquidErr);
                    }
                }
                if (ruptureCfg.elapsedMs>0.0 && rs.boundaryLoops!=1)
                    throw std::runtime_error("Rupture did not produce a single closed boundary loop");
                if (std::abs(rs.liquidErr)>1.e-6 || std::abs(rs.soapErr)>1.e-6)
                    throw std::runtime_error("Rupture liquid or surfactant conservation error exceeds tolerance");
                if (ruptureCfg.elapsedMs>0.0 && std::abs(rs.tubeVolErr)>1.e-6)
                    throw std::runtime_error("Rupture rim tube volume error exceeds tolerance");
            } else {
                gpu::ScopedTimer sceneTimer("film.scene");
                auto vnorms=deform::vertexNormals(dm);
                auto vh=deform::vertexThickness(dm);
                deformTriangles.reserve(deformTriangles.size()+dm.tris.size());
                for (const auto& t:dm.tris) {
                    gpu::Primitive tri{};
                    tri.sphere=0;
                    tri.material=matId;
                    const auto& p0=dm.verts[t.v[0]];
                    const auto& p1=dm.verts[t.v[1]];
                    const auto& p2=dm.verts[t.v[2]];
                    tri.a={centerW.x+float(p0.x)*scaleW,centerW.y+float(p0.y)*scaleW,centerW.z+float(p0.z)*scaleW};
                    tri.b={centerW.x+float(p1.x)*scaleW,centerW.y+float(p1.y)*scaleW,centerW.z+float(p1.z)*scaleW};
                    tri.c={centerW.x+float(p2.x)*scaleW,centerW.y+float(p2.y)*scaleW,centerW.z+float(p2.z)*scaleW};
                    const auto& n0=vnorms[t.v[0]];
                    const auto& n1=vnorms[t.v[1]];
                    const auto& n2=vnorms[t.v[2]];
                    tri.na={float(n0.x),float(n0.y),float(n0.z)};
                    tri.nb={float(n1.x),float(n1.y),float(n1.z)};
                    tri.nc={float(n2.x),float(n2.y),float(n2.z)};
                    tri.scale={1.f,1.f,1.f};
                    tri.filmHa=float(vh[t.v[0]]);
                    tri.filmHb=float(vh[t.v[1]]);
                    tri.filmHc=float(vh[t.v[2]]);
                    deformTriangles.push_back(tri);
                }
            }
            replacedPrimitive[pi]=true;
        }
        ++id;
    }
    if (meshDeform) {
        gpu::ScopedTimer sceneTimer("film.scene");
        std::vector<gpu::Primitive> nextPrimitives;
        nextPrimitives.reserve(scene.primitives.size()+deformTriangles.size());
        for (size_t pi=0; pi<scene.primitives.size(); ++pi) {
            if (!replacedPrimitive[pi]) nextPrimitives.push_back(scene.primitives[pi]);
        }
        nextPrimitives.insert(nextPrimitives.end(),deformTriangles.begin(),deformTriangles.end());
        if (nextPrimitives.empty())
            throw std::runtime_error("Rupture/deformation produced an empty scene primitive list");
        scene.primitives.swap(nextPrimitives);
        sceneTimer.stop();
        if (wantDroplets) {
            std::printf("[DropletsScene] primitives=%zu\n", scene.primitives.size());
        }
    }
}
} // namespace film
