#pragma once
namespace film { struct Cell; }
namespace gpu {
struct Vec { float x,y,z; };
enum { DropletSphere = 2, LensCap = 3 }; // Ordinary spheres use 1, triangles use 0.
enum { Diffuse, Mirror, Glass, Refraction, Emission, ThinFilm, Microfacet, Optic, Haze };
struct Material {
 int type;
 Vec reflectance, transmittance, emission;
 float ior, thickness, swing, alpha;
 int opaque, freestanding, opticsOffset;
 int reflectanceOffset, transmittanceOffset, emissionOffset, iorOffset;
 const film::Cell* filmCells;
 float spillX, spillZ, spillRadius, spillSwirl;
 int layers;
 float layerNm[8];
};
struct Primitive { int sphere, material; Vec a,b,c,na,nb,nc,scale; float radius; float filmHa,filmHb,filmHc; };
struct WideNode { Vec lo0, hi0, lo1, hi1; int c0, c1, n0, n1; };
struct Triangle { Vec a, e, f; int kind; };
enum { Point, Directional, Area, Hemisphere, Environment };
struct Light { int type; Vec radiance, position, direction, dimX, dimY; float area; int radianceOffset; };
struct Camera { Vec origin, forward, right, up; float tanX,tanY,lensRadius,focalDistance,nearClip,farClip; };
struct Params {
 Camera camera;
 int width,height,spp,depth,areaSamples,accumulate,hemisphere,batch,envWidth,envHeight,numLights;
 float tolerance;
 unsigned seed;
 int filmResolution;
 float constantThickness;
 const WideNode* wideNodes;
 const Triangle* triangles;
 const Primitive* primitives;
 const Material* materials;
 const Light* lights;
 const Vec* env;
 const float* spectra;
 Vec sunDirection;
 float sunChord2, sunSolidAngle;
 int sunOffset;
 float* bands;
 Vec* pixels;
 unsigned* counts;
 float roughSplit;
 const Vec* picture;
 int pictureWidth, pictureHeight;
 float pictureTanX, pictureTanY;
 float opticsSplit;
 int mistOffset;
 float mistLow, mistHigh;
 int polarizer;
 float polarizerCos, polarizerSin;
 int skyMode;
 float skyDegree;
 Vec sheetAxis;
};
struct PixelState {
 Vec sum;
 float mean, m2, cycle;
 unsigned seed, spectralSeed;
 int startBand, samples, finished;
};
}
