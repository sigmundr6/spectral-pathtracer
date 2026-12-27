#pragma once
#ifdef __CUDACC_RTC__
#define FILM_FN __device__ inline
#else
#include "data.h"
#include <cmath>
#define FILM_FN inline
#endif

namespace film {
// Face order +X,-X,+Y,-Y,+Z,-Z. Each face has coordinates on the
// next two Cartesian axes in cyclic order, increasing on both signs.
FILM_FN void center(int n,int index,float& x,float& y,float& z) {
    int face=index/(n*n);
    float u=float(2*(index%n)+1-n)/n, v=float(2*(index/n%n)+1-n)/n;
    float w=1.f/sqrtf(1.f+u*u+v*v);
    u*=w; v*=w;
    if(face&1) w=-w;
    switch(face/2) {
        case 0: x=w; y=u; z=v; break;
        case 1: x=v; y=w; z=u; break;
        default: x=u; y=v; z=w;
    }
}

// One-cell halo, crossing exactly one edge. The old fixed axis becomes
// the first or last row/column of the adjacent face.
FILM_FN int cellIndex(int n,int f,int i,int j) {
    int side=(f&1)?0:n-1;
    if(i<0 || i>=n)
        return ((2*((f/2+1)%3)+(i<0))*n+side)*n+j;
    if(j<0 || j>=n)
        return ((2*((f/2+2)%3)+(j<0))*n+i)*n+side;
    return (f*n+j)*n+i;
}
FILM_FN float tap(const Cell* cells,int n,int f,int i,int j) {
    if((i<0 || i>=n) && (j<0 || j>=n)) {
        // Three faces share this vertex. A symmetric ghost sample gives
        // the same interpolant at the corner from every incident face.
        int a=i<0?0:n-1, b=j<0?0:n-1;
        return float((cells[cellIndex(n,f,a,b)].h+cells[cellIndex(n,f,i,b)].h+
                cells[cellIndex(n,f,a,j)].h)/3.);
    }
    return float(cells[cellIndex(n,f,i,j)].h);
}
FILM_FN float thickness(const Cell* cells,int n,float x,float y,float z) {
    float ax=fabsf(x), ay=fabsf(y), az=fabsf(z), u,v,w;
    int f;
    if(ax>=ay && ax>=az) {f=x<0; u=y; v=z; w=ax;}
    else if(ay>=az) {f=2+(y<0); u=z; v=x; w=ay;}
    else {f=4+(z<0); u=x; v=y; w=az;}
    if(w==0.f) return float(cells[0].h);
    u=(u/w+1.f)*(.5f*n)-.5f;
    v=(v/w+1.f)*(.5f*n)-.5f;
    int i=int(floorf(u)), j=int(floorf(v));
    u-=i; v-=j;
    float a=tap(cells,n,f,i,j)*(1-u)+tap(cells,n,f,i+1,j)*u;
    float b=tap(cells,n,f,i,j+1)*(1-u)+tap(cells,n,f,i+1,j+1)*u;
    return a*(1-v)+b*v;
}
} // namespace film
#undef FILM_FN
