#pragma once
namespace film {
// h in metres, g relative to the initial mean surfactant concentration.
// Keep accumulated state in double precision so small evaporation and flux
// increments survive many explicit steps. The renderer reads float samples.
struct Cell { double h,g; };
struct Velocity { double x,y,z; };
// Unit sphere geometry. Scale lengths by radius, areas by radius squared.
struct Geo {float y,area; int neighbor[4]; float length[4],distance[4];};
struct Config {
    int count;
    float radius,dt,gravity,viscosity,tension,elasticity,diffusion,evaporation;
    float shear,drag;
};
}
