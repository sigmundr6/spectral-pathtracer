"""Generate a studio bubble from the existing CS184 film scene. Run from repo root."""
from pathlib import Path
from copy import deepcopy
import xml.etree.ElementTree as ET

base = Path(__file__).resolve().parent
tree = ET.parse(base.parents[1]/"dae/sky/CBspheres_thinfilm.dae")
root = tree.getroot()
if root.tag.startswith("{"):
    ET.register_namespace("", root.tag[1:].split("}")[0])
def find(tag):
    return root.find(".//{*}"+tag)
def source(name):
    return root.find(f".//*[@id='{name}']")

scene=find("visual_scene")
panel=source("light")
sphere=source("Sphere1")
for node in list(scene):
    if node.get("id") not in ("Camera","Sphere1"):
        scene.remove(node)
identity="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"
sphere.find("{*}matrix").text=identity
find("radius").text="1"
find("thickness_nm").text="0"
find("radiance").text="3 3 3"
mesh=source("light-mesh")
# Each panel is a two-triangle emissive surface, in world coordinates.
# The camera sits at (0,0,4), facing the origin.
panels=[
    ((0,0,5),(5,0,0),(0,4,0)),
    ((-3,0,0),(0,0,2),(0,3,0)),
    ((3,0,0),(0,0,1),(0,2,0)),
    ((0,3,0),(3,0,0),(0,0,3)),
    ((0,-3,-1),(3,0,0),(0,0,1)),
]
for i,(center,u,v) in enumerate(panels):
    name=f"softbox{i}"
    shape=deepcopy(mesh)
    obj=deepcopy(panel)
    obj.find("{*}matrix").text=identity
    obj.set("name",name)
    obj.set("id",name)
    for el in [*shape.iter(),*obj.iter()]:
        for k,val in el.attrib.items():
            el.set(k,val.replace("light-mesh",name+"-mesh"))
    vertices=[]
    for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]:
        x,y,z=[p+a*q+b*r for p,q,r in zip(center,u,v)]
        vertices.extend([-x,z,y])
    shape.find(".//{*}float_array").text=" ".join(map(str,vertices))
    normal=[u[j-2]*v[j-1]-u[j-1]*v[j-2] for j in range(3)]
    x,y,z=[n/max(map(abs,normal)) for n in normal]
    shape.findall(".//{*}float_array")[1].text=" ".join(map(str,[-x,z,y]*2))
    find("library_geometries").append(shape)
    scene.append(obj)
tree.write(base/"bubble.dae",encoding="utf-8",xml_declaration=True)
(base/"bubble.cam").write_text("""34 34 1 0.01 100
0 0 4 0 0 0
1.5707963 0 4 0.01 100
1 0 0 0 1 0 0 0 1
512 512 837.3
4 0
""")
