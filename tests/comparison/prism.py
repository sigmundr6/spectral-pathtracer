"""Generate a synthetic dispersive wedge and slit from the project's mesh template."""
from pathlib import Path
import math
import re
import xml.etree.ElementTree as ET

base = Path(__file__).resolve().parent
text = (base.parents[1]/'dae/sky/CBspheres_glass.dae').read_text()
root = ET.fromstring(re.sub(r' xmlns="[^"]+"', '', text))
root.find("asset/up_axis").text = "Y_UP"
scene = root.find('library_visual_scenes/visual_scene')
geo = root.find('library_geometries')
template = geo.find("geometry[@id='light-mesh']")
node = scene.find("node[@id='light']")
for el in list(scene):
    if el.get('id') != 'Camera':
        scene.remove(el)
geo.clear()

def index(nm):
    # Illustrative Cauchy model with wavelength expressed in micrometers.
    return 1.58 + .021/(nm/1000)**2

glass = root.find(".//effect[@id='glass-effect']")
glass.find('.//glass/ior').text = str(index(555))
light = root.find(".//effect[@id='light-effect']")
light.find('.//radiance').text = '2 2 2'
material = root.find(".//instance_effect[@url='#glass-effect']")
glass_id = next(m.get('id') for m in root.findall('.//material') if material in m)
def face(name, points, normal, mat):
    def copy(obj):
        return ET.fromstring(ET.tostring(obj,encoding='unicode').replace('light',name))
    g,n = copy(template),copy(node)
    if mat == glass_id: points=points[::-1]
    n.find('matrix').text='1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1'
    for attr in ('symbol','target'):
        n.find('.//instance_material').set(attr,('#' if attr=='target' else '')+mat)
    g.find('.//polylist').set('material',mat)
    for label,values in [('positions',points),('normals',[normal,normal])]:
        arr=g.find(f".//source[@id='{name}-mesh-{label}']/float_array")
        arr.text=' '.join(str(v) for row in values for v in row)
    geo.append(g)
    scene.append(n)

a=math.radians(32)
s=math.tan(a)
# Triangular cross section in XZ with vertical axis. Both caps lie outside view.
x0,x1=-1,1/s
def panel(x0,x1,z0,z1,h):
    return [(x0,-h,z0),(x1,-h,z1),(x1,h,z1),(x0,h,z0)]
face('entry',panel(x0,x1,0,0,2),(0,0,1),glass_id)
face('exit',panel(x1,x0,0,-1+s*x0,2),(math.sin(a),0,-math.cos(a)),glass_id)
face('base',[(x0,-2,-1+s*x0),(x0,-2,0),(x0,2,0),(x0,2,-1+s*x0)],(-1,0,0),glass_id)
x=-4*math.tan(math.asin(index(555)*math.sin(a))-a)
face('slit',panel(x-.062,x+.062,-5,-5,.98),(0,0,1),'light-material')
root.set('xmlns','http://www.collada.org/2005/11/COLLADASchema')
ET.ElementTree(root).write(base/'prism.dae',encoding='utf-8',xml_declaration=True)
(base/'prism.cam').write_text('9 9 1 .01 100\n0 0 10 0 0 0\n1.570796 0 10 .1 100\n1 0 0 0 1 0 0 0 1\n512 512 3252.88\n10 0\n')
(base/'prism.spd').write_text(''.join(f'ior {j} '+' '.join(f'{index(i):.8f}' for i in range(385,776,10))+'\n' for j in (1,2,3)))
