"""Windows CUDA smoke test. Run with Python 3.12, NVRTC 12.8 and an RTX 5080."""
import ctypes as ct
import os, time
from pathlib import Path
import numpy as np
from PIL import Image
import nvidia.cuda_nvrtc as runtime

root = Path(__file__).resolve().parent
folder = Path(next(iter(runtime.__path__))) / "bin"
dll_dir = os.add_dll_directory(str(folder))
builtins = ct.WinDLL(str(folder / "nvrtc-builtins64_128.dll"))
nv = ct.WinDLL(str(folder / "nvrtc64_120_0.dll"))
cu = ct.WinDLL("nvcuda.dll")
ptr, size = ct.c_void_p, ct.c_size_t

def call(fn, *args):
    code = fn(*args)
    if code:
        raise RuntimeError(fn.__name__, code)

def compile_module():
    prog = ptr()
    source = (root / "bubble.cu").read_bytes()
    call(nv.nvrtcCreateProgram, ct.byref(prog), source, b"bubble.cu", 0, None, None)
    opts = (ct.c_char_p*1)(b"--gpu-architecture=compute_120")
    if nv.nvrtcCompileProgram(prog, 1, opts):
        n = size()
        nv.nvrtcGetProgramLogSize(prog, ct.byref(n))
        log = ct.create_string_buffer(n.value)
        nv.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(log.value)
    n = size()
    call(nv.nvrtcGetPTXSize, prog, ct.byref(n))
    ptx = ct.create_string_buffer(n.value)
    call(nv.nvrtcGetPTX, prog, ptx)
    call(nv.nvrtcDestroyProgram, ct.byref(prog))
    module = ptr()
    call(cu.cuModuleLoadData, ct.byref(module), ptx)
    return module

def launch(name, pixels, *args):
    fn = ptr()
    call(cu.cuModuleGetFunction, ct.byref(fn), module, name)
    params = (ptr*len(args))(*(ct.addressof(a) for a in args))
    call(cu.cuLaunchKernel, fn, (pixels+255)//256,1,1,256,1,1,0,None,params,None)
    call(cu.cuCtxSynchronize)

def weights(n):
    # Wyman, Sloan & Shirley analytic CIE 1931 fits, equal-energy white.
    l = 380+(np.arange(n)+.5)*400/n
    def g(mu,left,right):
        return np.exp(-.5*((l-mu)*np.where(l<mu,left,right))**2)
    x = .362*g(442,.0624,.0374)+1.056*g(599.8,.0264,.0323)-.065*g(501.1,.049,.0382)
    y = .821*g(568.8,.0213,.0247)+.286*g(530.9,.0613,.0322)
    z = 1.217*g(437,.0845,.0278)+.681*g(459,.0385,.0725)
    rgb = np.stack([x,y,z],1) @ np.array([[3.2406,-1.5372,-.4986],
        [-.9689,1.8758,.0415],[.0557,-.204,1.057]]).T
    return np.ascontiguousarray(rgb/rgb.sum(0), dtype=np.float32)

def validate():
    launch(b"check",256,out)
    result = np.empty(256,np.float32)
    call(cu.cuMemcpyDtoH_v2,ptr(result.ctypes.data),out,size(result.nbytes))
    i = np.arange(256)
    c, nm = (i//16+1)/16, 390+25*(i%16)
    n = 1.33
    q = np.sqrt(n*n-1+c*c)
    phase = np.exp(4j*np.pi*q*475/nm)
    def trans(r):
        return abs((1-r*r)/(1-r*r*phase))**2
    expected = 1-.5*(trans((c-q)/(c+q))+trans((n*n*c-q)/(n*n*c+q)))
    error = np.max(abs(result-expected))
    print("Max reflectance error",error)
    assert error < 1e-5

def draw(n):
    table = weights(n)
    call(cu.cuMemcpyHtoD_v2,device_table,ptr(table.ctypes.data),size(table.nbytes))
    start = time.perf_counter()
    launch(b"render",w*h,out,device_table,ct.c_int(w),ct.c_int(h),ct.c_int(n))
    print(n,"bands, synchronized launch (ms)",round(1000*(time.perf_counter()-start),2))
    frame = np.empty((h,w,3),np.float32)
    call(cu.cuMemcpyDtoH_v2,ptr(frame.ctypes.data),out,size(frame.nbytes))
    assert np.isfinite(frame).all()
    return frame

w,h = 960,720
ctx,out,device_table = ptr(),ptr(),ptr()
call(cu.cuInit,0)
call(cu.cuCtxCreate_v2,ct.byref(ctx),0,0)
try:
    module = compile_module()
    call(cu.cuMemAlloc_v2,ct.byref(out),size(w*h*12))
    call(cu.cuMemAlloc_v2,ct.byref(device_table),size(160*12))
    validate()
    draw(80)
    a = draw(80)
    b = draw(160)
    delta = np.abs(a-b)
    print("Linear RGB mean and peak difference",delta.mean(),delta.max())
    assert delta.mean()<.001
    t = np.maximum(b,0)*1.6
    t = t/(1+t)
    srgb = np.where(t<=.0031308,12.92*t,1.055*t**(1/2.4)-.055)
    Image.fromarray(np.rint(255*srgb).astype(np.uint8)).save(root/"bubble.png")
finally:
    call(cu.cuCtxDestroy_v2,ctx)
