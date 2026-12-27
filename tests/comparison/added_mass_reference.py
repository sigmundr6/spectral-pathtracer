"""Exact axial added mass of a rigid spherical shell with a circular opening.

Potential flow, solved with vortex-ring panels. Checked against a disk (8/3 a^3)
and a closed shell carrying its own air (1.5 V). Needs only NumPy.
Run: python tests/comparison/added_mass_reference.py
"""
import numpy as np, math
def ellipKE(m):
    a=np.ones_like(m);b=np.sqrt(1-m);c=np.sqrt(m);s=c*c/2;p=1.
    for _ in range(40):
        a,b,c=(a+b)/2,np.sqrt(a*b),(a-b)/2; s=s+p*c*c; p*=2
        if np.max(np.abs(c))<1e-16: break
    K=np.pi/(2*a); return K,K*(1-s)
def added(r,z,ds):
    # vortex-ring panels: psi = r^2/2 on the shell (unit U, unit density)
    R,Rp=np.meshgrid(r,r,indexing="ij");Z,Zp=np.meshgrid(z,z,indexing="ij")
    d=(R+Rp)**2+(Z-Zp)**2;m=4*R*Rp/d;np.fill_diagonal(m,.5)
    K,E=ellipKE(np.minimum(m,1-1e-15));k=np.sqrt(m)
    G=np.sqrt(R*Rp)/(2*np.pi)*((2/k-k)*K-2/k*E)
    a=ds/2;np.fill_diagonal(G,r/(2*np.pi)*(np.log(8*r/a)-1))
    g=np.linalg.solve(G,r*r/2)          # circulation per panel
    return math.pi*np.sum(g*r*r)
def quad(n): # cosine clustering at free edge
    e=np.linspace(0,np.pi/2,n+1);x=np.sin(e);return x
def disk(n):
    x=quad(n);r=(x[1:]+x[:-1])/2;return added(r,0*r,np.diff(x))
def cap(alpha,n): # hole half-angle alpha at north; film from theta=pi (axis) to alpha
    L=np.pi-alpha;th=np.pi-L*quad(n);t=(th[1:]+th[:-1])/2
    return added(np.sin(t),np.cos(t),-np.diff(th))
def k_ax_closed(alpha):
    beta=max(0.,min(math.pi,math.pi-alpha))
    if beta<=0.: return 0.
    if beta>=math.pi: return 1.5
    if beta<.05: return 2.*beta**3/math.pi
    return max(0.,min(1.5,(1.5*beta+.75*math.sin(beta)-.75*math.sin(2.*beta)-.25*math.sin(3.*beta))/math.pi))
GL_X,GL_W=np.polynomial.legendre.leggauss(64)
def galerkin_k(alpha,m,n_basis=14,l1=1500,l2=3000):
    if alpha<=0.: return 1.5
    if alpha>=math.pi: return 0.
    c=math.cos(alpha); L=math.pi-alpha
    n_panels=max(8,int(math.ceil(64*L/math.pi)))
    edges=np.linspace(0.,math.pi,n_panels+1)
    half=.5*(edges[1:]-edges[:-1])[:,None]; mid=.5*(edges[1:]+edges[:-1])[:,None]
    th=(mid+half*GL_X[None,:]).ravel(); w_th=(half*GL_W[None,:]).ravel()
    s=np.cos(th); x=.5*(c-1.)+.5*(c+1.)*s; w=w_th*.5*(c+1.)*np.sin(th)
    sth2=np.sin(.5*th); cth2=np.cos(.5*th); sc1=math.sqrt(c+1.)
    sqrt_cx=sc1*sth2
    sqrt_1mx2=np.sqrt(np.maximum(0.,(1.-c)+(c+1.)*sth2*sth2))*sc1*cth2
    Pk=np.empty((n_basis,x.size)); Pk[0]=1.
    if n_basis>1: Pk[1]=s
    for k in range(1,n_basis-1):
        Pk[k+1]=((2*k+1)*s*Pk[k]-k*Pk[k-1])/(k+1)
    env=sqrt_cx*(sqrt_1mx2 if m==1 else 1.)
    wpsi=(Pk*(env*w)[None,:]).T
    G=(x if m==0 else sqrt_1mx2)@wpsi
    M=np.zeros((n_basis,n_basis)); chunk=64
    P_buf=np.empty((chunk,x.size)); w_buf=np.empty(chunk); nb=0
    def flush():
        nonlocal nb
        if nb:
            V=P_buf[:nb]@wpsi
            M.__iadd__((V.T*w_buf[:nb])@V)
            nb=0
    if m==0:
        p0=np.full_like(x,math.sqrt(.5)); p1=math.sqrt(1.5)*x
    else:
        p0=math.sqrt(.75)*sqrt_1mx2; p1=math.sqrt(5.)*x*p0
    ang=2.*math.pi if m==0 else math.pi; vol=4./3.*math.pi; k1=None
    p_prev,p_cur=p0,p1
    for l in range(m,l2+1):
        if l==m: pl=p0
        elif l==m+1: pl=p1
        else:
            lm=l-1
            c1=math.sqrt((2.*lm+3.)*(2.*lm+1.)/((lm+1.-m)*(lm+1.+m)))
            c2=math.sqrt(((2.*lm+3.)/(2.*lm-1.))*((lm-m)*(lm+m))/((lm+1.-m)*(lm+1.+m)))
            pl=c1*x*p_cur-c2*p_prev; p_prev,p_cur=p_cur,pl
        P_buf[nb]=pl; w_buf[nb]=l*(l+1.)/(2.*l+1.); nb+=1
        if nb==chunk or l==l1 or l==l2: flush()
        if l==l1: k1=ang*float(G@np.linalg.solve(M,G))/vol
    k2=ang*float(G@np.linalg.solve(M,G))/vol
    return 2.*k2-k1
if __name__=="__main__":
    print("disk/(8/3):",[round(disk(n)/(8/3),4) for n in(200,400,800)])
    V=4/3*math.pi
    print("closed sphere (tiny hole), expected 1.5:",[round(cap(.002,n)/V,4) for n in(200,400,800)])
    print(" alpha  a/R   exact/V  closed/V  model(0.5)/V  equivalent Ca")
    for deg in(1,5,10,20,30,45,60,72,90,110,130,150):
        al=math.radians(deg);A=cap(al,600);I=2*math.pi*(1+math.cos(al)**3)/3
        print(f"{deg:5d} {math.sin(al):.3f}  {A/V:.4f}   {k_ax_closed(al):.4f}    {.5*I/V:.4f}     {A/I:.3f}")
    print("\n alpha  k_ax_closed  k_ax_galerkin  k_tr_galerkin")
    for deg in range(0,181,10):
        al=math.radians(deg)
        print(f"{deg:5d}  {k_ax_closed(al):11.6f}  {galerkin_k(al,0):13.6f}  {galerkin_k(al,1):13.6f}")
