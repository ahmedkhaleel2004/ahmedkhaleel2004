# ASCII black hole. Light paths are integrated around a Schwarzschild hole, one per sample; then only the disc moves.
# Every time frequency is a whole number, so it loops.  uv run --with numpy --with pillow python blackhole.py
import numpy as np, sys, os
from PIL import Image, ImageDraw, ImageFont
W,H,CW,CH,N,FPS,SS=160,34,10,20,96,16,4
FP="/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"; RAMP=" .,:;-~=+*oa#%@"; font=ImageFont.truetype(FP,16)
def glyph(c):
    im=Image.new("L",(CW,CH));ImageDraw.Draw(im).text((CW/2,CH/2),c,255,font=font,anchor="mm");return np.asarray(im)/255
G=np.stack([glyph(c) for c in RAMP]); BG=np.array([13,17,23.]); TAU=2*np.pi
ys,xs=np.mgrid[0:H*SS,0:W*SS]; u=((xs+.5)/SS-W/2)*CW/(H*CH); v=(ys+.5)/SS/H
sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def grad(t,st):
    t=np.clip(t,0,1);p=[s[0] for s in st];return np.stack([np.interp(t,p,[s[1][i] for s in st]) for i in range(3)],-1)
down=lambda a:a.reshape(H,SS,W,SS,*a.shape[2:]).mean((1,3))
def out(b,col,gam=.85):
    b=np.clip(b,0,1);B=down(b);w=np.maximum(b,1e-4)[...,None];C=down(col*w)/down(np.broadcast_to(w,col.shape))
    i=np.clip((B**gam*(len(RAMP)-.01)).astype(int),0,len(RAMP)-1)
    a=G[i].transpose(0,2,1,3).reshape(H*CH,W*CW)[...,None];c=np.repeat(np.repeat(C*(.42+.58*np.clip(B*1.25,0,1))[...,None],CH,0),CW,1)
    return Image.fromarray(np.clip(BG*(1-a)+c*a,0,255).astype(np.uint8))
def cells(m): return np.repeat(np.repeat(m,SS,0),SS,1)
rng=np.random.default_rng(7); star=rng.random((H,W)); sph=rng.random((H,W))
def stars(b,col,t,th,where):
    s=cells(star>th)&where; tw=.12+.22*cells(.5+.5*np.sin(TAU*sph+t*(1+(sph*3).astype(int))))
    return np.where(s,np.maximum(b,tw),b),np.where((s&(b<tw))[...,None],np.array([205,215,255.]),col)

def bh():
    inc=np.radians(8.5); cam=np.array([0,-np.cos(inc),np.sin(inc)])*20.; f=-cam/np.linalg.norm(cam); r=np.array([1.,0,0]); up=np.cross(r,f)
    roll=np.radians(-9); r,up=r*np.cos(roll)+up*np.sin(roll),up*np.cos(roll)-r*np.sin(roll)
    d=f+r*(u*.60)[...,None]+up*((.5-v)*.60)[...,None]; d/=np.linalg.norm(d,axis=-1,keepdims=True)
    p=np.broadcast_to(cam,d.shape).copy(); h2=(np.cross(p,d)**2).sum(-1); alive=np.ones(u.shape,bool); hits=[]
    for _ in range(420):
        R=np.linalg.norm(p,axis=-1); alive&=(R>1.02)&(R<40)
        dt=np.where(alive,np.clip(.07*R,.03,.6),0)[...,None]
        d2=d-1.5*(h2/np.maximum(R,.5)**5)[...,None]*p*dt; q=p+d2*dt
        c=alive&(p[...,2]*q[...,2]<0); s=(p[...,2]/(p[...,2]-q[...,2]+1e-12))[...,None]; x=p+(q-p)*s; rr=np.hypot(x[...,0],x[...,1])
        hits.append((c&(rr>2.5)&(rr<13.5),rr.copy(),np.arctan2(x[...,1],x[...,0]),x[...,0].copy())); p,d=q,d2
    esc=np.linalg.norm(p,axis=-1)>14
    hits=[h for h in hits if h[0].any()]
    def f_(t):
        b=np.zeros(u.shape);T=np.zeros(u.shape)
        for m,rr,ph,x in hits:
            q=ph+5/np.sqrt(rr)
            tex=.62+.20*np.sin(3*q+rr*2.2+2*t)+.16*np.sin(5*q-rr*4+3*t)+.14*np.sin(rr*9+2*q+t)+.1*np.sin(9*q+rr*3+5*t)
            e=sm(2.5,3.0,rr)*sm(13.5,5.5,rr)*(3/rr)**.85*tex*(1-.5*x/rr)*2.1
            e=np.where(m,np.clip(e,0,1.2),0); T=np.where(e>b,e,T); b=b+(1-np.clip(b,0,1))*e
        col=grad(T**.8,[(0,(120,42,40)),(.3,(226,84,40)),(.6,(255,158,66)),(1,(255,238,196))])
        return stars(b,col,t,.972,esc&(b<.05))
    return f_
if __name__=="__main__":
    k='frames'; fn=bh(); os.makedirs(k,exist_ok=True)
    for i in ([int(x) for x in sys.argv[1:]] or range(N)): out(*fn(TAU*i/N)).save(f"{k}/{i:03}.png")
