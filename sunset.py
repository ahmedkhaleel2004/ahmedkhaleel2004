# ASCII sunset: a small fragment shader, sampled once per character cell. Loops perfectly (every time frequency is a whole number).
import numpy as np, sys
from PIL import Image, ImageDraw, ImageFont
W,H,CW,CH,N,FPS=160,36,10,20,96,16
F="/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
RAMP=" .,:;-~=+*oa#%@"
font=ImageFont.truetype(F,16)
def glyph(c):
    im=Image.new("L",(CW,CH));ImageDraw.Draw(im).text((CW/2,CH/2),c,255,font=font,anchor="mm");return np.asarray(im)/255
G=np.stack([glyph(c) for c in RAMP])
BG=np.array([13,17,23.])
SS=4
ys,xs=np.mgrid[0:H*SS,0:W*SS]; X=(xs+.5)/SS; Y=(ys+.5)/SS
u=(X-W/2)*CW/(H*CH); v=Y/H            # height = 1
HZ=.56; SX,SY,SR=.0+.34,.50,.20
rng=np.random.default_rng(4); star=rng.random((H,W)); sph=rng.random((H,W))
def mix(a,b,t): return a+(b-a)*t[...,None]
def grad(t,st):
    t=np.clip(t,0,1);p=[s[0] for s in st];return np.stack([np.interp(t,p,[s[1][i] for s in st]) for i in range(3)],-1)
sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
# him, from behind
cx=-.42
head=((u-cx)/.092)**2+((v-.585)/.13)**2
neck=(abs(u-cx)<.045)&(v>.66)&(v<.82)
sh=((u-cx)/.27)**2+((v-1.04)/.27)**2
ear=((abs(u-cx)-.094)/.016)**2+((v-.61)/.03)**2
body=(head<1)|neck|(sh<1)|(ear<1)
def down(a): return a.reshape(H,SS,W,SS,*a.shape[2:]).mean((1,3))
def frame(k):
    t=2*np.pi*k/N
    d=np.hypot(u-SX,v-SY)
    # sky
    h=np.clip((HZ-v)/HZ,0,1)
    col=grad(h,[(0,(255,170,92)),(.22,(255,112,92)),(.5,(196,74,140)),(.78,(92,62,158)),(1,(52,56,120))])
    b=.50*np.exp(-2.6*h)+.42*np.exp(-3.6*np.maximum(d-SR,0))+.03
    cl=np.sin(u*5+np.sin(v*31+t)*.8+t)+np.sin(u*9-v*46-t)+.8*np.sin(v*70+u*3+np.sin(u*4+t))
    band=sm(.6,2.1,cl)*sm(.05,.2,h)*sm(.95,.5,h)
    b=b+band*.24*np.exp(-1.2*d); 
    sun=sm(SR+.004,SR-.006,d)
    col=mix(col,np.array([255,226,150.]),sun); b=b*(1-sun)+sun*(.98-.25*sm(SY-.05,HZ,v)*(np.sin(v*150-2*t)>.1))
    # water
    y=np.clip(v-HZ,1e-3,1); z=.10/(y+.02)
    wv=np.sin(z*16+u*5*z+3*t)+.8*np.sin(z*27-u*9*z-2*t+1)+.7*np.sin(u*34*(z**.5)+z*9+2*t)+.5*np.sin(u*61*(z**.6)-z*14-3*t)
    wid=.13+.42*y
    path=np.exp(-((u-SX+.018*np.sin(z*20+2*t))/wid)**2)
    gl=sm(-.5,1.9,wv+path*1.3)
    wb=.15+.24*sm(.2,2.4,wv)*np.exp(-1.5*y)+path*gl*.85+.16*np.exp(-y*26)
    wc=grad(np.clip(path*1.15*(.35+.65*gl),0,1),[(0,(78,92,184)),(.25,(150,74,150)),(.55,(255,110,96)),(1,(255,206,130))])
    m=v>HZ
    b=np.where(m,wb,b); col=np.where(m[...,None],wc,col)
    b=np.where(body,0,b)
    rim=body&~np.roll(body,-int(1.7*SS),1)&(v>.49)          # sunlight on the side that faces the sun
    topl=body&~np.roll(body,int(.8*SS),0)&(u>cx-.02)
    rl=(rim|topl)*(.80-.35*sm(.6,1.,v))*(.9+.1*np.sin(t+v*9))
    b=np.where(body,rl,b); col=np.where((rim|topl)[...,None],np.array([255,150,92.]),col)
    B=down(b); C=down(col*np.maximum(b,.001)[...,None])/np.maximum(down(np.maximum(b,.001)),1e-6)[...,None]
    # stars
    s=(star>.972)&(np.arange(H)[:,None]<H*.34)&(B<.2)
    tw=.5+.5*np.sin(2*np.pi*sph+t*(1+(sph*3).astype(int)))
    B=np.where(s,.10+.25*tw,B); C=np.where(s[...,None],np.array([214,220,255.]),C)
    B=np.clip(B,0,1); idx=np.clip((B**.85*(len(RAMP)-.01)).astype(int),0,len(RAMP)-1)
    lum=.42+.58*np.clip(B*1.25,0,1)
    a=G[idx].transpose(0,2,1,3).reshape(H*CH,W*CW)[...,None]
    c=np.repeat(np.repeat(C*lum[...,None],CH,0),CW,1)
    return Image.fromarray(np.clip(BG*(1-a)+c*a,0,255).astype(np.uint8))
if len(sys.argv)>1: frame(int(sys.argv[1])).save(f"f{sys.argv[1]}.png")
else:
    fs=[frame(k) for k in range(N)]
    fs[0].save("sunset.webp",save_all=True,append_images=fs[1:],duration=round(1000/FPS),loop=0,quality=72,method=4)
    for i,f in enumerate(fs): f.save(f"o{i:03}.png")
