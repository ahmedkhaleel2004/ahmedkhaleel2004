# GitDiagram's real history. 122ed75 "init", 15 dec 2024 5:32 am, then every star on the day it came. one light = 40 people.
# uv run --with numpy --with pillow python stars.py
import numpy as np, sys, os
from PIL import Image, ImageDraw, ImageFont
W,H,CW,CH,N,SS=120,13,20,40,112,4
FP="/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"; RAMP=" .,:;-~=+*oa#%@"; font=ImageFont.truetype(FP,32)
def glyph(c):
    im=Image.new("L",(CW,CH));ImageDraw.Draw(im).text((CW/2,CH/2),c,255,font=font,anchor="mm");return np.asarray(im)/255
G=np.stack([glyph(c) for c in RAMP]); BG=np.array([13,17,23.]); TAU=2*np.pi
ys,xs=np.mgrid[0:H*SS,0:W*SS]; u=((xs+.5)/SS-W/2)*CW/(H*CH); v=(ys+.5)/SS/H-.5     # v down, both in units of the height
sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
WHITE=np.array([230,237,243.]); GREY=np.array([125,136,150.]); WARM=np.array([255,170,96.]); BLUE=np.array([120,160,235.])
down=lambda a:a.reshape(H,SS,W,SS,*a.shape[2:]).mean((1,3))
def put(idx,C,lum):
    a=G[idx].transpose(0,2,1,3).reshape(H*CH,W*CW)[...,None]; c=np.repeat(np.repeat(C*lum[...,None],CH,0),CW,1)
    return Image.fromarray(np.clip(BG*(1-a)+c*a,0,255).astype(np.uint8))
def out(b,col,gam=.85):
    b=np.clip(b,0,1);B=down(b);w=np.maximum(b,1e-4)[...,None];C=down(col*w)/down(np.broadcast_to(w,col.shape))
    return put(np.clip((B**gam*(len(RAMP)-.01)).astype(int),0,len(RAMP)-1),C,.42+.58*np.clip(B*1.25,0,1))
lerp=lambda a,b,t:a+(b-a)*np.clip(t,0,1)[...,None]
import datetime as dt
r=np.random.default_rng(9); D=[dt.datetime.fromisoformat(s.strip().replace("Z","+00:00")).timestamp() for s in open("stars.txt")][::40]; n=len(D); a=dt.datetime(2024,12,15,10,32,37,tzinfo=dt.timezone.utc).timestamp(); z=max(D); tt=8+(np.array(D)-a)/(z-a)*84
cx=-1.45; body=(((u-cx)/.135)**2+((v-.03)/.19)**2<1)|((abs(u-cx)<.065)&(v>.1)&(v<.35))|(((u-cx)/.46)**2+((v-.60)/.35)**2<1); bc=down(body.astype(float))>.35
U,V=down(u),down(v); er=body&np.roll(body,3,0)&np.roll(body,4,1)&np.roll(body,-4,1); e=down((body&~er).astype(float))>.30; band=np.exp(-((V+.02+.16*(U-.2))/.24)**2); gap=((U-cx)/.62)**2+((V-.30)/.62)**2<1; free=~bc&~gap; free[-1,:12]=False; pr=(free*(.30+1.3*band)).ravel(); ce=r.choice(W*H,n,replace=False,p=pr/pr.sum()); mg=np.clip(.16+r.pareto(2.2,n)*.20,0,1); tw=r.random(n); fr=r.integers(1,5,n)
hue=lerp(np.broadcast_to(np.array([150,172,235.]),(n,3)),np.array([255,226,190.]),r.random(n))
def f_(k):
    end=1-sm(101,111,k); B=np.zeros(W*H); C=np.tile(WHITE,(W*H,1)); on=tt<=k; fl=np.where(on,np.exp(-np.maximum(k-tt,0)/1.6),0); m=np.where(on,np.minimum(1,mg*(.82+.18*np.sin(TAU*(tw+fr*k/N)))+fl*.6),0)*end; B[ce]=m; C[ce]=lerp(hue,WARM,fl)
    B=B.reshape(H,W); C=C.reshape(H,W,3); B=np.where(e,.30+.34*on.mean()*end,B); C=np.where((e)[...,None],np.array([190,205,240.]),C); im=put(np.clip((B**.8*14.99).astype(int),0,14),C,.42+.58*np.clip(B*1.25,0,1))
    s="init" if k<9 else dt.datetime.fromtimestamp(a+(min(k,92)-8)/84*(z-a),dt.timezone(dt.timedelta(hours=-5))).strftime("%b %Y").lower(); fd=end if k>=9 else min(1,k/3)
    ImageDraw.Draw(im).text((CW,(H-1)*CH+CH/2-6),s,tuple((BG+(np.array([160,170,184.])-BG)*fd).astype(int)),font=font,anchor="lm"); return im
if __name__=="__main__":
    os.makedirs("frames",exist_ok=True); FR=200      # 8 seconds at 25 frames a second
    for i in ([int(x) for x in sys.argv[1:]] or range(FR)): f_(i*N/FR).save(f"frames/{i:03}.png",compress_level=1)
