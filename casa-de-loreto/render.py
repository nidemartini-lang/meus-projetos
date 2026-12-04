import sys, os, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SRC = sys.argv[1]
OUT = sys.argv[2]
FPS = 30
DUR = 6.0
N = int(FPS * DUR)
W, H = 1080, 1920

src = np.array(Image.open(SRC).convert('RGB')).astype(np.float32)
BG = np.array([86, 30, 40], np.float32)
GOLD = np.array([243, 201, 139], np.float32)
GLINT = np.array([255, 236, 196], np.float32)
# coverage of the gold artwork (keeps original anti-aliasing)
ALPHA = np.clip((src[:, :, 0] - BG[0]) / (GOLD[0] - BG[0]), 0, 1)

# ---------- easing ----------
def clamp(x): return max(0.0, min(1.0, x))
def prog(t, a, b): return clamp((t - a) / (b - a))
def e_io(x): return 4*x*x*x if x < .5 else 1 - (-2*x + 2)**3 / 2
def e_out(x): return 1 - (1 - x)**3
def e_expo(x): return 1.0 if x >= 1 else 1 - 2**(-10*x)
def e_back(x, s=1.4): x -= 1; return 1 + (s+1)*x**3 + s*x**2

# ---------- emblem centre-line paths (local coords, origin 370,830) ----------
OX, OY = 370, 830
def bez(p0, p1, p2, p3, n=24):
    return [tuple((1-t)**3*np.array(p0) + 3*(1-t)**2*t*np.array(p1) + 3*(1-t)*t*t*np.array(p2) + t**3*np.array(p3))
            for t in np.linspace(0, 1, n)]
def mirror(path): return [(340 - x, y) for x, y in path]

C = (170, 31)
# house: drawn from bottom-centre, both halves at once, up to the apex
house_L = [(170, 118), (128, 118), (128, 68), C]
house_R = mirror(house_L)
# wing top curve continues past the apex (the X): right roof -> left wing, left roof -> right wing
wing_top_L = bez(C, (150, 17), (128, 12), (105, 12)) + [(16, 11), (33, 36), (136, 37)]
lobe2_L = bez((27, 37), (28, 46), (36, 56), (46, 61), 12) + [(114, 61)]
lobe3_L = bez((42, 61), (45, 72), (56, 84), (78, 88), 14) + [(114, 88)]
cross_v = [(170, 79), (170, 61)], [(170, 79), (170, 118)]
cross_h = [(170, 78.5), (152, 78.5)], [(170, 78.5), (187, 78.5)]

def cut(path, f):
    """first fraction f (by arc length) of a polyline"""
    if f <= 0: return []
    pts = [np.array(p, float) for p in path]
    seg = [np.linalg.norm(pts[i+1]-pts[i]) for i in range(len(pts)-1)]
    L = sum(seg) * min(f, 1)
    out = [pts[0]]
    for i, s in enumerate(seg):
        if L <= s:
            out.append(pts[i] + (pts[i+1]-pts[i]) * (L / s if s else 0)); break
        out.append(pts[i+1]); L -= s
    return out

SS = 4  # supersampling for the reveal mask
EW, EH = 340, 130
def stroke(d, pts, w):
    if len(pts) < 1: return
    P = [(x*SS, y*SS) for x, y in pts]
    r = w*SS/2
    if len(P) > 1: d.line(P, fill=255, width=int(w*SS), joint='curve')
    for x, y in (P[0], P[-1]):
        d.ellipse([x-r, y-r, x+r, y+r], fill=255)

def emblem_mask(t):
    m = Image.new('L', (EW*SS, EH*SS), 0); d = ImageDraw.Draw(m)
    w = 13
    # 1) seed: a point of light at the cross, then the cross grows from it
    seed = e_back(prog(t, 0.35, 0.65))
    if seed > 0:
        r = 4.2 * seed
        cx, cy = 170*SS, 78.5*SS
        d.ellipse([cx-r*SS, cy-r*SS, cx+r*SS, cy+r*SS], fill=255)
    cv = e_io(prog(t, 0.75, 1.20)); ch = e_io(prog(t, 0.95, 1.35))
    for p in cross_v: stroke(d, cut(p, cv), w)
    for p in cross_h: stroke(d, cut(p, ch), w)
    # 2) house outline, from the base up to the apex
    hs = e_io(prog(t, 1.25, 2.05))
    for p in (house_L, house_R): stroke(d, cut(p, hs), w)
    # 3) wings unfurl (continuing through the X)
    wt = e_out(prog(t, 1.95, 2.85))
    for p in (wing_top_L, mirror(wing_top_L)): stroke(d, cut(p, wt), w)
    l2 = e_out(prog(t, 2.35, 3.05)); l3 = e_out(prog(t, 2.55, 3.25))
    for p in (lobe2_L, mirror(lobe2_L)): stroke(d, cut(p, l2), w)
    for p in (lobe3_L, mirror(lobe3_L)): stroke(d, cut(p, l3), w)
    m = m.resize((EW, EH), Image.LANCZOS)
    return np.asarray(m, np.float32) / 255

# ---------- letters ----------
def runs(y0, y1):
    col = (src[y0:y1, :, 0] > 95).any(0); r = []; s = None
    for x in range(W):
        if col[x] and s is None: s = x
        if not col[x] and s is not None: r.append((s, x)); s = None
    return r
def split_merged(rr, y0, y1, expect):
    cnt = (ALPHA[y0:y1] > .5).sum(0)
    while len(rr) < expect:
        i = max(range(len(rr)), key=lambda k: rr[k][1]-rr[k][0])
        a, b = rr[i]; lo, hi = a + (b-a)//4, b - (b-a)//4
        x = lo + int(np.argmin(cnt[lo:hi]))
        rr[i:i+1] = [(a, x), (x, b)]
    return rr

TY0, TY1 = 1005, 1092
SY0, SY1 = 968, 1003
title = split_merged(runs(TY0, TY1), TY0, TY1, 12)
sub = runs(SY0, SY1)
CX = 540

def compose(t):
    A = np.zeros((H, W), np.float32)
    # emblem
    em = emblem_mask(t)
    A[OY:OY+EH, OX:OX+EW] = ALPHA[OY:OY+EH, OX:OX+EW] * em
    # title: letters rise from behind a baseline, staggered from the centre outwards
    order = sorted(range(len(title)), key=lambda i: abs((title[i][0]+title[i][1])/2 - CX))
    for rank, i in enumerate(order):
        a, b = title[i]
        p = prog(t, 2.75 + rank*0.045, 2.75 + rank*0.045 + 0.65)
        if p <= 0: continue
        e = e_expo(p)
        dy = int(round((1 - e) * 70))
        hgt = TY1 - TY0
        letter = ALPHA[TY0:TY1, a:b]
        A[TY0:TY1, a:b] = np.maximum(A[TY0:TY1, a:b],
                                     np.vstack([np.zeros((min(dy, hgt), b-a), np.float32), letter[:max(hgt-dy, 0)]]) * min(1, p*2.2))
    # subtitle: tracking opens out from the centre, fading in
    ps = prog(t, 3.35, 4.35)
    if ps > 0:
        e = e_out(ps)
        for (a, b) in sub:
            c = (a+b)/2
            nx = int(round(CX + (c - CX) * (0.55 + 0.45*e) - (b-a)/2))
            A[SY0:SY1, nx:nx+(b-a)] = np.maximum(A[SY0:SY1, nx:nx+(b-a)], ALPHA[SY0:SY1, a:b] * clamp(ps*1.6))
    # lock to the exact artwork once everything has landed (only edge pixels change)
    f = prog(t, 4.2, 4.4)
    if f > 0: A = A*(1-f) + ALPHA*f
    # gentle global settle: 1.07 -> 1.0
    s = 1 + 0.07 * (1 - e_io(prog(t, 0.3, 4.2)))
    if s > 1.0005:
        im = Image.fromarray((A*255).astype(np.uint8))
        nw, nh = int(W*s), int(H*s)
        im = im.resize((nw, nh), Image.BICUBIC)
        cy = 960*s
        im = im.crop(((nw-W)//2, int(cy-960), (nw-W)//2+W, int(cy-960)+H))
        A = np.asarray(im, np.float32)/255
    # colour: flat gold while animating, the original artwork once locked
    out = BG*(1 - A[..., None]) + GOLD*A[..., None]
    if f > 0 and s <= 1.0005: out = out*(1-f) + src*f
    # a soft glint passing across the finished logo
    g = prog(t, 4.35, 5.35)
    if 0 < g < 1:
        xs = np.arange(W)[None, :]; ys = np.arange(H)[:, None]
        pos = -300 + g * (W + 600)
        dist = (xs + (ys - 960) * 0.35) - pos
        band = (np.exp(-(dist/70.0)**2) * A)[..., None]
        out = out*(1-band) + GLINT*band
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))

os.makedirs(OUT, exist_ok=True)
only = [float(x) for x in sys.argv[3:]]
if only:
    for t in only: compose(t).save(f'{OUT}/t_{t:.2f}.png')
else:
    for i in range(N):
        compose(i / FPS).save(f'{OUT}/f_{i:04d}.png')
