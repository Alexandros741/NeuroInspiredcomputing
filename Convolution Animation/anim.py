import math, sys, subprocess
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import neuro as N

S = N.S
W, H, FPS = 1920, 1080, 30
WHITE = (255, 255, 255)
NAVY = (27, 58, 75); TEAL = (0, 122, 120); ORANGE = (181, 86, 31)
GRID = (215, 222, 226); GREY = (110, 125, 135); LIGHT = (185, 195, 202)
K_ZERO = (240, 242, 244); O_EMPTY = (246, 248, 249)
LGS_YELLOW = (251, 214, 150)
LINE = N.LINE
CTR_LIT = (255, 226, 120)
SIMPLE_LIT = (72, 136, 226)
GLOW = (255, 205, 90)
PULSE = (240, 140, 35)

F = N.F
f_title = ImageFont.truetype(F + "Inter-Bold.otf", 52)
f_cell = ImageFont.truetype(F + "Inter-Bold.otf", 54)
f_small = ImageFont.truetype(F + "Inter-SemiBold.otf", 26)
f_calc = ImageFont.truetype(F + "Inter-SemiBold.otf", 34)
f_calc_b = ImageFont.truetype(F + "Inter-Bold.otf", 44)
f_label = ImageFont.truetype(F + "Inter-Medium.otf", 50)
f_cap = ImageFont.truetype(F + "Inter-Medium.otf", 32)
f_final = ImageFont.truetype(F + "Inter-SemiBold.otf", 42)

# ---------------- data ----------------
IMG = [[0, 1, 0, 2], [1, 0, 3, 0], [0, 6, 1, 0], [5, 1, 0, 0]]
KER = [[0, 0, 2], [0, 3, 0], [2, 0, 0]]
OUT = [[sum(IMG[r + i][c + j] * KER[i][j] for i in range(3) for j in range(3)) for c in range(2)] for r in range(2)]
OMAX = max(max(r) for r in OUT)

# ---------------- layout ----------------
C = 130
IX, IY = 160, 250
KX, KY = 900, IY + C // 2
OX, OY = 1510, IY + C
def icell(r, c): return (IX + c * C + C / 2, IY + r * C + C / 2)
def kcell(r, c): return (KX + c * C + C / 2, KY + r * C + C / 2)
def ocell(r, c): return (OX + c * C + C / 2, OY + r * C + C / 2)

RF = N.RF
RF_CELL = [(3, 0), (2, 1), (1, 2)]               # RF[i] -> image cell
LGS_A = N.LGS
LGS_B = [(1060, 410), (1060, 570), (1060, 730)]
LGS_FOR_RF = N.LGS_FOR_RF
LGS_KCELL = [(0, 2), (1, 1), (2, 0)]             # LGS[j] -> kernel cell
SIMPLE_A = N.SIMPLE
SIMPLE_B = (1580, 570)
SIMPLE_LOCAL_T = [(-4, -100), (2, -150), (6, -100)]
SIMPLE_BENDS_A = [((0, 260), (0, -260)), ((40, 260), (-30, -260)), ((0, 260), (0, -260))]
ICON_S = 0.28
BAR_B = ((575, 570), 600, 54, math.degrees(math.atan2(320, 310)))
BAR_C = (((icell(3, 0)[0] + icell(1, 2)[0]) / 2, (icell(3, 0)[1] + icell(1, 2)[1]) / 2), 470, 46, 45.0)

# ---------------- helpers ----------------
def ease(t):
    t = max(0.0, min(1.0, t)); return t * t * (3 - 2 * t)
def lerp(a, b, t): return a + (b - a) * t
def lerp2(p, q, t): return (lerp(p[0], q[0], t), lerp(p[1], q[1], t))
def mix(a, b, t):
    t = max(0.0, min(1.0, t)); return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))
def sc(p): return (p[0] * S, p[1] * S)
def rot(v, deg):
    a = math.radians(deg); x, y = v
    return (x * math.cos(a) + y * math.sin(a), -x * math.sin(a) + y * math.cos(a))
def bump(t, a, b, c):
    if t <= a or t >= c: return 0.0
    return ease((t - a) / (b - a)) if t < b else 1 - ease((t - b) / (c - b))
def fmt(v): return str(v).replace("-", "−")

def resample(pts, n=120):
    seg = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    L = sum(seg) or 1; out = []
    for k in range(n):
        tgt = L * k / (n - 1); acc = 0
        for i, s in enumerate(seg):
            if acc + s >= tgt or i == len(seg) - 1:
                u = (tgt - acc) / s if s else 0
                out.append(lerp2(pts[i], pts[i + 1], min(1, u))); break
            acc += s
    return out

def bez(p0, p1, p2, p3, n=120):
    out = []
    for i in range(n):
        t = i / (n - 1); a = (1 - t) ** 3; b = 3 * (1 - t) ** 2 * t; c = 3 * (1 - t) * t ** 2; e = t ** 3
        out.append((a * p0[0] + b * p1[0] + c * p2[0] + e * p3[0], a * p0[1] + b * p1[1] + c * p2[1] + e * p3[1]))
    return out

def along(pts, u):
    x = u * (len(pts) - 1); i = min(int(x), len(pts) - 2)
    return lerp2(pts[i], pts[i + 1], x - i)

# ---------------- sprites ----------------
def _sprite(size):
    im = Image.new("RGBA", (size * S, size * S), (0, 0, 0, 0)); return im, ImageDraw.Draw(im)

def make_field():
    size = 2 * N.RF_R + 12; im, d = _sprite(size); c = size / 2; r = N.RF_R; lw = 3 * S
    d.ellipse([sc((c - r, c - r)), sc((c + r, c + r))], fill=N.RF_FILL, outline=LINE, width=lw)
    for ang, rad in [(200, 125), (250, 120), (300, 128), (350, 118), (40, 125), (95, 122), (145, 128)]:
        a = math.radians(ang); N.triangle(d, c + rad * math.cos(a), c + rad * math.sin(a), 30, lw)
    return im

def make_center(fill):
    size = 2 * N.CTR_R + 10; im, d = _sprite(size); c = size / 2; r = N.CTR_R; lw = 3 * S
    d.ellipse([sc((c - r, c - r)), sc((c + r, c + r))], fill=fill, outline=LINE, width=lw)
    for dx, dy in [(-22, -16), (18, -22), (-16, 20), (24, 14)]:
        N.plus(d, c + dx, c + dy, 9, lw)
    return im

def make_lgs(j):
    size = 150; im, d = _sprite(size); c = size / 2
    d.polygon(N.star_poly(c, c, 30, 5, 34, rot=0.35 + 0.25 * j, sharp=2.2, jitter=0.05),
              fill=N.LGS_FILLS[j], outline=LINE, width=3 * S)
    return im

def make_simple(fill):
    size = 440; m = N.simple_cell_mask(size / 2, size / 2, (size, size))
    outline = m.filter(ImageFilter.MaxFilter(7))
    rgb = Image.new("RGB", m.size, LINE); rgb.paste(fill, (0, 0), m)
    im = rgb.convert("RGBA"); im.putalpha(outline); return im

def make_glow():
    size = 320; a = Image.new("L", (size * S, size * S), 0)
    ImageDraw.Draw(a).ellipse([sc((60, 60)), sc((260, 260))], fill=210)
    a = a.filter(ImageFilter.GaussianBlur(28 * S))
    im = Image.new("RGBA", a.size, GLOW + (0,)); im.putalpha(a); return im

SPR = dict(field=make_field(), center=make_center(N.CTR_FILL), center_lit=make_center(CTR_LIT),
           lgs=[make_lgs(j) for j in range(3)], simple=make_simple(N.SIMPLE_FILL),
           simple_lit=make_simple(SIMPLE_LIT), glow=make_glow())

def put(canvas, spr, x, y, scale=1.0, angle=0.0, alpha=1.0):
    if alpha <= 0.004 or scale <= 0.01: return
    s = spr
    if abs(angle) > 0.01: s = s.rotate(angle, resample=Image.BICUBIC, expand=True)
    if abs(scale - 1) > 1e-3:
        s = s.resize((max(1, round(s.width * scale)), max(1, round(s.height * scale))), Image.LANCZOS)
    a = s.getchannel("A")
    if alpha < 0.996: a = a.point(lambda v: int(v * alpha))
    canvas.paste(s.convert("RGB"), (round(x * S - s.width / 2), round(y * S - s.height / 2)), a)

def make_bar(L, Wd, ang):
    im = Image.new("RGBA", (int((L + 8) * S), int((Wd + 8) * S)), NAVY + (0,))
    ImageDraw.Draw(im).rounded_rectangle([4 * S, 4 * S, (L + 4) * S, (Wd + 4) * S], radius=Wd * S / 2, fill=NAVY + (255,))
    return im.rotate(ang, resample=Image.BICUBIC, expand=True)

# ---------------- scene state ----------------
def base():
    return dict(fields=[], centers=[], wires=[], wire_a=0, axons=[], axon_a=0, bar=None, lgs=[], simple=None,
                ghosts=[], pulses=[], labelsA=0, labelsB=0, cue=0, img_a=0, img_num=0, img_tint=0,
                ker_a=0, ker_num0=0, ker_w=0, out_a=0, out_vals=[[0, 0], [0, 0]], titles=0,
                box=None, active=None, calc=None, final=0, caption=0)

def img_fill(v): return mix(WHITE, NAVY, 0.85 * v / 6)
def out_fill(v): return mix(O_EMPTY, TEAL, v / OMAX)

def rect(d, x, y, w, h, fill, outline, width=2):
    d.rectangle([sc((x, y)), sc((x + w, y + h))], fill=fill, outline=outline, width=width * S)

def arrow(d, x0, x1, y, col):
    d.line([sc((x0, y)), sc((x1, y))], fill=col, width=6 * S)
    d.line([sc((x1 - 22, y - 16)), sc((x1 + 2, y))], fill=col, width=6 * S)
    d.line([sc((x1 - 22, y + 16)), sc((x1 + 2, y))], fill=col, width=6 * S)

def text_c(d, x, y, s, font, col, anchor="mm"): d.text((x, y), s, font=font, fill=col, anchor=anchor)

def render(st):
    big = Image.new("RGB", (W * S, H * S), WHITE); d = ImageDraw.Draw(big)
    # 1. grids
    if st['img_a'] > 0:
        a = st['img_a']
        for r in range(4):
            for c in range(4):
                fill = mix(WHITE, img_fill(IMG[r][c]), st['img_tint'])
                rect(d, IX + c * C, IY + r * C, C, C, fill, mix(WHITE, GRID, a))
    if st['ker_a'] > 0:
        a = st['ker_a']
        for r in range(3):
            for c in range(3):
                f = mix(K_ZERO, LGS_YELLOW, st['ker_w']) if KER[r][c] else K_ZERO
                rect(d, KX + c * C, KY + r * C, C, C, mix(WHITE, f, a), mix(WHITE, GRID, a))
    if st['out_a'] > 0:
        a = st['out_a']
        for r in range(2):
            for c in range(2):
                f = mix(O_EMPTY, out_fill(OUT[r][c]), st['out_vals'][r][c])
                rect(d, OX + c * C, OY + r * C, C, C, mix(WHITE, f, a), mix(WHITE, GRID, a))
    if st['titles'] > 0:
        col = mix(WHITE, TEAL, st['titles'])
        arrow(d, IX + 4 * C + 40, KX - 45, IY + 2 * C, col)
        arrow(d, KX + 3 * C + 40, OX - 45, IY + 2 * C, col)
    # 2. receptive fields (back to front)
    for f in reversed(st['fields']):
        put(big, SPR['field'], f[0], f[1], f[2], alpha=f[3])
    # 3. wires + axons
    for paths, a in ((st['wires'], st['wire_a']), (st['axons'], st['axon_a'])):
        if a > 0 and paths:
            m = Image.new("L", big.size, 0); md = ImageDraw.Draw(m)
            for p in paths: md.line([sc(q) for q in p], fill=255, width=3 * S, joint="curve")
            if a < 1: m = m.point(lambda v: int(v * a))
            big.paste(LINE, (0, 0, big.width, big.height), m)
    # 4. centres
    for c in reversed(st['centers']):
        x, y, s, a, lit = c
        put(big, SPR['center'], x, y, s, alpha=a)
        put(big, SPR['center_lit'], x, y, s, alpha=a * lit)
    # 5. bar
    if st['bar'] and st['bar'][5] > 0:
        (cx, cy), L, Wd, ang, _, a = st['bar'][0], st['bar'][1], st['bar'][2], st['bar'][3], None, st['bar'][5]
        put(big, make_bar(L, Wd, ang), cx, cy, 1, alpha=a)
    # 6. cells
    for j, l in enumerate(st['lgs']):
        x, y, s, a, g = l
        put(big, SPR['glow'], x, y, 0.9 * s, alpha=g)
        put(big, SPR['lgs'][j], x, y, s, alpha=a)
    for g in st['ghosts']:
        put(big, SPR['simple'], g[0], g[1], g[2], alpha=g[3])
    if st['simple']:
        x, y, s, ang, a, lit, g = st['simple']
        put(big, SPR['glow'], x, y, 1.6 * s, alpha=g)
        put(big, SPR['simple'], x, y, s, ang, alpha=a)
        put(big, SPR['simple_lit'], x, y, s, ang, alpha=a * lit)
    # 7. pulses
    for x, y in st['pulses']:
        d.ellipse([sc((x - 11, y - 11)), sc((x + 11, y + 11))], fill=PULSE, outline=(150, 70, 10), width=2 * S)
    # 8. orange box, rings, cue arrow
    if st['box'] and st['box'][2] > 0:
        by, bx, a = st['box']; col = mix(WHITE, ORANGE, a)
        x0, y0 = IX + bx * C, IY + by * C
        d.rectangle([sc((x0 - 2, y0 - 2)), sc((x0 + 3 * C + 2, y0 + 3 * C + 2))], outline=col, width=9 * S)
        if st['active']:
            r, c = st['active']; x, y = OX + c * C, OY + r * C
            d.rectangle([sc((x - 2, y - 2)), sc((x + C + 2, y + C + 2))], outline=col, width=9 * S)
    if st['final'] > 0:
        col = mix(WHITE, ORANGE, st['final'])
        for r, c in RF_CELL:
            x, y = IX + c * C, IY + r * C
            d.rectangle([sc((x + 3, y + 3)), sc((x + C - 3, y + C - 3))], outline=col, width=7 * S)
        x, y = OX, OY + C
        d.rectangle([sc((x - 2, y - 2)), sc((x + C + 2, y + C + 2))], outline=col, width=9 * S)
    if st['cue'] > 0:
        col = mix(WHITE, NAVY, st['cue'])
        d.line([sc((185, 960)), sc((332, 822))], fill=col, width=5 * S)
        ang = math.atan2(822 - 960, 332 - 185)
        for da in (2.6, -2.6):
            d.line([sc((332, 822)), sc((332 + 24 * math.cos(ang + da), 822 + 24 * math.sin(ang + da)))], fill=col, width=5 * S)

    out = big.reduce(S); t = ImageDraw.Draw(out)
    # 9. text
    if st['labelsA'] > 0:
        col = mix(WHITE, NAVY, st['labelsA'])
        text_c(t, 1540, 330, "LGN Cells", f_label, col, "lm"); text_c(t, 1420, 820, "Simple Cell", f_label, col, "lm")
    if st['labelsB'] > 0:
        col = mix(WHITE, NAVY, st['labelsB'])
        text_c(t, 1060, 312, "LGN Cells", f_label, col); text_c(t, 1610, 800, "Simple Cell", f_label, col)
    if st['cue'] > 0:
        text_c(t, 60, 1010, "Visual cue", f_label, mix(WHITE, NAVY, st['cue']), "ls")
    if st['titles'] > 0:
        col = mix(WHITE, NAVY, st['titles'])
        for x, s in ((IX, "Image as Matrix"), (KX, "Kernel"), (OX, "Output")):
            text_c(t, x, 170, s, f_title, col, "ls")
    if st['img_num'] > 0:
        for r in range(4):
            for c in range(4):
                v = IMG[r][c]; bg = mix(WHITE, img_fill(v), st['img_tint'])
                tc = mix(NAVY, WHITE if v >= 3 else NAVY, st['img_tint'])
                text_c(t, *icell(r, c), str(v), f_cell, mix(bg, tc, st['img_num']))
    if st['ker_a'] > 0:
        for r in range(3):
            for c in range(3):
                v = KER[r][c]; a = st['ker_w'] if v else st['ker_num0']
                if a > 0:
                    bg = mix(WHITE, mix(K_ZERO, LGS_YELLOW, st['ker_w']) if v else K_ZERO, st['ker_a'])
                    text_c(t, *kcell(r, c), str(v), f_cell, mix(bg, NAVY, a))
    for r in range(2):
        for c in range(2):
            a = st['out_vals'][r][c]
            if a > 0:
                v = OUT[r][c]; bg = mix(O_EMPTY, out_fill(v), a)
                tc = WHITE if v / OMAX > 0.5 else NAVY
                text_c(t, *ocell(r, c), fmt(v), f_cell, mix(bg, tc, a))
    if st['box'] and st['box'][2] > 0:
        by, bx, a = st['box']
        for kr in range(3):
            for kc in range(3):
                x = IX + (bx + kc) * C; y = IY + (by + kr) * C
                ri, ci = round(by) + kr, round(bx) + kc
                bg = img_fill(IMG[ri][ci]) if st['img_tint'] > 0.5 else WHITE
                base_col = ORANGE if KER[kr][kc] else LIGHT
                if IMG[ri][ci] >= 3 and KER[kr][kc]: base_col = (255, 190, 120)
                t.text((x + C - 10, y + C - 8), "×" + str(KER[kr][kc]), font=f_small, fill=mix(bg, base_col, a), anchor="rs")
    if st['calc'] and st['calc'][1] > 0:
        (r, c), a = st['calc']
        segs = []
        for i in range(3):
            for j in range(3):
                if segs: segs.append((" + ", GREY))
                segs.append((f"{IMG[r + i][c + j]}·{KER[i][j]}", GREY if KER[i][j] else LIGHT))
        total = sum(t.textlength(s, font=f_calc) for s, _ in segs); x = W / 2 - total / 2
        for s, col in segs:
            t.text((x, 880), s, font=f_calc, fill=mix(WHITE, col, a), anchor="lm"); x += t.textlength(s, font=f_calc)
        prods = [IMG[r + i][c + j] * KER[i][j] for i in range(3) for j in range(3) if KER[i][j]]
        line2 = "= " + " + ".join(str(p) for p in prods) + f" = {OUT[r][c]}"
        text_c(t, W / 2, 955, line2, f_calc_b, mix(WHITE, NAVY, a))
    if st['caption'] > 0:
        text_c(t, OX + C, OY + 2 * C + 48, "each output = one simple cell", f_cap, mix(WHITE, GREY, st['caption']))
    if st['final'] > 0:
        text_c(t, W / 2, 920, f"Strongest response ({OMAX}) where the diagonal line is", f_final, mix(WHITE, NAVY, st['final']))
    return out

# ---------------- geometry for the neural phase ----------------
def wire_paths(m):
    out = []
    for i, (cx, cy) in enumerate(RF):
        j = LGS_FOR_RF[i]; lx, ly = LGS_A[j]; wy = N.WIRE_Y[i]
        a = resample([(cx, cy), (cx, wy), (lx, wy), (lx, ly)])
        b = resample([(cx, cy), LGS_B[j]])
        out.append([lerp2(p, q, m) for p, q in zip(a, b)])
    return out

def axon_paths(m, lgs_pos, spos, sang):
    out = []
    for j in range(3):
        p0 = lgs_pos[j]
        (b1a, b2a) = SIMPLE_BENDS_A[j]
        off1 = lerp2(b1a, (200, 0), m)
        tgt = (spos[0] + rot(SIMPLE_LOCAL_T[j], sang)[0], spos[1] + rot(SIMPLE_LOCAL_T[j], sang)[1])
        o2 = rot(b2a, sang); p1 = (p0[0] + off1[0], p0[1] + off1[1]); p2 = (tgt[0] + o2[0], tgt[1] + o2[1])
        out.append(bez(p0, p1, p2, tgt))
    return out

def bar_geom(tb_offset, which=BAR_B):
    (cx, cy), L, Wd, ang = which
    dx, dy = math.cos(math.radians(ang)), -math.sin(math.radians(ang))
    return (cx - dx * tb_offset, cy - dy * tb_offset)

# ---------------- clip 1 : neural start -> visual cue ----------------
CLIP1_T = 9.0
def clip1(t):
    st = base()
    m = ease((t - 0.5) / 2.0)
    st['fields'] = [(x, y, 1, 1) for x, y in RF]
    lit = ease((t - 4.2) / 0.4)
    st['centers'] = [(x, y, 1, 1, lit) for x, y in RF]
    lgs_pos = [lerp2(LGS_A[j], LGS_B[j], m) for j in range(3)]
    g = bump(t, 5.7, 6.0, 6.7)
    st['lgs'] = [(x, y, 1 + 0.15 * g, 1, g) for x, y in lgs_pos]
    spos = lerp2(SIMPLE_A, SIMPLE_B, m); sang = 90 * m
    slit = ease((t - 7.2) / 0.5)
    st['simple'] = (spos[0], spos[1], 1, sang, 1, slit, 0.8 * slit)
    if m < 0.5:
        st['wires'] = wire_paths(0); st['wire_a'] = 1 - ease(m / 0.35)
    else:
        st['wires'] = wire_paths(1); st['wire_a'] = ease((m - 0.65) / 0.35)
    st['axons'] = axon_paths(m, lgs_pos, spos, sang); st['axon_a'] = 1
    st['labelsA'] = 1 - ease((t - 0.5) / 0.6); st['labelsB'] = ease((t - 1.9) / 0.6)
    tb = ease((t - 3.0) / 1.2)
    if tb > 0:
        st['bar'] = (bar_geom((1 - tb) * 450), BAR_B[1], BAR_B[2], BAR_B[3], None, 0.85 * tb)
    st['cue'] = ease((t - 2.9) / 0.6)
    if 4.6 <= t < 5.8:
        u = ease((t - 4.6) / 1.2); st['pulses'] = [along(p, u) for p in st['wires']]
    if 6.2 <= t < 7.4:
        u = ease((t - 6.2) / 1.2); st['pulses'] = [along(p, u) for p in st['axons']]
    return st

# ---------------- clip 2 : neural -> matrices ----------------
CLIP2_T = 6.4
GHOST_CELLS = [(0, 0), (0, 1), (1, 1)]
def clip2(t):
    st = base()
    f1 = 1 - ease((t - 0.5) / 0.8)
    mv = ease((t - 1.3) / 1.7)
    fa = 1 - ease((t - 2.4) / 0.6)
    st['fields'] = [(*lerp2(RF[i], icell(*RF_CELL[i]), mv), lerp(1, 0.37, mv), fa) for i in range(3)]
    st['centers'] = [(*lerp2(RF[i], icell(*RF_CELL[i]), mv), lerp(1, 0.37, mv), fa, 1) for i in range(3)]
    st['wires'] = wire_paths(1); st['wire_a'] = f1
    st['axons'] = axon_paths(1, LGS_B, SIMPLE_B, 90); st['axon_a'] = f1
    st['labelsB'] = f1; st['cue'] = f1
    (c0, L0, W0, A0), (c1, L1, W1, A1) = BAR_B, BAR_C
    st['bar'] = (lerp2(c0, c1, mv), lerp(L0, L1, mv), lerp(W0, W1, mv), lerp(A0, A1, mv), None, 0.85 * fa)
    st['img_a'] = ease((t - 1.3) / 1.0); st['img_tint'] = ease((t - 2.4) / 0.6); st['img_num'] = st['img_tint']
    st['ker_a'] = ease((t - 1.5) / 1.0); st['ker_num0'] = ease((t - 2.2) / 0.6)
    st['out_a'] = ease((t - 1.7) / 1.0); st['titles'] = ease((t - 1.8) / 0.8)
    la = 1 - ease((t - 3.6) / 0.7); st['ker_w'] = ease((t - 3.6) / 0.7)
    st['lgs'] = [(*lerp2(LGS_B[j], kcell(*LGS_KCELL[j]), mv), lerp(1, 0.8, mv), la, 0) for j in range(3)]
    sp = lerp2(SIMPLE_B, ocell(1, 0), mv)
    st['simple'] = (sp[0], sp[1], lerp(1, ICON_S, mv), lerp(90, 0, mv), 1, 1, 0.8 * f1)
    ga = 0.35 * ease((t - 4.3) / 0.7)
    st['ghosts'] = [(*ocell(*c), ICON_S, ga) for c in GHOST_CELLS]
    st['caption'] = ease((t - 4.6) / 0.6)
    return st

# ---------------- clip 3 : calculation ----------------
def clip3_states():
    s = lambda sec: int(round(sec * FPS))
    st = clip2(CLIP2_T)
    st.update(fields=[], centers=[], wires=[], axons=[], bar=None, lgs=[], wire_a=0, axon_a=0, labelsB=0, cue=0)
    icons = {(1, 0): 1.0, (0, 0): 0.35, (0, 1): 0.35, (1, 1): 0.35}
    vals = [[0, 0], [0, 0]]
    def snap(**kw):
        x = dict(st); x.update(kw)
        x['out_vals'] = [row[:] for row in vals]
        x['ghosts'] = [(*ocell(*c), ICON_S, icons[c]) for c in GHOST_CELLS]
        sx, sy = ocell(1, 0); x['simple'] = (sx, sy, ICON_S, 0, icons[(1, 0)], 1, 0)
        return x
    out = []
    for f in range(s(0.6)):
        out.append(snap(caption=1 - ease(f / s(0.6))))
    st['caption'] = 0
    steps = [(0, 0), (0, 1), (1, 0), (1, 1)]; prev = None
    for (r, c) in steps:
        if prev is None:
            for f in range(s(0.5)):
                out.append(snap(box=(r, c, ease(f / s(0.5))), active=(r, c)))
        else:
            for f in range(s(0.8)):
                u = ease(f / s(0.8))
                out.append(snap(box=(lerp(prev[0], r, u), lerp(prev[1], c, u), 1), active=(r, c)))
        for f in range(s(0.5)):
            out.append(snap(box=(r, c, 1), active=(r, c), calc=((r, c), ease(f / s(0.5)))))
        for f in range(s(2.4)):
            out.append(snap(box=(r, c, 1), active=(r, c), calc=((r, c), 1)))
        start_icon = icons[(r, c)]
        for f in range(s(0.6)):
            u = ease(f / s(0.6)); vals[r][c] = u; icons[(r, c)] = start_icon * (1 - u)
            out.append(snap(box=(r, c, 1), active=(r, c), calc=((r, c), 1)))
        vals[r][c] = 1; icons[(r, c)] = 0
        for f in range(s(1.2)):
            out.append(snap(box=(r, c, 1), active=(r, c), calc=((r, c), 1)))
        for f in range(s(0.35)):
            out.append(snap(box=(r, c, 1), active=(r, c), calc=((r, c), 1 - ease(f / s(0.35)))))
        prev = (r, c)
    for f in range(s(0.5)):
        out.append(snap(box=(prev[0], prev[1], 1 - ease(f / s(0.5))), active=prev))
    for f in range(s(0.8)):
        out.append(snap(final=ease(f / s(0.8))))
    for f in range(s(3.0)):
        out.append(snap(final=1))
    return out

def states(clip):
    if clip == 1: return [clip1(i / FPS) for i in range(int(CLIP1_T * FPS) + 1)]
    if clip == 2: return [clip2(i / FPS) for i in range(int(CLIP2_T * FPS) + 1)]
    return clip3_states()

def render_bytes(st): return render(st).tobytes()

def encode(clip, path):
    sts = states(clip)
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18",
                          "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
                         stdin=subprocess.PIPE)
    with Pool(2) as pool:
        for b in pool.imap(render_bytes, sts, chunksize=4):
            p.stdin.write(b)
    p.stdin.close(); return p.wait(), len(sts)

if __name__ == "__main__":
    if sys.argv[1] == "preview":
        clip = int(sys.argv[2]); sts = states(clip)
        for k in sys.argv[3:]:
            i = int(k) if int(k) >= 0 else len(sts) + int(k)
            render(sts[i]).save(f"/home/claude/pv{clip}_{k}.png")
        print(len(sts) / FPS)
    else:
        clip = int(sys.argv[1]); print(encode(clip, sys.argv[2]))
