import math
from PIL import Image, ImageDraw, ImageFont

S = 2  # supersampling
W, H = 1920, 1080
F = "/usr/share/fonts/opentype/inter/"
NAVY = (27, 58, 75)
LINE = (30, 30, 30)
RF_FILL = (236, 178, 192)
CTR_FILL = (184, 226, 228)
LGS_FILLS = [(252, 226, 160), (251, 214, 150), (249, 202, 140)]
SIMPLE_FILL = (140, 186, 232)

# geometry (output pixels)
RF_R, CTR_R = 175, 58
RF = [(420, 730), (575, 570), (730, 410)]          # bottom-left -> top-right
LGS = [(1040, 330), (1240, 330), (1440, 330)]
SIMPLE = (1240, 820)
WIRE_Y = [90, 135, 180]                            # wire heights for RF[0], RF[1], RF[2]
LGS_FOR_RF = [2, 1, 0]                              # RF[0] -> right LGS, RF[2] -> left LGS


def sc(p):
    return (p[0] * S, p[1] * S)


def star_poly(cx, cy, r, spikes, spike_len, rot=0.0, sharp=3.0, n=360, jitter=None):
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        k = max(0.0, math.cos(spikes * (t - rot) / 2) ** 2) ** sharp
        rr = r + spike_len * k
        if jitter:
            rr *= 1 + jitter * math.sin(3 * t + rot)
        pts.append(((cx + rr * math.cos(t)) * S, (cy + rr * math.sin(t)) * S))
    return pts


def triangle(d, cx, cy, s, width):
    h = s * math.sqrt(3) / 2
    pts = [sc((cx, cy - 2 * h / 3)), sc((cx + s / 2, cy + h / 3)), sc((cx - s / 2, cy + h / 3))]
    d.polygon(pts, outline=LINE, width=width)


def plus(d, cx, cy, s, width):
    d.line([sc((cx - s, cy)), sc((cx + s, cy))], fill=LINE, width=width)
    d.line([sc((cx, cy - s)), sc((cx, cy + s))], fill=LINE, width=width)


def bezier(p0, p1, p2, p3, n=80):
    out = []
    for i in range(n + 1):
        t = i / n
        a = (1 - t) ** 3; b = 3 * (1 - t) ** 2 * t; c = 3 * (1 - t) * t ** 2; e = t ** 3
        out.append(sc((a * p0[0] + b * p1[0] + c * p2[0] + e * p3[0],
                       a * p0[1] + b * p1[1] + c * p2[1] + e * p3[1])))
    return out


def receptive_field(d, cx, cy, lw):
    r = RF_R
    d.ellipse([sc((cx - r, cy - r)), sc((cx + r, cy + r))], fill=RF_FILL, outline=LINE, width=lw)
    for ang, rad in [(200, 125), (250, 120), (300, 128), (350, 118), (40, 125), (95, 122), (145, 128)]:
        a = math.radians(ang)
        triangle(d, cx + rad * math.cos(a), cy + rad * math.sin(a), 30, lw)
    c = CTR_R
    d.ellipse([sc((cx - c, cy - c)), sc((cx + c, cy + c))], fill=CTR_FILL, outline=LINE, width=lw)
    for dx, dy in [(-22, -16), (18, -22), (-16, 20), (24, 14)]:
        plus(d, cx + dx, cy + dy, 9, lw)


from PIL import ImageFilter, ImageChops


def _branch(md, p0, p1, p2, p3, w0, w1, n=40):
    pts = []
    for i in range(n + 1):
        t = i / n
        a = (1 - t) ** 3; b = 3 * (1 - t) ** 2 * t; c = 3 * (1 - t) * t ** 2; e = t ** 3
        pts.append((a * p0[0] + b * p1[0] + c * p2[0] + e * p3[0], a * p0[1] + b * p1[1] + c * p2[1] + e * p3[1]))
    left, right = [], []
    for i, (x, y) in enumerate(pts):
        j0, j1 = max(0, i - 1), min(n, i + 1)
        dx, dy = pts[j1][0] - pts[j0][0], pts[j1][1] - pts[j0][1]
        L = math.hypot(dx, dy) or 1
        nx, ny = -dy / L, dx / L
        w = (w0 + (w1 - w0) * (i / n)) / 2
        left.append(sc((x + nx * w, y + ny * w))); right.append(sc((x - nx * w, y - ny * w)))
    md.polygon(left + right[::-1], fill=255)
    x, y = pts[-1]; r = w1 / 2
    md.ellipse([sc((x - r, y - r)), sc((x + r, y + r))], fill=255)


def simple_cell_mask(cx, cy, size):
    """Return (mask, origin) for a simple cell drawn around (cx, cy) in output px."""
    m = Image.new("L", (size[0] * S, size[1] * S), 0)
    md = ImageDraw.Draw(m)
    B = lambda *pts: [(cx + x, cy + y) for x, y in pts]
    # body
    body = [(cx + 78 * math.cos(t) * (1 + 0.06 * math.sin(3 * t)), cy + 64 * math.sin(t) * (1 + 0.05 * math.cos(2 * t)))
            for t in [2 * math.pi * i / 120 for i in range(120)]]
    md.polygon([sc(p) for p in body], fill=255)
    # apical dendrite (up)
    _branch(md, *B((0, -30), (4, -80), (-6, -120), (2, -165)), 44, 9)
    # left dendrites with forks
    _branch(md, *B((-40, -20), (-80, -30), (-105, -50), (-130, -75)), 30, 9)
    _branch(md, *B((-100, -45), (-112, -40), (-125, -35), (-140, -38)), 12, 7)
    _branch(md, *B((-45, 25), (-85, 35), (-110, 60), (-140, 72)), 30, 9)
    _branch(md, *B((-110, 58), (-115, 75), (-118, 88), (-120, 100)), 12, 7)
    # right dendrites with forks
    _branch(md, *B((40, -20), (80, -40), (105, -65), (120, -100)), 30, 9)
    _branch(md, *B((95, -55), (115, -55), (128, -58), (142, -55)), 12, 7)
    _branch(md, *B((45, 20), (85, 30), (115, 45), (150, 48)), 30, 9)
    _branch(md, *B((105, 40), (118, 55), (125, 68), (128, 82)), 12, 7)
    # axon (down)
    _branch(md, *B((0, 30), (8, 90), (-8, 140), (4, 195)), 32, 10)
    return m


def paste_simple_cell(im, sx, sy, fill=SIMPLE_FILL):
    m = simple_cell_mask(sx, sy, (im.width // S, im.height // S))
    outline = m.filter(ImageFilter.MaxFilter(7))
    im.paste((30, 30, 30), (0, 0), outline)
    im.paste(fill, (0, 0), m)


def draw_start():
    im = Image.new("RGB", (W * S, H * S), "white")
    d = ImageDraw.Draw(im)
    lw = 3 * S

    # wires from receptive-field centres up and over to the LGS cells (behind everything)
    for i, (cx, cy) in enumerate(RF):
        lx, ly = LGS[LGS_FOR_RF[i]]
        y = WIRE_Y[i]
        d.line([sc((cx, cy)), sc((cx, y)), sc((lx, y)), sc((lx, ly))], fill=LINE, width=lw, joint="curve")

    # receptive fields: back (top-right) first, front (bottom-left) last
    for cx, cy in reversed(RF):
        receptive_field(d, cx, cy, lw)
    # wires visible on top of fields (as in the original): redraw the vertical parts
    for i, (cx, cy) in enumerate(RF):
        d.line([sc((cx, cy - CTR_R)), sc((cx, WIRE_Y[i]))], fill=LINE, width=lw)

    # axons LGS -> simple cell (end inside the body, drawn before it)
    sx, sy = SIMPLE
    targets = [(sx - 4, sy - 100), (sx + 2, sy - 150), (sx + 6, sy - 100)]
    bends = [(0, 0), (40, -30), (0, 0)]
    for (lx, ly), (tx, ty), (b1, b2) in zip(LGS, targets, bends):
        d.line(bezier((lx, ly), (lx + b1, ly + 260), (tx + b2, ty - 260), (tx, ty)), fill=LINE, width=lw, joint="curve")

    # LGS cells
    for j, (lx, ly) in enumerate(LGS):
        d.polygon(star_poly(lx, ly, 30, 5, 34, rot=0.35 + 0.25 * j, sharp=2.2, jitter=0.05),
                  fill=LGS_FILLS[j], outline=LINE, width=lw)

    paste_simple_cell(im, sx, sy)

    out = im.resize((W, H), Image.LANCZOS)
    d2 = ImageDraw.Draw(out)
    f = ImageFont.truetype(F + "Inter-Medium.otf", 50)
    d2.text((1540, 330), "LGN Cells", font=f, fill=NAVY, anchor="lm")
    d2.text((1420, 820), "Simple Cell", font=f, fill=NAVY, anchor="lm")
    return out


if __name__ == "__main__":
    draw_start().save("/home/claude/Neural_Start.png")
