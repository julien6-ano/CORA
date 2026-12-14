"""Procedural 16x16 pixel-art tiles and sprites (RGBA uint8 numpy arrays).

Every terrain tile is drawn from a small hand-picked palette with a seeded
per-cell variation, so landscapes look hand-made without repeating patterns.
Neighbour-aware tiles (roads, water shores, bridges, field borders) receive a
4-bit mask of same-kind neighbours (N, S, W, E).
"""
import numpy as np

TS = 16


def C(h, a=255):
    h = h.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a], np.uint8)


def canvas(w=TS, h=TS):
    return np.zeros((h, w, 4), np.uint8)


def fill(img, col):
    img[...] = col
    return img


def px(img, x, y, col):
    if 0 <= y < img.shape[0] and 0 <= x < img.shape[1]:
        img[y, x] = col


def rect(img, x0, y0, x1, y1, col):
    """Inclusive rectangle, clipped."""
    img[max(y0, 0):max(y1 + 1, 0), max(x0, 0):max(x1 + 1, 0)] = col


def dither(img, rng, cols_probs):
    h, w = img.shape[:2]
    r = rng.random((h, w))
    acc = 0.0
    for col, p in cols_probs:
        m = (r >= acc) & (r < acc + p)
        img[m] = col
        acc += p
    return img


def blit(dst, src, x, y):
    """Alpha-composites src onto dst at (x, y), clipped. Both RGBA uint8."""
    h, w = src.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, dst.shape[1]), min(y + h, dst.shape[0])
    if x0 >= x1 or y0 >= y1:
        return dst
    s = src[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)
    d = dst[y0:y1, x0:x1].astype(np.float32)
    a = s[..., 3:4] / 255.0
    d[..., :3] = s[..., :3] * a + d[..., :3] * (1 - a)
    d[..., 3:4] = np.maximum(d[..., 3:4], s[..., 3:4])
    dst[y0:y1, x0:x1] = d.astype(np.uint8)
    return dst


def from_art(rows, pal):
    h, w = len(rows), max(len(r) for r in rows)
    img = canvas(w, h)
    for y, r in enumerate(rows):
        for x, ch in enumerate(r):
            if ch in pal:
                img[y, x] = pal[ch]
    return img


def flip(img):
    return img[:, ::-1].copy()


# --------------------------------------------------------------- palettes
GRASS = [C("#5c9d3b"), C("#68ab45"), C("#4f8c33"), C("#3e7a2a"), C("#7cc257")]
FLOWERS = [C("#f2d94e"), C("#f6f1e6"), C("#e86fa6"), C("#9fc3ff")]
FOREST_GROUND = [C("#3a6c2b"), C("#335f25"), C("#447a33")]
CHAR = [C("#2d2825"), C("#38322e"), C("#231f1c"), C("#6b6560"), C("#4a433e")]

BROADLEAF = ["..xxxx...", ".xMMMMxx.", "xMLLMMMMx", "xLHLMMMDx", "xMLMMMMDx",
             "xMMMMMDDx", ".xMMDDDx.", "..xxtxx..", "....t....", "....t...."]
BROADLEAF_PAL = {"x": C("#1b4020"), "D": C("#24582a"), "M": C("#2f7a34"), "L": C("#49a046"),
                 "H": C("#6cc35a"), "t": C("#5a3a22")}
PINE = ["...x...", "..xLx..", "..xMx..", ".xLMMx.", ".xLMDx.", "xLMMMDx", ".xxMDx.",
        ".xLMDx.", "xLMMMDx", "xxxxxxx", "...t...", "...t..."]
PINE_PAL = {"x": C("#173a22"), "D": C("#1f5530"), "M": C("#2a6e3b"), "L": C("#3f8f4a"), "t": C("#5a3a22")}
DEAD_TREE = ["x...x", ".x.x.", "..x.x", "x.x..", ".xx..", "..x..", "..x..", "..x..", ".xxx."]
DEAD_PAL = {"x": C("#16110e")}


def grass(rng, base=None):
    img = fill(canvas(), GRASS[0] if base is None else base)
    dither(img, rng, [(GRASS[1], 0.16), (GRASS[2], 0.12)])
    for _ in range(rng.integers(2, 5)):
        x, y = rng.integers(1, 14), rng.integers(2, 15)
        px(img, x, y, GRASS[3]); px(img, x + 2, y, GRASS[3]); px(img, x + 1, y - 1, GRASS[4])
    if rng.random() < 0.35:
        col = FLOWERS[rng.integers(len(FLOWERS))]
        for _ in range(rng.integers(1, 3)):
            px(img, rng.integers(1, 15), rng.integers(1, 15), col)
    return img


def forest(rng):
    img = fill(canvas(), FOREST_GROUND[0])
    dither(img, rng, [(FOREST_GROUND[1], 0.2), (FOREST_GROUND[2], 0.15)])
    layouts = [[(0, 0), (7, 1), (3, 6)], [(1, 1), (8, 0), (5, 6)], [(0, 4), (6, 0), (8, 6)], [(2, 0), (0, 6), (8, 5)]]
    spots = sorted(layouts[rng.integers(len(layouts))], key=lambda p: p[1])
    shadow = C("#1e3d17", 140)
    for x, y in spots:
        x += int(rng.integers(-1, 2))
        pine = rng.random() < 0.45
        sprite = from_art(PINE if pine else BROADLEAF, PINE_PAL if pine else BROADLEAF_PAL)
        if rng.random() < 0.5:
            sprite = flip(sprite)
        sh = canvas(sprite.shape[1], 3)
        sh[1:, 1:-1] = shadow
        blit(img, sh, x + 1, y + sprite.shape[0] - 2)
        blit(img, sprite, x, y)
    return img


def hill(rng):
    img = grass(rng, C("#84a344"))
    dither(img, rng, [(C("#91ad4c"), 0.15), (C("#76933c"), 0.1)])
    cx, cy, rx, ry = 7.5 + rng.integers(-1, 2), 10.0, 7.2, 5.6
    out, dark, mid, light, top = C("#4f6a2b"), C("#6c8a38"), C("#8eac4a"), C("#a9c45c"), C("#c3d872")
    for y in range(TS):
        for x in range(TS):
            d = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
            if d <= 1.0 and y <= 15:
                shade = (x - cx) / rx * 0.6 + (y - cy) / ry * 0.8
                col = top if shade < -0.6 else light if shade < -0.15 else mid if shade < 0.35 else dark
                img[y, x] = out if d > 0.82 and (y > cy - 1 or x > cx) else col
    for _ in range(rng.integers(1, 3)):
        bx, by = rng.integers(3, 12), rng.integers(8, 13)
        rect(img, bx, by, bx + 1, by, C("#3f6326")); px(img, bx, by - 1, C("#5f8a32"))
    return img


def mountain(rng):
    """Rocky ground under the peaks (peaks are overlaid by :func:`peak`)."""
    img = fill(canvas(), C("#7f7a70"))
    dither(img, rng, [(C("#736e65"), 0.2), (C("#8d877c"), 0.15)])
    for _ in range(3):
        rx, ry = rng.integers(1, 14), rng.integers(1, 15)
        px(img, rx, ry, C("#4f4b44")); px(img, rx + 1, ry, C("#a29c90"))
    return img


def peak(rng, w=26, h=24):
    """A free-standing 3/4-view peak with lit / shaded faces and a snow cap."""
    img = canvas(w, h)
    ax = int(rng.integers(w // 2 - 3, w // 2 + 3))
    ay = int(rng.integers(0, 5))
    out, lit, lit2, shade, shade2 = C("#3e3a34"), C("#b8b1a5"), C("#a19a8e"), C("#6a645a"), C("#5a554c")
    snow, snow_sh = C("#f5f7fb"), C("#bfcadb")
    snow_line = ay + int(rng.integers(5, 8))
    for y in range(ay, h):
        t = (y - ay) / (h - 1 - ay)
        left, right = ax - t * (ax + 0.5), ax + t * (w - 0.5 - ax)
        for x in range(w):
            if left <= x <= right:
                jag = (x * 5 + y * 3) % 4 == 0
                sn = y < snow_line + (1 if jag else 0) - abs(x - ax) // 4
                if x < ax:
                    col = snow if sn else (lit2 if jag else lit)
                elif x == ax:
                    col = snow_sh if sn else shade2
                else:
                    col = snow_sh if sn else (shade2 if jag else shade)
                if x - left < 1 or right - x < 1:
                    col = out
                img[y, x] = col
    for k in range(3):  # crevices on the lit face
        cy = int(rng.integers(snow_line + 1, h - 3))
        cx = int(ax - (cy - ay) / (h - 1 - ay) * ax * rng.uniform(0.2, 0.7))
        px(img, cx, cy, shade2); px(img, cx + 1, cy + 1, shade2)
    return img


ROOFS = [(C("#c0392b"), C("#e0574a"), C("#8a2318")), (C("#2f6f9f"), C("#4a8fc0"), C("#1f4a6a")),
         (C("#c96a22"), C("#e48a43"), C("#8a4614")), (C("#6d4c8f"), C("#8d6db0"), C("#46305e"))]


def house(rng):
    img = grass(rng)
    mid, light, dark = ROOFS[rng.integers(len(ROOFS))]
    wall, wall_sh, outl = C("#eddcb8"), C("#cbb489"), C("#5b4430")
    win, frame, door = C("#9fd8f0"), C("#3a2a1a"), C("#7a4a26")
    rect(img, 3, 15, 14, 15, C("#2e4d1f", 150))  # ground shadow
    rect(img, 2, 7, 13, 14, outl)
    rect(img, 3, 8, 12, 14, wall)
    rect(img, 10, 8, 12, 14, wall_sh)
    for wx in (4, 10):
        rect(img, wx, 9, wx + 1, 10, win); px(img, wx, 9, C("#e8f8ff"))
        rect(img, wx - 1, 11, wx + 2, 11, frame)
    rect(img, 7, 11, 8, 14, door); px(img, 8, 12, C("#e2b04a"))
    # roof with tile rows, gable highlight and dark eave
    for y in range(2, 8):
        inset = max(0, 3 - (y - 2))
        rect(img, 1 + inset, y, 14 - inset, y, mid if y % 2 else light)
    rect(img, 1, 7, 14, 7, dark)
    rect(img, 4, 2, 11, 2, light)
    rect(img, 11, 0, 12, 2, C("#8a4a3a")); px(img, 11, 0, C("#a85c48"))
    if rng.random() < 0.5:
        img = flip(img)
    return img


def crop(rng, nb):
    img = fill(canvas(), C("#d9b94a"))
    row, head, dark = C("#b8952e"), C("#f2d878"), C("#a07e24")
    off = rng.integers(0, 3)
    for x in range(TS):
        if (x + off) % 3 == 0:
            img[:, x] = row
    m = rng.random((TS, TS)) < 0.18
    img[m] = head
    _border(img, nb, dark)
    return img


def irrigated(rng, nb):
    img = fill(canvas(), C("#6a4c2c"))
    dither(img, rng, [(C("#5e4226"), 0.2)])
    leaf, hi, lo = C("#4caf50"), C("#8bd16a"), C("#2e7d32")
    off = int(rng.integers(0, 2))
    for y in range(1 + off, TS - 1, 4):
        for x in range(1, TS - 1, 4):
            rect(img, x, y, x + 1, y + 1, leaf); px(img, x, y, hi); px(img, x + 1, y + 1, lo)
            px(img, x + 2, y + 1, lo)
    if rng.random() < 0.5:
        rect(img, 0, 7 + off, 15, 7 + off, C("#3d9ae0"));
        for x in range(0, TS, 3):
            px(img, x, 7 + off, C("#a6e0ff"))
    _border(img, nb, C("#4a3420"))
    return img


def dirt(rng):
    img = fill(canvas(), C("#9a7448"))
    dither(img, rng, [(C("#8a6640"), 0.18), (C("#a8825a"), 0.14)])
    for _ in range(rng.integers(2, 5)):
        x, y = rng.integers(1, 14), rng.integers(1, 14)
        px(img, x, y, C("#c7a77c")); px(img, x + 1, y + 1, C("#6e5232"))
    if rng.random() < 0.5:
        x, y = rng.integers(2, 10), rng.integers(3, 12)
        for k in range(4):
            px(img, x + k, y + (k % 2), C("#6e5232"))
    return img


def sand(rng):
    img = fill(canvas(), C("#e6cf94"))
    dither(img, rng, [(C("#d9bf80"), 0.15), (C("#f0dcaa"), 0.15)])
    for _ in range(2):
        x, y = rng.integers(0, 10), rng.integers(2, 14)
        for k in range(5):
            px(img, x + k, y - (k in (1, 2, 3)), C("#cdb070"))
    if rng.random() < 0.3:
        px(img, rng.integers(2, 14), rng.integers(2, 14), C("#fbf4e6"))
    return img


WATER = [C("#2e6fc0"), C("#2a64ae"), C("#3479cc"), C("#7cc4ff"), C("#d4eeff")]


def water(rng, nb, phase=0):
    img = fill(canvas(), WATER[0])
    dither(img, rng, [(WATER[1], 0.15), (WATER[2], 0.12)])
    seeds = rng.integers(0, TS, (3, 2))
    for sx, sy in seeds:
        x = (sx + phase) % TS
        px(img, x, sy, WATER[3]); px(img, (x + 1) % TS, sy - 1 if sy else sy, WATER[3]); px(img, (x + 2) % TS, sy, WATER[3])
    n, s, w, e = nb
    if not n: rect(img, 0, 0, 15, 0, WATER[4]); rect(img, 0, 1, 15, 1, WATER[3])
    if not s: rect(img, 0, 15, 15, 15, WATER[4])
    if not w: rect(img, 0, 0, 0, 15, WATER[4])
    if not e: rect(img, 15, 0, 15, 15, WATER[4])
    return img


ASPHALT = [C("#4b4d55"), C("#45474e"), C("#53555d")]


def road(rng, nb, bridge=None, phase=0):
    """nb: same-type neighbours (N,S,W,E). bridge: 'v' / 'h' / None."""
    n, s, w, e = nb
    if bridge:
        img = water(rng, (True, True, True, True), phase)
        deck = canvas()
        fill(deck, ASPHALT[0])
        rail, post = C("#d8d8d8"), C("#6a6a6a")
        if bridge == "v":
            deck[:, :2] = 0; deck[:, 14:] = 0
            deck[:, 2] = rail; deck[:, 13] = rail
            deck[::4, 2] = post; deck[::4, 13] = post
            n = s = True; w = e = False
        else:
            deck[:2] = 0; deck[14:] = 0
            deck[2] = rail; deck[13] = rail
            deck[2, ::4] = post; deck[13, ::4] = post
            w = e = True; n = s = False
        blit(img, deck, 0, 0)
    else:
        img = fill(canvas(), ASPHALT[0])
        dither(img, rng, [(ASPHALT[1], 0.15), (ASPHALT[2], 0.12)])
        curb = C("#8d8f96")
        if not n: rect(img, 0, 0, 15, 0, curb)
        if not s: rect(img, 0, 15, 15, 15, curb)
        if not w: rect(img, 0, 0, 0, 15, curb)
        if not e: rect(img, 15, 0, 15, 15, curb)
    line = C("#f2d24b")
    links = sum((n, s, w, e))
    if links <= 2 or bridge:
        for y in range(0, 8):
            if n and y % 4 < 2: rect(img, 7, y, 8, y, line)
            if s and y % 4 < 2: rect(img, 7, 15 - y, 8, 15 - y, line)
        for x in range(0, 8):
            if w and x % 4 < 2: rect(img, x, 7, x, 8, line)
            if e and x % 4 < 2: rect(img, 15 - x, 7, 15 - x, 8, line)
    return img


def base_tile(rng):
    img = fill(canvas(), C("#a7abb0"))
    dither(img, rng, [(C("#9da1a6"), 0.2)])
    rect(img, 0, 0, 15, 0, C("#d33a2c")); rect(img, 0, 15, 15, 15, C("#d33a2c"))
    rect(img, 0, 0, 0, 15, C("#d33a2c")); rect(img, 15, 0, 15, 15, C("#d33a2c"))
    for k in range(0, 16, 4):
        rect(img, k, 0, k + 1, 0, C("#f4f4f4")); rect(img, k + 2, 15, k + 3, 15, C("#f4f4f4"))
    yel = C("#f2c230")
    for y in range(TS):
        for x in range(TS):
            d = np.hypot(x - 7.5, y - 7.5)
            if 5.3 <= d <= 6.5:
                img[y, x] = yel
    white = C("#f6f6f6")
    rect(img, 5, 4, 6, 11, white); rect(img, 9, 4, 10, 11, white); rect(img, 7, 7, 8, 8, white)
    return img


def _border(img, nb, col):
    n, s, w, e = nb
    if not n: img[0, :] = col
    if not w: img[:, 0] = col


# ------------------------------------------------------------ burnt tiles
def charred(rng):
    img = fill(canvas(), CHAR[0])
    dither(img, rng, [(CHAR[1], 0.2), (CHAR[2], 0.15), (CHAR[3], 0.05)])
    return img


def char_swap(tile, rng):
    """Turns any tile into its charred version (luminance -> charcoal ramp)."""
    lum = tile[..., :3].astype(np.float32) @ np.array([0.3, 0.55, 0.15])
    out = tile.copy()
    v = (lum / 255.0) ** 1.2
    out[..., 0] = 26 + v * 70
    out[..., 1] = 22 + v * 60
    out[..., 2] = 20 + v * 52
    m = rng.random((TS, TS)) < 0.06
    out[m] = CHAR[3]
    return out


def burnt_forest(rng):
    img = charred(rng)
    for x in (rng.integers(0, 4), rng.integers(6, 9), rng.integers(10, 12)):
        y = int(rng.integers(3, 7))
        blit(img, from_art(DEAD_TREE, DEAD_PAL), int(x), y)
    return img


def burnt_house(rng):
    img = charred(rng)
    dark, mid, hole = C("#3c3633"), C("#57504a"), C("#141110")
    rect(img, 2, 7, 13, 14, dark)
    rect(img, 3, 9, 12, 14, C("#241f1c"))
    for x in range(2, 14):
        top = 7 - (x * 5 % 3)
        rect(img, x, top, x, 8, mid)
    for wx in (4, 10):
        rect(img, wx, 9, wx + 1, 10, hole)
    for k in range(5):
        px(img, 3 + 2 * k, 5 + k % 2, hole); px(img, 4 + 2 * k, 6 - k % 2, hole)
    return img


# ------------------------------------------------------------ fire & fx
FIRE = [C("#fff6b0"), C("#ffd23f"), C("#ff8c1a"), C("#e8361c"), C("#9b1d12")]


def flame(intensity, frame, seed):
    """Animated flames for one burning cell: 16 wide, 28 tall (bottom 16 = the cell)."""
    img = canvas(TS, 28)
    rng = np.random.default_rng(seed * 7919 + frame)
    n = {1: 2, 2: 3, 3: 5}[int(intensity)]
    hmax = {1: 7, 2: 12, 3: 20}[int(intensity)]
    w0 = {1: 3.0, 2: 4.0, 3: 5.0}[int(intensity)]
    xs = np.linspace(3, 12, n) + rng.uniform(-1.2, 1.2, n)
    order = np.argsort(rng.random(n))
    for i in order:
        hgt = hmax * rng.uniform(0.65, 1.0)
        base_y = 26 - rng.integers(0, 4 if intensity > 1 else 6)
        for k in range(int(hgt)):
            t = k / hgt
            half = w0 / 2 * (1 - t ** 1.4) + 0.4
            sway = np.sin(k * 0.6 + frame * 1.9 + seed + i) * t * 1.6
            cx = xs[i] + sway
            y = int(base_y - k)
            for x in range(int(np.floor(cx - half)), int(np.ceil(cx + half)) + 1):
                if not (0 <= x < TS and 0 <= y < 28):
                    continue
                r = abs(x - cx) / max(half, 0.5)
                if r > 1.05:
                    continue
                col = FIRE[0] if (r < 0.35 and t < 0.45) else FIRE[1] if (r < 0.6 and t < 0.7) else FIRE[2] if t < 0.85 else FIRE[3]
                if r > 0.85 and t > 0.3:
                    col = FIRE[3]
                img[y, x] = col
    for _ in range(int(intensity) + 1):  # sparks
        sx, sy = rng.integers(1, 15), rng.integers(max(0, 26 - hmax - 6), 26 - hmax // 2)
        px(img, int(sx), int(sy), FIRE[1] if rng.random() < 0.5 else FIRE[2])
    for x in range(1, 15):  # glowing embers at the base
        if rng.random() < 0.5 + 0.15 * intensity:
            px(img, x, 27, FIRE[2] if rng.random() < 0.6 else FIRE[1])
    return img


def puff(r, col, alpha):
    d = 2 * r + 1
    img = canvas(d, d)
    yy, xx = np.mgrid[0:d, 0:d]
    dist = np.hypot(xx - r, yy - r)
    m = dist <= r + 0.2
    img[m] = col[:3].tolist() + [alpha]
    hl = m & (xx < r) & (yy < r) & (dist > r * 0.35)
    img[hl, :3] = np.minimum(255, col[:3].astype(int) + 30)
    return img


POI_ART = ["..xxxxx..", ".xRRRRRx.", "xRRRWRRRx", "xRRWWWRRx", "xRRRWRRRx", ".xRRRRRx.",
           "..xRRRx..", "...xRx...", "...xRx...", "....x...."]
POI_PAL = {"x": C("#2a0610"), "R": C("#ff2d55"), "W": C("#ffffff")}


def poi_sprite():
    return from_art(POI_ART, POI_PAL)


AGENT_COLORS = ["#3de0ff", "#b4ff3d", "#ff5cf0", "#ffe23d", "#ff9f3d", "#ffffff", "#8a96ff", "#3dffb0"]


def drone_sprite(color, frame, dead=False):
    img = canvas(15, 15)
    arm, body, body_hi, out = C("#263238"), C("#455a64"), C("#78909c"), C("#11171b")
    if dead:
        arm, body, body_hi = C("#3a3a3a"), C("#4e4e4e"), C("#6a6a6a")
    for k in range(5):  # diagonal arms
        for (x, y) in ((2 + k, 2 + k), (12 - k, 2 + k), (2 + k, 12 - k), (12 - k, 12 - k)):
            if not (dead and x > 9 and y < 5):
                px(img, x, y, arm)
    for cx, cy in ((2, 2), (12, 2), (2, 12), (12, 12)):
        if dead and cx == 12 and cy == 2:
            continue
        disc = C("#cfd8dc", 110)
        for y in range(cy - 2, cy + 3):
            for x in range(cx - 2, cx + 3):
                if (x - cx) ** 2 + (y - cy) ** 2 <= 5:
                    px(img, x, y, disc)
        blade = C("#f5f7f8")
        if dead:
            px(img, cx, cy, C("#8a8a8a"))
        elif frame % 2 == 0:
            for d in (-2, -1, 1, 2): px(img, cx + d, cy, blade)
        else:
            for d in (-2, -1, 1, 2): px(img, cx, cy + d, blade)
        px(img, cx, cy, out)
    rect(img, 5, 5, 9, 9, out); rect(img, 6, 6, 8, 8, body); px(img, 6, 6, body_hi)
    led = C(color) if not dead else C("#ff3b30") if frame % 2 else C("#5a1a16")
    px(img, 7, 7, led); px(img, 7, 5, led); px(img, 7, 9, led); px(img, 5, 7, led); px(img, 9, 7, led)
    return img


def shadow_of(sprite, alpha=80):
    sh = np.zeros_like(sprite)
    sh[sprite[..., 3] > 0] = [10, 20, 10, alpha]
    return sh


TRUCK = [".......bR.......", "..lklklklkl.....", ".RRRRRRRRRRccc..", ".RRRRRRRRRRcwwc.",
         ".RDRRRDRRRRcwwwc", ".WWWWWWWWWWWWWWc", ".RRRRRRRRRRRRRRR", ".RgRRRRgRRRRRRgR",
         ".ddddddddddddddd", "..kKk......kKk..", "...k........k..."]


def truck_sprite(frame, facing_right=True):
    lights = (C("#2f7bff"), C("#ff2d2d")) if frame % 2 else (C("#ff2d2d"), C("#2f7bff"))
    pal = {"R": C("#d32f2f"), "D": C("#a61f1f"), "W": C("#f4f4f4"), "c": C("#7a1414"), "w": C("#a8e0ff"),
           "l": C("#b9c0c7"), "k": C("#1a1a1a"), "K": C("#9a9a9a"), "g": C("#ffd23f"), "d": C("#6e1212"),
           "b": lights[0]}
    img = from_art(TRUCK, pal)
    img[0, 8] = lights[1]
    return img if facing_right else flip(img)


def bar(width, frac, col_full, col_bg=C("#151a24")):
    img = canvas(width + 2, 4)
    img[...] = C("#05070a")
    img[1:3, 1:width + 1] = col_bg
    n = int(round(np.clip(frac, 0, 1) * width))
    img[1:3, 1:1 + n] = col_full
    img[1, 1:1 + n] = np.minimum(255, col_full.astype(int) + 50).astype(np.uint8)
    return img
