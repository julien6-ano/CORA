"""Retro pixel-art renderer for Brasier states (numpy/PIL, outside of JIT).

Layer order: terrain (animated water) -> burnt / charring -> wet tint -> fire
glow -> flames -> smoke -> fog over cells the team does not see right now ->
POI pins -> fire engines and water jets -> drone sensor brackets, shadows and
drones -> HUD (status, agents, legend). The whole frame is drawn at 1 pixel
per art pixel and upscaled with nearest-neighbour for crisp pixels.
"""
import numpy as np

from brasier import terrain as T
from brasier.env import COMPASS, COMPASS_NAMES
from brasier.render import sprites as S
from brasier.render.font import draw_text, text_width

TS = S.TS
HUD_W = 236
BG = np.array([16, 19, 30], np.uint8)
PANEL = np.array([22, 26, 41], np.uint8)
EDGE = np.array([52, 60, 92], np.uint8)
TITLE = (255, 183, 71)
TEXT = (226, 230, 240)
DIM = (140, 150, 175)
RED = (255, 92, 92)
GREEN = (120, 230, 120)


def _crew_label(m, n_sectors):
    return "ROAM (STATION)" if m >= n_sectors else f"ZONE {m + 1}"


def _np(state):
    import jax
    return jax.tree.map(np.asarray, jax.device_get(state))


class Renderer:
    def __init__(self, env, scale=2, fog=True, hud=True, show_views=True):
        self.env, self.scale, self.fog, self.hud, self.show_views = env, scale, fog, hud, show_views
        self._key = None

    # ------------------------------------------------------------ static
    def _rng(self, y, x, salt=0):
        return np.random.default_rng(((y * 7919 + x) * 104729 + salt * 31 + self._seed) % (2 ** 32))

    def _build(self, ter):
        h, w = ter.shape
        self._seed = int(np.sum(ter * np.arange(ter.size).reshape(ter.shape)) % 100003)
        water_like = ter == T.WATER
        road_like = (ter == T.ROAD) | (ter == T.BASE)
        pad = lambda m: np.pad(m, 1, constant_values=True)
        bridges = {}
        for y, x in zip(*np.nonzero(ter == T.ROAD)):
            wl = pad(water_like)
            W, E, N, Sx = wl[y + 1, x], wl[y + 1, x + 2], wl[y, x + 1], wl[y + 2, x + 1]
            inside = lambda yy, xx: 0 <= yy < h and 0 <= xx < w
            if W and E and inside(y, x - 1) and inside(y, x + 1):
                bridges[(y, x)] = "v"
            elif N and Sx and inside(y - 1, x) and inside(y + 1, x):
                bridges[(y, x)] = "h"
        water_nb = water_like.copy()
        for (y, x) in bridges:
            water_nb[y, x] = True

        def nb(mask, y, x):
            m = pad(mask)
            return (bool(m[y, x + 1]), bool(m[y + 2, x + 1]), bool(m[y + 1, x]), bool(m[y + 1, x + 2]))

        phases = []
        tiles = {}
        for phase in range(4):
            img = np.zeros((h * TS, w * TS, 4), np.uint8)
            for y in range(h):
                for x in range(w):
                    t = int(ter[y, x])
                    animated = t == T.WATER or (y, x) in bridges
                    if phase and not animated:
                        tile = tiles[(y, x)]
                    else:
                        rng = self._rng(y, x)
                        if t == T.PLAIN: tile = S.grass(rng)
                        elif t == T.FOREST: tile = S.forest(rng)
                        elif t == T.HILL: tile = S.hill(rng)
                        elif t == T.MOUNTAIN: tile = S.mountain(rng)
                        elif t == T.HOUSE: tile = S.house(rng)
                        elif t == T.CROP: tile = S.crop(rng, nb(ter == T.CROP, y, x))
                        elif t == T.IRRIGATED: tile = S.irrigated(rng, nb(ter == T.IRRIGATED, y, x))
                        elif t == T.DIRT: tile = S.dirt(rng)
                        elif t == T.WATER: tile = S.water(rng, nb(water_nb, y, x), phase * 2)
                        elif t == T.ROAD: tile = S.road(rng, nb(road_like, y, x), bridges.get((y, x)), phase * 2)
                        elif t == T.SAND: tile = S.sand(rng)
                        else: tile = S.base_tile(rng)
                        if phase == 0:
                            tiles[(y, x)] = tile
                    img[y * TS:(y + 1) * TS, x * TS:(x + 1) * TS] = tile
            # mountain ranges: overlapping peaks, back to front
            if phase == 0:
                layer = np.zeros_like(img)
                for y, x in zip(*np.nonzero(ter == T.MOUNTAIN)):
                    S.blit(layer, S.peak(self._rng(y, x, 9)), x * TS - 5, y * TS - 8)
                mnt = ter == T.MOUNTAIN
                allowed = mnt | np.vstack([mnt[1:], np.zeros((1, w), bool)])  # bleed upward only
                layer[~np.kron(allowed, np.ones((TS, TS), bool))] = 0
                self._peaks = layer
            S.blit(img, self._peaks, 0, 0)
            phases.append(img[..., :3].copy())
        self._phases = phases
        self._tiles = tiles
        self._charred = {}

    def _char_tile(self, ter, y, x):
        if (y, x) not in self._charred:
            rng = self._rng(y, x, 5)
            t = int(ter[y, x])
            if t == T.FOREST: tile = S.burnt_forest(rng)
            elif t == T.HOUSE: tile = S.burnt_house(rng)
            else: tile = S.char_swap(self._tiles[(y, x)], rng)
            self._charred[(y, x)] = tile[..., :3].astype(np.float32)
        return self._charred[(y, x)]

    # ------------------------------------------------------------- frame
    def render(self, state, prev=None, alpha=1.0, frame=None):
        """Returns an RGB uint8 image of `state` (agents interpolated from `prev`)."""
        s = _np(state)
        p = _np(prev) if prev is not None else s
        ter = s.terrain
        key = ter.tobytes()
        if key != self._key:
            self._build(ter)
            self._key = key
        h, w = ter.shape
        frame = int(s.step) * 2 + int(alpha * 2) if frame is None else frame
        img = self._phases[(frame // 2) % 4].astype(np.float32)

        consumed = np.where(s.fuel0 > 0, 1 - s.fuel / np.maximum(s.fuel0, 1e-6), 0)
        burning = s.intensity > 0
        for y, x in zip(*np.nonzero((consumed > 0) | s.burnt)):
            k = 1.0 if s.burnt[y, x] else min(1.0, consumed[y, x] * 1.3)
            sl = np.s_[y * TS:(y + 1) * TS, x * TS:(x + 1) * TS]
            img[sl] = img[sl] * (1 - k) + self._char_tile(ter, y, x) * k
            if s.burnt[y, x] and (y * 13 + x * 7 + frame // 3) % 9 == 0:  # dying embers
                img[y * TS + 9 + (x % 4), x * TS + 4 + (y % 7)] = (255, 90, 30)

        for y, x in zip(*np.nonzero(s.wet > 0)):
            sl = np.s_[y * TS:(y + 1) * TS, x * TS:(x + 1) * TS]
            img[sl] = img[sl] * 0.72 + np.array([60, 140, 230]) * 0.28
            rng = np.random.default_rng(y * 31 + x + frame)
            for _ in range(3):
                img[y * TS + rng.integers(1, 15), x * TS + rng.integers(1, 15)] = (200, 235, 255)

        # warm glow around fires
        if burning.any():
            light = np.pad(s.intensity / 3.0, 1)
            light = sum(np.roll(np.roll(light, dy, 0), dx, 1) * (1.0 if dy == dx == 0 else 0.45)
                        for dy in (-1, 0, 1) for dx in (-1, 0, 1))[1:-1, 1:-1]
            light = np.clip(light, 0, 2.2)
            up = np.kron(light, np.ones((TS, TS)))
            flick = 0.9 + 0.1 * np.sin(frame * 1.3)
            img += up[..., None] * np.array([70, 30, 5]) * flick

        rgba = np.concatenate([np.clip(img, 0, 255).astype(np.uint8), np.full((h * TS, w * TS, 1), 255, np.uint8)], -1)
        for y, x in sorted(zip(*np.nonzero(burning))):
            S.blit(rgba, S.flame(s.intensity[y, x], frame, y * 131 + x), x * TS, y * TS - 12)

        # smoke drifting downwind
        wv = COMPASS[int(s.wind_dir)][::-1].astype(np.float32)  # (dx, dy)
        for y, x in zip(*np.nonzero(s.intensity >= 2)):
            for k in range(2):
                t = ((frame + k * 7 + (y * 5 + x * 3)) % 14) / 14.0
                r = 3 + int(t * 5)
                cx = x * TS + 8 + wv[0] * t * 26 + np.sin(t * 6 + k) * 2
                cy = y * TS - 6 + wv[1] * t * 26 - t * 12
                col = S.C("#a7a29c") if k else S.C("#7f7a75")
                S.blit(rgba, S.puff(r, col, int(170 * (1 - t) ** 0.7)), int(cx) - r, int(cy) - r)

        if self.fog:
            fog = np.kron(~s.visible, np.ones((TS, TS), bool))
            px = rgba[..., :3].astype(np.float32)
            yy, xx = np.mgrid[0:px.shape[0], 0:px.shape[1]]
            hatch = ((xx + yy) % 6 == 0)
            px[fog] = px[fog] * 0.55 + np.array([24, 30, 60]) * 0.3
            px[fog & hatch] *= 0.8
            rgba[..., :3] = px.astype(np.uint8)

        # POIs
        pin = S.poi_sprite()
        for y, x in zip(*np.nonzero(s.poi_age >= 0)):
            r = 3 + (frame % 4)
            ring = np.zeros((2 * r + 3, 2 * r * 2 + 3, 4), np.uint8)
            yy, xx = np.mgrid[0:ring.shape[0], 0:ring.shape[1]]
            d = ((xx - r * 2 - 1) / (2 * r)) ** 2 + ((yy - r - 1) / (r * 0.6)) ** 2
            ring[(d > 0.75) & (d < 1.15)] = [255, 45, 85, 200 - 30 * (frame % 4)]
            S.blit(rgba, ring, x * TS + 8 - r * 2 - 1, y * TS + 13 - r - 1)
            bob = (frame // 2) % 2
            S.blit(rgba, pin, x * TS + 4, y * TS - 2 - bob)

        lerp = lambda a, b: a + (b - a) * alpha
        # fire engines and water jets
        for j in range(len(s.ff_pos)):
            py, pxx = lerp(p.ff_pos[j].astype(float), s.ff_pos[j].astype(float))
            right = int(s.ff_heading[j]) != 3
            truck = S.truck_sprite(frame + j, right)
            X, Y = int(pxx * TS), int(py * TS) + 4
            S.blit(rgba, S.shadow_of(truck, 90), X + 1, Y + 2)
            S.blit(rgba, truck, X, Y)
            S.blit(rgba, S.bar(12, s.ff_water[j] / s.ff_capacity[j], S.C("#3da5ff")), X + 1, Y - 5)
            S.blit(rgba, _tag(f"{j + 1}", (255, 255, 255)), X - 3, Y - 2)
            if s.ff_spray[j][0] >= 0:
                self._jet(rgba, (X + 8, Y + 2), (s.ff_spray[j][1] * TS + 8, s.ff_spray[j][0] * TS + 9), frame)

        # drones: sensor brackets, shadows, bodies, batteries
        r = self.env.config.drone_view
        for i in range(len(s.drone_pos)):
            col = S.C(S.AGENT_COLORS[i % len(S.AGENT_COLORS)])
            py, pxx = lerp(p.drone_pos[i].astype(float), s.drone_pos[i].astype(float))
            X, Y = int(pxx * TS), int(py * TS)
            alive = bool(s.drone_alive[i])
            if alive and self.show_views:
                _brackets(rgba, X - r * TS, Y - r * TS, X + (r + 1) * TS - 1, Y + (r + 1) * TS - 1, col)
            spr = S.drone_sprite(S.AGENT_COLORS[i % len(S.AGENT_COLORS)], frame + i, dead=not alive)
            if alive:
                bob = int(round(np.sin(frame * 0.8 + i * 1.7)))
                S.blit(rgba, S.shadow_of(spr, 70), X + 3, Y + 6)
                S.blit(rgba, spr, X, Y - 6 + bob)
                frac = s.drone_energy[i] / s.drone_capacity[i]
                bcol = S.C("#5be35b") if frac > 0.5 else S.C("#ffd23f") if frac > 0.25 else S.C("#ff4040")
                S.blit(rgba, S.bar(11, frac, bcol), X + 1, Y - 11 + bob)
                S.blit(rgba, _tag(f"{i + 1}", tuple(int(c) for c in col[:3])), X + 13, Y - 8 + bob)
            else:
                S.blit(rgba, spr, X, Y + 1)
                t = (frame % 10) / 10.0
                S.blit(rgba, S.puff(2 + int(3 * t), S.C("#555555"), int(170 * (1 - t))), X + 5, int(Y - t * 12))

        out = rgba[..., :3]
        if self.hud:
            out = self._compose_hud(out, s)
        if self.scale > 1:
            out = out.repeat(self.scale, 0).repeat(self.scale, 1)
        return out

    def _jet(self, img, a, b, frame):
        (x0, y0), (x1, y1) = a, b
        n = max(4, int(np.hypot(x1 - x0, y1 - y0)))
        lift = 6 + n * 0.15
        for k in range(n + 1):
            t = k / n
            x = x0 + (x1 - x0) * t
            y = y0 + (y1 - y0) * t - lift * 4 * t * (1 - t)
            col = (200, 238, 255) if (k + frame) % 3 else (90, 180, 255)
            S.px(img, int(x), int(y), np.array(col + (255,), np.uint8))
            S.px(img, int(x), int(y) + 1, np.array((60, 150, 240, 255), np.uint8))
        rng = np.random.default_rng(frame)
        for _ in range(9):
            S.px(img, int(x1 + rng.integers(-5, 6)), int(y1 + rng.integers(-5, 4)), np.array((235, 248, 255, 255), np.uint8))

    # --------------------------------------------------------------- HUD
    def _compose_hud(self, mapimg, s):
        hud = self._hud(s)
        H = max(mapimg.shape[0], hud.shape[0])
        out = np.empty((H, mapimg.shape[1] + HUD_W, 3), np.uint8)
        out[...] = BG
        out[:mapimg.shape[0], :mapimg.shape[1]] = mapimg
        out[:hud.shape[0], mapimg.shape[1]:] = hud
        return out

    def _hud(self, s):
        env, c = self.env, self.env.config
        m = {k: float(v) for k, v in _np(env.metrics(s)).items()}
        img = np.empty((1200, HUD_W, 3), np.uint8)
        img[...] = PANEL
        img[:, 0] = EDGE
        y = 6
        _big_text(img, 10, y, "BRASIER", TITLE)
        S_ = S.flame(3, int(s.step), 1)
        _blit_rgb(img, S_[8:], HUD_W - 26, y - 6)
        y += 18
        draw_text(img, 10, y, "DRONES + CREWS VS WILDFIRE", DIM)
        y += 14
        y = _header(img, y, "SITUATION")
        draw_text(img, 10, y, f"STEP {int(s.step):03d}/{c.horizon}", TEXT)
        wind = int(s.wind_dir)
        _compass(img, HUD_W - 34, y - 2, COMPASS[wind], float(s.wind_strength) / c.wind_strength_max)
        draw_text(img, 10, y + 11, f"WIND {COMPASS_NAMES[wind]} {float(s.wind_strength):.1f}", TEXT)
        y += 26
        houses = int((s.terrain == T.HOUSE).sum())
        rows = [(f"HOUSES LOST  {int(m['houses_lost'])}/{houses}", RED if m["houses_lost"] else TEXT),
                (f"HOUSES HIT   {int(m['houses_hit'])}", RED if m["houses_hit"] else TEXT),
                (f"LAND BURNT   {100 * m['burnt_fraction']:.0f}%", TEXT),
                (f"CELLS ABLAZE {int(m['burning'])}", TITLE if m["burning"] else GREEN),
                (f"FIRES OUT    {int(m['extinguished'])}", GREEN),
                (f"DAMAGE       {m['damage']:.0f}", TEXT),
                (f"TEAM VIEW    {100 * m['team_coverage']:.0f}%", DIM)]
        for txt, col in rows:
            draw_text(img, 10, y, txt, col)
            y += 10
        y += 2
        y = _header(img, y, "AGENTS")
        for i in range(c.n_drones):
            color = S.AGENT_COLORS[i % len(S.AGENT_COLORS)]
            alive = bool(s.drone_alive[i])
            spr = S.drone_sprite(color, int(s.step) + i, dead=not alive)
            _blit_rgb(img, spr, 9, y - 4)
            draw_text(img, 28, y, f"DRONE {i + 1}", tuple(int(v) for v in S.C(color)[:3]))
            if alive:
                frac = float(s.drone_energy[i]) / float(s.drone_capacity[i])
                bcol = S.C("#5be35b") if frac > 0.5 else S.C("#ffd23f") if frac > 0.25 else S.C("#ff4040")
                _blit_rgb(img, S.bar(40, frac, bcol), 90, y + 1)
                draw_text(img, 140, y, f"SECTOR {int(s.drone_mission[i]) + 1}", DIM)
            else:
                draw_text(img, 90, y, "CRASHED", RED)
            y += 16
        for j in range(c.n_firefighters):
            _blit_rgb(img, S.truck_sprite(int(s.step) + j), 8, y - 3)
            draw_text(img, 28, y, f"ENGINE {j + 1}", (255, 120, 110))
            _blit_rgb(img, S.bar(40, float(s.ff_water[j]) / float(s.ff_capacity[j]), S.C("#3da5ff")), 90, y + 1)
            draw_text(img, 140, y, _crew_label(int(s.ff_mission[j]), env.n_sectors), DIM)
            y += 16
        y += 2
        y = _header(img, y, "LEGEND")
        for k, (icon, label) in enumerate(self._legend()):
            col_x = 8 + (k % 2) * 114
            _blit_rgb(img, icon, col_x, y)
            draw_text(img, col_x + 19, y + 5, label, TEXT)
            if k % 2:
                y += 19
        if len(self._legend()) % 2:
            y += 19
        return img[:y + 6]

    def _legend(self):
        if hasattr(self, "_legend_cache"):
            return self._legend_cache
        rng = lambda k: np.random.default_rng(k)
        allnb = (True, True, True, True)
        grass = S.grass(rng(1))
        fire = grass.copy()
        S.blit(fire, S.flame(2, 3, 5)[12:], 0, 0)
        unseen = S.grass(rng(2))
        u = unseen[..., :3] * 0.55 + np.array([24, 30, 60]) * 0.3
        yy, xx = np.mgrid[0:16, 0:16]
        u[(xx + yy) % 6 == 0] *= 0.8
        unseen[..., :3] = u.astype(np.uint8)
        mount = S.mountain(rng(7))
        S.blit(mount, S.peak(rng(17), 16, 16), 0, 0)
        poi = S.grass(rng(3))
        S.blit(poi, S.poi_sprite(), 4, 3)
        items = [(S.grass(rng(4)), "GRASSLAND"), (S.forest(rng(5)), "FOREST"), (S.hill(rng(6)), "HILLS"),
                 (mount, "MOUNTAIN"), (S.house(rng(8)), "HOUSES"), (S.crop(rng(9), allnb), "DRY WHEAT"),
                 (S.irrigated(rng(10), allnb), "IRRIGATED"), (S.dirt(rng(11)), "BARE EARTH"),
                 (S.water(rng(12), allnb), "WATER"), (S.road(rng(13), (False, False, True, True)), "ROAD"),
                 (S.sand(rng(14)), "SAND"), (S.base_tile(rng(15)), "STATION"),
                 (fire, "FIRE"), (S.burnt_forest(rng(16)), "BURNT"), (poi, "FIRE ALERT"), (unseen, "UNSEEN")]
        self._legend_cache = items
        return items

    # ----------------------------------------------------------- export
    def episode_frames(self, traj, substeps=2):
        """traj: stacked FireState with a leading time axis (e.g. from policies.rollout)."""
        import jax
        t_len = int(np.asarray(traj.step).shape[0])
        done = np.asarray(traj.done)
        last = int(np.argmax(done)) if done.any() else t_len - 1
        frames = []
        for t in range(last + 1):
            cur = jax.tree.map(lambda x: x[t], traj)
            prev = jax.tree.map(lambda x: x[max(t - 1, 0)], traj)
            for k in range(substeps):
                a = (k + 1) / substeps
                frames.append(self.render(cur, prev, alpha=a, frame=t * substeps + k))
        return frames

    def save(self, frames, path, fps=8):
        import imageio.v2 as imageio
        if str(path).endswith(".gif"):
            from PIL import Image
            # One shared palette (sampled over the episode) lets the GIF encoder store only changed regions.
            pick = frames[:: max(1, len(frames) // 12)]
            keys = [S.C(c)[:3] for c in S.AGENT_COLORS] + [c[:3] for c in S.FIRE] + [
                np.array(c, np.uint8) for c in (TITLE, TEXT, DIM, RED, GREEN, (255, 120, 110), (61, 165, 255),
                                                 (255, 45, 85), (211, 47, 47), (91, 227, 91), (255, 210, 63))]
            tw = pick[0][::2, ::2].shape[1]
            swatch = np.concatenate([np.tile(k, (24, tw // len(keys), 1)) for k in keys], 1)
            swatch = np.pad(swatch, ((0, 0), (0, tw - swatch.shape[1]), (0, 0)), mode="edge")
            mosaic = Image.fromarray(np.concatenate([f[::2, ::2] for f in pick] + [swatch] * 3, 0))
            pal = mosaic.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
            ims = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
            ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0, optimize=True)
        else:
            imageio.mimsave(path, frames, fps=fps)


# ---------------------------------------------------------------- helpers
def _tag(text, col):
    img = np.zeros((9, text_width(text) + 3, 4), np.uint8)
    img[..., 3] = 0
    tmp = np.zeros((9, img.shape[1], 3), np.uint8)
    draw_text(tmp, 1, 1, text, col)
    mask = tmp.any(-1)
    img[mask, :3] = tmp[mask]
    img[mask, 3] = 255
    return img


def _blit_rgb(dst, src, x, y):
    rgba = np.concatenate([dst, np.full(dst.shape[:2] + (1,), 255, np.uint8)], -1)
    S.blit(rgba, src, x, y)
    dst[...] = rgba[..., :3]


def _big_text(img, x, y, text, col):
    tmp = np.zeros((9, text_width(text) + 2, 3), np.uint8)
    draw_text(tmp, 0, 0, text, col, shadow=(120, 40, 0))
    big = tmp.repeat(2, 0).repeat(2, 1)
    mask = big.any(-1)
    h, w = big.shape[:2]
    region = img[y:y + h, x:x + w]
    region[mask[:region.shape[0], :region.shape[1]]] = big[:region.shape[0], :region.shape[1]][mask[:region.shape[0], :region.shape[1]]]


def _header(img, y, text):
    draw_text(img, 10, y, text, TITLE)
    img[y + 9, 10:HUD_W - 10] = EDGE
    return y + 14


def _compass(img, x, y, vec, strength):
    cx, cy, R = x + 11, y + 11, 10
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    d = np.hypot(xx - cx, yy - cy)
    img[(d <= R) & (d > R - 1.2)] = EDGE
    img[d <= R - 1.2] = (30, 36, 58)
    v = np.array([vec[1], vec[0]], float)
    v /= np.linalg.norm(v)
    L = 3 + 6 * strength
    for k in np.linspace(-L, L, 40):
        img[int(round(cy + v[1] * k)), int(round(cx + v[0] * k))] = (150, 210, 255)
    tip = np.array([cx, cy]) + v * L
    perp = np.array([-v[1], v[0]])
    for k in np.linspace(0, 4, 12):
        for sgn in (-1, 1):
            q = tip - v * k + perp * sgn * k * 0.7
            img[int(round(q[1])), int(round(q[0]))] = (220, 240, 255)
    draw_text(img, cx - 2, y - 9, "N", DIM, shadow=None)


def _brackets(img, x0, y0, x1, y1, col, L=5):
    c = np.array(list(col[:3]) + [230], np.uint8)
    for (x, y, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        for k in range(L):
            S.px(img, x + sx * k, y, c); S.px(img, x, y + sy * k, c)
