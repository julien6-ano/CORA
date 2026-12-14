"""Procedural landscape generation, fully in JAX (jit/vmap friendly).

Layers, in order: relief (lakes, hills, mountains) -> vegetation (forest,
grassland, bare earth) -> river -> beaches -> road network (bridges and mountain
passes allowed) -> villages with streets and houses -> farmland parcels around
villages (dry wheat or irrigated) -> fire station -> ignition points.
Hand-written maps can be loaded with :func:`from_ascii`.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from brasier import terrain as T


@dataclass(frozen=True)
class MapConfig:
    height: int = 32
    width: int = 32
    n_villages: int = 3
    n_ignitions: int = 2
    min_ignition_distance: int = 9     # Chebyshev distance from the fire station
    river: bool = True
    lake_level: float = 0.10
    hill_level: float = 0.66
    mountain_level: float = 0.82
    forest_moisture: float = 0.52
    dirt_moisture: float = 0.22


# ---------------------------------------------------------------- utilities
def _noise(key, h, w, scale):
    coarse = jax.random.uniform(key, (h // scale + 2, w // scale + 2))
    return jax.image.resize(coarse, (h + 2 * scale, w + 2 * scale), "cubic")[scale:scale + h, scale:scale + w]


def _blocks(key, h, w, size):
    """Piecewise-constant noise: rectangular parcels."""
    coarse = jax.random.uniform(key, (h // size + 2, w // size + 2))
    return jax.image.resize(coarse, ((h // size + 2) * size, (w // size + 2) * size), "nearest")[1:h + 1, 1:w + 1]


def _normalize(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-6)


def shift(x, dy, dx, fill=0):
    """out[y, x] = x[y - dy, x - dx] with constant fill (no wrap-around)."""
    h, w = x.shape
    p = max(abs(dy), abs(dx))
    if p == 0:
        return x
    padded = jnp.pad(x, p, constant_values=fill)
    return padded[p - dy:p - dy + h, p - dx:p - dx + w]


def dilate(mask, r=1, diagonal=True):
    out = mask
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if (dy or dx) and (diagonal or abs(dy) + abs(dx) <= r):
                out = out | shift(mask, dy, dx, False)
    return out


def _grid(h, w):
    return jnp.mgrid[0:h, 0:w]


def _walk(key, n, start, p_turn, lo, hi):
    """1-D random walk (meanders for rivers / roads). Returns previous and current offsets."""
    steps = jax.random.choice(key, jnp.array([-1, 0, 1]), (n,), p=jnp.array([p_turn / 2, 1 - p_turn, p_turn / 2]))

    def body(c, s):
        nxt = jnp.clip(c + s, lo, hi)
        return nxt, (c, nxt)

    _, (prev, cur) = jax.lax.scan(body, start, steps)
    return prev, cur


def _path_mask(prev, cur, h, w, width=1, axis=0):
    """Cells covered by a 4-connected walk along `axis` (0: one offset per row)."""
    yy, xx = _grid(h, w)
    along, across = (yy, xx) if axis == 0 else (xx, yy)
    lo = jnp.minimum(prev, cur)[along]
    hi = jnp.maximum(prev, cur)[along]
    return (across >= lo) & (across <= hi + (width - 1))


def _pick(key, score, mask, n, suppress):
    """Sequentially pick n distinct cells maximizing score+gumbel, suppressing neighbourhoods."""
    h, w = score.shape
    yy, xx = _grid(h, w)

    def body(i, carry):
        key, avail, picks = carry
        key, sub = jax.random.split(key)
        s = jnp.where(avail, score + jax.random.gumbel(sub, score.shape), -jnp.inf)
        flat = jnp.argmax(s)
        y, x = flat // w, flat % w
        ok = avail.any()
        avail = avail & ~((jnp.abs(yy - y) <= suppress) & (jnp.abs(xx - x) <= suppress))
        picks = picks.at[i].set(jnp.where(ok, jnp.array([y, x]), jnp.array([-1, -1])))
        return key, avail, picks

    _, _, picks = jax.lax.fori_loop(0, n, body, (key, mask, -jnp.ones((n, 2), jnp.int32)))
    return picks


# ------------------------------------------------------------- generation
def generate(key, cfg: MapConfig):
    """Returns dict(terrain[H,W] int32, elevation[H,W] f32, ignition[H,W] bool, base[2] int32)."""
    h, w = cfg.height, cfg.width
    ks = jax.random.split(key, 16)
    yy, xx = _grid(h, w)

    elev = _normalize(0.6 * _noise(ks[0], h, w, 10) + 0.3 * _noise(ks[1], h, w, 5) + 0.1 * _noise(ks[2], h, w, 2))
    moist = _normalize(0.65 * _noise(ks[3], h, w, 7) + 0.35 * _noise(ks[4], h, w, 3))

    ter = jnp.full((h, w), T.PLAIN, jnp.int32)
    ter = jnp.where(moist > cfg.forest_moisture, T.FOREST, ter)
    ter = jnp.where(moist < cfg.dirt_moisture, T.DIRT, ter)
    ter = jnp.where(elev > cfg.hill_level, T.HILL, ter)
    ter = jnp.where(elev > cfg.mountain_level, T.MOUNTAIN, ter)
    water = elev < cfg.lake_level

    # River: a meandering walk crossing the map, vertical or horizontal.
    if cfg.river:
        horizontal = jax.random.bernoulli(ks[5]) if h == w else False
        start = jax.random.randint(ks[6], (), w // 4, 3 * w // 4)
        prev, cur = _walk(ks[7], h, start, 0.55, 1, w - 3)
        river = _path_mask(prev, cur, h, w, width=2, axis=0)
        river = jnp.where(horizontal, river.T, river) if h == w else river
        water = water | river
    ter = jnp.where(water, T.WATER, ter)

    # Beaches along part of the shoreline.
    shore = dilate(water) & ~water & (ter != T.MOUNTAIN)
    ter = jnp.where(shore & (_noise(ks[8], h, w, 3) > 0.45), T.SAND, ter)

    # Road network: one east-west and one north-south road (they always cross).
    k_r = jax.random.split(ks[9], 4)
    p, c = _walk(k_r[0], w, jax.random.randint(k_r[1], (), h // 4, 3 * h // 4), 0.18, 2, h - 3)
    road = _path_mask(p, c, h, w, axis=1)
    p, c = _walk(k_r[2], h, jax.random.randint(k_r[3], (), w // 4, 3 * w // 4), 0.18, 2, w - 3)
    road = road | _path_mask(p, c, h, w, axis=0)
    ter = jnp.where(road, T.ROAD, ter)

    # Villages near roads, each a small street cross lined with houses.
    road_near = dilate(road, 3)
    buildable = (ter != T.WATER) & (ter != T.MOUNTAIN) & (ter != T.ROAD)
    border = (yy >= 3) & (yy < h - 3) & (xx >= 3) & (xx < w - 3)
    centers = _pick(ks[10], jnp.zeros((h, w)), buildable & road_near & border, cfg.n_villages, 7)
    house_noise = jax.random.uniform(ks[11], (h, w))
    streets = jnp.zeros((h, w), bool)
    village = jnp.zeros((h, w), bool)
    farm = jnp.zeros((h, w), bool)
    for v in range(cfg.n_villages):
        cy, cx = centers[v, 0], centers[v, 1]
        valid = cy >= 0
        dy, dx = jnp.abs(yy - cy), jnp.abs(xx - cx)
        cheb = jnp.maximum(dy, dx)
        streets = streets | (valid & (((dy == 0) & (dx <= 3)) | ((dx == 0) & (dy <= 3))))
        village = village | (valid & (cheb <= 3))
        farm = farm | (valid & (cheb >= 3) & (cheb <= 7))
    streets = streets & (ter != T.WATER) & (ter != T.MOUNTAIN)
    ter = jnp.where(streets, T.ROAD, ter)
    houses = village & dilate(streets, 1, diagonal=False) & ~streets & buildable & (house_noise > 0.3)
    ter = jnp.where(houses, T.HOUSE, ter)

    # Farmland parcels: dry wheat burns, irrigated crops (near water / moist) do not.
    parcels = _blocks(ks[12], h, w, 3) * 0.6 + _blocks(ks[13], h, w, 2) * 0.4
    wet_side = (moist > 0.45) | dilate(water, 3)
    farmable = farm & ~village & jnp.isin(ter, jnp.array([T.PLAIN, T.FOREST, T.DIRT]))
    field = farmable & (parcels < 0.62)
    irrigated = field & wet_side & (parcels < 0.45)
    ter = jnp.where(field, T.CROP, ter)
    ter = jnp.where(irrigated, T.IRRIGATED, ter)

    # Fire station next to a road, preferably central.
    road_adj = dilate(ter == T.ROAD, 1, diagonal=False)
    cand = road_adj & jnp.isin(ter, jnp.array([T.PLAIN, T.DIRT, T.CROP, T.IRRIGATED, T.FOREST, T.SAND]))
    centre_d = (jnp.abs(yy - h / 2) + jnp.abs(xx - w / 2)) / (h + w)
    base = _pick(ks[14], -8.0 * centre_d, cand & border, 1, 0)[0]
    base = jnp.where(base[0] >= 0, base, jnp.array([h // 2, w // 2]))
    ter = ter.at[base[0], base[1]].set(T.BASE)

    ignition = sample_ignitions(ks[15], ter, base, cfg)
    return dict(terrain=ter, elevation=elev.astype(jnp.float32), ignition=ignition, base=base.astype(jnp.int32))


def sample_ignitions(key, ter, base, cfg: MapConfig, hotspots=()):
    """Ignitions on burnable land, away from the station, not directly on houses.

    ``hotspots``: optional ((y, x, radius), ...) restricting ignitions to discs
    (a fire-risk forecast: e.g. dry slopes under the day's wind)."""
    h, w = ter.shape
    yy, xx = _grid(h, w)
    cheb_base = jnp.maximum(jnp.abs(yy - base[0]), jnp.abs(xx - base[1]))
    dist = min(cfg.min_ignition_distance, max(2, min(h, w) // 3))
    burnable = (T.FLAMMABILITY[ter] > 0.3) & (ter != T.HOUSE) & (cheb_base >= dist)
    if hotspots:
        risk = jnp.zeros((h, w), bool)
        for (y, x, r) in hotspots:
            risk = risk | ((yy - y) ** 2 + (xx - x) ** 2 <= r * r)
        burnable = burnable & risk
    pts = _pick(key, jnp.zeros((h, w)), burnable, cfg.n_ignitions, 3)
    ignition = jnp.zeros((h, w), bool)
    for i in range(cfg.n_ignitions):
        ignition = ignition | ((yy == pts[i, 0]) & (xx == pts[i, 1]))
    return ignition


def from_ascii(rows, fires="*"):
    """Builds a fixed map from text. '*' marks an ignition on grassland.

    Codes: . grass, T forest, n hill, M mountain, H house, w dry wheat,
    i irrigated crop, : bare earth, ~ water, = road, s sand, B fire station.
    """
    rows = [r.rstrip("\n") for r in rows if r.strip()]
    h, w = len(rows), max(len(r) for r in rows)
    ter = np.full((h, w), T.PLAIN, np.int32)
    ign = np.zeros((h, w), bool)
    for y, r in enumerate(rows):
        for x, ch in enumerate(r.ljust(w, ".")):
            if ch in fires:
                ign[y, x] = True
            else:
                ter[y, x] = T.ASCII[ch]
    elev = np.full((h, w), 0.35, np.float32)
    elev[ter == T.HILL] = 0.72
    elev[ter == T.MOUNTAIN] = 0.92
    elev[ter == T.WATER] = 0.05
    bases = np.argwhere(ter == T.BASE)
    if len(bases) != 1:
        raise ValueError("ASCII map needs exactly one fire station 'B'")
    return dict(terrain=jnp.asarray(ter), elevation=jnp.asarray(elev), ignition=jnp.asarray(ign),
                base=jnp.asarray(bases[0], jnp.int32))
