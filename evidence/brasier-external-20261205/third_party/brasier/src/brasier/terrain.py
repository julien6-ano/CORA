"""Terrain catalogue: one row per cell type, every physical property in one place.

Values are dimensionless benchmark parameters chosen to give the qualitative
ordering asked for (fuel-rich cells burn fast and long, mineral cells do not
burn, human dwellings weigh much more than nature), not calibrated fire science.
"""
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class TerrainType:
    name: str
    label: str            # short human-readable legend label
    flammability: float   # in [0, 1]; multiplies the per-neighbour ignition chance
    fuel: float           # burn duration (steps at full fire) once ignited
    value: float          # damage weight of a completely burnt cell
    move_cost: int        # firefighter steps to enter the cell; 0 = impassable


#                      name              label          flam  fuel  value  move
TERRAINS = (
    TerrainType("plain",           "Grassland",      0.55,  3.0,  1.0,  2),
    TerrainType("forest",          "Forest",         0.85, 10.0,  2.0,  3),
    TerrainType("hill",            "Hills (scrub)",  0.45,  5.0,  1.5,  3),
    TerrainType("mountain",        "Mountain rock",  0.00,  0.0,  0.0,  0),
    TerrainType("house",           "Houses",         0.60,  8.0, 30.0,  2),
    TerrainType("crop",            "Dry wheat",      0.95,  2.0,  4.0,  2),
    TerrainType("irrigated",       "Irrigated crop", 0.00,  0.0,  0.0,  2),
    TerrainType("dirt",            "Bare earth",     0.04,  1.0,  0.1,  2),
    TerrainType("water",           "Water",          0.00,  0.0,  0.0,  0),
    TerrainType("road",            "Road",           0.00,  0.0,  0.0,  1),
    TerrainType("sand",            "Sand",           0.00,  0.0,  0.0,  3),
    TerrainType("base",            "Fire station",   0.00,  0.0,  0.0,  1),
)

PLAIN, FOREST, HILL, MOUNTAIN, HOUSE, CROP, IRRIGATED, DIRT, WATER, ROAD, SAND, BASE = range(len(TERRAINS))
N_TERRAIN = len(TERRAINS)
NAMES = tuple(t.name for t in TERRAINS)

FLAMMABILITY_NP = np.array([t.flammability for t in TERRAINS], np.float32)
FUEL_NP = np.array([t.fuel for t in TERRAINS], np.float32)
VALUE_NP = np.array([t.value for t in TERRAINS], np.float32)
MOVE_COST_NP = np.array([t.move_cost for t in TERRAINS], np.int32)

FLAMMABILITY = jnp.asarray(FLAMMABILITY_NP)
FUEL = jnp.asarray(FUEL_NP)
MOVE_COST = jnp.asarray(MOVE_COST_NP)

# ASCII codes for hand-written scenarios (see mapgen.from_ascii).
ASCII = {".": PLAIN, "T": FOREST, "n": HILL, "M": MOUNTAIN, "H": HOUSE, "w": CROP,
         "i": IRRIGATED, ":": DIRT, "~": WATER, "=": ROAD, "s": SAND, "B": BASE}


def value_table(house_value: float) -> jnp.ndarray:
    """Damage weights, with the dwelling weight exposed as a benchmark parameter."""
    v = VALUE_NP.copy()
    v[HOUSE] = house_value
    return jnp.asarray(v)
