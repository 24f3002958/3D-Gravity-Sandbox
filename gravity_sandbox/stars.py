"""Stars that look like stars, and the sky behind them.

Every star is the colour of a blackbody at its surface temperature: the Sun (5,772 K) a faintly warm
white, cooler stars orange, hotter ones blue-white. Close up, a star is a ball of light, brightest in
the middle and dimmer and redder towards its edge (limb darkening). Cool stars like the Sun have a
surface mottled by convection cells (granulation), and Sun-like ones have sunspots; hot stars are
smooth. Light scattered round a star makes a glow. Behind everything is a sky of thousands of stars
in the same colours, crowded along the faint band of the Milky Way, with its glowing star clouds and
dark lanes of dust.

Only drawn: none of this is part of the physics.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import planets

SUN_KELVIN = 5772.0                    # the Sun's surface temperature
SPOTTED = (3500.0, 6500.0)             # stars between these temperatures [K] have spots, like the Sun
CONVECTIVE = 7000.0                    # stars cooler than this have granulation: hotter ones look smooth
LIMB_COOL = (0.4, 0.56, 0.86)          # how much darker a Sun-like star's edge is (red, green, blue): a golden rim...
LIMB_HOT = (0.38, 0.42, 0.46)          # ...and a hot star's, hardly redder
EXPOSURE = (1.25, 1.05)                # stars are drawn this bright (highlights rolled off, see tone): white-hot
                                       # middles; less as they fill the view, the way a camera adjusts (see draw)
DETAIL_PX = 6.0                        # stars smaller than this (pixels in radius) are too small to show their surface,
SURFACE_PX = 120.0                     # which shows fully from this size up
DETAIL_LIMIT = 128.0                   # bigger ones are drawn at most this big and scaled up
GLOW_LIMIT = 150                       # glows are drawn at most (2 x this + 1) pixels across and scaled up
SKY_SIZE = (512, 256)                  # the Milky Way's map: longitude x latitude
GALACTIC_POLE = (0.50, -0.22, -0.84)   # the Milky Way's band runs round the sky square to this...
GALACTIC_CENTRE = (-0.37, 0.82, -0.44)  # ...brightest towards this (in the scene's frame)
MILKY_WAY_LEVEL = 54.0                 # the Milky Way's glow at its brightest (out of 255; a few knots are brighter)


def blackbody_colours(kelvins) -> np.ndarray:
    """(N, 3) colours (sRGB 0-1, brightest channel 1) of blackbodies at ``kelvins``: Planck's law
    weighted by the CIE 1931 colour-matching functions (in Wyman, Sloan and Shirley's fit), for a
    D65 white."""
    lam = np.arange(380.0, 781.0, 5.0)                               # wavelength [nm]

    def lobe(mu: float, below: float, above: float) -> np.ndarray:
        return np.exp(-0.5 * ((lam - mu) / np.where(lam < mu, below, above)) ** 2)

    x = 1.056 * lobe(599.8, 37.9, 31.0) + 0.362 * lobe(442.0, 16.0, 26.7) - 0.065 * lobe(501.1, 20.4, 26.2)
    y = 0.821 * lobe(568.8, 46.9, 40.5) + 0.286 * lobe(530.9, 16.3, 31.1)
    z = 1.217 * lobe(437.0, 11.8, 36.0) + 0.681 * lobe(459.0, 26.0, 13.8)
    kelvins = np.atleast_1d(np.asarray(kelvins, dtype=np.float64))
    planck = lam**-5.0 / np.expm1(1.4388e7 / (lam * kelvins[:, None]))    # hc / k = 1.4388e7 nm K
    xyz = planck @ np.stack([x, y, z], axis=1)
    linear = xyz @ np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]]).T
    linear = np.clip(linear, 0.0, None)
    linear /= linear.max(axis=1, keepdims=True)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1.0 / 2.4) - 0.055)


def blackbody_colour(kelvin: float) -> tuple[int, int, int]:
    """The colour (sRGB 0-255) of a blackbody at ``kelvin``: see blackbody_colours."""
    return tuple(int(round(255.0 * c)) for c in blackbody_colours(kelvin)[0])


# --------------------------------------------------------------------------- stars up close

@dataclass(frozen=True, eq=False)
class StarLook:
    colour: tuple                   # the star's colour (sRGB)
    kelvin: float                   # its surface temperature [K], 0 if not known
    limb: np.ndarray                # how much darker its edge is (red, green, blue): see LIMB_COOL
    tilt: float                     # axial tilt [degrees]
    day: float                      # how long it takes to turn [days]

    @property
    def surface(self) -> np.ndarray:
        """(H, W) float32 brightness across its surface, about 1: made the first time it's needed."""
        return surface(self.colour, self.kelvin)


@lru_cache(maxsize=32)
def look(colour: tuple, kelvin: float = 0.0) -> StarLook:
    """How a star ``kelvin`` hot (0 if not known) looks up close, drawn in ``colour``: hot stars
    darken less towards their edges, and Sun-like ones (SPOTTED) are tilted and turn like the Sun."""
    sunlike = SPOTTED[0] <= kelvin <= SPOTTED[1]
    hotness = float(np.clip((kelvin - SUN_KELVIN) / 3500.0, 0.0, 1.0)) if kelvin else 0.0
    limb = (np.array(LIMB_COOL) + (np.array(LIMB_HOT) - np.array(LIMB_COOL)) * hotness).astype(np.float32)
    return StarLook(tuple(colour), float(kelvin), limb, 7.25 if sunlike else 0.0, 25.4 if sunlike else 2.0)


@lru_cache(maxsize=32)
def surface(colour: tuple, kelvin: float) -> np.ndarray:
    """A map of a star's surface (see StarLook). Stars cooler than CONVECTIVE are mottled by
    granulation (convection cells rising and sinking); those in SPOTTED also have sunspots, in
    groups in two belts either side of the equator, each a dark umbra in a paler penumbra, with
    bright faculae round it. Hot stars are smooth. The same every run."""
    rng = np.random.default_rng(zlib.crc32(repr((tuple(colour), round(kelvin))).encode()))
    width, height = planets.MAP_SIZE
    points = planets.sphere_points(width, height)
    hot = kelvin > CONVECTIVE
    grain = planets.stretch(planets.fractal(points, rng, 40.0, 2) + 0.5 * planets.fractal(points, rng, 9.0, 2))
    brightness = 1.0 + (0.03 if hot else 0.12) * (grain - 0.5)
    if SPOTTED[0] <= kelvin <= SPOTTED[1]:
        lat, lon = planets.latitude_degrees(height, width), planets.longitude_degrees(height, width)
        for _ in range(6):                                   # groups of spots, as on the Sun
            belt = float(rng.choice([-1.0, 1.0]) * rng.uniform(8.0, 32.0))
            start = float(rng.uniform(-180.0, 180.0))
            for k in range(int(rng.integers(1, 4))):
                centre = (belt + float(rng.normal(0.0, 1.5)), start + 7.0 * k + float(rng.normal(0.0, 1.5)))
                size = float(rng.uniform(2.2, 4.0)) * (1.0 if k == 0 else 0.7)
                umbra = planets.oval(lat, lon, centre, (0.45 * size, 0.4 * size))
                penumbra = planets.oval(lat, lon, centre, (size, 0.85 * size))
                faculae = planets.oval(lat, lon, centre, (3.5 * size, 2.5 * size))
                brightness *= (1.0 - 0.45 * penumbra - 0.45 * umbra) * (1.0 + 0.06 * faculae * (1.0 - penumbra))
    return brightness.astype(np.float32)


def draw(star: StarLook, radius: float, axis=None, prime=None, tint=None,
         shown: float = 0.0) -> tuple[np.ndarray, int]:
    """RGBA pixels (2n+1 square, uint8) of a star ``radius`` pixels across its radius, and n: in
    ``tint`` (its colour, or its colour dimmed), darker and redder towards its edge. Big enough
    (DETAIL_PX), its surface shows too, turned to ``axis`` and ``prime`` (camera space, see
    planets.orientation). ``shown`` is how big it will be on the screen, if it's to be scaled up:
    seen big, it's drawn less bright, so its middle isn't a white glare, and its spots show."""
    shown = max(shown, radius)
    exposure = EXPOSURE[0] + (EXPOSURE[1] - EXPOSURE[0]) * min(max((shown - 30.0) / 120.0, 0.0), 1.0)
    n, x, y, rho2, cover, z = planets.canvas(radius, 1.0)
    on = np.flatnonzero(cover.ravel() > 0.0)
    nx, ny, nz = x.ravel()[on], y.ravel()[on], z.ravel()[on]
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / norm, ny / norm, nz / norm
    facing = np.clip(-nz, 0.0, 1.0)                        # cos(angle between the surface and our line of sight)
    light = np.array(tint if tint is not None else star.colour, dtype=np.float32) / 255.0 * exposure \
        * (1.0 - star.limb * (1.0 - facing)[:, None])
    if radius >= DETAIL_PX and axis is not None:
        axis, prime = np.asarray(axis, np.float32), np.asarray(prime, np.float32)
        east = planets.cross(axis, prime).astype(np.float32)
        lat = np.arcsin(np.clip(nx * axis[0] + ny * axis[1] + nz * axis[2], -1.0, 1.0))
        lon = np.arctan2(nx * east[0] + ny * east[1] + nz * east[2], nx * prime[0] + ny * prime[1] + nz * prime[2])
        height, width = star.surface.shape
        fy = np.clip((0.5 - lat / math.pi) * height - 0.5, 0.0, height - 1.001)
        detail = min((shown - DETAIL_PX) / (SURFACE_PX - DETAIL_PX), 1.0) ** 2   # small: spots would look like specks
        light *= (1.0 + detail * (planets.sample(star.surface, fy, lon, width) - 1.0))[:, None]
    size = 2 * n + 1
    out = np.zeros((size * size, 4), dtype=np.uint8)
    out[on, :3] = tone(light)
    out[:, 3] = np.clip(cover.ravel() * 255.0, 0.0, 255.0)
    return out.reshape(size, size, 4), n


def tone(light: np.ndarray, knee: float = 1.6) -> np.ndarray:
    """Light (1 = full brightness) to 0-255, rolling off the highlights the way film does, so very
    bright parts go white but keep a little colour on the way."""
    return (255.0 * np.clip((1.0 - np.exp(-knee * light)) / (1.0 - math.exp(-knee)), 0.0, 1.0)).astype(np.uint8)


def glow(radius: float, colour, limit: int = GLOW_LIMIT) -> tuple[np.ndarray, int]:
    """The light scattered round a star ``radius`` pixels across its radius (to be added on): a
    bright rim fading fast and a faint halo fading slowly, reaching m pixels from its centre, plus
    diffraction spikes on small ones, like the stars in a telescope's photos (spikes are made by
    the telescope, so they line up with the screen). Returns (RGB pixels, uint8, at most
    2 x ``limit`` + 1 square, to be scaled up to 2m + 1; m)."""
    r = max(radius, 1.0)
    rim, halo = 0.1 * r + 1.5, 0.6 * r + 7.0                            # how far they reach [pixels]
    m = int(math.ceil(min(r + 5.0 * halo, 420.0)))
    k = min(m, limit)
    coords = np.linspace(-m, m, 2 * k + 1, dtype=np.float32)
    x, y = np.meshgrid(coords, coords)
    out = np.maximum(np.hypot(x, y) - r, 0.0)                           # pixels beyond the star's edge
    light = 0.5 * np.exp(-out / rim) + 0.2 / (1.0 + (out / halo) ** 2) ** 1.3
    spikes = 0.35 * float(np.clip((12.0 - r) / 8.0, 0.0, 1.0))
    if spikes > 0.0:
        reach = 2.5 * halo
        light += spikes * (np.exp(-np.abs(x) / reach - (y / 0.9) ** 2) + np.exp(-np.abs(y) / reach - (x / 0.9) ** 2))
    light *= np.clip((m - np.hypot(x, y)) / (0.3 * m), 0.0, 1.0)        # fade out before the edge
    deep = (np.asarray(colour, dtype=np.float32) / 255.0) ** 2 * 255.0  # glows look more colourful than the star
    return (light[..., None] * deep).clip(0.0, 255.0).astype(np.uint8), m


def point(colour) -> tuple[np.ndarray, int]:
    """RGB pixels (uint8, to be added on) of a bright star far away, ``colour`` (which can go past
    255: the brighter it is, the bigger its glow), and the picture's half-size. A sharp core with
    a soft glow round it and, on the very brightest, faint diffraction spikes, like a telescope's
    photos of stars. (Spikes are made by the telescope, so they line up with the screen.)"""
    colour = np.asarray(colour, dtype=np.float32)
    level = float(colour.max())
    tint = colour / max(level, 1.0)
    over = max(level - 200.0, 0.0)
    m = int(min(4 + 3.5 * math.log2(1.0 + over / 120.0) + (10 if level > 600 else 0), 30))
    coords = np.arange(-m, m + 1, dtype=np.float32)
    x, y = np.meshgrid(coords, coords)
    d2 = x * x + y * y
    light = min(level, 255.0) * np.exp(-d2 / (2 * 0.65**2)) + 0.05 * over / (1.0 + d2 / 2.2) ** 1.3
    if level > 600:
        reach = 4.0 + 7.0 * math.log2(level / 600.0 + 1.0)
        spikes = np.exp(-np.abs(x) / reach) * np.exp(-y * y / 0.35) + np.exp(-np.abs(y) / reach) * np.exp(-x * x / 0.35)
        light += 0.06 * over * spikes
    light *= np.clip((m + 0.5 - np.sqrt(d2)) / 3.0, 0.0, 1.0)              # nothing at the corners
    return (light[..., None] * tint).clip(0.0, 255.0).astype(np.uint8), m


# --------------------------------------------------------------------------- the sky

def galactic_frame() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(pole, centre, across): unit vectors square to the Milky Way's plane, towards its centre,
    and along it, 90 degrees round from the centre."""
    pole = np.array(GALACTIC_POLE, dtype=np.float64)
    pole /= np.linalg.norm(pole)
    centre = np.array(GALACTIC_CENTRE, dtype=np.float64)
    centre -= (centre @ pole) * pole
    centre /= np.linalg.norm(centre)
    return pole, centre, np.cross(pole, centre)


@lru_cache(maxsize=1)
def milky_way(seed: int = 21) -> np.ndarray:
    """(H, W, 3) float32: the Milky Way's light across the sky, by longitude and latitude in the
    scene's frame. A band of glowing star clouds round the galactic plane, thickest and warmest
    towards the galactic centre, split along its middle by dark lanes of dust, with a few faint pink
    nebulae. Faint: MILKY_WAY_LEVEL out of 255 at its brightest, apart from a few knots."""
    rng = np.random.default_rng(seed)
    width, height = SKY_SIZE
    points = planets.sphere_points(width, height).reshape(-1, 3)
    pole, centre, _ = (v.astype(np.float32) for v in galactic_frame())
    b = np.arcsin(np.clip(points @ pole, -1.0, 1.0))                     # galactic latitude [radians]
    bulge = np.exp(-(np.arccos(np.clip(points @ centre, -1.0, 1.0)) / 0.45) ** 2)
    light = 0.12 * np.exp(-(b / 0.5) ** 2) * (1.0 + 2.2 * bulge)         # a faint glow either side of the band...
    near = np.flatnonzero(np.abs(b) < 0.7)                               # ...and the band itself, worked out in detail
    p, bulge_p = points[near], bulge[near]
    along = p @ pole
    flat = p + 0.6 * along[:, None] * pole                               # stretched along the band...
    flatter = p + 2.0 * along[:, None] * pole                            # ...and more so: dust lies in lanes
    b_p = b[near] + 0.04 * (planets.fractal(p, rng, 1.5, 2) - 0.5)       # the band isn't quite straight
    clouds = planets.stretch(planets.fractal(flat, rng, 5.0, 5, persistence=0.62))
    thickness = 0.12 * (1.0 + 1.8 * bulge_p)
    band = np.exp(-(b_p / thickness) ** 2) * (0.2 + 1.2 * clouds ** 2) + 0.12 * np.exp(-(b_p / 0.5) ** 2)
    lanes = planets.smoothstep(0.46, 0.64, planets.fractal(flatter, rng, 6.0, 4, persistence=0.62))
    rift = np.exp(-((b_p + 0.015) / (0.04 * (1.0 + 1.2 * bulge_p))) ** 2)   # the dark rift along the middle...
    wisps = np.exp(-(b_p / (0.16 * (1.0 + bulge_p))) ** 2)                   # ...and wisps of dust either side
    dust = np.clip(rift * (0.45 + 0.55 * lanes) + 0.7 * wisps * lanes, 0.0, 1.0)
    light[near] = band * (1.0 + 2.2 * bulge_p) * (1.0 - 0.85 * dust)
    warm, cool = np.array([238, 222, 196], np.float32), np.array([188, 198, 230], np.float32)
    sky = (cool + (warm - cool) * np.clip(2.0 * bulge, 0.0, 1.0)[:, None]) * light[:, None]
    nebulae = planets.smoothstep(0.78, 0.92, planets.fractal(p, rng, 5.0, 3)) * np.exp(-(b_p / 0.1) ** 2)
    sky[near] += np.array([230, 90, 120], np.float32) * (0.45 * nebulae * light[near])[:, None]
    sky *= MILKY_WAY_LEVEL / np.percentile(sky.max(axis=-1), 99.9)
    return sky.reshape(height, width, 3).astype(np.float32)


@lru_cache(maxsize=1)
def _colour_table() -> np.ndarray:
    """Blackbody colours (sRGB 0-255) from 3,000 K to 30,000 K, every 100 K."""
    return (255.0 * blackbody_colours(np.arange(3000.0, 30001.0, 100.0))).astype(np.float32)


def star_colours(rng: np.random.Generator, count: int) -> np.ndarray:
    """(count, 3) colours for background stars: blackbody colours for a spread of temperatures like
    the bright stars in our sky (mostly yellowish-white and orange, some blue-white, a few
    red), softened towards white the way the eye sees the colours of faint points of light."""
    kind = rng.random(count)
    kelvin = np.select([kind < 0.12, kind < 0.42, kind < 0.72, kind < 0.92],
                       [rng.uniform(3000, 4000, count), rng.uniform(4000, 5300, count),
                        rng.uniform(5300, 7500, count), rng.uniform(7500, 12000, count)],
                       rng.uniform(12000, 30000, count))
    colours = _colour_table()[np.rint((kelvin - 3000.0) / 100.0).astype(np.intp)]
    return 255.0 - 0.75 * (255.0 - colours)


def crowd(rng: np.random.Generator, count: int, sky: np.ndarray) -> np.ndarray:
    """(count, 3) unit vectors for the faint stars the Milky Way is made of: scattered where its
    light (``sky``, see milky_way) is brightest, and missing in the lanes of dust."""
    pole, centre, across = galactic_frame()
    height, width = sky.shape[:2]
    glow = sky.max(axis=-1)
    picked, total = [], 0
    while total < count:
        n = 4 * count
        lon = np.where(rng.random(n) < 0.4, rng.normal(0.0, 0.6, n), rng.uniform(-math.pi, math.pi, n))
        lat = rng.normal(0.0, 0.2, n)
        directions = (np.cos(lat)[:, None] * (np.cos(lon)[:, None] * centre + np.sin(lon)[:, None] * across)
                      + np.sin(lat)[:, None] * pole)
        fy = np.clip((0.5 - np.arcsin(np.clip(directions[:, 2], -1.0, 1.0)) / math.pi) * height - 0.5,
                     0.0, height - 1.001)
        brightness = planets.sample(glow, fy, np.arctan2(directions[:, 1], directions[:, 0]), width)
        keep = directions[rng.random(n) * glow.max() < brightness]
        picked.append(keep)
        total += len(keep)
    return np.vstack(picked)[:count]


def star_directions(rng: np.random.Generator, count: int) -> np.ndarray:
    """(count, 3) unit vectors: about half scattered anywhere, half crowded into the Milky Way's
    band (most of all towards its centre), the way the faint stars are."""
    pole, centre, across = galactic_frame()
    directions = rng.normal(size=(count, 3))
    banded = rng.random(count) < 0.5
    k = int(banded.sum())
    lon = np.where(rng.random(k) < 0.4, rng.normal(0.0, 0.5, k), rng.uniform(-math.pi, math.pi, k))
    lat = rng.normal(0.0, 0.12, k)
    directions[banded] = (np.cos(lat)[:, None] * (np.cos(lon)[:, None] * centre + np.sin(lon)[:, None] * across)
                          + np.sin(lat)[:, None] * pole)
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)
