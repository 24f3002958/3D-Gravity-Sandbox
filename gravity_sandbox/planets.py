"""Planets that look like planets: procedural surface maps, and how they're lit and drawn.

Each kind of planet (``presets.Body.surface``) has a PlanetLook: a map of its surface by longitude
and latitude, made from fractal noise the first time it's needed (the same every run); clouds that
drift over it; oceans that catch the light; an atmosphere glowing round the lit edge; gas giants
darkening towards their edges; Saturn's rings; and the tilt of its axis and how long it takes to
turn, from the real planet where there is one. ``draw`` turns a look into the pixels of a planet
seen from any angle and lit by any stars.

Only drawn: none of this is part of the physics.
"""
from __future__ import annotations

import dataclasses
import math
import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .units import DAY

MAP_SIZE = (256, 128)          # surface maps: longitude x latitude
SPIN_SLOWDOWN = 300.0          # planets turn this many times slower than they really do, so you can watch them
NIGHT = 0.06                   # brightness of the night side
DETAIL_LIMIT = 64.0            # planets bigger than this many pixels in radius are drawn this big and scaled
RINGED_LIMIT = 56.0            # up (or this big, with rings): smooth enough, and quick
CLOUD_COLOUR = np.array([246.0, 247.0, 250.0], dtype=np.float32)


@dataclass(frozen=True, eq=False)
class PlanetLook:
    colour: np.ndarray             # (H, W, 3) float32 surface colours 0-255, longitude across, north at the top
    clouds: np.ndarray | None      # (H, W) float32 cloud cover 0-1, drifting over the surface
    ocean: np.ndarray | None       # (H, W) float32: 1 where water catches the light
    atmosphere: tuple | None       # colour of the glow round the lit edge...
    haze: float                    # ...and how strong it is
    limb: float                    # gas giants dim towards their edges: brightness x cos(view angle)^limb
    tilt: float                    # axial tilt [degrees]
    day: float                     # how long it takes to turn [days]; negative turns the other way
    rings: tuple | None = None     # (radii [planet radii], colours (N, 3), opacity (N,)), inner to outer


# --------------------------------------------------------------------------- noise

def sphere_points(width: int, height: int) -> np.ndarray:
    """(height, width, 3) unit vectors at the centres of a longitude x latitude map's pixels."""
    lon = (np.arange(width) + 0.5) * (2.0 * math.pi / width) - math.pi
    lat = math.pi / 2.0 - (np.arange(height) + 0.5) * (math.pi / height)
    across = np.cos(lat)[:, None]
    return np.stack([across * np.cos(lon), across * np.sin(lon),
                     np.repeat(np.sin(lat)[:, None], width, axis=1)], axis=-1).astype(np.float32)


def fractal(points: np.ndarray, rng: np.random.Generator, frequency: float, octaves: int = 5,
            persistence: float = 0.5, size: int = 32) -> np.ndarray:
    """Smooth fractal value noise, about 0 to 1, at 3D ``points`` (..., 3). Sampled on a sphere it has
    no seam and no pinched poles, unlike noise painted straight onto a flat map."""
    grid = rng.random((size, size, size), dtype=np.float32)
    flat = points.reshape(-1, 3)
    total = np.zeros(len(flat), dtype=np.float32)
    weight, amplitude = 0.0, 1.0
    for octave in range(octaves):
        q = flat * np.float32(frequency * 2.0**octave) + rng.uniform(0.0, size, 3).astype(np.float32)
        base = np.floor(q)
        t = q - base
        t = t * t * (3.0 - 2.0 * t)                           # smoothstep, so the grid doesn't show
        low = base.astype(np.intp) % size
        high = (low + 1) % size
        value = np.zeros(len(flat), dtype=np.float32)
        for corner in range(8):
            pick = [(high if corner >> k & 1 else low)[:, k] for k in range(3)]
            w = np.ones(len(flat), dtype=np.float32)
            for k in range(3):
                w *= t[:, k] if corner >> k & 1 else 1.0 - t[:, k]
            value += w * grid[pick[0], pick[1], pick[2]]
        total += amplitude * value
        weight += amplitude
        amplitude *= persistence
    return (total / weight).reshape(points.shape[:-1])


def stretch(x: np.ndarray) -> np.ndarray:
    """Spread noise (which bunches up round the middle) out to fill 0 to 1."""
    lo, hi = np.percentile(x, [1.0, 99.0])
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ramp(x: np.ndarray, stops) -> np.ndarray:
    """Colours (..., 3) float32 for values ``x``, blended between ``stops``: ((x, (r, g, b)), ...)."""
    xs = [s for s, _ in stops]
    return np.stack([np.interp(x, xs, [c[k] for _, c in stops]) for k in range(3)], axis=-1).astype(np.float32)


def blend(base: np.ndarray, colour, amount: np.ndarray) -> np.ndarray:
    return base + (np.asarray(colour, dtype=np.float32) - base) * amount[..., None]


def craters(points: np.ndarray, rng: np.random.Generator, count: int, sizes: tuple[float, float]) -> np.ndarray:
    """Relief from ``count`` craters (angular radii in ``sizes`` radians): dark floors, bright rims."""
    flat = points.reshape(-1, 3)
    relief = np.zeros(len(flat), dtype=np.float32)
    centres = rng.normal(size=(count, 3))
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    for centre, size in zip(centres, np.exp(rng.uniform(np.log(sizes[0]), np.log(sizes[1]), count))):
        near = np.flatnonzero(flat @ centre.astype(np.float32) > math.cos(min(1.8 * size, math.pi)))
        x = np.arccos(np.clip(flat[near] @ centre.astype(np.float32), -1.0, 1.0)) / size
        relief[near] += np.where(x < 1.0, -0.35 * (1.0 - x * x), 0.0) + 0.3 * np.exp(-((x - 1.0) / 0.18) ** 2)
    return relief.reshape(points.shape[:-1])


def latitude_degrees(height: int, width: int) -> np.ndarray:
    lat = 90.0 - (np.arange(height) + 0.5) * (180.0 / height)
    return np.repeat(lat[:, None], width, axis=1).astype(np.float32)


def longitude_degrees(height: int, width: int) -> np.ndarray:
    lon = (np.arange(width) + 0.5) * (360.0 / width) - 180.0
    return np.repeat(lon[None, :], height, axis=0).astype(np.float32)


def oval(lat: np.ndarray, lon: np.ndarray, centre: tuple[float, float], size: tuple[float, float]) -> np.ndarray:
    """1 at the middle of an oval storm (``size`` = half-widths in degrees of longitude and latitude), 0 outside."""
    dlon = (lon - centre[1] + 180.0) % 360.0 - 180.0
    d = np.hypot(dlon / size[0], (lat - centre[0]) / size[1])
    return smoothstep(1.0, 0.55, d)


# --------------------------------------------------------------------------- planet kinds

def mix(colour, other, amount: float) -> tuple:
    return tuple(float(a + (b - a) * amount) for a, b in zip(colour, other))


def scaled(colour, factor: float) -> tuple:
    return tuple(float(c * factor) for c in colour)


def banded(colour_stops, rng: np.random.Generator, turbulence: float, streaks: float) -> np.ndarray:
    """A gas giant's bands: colours by latitude (degrees, south to north), their edges made wavy by
    the winds (``turbulence`` degrees) and streaked along them."""
    width, height = MAP_SIZE
    points = sphere_points(width, height)
    lat = latitude_degrees(height, width)
    wave = (fractal(points * np.array([1.0, 1.0, 3.0], np.float32), rng, 2.0, 5) - 0.5) * 2.0
    colour = ramp(lat + turbulence * wave, colour_stops)
    detail = fractal(points * np.array([0.6, 0.6, 5.0], np.float32), rng, 3.0, 5)
    return colour * (1.0 - streaks + 2.0 * streaks * detail)[..., None]


def rocky(rng: np.random.Generator, dark, mid, light, crater_count: int = 50) -> np.ndarray:
    width, height = MAP_SIZE
    points = sphere_points(width, height)
    ground = stretch(fractal(points, rng, 1.8, 6))
    colour = ramp(ground, ((0.0, dark), (0.55, mid), (1.0, light)))
    relief = craters(points, rng, crater_count, (0.02, 0.18))
    return np.clip(colour * (1.0 + 0.45 * relief)[..., None], 0.0, 255.0)


def earthlike(rng: np.random.Generator, sea: float, deep, shallow, lowland, dry, highland, cloudiness: float):
    """Oceans, continents, ice caps and clouds. ``sea`` is the share of the surface under water."""
    width, height = MAP_SIZE
    points = sphere_points(width, height)
    lat = latitude_degrees(height, width)
    warp = (fractal(points, rng, 1.2, 3) - 0.5) * 0.6
    land = fractal(points + warp[..., None], rng, 1.4, 6)
    level = land - np.quantile(land, sea)                       # above 0: land
    depth = np.clip(-level / 0.08, 0.0, 1.0)
    colour = ramp(depth, ((0.0, shallow), (0.35, mix(shallow, deep, 0.6)), (1.0, deep)))
    moisture = fractal(points, rng, 2.2, 4)
    desert = smoothstep(0.42, 0.62, moisture) * smoothstep(40.0, 18.0, abs(lat)) * smoothstep(5.0, 15.0, abs(lat))
    ground = blend(blend(np.broadcast_to(np.array(lowland, np.float32), colour.shape).copy(), dry, desert),
                   highland, smoothstep(0.08, 0.16, level))
    on_land = level > 0
    colour[on_land] = ground[on_land]
    ice = smoothstep(66.0, 74.0, abs(lat) + 8.0 * (fractal(points, rng, 3.0, 3) - 0.5))
    colour = blend(colour, (236, 242, 248), ice)
    ocean = ((~on_land) & (ice < 0.5)).astype(np.float32)
    cloud = fractal(points + 0.9 * warp[..., None], rng, 3.0, 6)
    belts = 0.08 * np.cos(np.radians(lat) * 6.0)                # storm belts and the calm subtropics
    wisps = fractal(points, rng, 9.0, 3)                        # thin, broken edges rather than blobs
    clouds = smoothstep(cloudiness, cloudiness + 0.12, cloud + belts) * (0.5 + 0.5 * wisps) * 0.95
    return colour, clouds.astype(np.float32), ocean


@lru_cache(maxsize=32)
def look(kind: str, colour: tuple = (180, 180, 180)) -> PlanetLook:
    """The look of a planet of this kind (see KINDS), made the first time it's asked for. ``colour``
    tints the made-up kinds."""
    made = make_look(kind, colour)
    return dataclasses.replace(made, colour=np.clip(made.colour, 0.0, 255.0).astype(np.float32))


def make_look(kind: str, colour: tuple) -> PlanetLook:
    rng = np.random.default_rng(KIND_SEEDS.get(kind, zlib.crc32(kind.encode())))   # the same every run
    width, height = MAP_SIZE
    lat, lon = latitude_degrees(height, width), longitude_degrees(height, width)
    points = sphere_points(width, height)
    c = tuple(float(v) for v in colour)
    if kind == "earth":
        surface, clouds, ocean = earthlike(rng, 0.70, (8, 30, 78), (28, 92, 150), (56, 98, 48), (176, 150, 100),
                                           (118, 104, 82), 0.53)
        return PlanetLook(surface, clouds, ocean, (95, 150, 255), 0.75, 0.0, 23.4, 0.997)
    if kind == "mars":
        surface = rocky(rng, (100, 48, 30), (178, 88, 52), (212, 132, 86), crater_count=25)
        caps = smoothstep(76.0, 82.0, abs(lat) + 6.0 * (fractal(points, rng, 3.0, 3) - 0.5))
        return PlanetLook(blend(surface, (240, 236, 232), caps), None, None, (235, 160, 130), 0.3, 0.0, 25.2, 1.026)
    if kind == "mercury":
        return PlanetLook(rocky(rng, (78, 74, 70), (128, 122, 116), (165, 160, 152), crater_count=70),
                          None, None, None, 0.0, 0.0, 0.03, 58.6)
    if kind == "venus":
        stops = ((-90.0, (236, 226, 192)), (-45.0, (222, 200, 150)), (-15.0, (232, 214, 166)),
                 (0.0, (226, 206, 158)), (15.0, (232, 214, 166)), (45.0, (222, 200, 150)), (90.0, (236, 226, 192)))
        return PlanetLook(banded(stops, rng, 9.0, 0.08), None, None, (255, 236, 190), 0.55, 0.15, 177.4, -243.0)
    if kind == "jupiter":
        stops = ((-90.0, (150, 136, 122)), (-60.0, (166, 146, 126)), (-45.0, (200, 176, 146)),
                 (-38.0, (176, 132, 98)), (-30.0, (226, 211, 182)), (-22.0, (214, 190, 156)),
                 (-15.0, (164, 104, 70)), (-8.0, (178, 118, 82)), (-4.0, (236, 222, 196)), (4.0, (226, 206, 176)),
                 (9.0, (160, 100, 66)), (16.0, (182, 126, 86)), (21.0, (231, 216, 186)), (28.0, (186, 142, 106)),
                 (34.0, (226, 211, 182)), (45.0, (192, 166, 136)), (60.0, (166, 146, 126)), (90.0, (150, 136, 122)))
        surface = banded(stops, rng, 2.5, 0.07)
        spot = oval(lat, lon, (-22.0, 40.0), (13.0, 7.0))
        surface = blend(surface, (196, 98, 72), spot)                          # the Great Red Spot
        surface = blend(surface, (238, 230, 214), oval(lat, lon, (-33.0, -60.0), (4.0, 2.5)))   # a white oval
        return PlanetLook(surface, None, None, None, 0.0, 0.35, 3.1, 0.414)
    if kind == "saturn":
        stops = ((-90.0, (168, 162, 142)), (-70.0, (192, 176, 136)), (-50.0, (214, 194, 146)),
                 (-35.0, (226, 206, 156)), (-20.0, (210, 184, 130)), (-10.0, (230, 211, 161)),
                 (0.0, (236, 220, 172)), (10.0, (230, 211, 161)), (20.0, (210, 184, 130)), (35.0, (226, 206, 156)),
                 (50.0, (214, 194, 146)), (70.0, (192, 176, 136)), (90.0, (168, 162, 142)))
        return PlanetLook(banded(stops, rng, 1.5, 0.05), None, None, None, 0.0, 0.3, 26.7, 0.444, saturn_rings(rng))
    if kind == "uranus":
        stops = ((-90.0, (186, 232, 236)), (-40.0, (172, 224, 230)), (0.0, (164, 218, 226)), (40.0, (170, 222, 230)),
                 (90.0, (180, 228, 234)))
        return PlanetLook(banded(stops, rng, 1.0, 0.03), None, None, (180, 235, 240), 0.35, 0.25, 97.8, -0.718)
    if kind == "neptune":
        stops = ((-90.0, (58, 98, 200)), (-45.0, (72, 116, 226)), (-20.0, (50, 88, 198)), (0.0, (66, 106, 220)),
                 (20.0, (52, 90, 200)), (45.0, (72, 116, 226)), (90.0, (58, 98, 200)))
        surface = blend(banded(stops, rng, 3.0, 0.06), (30, 50, 135), oval(lat, lon, (-20.0, 60.0), (10.0, 6.0)))
        streaks = fractal(points * np.array([0.5, 0.5, 4.0], np.float32), rng, 3.0, 5)
        belts = smoothstep(0.55, 0.0, np.minimum(abs(abs(lat) - 25.0), abs(abs(lat) - 48.0)) / 12.0)
        clouds = (smoothstep(0.58, 0.72, streaks) * belts * 0.85).astype(np.float32)
        return PlanetLook(surface, clouds, None, (110, 160, 255), 0.45, 0.3, 28.3, 0.671)
    # Made-up kinds, coloured after the body.
    if kind == "ocean world":
        surface, clouds, ocean = earthlike(rng, 0.88, scaled(c, 0.25), scaled(c, 0.75), (70, 120, 60),
                                           (190, 170, 120), (120, 110, 90), 0.52)
        return PlanetLook(surface, clouds, ocean, mix(c, (255, 255, 255), 0.3), 0.7, 0.0, 18.0, 0.8)
    if kind == "desert world":
        surface = rocky(rng, scaled(c, 0.42), scaled(c, 0.78), mix(c, (255, 255, 255), 0.18), crater_count=15)
        dunes = np.sin(np.radians(lon) * 60.0 + 9.0 * fractal(points, rng, 2.0, 4))
        surface *= (1.0 + 0.05 * dunes)[..., None]
        caps = smoothstep(80.0, 85.0, abs(lat))
        return PlanetLook(blend(surface, (245, 240, 232), caps), None, None, mix(c, (255, 255, 255), 0.4), 0.3,
                          0.0, 31.0, 1.3)
    if kind == "gas giant":
        zone, belt, pole = mix(c, (255, 255, 255), 0.35), scaled(c, 0.68), scaled(c, 0.55)
        stops = ((-90.0, pole), (-55.0, belt), (-40.0, zone), (-28.0, belt), (-18.0, zone), (-8.0, belt), (0.0, zone),
                 (8.0, belt), (18.0, zone), (28.0, belt), (40.0, zone), (55.0, belt), (90.0, pole))
        surface = blend(banded(stops, rng, 3.0, 0.08), scaled(c, 0.5), oval(lat, lon, (-30.0, 0.0), (10.0, 5.5)))
        return PlanetLook(surface, None, None, None, 0.0, 0.35, 8.0, 0.55)
    if kind == "cloud world":
        light, dark = mix(c, (255, 255, 255), 0.3), scaled(c, 0.82)
        stops = ((-90.0, light), (-40.0, dark), (-12.0, light), (0.0, dark), (12.0, light), (40.0, dark),
                 (90.0, light))
        return PlanetLook(banded(stops, rng, 10.0, 0.08), None, None, mix(c, (255, 255, 255), 0.4), 0.6, 0.15,
                          12.0, -2.0)
    if kind == "ice world":
        ice = stretch(fractal(points, rng, 1.6, 5))
        surface = ramp(ice, ((0.0, scaled(c, 0.85)), (0.6, mix(c, (255, 255, 255), 0.45)),
                             (1.0, mix(c, (255, 255, 255), 0.75))))
        ridges = 1.0 - np.abs(2.0 * fractal(points, rng, 2.4, 5) - 1.0)                   # thin lines
        cracks = smoothstep(0.93, 0.985, ridges)
        surface = blend(surface, (150, 108, 92), 0.75 * cracks)                            # like Europa's
        return PlanetLook(surface, None, (1.0 - cracks).astype(np.float32) * 0.5, None, 0.0, 0.0, 5.0, 2.5)
    # Anything else: rocky and cratered, in the body's colour.
    return PlanetLook(rocky(rng, scaled(c, 0.5), scaled(c, 0.85), mix(c, (255, 255, 255), 0.15)), None, None,
                      None, 0.0, 0.0, 10.0, 1.0)


KINDS = ("mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune",
         "ocean world", "desert world", "gas giant", "cloud world", "ice world")
KIND_SEEDS = {kind: 100 + k for k, kind in enumerate(KINDS)}      # so each looks the same every run


def saturn_rings(rng: np.random.Generator, samples: int = 400) -> tuple:
    """Saturn's main rings from the inside out, in planet radii: the faint C ring, the bright B ring,
    the Cassini Division, and the A ring with the Encke Gap; finely striped, as they really are."""
    radii = np.linspace(1.24, 2.27, samples)
    opacity = np.select([radii < 1.53, radii < 1.95, radii < 2.03, (radii > 2.205) & (radii < 2.215)],
                        [0.25, 0.9, 0.08, 0.1], 0.62)
    stripes = 1.0 + 0.3 * (np.convolve(rng.random(samples + 6), np.ones(7) / 7.0, mode="valid") - 0.5)
    colour = np.where((radii < 1.53)[:, None], [[150, 136, 116]],
                      np.where((radii < 1.95)[:, None], [[226, 206, 168]], [[206, 192, 162]])).astype(np.float32)
    return radii.astype(np.float32), colour * stripes[:, None].astype(np.float32), \
        np.clip(opacity * stripes, 0.0, 1.0).astype(np.float32)


def cross(a, b) -> np.ndarray:
    """Cross product of two 3-vectors (np.cross is slow for one pair)."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def orientation(planet: PlanetLook, t: float, turn: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(axis, prime): the planet's spin axis and the direction of its prime meridian at time ``t``
    [s], in world space. The axis leans ``planet.tilt`` degrees from the z axis, towards ``turn``."""
    tilt, turn = math.radians(planet.tilt), math.radians(turn)
    axis = np.array([math.sin(tilt) * math.cos(turn), math.sin(tilt) * math.sin(turn), math.cos(tilt)])
    prime = np.array([math.cos(tilt) * math.cos(turn), math.cos(tilt) * math.sin(turn), -math.sin(tilt)])
    angle = 2.0 * math.pi * t / (planet.day * DAY * SPIN_SLOWDOWN)
    return axis, prime * math.cos(angle) + cross(axis, prime) * math.sin(angle)


# --------------------------------------------------------------------------- drawing

@lru_cache(maxsize=128)
def canvas(radius: float, reach: float) -> tuple:
    """A square of pixels round a planet ``radius`` pixels across its radius, reaching ``reach``
    planet radii from its centre: half-size n, coordinates x (right) and y (up) in planet radii,
    the planet's soft-edged coverage, and the depth of its near surface (camera space: -z is us)."""
    n = int(math.ceil(radius * reach)) + 1
    coords = np.arange(-n, n + 1, dtype=np.float32) / np.float32(radius)
    x, y = np.meshgrid(coords, -coords)
    rho2 = x * x + y * y
    cover = np.clip((1.0 - np.sqrt(rho2)) * radius + 0.5, 0.0, 1.0).astype(np.float32)
    z = -np.sqrt(np.clip(1.0 - rho2, 0.0, 1.0)).astype(np.float32)
    return n, x, y, rho2, cover, z


def draw(planet: PlanetLook, radius: float, axis: np.ndarray, prime: np.ndarray, lights,
         clouds_turned: float = 0.0) -> tuple[np.ndarray, int]:
    """RGBA pixels (2n+1 square, uint8, not premultiplied) of a planet ``radius`` pixels across its
    radius, and n. ``axis`` and ``prime`` are its spin axis and prime meridian in camera space (see
    orientation); ``lights`` a list of (unit direction to a star in camera space, weight), the
    weights adding up to 1. The clouds have drifted ``clouds_turned`` radians eastward."""
    reach = float(planet.rings[0][-1]) if planet.rings is not None else 1.0
    n, x, y, rho2, cover, z = canvas(radius, reach)
    on = np.flatnonzero(cover.ravel() > 0.0)
    nx, ny, nz = x.ravel()[on], y.ravel()[on], z.ravel()[on]
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / norm, ny / norm, nz / norm
    axis, prime = np.asarray(axis, np.float32), np.asarray(prime, np.float32)
    east = cross(axis, prime).astype(np.float32)
    lat = np.arcsin(np.clip(nx * axis[0] + ny * axis[1] + nz * axis[2], -1.0, 1.0))
    lon = np.arctan2(nx * east[0] + ny * east[1] + nz * east[2], nx * prime[0] + ny * prime[1] + nz * prime[2])
    height, width = planet.colour.shape[:2]
    fy = np.clip((0.5 - lat / math.pi) * height - 0.5, 0.0, height - 1.001)
    surface = sample(planet.colour, fy, lon, width)
    shine = sample(planet.ocean, fy, lon, width) if planet.ocean is not None else None
    if planet.clouds is not None:
        sky = sample(planet.clouds, fy, lon + clouds_turned, width)
        surface = surface + (CLOUD_COLOUR - surface) * sky[:, None]
        if shine is not None:
            shine = shine * (1.0 - sky)
    weights = np.array([w for _, w in lights], dtype=np.float32)
    toward = np.array([d for d, _ in lights], dtype=np.float32)              # (lights, 3)
    facing = nx[:, None] * toward[:, 0] + ny[:, None] * toward[:, 1] + nz[:, None] * toward[:, 2]
    lit = np.clip(np.clip(facing, 0.0, None) @ weights, 0.0, 1.0)
    shade = NIGHT + (1.0 - NIGHT) * lit ** 0.85
    sun = toward[int(np.argmax(weights))]                                     # the main star
    sunward = nx * sun[0] + ny * sun[1] + nz * sun[2]
    if planet.limb:
        shade *= np.clip(-nz, 0.0, 1.0) ** planet.limb
    if planet.rings is not None:                                              # the rings' shadow on the planet
        across = float(sun @ axis)
        if abs(across) > 1e-3:
            reach_out = -(nx * axis[0] + ny * axis[1] + nz * axis[2]) / across   # along the ray to the star
            hx, hy, hz = nx + reach_out * sun[0], ny + reach_out * sun[1], nz + reach_out * sun[2]
            shade *= 1.0 - 0.75 * np.where(reach_out > 0, ring_opacity(planet, np.sqrt(hx * hx + hy * hy + hz * hz)),
                                           0.0)
    rgb = surface * shade[:, None]
    if shine is not None:                                                     # sunlight glinting off water
        half = sun + np.array([0.0, 0.0, -1.0], np.float32)
        half /= np.linalg.norm(half)
        glint = np.clip(nx * half[0] + ny * half[1] + nz * half[2], 0.0, 1.0) ** 60 * (sunward > 0)
        rgb += (190.0 * glint * shine)[:, None]
    if planet.atmosphere is not None:                                         # air glowing round the lit edge
        rim = planet.haze * (1.0 - np.clip(-nz, 0.0, 1.0)) ** 3 * np.clip(sunward + 0.3, 0.0, 1.3) / 1.3
        rgb += rim[:, None] * np.array(planet.atmosphere, dtype=np.float32)
    size = 2 * n + 1
    body = np.zeros((size * size, 3), dtype=np.float32)
    body[on] = rgb
    alpha = cover.ravel().copy()
    if planet.rings is not None:
        body, alpha = add_rings(planet, body, alpha, x.ravel(), y.ravel(), rho2.ravel(), z.ravel(), axis, sun)
    out = np.empty((size * size, 4), dtype=np.uint8)
    out[:, :3] = np.clip(body, 0.0, 255.0)
    out[:, 3] = np.clip(alpha * 255.0, 0.0, 255.0)
    return out.reshape(size, size, 4), n


def sample(surface_map: np.ndarray, fy: np.ndarray, lon: np.ndarray, width: int) -> np.ndarray:
    """A map's values at fractional rows ``fy`` and longitudes ``lon`` [radians], blended between the
    four nearest pixels (so edges are smooth however close you look); wraps round in longitude."""
    fx = ((lon / (2.0 * math.pi) + 0.5) * width - 0.5) % width
    x0, y0 = fx.astype(np.intp), fy.astype(np.intp)
    x1, y1 = (x0 + 1) % width, y0 + 1
    tx, ty = (fx - x0).astype(np.float32), (fy - y0).astype(np.float32)
    if surface_map.ndim == 3:
        tx, ty = tx[:, None], ty[:, None]
    top = surface_map[y0, x0] * (1.0 - tx) + surface_map[y0, x1] * tx
    bottom = surface_map[y1, x0] * (1.0 - tx) + surface_map[y1, x1] * tx
    return top * (1.0 - ty) + bottom * ty


def ring_opacity(planet: PlanetLook, r: np.ndarray) -> np.ndarray:
    radii, _, opacity = planet.rings
    return np.interp(r, radii, opacity, left=0.0, right=0.0).astype(np.float32)


def add_rings(planet: PlanetLook, body: np.ndarray, alpha: np.ndarray, x, y, rho2, z, axis, sun):
    """Lay the rings round the planet: in front of it where they're nearer than its surface, behind
    it elsewhere; lit by the star, darker seen from their unlit side, and dark in the planet's shadow."""
    if abs(float(axis[2])) < 1e-3:                       # exactly edge-on: the rings are too thin to see
        return body, alpha
    rz = -(axis[0] * x + axis[1] * y) / axis[2]          # where each pixel's line of sight meets the ring plane
    r = np.sqrt(x * x + y * y + rz * rz)
    radii, colours, _ = planet.rings
    shade = np.stack([np.interp(r, radii, colours[:, k]) for k in range(3)], axis=-1).astype(np.float32)
    ring = ring_opacity(planet, r)
    across = float(sun @ axis)
    light = NIGHT + (1.0 - NIGHT) * min(1.0, 4.0 * abs(across))
    if np.sign(across) != np.sign(-float(axis[2])):     # we see the side the star isn't shining on
        light *= 0.45
    sunward = x * sun[0] + y * sun[1] + rz * sun[2]
    shadow = (sunward < 0) & (r * r - sunward * sunward < 1.0)               # behind the planet, from the star
    tint = shade * (light * np.where(shadow, 0.12, 1.0))[:, None]
    front = (rz < z) | (rho2 >= 1.0)
    over = np.where(front, ring, 0.0)                    # rings in front of the planet cover it...
    under = np.where(front, 0.0, ring)                   # ...the rest show only where the planet doesn't
    premultiplied = body * alpha[:, None]
    premultiplied = tint * over[:, None] + premultiplied * (1.0 - over)[:, None]
    covered = over + alpha * (1.0 - over)
    premultiplied = premultiplied + tint * (under * (1.0 - covered))[:, None]
    covered = covered + under * (1.0 - covered)
    return premultiplied / np.maximum(covered, 1e-6)[:, None], covered
