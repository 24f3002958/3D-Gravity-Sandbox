"""3D viewer for the gravity sandbox, drawn with pygame-ce.

There's no 3D engine underneath. A small orbit camera turns 3D positions into
screen positions (the perspective divide), bodies are drawn far-to-near so
nearer ones cover farther ones, and each planet is shaded pixel by pixel from
the direction of its star(s), so you can see its day and night sides.

Start it with ``python main.py`` and press H in the window for the controls.
"""
from __future__ import annotations

import math
import os
import queue
import threading
import zlib
from dataclasses import dataclass, field
from types import SimpleNamespace

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402
import pygame  # noqa: E402

from . import physics, planets, presets, stars  # noqa: E402
from .units import AU, C_LIGHT, DAY, M_CHANDRASEKHAR, M_SUN, YEAR  # noqa: E402

FPS = 60
MAX_STEPS_PER_FRAME = 250        # physics steps per frame before the sim runs slower than asked
TRAIL_LENGTH = 600               # trail points kept per body (one per frame, so 10 seconds)
MIN_PLANET_PX = 2.5              # bodies never shrink below this many pixels...
MIN_STAR_PX = 4.0
MAX_BODY_PX = 260                # ...or grow beyond this
DEFAULT_LIGHT = np.array([-0.45, 0.55, -0.70]) / np.linalg.norm([-0.45, 0.55, -0.70])

BACKGROUND = (6, 7, 14)
GRID_COLOUR = (24, 28, 44)
TEXT_COLOUR = (226, 229, 240)
DIM_COLOUR = (140, 146, 172)
GOOD_COLOUR = (130, 220, 150)
WARN_COLOUR = (255, 196, 110)
BAD_COLOUR = (255, 120, 110)

PRESET_KEYS = {
    pygame.K_1: "solar",
    pygame.K_2: "solar-live",
    pygame.K_3: "figure8",
    pygame.K_4: "supernova",
    pygame.K_5: "blackhole",
}

DEBRIS_FRAGMENTS = 400           # pieces a star is torn into by a black hole's tides
PHOTON_RING = 2.6                # apparent edge of a black hole's shadow, in horizon radii (3 sqrt(3) / 2)
# The accretion disk round the scene's black hole (only drawn: it isn't part of the physics). Every ray
# of light is bent the way general relativity says (see photon_paths), so the far side of the disk shows
# above and below the shadow, as in the famous renderings of black holes.
DISK_INNER = 3.0                 # [r_s] the disk's inner edge: the innermost stable circular orbit...
DISK_OUTER = 14.0                # ...and its outer edge
DISK_TILT = 18.0                 # [degrees] the disk's tilt from the grid plane, about the y axis
DISK_SPIN = 0.01                 # the disk turns this much as fast as its gas really orbits, so its streaks show
DISK_SHEAR = 2.5                 # [radians per e-fold of radius] its streaks start as trailing spirals
DISK_BEAMING = 1.3               # brightness goes as g^this (g: Doppler and gravitational shift; 4 would be real)
DISK_COLOURS = ((0.15, (50, 20, 14)), (0.35, (140, 68, 40)), (0.55, (200, 125, 82)),   # by temperature,
                (0.75, (228, 176, 136)), (0.95, (244, 222, 200)), (1.2, (255, 247, 238)), # relative to the
                (1.5, (226, 236, 255)))                                                   # inner edge's
HOLE_HAZE = (70, 36, 24)         # the warm glow round the hole and its disk
RING_GLOW = (255, 225, 190)      # the thin photon ring round the shadow
# A smaller black hole gets its own little disk, in bluish purple: the disk round a stellar-mass hole is
# far hotter than one round a giant hole (temperature goes as M^-1/4), so it really is bluer.
SMALL_DISK_COLOURS = ((0.15, (28, 16, 58)), (0.35, (78, 52, 160)), (0.55, (128, 104, 222)),
                      (0.75, (172, 160, 246)), (0.95, (214, 210, 255)), (1.2, (238, 240, 255)),
                      (1.5, (216, 232, 255)))
SMALL_RING_GLOW = (220, 205, 255)
SMALL_HOLE_HAZE = (36, 24, 70)
SMALL_DISK_PIXELS = 96           # a small hole's disk is traced on a picture this many pixels across
DISK_SCALE = 1.5                 # the disk is drawn at 1/1.5 of the screen's resolution or coarser...
DISK_BUDGET = 200000             # ...so that its box covers at most this many of those pixels

SUPERNOVA_ENERGY = 1.5e44        # kinetic energy of the debris [J] (about 10^51 erg, typical of Type Ia)
SUPERNOVA_FRAGMENTS = 30000      # pieces of debris, each drawn as a tiny point of light...
SUPERNOVA_FILAMENTS = 120        # ...most of them strung out along filaments: the walls between this many cells
FILAMENT_HALO = 2.6              # the glow round the filaments: their light, spread over a few pixels
SUPERNOVA_DAYS = 330             # how long the glowing debris is drawn [days]
SPARK_GAIN = 1.3                 # brightness of each point of debris on a filament...
LOOSE_SPARK_GAIN = 0.32          # ...and of the loose ones in between
NOVA_GLOW = (100, 150, 190)      # the supernova's glow at its brightest: a pale cyan-white...
NOVA_GLOW_SIZE = 1.7             # ...reaching out this far, in units of the debris' half-mass radius
GLOW_STEPS = 1024                # the glow's brightness (1 - r)^2, looked up by r^2 in this many steps
GLOW_FALLOFF = (np.clip(1.0 - np.sqrt(np.arange(2 * GLOW_STEPS + 2) / GLOW_STEPS), 0.0, 1.0) ** 2).astype(np.float32)
BLAST_RING = (205, 125, 95)      # the faint ring marking the blast front: dusky orange
SMOKE_PUFFS = 32                 # soft puffs of glowing gas drifting out with the debris
SMOKE_TEXTURES = 4               # different puff shapes
SMOKE_LIGHT = (0.85, 0.35)       # the gas's brightness is a + b x the supernova's (over 1, it glows)
SMOKE_SCALE = 5.0                # smoke and glow are drawn at 1/5 of the screen's resolution or coarser...
SMOKE_BUDGET = 40000             # ...so that the puffs cover at most this many of those coarse pixels
BLAST_SECONDS = 12.0             # slow motion: real seconds for the blast to sweep past the planets
SCREEN_FLASH_FRAMES = 22
STARFIELD_STARS = 8000           # background stars...
SKY_FAINTEST = 6.8               # ...down to about this magnitude, about 3 times more each magnitude fainter...
SKY_FAINT_LEVEL = 24.0           # ...the faintest drawn this bright (out of 255), and each magnitude brighter
SKY_CONTRAST = 0.6               # brighter as flux^0.6, much as the eye sees them
SKY_POINT_LEVEL = 190.0          # stars brighter than this get a glow round them (see stars.point)
SKY_CROWD = 20000                # faint stars making up the Milky Way, where it glows (see stars.crowd)...
SKY_CROWD_LEVEL = (10.0, 40.0)   # ...this bright
SKY_SCALE = 4                    # the Milky Way is worked out for every 4 x 4 pixels and smoothed
# Star-temperature colours from hot to cool, for the star a black hole tears apart: pale blue, white,
# yellow, orange, red, dark red. (The colour scale, and the idea of background stars, are from
# github.com/peteraraujo/supernova, Apache-2.0.)
TEMPERATURE_COLOURS = [
    (15000.0, (170, 221, 255)),
    (8000.0, (255, 255, 255)),
    (5500.0, (255, 255, 0)),
    (4000.0, (255, 136, 0)),
    (3000.0, (255, 0, 0)),
    (2000.0, (85, 0, 0)),
]
# Supernova colours, after the Hubble image of the Crab Nebula: a pale cyan-blue glow inside, and
# filaments of white, cyan, yellow-green, orange and rust red, redder towards the edge. (The Crab is
# a different kind of remnant: its blue glow comes from the pulsar at its heart, which a Type Ia
# doesn't leave behind. Only the colours are borrowed.)
FILAMENT_COLOURS = np.array([
    (226, 234, 240),                          # white
    (130, 200, 228),                          # cyan
    (112, 192, 178),                          # teal
    (186, 210, 132),                          # yellow-green
    (234, 156, 92),                           # orange
    (208, 104, 60),                           # rust
    (178, 62, 44),                            # red
], dtype=np.float32)
FILAMENT_MIX = (                              # how often each of those turns up on a filament, from the
    (0.0, (4, 4, 2, 2, 1, 0, 0)),             # slow middle of the cloud (0) to its fast edge (1)
    (0.4, (2, 2, 2, 3, 2, 1, 0)),
    (0.65, (0, 1, 1, 3, 4, 3, 1)),
    (1.0, (0, 0, 0, 2, 3, 5, 4)),
)
LOOSE_COLOURS = ((0.0, (150, 215, 240)), (0.45, (110, 180, 205)), (0.7, (150, 118, 95)), (1.0, (170, 95, 65)))
SMOKE_TINTS = np.array([                      # the glowing gas: cyan-blue inside, teal, olive and rust further out
    (80, 160, 210),
    (90, 150, 140),
    (130, 120, 70),
    (150, 75, 50),
], dtype=np.float32)
SMOKE_MIX = ((0.0, (1, 0, 0, 0)), (0.45, (3, 2, 1, 0)), (0.7, (0, 1, 2, 3)), (1.0, (0, 0, 1, 4)))
DEBRIS_HOT_WHITE = 0.55                       # hot debris glows this far from its colour towards white...
DEBRIS_STOPS = (9000.0, 13000.0)              # [K] ...from none at the first temperature to all of it at the second

COLLISION_MODES = ("real size", "drawn size", "off")
COLLISION_HELP = {
    "real size": "Collisions at real sizes: bodies merge only if their actual surfaces touch (rare).",
    "drawn size": "Collisions at drawn sizes: bodies merge when the spheres on screen touch (much more often).",
    "off": "Collisions off: bodies pass through each other.",
}
FLASH_FRAMES = 50                # how long a collision flash lasts

HELP_LINES = [
    ("drag mouse", "rotate the view"),
    ("mouse wheel", "zoom"),
    ("1 2 3 4 5", "solar system / today's sky (JPL) / figure-8 / supernova / black hole"),
    ("space", "pause"),
    ("up / down", "double / halve the speed"),
    ("R", "restart the preset"),
    ("I", "switch integrator"),
    ("K", "collisions: real size / drawn size / off"),
    ("F / shift+F", "follow next / previous body"),
    ("T / C", "trails on/off / clear trails"),
    ("L / G", "labels / grid on/off"),
    ("[ / ]", "smaller / bigger bodies"),
    ("H", "hide this help"),
    ("esc", "quit"),
]


# --------------------------------------------------------------------------- small helpers

def dim(colour, factor: float) -> tuple[int, int, int]:
    return tuple(int(c * factor) for c in colour)


def mix(a, b, t: float) -> tuple[int, int, int]:
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def nice_step(x: float) -> float:
    """Largest of 1, 2 or 5 times a power of ten that is <= x (for grid spacing)."""
    power = 10.0 ** math.floor(math.log10(x))
    for mantissa in (5, 2, 1):
        if mantissa * power <= x:
            return mantissa * power
    return power


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds / 60:.0f} min"
    if seconds < 2 * DAY:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / DAY:.1f} d"


def format_time(seconds: float) -> str:
    if seconds < 10 * DAY:
        return f"{seconds / 3600:,.1f} hours ({seconds / DAY:.2f} days)"
    return f"{seconds / DAY:,.1f} days ({seconds / YEAR:.2f} years)"


def format_speed(days_per_second: float) -> str:
    if days_per_second < 1:
        return f"{days_per_second * 24:.3g} hours/s"
    return f"{days_per_second:.3g} days/s"


def to_surface(pixels: np.ndarray, fmt: str) -> pygame.Surface:
    height, width = pixels.shape[:2]
    return pygame.image.frombytes(np.ascontiguousarray(pixels).tobytes(), (width, height), fmt)


def covered_pixels(x: float, y: float, r: float, w: int, h: int) -> tuple[int, int, int, int]:
    """(x0, x1, y0, y1): the pixels of a w x h grid whose centres lie within r of (x, y) in x and in y."""
    return (max(math.ceil(x - r - 0.5), 0), min(math.floor(x + r - 0.5) + 1, w),
            max(math.ceil(y - r - 0.5), 0), min(math.floor(y + r - 0.5) + 1, h))


def plot_points(surface: pygame.Surface, xy: np.ndarray, colours: np.ndarray) -> None:
    """Single-pixel points at positions ``xy`` in RGB ``colours`` (0-255). Where points share a pixel,
    the last one shows, so a dense crowd of coloured points keeps its colour instead of adding up to white."""
    width, height = surface.get_size()
    with np.errstate(invalid="ignore"):
        x, y = np.rint(xy[:, 0]), np.rint(xy[:, 1])
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)      # also drops NaNs
    rgb = np.minimum(colours[inside], 255.0).astype(np.uint32)
    r, g, b, _ = surface.get_shifts()
    pixels = pygame.surfarray.pixels2d(surface)      # one 32-bit write per point: quicker than three
    pixels[x[inside].astype(np.intp), y[inside].astype(np.intp)] = \
        (rgb[:, 0] << r) | (rgb[:, 1] << g) | (rgb[:, 2] << b) | surface.get_masks()[3]
    del pixels                                       # unlocks the surface


# --------------------------------------------------------------------------- supernova look

def temperature_colour(kelvin: np.ndarray) -> np.ndarray:
    """RGB (0-255 floats) for each temperature, blended along TEMPERATURE_COLOURS in log T."""
    stops = sorted(TEMPERATURE_COLOURS)
    log_t = np.log([t for t, _ in stops])
    rgb = np.array([c for _, c in stops], dtype=float)
    x = np.log(np.clip(kelvin, stops[0][0], stops[-1][0]))
    return np.stack([np.interp(x, log_t, rgb[:, k]) for k in range(3)], axis=-1)


def colour_ramp(x: np.ndarray, stops) -> np.ndarray:
    """RGB (float32) for each x, blended linearly between ``stops``: ((x, (r, g, b)), ...)."""
    xs = [s for s, _ in stops]
    return np.stack([np.interp(x, xs, [c[k] for _, c in stops]) for k in range(3)], axis=-1).astype(np.float32)


def pick_by_mix(x: float, mix, rng: np.random.Generator) -> int:
    """A random index, weighted by the weights in ``mix`` ((x, weights), ...) interpolated at ``x``."""
    weights = np.array([np.interp(x, [s for s, _ in mix], [w[k] for _, w in mix]) for k in range(len(mix[0][1]))])
    return int(rng.choice(len(weights), p=weights / weights.sum()))


def debris_whiteness(log_kelvin: np.ndarray) -> np.ndarray:
    """0 to 1: how far towards its whitest a fragment at this temperature (as log K) glows (DEBRIS_STOPS)."""
    cool_t, hot_t = np.log(DEBRIS_STOPS).astype(np.float32)
    return np.clip((log_kelvin - cool_t) * np.float32(1.0 / (hot_t - cool_t)), 0.0, 1.0)


def debris_colour(kelvin: np.ndarray, base: np.ndarray) -> np.ndarray:
    """RGB (0-255 floats) for supernova fragments of colour ``base`` at these temperatures: whitened by
    up to DEBRIS_HOT_WHITE while they're hot, their own colour once they've cooled."""
    hot = debris_whiteness(np.log(np.asarray(kelvin, dtype=np.float32)))[:, None]
    return base + hot * np.float32(DEBRIS_HOT_WHITE) * (np.float32(255.0) - base)


def value_noise(rng: np.random.Generator, cells: int, size: int) -> np.ndarray:
    """Smooth random noise from 0 to 1 on a size x size grid, with about ``cells`` bumps across it."""
    grid = rng.random((cells + 1, cells + 1))
    t = np.arange(size) * (cells / size)
    i = t.astype(int)
    f = t - i
    f = f * f * (3.0 - 2.0 * f)                      # smoothstep, so the grid cells don't show
    rows = grid[i] * (1.0 - f)[:, None] + grid[i + 1] * f[:, None]
    return rows[:, i] * (1.0 - f) + rows[:, i + 1] * f


def smoke_textures(rng: np.random.Generator, count: int = SMOKE_TEXTURES, size: int = 128) -> np.ndarray:
    """Puffs of smoke, as (count, size, size) thicknesses from 0 to 1: soft round blobs roughened by
    fractal noise, so that overlapping puffs look billowy. Zero all round the edge."""
    coords = (np.arange(size) + 0.5) / size * 2.0 - 1.0
    body = np.clip(1.0 - np.hypot(*np.meshgrid(coords, coords)) ** 2, 0.0, 1.0) ** 2
    puffs = []
    for _ in range(count):
        noise = sum(value_noise(rng, cells, size) * 0.55**k for k, cells in enumerate((3, 6, 12, 24, 48)))
        noise = (noise - noise.min()) / (noise.max() - noise.min())
        puff = np.clip(body * (0.2 + 1.6 * noise) - 0.3, 0.0, None)      # the noise eats into the edges
        puffs.append((puff / puff.max()) ** 1.3)                           # thin edges thinner: less haze
    return np.array(puffs, dtype=np.float32)


def glow_colour(age_days: float) -> np.ndarray:
    """The supernova's glow: white-hot at first, settling to NOVA_GLOW's pale cyan over the first weeks."""
    cyan = np.array(NOVA_GLOW, dtype=np.float32)
    return cyan + np.float32(0.8 * math.exp(-age_days / 4.0)) * (np.float32(255.0) - cyan)


def smoke_opacity(age_days: float) -> float:
    """0 to 1: the smoke billows up within an hour or two of the blast, then thins out over months."""
    return (1.0 - math.exp(-age_days / 0.04)) * (0.3 + 0.7 * math.exp(-age_days / 60.0))


def smoke_swell(age_days: float) -> float:
    """How much bigger the smoke puffs have grown than the debris cloud: 1 at first, 1.4 after months."""
    return 1.0 + 0.4 * age_days / (age_days + 25.0)


def debris_temperature(age_days: float) -> float:
    """Rough temperature [K] of supernova debris: about 15,000 K at first, cooling to 4,000 K over months."""
    return 4000.0 + 11000.0 * math.exp(-age_days / 35.0)


def supernova_light(age_days: float) -> float:
    """Brightness from 0 to 1: a first glow from the shock-heated gas, then the main peak about
    18 days later, powered by radioactive nickel and cobalt decaying, then a slow fade."""
    early = 0.9 * math.exp(-age_days / 3.0)
    rise = 1.0 - math.exp(-(age_days / 12.0) ** 2)
    decay = 0.75 * math.exp(-age_days / 25.0) + 0.25 * math.exp(-age_days / 111.0)
    return min(1.0, max(early, rise * decay / 0.517))


def supernova_fade(age_days: float) -> float:
    """1, then fading to 0 near SUPERNOVA_DAYS so the debris disappears smoothly."""
    late = max(age_days - (SUPERNOVA_DAYS - 110.0), 0.0)
    return math.exp(-(late / 60.0) ** 2)


# --------------------------------------------------------------------------- black hole look

@dataclass
class PhotonPaths:
    """How light bends round a non-spinning black hole, worked out once (in horizon radii r_s).

    A ray coming in from far away with impact parameter b (its distance of closest approach if it
    went straight) stays in one plane through the hole. Its distance r there, as a function of the
    angle psi it has swept round the hole since it came in, follows the Schwarzschild orbit
    equation for light, u'' + u = (3/2) u^2 with u = r_s / r. Rays with b below 3 sqrt(3) / 2
    (about 2.6) fall in; the rest swing round and leave, the closer ones looping right round.
    ``u[i, j]`` is u for impact parameter ``b[i]`` at psi = j * ``step``; rays that have fallen in
    hold u = 1 from then on and rays that have left hold u = 0.
    """

    b: np.ndarray
    step: float
    u: np.ndarray

    @classmethod
    def compute(cls, b_max: float, count: int = 1024, psi_max: float = 3.0 * math.pi,
                samples: int = 1400, substeps: int = 2) -> "PhotonPaths":
        b = np.linspace(b_max / count, b_max, count)
        u, du = np.zeros(count), 1.0 / b                   # u' = 1/b far away: a straight line at distance b
        table = np.zeros((count, samples + 1), dtype=np.float32)
        h = psi_max / samples / substeps
        done = np.zeros(count, dtype=bool)
        for j in range(samples):
            for _ in range(substeps):                       # 4th-order Runge-Kutta on (u, u')
                k1u, k1v = du, 1.5 * u * u - u
                u2, v2 = u + 0.5 * h * k1u, du + 0.5 * h * k1v
                k2u, k2v = v2, 1.5 * u2 * u2 - u2
                u3, v3 = u + 0.5 * h * k2u, du + 0.5 * h * k2v
                k3u, k3v = v3, 1.5 * u3 * u3 - u3
                u4, v4 = u + h * k3u, du + h * k3v
                k4u, k4v = v4, 1.5 * u4 * u4 - u4
                live = ~done
                u = np.where(live, u + h / 6.0 * (k1u + 2 * k2u + 2 * k3u + k4u), u)
                du = np.where(live, du + h / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v), du)
                fell, left = live & (u >= 1.0), live & (u <= 0.0) & (j > 0)
                u[fell], u[left] = 1.0, 0.0
                done |= fell | left
            table[:, j + 1] = u
        return cls(b, psi_max / samples, table)

    def lookup(self, b: np.ndarray, psi: np.ndarray) -> np.ndarray:
        """u at impact parameters ``b`` and swept angles ``psi`` (bilinear; 0, gone, past the table)."""
        fb = np.clip(b / self.b[0] - 1.0, 0.0, len(self.b) - 1.001)
        fp = psi / self.step
        inside = (fp >= 0) & (fp < self.u.shape[1] - 1)
        fp = np.where(inside, fp, 0.0)
        i, j = fb.astype(np.intp), fp.astype(np.intp)
        tb, tp = (fb - i).astype(np.float32), (fp - j).astype(np.float32)
        u = self.u
        top = u[i, j] * (1 - tp) + u[i, j + 1] * tp
        bottom = u[i + 1, j] * (1 - tp) + u[i + 1, j + 1] * tp
        return np.where(inside, top * (1 - tb) + bottom * tb, np.float32(0.0))


def disk_texture(rng: np.random.Generator, rings: int = 160, around: int = 720) -> np.ndarray:
    """Streaks for the accretion disk, (rings, around) from about 0.3 to 1.5: fine detail across the
    disk and long smooth arcs round it, as gas sheared out by its orbit, plus a few brighter knots."""
    texture = np.ones((rings, around), dtype=np.float32)
    for cells_r, cells_a, weight in ((8, 5, 0.4), (24, 10, 0.35), (64, 20, 0.3), (150, 36, 0.2)):
        grid = rng.random((cells_r + 1, cells_a))
        tr = np.arange(rings) * (cells_r / rings)
        ta = np.arange(around) * (cells_a / around)
        i, j = tr.astype(int), ta.astype(int)
        fr, fa = tr - i, ta - j
        fr, fa = fr * fr * (3 - 2 * fr), fa * fa * (3 - 2 * fa)
        rows = grid[i] * (1 - fr)[:, None] + grid[i + 1] * fr[:, None]
        layer = rows[:, j] * (1 - fa) + rows[:, (j + 1) % cells_a] * fa       # wraps round the disk
        texture += weight * (layer - 0.5) * 2.0
    return np.clip(texture, 0.3, 1.5)


@dataclass(frozen=True)
class DiskLook:
    """How an accretion disk looks: which way it faces (its axis, and a direction in its plane, as unit
    vectors in world space), its inner and outer edges [r_s], its colours by temperature (see
    DISK_COLOURS), and the colours of its photon ring and of the haze round it."""

    normal: tuple
    across: tuple
    inner: float
    outer: float
    colours: tuple
    ring: tuple
    haze: tuple

    @classmethod
    def tilted(cls, tilt: float, turn: float, inner: float, outer: float, colours, ring, haze) -> "DiskLook":
        """A disk whose axis leans ``tilt`` degrees from straight up, towards ``turn`` degrees round from x."""
        t, a = math.radians(tilt), math.radians(turn)
        return cls((math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)),
                   (math.cos(t) * math.cos(a), math.cos(t) * math.sin(a), -math.sin(t)),
                   inner, outer, colours, ring, haze)


BIG_DISK = DiskLook.tilted(DISK_TILT, 0.0, DISK_INNER, DISK_OUTER, DISK_COLOURS, RING_GLOW, HOLE_HAZE)
SMALL_DISK = DiskLook.tilted(-16.0, 0.0, 3.0, 9.0, SMALL_DISK_COLOURS, SMALL_RING_GLOW, SMALL_HOLE_HAZE)


# --------------------------------------------------------------------------- camera

@dataclass
class Camera:
    """Orbits around ``target``. Angles in radians, distances in AU."""

    yaw: float = math.radians(-90.0)
    pitch: float = math.radians(40.0)
    distance: float = 5.0
    target: np.ndarray = field(default_factory=lambda: np.zeros(3))
    fov: float = math.radians(50.0)

    def rotate(self, dx: float, dy: float) -> None:
        self.yaw -= dx * 0.006
        limit = math.radians(89.0)
        self.pitch = min(max(self.pitch + dy * 0.006, -limit), limit)

    def zoom(self, clicks: float) -> None:
        self.distance = min(max(self.distance * 0.88**clicks, 1e-4), 5e3)


class View:
    """The camera transform for one frame: world (AU) -> camera space -> pixels.

    Camera space has x to the right, y up and z = depth in front of the camera.
    """

    def __init__(self, camera: Camera, size: tuple[int, int]):
        width, height = size
        back = np.array([
            math.cos(camera.pitch) * math.cos(camera.yaw),
            math.cos(camera.pitch) * math.sin(camera.yaw),
            math.sin(camera.pitch),
        ])
        forward = -back
        right = np.cross(forward, (0.0, 0.0, 1.0))
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        self.eye = camera.target + camera.distance * back
        self.rotation = np.stack([right, up, forward])
        self.focal = 0.5 * height / math.tan(0.5 * camera.fov)     # pixels per unit at depth 1
        self.centre = np.array([0.5 * width, 0.5 * height])
        self.near = 0.01 * camera.distance

    def to_camera(self, points: np.ndarray) -> np.ndarray:
        return (points - self.eye) @ self.rotation.T

    def to_screen(self, camera_points: np.ndarray) -> np.ndarray:
        """Perspective divide. Only meaningful for points in front of the camera (z > near)."""
        xy = camera_points[..., :2] * (self.focal / camera_points[..., 2:3])
        return self.centre + xy * np.array([1.0, -1.0])            # screen y points down


def draw_segments(surface, view: View, starts: np.ndarray, ends: np.ndarray, colours) -> None:
    """Draw many straight 3D lines at once, each clipped where it passes behind the camera.
    (Straight lines stay straight in perspective, so the two end points are all we need.)"""
    a, b = view.to_camera(starts), view.to_camera(ends)
    za, zb = a[:, 2], b[:, 2]
    keep = (za > view.near) | (zb > view.near)
    with np.errstate(divide="ignore", invalid="ignore"):          # rows that divide by zero aren't used
        a = np.where((za <= view.near)[:, None], a + (b - a) * ((view.near - za) / (zb - za))[:, None], a)
        b = np.where((zb <= view.near)[:, None], b + (a - b) * ((view.near - zb) / (a[:, 2] - zb))[:, None], b)
    pa = np.clip(view.to_screen(a[keep]), -1e5, 1e5).tolist()
    pb = np.clip(view.to_screen(b[keep]), -1e5, 1e5).tolist()
    colours = [colours] * len(pa) if isinstance(colours, tuple) else [c for c, k in zip(colours, keep) if k]
    screen = pygame.FRect(surface.get_rect())
    for p, q, colour in zip(pa, pb, colours):
        on_screen = screen.clipline(p, q)          # drawing a line far off screen is slow, so trim it first
        if on_screen:
            pygame.draw.line(surface, colour, *on_screen)


def draw_polyline(surface, view: View, points: np.ndarray, colour, antialias: bool = False) -> None:
    """Draw a 3D polyline, leaving out the parts behind the camera."""
    if len(points) < 2:
        return
    cam = view.to_camera(points)
    visible = np.flatnonzero(cam[:, 2] > view.near)
    if len(visible) < 2:
        return
    screen = np.clip(view.to_screen(cam[visible]), -1e5, 1e5)
    draw = pygame.draw.aalines if antialias else pygame.draw.lines
    start = 0
    for end in [*(np.flatnonzero(np.diff(visible) > 1) + 1), len(visible)]:
        if end - start >= 2:
            draw(surface, colour, False, screen[start:end].tolist())
        start = end


# --------------------------------------------------------------------------- trails and sprites

class Trails:
    """Ring buffer of recent positions (AU) for every body."""

    def __init__(self, bodies: int, length: int = TRAIL_LENGTH):
        self.points = np.zeros((bodies, length, 3))
        self.length = length
        self.count = 0
        self.head = 0

    def add(self, positions: np.ndarray) -> None:
        self.points[:, self.head] = positions
        self.head = (self.head + 1) % self.length
        self.count = min(self.count + 1, self.length)

    def clear(self) -> None:
        self.count = 0
        self.head = 0

    def remove(self, index: int) -> None:
        """Forget one body's trail (after it was absorbed in a collision)."""
        self.points = np.delete(self.points, index, axis=0)

    def ordered(self) -> np.ndarray:
        """Array of shape (bodies, count, 3), oldest point first."""
        order = (np.arange(self.count) + self.head - self.count) % self.length
        return self.points[:, order]


@dataclass
class Flash:
    """A burst drawn where two bodies collided."""

    position: np.ndarray             # AU
    colour: tuple[int, int, int]
    age: int = 0                     # frames since the collision


@dataclass
class Smoke:
    """Soft puffs of glowing gas drifting out with a supernova's debris, a little slower than the
    fragments: cyan-blue in the middle of the cloud, olive and rust towards the edge. Only drawn:
    the gas isn't part of the physics."""

    directions: np.ndarray           # (S, 3) unit vectors
    speeds: np.ndarray               # (S,) [m/s]
    sizes: np.ndarray                # (S,) radius of each puff, as a fraction of the blast front's distance
    tint: np.ndarray                 # (S,) which of SMOKE_TINTS each puff is
    thickness: np.ndarray            # (S,) optical depth through the middle of each puff
    texture: np.ndarray              # (S,) which of the smoke textures each puff uses

    @classmethod
    def create(cls, ejecta: physics.Ejecta, rng: np.random.Generator, count: int = SMOKE_PUFFS) -> "Smoke":
        pick = rng.integers(0, len(ejecta.speeds), count)          # follow the debris, filaments and all
        directions = ejecta.directions[pick] + 0.2 * rng.normal(size=(count, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        speeds = ejecta.speeds[pick] * rng.uniform(0.3, 1.0, count)
        depth = np.searchsorted(ejecta.speeds, speeds) / len(ejecta.speeds)     # how far out, 0 to 1
        tint = np.array([pick_by_mix(x, SMOKE_MIX, rng) for x in depth])
        sizes = rng.uniform(0.10, 0.22, count) * (1.2 - 0.6 * depth)             # smaller, fainter wisps further out
        thickness = rng.uniform(0.25, 0.6, count) * (1.0 - 0.6 * depth)
        return cls(directions, speeds, sizes, tint, thickness, rng.integers(0, SMOKE_TEXTURES, count))

    def positions(self, ejecta: physics.Ejecta, t: float) -> np.ndarray:
        return ejecta.centre_at(t) + self.directions * (self.speeds * ejecta.age(t))[:, None]


@dataclass
class Supernova:
    """How a supernova is drawn. Its debris (physics.Ejecta) is also part of the physics."""

    ejecta: physics.Ejecta
    heat: np.ndarray                 # (P,) temperature factor per fragment: the slow inner debris is hottest
    colour: np.ndarray               # (P, 3) the colour each fragment cools to (its filament's, if it's on one)
    gain: np.ndarray                 # (P,) brightness: filaments are brighter than the loose fragments
    smoke: Smoke
    front_speed: float               # speed of the leading edge of the debris [m/s]
    frames: int = 0                  # real frames since the explosion, for the first flash
    # Worked out once, for drawing tens of thousands of fragments quickly: in reverse speed order (so the slowest,
    # hottest ones are drawn last, on top), as float32: velocity [AU/s], log of the heat factor,
    # colour, how much whiter it gets when hot, and brightness.
    drawing: tuple = ()
    points: tuple = ()               # (key, screen positions, colours) of the frame last drawn

    @classmethod
    def create(cls, ejecta: physics.Ejecta, rng: np.random.Generator) -> "Supernova":
        # Speeds are sorted, so a fragment's rank says how far out it is: the slow inner debris stays
        # hottest, and the colours run from white and cyan in the middle to rust red at the edge.
        count = len(ejecta.speeds)
        rank = np.arange(count) / max(count - 1, 1)
        strands = ejecta.strands if ejecta.strands is not None else np.full(count, -1)
        colour = colour_ramp(rank, LOOSE_COLOURS)
        gain = np.full(count, LOOSE_SPARK_GAIN, dtype=np.float32)
        on = strands >= 0
        if on.any():                                                # each filament is one colour
            depth = np.bincount(strands[on], rank[on]) / np.maximum(np.bincount(strands[on]), 1)
            palette = FILAMENT_COLOURS[[pick_by_mix(float(x), FILAMENT_MIX, rng) for x in depth]]
            colour[on] = palette[strands[on]]
            gain[on] = SPARK_GAIN
        heat = 1.45 - 1.1 * rank
        velocity = ejecta.directions * (ejecta.speeds / AU)[:, None]
        drawing = tuple(np.ascontiguousarray(a[::-1], dtype=np.float32) for a in (
            *velocity.T, np.log(heat), colour, DEBRIS_HOT_WHITE * (255.0 - colour), gain))
        return cls(ejecta, heat=heat, colour=colour, gain=gain, smoke=Smoke.create(ejecta, rng),
                   front_speed=float(np.quantile(ejecta.speeds, 0.95)), drawing=drawing)

    def screen_points(self, view: "View", t: float) -> tuple[np.ndarray, np.ndarray]:
        """Where each fragment is on screen (float32 (P, 2), NaN when behind the camera) and its colour
        this frame, slowest last. Worked out once per frame and kept for anything else that needs it."""
        key = (t, view.eye.tobytes(), view.rotation.tobytes(), view.focal, view.centre.tobytes())
        if self.points and self.points[0] == key:
            return self.points[1], self.points[2]
        vx, vy, vz, log_heat, colour, whiten, gain = self.drawing
        age = self.ejecta.age(t)
        offset = (self.ejecta.centre_at(t) / AU - view.eye) @ view.rotation.T
        r = view.rotation * age                                     # velocity [AU/s] to camera-space position
        x, y, z = ((vx * np.float32(a) + vy * np.float32(b) + vz * np.float32(c) + np.float32(d))
                   for (a, b, c), d in zip(r, offset))
        ahead = z > view.near
        everywhere = bool(ahead.all())                              # the usual case: none behind the camera
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.float32(view.focal) / z if everywhere else np.where(ahead, np.float32(view.focal) / z,
                                                                           np.float32(np.nan))
        sx = np.float32(view.centre[0]) + x * scale
        sy = np.float32(view.centre[1]) - y * scale
        if everywhere:
            bounds = (float(sx.min()), float(sx.max()), float(sy.min()), float(sy.max()))
        elif ahead.any():
            bounds = (float(sx[ahead].min()), float(sx[ahead].max()), float(sy[ahead].min()), float(sy[ahead].max()))
        else:
            bounds = (0.0, -1.0, 0.0, -1.0)
        age_days = age / DAY
        hot = debris_whiteness(np.float32(math.log(debris_temperature(age_days))) + log_heat)
        brightness = gain * np.float32(supernova_fade(age_days) * (0.3 + 0.7 * supernova_light(age_days)))
        colours = (colour + hot[:, None] * whiten) * brightness[:, None]
        self.points = (key, np.column_stack([sx, sy]), colours, bounds)
        return self.points[1], colours

    def screen_bounds(self, view: "View", t: float) -> tuple[float, float, float, float]:
        """(left, right, top, bottom) on screen of the fragments in front of the camera (empty if none)."""
        self.screen_points(view, t)
        return self.points[3]


class Starfield:
    """The sky: thousands of stars and the Milky Way (see stars.py), infinitely far away, so they turn
    with the camera but never shift. It's drawn into a picture that's kept until the camera turns
    (or the black hole bending their light moves), so most frames just copy it onto the screen."""

    def __init__(self, rng: np.random.Generator, count: int = STARFIELD_STARS):
        self.directions = stars.star_directions(rng, count)
        magnitude = SKY_FAINTEST + np.log10(1.0 - rng.random(count)) / 0.5
        level = SKY_FAINT_LEVEL * 10.0 ** (0.4 * SKY_CONTRAST * (SKY_FAINTEST - magnitude))
        self.colours = stars.star_colours(rng, count) / 255.0 * level[:, None]
        self.milky_way = stars.milky_way()
        low, high = SKY_CROWD_LEVEL
        crowd = low + (high - low) * rng.random(SKY_CROWD) ** 2
        self.directions = np.vstack([self.directions, stars.crowd(rng, SKY_CROWD, self.milky_way)])
        self.colours = np.vstack([self.colours, stars.star_colours(rng, SKY_CROWD) / 255.0 * crowd[:, None]])
        self.directions, self.colours = self.directions.astype(np.float32), self.colours.astype(np.float32)
        self._glow = self.milky_way.reshape(-1, 3)              # its map, flat, for quick look-ups
        self._picture: pygame.Surface | None = None             # the sky as last drawn
        self._key: tuple | None = None                          # ...for this camera (see draw)
        self._moving = False                                    # whether the camera moved last frame
        self._rough = False                                     # whether the picture was drawn quickly, while it moved
        self._rays: dict[tuple, np.ndarray] = {}
        self._small: dict[tuple, pygame.Surface] = {}
        self._points: dict[tuple, tuple] = {}
        self.turn = 0.0                                         # the sky turned about the vertical [degrees]

    def draw(self, surface: pygame.Surface, view: "View", lens: tuple[np.ndarray, float] | None = None) -> None:
        """Cover ``surface`` with the sky. ``lens`` = (black hole position [AU], its horizon radius
        [AU]) bends the light round it. While the camera keeps moving, the Milky Way is drawn
        coarser (it's soft, so it hardly shows), and properly again once it stops."""
        key = (surface.get_size(), tuple(np.round(view.rotation, 4).ravel()), round(view.focal, 1), self.turn)
        if lens is not None:
            hole = view.to_camera(lens[0][np.newaxis, :])[0]
            key += (tuple(np.round(hole / max(float(np.linalg.norm(hole)), 1e-30), 4)),
                    round(math.log(max(float(np.linalg.norm(hole)) / lens[1], 1e-30)), 3))
        if key != self._key:
            self._rough = self._moving
            self.render(surface, view, lens, rough=self._rough)
            self._key, self._moving = key, True
        else:
            if self._rough:
                self.render(surface, view, lens)
                self._rough = False
            self._moving = False
        surface.blit(self._picture, (0, 0))

    def render(self, screen: pygame.Surface, view: "View", lens, rough: bool = False) -> None:
        """Draw the sky as seen through ``view`` into self._picture (in ``screen``'s pixel format,
        so copying it over is quick): the Milky Way, worked out for every SKY_SCALE x SKY_SCALE
        pixels (three times that if ``rough``) and smoothed, then the stars."""
        width, height = size = screen.get_size()
        turn = math.radians(self.turn)
        spin = np.array([[math.cos(turn), -math.sin(turn), 0.0], [math.sin(turn), math.cos(turn), 0.0], [0.0, 0.0, 1.0]])
        rotation = (view.rotation @ spin).astype(np.float32)     # from the sky's own frame to camera space
        step = SKY_SCALE * (3 if rough else 1)
        cols, rows = -(-width // step), -(-height // step)
        rays, dark = self.rays(size, view.focal, step), None
        if lens is not None:
            rays, dark = self.unlensed(rays, view, *lens)
        sky = self.glow_along(rays @ rotation) + np.array(BACKGROUND, dtype=np.float32)
        if dark is not None:
            sky[dark] = 0.0                                       # no light comes out of the shadow
        if (cols, rows) not in self._small:
            self._small[(cols, rows)] = pygame.Surface((cols, rows), 0, screen)
        small = self._small[(cols, rows)]
        pygame.surfarray.blit_array(small, np.clip(sky, 0.0, 255.0).astype(np.uint8).reshape(rows, cols, 3)
                                    .transpose(1, 0, 2))
        if self._picture is None or self._picture.get_size() != size:
            self._picture = pygame.Surface(size, 0, small)
        picture = self._picture
        pygame.transform.smoothscale(small, size, picture)

        cam = self.directions @ rotation.T                        # rotation only: the stars are at infinity
        colours = self.colours
        if lens is not None:
            seen = self.could_be_seen(cam, view, *lens)
            cam, colours = self.lensed(cam[seen], colours[seen], view, *lens)
        depth = cam[:, 2]
        scale = np.float32(view.focal) / np.maximum(depth, np.float32(0.05))
        x = np.float32(view.centre[0]) + cam[:, 0] * scale
        y = np.float32(view.centre[1]) - cam[:, 1] * scale
        shown = np.flatnonzero((depth > 0.05) & (x >= 0) & (x < width) & (y >= 0) & (y < height))
        x, y, colours = x[shown], y[shown], colours[shown]
        px, py = x.astype(np.intp), y.astype(np.intp)             # a pixel each (if two share a pixel, which is
        pixels = pygame.surfarray.pixels3d(picture)               # rare, one of them wins)...
        pixels[px, py] = np.minimum(pixels[px, py] + colours, 255.0)
        del pixels                                                # (unlocks the picture)
        bright = np.flatnonzero(colours.max(axis=1) > SKY_POINT_LEVEL)   # ...and a glow round the bright ones
        for sx, sy, colour in zip(x[bright].tolist(), y[bright].tolist(), colours[bright]):
            sprite, m = self.point(colour)
            picture.blit(sprite, (int(sx) - m, int(sy) - m), special_flags=pygame.BLEND_RGB_ADD)

    def rays(self, size: tuple[int, int], focal: float, step: int) -> np.ndarray:
        """Unit vectors (camera space, float32) through the middle of each step x step block of pixels."""
        key = (size, round(focal, 3), step)
        if key not in self._rays:
            if len(self._rays) > 4:
                self._rays.clear()
            width, height = size
            across = ((np.arange(-(-width // step)) + 0.5) * step - 0.5 - 0.5 * width) / focal
            down = (0.5 * height - ((np.arange(-(-height // step)) + 0.5) * step - 0.5)) / focal
            gx, gy = np.meshgrid(across, down)
            rays = np.stack([gx, gy, np.ones_like(gx)], axis=-1).reshape(-1, 3)
            self._rays[key] = (rays / np.linalg.norm(rays, axis=1, keepdims=True)).astype(np.float32)
        return self._rays[key]

    def glow_along(self, directions: np.ndarray) -> np.ndarray:
        """The Milky Way's light (N, 3) along unit vectors ``directions`` (in the scene's frame),
        blended between the four nearest pixels of its map."""
        height, width = self.milky_way.shape[:2]
        fy = np.clip((0.5 - np.arcsin(np.clip(directions[:, 2], -1.0, 1.0)) * np.float32(1.0 / math.pi)) * height
                     - 0.5, 0.0, height - 1.001)
        fx = (np.arctan2(directions[:, 1], directions[:, 0]) * np.float32(0.5 / math.pi) + 0.5) * width - 0.5
        fx %= width
        x0, y0 = fx.astype(np.intp), fy.astype(np.intp)
        tx, ty = (fx - np.floor(fx))[:, None], (fy - np.floor(fy))[:, None]   # (staying float32)
        x1 = np.where(x0 + 1 < width, x0 + 1, 0)
        top, bottom = y0 * width, (y0 + 1) * width
        corner = [np.take(self._glow, i, axis=0) for i in (top + x0, top + x1, bottom + x0, bottom + x1)]
        upper = corner[0] + (corner[1] - corner[0]) * tx
        lower = corner[2] + (corner[3] - corner[2]) * tx
        return upper + (lower - upper) * ty

    def point(self, colour: np.ndarray) -> tuple[pygame.Surface, int]:
        """A bright star's sprite (see stars.point), made once per colour (to 2%)."""
        level = max(float(colour.max()), 1.0)
        key = (round(math.log(level) / 0.02), *np.round(colour / level * 32).astype(int).tolist())
        if key not in self._points:
            if len(self._points) > 400:
                self._points.clear()
            pixels, m = stars.point(colour)
            self._points[key] = (to_surface(pixels, "RGB"), m)
        return self._points[key]

    @staticmethod
    def could_be_seen(directions: np.ndarray, view: "View", centre_au: np.ndarray, r_s_au: float) -> np.ndarray:
        """Which stars (``directions`` in camera space) could show on screen once a black hole bends
        their light (see lensed). A star's main image moves straight away from the hole, by at most
        the Einstein radius tE, so it can only land on screen if the star is within tE of it. Its
        second image lands near the hole, and is hidden in the shadow unless the star is within
        tE^2 / shadow = 0.77 radians (44 degrees) of the hole, however far away it is."""
        hole = view.to_camera(centre_au[np.newaxis, :])[0]
        distance = float(np.linalg.norm(hole))
        if hole[2] <= 0 or distance < 4 * r_s_au:
            return np.arange(len(directions))
        width, height = 2.0 * view.centre
        reach = math.atan(math.hypot(0.5 * width, 0.5 * height) / view.focal) + math.sqrt(2.0 * r_s_au / distance)
        towards_hole = directions @ (hole / distance).astype(directions.dtype)
        return np.flatnonzero((directions[:, 2] > math.cos(min(reach, math.pi)))
                              | (towards_hole > math.cos(2.0 / PHOTON_RING)))

    @staticmethod
    def unlensed(rays: np.ndarray, view: "View", centre_au: np.ndarray, r_s_au: float):
        """Where light seen along each of ``rays`` (camera space, unit vectors) near a black hole
        really comes from, and which rays end in its shadow: the point-lens equation (see lensed)
        run backwards, beta = theta - tE^2 / theta, which for theta inside the Einstein ring is on
        the far side of the hole. (Lensing doesn't change surface brightness, so nothing else
        changes.)"""
        dark = np.zeros(len(rays), dtype=bool)
        hole = view.to_camera(centre_au[np.newaxis, :])[0]
        distance = float(np.linalg.norm(hole))
        if hole[2] <= 0 or distance < 4 * r_s_au:
            return rays, dark
        axis = (hole / distance).astype(rays.dtype)
        across, sin_t = Starfield.split(rays, axis)
        theta = np.arctan2(sin_t, rays @ axis)
        beta = theta - np.float32(2.0 * r_s_au / distance) / np.maximum(theta, np.float32(1e-9))
        sources = (np.sin(beta) / np.maximum(sin_t, np.float32(1e-12)))[:, None] * across + np.cos(beta)[:, None] * axis
        return sources, theta < PHOTON_RING * r_s_au / distance

    @staticmethod
    def split(directions: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(the part of each of ``directions`` square to ``axis``, its length: the sine of the angle
        between them). Worked out this way, small angles stay accurate in float32."""
        across = directions - (directions @ axis)[:, None] * axis
        return across, np.sqrt(np.einsum("ij,ij->i", across, across))

    @staticmethod
    def lensed(directions, colours, view: "View", centre_au: np.ndarray, r_s_au: float):
        """Gravitational lensing by a black hole, using the point-lens equation.

        A star at angle b from the hole appears as two images, at (b +- sqrt(b^2 + 4 tE^2)) / 2:
        one pushed outwards, one on the opposite side inside the Einstein ring (radius tE =
        sqrt(2 r_s / D) for stars far behind a hole at distance D), magnified (mu +- 1) / 2 times,
        where mu = (u^2 + 2) / (u sqrt(u^2 + 4)) and u = b / tE. Far from the hole the first image
        is just the star, and the second too faint to see, so it's left out. No starlight shows
        inside the shadow. (This weak-field formula is only roughly right this close to a hole, but
        it shows the effect.)
        """
        hole = view.to_camera(centre_au[np.newaxis, :])[0]
        distance = float(np.linalg.norm(hole))
        if hole[2] <= 0 or distance < 4 * r_s_au:
            return directions, colours
        axis = (hole / distance).astype(directions.dtype)
        theta_e = math.sqrt(2.0 * r_s_au / distance)
        theta_shadow = PHOTON_RING * r_s_au / distance
        across, sin_b = Starfield.split(directions, axis)
        b = np.maximum(np.arctan2(sin_b, directions @ axis), 1e-9)
        root = np.sqrt(b * b + 4.0 * theta_e**2)
        outer, inner = 0.5 * (b + root), 0.5 * (root - b)
        u = b / theta_e
        mu = (u * u + 2.0) / (2.0 * u * np.sqrt(u * u + 4.0))
        sin_b = np.maximum(sin_b, 1e-12)
        images = (np.sin(outer) / sin_b)[:, None] * across + np.cos(outer)[:, None] * axis
        images[outer < theta_shadow] = -axis                 # swallowed by the shadow: point it behind us
        echo = np.flatnonzero((inner > theta_shadow) & (0.5 * (mu - 1.0) * colours.max(axis=1) > 0.5))  # if it shows
        mirror = np.cos(inner[echo])[:, None] * axis - (np.sin(inner[echo]) / sin_b[echo])[:, None] * across[echo]
        return (np.vstack([images, mirror]),
                np.vstack([colours * np.minimum(0.5 * (mu + 1.0), 6.0)[:, None],
                           colours[echo] * np.minimum(0.5 * (mu[echo] - 1.0), 6.0)[:, None]]))


class Sprites:
    """Makes (and caches) the bitmaps for planets and stars."""

    def __init__(self) -> None:
        self._stars: dict[tuple, tuple] = {}
        self._big_stars: dict[tuple, tuple] = {}     # the last few big stars drawn, as they turn slowly
        self._smoke: np.ndarray | None = None

    def smoke(self) -> np.ndarray:
        """The smoke puff textures (see smoke_textures), made once from a fixed seed, with a row and a
        column of zeros on the end for the far edge of a puff."""
        if self._smoke is None:
            self._smoke = np.pad(smoke_textures(np.random.default_rng(11)), ((0, 0), (0, 1), (0, 1)))
        return self._smoke

    @staticmethod
    def size_step(radius: float) -> float:
        """The size a sprite is actually made at: to the half pixel when small, in steps of about 4% when
        bigger. Things moving towards or away from the camera then reuse sprites instead of making new ones."""
        if radius < 8.0:
            return round(radius * 2) / 2
        return round(math.exp(round(math.log(radius) / 0.04) * 0.04), 1)

    @staticmethod
    def _disc(radius: float):
        n = int(math.ceil(radius)) + 1
        coords = np.arange(-n, n + 1) / radius
        u, v = np.meshgrid(coords, coords)                 # u across to the right, v down
        rho = np.hypot(u, v)
        alpha = (np.clip((1.0 - rho) * radius + 0.5, 0.0, 1.0) * 255).astype(np.uint8)   # soft 1 px edge
        return n, u, v, rho, alpha

    def planet(self, radius: float, look: planets.PlanetLook, axis: np.ndarray, prime: np.ndarray, lights,
               clouds_turned: float = 0.0) -> tuple[pygame.Surface, int]:
        """A planet (see planets.draw) ``radius`` pixels across its radius: its surface, turned to
        ``axis`` and ``prime`` (camera space), lit by ``lights`` (unit direction in camera space,
        weight). Big ones are drawn at most planets.DETAIL_LIMIT pixels across and smoothed up."""
        limit = planets.RINGED_LIMIT if look.rings is not None else planets.DETAIL_LIMIT
        rgba, n = planets.draw(look, self.size_step(min(radius, limit)), axis, prime, lights, clouds_turned)
        sprite = to_surface(rgba, "RGBA")
        if radius > limit:
            reach = float(look.rings[0][-1]) if look.rings is not None else 1.0
            n = int(math.ceil(radius * reach)) + 1
            sprite = pygame.transform.smoothscale(sprite, (2 * n + 1, 2 * n + 1))
        return sprite, n

    def star(self, radius: float, look: stars.StarLook, axis: np.ndarray, prime: np.ndarray,
             tint) -> tuple[pygame.Surface, int]:
        """A star (see stars.draw) ``radius`` pixels across its radius, in ``tint``. Small ones show no
        surface, so they're made once per size and colour; big ones are drawn at most
        stars.DETAIL_LIMIT pixels across and smoothed up, and kept until the star or the camera turns."""
        if radius < stars.DETAIL_PX:
            key = ("star", self.size_step(radius), tuple(tint), tuple(look.limb.tolist()))
            if key not in self._stars:
                if len(self._stars) > 200:
                    self._stars.clear()
                rgba, n = stars.draw(look, key[1], tint=tint)
                self._stars[key] = (to_surface(rgba, "RGBA"), n)
            return self._stars[key]
        step = self.size_step(min(radius, stars.DETAIL_LIMIT))
        size = int(math.ceil(radius)) + 1 if radius > stars.DETAIL_LIMIT else 0
        turned = tuple(np.round(np.concatenate([axis, prime]) * 250.0).astype(int).tolist())   # to about 0.2 degrees
        key = (id(look), step, size, round(radius / 8), tuple(tint), turned)
        if key not in self._big_stars:
            if len(self._big_stars) >= 8:
                del self._big_stars[next(iter(self._big_stars))]
            rgba, n = stars.draw(look, step, axis, prime, tint, shown=radius)
            sprite = to_surface(rgba, "RGBA")
            if size:
                n = size
                sprite = pygame.transform.smoothscale(sprite, (2 * n + 1, 2 * n + 1))
            self._big_stars[key] = (sprite, n)
        return self._big_stars[key]

    def star_glow(self, radius: float, colour) -> tuple[pygame.Surface, int]:
        """The light scattered round a star (see stars.glow; drawn additively), and its half-size."""
        key = ("glow", self.size_step(radius), tuple(colour))
        if key not in self._stars:
            if len(self._stars) > 200:
                self._stars.clear()
            pixels, m = stars.glow(key[1], colour)
            glow = to_surface(pixels, "RGB")
            if pixels.shape[0] != 2 * m + 1:
                glow = pygame.transform.smoothscale(glow, (2 * m + 1, 2 * m + 1))
            self._stars[key] = (glow, m)
        return self._stars[key]

    def burst(self, radius: float, colour, strength: float) -> tuple[pygame.Surface, int]:
        """Soft glow (drawn additively) for collision flashes."""
        key = ("burst", round(radius), tuple(colour), round(strength, 1))
        if key not in self._stars:
            if len(self._stars) > 200:
                self._stars.clear()
            m, _, _, rho, _ = self._disc(max(round(radius), 2))
            intensity = strength * np.clip(1.0 - rho, 0.0, 1.0) ** 1.5
            rgb = (intensity[..., None] * np.asarray(colour, dtype=float)).astype(np.uint8)
            self._stars[key] = (to_surface(rgb, "RGB"), m)
        return self._stars[key]

    def ring(self, radius: float, colour) -> tuple[pygame.Surface, int]:
        """A thin glowing ring (drawn additively): a black hole's photon ring."""
        key = ("ring", round(radius), tuple(colour))
        if key not in self._stars:
            if len(self._stars) > 200:
                self._stars.clear()
            r = max(round(radius), 3)
            m, _, _, rho, _ = self._disc(r + 6.0)
            width = 1.6 / r                                    # about 1.6 px either side
            intensity = np.exp(-(((rho * (r + 6.0) / r) - 1.0) / width) ** 2)
            intensity += 0.25 * np.exp(-(((rho * (r + 6.0) / r) - 1.0) / (4 * width)) ** 2)   # soft halo
            rgb = (np.clip(intensity, 0, 1)[..., None] * np.asarray(colour, dtype=float)).astype(np.uint8)
            self._stars[key] = (to_surface(rgb, "RGB"), m)
        return self._stars[key]

    def nova_glow(self, strength: float, radius: float) -> pygame.Surface:
        """The supernova's blinding core glow (drawn additively), scaled to ``radius`` pixels."""
        level = max(1, min(12, round(strength * 12)))
        key = ("nova", level)
        if key not in self._stars:
            _, _, _, rho, _ = self._disc(160.0)
            intensity = (level / 12) * np.clip(1.0 - rho, 0.0, 1.0) ** 1.6
            self._stars[key] = to_surface((intensity[..., None] * np.array([255.0, 238.0, 215.0])).astype(np.uint8),
                                          "RGB")
        size = max(2, int(2 * radius))
        return pygame.transform.smoothscale(self._stars[key], (size, size))

    def haze(self, radius: float, colour) -> pygame.Surface:
        """A broad soft glow (drawn additively) about ``radius`` pixels across, made in steps of 4%."""
        step = round(math.log(max(radius, 4.0)) / 0.04)
        key = ("haze", step, tuple(colour))
        if key not in self._stars:
            if len(self._stars) > 200:
                self._stars.clear()
            _, _, _, rho, _ = self._disc(128.0)
            glow = to_surface((np.clip(1.0 - rho, 0.0, 1.0)[..., None] ** 2 * np.asarray(colour, dtype=float))
                              .astype(np.uint8), "RGB")
            size = 2 * round(math.exp(step * 0.04))
            self._stars[key] = pygame.transform.smoothscale(glow, (size, size)).convert()
        return self._stars[key]


# --------------------------------------------------------------------------- the app

class App:
    def __init__(self, preset: str = "supernova", size: tuple[int, int] = (1100, 700)):
        pygame.init()
        pygame.display.set_caption("3D Gravity Sandbox")
        self.screen = pygame.display.set_mode(size, pygame.RESIZABLE)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas,dejavusansmono,menlo,couriernew", 15)
        self.label_font = pygame.font.SysFont("segoeui,dejavusans,helvetica,arial", 13)
        self.sprites = Sprites()
        self.camera = Camera()
        self.integrators = list(physics.INTEGRATORS)
        self.integrator = 0
        self.paused = False
        self.dragging = False
        self.show_trails = self.show_labels = self.show_grid = self.show_help = True
        self.size_factor = 1.0
        self.follow = -1                      # -1 = centre of mass, otherwise a body index
        self.collision_mode = 0               # index into COLLISION_MODES: real sizes to start with
        self.collisions = 0
        self.flashes: list[Flash] = []
        self.supernovae: list[Supernova] = []
        self.screen_flash = 0                 # frames of white-out left after a supernova
        self.anchor: np.ndarray | None = None # fixed camera target (the supernova site), if any
        self.auto_frame = False               # zoom to follow the debris, then the departing planets
        self.speed_cap: float | None = None   # slow-motion limit on days per second, if any
        self.blast_until = 0.0                # sim time when the blast has passed the planets
        self.blast_settled = True             # False while planets still feel the debris' pull
        self.hole: physics.BlackHole | None = None   # the black hole everything orbits, if any
        self.debris: physics.Debris | None = None    # a star torn apart by its tides
        self.flare = 0.0                      # glow from debris falling into the hole
        self.rng = np.random.default_rng()
        self.starfield = Starfield(np.random.default_rng(7))
        self._glow_layer: pygame.Surface | None = None
        self._sparks: pygame.Surface | None = None   # this frame's supernova fragments (see spark_layer)
        self._sparks_key: tuple | None = None
        self._paths: PhotonPaths | None = None      # light bending round a black hole, worked out when first needed
        self._disk_texture: np.ndarray | None = None
        self._disk_view: tuple | None = None         # (camera key, rough?, scale, box, the traced disk): draw_disk
        self._disk_last_key: tuple | None = None
        self._small_holes: dict[str, tuple] = {}     # name: (how its disk faces us, its traced disk)
        self.disk_drawn = False                      # whether this frame drew the hole's disk (and its shadow)
        self.status, self.status_frames = "", 0
        self.last_steps, self.last_dt, self.effective_speed, self.capped = 0, 0.0, 0.0, False
        self._labels: dict = {}
        self._fetch_results: queue.Queue = queue.Queue()
        self._fetching = False
        self.load(preset)

    # ----- presets

    def load(self, key: str) -> None:
        if key == "solar-live":
            if not hasattr(self, "system"):
                self.apply(presets.solar_system())     # something to look at while downloading
            self.fetch_live()
        else:
            self.apply(presets.PRESETS[key]())

    def apply(self, preset: presets.Preset) -> None:
        self.preset = preset
        self.system = preset.build_system()
        self.colours = [b.colour for b in preset.bodies]
        self.radii = np.array([b.display_radius for b in preset.bodies]) / AU
        self.is_star = [b.is_star for b in preset.bodies]
        self.white_dwarf = [b.white_dwarf for b in preset.bodies]
        self.is_hole = [b.black_hole for b in preset.bodies]
        self.looks = [stars.look(tuple(b.colour), b.temperature) if b.is_star else None if b.black_hole
                      else planets.look(b.surface, tuple(b.colour))
                      for b in preset.bodies]            # what each star's and planet's surface looks like
        self.refresh_stars()
        self.trails = Trails(self.system.n, preset.trail_length)
        self.hole = next((f for f in self.system.fields if isinstance(f, physics.BlackHole)), None)
        self.debris = None
        self.flare = 0.0
        self.inspiral = preset.build_inspiral(self.system)
        self.collisions = 0
        self.flashes = []
        self.supernovae = []
        self.screen_flash = 0
        self.anchor = None
        self.auto_frame = False
        self.speed_cap = None
        self.blast_settled = True
        self.reset_baselines()
        self.days_per_second = preset.days_per_second
        self.camera.distance = preset.view_distance / AU
        self.camera.yaw, self.camera.pitch = math.radians(-90.0), math.radians(preset.view_pitch)
        self.starfield.turn = preset.sky_turn
        self.follow = -1
        self.paused = False
        self.set_status(preset.description, seconds=6)

    def refresh_stars(self) -> None:
        self.stars = [i for i, star in enumerate(self.is_star) if star]
        self.star_set = set(self.stars)

    def reset_baselines(self) -> None:
        """Reference values for the energy and momentum drift readouts."""
        self.energy0 = self.system.energy()
        self.momentum0 = self.system.momentum()
        self.momentum_scale = float(np.sum(self.system.m * np.linalg.norm(self.system.v, axis=1))) or 1.0

    def fetch_live(self) -> None:
        """Download today's solar system in the background so the window keeps responding."""
        if self._fetching:
            return
        self._fetching = True
        self.set_status("Downloading today's planet positions from JPL Horizons...", seconds=120)

        def worker() -> None:
            try:
                self._fetch_results.put(presets.solar_system_live())
            except Exception as exc:          # offline, API down, ...
                self._fetch_results.put(exc)

        threading.Thread(target=worker, daemon=True).start()

    def poll_fetch(self) -> None:
        try:
            result = self._fetch_results.get_nowait()
        except queue.Empty:
            return
        self._fetching = False
        if isinstance(result, Exception):
            self.apply(presets.solar_system())
            self.set_status(f"Couldn't reach JPL Horizons ({str(result)[:60]}). Showing the bundled snapshot.", 10)
        else:
            self.apply(result)
            self.set_status("Loaded today's positions from JPL Horizons.", seconds=6)

    def set_status(self, text: str, seconds: float) -> None:
        self.status, self.status_frames = text, int(seconds * FPS)

    # ----- input

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Returns False when the app should quit."""
        if event.type == pygame.QUIT:
            return False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return False
            self.handle_key(event.key, event.mod)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.dragging = True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self.camera.rotate(*event.rel)
        elif event.type == pygame.MOUSEWHEEL:
            self.camera.zoom(event.y)
            self.auto_frame = False              # the user has taken over the zoom
        return True

    def handle_key(self, key: int, mods: int = 0) -> None:
        if key in PRESET_KEYS:
            self.load(PRESET_KEYS[key])
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_r:
            self.apply(self.preset)
        elif key in (pygame.K_UP, pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self.take_speed_control()
            self.days_per_second = min(self.days_per_second * 2, 1e5)
        elif key in (pygame.K_DOWN, pygame.K_MINUS, pygame.K_KP_MINUS):
            self.take_speed_control()
            self.days_per_second = max(self.days_per_second / 2, 1e-3)
        elif key == pygame.K_i:
            self.integrator = (self.integrator + 1) % len(self.integrators)
            self.set_status(f"Integrator: {self.integrators[self.integrator]}", seconds=3)
        elif key == pygame.K_k:
            self.collision_mode = (self.collision_mode + 1) % len(COLLISION_MODES)
            self.set_status(COLLISION_HELP[COLLISION_MODES[self.collision_mode]], seconds=5)
        elif key == pygame.K_f:
            step = -1 if mods & pygame.KMOD_SHIFT else 1
            self.follow = (self.follow + 1 + step) % (self.system.n + 1) - 1
        elif key == pygame.K_t:
            self.show_trails = not self.show_trails
        elif key == pygame.K_c:
            self.trails.clear()
        elif key == pygame.K_l:
            self.show_labels = not self.show_labels
        elif key == pygame.K_g:
            self.show_grid = not self.show_grid
        elif key == pygame.K_LEFTBRACKET:
            self.size_factor = max(self.size_factor / 1.5, 0.05)
        elif key == pygame.K_RIGHTBRACKET:
            self.size_factor = min(self.size_factor * 1.5, 50.0)
        elif key == pygame.K_h:
            self.show_help = not self.show_help

    # ----- simulation

    def take_speed_control(self) -> None:
        """Up/Down during slow motion start from the current (slowed) speed and end the slow motion."""
        if self.speed_cap is not None:
            self.days_per_second, self.speed_cap = self.speed_cap, None

    def playback_speed(self) -> float:
        """Days per second for this frame, including any supernova slow motion."""
        if self.speed_cap is None:
            return self.days_per_second
        if self.system.t > self.blast_until:
            self.speed_cap *= 1.025                         # the blast has passed: ease back to normal speed
        if self.speed_cap >= self.days_per_second:
            self.speed_cap = None
            return self.days_per_second
        return self.speed_cap

    def advance(self) -> None:
        """Move the simulation forward by one frame's worth of time."""
        wanted = self.playback_speed() * DAY / FPS            # simulated seconds this frame
        steps = max(1, math.ceil(wanted / self.preset.dt_max))
        uniform_dt = self.preset.dt_max if steps > MAX_STEPS_PER_FRAME else wanted / steps
        step = physics.INTEGRATORS[self.integrators[self.integrator]]
        supernovae_before, done, elapsed = len(self.supernovae), 0, 0.0
        while done < MAX_STEPS_PER_FRAME and elapsed < wanted * (1 - 1e-9):
            if self.hole is None:
                dt = uniform_dt
            else:   # near a black hole, shrink the step for whatever is closest to it
                extra = self.debris.x if self.debris is not None else None
                limit = max(self.hole.step_limit(self.system, extra), 0.5)
                dt = min(self.preset.dt_max, limit, wanted - elapsed)
            self.physics_step(dt, step)
            done, elapsed = done + 1, elapsed + dt
            if len(self.supernovae) > supernovae_before:
                break               # a supernova just went off: the rest happens in slow motion, from the next frame
        self.capped = elapsed < wanted * (1 - 1e-6) and len(self.supernovae) == supernovae_before
        self.last_steps, self.last_dt = done, elapsed / max(done, 1)
        self.effective_speed = elapsed * FPS / DAY
        self.flare *= 0.97
        for flash in self.flashes:
            flash.age += 1
        self.flashes = [flash for flash in self.flashes if flash.age < FLASH_FRAMES]
        for nova in self.supernovae:
            nova.frames += 1
        self.supernovae = [nova for nova in self.supernovae
                           if nova.ejecta.age(self.system.t) < SUPERNOVA_DAYS * DAY]
        self.screen_flash = max(self.screen_flash - 1, 0)
        blasts = [f for f in self.system.fields if isinstance(f, physics.Ejecta)]
        if not self.blast_settled and self.system.n and blasts:
            # Once no planet feels the debris any more, energy is conserved again: restart the readout.
            felt = max(float(np.max(f.enclosed_mass(np.linalg.norm(self.system.x - f.centre_at(self.system.t), axis=1),
                                                    self.system.t) / f.mass)) for f in blasts)
            if felt < 1e-3:
                self.blast_settled = True
                self.reset_baselines()
        if not np.all(np.isfinite(self.system.x)):
            self.paused = True
            self.set_status("The simulation blew up (a very close encounter?). Press R to restart.", seconds=30)
            return
        self.trails.add(self.system.x / AU)

    def physics_step(self, dt: float, step) -> None:
        """One timestep: bodies (with collisions), any inspiral, and anything a black hole is doing."""
        for event in physics.step_with_collisions(self.system, dt, step, self.collision_radii()):
            self.on_collision(event)
        if self.inspiral is not None:
            pair = physics.apply_inspiral(self.system, self.inspiral, dt)
            if pair is not None:
                i, j = pair
                speed = float(np.linalg.norm(self.system.v[j] - self.system.v[i]))
                self.inspiral = None
                self.on_collision(physics.merge(self.system, i, j, impact_speed=speed))
        if self.hole is not None:
            k = self.system.names.index(self.hole.name)
            r_s = self.hole.schwarzschild_radius(self.system)
            if self.debris is not None:
                self.debris.step(dt, self.system.x[k], self.system.v[k], self.system.G * self.system.m[k])
                # Inside 2 r_s nothing on a near-parabolic orbit can climb back out: it's falling in.
                fell = self.debris.clear(self.system.x[k], 2.0 * r_s, 4000.0 * r_s)
                self.flare = min(self.flare + fell / 25.0, 3.0)
            self.check_tides(k, r_s)

    def check_tides(self, k: int, r_s: float) -> None:
        """Tear apart any star that has come inside its tidal radius (if that is outside the horizon)."""
        s = self.system
        for i in range(s.n):
            if i == k or self.is_hole[i] or s.radius[i] <= 0:
                continue
            reach = physics.tidal_radius(s.radius[i], s.m[i], s.m[k])
            if reach > r_s and np.linalg.norm(s.x[i] - s.x[k]) < reach:
                self.tear_apart(i)
                return

    def tear_apart(self, index: int) -> None:
        """A tidal disruption: the star becomes a stream of debris (physics.tidal_disruption)."""
        name = self.system.names[index]
        self.debris = physics.tidal_disruption(self.system, index, self.hole.name, DEBRIS_FRAGMENTS, self.rng)
        self.radii = np.delete(self.radii, index)
        del self.colours[index], self.is_star[index], self.white_dwarf[index], self.is_hole[index], self.looks[index]
        self.trails.remove(index)
        self.refresh_stars()
        if self.follow == index:
            self.follow = -1
        elif self.follow > index:
            self.follow -= 1
        self.reset_baselines()
        self.set_status(f"{name} has been torn apart by tides (spaghettified)! About "
                        f"{self.debris.bound_fraction:.0%} of it is still bound to the hole.", seconds=10)

    def collision_radii(self) -> np.ndarray | None:
        """Sizes [m] used for collisions in the current mode, or None when collisions are off."""
        mode = COLLISION_MODES[self.collision_mode]
        if mode == "off":
            # Even with collisions off, anything crossing an event horizon is swallowed.
            return np.where(self.is_hole, self.system.radius, 0.0) if any(self.is_hole) else None
        if mode == "real size":
            return self.system.radius
        return self.radii * (AU * self.size_factor)          # the exaggerated sizes drawn on screen

    def on_collision(self, event: physics.Collision) -> None:
        """Keep the viewer's per-body lists in step with a merger, and show it happening."""
        keep, gone = event.keep, event.removed
        hit_star = self.is_star[keep] or self.is_star[gone]
        two_white_dwarfs = self.white_dwarf[keep] and self.white_dwarf[gone]
        into_hole = self.is_hole[keep]
        self.radii[keep] *= 1.0 if into_hole else event.growth
        flash_colour = mix(self.colours[keep], (255, 255, 255), 0.5)
        self.radii = np.delete(self.radii, gone)
        del self.colours[gone], self.is_star[gone], self.white_dwarf[gone], self.is_hole[gone], self.looks[gone]
        self.trails.remove(gone)
        survivor = keep - 1 if keep > gone else keep
        self.is_star[survivor] = hit_star and not into_hole
        self.refresh_stars()
        if self.follow == gone:
            self.follow = survivor
        elif self.follow > gone:
            self.follow -= 1
        self.collisions += 1
        self.reset_baselines()          # a merger turns kinetic energy into heat, so restart the drift readout
        if into_hole:                   # nothing comes back out to make a flash
            self.set_status(f"{event.absorbed} crossed the event horizon of {event.survivor}: swallowed whole.", 6)
            return
        self.flashes.append(Flash(event.position / AU, flash_colour))
        if two_white_dwarfs and self.system.m[survivor] > M_CHANDRASEKHAR:
            self.explode(survivor, event.position)
            return
        speed = event.impact_speed / 1e3
        if hit_star:
            self.set_status(f"{event.absorbed} crashed into {event.survivor} at {speed:,.0f} km/s!", seconds=5)
        else:
            self.set_status(f"{event.absorbed} and {event.survivor} collided at {speed:,.1f} km/s and merged.", 5)

    def explode(self, index: int, position: np.ndarray) -> None:
        """Type Ia supernova: the merged white dwarf blows itself apart and leaves nothing behind.

        Its whole mass becomes debris coasting outward at thousands of km/s
        (physics.Ejecta). The planets keep feeling the debris still inside their
        orbits, so each is set free only when the blast passes it. The blast is
        timed for real, which takes under a day, so playback drops into slow motion
        while it sweeps past the planets and then eases back to normal speed.
        """
        mass, velocity = self.system.m[index], self.system.v[index].copy()
        physics.remove_body(self.system, index)
        self.radii = np.delete(self.radii, index)
        del self.colours[index], self.is_star[index], self.white_dwarf[index], self.is_hole[index], self.looks[index]
        self.trails.remove(index)
        self.refresh_stars()
        if self.follow == index:
            self.follow = -1
        elif self.follow > index:
            self.follow -= 1
        self.inspiral = None

        ejecta = physics.Ejecta.from_explosion(position, velocity, self.system.t, mass, SUPERNOVA_ENERGY,
                                               SUPERNOVA_FRAGMENTS, self.rng, filaments=SUPERNOVA_FILAMENTS)
        self.system.fields.append(ejecta)
        self.system.update_accelerations()
        nova = Supernova.create(ejecta, self.rng)
        self.supernovae.append(nova)
        reach = float(np.max(np.linalg.norm(self.system.x - position, axis=1))) if self.system.n else 5 * AU
        crossing = reach / nova.front_speed                 # seconds for the blast to pass the farthest planet
        self.speed_cap = crossing / DAY / BLAST_SECONDS
        self.blast_until = self.system.t + 1.1 * crossing
        self.blast_settled = False

        self.anchor = position / AU                         # keep the camera on the explosion site
        self.screen_flash = SCREEN_FLASH_FRAMES
        self.auto_frame = True
        self.reset_baselines()
        self.set_status(f"TYPE Ia SUPERNOVA! {mass / M_SUN:.1f} Suns of white dwarf went past the 1.44-Sun limit "
                        "and blew apart. Slow motion...", seconds=10)

    def black_hole_report(self) -> list[str]:
        state = self.hole_state()
        if state is None:
            return []
        k = self.system.names.index(self.hole.name)
        r_s = state[1] * AU
        lines = [f"{self.hole.name}: {self.system.m[k] / M_SUN / 1e6:.1f} million Suns, event horizon "
                 f"{r_s / 1e9:.1f} million km ({state[1]:.3f} AU)"]
        if self.debris is not None:
            total = len(self.debris.x) + self.debris.swallowed + self.debris.escaped
            lines.append(f"star debris: {self.debris.swallowed / total:.0%} fallen in, "
                         f"{self.debris.bound_fraction:.0%} bound to the hole, the rest flying away")
        return lines

    def supernova_report(self) -> str:
        if not self.supernovae:
            return ""
        nova, t = self.supernovae[-1], self.system.t
        age = nova.ejecta.age(t)
        age_text = f"{age / 3600:.1f} hours" if age < 2 * DAY else f"{age / DAY:,.0f} days"
        return (f"supernova {age_text} old: blast front {nova.ejecta.front(t) / AU:,.1f} AU out "
                f"at {nova.front_speed / 1e3:,.0f} km/s, debris ~{debris_temperature(age / DAY):,.0f} K")

    def inspiral_countdown(self) -> str:
        if self.inspiral is None:
            return ""
        names = self.system.names
        if self.inspiral.first not in names or self.inspiral.second not in names:
            return ""
        i, j = names.index(self.inspiral.first), names.index(self.inspiral.second)
        distance = float(np.linalg.norm(self.system.x[j] - self.system.x[i]))
        days = max(self.inspiral.time_left(distance), 0.0) / DAY
        return f"the stars are {distance / AU:.3f} AU apart - merging in ~{days:,.0f} days"

    def step_frame(self) -> None:
        self.poll_fetch()
        if not self.paused:
            self.advance()
        self.draw()

    # ----- drawing

    def draw(self) -> None:
        if self.follow >= 0:
            target = self.system.x[self.follow] / AU
        elif self.anchor is not None:
            target = self.anchor
        else:
            target = self.system.center_of_mass() / AU
        if np.all(np.isfinite(target)):
            self.camera.target = target
        positions = self.system.x / AU
        if self.auto_frame and self.system.n:
            # Keep the planets in view; while the debris is still glowing, pull back to keep the whole
            # cloud in view too, edge and all.
            spread = float(np.max(np.linalg.norm(positions - self.camera.target, axis=1)))
            goal = max(self.preset.view_distance / AU, 2.6 * spread)
            for nova in self.supernovae:
                if supernova_fade(nova.ejecta.age(self.system.t) / DAY) > 0.5:
                    goal = max(goal, min(3.2 * nova.ejecta.front(self.system.t) / AU, 5000.0))
            self.camera.distance += (goal - self.camera.distance) * 0.03
        view = View(self.camera, self.screen.get_size())
        self.starfield.draw(self.screen, view, self.lens())      # covers the whole screen
        if self.show_grid:
            self.draw_grid(view, positions)
            self.draw_hole_guides(view)
        if self.show_trails:
            self.draw_trails(view)
        self.draw_disk(view)
        self.draw_smoke(view)                          # behind the bodies, so planets stay visible in it
        self.draw_bodies(view, positions)
        self.draw_debris(view)
        self.draw_flashes(view)
        self.draw_supernovae(view)
        if self.screen_flash > 0:
            overlay = pygame.Surface(self.screen.get_size())
            overlay.fill((255, 250, 240))
            overlay.set_alpha(int(230 * (self.screen_flash / SCREEN_FLASH_FRAMES) ** 2))
            self.screen.blit(overlay, (0, 0))
        self.draw_hud()
        if self.show_help:
            self.draw_help()

    def draw_grid(self, view: View, positions: np.ndarray) -> None:
        """A grid on the z = 0 plane, plus a line from each body down to it to show its height."""
        spacing = nice_step(self.camera.distance / 4)
        half = 10
        cx, cy = (round(c / spacing) * spacing for c in self.camera.target[:2])
        ticks = np.arange(-half, half + 1) * spacing
        low, high, zeros = np.full_like(ticks, -half * spacing), np.full_like(ticks, half * spacing), np.zeros_like(ticks)
        starts = np.vstack([np.column_stack([cx + low, cy + ticks, zeros]), np.column_stack([cx + ticks, cy + low, zeros])])
        ends = np.vstack([np.column_stack([cx + high, cy + ticks, zeros]), np.column_stack([cx + ticks, cy + high, zeros])])
        draw_segments(self.screen, view, starts, ends, GRID_COLOUR)
        lifted = np.flatnonzero(np.all(np.isfinite(positions), axis=1) & (np.abs(positions[:, 2]) > 1e-9))
        if len(lifted):
            feet = positions[lifted] * np.array([1.0, 1.0, 0.0])
            draw_segments(self.screen, view, positions[lifted], feet, [dim(self.colours[i], 0.35) for i in lifted])

    def draw_trails(self, view: View) -> None:
        if self.trails.count < 2:
            return
        history = self.trails.ordered()
        if history.shape[1] > 900:                     # long trails: every other point looks the same, costs half
            history = np.concatenate([history[:, :-1:2], history[:, -1:]], axis=1)
        n = history.shape[1]
        for i in range(self.system.n):
            base = dim(self.colours[i], 0.6)
            for k in range(4):                         # older quarters are darker, so trails fade out
                a = k * (n - 1) // 4
                b = (k + 1) * (n - 1) // 4 + 1
                draw_polyline(self.screen, view, history[i, a:b], dim(base, 0.3 + 0.7 * (k + 1) / 4), antialias=True)

    def hole_state(self) -> tuple[np.ndarray, float] | None:
        """(position [AU], horizon radius [AU]) of the scene's black hole, if there is one."""
        if self.hole is None or self.hole.name not in self.system.names:
            return None
        k = self.system.names.index(self.hole.name)
        return self.system.x[k] / AU, self.hole.schwarzschild_radius(self.system) / AU

    def lens(self) -> tuple[np.ndarray, float] | None:
        return self.hole_state()

    def draw_hole_guides(self, view: View) -> None:
        """Faint rings in the hole's plane: the innermost stable orbit (3 r_s) and the distance at
        which a Sun-like star is torn apart by tides."""
        state = self.hole_state()
        if state is None:
            return
        centre, r_s = state
        k = self.system.names.index(self.hole.name)
        circle = np.linspace(0.0, 2.0 * math.pi, 121)
        rings = [(3.0 * r_s, (60, 120, 140), "innermost stable orbit (3 r_s)", -140.0),
                 (physics.tidal_radius(6.957e8, 1.989e30, self.system.m[k]) / AU, (120, 60, 60),
                  "Sun-like stars are torn apart inside this", -40.0)]
        hole = view.to_camera(centre[np.newaxis, :])[0]
        for radius, colour, text, angle in rings:
            ring = centre + radius * np.column_stack([np.cos(circle), np.sin(circle), np.zeros_like(circle)])
            draw_polyline(self.screen, view, ring, colour, antialias=True)
            big_enough = hole[2] > view.near and radius * view.focal / hole[2] > 60    # label only when zoomed in
            if self.show_labels and big_enough:
                a = math.radians(angle)
                point = view.to_camera((centre + radius * np.array([math.cos(a), math.sin(a), 0.0]))[np.newaxis, :])[0]
                if point[2] > view.near:
                    x, y = view.to_screen(point)
                    self.screen.blit(self.label(text, colour), (int(x + 4), int(y - 8)))

    def draw_disk(self, view: View) -> None:
        """The accretion disk round the scene's black hole, with its shadow and photon ring, every ray
        of light bent by the hole (see PhotonPaths).

        For each pixel near the hole, its ray is followed in towards the hole and the disk is wherever
        it first crosses the disk's plane between DISK_INNER and DISK_OUTER: the first crossing shows
        the disk itself, the second the far side of the disk bent up over the shadow (and its underside
        below it), the third a thin ring hugging the shadow. Rays that miss the disk and fall in are the
        shadow. The gas orbits, so the side coming towards us is brighter and bluer (Doppler beaming),
        and light climbing out loses energy (gravitational redshift). Drawn at reduced resolution, only
        round the hole, then smoothed up, like the smoke.
        """
        self.disk_drawn = False
        state = self.hole_state()
        if state is None or not self.preset.accretion_disk:
            return
        centre, r_s = state
        # Where the hole is from the camera, rounded to 1/1000 of its horizon, so that what's worked out
        # from it holds still while the camera does (the hole wobbles a little as its neighbours pull it).
        rounded = np.round(view.to_camera(centre[np.newaxis, :])[0] / r_s, 3) + 0.0     # + 0.0: no -0.0
        hole = rounded * r_s
        distance = float(np.linalg.norm(rounded))                    # from the camera to the hole [r_s]
        if hole[2] <= view.near or distance < 1.3 * DISK_OUTER:      # too close to see it this way
            return
        width, height = self.screen.get_size()
        hx, hy = view.to_screen(hole)
        radius = 1.2 * DISK_OUTER / distance * view.focal           # the disk and its bent images
        if hx + radius < 0 or hx - radius > width or hy + radius < 0 or hy - radius > height:
            return
        self.disk_drawn = True
        # Following the rays is the slow part, and only depends on where the camera is: keep it until it
        # moves. While it's moving, follow them at half the resolution, then sharpen up once it stops.
        key = (rounded.tobytes(), view.rotation.tobytes(), view.focal, width, height)
        moving, self._disk_last_key = key != self._disk_last_key, key
        cached = self._disk_view
        if cached is None or cached[0] != key or (cached[1] and not moving):
            scale = max(DISK_SCALE, round(2.0 * radius / math.sqrt(DISK_BUDGET), 1)) * (2.0 if moving else 1.0)
            box = (max(int((hx - radius) / scale), 0), min(int((hx + radius) / scale) + 1, int(width / scale) + 1),
                   max(int((hy - radius) / scale), 0), min(int((hy + radius) / scale) + 1, int(height / scale) + 1))
            self._disk_view = (key, moving, scale, box, self.trace_disk(view, hole, r_s, box, scale, BIG_DISK))
        _, _, scale, (x0, x1, y0, y1), traced = self._disk_view
        small = to_surface(self.disk_pixels(traced), "RGBA").convert_alpha()
        x, y = round(x0 * scale), round(y0 * scale)
        smooth = pygame.transform.smoothscale(small, (round(x1 * scale) - x, round(y1 * scale) - y))
        self.screen.blit(smooth, (x, y), special_flags=pygame.BLEND_PREMULTIPLIED)
        haze = self.sprites.haze(2.0 * DISK_OUTER / distance * view.focal, HOLE_HAZE)    # a warm glow round it all
        self.screen.blit(haze, haze.get_rect(center=(round(hx), round(hy))), special_flags=pygame.BLEND_RGB_ADD)

    def disk_pixels(self, traced: tuple) -> np.ndarray:
        """A traced disk (see trace_disk) as RGBA pixels for this moment. The gas turns (DISK_SPIN times
        as fast as it really orbits), carrying its streaks round: they start out as trailing spirals,
        and the inner gas orbiting faster winds them up tighter."""
        cells, rings, spot, omega, colour, brightness, base = traced
        texture = self._disk_texture
        turned = np.mod((spot - omega * np.float32(self.system.t * DISK_SPIN)) * np.float32(0.5 / math.pi), 1.0)
        column = (turned * texture.shape[1]).astype(np.intp) % texture.shape[1]
        row, part = rings.astype(np.intp), rings % np.float32(1.0)          # between two rows, so no stair steps
        streaks = texture[row, column] * (np.float32(1.0) - part) + texture[row + 1, column] * part
        rgba = base.copy()
        flat = rgba.reshape(-1, 4)
        flat[cells, :3] = np.minimum(flat[cells, :3] + colour * np.minimum(streaks * brightness, 2.5)[:, None], 255.0)
        return rgba

    def draw_small_hole(self, view: View, i: int, point: np.ndarray, horizon: float) -> float:
        """A small black hole (the stellar one in scene 5), drawn like the big one but small and in
        bluish purple: its own disk (SMALL_DISK), traced as if seen from 60 horizon radii away and
        shrunk so that a horizon radius is ``horizon`` pixels. ``point`` is where it is in camera space.
        Returns how far from its centre it reaches on screen [px], for its label."""
        reach = 1.2 * SMALL_DISK.outer                              # half the picture, in horizon radii
        size = SMALL_DISK_PIXELS
        # Trace it as if our camera were looking straight at it, so it's centred (it's small enough
        # that being off to one side makes no visible difference).
        forward = (point / np.linalg.norm(point)) @ view.rotation
        right = np.cross(view.rotation[1], forward)
        right /= np.linalg.norm(right)
        aim = SimpleNamespace(centre=np.array([size / 2.0, size / 2.0]), focal=size * 60.0 / (2.0 * reach),
                              rotation=np.stack([right, np.cross(forward, right), forward]))
        key = (np.round(aim.rotation @ np.array(SMALL_DISK.normal), 2) + 0.0).tobytes()    # its tilt, as we see it
        name = self.system.names[i]
        if self._small_holes.get(name, (None,))[0] != key:
            r_s = float(self.radii[i])
            self._small_holes[name] = (key, self.trace_disk(aim, np.array([0.0, 0.0, 60.0 * r_s]), r_s,
                                                            (0, size, 0, size), 1.0, SMALL_DISK))
        width = min(max(round(2.0 * reach * horizon), 8), 800)
        x, y = view.to_screen(point)
        picture = to_surface(self.disk_pixels(self._small_holes[name][1]), "RGBA").convert_alpha()
        picture = pygame.transform.smoothscale(picture, (width, width))
        self.screen.blit(picture, picture.get_rect(center=(round(x), round(y))),
                         special_flags=pygame.BLEND_PREMULTIPLIED)
        haze = self.sprites.haze(2.0 * SMALL_DISK.outer * horizon, SMALL_DISK.haze)
        self.screen.blit(haze, haze.get_rect(center=(round(x), round(y))), special_flags=pygame.BLEND_RGB_ADD)
        return 0.6 * width

    def trace_disk(self, view, hole: np.ndarray, r_s: float, box: tuple[int, int, int, int], scale: float,
                   look: "DiskLook"):
        """Follow the ray through each pixel of ``box`` (on a grid ``scale`` times coarser than the screen)
        past the hole at camera-space position ``hole`` [AU], with horizon radius ``r_s`` [AU] and a disk
        that looks like ``look`` (see draw_disk). Returns, for the pixels that see the disk: their flat
        indices in the box, the texture row for their radius, where on the disk they look (angle), the
        gas's orbital angular speed there [rad/s], their colour and brightness; and the box as RGBA
        (uint8) without the disk: the shadow and the photon ring."""
        if self._paths is None:
            self._paths = PhotonPaths.compute(1.25 * DISK_OUTER, count=1536)
            self._disk_texture = disk_texture(np.random.default_rng(5))
        x0, x1, y0, y1 = box
        distance = float(np.linalg.norm(hole)) / r_s
        # Each pixel's ray, in camera space. It travels in a plane through the hole: e1 points from the
        # hole back to the camera, e2 the way the ray heads across. Its impact parameter is b [r_s].
        sx = ((np.arange(x0, x1) + 0.5) * scale - view.centre[0]).astype(np.float32)
        sy = (view.centre[1] - (np.arange(y0, y1) + 0.5) * scale).astype(np.float32)
        dx, dy = (a.ravel() for a in np.broadcast_arrays(sx[None, :], sy[:, None]))
        length = np.sqrt(dx * dx + dy * dy + np.float32(view.focal) ** 2)
        d = (dx / length, dy / length, np.float32(view.focal) / length)
        towards = (hole / np.linalg.norm(hole)).astype(np.float32)
        cos_a = d[0] * towards[0] + d[1] * towards[1] + d[2] * towards[2]
        sin_a = np.sqrt(np.maximum(1.0 - cos_a * cos_a, 1e-12))
        b = np.float32(distance) * sin_a
        ahead = cos_a > 0
        # A thin photon ring round the shadow (light only; hidden wherever the disk is in front of it).
        width_b = max(0.06, 0.7 * scale * distance / view.focal)
        ring = np.exp(-((b - PHOTON_RING) / width_b) ** 2) * ahead
        alpha = np.zeros(len(b), dtype=np.float32)
        # Only rays passing close enough can meet the disk or fall in.
        near = np.flatnonzero(ahead & (b < 1.25 * look.outer))
        bn, cn, sn = b[near], cos_a[near], sin_a[near]
        normal = (view.rotation @ np.array(look.normal)).astype(np.float32)
        across = (view.rotation @ np.array(look.across)).astype(np.float32)
        around = np.cross(normal, across)
        e2 = [(d[k][near] - cn * towards[k]) / sn for k in range(3)]
        n_e1 = -float(normal @ towards)
        n_e2 = normal[0] * e2[0] + normal[1] * e2[1] + normal[2] * e2[2]
        # The ray crosses the disk's plane each time its angle round the hole reaches phi + k pi.
        phi = np.mod(np.arctan2(-n_e1, n_e2), np.float32(math.pi))
        start = np.arcsin(np.minimum(bn / np.float32(distance), 1.0))   # angle swept before reaching the camera
        u_hit = np.zeros(len(near), dtype=np.float32)
        crossing = np.full(len(near), -1, dtype=np.int8)
        todo = np.arange(len(near))
        for k in range(3):                                         # the first crossing that meets the disk
            u = self._paths.lookup(bn[todo], start[todo] + phi[todo] + np.float32(k * math.pi))
            meets = (u >= 1.0 / look.outer) & (u <= 1.0 / look.inner)
            u_hit[todo[meets]], crossing[todo[meets]] = u[meets], k
            todo = todo[~meets]
        hit = crossing >= 0
        alpha[near[~hit & (bn < PHOTON_RING)]] = 1.0               # fell in without meeting the disk: shadow
        u = u_hit[hit]
        angle = phi[hit] + np.float32(math.pi) * crossing[hit]
        r = 1.0 / u
        cos_p, sin_p = np.cos(angle), np.sin(angle)
        e2h = [e2[k][hit] for k in range(3)]
        p = [-cos_p * towards[k] + sin_p * e2h[k] for k in range(3)]                # unit, hole to the hit
        dp = [sin_p * towards[k] + cos_p * e2h[k] for k in range(3)]                # along the ray's sweep
        spot = np.arctan2(sum(p[k] * around[k] for k in range(3)), sum(p[k] * across[k] for k in range(3))) \
            + DISK_SHEAR * np.log(r)                                                # streaks as trailing spirals
        omega = (C_LIGHT / (r_s * AU) / np.sqrt(2.0 * r ** 3)).astype(np.float32)   # the gas's orbit [rad/s]
        rings = np.clip((r - look.inner) / (look.outer - look.inner) * (self._disk_texture.shape[0] - 1),
                        0.0, self._disk_texture.shape[0] - 1.001).astype(np.float32)   # texture row, fractional
        # Doppler and gravitational shift g: the gas orbits at speed beta (in units of c) along
        # normal x p, and the light leaves it heading back along the ray.
        step = np.float32(0.01)
        psi = start[hit] + angle
        slope = (self._paths.lookup(bn[hit], psi + step) - self._paths.lookup(bn[hit], psi - step)) / (2 * step)
        dr = -slope / (u * u)                                                        # dr / dphi
        motion = [normal[(k + 1) % 3] * p[(k + 2) % 3] - normal[(k + 2) % 3] * p[(k + 1) % 3] for k in range(3)]
        cos_t = -r * sum(dp[k] * motion[k] for k in range(3)) / np.sqrt(dr * dr + r * r)
        beta = 1.0 / np.sqrt(2.0 * (r - 1.0))
        g = np.sqrt(1.0 - beta * beta) / (1.0 - beta * cos_t) * np.sqrt(1.0 - 1.0 / r)
        # A thin disk's temperature, T ~ (r^-3 (1 - sqrt(r_in / r)))^(1/4), relative to its peak.
        flux = np.maximum((look.inner / r) ** 3 * (1.0 - np.sqrt(look.inner / r)) / 0.0567, 0.0)  # 1 at its peak
        fade = np.clip((look.outer - r) / (0.3 * look.outer), 0.0, 1.0) ** 2       # a soft outer edge
        brightness = (np.power(flux, 0.3) * np.power(g, DISK_BEAMING) * fade).astype(np.float32)
        colour = colour_ramp(np.power(flux, 0.25) * g, look.colours)
        alpha[near[hit]] = np.maximum(alpha[near[hit]], fade)
        ring[near[hit]] *= 1.0 - fade
        base = np.empty((len(b), 4), dtype=np.uint8)
        base[:, :3] = np.minimum(ring[:, None] * np.array(look.ring, dtype=np.float32), 255.0)
        base[:, 3] = np.clip(255.0 * alpha, 1.0, 255.0)            # never 0: see draw_smoke
        return (near[hit], rings, spot.astype(np.float32), omega, colour, brightness,
                base.reshape(y1 - y0, x1 - x0, 4))

    def draw_debris(self, view: View) -> None:
        """A star's remains after a tidal disruption: hot near the hole, cooling as they fly out,
        plus a glow from the fragments falling in."""
        state = self.hole_state()
        if state is None:
            return
        centre, r_s = state
        layer = self.glow_layer()
        hole = view.to_camera(centre[np.newaxis, :])[0]
        if self.flare > 0.02 and hole[2] > view.near:
            hx, hy = view.to_screen(hole)
            glow = self.sprites.nova_glow(min(self.flare, 1.0), max(30.0, 7.0 * r_s * view.focal / hole[2]))
            layer.blit(glow, (int(hx - glow.get_width() / 2), int(hy - glow.get_height() / 2)),
                       special_flags=pygame.BLEND_RGB_ADD)
        if self.debris is not None and len(self.debris.x):
            points = self.debris.x / AU
            r = np.linalg.norm(points - centre, axis=1) / r_s
            cam = view.to_camera(points)
            ahead = cam[:, 2] > view.near
            xy = np.clip(view.to_screen(cam[ahead]), -1e5, 1e5).astype(int)
            kelvin = np.clip(3000.0 + 14000.0 * 6.0 / np.maximum(r[ahead], 6.0), 2500.0, 16000.0)
            redshift = np.sqrt(np.clip(1.0 - 1.0 / np.maximum(r[ahead], 1.0), 0.0, 1.0))
            colours = (temperature_colour(kelvin) * redshift[:, None]).astype(int)
            for (x, y), colour in zip(xy.tolist(), colours.tolist()):
                pygame.draw.circle(layer, colour, (x, y), 1)
        self.screen.blit(layer, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def draw_bodies(self, view: View, positions: np.ndarray) -> None:
        cam = view.to_camera(positions)
        finite = np.all(np.isfinite(cam), axis=1)
        depth = np.where(finite, cam[:, 2], -np.inf)
        screen = view.to_screen(np.where(finite[:, None], cam, 1.0))
        state = self.hole_state()
        for i in np.argsort(-depth):                   # farthest first
            if depth[i] <= view.near:
                continue
            x, y = screen[i]
            is_star = i in self.star_set
            radius = self.radii[i] * self.size_factor * view.focal / depth[i]
            main_hole = self.hole is not None and self.system.names[i] == self.hole.name
            if self.is_hole[i] and main_hole and self.disk_drawn:
                radius = PHOTON_RING * self.radii[i] * view.focal / depth[i]   # drawn with its disk
            elif self.is_hole[i] and not main_hole:   # a small hole, with its own little disk
                horizon = max(self.radii[i] * self.size_factor * view.focal / depth[i], 1.0)
                radius = self.draw_small_hole(view, i, cam[i], horizon)
            elif self.is_hole[i]:                      # a black disk (the horizon) inside its photon ring
                horizon = max(self.radii[i] * view.focal / depth[i], 2.0)
                pygame.draw.circle(self.screen, (0, 0, 0), (int(x), int(y)), int(horizon))
                ring, m = self.sprites.ring(max(PHOTON_RING * horizon, 5.0), self.colours[i])
                self.screen.blit(ring, (int(x - m), int(y - m)), special_flags=pygame.BLEND_RGB_ADD)
                radius = PHOTON_RING * horizon
            else:
                colour = self.colours[i]
                if state is not None:                  # light climbing out of the hole's gravity loses energy
                    distance = float(np.linalg.norm(positions[i] - state[0])) / state[1]
                    redshift = math.sqrt(max(0.0, 1.0 - 1.0 / max(distance, 1.0)))
                    colour = dim(colour, round(redshift * 40) / 40)   # in steps, so the star sprites get reused
                radius = min(max(radius, MIN_STAR_PX if is_star else MIN_PLANET_PX), MAX_BODY_PX)
                if is_star:
                    glow, m = self.sprites.star_glow(radius, colour)
                    width, height = self.screen.get_size()
                    if x + m < 0 or x - m > width or y + m < 0 or y - m > height:
                        continue                       # off the screen, glow and all
                    self.screen.blit(glow, (int(x - m), int(y - m)), special_flags=pygame.BLEND_RGB_ADD)
                    disc, n = self.star_sprite(i, radius, view, colour)
                    self.screen.blit(disc, (int(x - n), int(y - n)))
                else:
                    look = self.looks[i]
                    reach = radius * (float(look.rings[0][-1]) if look is not None and look.rings is not None else 1.0)
                    width, height = self.screen.get_size()
                    if x + reach < 0 or x - reach > width or y + reach < 0 or y - reach > height:
                        continue                       # off the screen: don't spend time drawing it
                    sprite, n = self.planet_sprite(i, radius, view, cam)
                    self.screen.blit(sprite, (int(x - n), int(y - n)))
                    radius = 0.8 * n                   # rings reach further out: keep the label clear of them
            if self.show_labels:
                label = self.label(self.system.names[i], self.colours[i])
                reach = 0.75 * radius if self.is_hole[i] else radius     # tuck labels in against a big ring
                self.screen.blit(label, (int(x + reach + 4), int(y - reach - label.get_height() + 4)))

    def star_sprite(self, i: int, radius: float, view: View, tint) -> tuple[pygame.Surface, int]:
        """Body i as a star ``radius`` pixels across its radius, in ``tint``: its surface turning about
        its tilted axis (see planets.orientation)."""
        look = self.looks[i] if isinstance(self.looks[i], stars.StarLook) else stars.look(tuple(self.colours[i]))
        lean = zlib.crc32(self.system.names[i].encode()) % 360          # which way its axis leans
        axis, prime = planets.orientation(look, self.system.t, lean)
        return self.sprites.star(radius, look, view.rotation @ axis, view.rotation @ prime, tint)

    def planet_sprite(self, i: int, radius: float, view: View, cam: np.ndarray) -> tuple[pygame.Surface, int]:
        """Body i as a planet ``radius`` pixels across its radius: its surface turning about its tilted
        axis (see planets.orientation), its clouds drifting, lit by the stars round it."""
        look = self.looks[i] or planets.look("", tuple(self.colours[i]))
        lean = zlib.crc32(self.system.names[i].encode()) % 360          # which way its axis leans: fixed per planet
        axis, prime = planets.orientation(look, self.system.t, lean)
        clouds = 0.12 * 2.0 * math.pi * self.system.t / (look.day * DAY * planets.SPIN_SLOWDOWN)
        return self.sprites.planet(radius, look, view.rotation @ axis, view.rotation @ prime,
                                   self.lights_for(i, cam), clouds)

    def draw_flashes(self, view: View) -> None:
        """An expanding glow and shock ring where each recent collision happened."""
        for flash in self.flashes:
            cam = view.to_camera(flash.position[np.newaxis, :])[0]
            if cam[2] <= view.near:
                continue
            x, y = view.to_screen(cam)
            progress = flash.age / FLASH_FRAMES
            fade = 1.0 - progress
            glow, m = self.sprites.burst(12 + 60 * progress, flash.colour, fade)
            self.screen.blit(glow, (int(x - m), int(y - m)), special_flags=pygame.BLEND_RGB_ADD)
            pygame.draw.circle(self.screen, dim(flash.colour, fade), (int(x), int(y)), int(8 + 110 * progress), 2)

    def glow_layer(self) -> pygame.Surface:
        """A black, screen-sized surface for drawing things that add light (blitted with BLEND_RGB_ADD)."""
        if self._glow_layer is None or self._glow_layer.get_size() != self.screen.get_size():
            self._glow_layer = pygame.Surface(self.screen.get_size())
        self._glow_layer.fill((0, 0, 0))
        return self._glow_layer

    def draw_smoke(self, view: View) -> None:
        """Each supernova's smoke and glow. Both are soft, so they're drawn at low resolution, only
        where they are, then smoothed up to full size: cheap however much of the screen they cover.

        The smoke is puffs of gas drifting out with the debris, cyan-blue in the middle of the cloud and
        olive and rust towards its edge, lit by the supernova (so brightest around the light curve's
        peak) and thinning out over the months. Where puffs overlap it gets thicker: their optical
        depths add up. The glow follows the supernova's brightness and adds light on top.
        """
        t = self.system.t
        width, height = self.screen.get_size()
        puffs = self.sprites.smoke()
        size = puffs.shape[1] - 1                                    # texture size, without the zero padding
        for nova in self.supernovae:
            age_days = nova.ejecta.age(t) / DAY
            light, fade = supernova_light(age_days), supernova_fade(age_days)
            opacity = smoke_opacity(age_days) * fade
            glow = min(fade * max(light, math.exp(-nova.frames / 20.0)), 1.0)
            centre = view.to_camera(nova.ejecta.centre_at(t)[np.newaxis, :] / AU)[0]
            if centre[2] <= view.near or (opacity < 0.01 and glow < 0.02):
                continue
            smoke = nova.smoke
            cam = view.to_camera(smoke.positions(nova.ejecta, t) / AU)
            ahead = np.flatnonzero(cam[:, 2] > view.near) if opacity >= 0.01 else np.zeros(0, dtype=int)
            radii = (smoke.sizes[ahead] * nova.front_speed * age_days * DAY * smoke_swell(age_days) / AU
                     * view.focal / cam[ahead, 2])
            # Coarser pixels when the puffs cover a lot of the screen, so the cost stays about the same.
            covered = float(np.minimum((2.0 * radii + 2.0) ** 2, width * height).sum())
            scale = max(SMOKE_SCALE, math.sqrt(covered / SMOKE_BUDGET))
            w, h = int(width / scale) + 2, int(height / scale) + 2
            drawn = [(k, x, y, r, covered_pixels(x, y, r, w, h)) for k, (x, y), r in
                     zip(ahead.tolist(), (view.to_screen(cam[ahead]) / scale).tolist(), (radii / scale).tolist())
                     if r > 0]
            drawn = [puff for puff in drawn if puff[4][0] < puff[4][1] and puff[4][2] < puff[4][3]]  # on screen
            gx, gy = view.to_screen(centre) / scale
            g_radius = min(max(45.0, NOVA_GLOW_SIZE * nova.ejecta.front(t, 0.5) / AU * view.focal / centre[2]),
                           650.0) / scale
            g_box = covered_pixels(gx, gy, g_radius, w, h) if glow >= 0.02 else (0, 0, 0, 0)
            boxes = [box for *_, box in drawn] + ([g_box] if g_box[0] < g_box[1] and g_box[2] < g_box[3] else [])
            # The fragments' light averaged over each of these coarse pixels (pygame's box filter, so
            # cheap), for a soft glow round the filaments, as if they were glowing gas.
            sparks, (a, b, c, d) = self.spark_layer(view), nova.screen_bounds(view, t)
            spark_box = (max(int(a / scale), 0), min(int(b / scale) + 1, w - 2),
                         max(int(c / scale), 0), min(int(d / scale) + 1, h - 2))
            averaged = None
            if spark_box[0] < spark_box[1] and spark_box[2] < spark_box[3]:
                x0, x1, y0, y1 = spark_box
                area = pygame.Rect(round(x0 * scale), round(y0 * scale), 0, 0)
                area.size = (min(round(x1 * scale), width) - area.x, min(round(y1 * scale), height) - area.y)
                if area.w > 0 and area.h > 0:
                    averaged = pygame.surfarray.array3d(pygame.transform.smoothscale(
                        sparks.subsurface(area), (x1 - x0, y1 - y0))).transpose(1, 0, 2)
                    boxes.append(spark_box)
            if not boxes:
                continue
            # Only the part of the screen with smoke or glow in it, plus a pixel all round for the smoothing.
            left, right = max(min(b[0] for b in boxes) - 1, 0), min(max(b[1] for b in boxes) + 1, w)
            top, bottom = max(min(b[2] for b in boxes) - 1, 0), min(max(b[3] for b in boxes) + 1, h)
            thickness = np.zeros((len(SMOKE_TINTS), bottom - top, right - left), dtype=np.float32)
            for k, x, y, r, (x0, x1, y0, y1) in drawn:               # each puff adds to its tint's thickness
                stretch = size / (2.0 * r)
                u = ((np.arange(x0, x1) + (0.5 - x)) * stretch + size / 2).astype(np.intp)    # 0 to size
                v = ((np.arange(y0, y1) + (0.5 - y)) * stretch + size / 2).astype(np.intp)
                thickness[smoke.tint[k], y0 - top:y1 - top, x0 - left:x1 - left] += \
                    puffs[smoke.texture[k]][v[:, None], u] * np.float32(smoke.thickness[k] * opacity)
            depth = thickness.sum(axis=0)
            cover = -np.expm1(-depth)                                # how much of what's behind it the smoke hides
            shade = cover * np.float32(SMOKE_LIGHT[0] + SMOKE_LIGHT[1] * light) / np.maximum(depth, 1e-6)
            rgb = np.tensordot(thickness, SMOKE_TINTS, axes=(0, 0)) * shade[..., None]   # premultiplied by the cover
            x0, x1, y0, y1 = g_box
            if x0 < x1 and y0 < y1:
                dx = (np.arange(x0, x1) + (0.5 - gx)) / g_radius
                dy = (np.arange(y0, y1) + (0.5 - gy)) / g_radius
                falloff = GLOW_FALLOFF[(((dy * dy)[:, None] + dx * dx) * GLOW_STEPS).astype(np.intp)]
                rgb[y0 - top:y1 - top, x0 - left:x1 - left] += (np.float32(glow) * falloff)[..., None] \
                    * glow_colour(age_days)
            if averaged is not None:                                 # the glow, brightening more gently
                x0, x1, y0, y1 = spark_box                           # where the debris is dense
                halo = averaged * np.float32(FILAMENT_HALO)
                rgb[y0 - top:y1 - top, x0 - left:x1 - left] += halo / (1.0 + halo / np.float32(255.0))
            rgba = np.empty(rgb.shape[:2] + (4,), dtype=np.uint8)
            rgba[..., :3] = np.minimum(rgb, 255.0)
            # Premultiplied blending: the smoke hides what's behind it by its cover, and the glow just adds
            # light. The alpha is never 0, because pygame skips fully transparent pixels in some blits.
            rgba[..., 3] = np.clip(255.0 * cover, 1.0, 255.0)
            small = to_surface(rgba, "RGBA").convert_alpha()        # the screen's byte order: a much faster blit
            x, y = round(left * scale), round(top * scale)
            smooth = pygame.transform.smoothscale(small, (round(right * scale) - x, round(bottom * scale) - y))
            self.screen.blit(smooth, (x, y), special_flags=pygame.BLEND_PREMULTIPLIED)

    def draw_supernovae(self, view: View) -> None:
        """The debris itself: every fragment where the physics puts it, as a single pixel of light in
        its filament's colour (whitened while it's hot), slowest on top, and a faint ring marking the
        blast front while it sweeps past the planets. (The glow round them is drawn with the smoke.)"""
        if not self.supernovae:
            return
        t = self.system.t
        layer = self.spark_layer(view)
        for nova in self.supernovae:
            age_days = nova.ejecta.age(t) / DAY
            centre = view.to_camera(nova.ejecta.centre_at(t)[np.newaxis, :] / AU)[0]
            ring = (0.25 + 0.5 * supernova_light(age_days) * supernova_fade(age_days)) * math.exp(-age_days / 2.0)
            if centre[2] > view.near and ring > 0.03:
                cx, cy = view.to_screen(centre)
                front = nova.ejecta.front(t) / AU * view.focal / centre[2]
                if 3 < front < 4000:
                    pygame.draw.circle(layer, dim(BLAST_RING, ring), (int(cx), int(cy)), int(front), 2)
        self.screen.blit(layer, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def spark_layer(self, view: View) -> pygame.Surface:
        """A black, screen-sized surface with every supernova fragment plotted on it for this frame.
        Drawn once per frame and shared: the smoke layer takes the glow round the filaments from it,
        then it's added on top of everything (blitted with BLEND_RGB_ADD)."""
        key = (self.system.t, view.eye.tobytes(), view.rotation.tobytes(), view.focal, self.screen.get_size())
        if self._sparks is None or self._sparks.get_size() != self.screen.get_size():
            self._sparks, self._sparks_key = pygame.Surface(self.screen.get_size()), None
        if self._sparks_key != key:
            self._sparks.fill((0, 0, 0))
            for nova in self.supernovae:
                plot_points(self._sparks, *nova.screen_points(view, self.system.t))
            self._sparks_key = key
        return self._sparks

    def lights_for(self, i: int, cam: np.ndarray) -> list[tuple[np.ndarray, float]]:
        """Direction to each star (camera space), weighted by 1/distance^2 and normalised."""
        lights = []
        for s in self.stars:
            offset = cam[s] - cam[i]
            dist2 = float(offset @ offset)
            if s != i and math.isfinite(dist2) and dist2 > 0:
                lights.append((offset / math.sqrt(dist2), 1.0 / dist2))
        if not lights:
            return [(DEFAULT_LIGHT, 1.0)]
        total = sum(weight for _, weight in lights)
        return [(direction, weight / total) for direction, weight in lights]

    def label(self, text: str, colour) -> pygame.Surface:
        key = (text, tuple(colour))
        if key not in self._labels:
            self._labels[key] = self.label_font.render(text, True, mix(colour, TEXT_COLOUR, 0.5))
        return self._labels[key]

    def draw_hud(self) -> None:
        s = self.system
        drift = (s.energy() - self.energy0) / abs(self.energy0) if self.energy0 else 0.0
        momentum_drift = float(np.linalg.norm(s.momentum() - self.momentum0)) / self.momentum_scale
        drift_colour = GOOD_COLOUR if abs(drift) < 1e-4 else WARN_COLOUR if abs(drift) < 1e-2 else BAD_COLOUR
        if self.follow >= 0:
            following = s.names[self.follow]
        elif self.anchor is not None:
            following = "the supernova site"
        else:
            following = "centre of mass"
        if self.inspiral is not None:      # the pair is meant to lose energy, so show how much has gone
            energy_line = (f"gravitational waves have carried off {self.energy0 - s.energy():.2e} J", DIM_COLOUR)
        elif not self.blast_settled:       # the debris' pull is changing, so energy isn't conserved yet
            energy_line = ("energy: changing while the blast carries the star's mass past the planets", DIM_COLOUR)
        else:
            since = "  (since the blast passed)" if self.anchor is not None else "  (since last crash)" if self.collisions else ""
            energy_line = (f"energy drift   dE/E0 = {drift:+.2e}{since}", drift_colour)
        if self.blast_settled:
            momentum_line = (f"momentum drift       = {momentum_drift:.1e}", DIM_COLOUR)
        else:
            momentum_line = ("momentum: changing too, while the debris pulls on the planets", DIM_COLOUR)
        capped = ", max" if self.capped else ""
        slow = "  SLOW MOTION" if self.speed_cap is not None else ""
        lines = [
            (self.preset.name, TEXT_COLOUR),
            (f"t = {format_time(s.t)}", TEXT_COLOUR),
            (f"speed {format_speed(self.effective_speed)}  "
             f"(dt {format_duration(self.last_dt)}, {self.last_steps} steps/frame{capped}){slow}",
             WARN_COLOUR if slow else DIM_COLOUR),
            (f"integrator: {self.integrators[self.integrator]}", DIM_COLOUR),
            (f"collisions: {COLLISION_MODES[self.collision_mode]} (K)"
             + (f", {self.collisions} so far" if self.collisions else ""), DIM_COLOUR),
            energy_line,
            momentum_line,
            (f"camera on {following}, {self.camera.distance:.3g} AU away   {self.clock.get_fps():.0f} fps",
             DIM_COLOUR),
        ]
        countdown = self.inspiral_countdown()
        if countdown:
            lines.append((countdown, WARN_COLOUR))
        report = self.supernova_report()
        if report:
            lines.append((report, WARN_COLOUR))
        lines.extend((text, WARN_COLOUR) for text in self.black_hole_report())
        if not self.show_help:
            lines.append(("press H for help", DIM_COLOUR))
        if self.paused:
            lines.append(("PAUSED (space to resume)", WARN_COLOUR))
        if self.status_frames > 0:
            lines.append((self.status, WARN_COLOUR))
            self.status_frames -= 1
        self.draw_panel(lines, top=12)

    def draw_help(self) -> None:
        self.draw_panel([(f"{key:<13}{action}", DIM_COLOUR) for key, action in HELP_LINES], bottom=12)

    def draw_panel(self, lines, top: int | None = None, bottom: int | None = None) -> None:
        rendered = [self.font.render(text, True, colour) for text, colour in lines]
        width = max(r.get_width() for r in rendered) + 20
        height = sum(r.get_height() for r in rendered) + 14
        y = top if top is not None else self.screen.get_height() - height - (bottom or 0)
        panel = pygame.Surface((width, height), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 150))
        self.screen.blit(panel, (12, y))
        y += 7
        for r in rendered:
            self.screen.blit(r, (22, y))
            y += r.get_height()

    # ----- main loop

    def run(self, frames: int = 0, screenshot: str | None = None) -> None:
        count, running = 0, True
        while running:
            for event in pygame.event.get():
                running = self.handle_event(event) and running
            self.step_frame()
            pygame.display.flip()
            self.clock.tick(FPS)
            count += 1
            if frames and count >= frames:
                running = False
        if screenshot:
            pygame.image.save(self.screen, screenshot)
        pygame.quit()


def run(preset: str = "supernova", size: tuple[int, int] = (1100, 700), frames: int = 0,
        screenshot: str | None = None) -> None:
    App(preset, size).run(frames=frames, screenshot=screenshot)
