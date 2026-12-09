"""The planets' looks: their surface maps, and how they're turned, lit and drawn."""
import math

import numpy as np
import pytest

from gravity_sandbox import planets
from gravity_sandbox.units import DAY


def area_weights(height: int, width: int) -> np.ndarray:
    """How much of the sphere each pixel of a longitude x latitude map covers (less near the poles)."""
    return np.cos(np.radians(planets.latitude_degrees(height, width)))


def test_every_kind_has_a_map_and_it_comes_out_the_same_every_run():
    width, height = planets.MAP_SIZE
    for kind in planets.KINDS:
        look = planets.look(kind, (180, 140, 255))
        assert look.colour.shape == (height, width, 3)
        assert np.all((look.colour >= 0.0) & (look.colour <= 255.5))
    again = planets.look.__wrapped__("earth", (180, 180, 180))           # made afresh, not from the cache
    assert np.array_equal(again.colour, planets.look("earth", (180, 180, 180)).colour)


def test_earth_is_mostly_ocean_with_ice_caps_and_clouds():
    earth = planets.look("earth")
    height, width = earth.colour.shape[:2]
    weights = area_weights(height, width)
    ocean = float((earth.ocean * weights).sum() / weights.sum())
    clouds = float((earth.clouds * weights).sum() / weights.sum())
    assert 0.55 < ocean < 0.72                     # 70% under water, less what's frozen over
    assert 0.1 < clouds < 0.6
    assert earth.colour[0].min() > 200 and earth.colour[-1].min() > 200   # white at both poles
    assert earth.tilt == pytest.approx(23.4) and earth.atmosphere is not None


def test_jupiter_has_its_great_red_spot_and_saturn_its_rings():
    jupiter = planets.look("jupiter")
    height, width = jupiter.colour.shape[:2]
    lat, lon = planets.latitude_degrees(height, width), planets.longitude_degrees(height, width)
    spot = jupiter.colour[(abs(lat + 22.0) < 2.0) & (abs(lon - 40.0) < 3.0)].mean(axis=0)
    assert spot[0] > spot[2] + 60                  # reddish
    radii, _, opacity = planets.look("saturn").rings
    assert radii[0] == pytest.approx(1.24) and radii[-1] == pytest.approx(2.27)
    b_ring, cassini = opacity[(radii > 1.6) & (radii < 1.9)].mean(), opacity[(radii > 1.96) & (radii < 2.02)].mean()
    assert b_ring > 0.7 and cassini < 0.2          # the bright B ring, then the Cassini Division


def test_a_planet_is_lit_on_the_side_facing_its_star():
    rgba, n = planets.draw(planets.look("mars"), 30.0, np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]),
                           [(np.array([1.0, 0.0, 0.0]), 1.0)])          # the star off to the right
    assert rgba.shape == (2 * n + 1, 2 * n + 1, 4)
    assert rgba[n, n + 20, :3].mean() > 4 * rgba[n, n - 20, :3].mean()
    assert rgba[0, 0, 3] == 0 and rgba[n, n, 3] == 255                 # see-through round the disc


def test_saturns_rings_reach_beyond_the_planet():
    tilt = 0.4                                     # the axis leans towards us, so we see the rings from above
    axis = np.array([0.0, math.cos(tilt), -math.sin(tilt)])
    sun = np.array([0.3, 0.3, -0.9]) / np.linalg.norm([0.3, 0.3, -0.9])
    rgba, n = planets.draw(planets.look("saturn"), 20.0, axis, np.array([1.0, 0.0, 0.0]), [(sun, 1.0)])
    assert n > 2 * 20                              # the picture reaches out to the rings
    assert rgba[n, n + 35, 3] > 200 and rgba[n, n - 35, 3] > 200       # the B ring, 1.75 radii either side
    assert rgba[n, n + 23, 3] < 60                 # the gap inside the faint C ring


def test_planets_turn_slowly_about_their_tilted_axes():
    earth = planets.look("earth")
    axis, prime = planets.orientation(earth, 0.0)
    axis_later, prime_later = planets.orientation(earth, earth.day * DAY * planets.SPIN_SLOWDOWN / 4)
    assert np.allclose(axis, axis_later) and math.degrees(math.acos(axis[2])) == pytest.approx(23.4)
    assert abs(axis @ prime) < 1e-12 and abs(prime @ prime_later) < 1e-9     # a quarter turn later
