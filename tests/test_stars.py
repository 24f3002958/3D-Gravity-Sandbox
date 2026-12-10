"""The stars' looks (blackbody colours, limb darkening, spots, glows) and the sky behind them."""
import math

import numpy as np
import pytest

from gravity_sandbox import presets, stars


def test_blackbody_colours_run_from_orange_through_white_to_blue():
    cool, sun, hot = (np.array(stars.blackbody_colour(k)) for k in (3000.0, stars.SUN_KELVIN, 20000.0))
    assert cool[0] == 255 and cool[2] < 130                        # a red dwarf is orange
    assert sun[0] == 255 and sun.min() > 225 and sun[0] >= sun[1] >= sun[2]   # the Sun: a faintly warm white
    assert hot[2] == 255 and hot[0] < 190                          # a hot star is blue-white
    kelvins = np.linspace(2500.0, 40000.0, 60)
    blueness = np.array([stars.blackbody_colour(k)[2] / stars.blackbody_colour(k)[0] for k in kelvins])
    assert np.all(np.diff(blueness) >= 0)                          # hotter is always bluer


def test_every_star_in_the_scenes_is_the_colour_of_its_temperature():
    for make in (presets.solar_system, presets.figure_eight, presets.supernova_finale, presets.black_hole):
        for body in make().bodies:
            if body.is_star:
                assert body.temperature > 0
                assert tuple(body.colour) == stars.blackbody_colour(body.temperature)


def test_a_star_is_brightest_in_the_middle_and_darker_and_redder_at_its_edge():
    sun = stars.look(stars.blackbody_colour(stars.SUN_KELVIN), stars.SUN_KELVIN)
    rgba, n = stars.draw(sun, 40.0, axis=(0.0, 1.0, 0.0), prime=(0.0, 0.0, -1.0))
    centre = rgba[n, n, :3].astype(float)
    edge = rgba[n, n + 38, :3].astype(float)                       # just inside the edge
    assert centre.min() > 230                                      # white-hot
    assert edge.sum() < 0.88 * centre.sum()
    assert edge[0] / edge[2] > 1.3 * centre[0] / centre[2]         # the edge is redder (limb darkening)
    assert rgba[0, 0, 3] == 0 and rgba[n, n, 3] == 255             # transparent corners
    hot = stars.look(stars.blackbody_colour(20000.0), 20000.0)
    assert hot.limb.max() < sun.limb.max()                         # hot stars darken less towards their edges


def test_sun_like_stars_have_spots_and_hot_ones_are_smooth():
    sun = stars.look(stars.blackbody_colour(stars.SUN_KELVIN), stars.SUN_KELVIN).surface
    hot = stars.look(stars.blackbody_colour(20000.0), 20000.0).surface
    assert sun.min() < 0.4                                         # dark sunspot umbras
    assert hot.min() > 0.95 and hot.max() < 1.05                   # no spots, hardly any granulation
    assert np.array_equal(sun, stars.surface(stars.blackbody_colour(stars.SUN_KELVIN), stars.SUN_KELVIN))


def test_small_stars_show_no_spots():
    sun = stars.look(stars.blackbody_colour(stars.SUN_KELVIN), stars.SUN_KELVIN)
    plain = stars.draw(sun, 10.0)[0]
    turned = stars.draw(sun, 10.0, axis=(0.0, 1.0, 0.0), prime=(0.0, 0.0, -1.0))[0]
    assert np.abs(plain.astype(int) - turned.astype(int)).max() <= 3   # spots fade in only on big stars


def test_a_star_glows_brightest_at_its_edge_and_fades_out():
    pixels, m = stars.glow(20.0, (255, 200, 150))
    assert pixels.shape[0] == 2 * m + 1
    row = pixels[m, m:, 0].astype(float)
    assert row[21] > row[40] > row[80] > 0                         # fading away from the edge (radius 20)...
    assert pixels[0, 0].max() == 0 and row[-1] == 0                # ...to nothing at the picture's edge
    small, k = stars.glow(3.0, (255, 255, 255))
    assert small[k, k + 20].max() > small[k + 14, k + 14].max()    # small ones have diffraction spikes


def test_the_milky_way_is_a_bright_band_round_the_sky():
    sky = stars.milky_way()
    height, width = sky.shape[:2]
    brightest = sky.max(axis=-1)
    assert np.percentile(brightest, 99.9) == pytest.approx(stars.MILKY_WAY_LEVEL, rel=0.01)
    assert brightest.max() < 2 * stars.MILKY_WAY_LEVEL           # a faint glow, a few knots brighter
    pole, centre, _ = stars.galactic_frame()
    from gravity_sandbox import planets
    latitude = np.degrees(np.arcsin(planets.sphere_points(width, height) @ pole.astype(np.float32)))
    glow = sky.max(axis=-1)
    weights = np.cos(np.radians(planets.latitude_degrees(height, width)))
    in_band = np.average(glow[np.abs(latitude) < 10], weights=weights[np.abs(latitude) < 10])
    far = np.average(glow[np.abs(latitude) > 50], weights=weights[np.abs(latitude) > 50])
    assert in_band > 6 * far
    assert np.all(np.isfinite(sky)) and sky.min() >= 0.0


def test_the_milky_ways_faint_stars_crowd_into_its_band():
    rng = np.random.default_rng(1)
    pole, _, _ = stars.galactic_frame()
    crowd = stars.crowd(rng, 4000, stars.milky_way())
    assert crowd.shape == (4000, 3)
    assert np.allclose(np.linalg.norm(crowd, axis=1), 1.0)
    assert np.mean(np.abs(np.degrees(np.arcsin(crowd @ pole))) < 15) > 0.85
    scattered = stars.star_directions(rng, 4000)
    assert np.mean(np.abs(scattered @ pole) < math.sin(math.radians(15))) < 0.75   # the others are all over


def test_bright_background_stars_glow_and_the_brightest_have_spikes():
    faint, m = stars.point((150.0, 150.0, 150.0))
    bright, k = stars.point((2000.0, 1800.0, 1500.0))
    assert k > m
    assert faint[m, m].max() == 150 and faint[0, 0].max() == 0
    assert bright[k, 0].max() > bright[k - k // 2, k - k // 2].max() * 0.2   # a spike reaches out sideways
