"""Runs the viewer off-screen (SDL's dummy video driver) to catch drawing and input errors."""
import math

import numpy as np
import pytest

pygame = pytest.importorskip("pygame")

from gravity_sandbox import physics  # noqa: E402
from gravity_sandbox.units import AU, DAY  # noqa: E402


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from gravity_sandbox.app import App

    viewer = App("supernova", size=(640, 400))
    yield viewer
    pygame.quit()


def test_every_offline_preset_draws(app):
    for key in (pygame.K_1, pygame.K_3, pygame.K_4, pygame.K_5):   # 2 downloads from JPL, so it's left out
        app.handle_key(key)
        for _ in range(10):
            app.step_frame()
        assert np.all(np.isfinite(app.system.x))
        assert app.trails.count == 10
        planets = [look for look, star, hole in zip(app.looks, app.is_star, app.is_hole) if not star and not hole]
        assert all(look is not None for look in planets)           # every planet has a surface to draw


def test_the_stellar_black_hole_gets_a_small_bluish_purple_disk(app):
    from gravity_sandbox.app import View

    app.handle_key(pygame.K_5)
    app.step_frame()
    view = View(app.camera, app.screen.get_size())
    k = app.system.names.index("Stellar black hole")
    x, y = view.to_screen(view.to_camera(app.system.x[k:k + 1] / AU)[0])
    app.screen.fill((0, 0, 0))
    app.draw_bodies(view, app.system.x / AU)
    near = pygame.surfarray.array3d(app.screen)[int(x) - 30:int(x) + 30, int(y) - 30:int(y) + 30].reshape(-1, 3)
    lit = near[near.max(axis=1) > 100].astype(int)
    assert len(lit) > 30 and np.mean(lit[:, 2] > lit[:, 0]) > 0.8      # bright, and bluer than it is red
    assert max(app.screen.get_at((round(x), round(y)))[:3]) < 100       # its shadow in the middle


def test_keys_1_to_5_pick_the_scenes_in_order(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from gravity_sandbox.app import PRESET_KEYS
    from gravity_sandbox.presets import PRESETS

    assert PRESET_KEYS == {pygame.K_1: "solar", pygame.K_2: "solar-live", pygame.K_3: "figure8",
                           pygame.K_4: "supernova", pygame.K_5: "blackhole"}
    assert sorted(PRESET_KEYS.values()) == sorted(PRESETS)       # every scene has a key


def test_controls_and_camera_do_not_crash(app):
    keys = [pygame.K_i, pygame.K_i, pygame.K_t, pygame.K_l, pygame.K_g, pygame.K_RIGHTBRACKET,
            pygame.K_LEFTBRACKET, pygame.K_UP, pygame.K_DOWN, pygame.K_c, pygame.K_h, pygame.K_SPACE, pygame.K_r]
    for key in keys:
        app.handle_key(key)
        app.step_frame()
    app.camera.rotate(40, -25)
    app.camera.zoom(3)
    app.step_frame()
    assert not app.paused                                   # R restarted the preset, which unpauses


def test_k_cycles_collision_modes(app):
    from gravity_sandbox.app import COLLISION_MODES

    seen = []
    for _ in range(3):
        app.handle_key(pygame.K_k)
        seen.append(COLLISION_MODES[app.collision_mode])
        radii = app.collision_radii()
        assert (radii is None) == (seen[-1] == "off")
    assert seen == ["drawn size", "off", "real size"]


def test_supernova_explodes_in_slow_motion_and_keeps_drawing(app):
    from gravity_sandbox.app import FILAMENT_COLOURS, SMOKE_PUFFS, SUPERNOVA_FRAGMENTS

    assert app.inspiral is not None and app.inspiral_countdown()
    app.days_per_second = 2000                 # races through the 3-year inspiral in about 90 frames
    for _ in range(150):
        app.step_frame()
        if app.supernovae:
            break
    assert app.supernovae, "the white dwarfs never exploded"
    nova = app.supernovae[0]
    assert nova.ejecta.age(app.system.t) == 0.0            # the frame stopped at the moment of the explosion
    assert len(nova.colour) == len(nova.ejecta.speeds) == SUPERNOVA_FRAGMENTS
    strung = nova.ejecta.strands >= 0
    assert 0.3 < strung.mean() < 0.9                       # most of the debris is strung out along filaments
    palette = {tuple(c) for c in FILAMENT_COLOURS.tolist()}
    used = {tuple(c) for c in nova.colour[strung].tolist()}
    assert used <= palette and len(used) >= 5              # each filament in one of the Crab's colours
    assert len(nova.smoke.speeds) == SMOKE_PUFFS
    assert np.all(nova.smoke.speeds < nova.ejecta.speeds.max())             # the smoke trails the debris
    assert app.speed_cap is not None and app.speed_cap < 0.1
    assert any(isinstance(source, physics.Ejecta) for source in app.system.fields)
    assert not any(name.startswith("White dwarf") for name in app.system.names)
    assert app.system.n == 5 and not app.stars and app.inspiral is None
    assert len(app.colours) == len(app.white_dwarf) == len(app.radii) == app.trails.points.shape[0] == 5
    assert "SUPERNOVA" in app.status and app.screen_flash > 0 and app.anchor is not None
    assert app.supernova_report().startswith("supernova")

    for _ in range(30):                        # slow-motion frames: debris, glow and blast front get drawn
        app.step_frame()
    assert app.speed_cap is not None and nova.ejecta.age(app.system.t) < DAY
    assert not app.blast_settled               # the planets still feel the debris
    app.handle_key(pygame.K_UP)                # Up takes over from the slow motion
    assert app.speed_cap is None
    app.days_per_second = 2000
    for _ in range(60):                        # the blast passes, the energy readout settles
        app.step_frame()
    assert app.blast_settled and app.auto_frame


def test_supernova_debris_glows_white_hot_then_shows_its_own_colour(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from gravity_sandbox.app import DEBRIS_HOT_WHITE, DEBRIS_STOPS, FILAMENT_COLOURS, debris_colour

    cool, hot = DEBRIS_STOPS
    rust = np.repeat(FILAMENT_COLOURS[5:6], 3, axis=0)
    colours = debris_colour(np.array([cool / 2, cool, 2 * hot]), rust)
    assert np.allclose(colours[:2], rust[:2])                                        # cooled: its own colour
    assert np.allclose(colours[2], rust[2] + DEBRIS_HOT_WHITE * (255 - rust[2]))     # hot: whitened


def test_supernova_colours_run_from_cyan_in_the_middle_to_rust_at_the_edge(monkeypatch):
    """Like the Hubble image of the Crab Nebula: a pale blue glow inside, red filaments outside."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from gravity_sandbox.app import FILAMENT_COLOURS, FILAMENT_MIX, LOOSE_COLOURS, colour_ramp

    middle, edge = colour_ramp(np.array([0.0, 1.0]), LOOSE_COLOURS)
    assert middle[2] > middle[0] + 60 and edge[0] > edge[2] + 60            # bluish inside, reddish outside
    bluish = FILAMENT_COLOURS[:, 2] > FILAMENT_COLOURS[:, 0]
    (_, inner), (_, outer) = FILAMENT_MIX[0], FILAMENT_MIX[-1]
    assert np.dot(inner, bluish) > 0.6 * sum(inner) and np.dot(outer, bluish) < 0.2 * sum(outer)


def test_supernova_smoke_billows_up_then_thins_out(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from gravity_sandbox.app import SUPERNOVA_DAYS, smoke_opacity, supernova_fade

    assert smoke_opacity(0.0) == 0.0                                       # no smoke at the moment of the blast
    assert smoke_opacity(0.25) > 0.95                                      # thick within a few hours
    assert smoke_opacity(100.0) < 0.5 * smoke_opacity(1.0)                 # thinning out over the months
    assert smoke_opacity(SUPERNOVA_DAYS) * supernova_fade(SUPERNOVA_DAYS) < 0.02   # barely there at the end


def test_supernova_smoke_glow_and_sparks_all_draw(app):
    from gravity_sandbox.app import View

    app.rng = np.random.default_rng(3)         # the same explosion every run
    app.days_per_second = 2000
    for _ in range(150):
        app.step_frame()
        if app.supernovae:
            break
    app.handle_key(pygame.K_UP)                # out of slow motion
    app.days_per_second = 6
    for _ in range(40):                        # four days on: smoke, glow and debris are all out
        app.step_frame()
    view = View(app.camera, app.screen.get_size())
    app.screen.fill((0, 0, 0))
    app.draw_smoke(view)
    haze = pygame.surfarray.array3d(app.screen).max(axis=2)
    assert haze.max() > 150 and (haze > 20).mean() > 0.2    # a bright middle and smoke over much of the screen
    app.screen.fill((0, 0, 0))
    app.draw_supernovae(view)
    sparks = pygame.surfarray.array3d(app.screen).max(axis=2)
    assert (sparks > 0).sum() > 1000                        # thousands of single-pixel sparks


def test_plot_points_keeps_the_last_point_on_a_pixel_and_skips_off_screen_ones(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from gravity_sandbox.app import plot_points

    surface = pygame.Surface((10, 10))
    xy = np.array([[2.2, 3.4], [2.4, 2.6], [-5.0, 1.0], [9.6, 1.0], [np.nan, 2.0]])
    colours = np.array([[10, 20, 30], [200, 100, 50], [255, 255, 255], [255, 255, 255], [255, 255, 255]], float)
    plot_points(surface, xy, colours)
    lit = pygame.surfarray.array3d(surface).max(axis=2) > 0
    assert lit.sum() == 1 and tuple(surface.get_at((2, 3)))[:3] == (200, 100, 50)


def test_black_hole_scene_swallows_and_spaghettifies(app):
    app.handle_key(pygame.K_5)
    assert app.hole is not None and app.lens() is not None and app.black_hole_report()
    app.days_per_second = 10                   # the adaptive timestep still keeps every step accurate
    for _ in range(200):
        app.step_frame()
        if app.debris is not None:
            break
    assert "White dwarf" not in app.system.names               # crossed the event horizon
    assert "Sun-like star" not in app.system.names and app.debris is not None
    assert len(app.colours) == len(app.is_hole) == len(app.radii) == app.trails.points.shape[0] == app.system.n
    assert 0.3 < app.debris.bound_fraction < 0.7
    for _ in range(30):                        # the stream, the flare and the lensed sky all get drawn
        app.step_frame()
    assert len(app.black_hole_report()) == 2
    app.handle_key(pygame.K_k)
    app.handle_key(pygame.K_k)                 # collisions off: the horizon still swallows things
    assert app.collision_radii() is not None


def test_light_bends_round_a_black_hole_as_general_relativity_says(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from gravity_sandbox.app import PhotonPaths

    paths = PhotonPaths.compute(40.0, count=400, samples=1200)
    fell, left = paths.u[:, -1] >= 1.0, paths.u[:, -1] == 0.0
    critical = 1.5 * math.sqrt(3.0)                              # 3 sqrt(3) / 2 horizon radii
    assert np.all(fell[paths.b < critical - 0.05]) and np.all(left[paths.b > critical + 0.05])
    for b in (20.0, 35.0):     # far out, a ray is bent by 2 r_s / b (+ 15 pi/16 (r_s/b)^2): twice Newton's
        i = int(np.argmin(abs(paths.b - b)))
        gone = int(np.argmax((paths.u[i] == 0.0) & (np.arange(paths.u.shape[1]) > 1))) * paths.step
        bent = 2.0 / paths.b[i] + 15.0 * math.pi / 16.0 / paths.b[i] ** 2
        assert math.pi + bent <= gone + 1e-9 <= math.pi + bent + 1.5 * paths.step


def test_black_hole_disk_is_bent_up_over_its_shadow(app):
    from gravity_sandbox.app import View

    app.handle_key(pygame.K_5)
    app.step_frame()
    assert app.disk_drawn
    view = View(app.camera, app.screen.get_size())
    centre, r_s = app.hole_state()
    hole = view.to_camera(centre[np.newaxis, :])[0]
    x, y = view.to_screen(hole)
    per_r_s = view.focal / hole[2] * r_s                       # pixels per horizon radius
    app.screen.fill((0, 0, 0))
    app.draw_disk(view)
    light = pygame.surfarray.array3d(app.screen).max(axis=2)
    assert light[round(x), round(y)] < 100                     # the shadow, with a little haze over it
    above = [light[round(x), round(y - s * per_r_s)] for s in (4.0, 4.5, 5.0)]
    assert min(above) > 120    # the disk's far side, bent up over the top: straight lines would put nothing there


def test_follow_cycles_through_the_bodies_and_back(app):
    n = app.system.n
    for _ in range(n + 1):
        app.handle_key(pygame.K_f)
        app.step_frame()
    assert app.follow == -1                                 # back on the centre of mass
    app.handle_key(pygame.K_f, pygame.KMOD_SHIFT)
    assert app.follow == n - 1
