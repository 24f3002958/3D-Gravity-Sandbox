"""Runs the viewer off-screen (SDL's dummy video driver) to catch drawing and input errors."""
import numpy as np
import pytest

pygame = pytest.importorskip("pygame")

from gravity_sandbox import physics  # noqa: E402
from gravity_sandbox.units import DAY  # noqa: E402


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
    from gravity_sandbox.app import DEBRIS_PASTELS, SMOKE_PUFFS, SUPERNOVA_FRAGMENTS

    assert app.inspiral is not None and app.inspiral_countdown()
    app.days_per_second = 2000                 # races through the 3-year inspiral in about 90 frames
    for _ in range(150):
        app.step_frame()
        if app.supernovae:
            break
    assert app.supernovae, "the white dwarfs never exploded"
    nova = app.supernovae[0]
    assert nova.ejecta.age(app.system.t) == 0.0            # the frame stopped at the moment of the explosion
    assert len(nova.pastel) == len(nova.ejecta.speeds) == SUPERNOVA_FRAGMENTS
    assert set(np.unique(nova.pastel)) == set(range(len(DEBRIS_PASTELS)))     # every pastel shows up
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


def test_supernova_debris_cools_from_its_pastel_to_a_deeper_shade(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from gravity_sandbox.app import DEBRIS_HOT_WHITE, DEBRIS_STOPS, debris_colour, pastel_shades

    edge, pastel, hot = DEBRIS_STOPS
    soft, deep = pastel_shades(np.array([0, 0, 0, 2]))                     # icy blue three times, then pink
    colours = debris_colour(np.array([2 * hot, pastel, edge / 2, pastel]), soft, deep)
    hex_codes = ["#" + "".join(f"{round(float(c)):02x}" for c in rgb) for rgb in colours]
    assert hex_codes[1:] == ["#cae3eb", "#8fc1e3", "#f9c0d8"]              # pastel, deeper shade, another pastel
    icy_blue = np.array([0xCA, 0xE3, 0xEB])
    assert np.allclose(colours[0], icy_blue + DEBRIS_HOT_WHITE * (255 - icy_blue))   # hot: whitened


def test_supernova_smoke_billows_up_then_thins_out(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from gravity_sandbox.app import SUPERNOVA_DAYS, smoke_opacity, supernova_fade

    assert smoke_opacity(0.0) == 0.0                                       # no smoke at the moment of the blast
    assert smoke_opacity(0.25) > 0.95                                      # thick within a few hours
    assert smoke_opacity(100.0) < 0.5 * smoke_opacity(1.0)                 # thinning out over the months
    assert smoke_opacity(SUPERNOVA_DAYS) * supernova_fade(SUPERNOVA_DAYS) < 0.02   # barely there at the end


def test_supernova_smoke_glow_and_sparks_all_draw(app):
    from gravity_sandbox.app import View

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
    assert haze.max() > 200 and (haze > 20).mean() > 0.2    # a bright middle and smoke over much of the screen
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


def test_follow_cycles_through_the_bodies_and_back(app):
    n = app.system.n
    for _ in range(n + 1):
        app.handle_key(pygame.K_f)
        app.step_frame()
    assert app.follow == -1                                 # back on the centre of mass
    app.handle_key(pygame.K_f, pygame.KMOD_SHIFT)
    assert app.follow == n - 1
