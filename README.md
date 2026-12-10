# 3D Gravity Sandbox

A 3D N-body gravity sandbox in Python, and the 3D successor to
[Binary-Star-Gravity-Sandbox](https://github.com/24f3002958/Binary-Star-Gravity-Sandbox).

![Time-lapse of the supernova finale: a white flash, then a nebula of glowing filaments round a cyan core spreading out past the planets](docs/supernova.gif)

*The supernova finale (key 4), sped up: two white dwarfs merge and blow apart into a nebula of glowing
filaments, styled on the Crab Nebula, that sweeps out past the planets and fades over the next eight months.*

## What's new compared with the 2D version

| 2D version | This version |
|---|---|
| Flat orbits | Full 3D: orbits can tilt; drag to rotate the view, scroll to zoom |
| Semi-implicit Euler, bodies moved one at a time | Leapfrog integrator; all forces come from the same positions in one numpy pass, so momentum is conserved |
| No way to see how accurate it is | Live energy-drift and momentum-drift readouts; press I to compare integrators |
| One hand-made scene | Presets: a white-dwarf supernova, a black hole, the real solar system from NASA/JPL Horizons, the figure-8 orbit |
| Orbit trail grows forever | Fixed-length, fading trails |

## Setup

Needs Python 3.10 or newer (tested on 3.15).

```powershell
python -m pip install -r requirements.txt
python main.py
```

`python main.py` starts on the supernova finale. `pygame-ce` is the actively maintained fork of pygame and
is imported the same way (`import pygame`). If the original `pygame` package is installed in the same
environment, uninstall it first (`python -m pip uninstall pygame`), because the two clash.

## Controls

| Input | Action |
|---|---|
| Drag mouse | Rotate the view |
| Mouse wheel | Zoom |
| 1 / 2 / 3 / 4 / 5 | Solar system / today's solar system (live from JPL) / figure-8 / supernova finale / black hole |
| Space | Pause |
| Up / Down | Double / halve the speed (also ends the supernova slow motion) |
| R | Restart the preset |
| I | Switch integrator: leapfrog, semi-implicit Euler, explicit Euler |
| K | Collisions: real sizes / drawn sizes / off |
| F / Shift+F | Follow the next / previous body (starts on the centre of mass) |
| T / C | Trails on or off / clear trails |
| L / G | Labels / grid on or off |
| [ / ] | Smaller / bigger bodies |
| H | Show or hide the help |
| Esc | Quit |

You can also choose the starting scene: `python main.py --preset blackhole` (choices: `supernova`, `solar`,
`solar-live`, `figure8`, `blackhole`).

## Presets

- **Supernova finale**: two white dwarfs with five planets on tilted orbits around them. The pair spirals
  together, faster and faster, with a countdown on screen. After about 37 seconds they merge and explode
  as a Type Ia supernova: the playback drops into slow motion while the blast sweeps past the planets,
  then speeds back up as the debris spreads into a nebula of glowing filaments, like the Crab Nebula, that
  brightens and fades, and the planets, no longer held by anything, coast off in straight lines.
- **Solar system**: the Sun and eight planets starting from real positions and velocities from
  NASA/JPL Horizons (a snapshot for 2026-11-25 is bundled in `data/`). Each planet's moons are folded into
  it, so "Earth" is really Earth + Moon.
- **Solar system (live)**: the same, but press 2 to download today's positions (needs internet; falls back
  to the snapshot if the download fails).
- **Figure-8**: three equal stars chasing each other around a figure-8, a famous periodic solution of the
  three-body problem. (They're an orange, a blue-white and a white star: three stars this alike would
  really be the same colour, but this way you can tell them apart.) Switch to Explicit Euler (I) and watch it gain energy and swell out of shape (about
  50% wider after five laps), while leapfrog keeps it on track.
- **Black hole**: Sagittarius A*, the 4.3-million-Sun black hole at the centre of our galaxy, ringed by a
  glowing accretion disk whose far side its gravity bends up over its shadow, with neighbours on
  relativistic orbits round it. A pulsar just outside the disk swings its orbit round by about 23° a lap,
  tracing a rosette; a 10-Sun black hole, with a little bluish-purple disk of its own, does a "zoom-whirl",
  whipping almost twice round the hole on each pass; an S-star loops further out; a white dwarf
  falls in whole after about 9 seconds, fading and reddening as it nears the horizon; and after about 23
  seconds a Sun-like star is torn apart by tides into a spaghetti-like stream: about a quarter of it falls
  straight in (with a flare), about half stays bound to the hole, the rest is flung away.

## The supernova

![Supernova debris sweeping past the planets in slow motion](docs/screenshot.png)

- **Why white dwarfs**: Sun-like stars that collide just merge into a bigger star. Supernovae from
  collisions come from *white dwarfs*, the leftover cores of Sun-like stars: Earth-sized but as heavy as
  the Sun. A white dwarf can't be heavier than about 1.44 Suns (the Chandrasekhar limit), so when these
  two (1.0 + 0.8 = 1.8 Suns) merge, the merged star blows itself apart completely and leaves nothing behind.
- **Why they spiral in**: two orbiting stars give off gravitational waves, which drain the orbit's energy
  so its size shrinks as r = r₀ (1 − t/T)^¼: slowly at first, then faster and faster (the "chirp" that
  LIGO detects). From 0.6 AU a real pair would take about 3×10¹⁶ years, so the effect is sped up about
  10¹⁶ times to take three years. It's modelled as a drag on the pair's relative motion with strength
  (r₀/r)⁴ / 8T, which drains energy and angular momentum in the same proportions as gravitational waves.
  The stars merge when their drawn spheres touch; by then a real pair would plunge together within hours.
- **The debris** (`physics.Ejecta`): the merged star's whole mass becomes 30,000 fragments flying outward.
  A few seconds after the explosion the gas is moving far faster than its own pressure or gravity can
  change, so each fragment coasts in a straight line. Their speeds follow the exponential density profile
  used for Type Ia supernovae (density ∝ e^(−v/vₑ), vₑ = √(E/6M)), with a kinetic energy of 1.5×10⁴⁴ J:
  about 8,000 km/s on average and 17,000 km/s at the leading edge.
- **Filaments** (`physics.filament_directions`): most fragments are strung out along filaments, as in real
  supernova remnants: a cage of thin strands round the outer layers (the walls between about 120 random
  cells across the sky, with the faster fragments where the cage bulges out, so its outline is lumpy) and
  fingers reaching out from it. Each filament is a run of nearly equal speeds, so it stays a thin strand
  as the cloud expands instead of smearing out. Only the directions are chosen this way: the speeds, and so
  the pull on the planets, are exactly those of a plain cloud.
- **What the planets feel**: by Newton's shell theorem a planet only feels the debris still inside its
  orbit, so each one keeps orbiting until the blast passes it and only then carries on in a straight line.
  The blast takes about half a day to cross the system, which is why the playback switches to slow motion
  (press Up or Down to take over the speed yourself).
- **How it looks**: like the Hubble image of the Crab Nebula, with colours measured from it. Each fragment
  is a single pixel of light, and the filaments glow softly round them like gas: white, cyan and teal in
  the middle of the cloud, then yellow-green, orange and rust red towards its edge, round a pale cyan-blue
  glow and puffs of cyan gas drifting out with the debris (only drawn; not part of the physics). The cloud
  is squashed a little along one axis, so it's oval. While the debris is hot (about 15,000 K at first,
  cooling to 4,000 K over the following months) it glows whiter, and the slow centre stays hottest longest.
  The glow follows a Type Ia light curve: an early flash, a main peak about 18 days later (powered by
  radioactive nickel and cobalt), then a slow fade. Only the look is borrowed: the Crab is a different kind
  of remnant, nearly a thousand years old, and its blue glow comes from the pulsar at its heart, which a
  Type Ia doesn't leave behind. The star-temperature colour scale used for the black hole's torn-apart star,
  and the idea of background stars, are from [peteraraujo/supernova](https://github.com/peteraraujo/supernova)
  (Apache-2.0), a 2D smoothed-particle-hydrodynamics (SPH) simulation of a star collapsing and exploding.
  Its SPH gas physics isn't used here because gas pressure only matters in the explosion's first seconds.

## The black hole

![Sagittarius A* with its accretion disk bent up over its shadow and the Milky Way bent round it, and the small bluish-purple disk of the stellar black hole beside it](docs/black_hole.png)

- **Relativistic orbits** (`physics.BlackHole`): Newton's pull multiplied by 1 + 3h²/(c²r²), where h is the
  orbiting body's angular momentum per unit mass. That gives exactly the orbit equation general relativity
  predicts for a body round a non-spinning black hole, u″ + u = GM/h² + 3GMu²/c² (with u = 1/r), so the
  orbit *shapes* are right: closest points precess by 3πr_s/(a(1−e²)) per orbit far out and much more close
  in, nothing orbits stably inside 3 r_s (the innermost stable circular orbit), and anything coming in with
  less angular momentum than 2r_s·c falls in. Timing very close to the hole is only approximate (this
  shortcut even lets speeds right at the horizon exceed light's), and the hole doesn't spin.
- **Swallowing**: anything that crosses the event horizon (r_s = 2GM/c², 12.7 million km for
  Sagittarius A*) is absorbed, even with collisions switched off. Bodies dim and redden as they get close,
  because light climbing out of the hole's gravity loses energy (by √(1 − r_s/r)).
- **Tides**: a star is torn apart inside R*(M_hole/M*)^⅓, 8.9 r_s for a Sun-like star round Sagittarius A*,
  which is outside the horizon (for holes above about 100 million Suns it's inside, and stars are swallowed
  whole, as the white dwarf is here). Its 400 fragments keep the star's velocity at that moment; the hole
  pulls harder on the near side, which spreads their orbital energies so that about half end up bound.
- **Timestep**: near the hole each step is 0.5% of the orbital timescale √(r³/GM) at whatever is closest, from
  2 minutes down to under a second, so whirls and plunges stay accurate.
- **The accretion disk**: a glowing disk of gas circles the hole from the innermost stable orbit (3 r_s) out
  to 14 r_s, and the light from it is bent the way general relativity says. Light round a non-spinning hole
  follows u″ + u = (3/2) r_s u² (u = 1/r): that path is worked out once for many impact parameters, and
  each pixel near the hole looks up where its ray crosses the disk's plane. The first crossing is the disk
  itself, the second shows its far side bent up over the top of the shadow (and its underside below it),
  and the third makes a thin ring hugging the shadow. Rays that miss the disk and fall in are the shadow,
  whose edge, the photon ring at 2.6 r_s, glows. The gas orbits at up to half the speed of light, so the
  side coming towards you is brighter and bluer (Doppler beaming), and all of it is reddened by the climb
  out of the hole's gravity. Its temperature follows a thin disk's, hottest just outside the inner edge.
  The disk is only drawn (the real Sagittarius A* has only a faint, hot trickle of gas round it), it turns
  100 times slower than its gas really would so the streaks can be seen, and the beaming is toned down.
  The scene starts with the camera low, to see the disk bent over the shadow. Following the rays is the
  slow part, so it's only redone when the camera moves: at half the resolution while it's moving, then
  sharp again once it stops.
- **The small black hole's disk**: the 10-Sun hole gets a little disk of its own, out to 9 of its horizon
  radii, traced the same way (as if seen from 60 horizon radii away, then shrunk) and tilted the other way.
  It's bluish purple because the disk round a small hole is much hotter than one round a giant hole (its
  temperature goes as the hole's mass to the power −¼), so it really is bluer. Like the big one, it's only
  drawn, and far bigger than it would be: the hole's real horizon is 30 km across.
- **How the rest looks**: the stars far away and the Milky Way are gravitationally lensed with the
  point-lens equation. Each star appears twice: pushed out from the hole, and on the far side inside the
  Einstein ring, brightened (μ ± 1)/2 times, so only stars near the line of sight brighten much, and the
  second image only shows near the ring. The Milky Way's glow is bent the same way, worked out backwards
  for each pixel, so its band wraps round the hole. No light comes through the shadow. (That weak-field
  formula is only roughly right this close to a hole; bodies and debris aren't lensed.)

## The planets

![Earth, Mars, Jupiter and Saturn up close](docs/planets.png)

Every planet is drawn pixel by pixel from a map of its surface (`gravity_sandbox/planets.py`), made the
first time it's needed from fractal noise sampled on a sphere, so there are no seams or pinched poles, and
the same every run:

- **Earth**: 70% ocean, with continents, deserts in the subtropics, ice caps and drifting clouds. The
  oceans catch the Sun as a glint, and a thin blue atmosphere glows round the lit edge.
- **Mercury, Venus and Mars**: cratered grey rock; nothing but pale yellow cloud tops; and cratered rusty
  rock with polar caps and a faint pink sky at its edge.
- **Jupiter and Saturn**: bands at their real latitudes, made wavy by the winds and darkening towards their
  edges. Jupiter has its Great Red Spot. Saturn has its rings (the faint C ring, the bright B ring, the
  Cassini Division and the A ring with the Encke Gap), with the planet's shadow falling across the rings and
  theirs across the planet.
- **Uranus and Neptune**: pale cyan and deep blue, Neptune with a dark spot and bright streaks of cloud.
- **The supernova's planets** are made up: an ocean world (Aqua), a desert world with dunes (Amber), a violet
  gas giant (Violet), a pink cloud world (Rose) and an ice world cracked like Europa (Ice).

Each turns about its real axial tilt (Uranus lies on its side, and Venus turns backwards), 300 times
slower than it really does so you can watch it turn, and is lit by every star in the scene. Follow a
planet (F) and scroll in to see the detail. The looks are only drawn: the physics still treats each
planet as a point.

## The stars

![The Sun up close with sunspots, an orange star, a blue-white star with the other two behind it, and the middle of the Milky Way](docs/stars.png)

Stars and the sky behind them are drawn in `gravity_sandbox/stars.py`:

- **Colours**: each star is the colour of a blackbody at its surface temperature, worked out from
  Planck's law and the eye's response to colour (the CIE colour-matching functions). The Sun (5,772 K)
  comes out a faintly warm white, not yellow: that's its real colour. The figure-8's stars are 4,100 K,
  11,000 K and 6,200 K, the white dwarfs 9,000 and 20,000 K, and the pulsar, at a million degrees, is as
  blue as anything hot can look.
- **Up close**: a star is brightest in the middle and darker and redder towards its edge (limb
  darkening), where you see higher, cooler gas. Stars cooler than about 7,000 K are mottled by
  granulation, the tops of convection cells, and Sun-like ones have groups of sunspots in two belts either
  side of the equator, each a dark umbra in a paler penumbra, with bright faculae round it. The spots
  fade in as you get closer, so from far away they don't look like specks. Hot stars are smooth and
  darken less. The Sun leans 7.25° and turns every 25.4 days (300 times slower here, like the planets).
- **Glow**: light scattered round a star makes a bright rim and a soft halo in its colour, and small
  ones get diffraction spikes, like the stars in a telescope's photos. A star's middle is white-hot, the
  way a camera shows it, and is drawn a little less bright when the star fills the view, as a camera
  adjusts, so close up you can see the Sun's surface.
- **The sky**: 8,000 stars, about three times more for each magnitude fainter, as in the real sky down to
  about magnitude 7, coloured by their temperatures; the brightest have a glow and spikes. Behind them is
  the Milky Way: a band of glowing star clouds split by dark lanes of dust, brightest and warmest towards
  the galactic centre, with 20,000 more faint stars where it glows. Round the black hole, its light and
  the stars' is bent (see [The black hole](#the-black-hole)). The supernova scene turns its sky so that
  the Milky Way is out of view and the nebula has a dark sky behind it. The sky is drawn once and kept
  until the camera turns, and drawn coarser while it's turning.

These looks are only drawn: the physics treats every star as a point.

## Collisions

Bodies that touch merge into one: a planet that hits a star is swallowed, and two planets that hit each
other become one bigger planet. (The white dwarfs' merger goes through the same code.)

- **When**: every step checks each pair's whole path during that step, not just where the bodies end up,
  so a body moving at hundreds of km/s can't skip through another between two steps.
- **What happens**: a perfectly inelastic merger. The heavier body survives; mass and momentum are
  conserved, and the survivor's volume grows by the other's volume. Kinetic energy turns into heat, so
  the energy-drift readout restarts after each crash.
- **Sizes (K)**:
  - *Real size* (the default) uses actual radii, so crashes only happen on near-direct hits.
  - *Drawn size* uses the exaggerated sizes you see on screen, so crashes are much more frequent.
    [ and ] change these sizes too.
  - *Off* lets bodies pass through each other.

## How it works

- **Units**: the physics runs in SI units (m, kg, s); the viewer converts to AU for drawing. Bodies are
  drawn far bigger than their real size, or they'd be invisible.
- **Forces** (`gravity_sandbox/physics.py`): every pairwise pull in one vectorised numpy expression, with
  optional softening so close passes don't produce near-infinite forces, plus any extra fields such as
  supernova debris.
- **Integrator**: leapfrog (kick-drift-kick): half a velocity kick, a full position drift, recompute forces,
  the other half kick. It's second order and *symplectic*, so the energy error stays bounded instead of
  building up and orbits stay closed.
- **Speed control**: each frame covers `days_per_second / 60` days, split into steps no longer than the
  preset's `dt_max`, so speeding up takes more steps rather than less accurate ones.
- **Rendering** (`gravity_sandbox/app.py`): no 3D engine. An orbit camera projects points with a
  perspective divide, bodies are drawn far-to-near, and planets are drawn pixel by pixel from their surface
  maps (see [The planets](#the-planets)), lit from their stars' directions, so you see their day and night
  sides. Stars are balls of light in their blackbody colours, in front of a sky of stars and the Milky
  Way (see [The stars](#the-stars)).

## Project layout

```
main.py                         entry point
gravity_sandbox/
    physics.py                  N-body state, forces, integrators, collisions, inspiral, supernova debris,
                                black-hole orbits and tidal disruption
    presets.py                  ready-made scenes (add your own here)
    horizons.py                 downloads real state vectors from JPL Horizons
    units.py                    constants and orbit helpers
    planets.py                  planet surfaces: procedural maps, lighting and Saturn's rings
    stars.py                    stars and the sky: blackbody colours, limb darkening, sunspots, glows,
                                the Milky Way
    app.py                      pygame-ce 3D viewer
data/solar_system_snapshot.json
tests/                          pytest suite
```

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

The tests check Newton's third law, that a circular orbit closes, that leapfrog conserves energy far better
than Euler, that the figure-8 returns to its start after one lap, that Mercury, Venus and Earth come out
with their real orbital periods (within 0.1%) from the JPL snapshot, that collisions conserve mass and
momentum and can't be skipped by a fast body, that the inspiral follows the gravitational-wave chirp, that
the supernova debris carries the right energy and pulls exactly like the star until it has passed (strung
out into filaments or not), that the finale explodes on schedule with every planet on a steady orbit until
then (and coasting in a straight line afterwards), that black-hole orbits precess at Einstein's rate far
out, that nothing orbits stably inside 3 r_s, that capture needs less than 2r_s·c of angular momentum, that
energy (with the relativistic term) is conserved, that tidal debris is about half bound, that lensing puts
images where the lens equation says, that light falls in below 3√3/2 r_s and is bent by twice Newton's angle
far out, that the planets' maps come out the same every run (Earth about 70% ocean with ice caps, Jupiter's
red spot, Saturn's rings and Cassini Division), that a planet is lit on the side facing its star and turns
about its tilted axis, that blackbody colours run from orange through white to blue and every star has the
colour of its temperature, that a star is darker and redder towards its edge and only shows its spots up
close, that the Milky Way is a bright band with its faint stars crowded into it, that its light is bent
round the black hole where the lens equation says, that leaving out stars that can't be seen changes
nothing on screen, and that the viewer runs off-screen, including the slow-motion blast, the black-hole
scene, the disk's far side bent up over the shadow, the stellar black hole's bluish-purple disk, the sky
being redrawn only when the camera turns, and the Sun's glow and darker, redder edge.

## Refresh the solar-system snapshot

```powershell
python -m gravity_sandbox.horizons
python -m gravity_sandbox.horizons 2030-01-01
```

The first command uses today's date; the second, any date you give it.

## Ideas for next steps

- A spinning (Kerr) black hole, whose innermost stable orbit and frame dragging depend on the spin.
- A Kozai–Lidov preset: a planet plus a distant companion star on an orbit tilted by more than 39°.
- Sun–Earth–Moon (needs a much smaller timestep than the solar-system preset).
- An adaptive timestep for close encounters (fixed steps lose accuracy during very close passes).
- An asteroid belt of massless test particles.
- Colliding stellar winds: draw the shock surface where two stars' winds meet, which sits where their wind
  momenta balance, at d / (1 + √η) from the first star with η = Ṁ₂v₂ / Ṁ₁v₁ (the model behind
  [LIFELINE](https://github.com/emossoux/LIFELINE), which computes the X-ray spectra of such systems).

## License

MIT; see [LICENSE](LICENSE). You're free to use, change and share the code, in your own projects too, as
long as you keep the copyright notice.
