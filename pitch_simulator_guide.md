# Pitch Simulator — How It Works

This document explains the architecture and logic behind `pitch-simulator.html`.
Update it whenever the simulator changes.

---

## Overview

The pitch simulator is a self-contained single-page HTML app (~1,200 lines). It has no build step
and no framework — just Three.js loaded from a CDN and all physics and UI logic written inline.
It opens in a new browser tab when you click the Simulator button on a pitcher's scouting report,
pre-loaded with that pitcher's real TrackMan averages.

---

## 1. Physics Engine

The core of the simulator is a numerical integrator that computes where a baseball actually goes
using real aerodynamics — not a lookup table or rough approximation.

Every 0.001 seconds of simulated flight, three forces are applied to the ball:

**Magnus force (spin-driven movement)**
Calculated from spin rate (rpm), spin axis (TrackMan clock degrees), and spin efficiency (%).
Spin axis 180° means pure backspin, which pushes the ball straight up — that is Induced Vertical
Break. Spin axis 90° would push the ball purely to the arm side. The axis angle is decomposed into
horizontal and vertical components to get the correct combination of lateral and vertical movement.
Spin efficiency scales the Magnus force down — 100% means all spin is active spin contributing to
movement; lower values (like a slider) mean more of the spin is "gyro" spin that doesn't contribute.

**Drag**
Air resistance opposing the ball's motion, proportional to velocity squared. Uses real physical
constants: air density 0.00237 slug/ft³, drag coefficient 0.35.

**Gravity**
32.174 ft/s² downward.

The simulation also runs a second "no-spin reference" path in parallel — same initial velocity,
drag and gravity only, no Magnus force. The difference in position at home plate between the actual
path and this reference path is the induced break (HB and IVB) reported in inches.

**Manual Break Mode**
When you switch to manual mode, you enter target HB and IVB values directly. The simulator
back-calculates the constant lateral/vertical acceleration needed to produce exactly that much
break over the flight time, using the formula `a = 2 * distance / time²`. It runs one correction
pass to nail the target precisely. This mode is used automatically when loading a pitch from a
CSV or from the API, because the measured TrackMan break values are already known.

---

## 2. Three.js 3D Scene

The 3D environment is built using Three.js r128. The coordinate system maps TrackMan conventions
(x = horizontal, y = distance toward home plate, z = vertical) to Three.js's Y-up system.

**Environment objects built from scratch:**
- Green grass ground plane
- Dirt circles for the mound and home plate area
- Home plate pentagon (17 inches wide, correct geometry)
- Strike zone rectangle with inner third lines (knees ~1.6 ft, letters ~3.4 ft)
- Pitching rubber box at 60.5 ft
- Batter silhouette (cylinder body + sphere head) that mirrors sides for RHB vs LHB views

**Baseball geometry:**
The ball uses a parametric seam formula — `θ = π/2 + atan(sin(2φ) / √2)` — which traces the
actual figure-8 seam pattern. The seams are rendered as thin tubes on the sphere surface. Ball A
has blue seams, Ball B has amber seams.

**Trajectory rendering:**
The array of positions computed by the physics engine is converted into a smooth Three.js
`CatmullRomCurve3` and then rendered as a semi-transparent tube so you can see the full path.
Trails can be toggled on or off from the control panel.

---

## 3. Camera System

There are five preset camera positions: Catcher, Pitcher, Side, RHB, and LHB. Each has hardcoded
coordinates tuned to give a clear view of the relevant angle.

Free mode lets you orbit with drag and zoom with scroll. The orbit math uses spherical coordinates
(theta, phi, radius) around a fixed target point near the strike zone. This was implemented from
scratch — no OrbitControls plugin.

Switching to RHB or LHB view also shows the batter silhouette positioned in the correct box.

---

## 4. Control Panel

Every parameter slider (velocity, release height, release side, extension, spin rate, spin axis,
spin efficiency, H-break target, V-break target, horizontal aim, vertical aim) is defined in a
single `PARAMS` object with label, min, max, step, and default value. The `buildControls()`
function auto-generates all the HTML from that definition at startup.

**Pitch presets:**
Pre-tuned values for 4-Seam Fastball, Sinker/2-Seam, Slider, Curveball, Changeup, Cutter, and
Sweeper. These are RHP baseline values — selecting a preset loads those numbers into whichever
pitch is currently being edited.

**Overlay (A / B) mode:**
Single pitch mode shows one ball. Overlay mode runs two pitches simultaneously — Ball A in blue,
Ball B in amber. The readout switches from showing spin/break stats to showing a comparison:
release point gap in inches, break difference, tunnel point (the distance from the plate at which
the two paths diverge more than 1.5 inches), and separation at the hitter's commit distance
(~23.7 feet from the plate).

---

## 5. CSV Import

You can load a raw TrackMan CSV file directly in the browser — no upload to the server. The
parser handles quoted fields (so "Smith, John" names don't split incorrectly).

A column mapping table translates ~30 TrackMan column name variants (case-insensitive, all
punctuation stripped) to internal parameters. For example, `RelSpeed`, `PitchSpeed`, and
`velocity` all map to velocity. `InducedVertBreak`, `IVB`, and `VertBreakInduced` all map to
the IVB parameter.

Once a CSV is loaded, dropdowns appear for pitcher, pitch type, and individual pitch. You can
load any single pitch or the average across a pitch type into Pitch A or Pitch B. If the CSV
contains IVB and HB columns, the simulator automatically switches to manual break mode so the
rendered movement matches the measured values exactly.

---

## 6. Flask / TrackMan Integration

When you click the Simulator button on a scouting report in the web app, it opens:
`/simulator?team=MAC_BAC&pitcher=Last, First`

The URL parameters trigger a "Pitcher Pre-Load" panel at the top of the control sidebar. The
page calls `/api/pitcher_pitches` on the server, which computes per-pitch-type averages from
all TrackMan CSVs for that pitcher: RelSpeed, RelHeight, RelSide, Extension, SpinRate, SpinAxis,
SpinEfficiency, InducedVertBreak, HorzBreak, PlateLocSide, PlateLocHeight.

Those averages are fed through the same `applyRowToPitch()` function used by the CSV importer.
You pick a pitch type from the dropdown and click Load — it loads that pitch type's average into
Pitch A or Pitch B. Loading into Pitch B automatically activates overlay mode so you can compare
two pitch types side by side.

---

## 7. Throw Animation

Clicking "Throw Pitch" animates the ball(s) along the computed path at 0.55× real speed so the
movement is easier to see. In overlay mode both balls fly simultaneously, making the tunnel and
separation visible in real time.

---

## Parameter Reference

| Parameter | TrackMan Column | Unit | Notes |
|---|---|---|---|
| Velocity | RelSpeed | mph | Speed at release |
| Release Height | RelHeight | ft | Vertical release point |
| Release Side | RelSide | ft | Horizontal release point (negative = arm side for RHP) |
| Extension | Extension | ft | Distance in front of rubber at release |
| Spin Rate | SpinRate | rpm | Total spin |
| Spin Axis | SpinAxis | degrees (clock) | 180 = pure backspin, 90 = pure arm-side |
| Spin Efficiency | SpinEfficiency | % | Fraction of spin contributing to Magnus force |
| H-Break Target | HorzBreak | inches | Used in manual mode only |
| V-Break Target | InducedVertBreak | inches | Used in manual mode only |
| Aim X | PlateLocSide | ft | Horizontal plate location (positive = catcher's right) |
| Aim Z | PlateLocHeight | ft | Vertical plate location |

---

*Last updated: June 2026*