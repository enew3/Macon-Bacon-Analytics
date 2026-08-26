"""
Baseball Pitching Report Generator
Processes Trackman CSVs and generates per-pitcher PDF reports.
Run this after syncing new CSVs from FTP.
"""

import os
import sys
import json
import glob
import math
import warnings
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, PageBreak, Image as RLImage, HRFlowable)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
import io

warnings.filterwarnings('ignore')

# ── Configuration ──────────────────────────────────────────────────────────────
CSV_DIR      = r"csvs"           # folder where game CSVs live
REPORTS_DIR  = r"reports"        # where PDFs are written
SEASON_FILE  = r"season_data.csv"
PROCESSED_LOG = r"processed_games.json"

# Stuff+ baseline averages (approximate CPL/college-wood-bat norms)
# Format: pitch_type -> {velo, ivb, hb, vaa}
BASELINES = {
    "Four-Seam": {"velo": 90.5, "ivb":  14.5, "hb":  -8.0, "vaa": -5.0},
    "Sinker":    {"velo": 89.5, "ivb":   8.0, "hb": -13.0, "vaa": -6.0},
    "Cutter":    {"velo": 87.0, "ivb":   6.0, "hb":   3.0, "vaa": -5.5},
    "Slider":    {"velo": 82.0, "ivb":  -2.0, "hb":   8.0, "vaa": -5.0},
    "Slurve":    {"velo": 79.0, "ivb":  -6.0, "hb":   7.0, "vaa": -5.5},
    "Curveball": {"velo": 75.0, "ivb": -10.0, "hb":   6.0, "vaa": -6.5},
    "Changeup":  {"velo": 83.0, "ivb":   9.0, "hb": -11.0, "vaa": -5.5},
    "Splitter":  {"velo": 84.0, "ivb":   4.0, "hb":  -8.0, "vaa": -5.5},
}
DEFAULT_BASELINE = {"velo": 87.0, "ivb": 8.0, "hb": -5.0, "vaa": -5.0}

# ── Roster heights (Macon Bacon players; others fall back to DEFAULT_HEIGHT_IN) ──
DEFAULT_HEIGHT_IN = 73  # 6'1" — fallback for players not in roster
_ROSTER_PATH = os.path.join(os.path.dirname(__file__), "roster.csv")
_ROSTER: dict[str, float] = {}
if os.path.exists(_ROSTER_PATH):
    try:
        _r = pd.read_csv(_ROSTER_PATH)
        for _, row in _r.iterrows():
            name = str(row.get("name", "")).strip()
            ht   = row.get("height_in")
            if name and pd.notna(ht) and float(ht) > 0:
                _ROSTER[name] = float(ht)
    except Exception:
        pass

def _pitcher_height(name: str) -> float:
    return _ROSTER.get(str(name).strip(), DEFAULT_HEIGHT_IN)

# ── Player jersey numbers (opponents + any player) ─────────────────────────────
_NUMBERS_PATH = os.path.join(os.path.dirname(__file__), "numbers.csv")
_NUMBERS: dict[str, str] = {}
if os.path.exists(_NUMBERS_PATH):
    try:
        _nr = pd.read_csv(_NUMBERS_PATH, sep="|", dtype={"number": str})
        for _, row in _nr.iterrows():
            name = str(row.get("name", "")).strip()
            num  = row.get("number")
            if name and pd.notna(num):
                _NUMBERS[name] = str(num).strip()
    except Exception:
        pass

def _player_number(name: str, numbers_dict: dict | None = None) -> str:
    d = numbers_dict if numbers_dict is not None else _NUMBERS
    return d.get(str(name).strip(), "")

def _load_numbers() -> dict:
    """Reload numbers.csv fresh — called at report-generation time so edits are picked up."""
    result: dict[str, str] = {}
    if not os.path.exists(_NUMBERS_PATH):
        return result
    try:
        nr = pd.read_csv(_NUMBERS_PATH, sep="|", dtype={"number": str})
        for _, row in nr.iterrows():
            name = str(row.get("name", "")).strip()
            num  = row.get("number")
            if name and pd.notna(num):
                result[name] = str(num).strip()
    except Exception:
        pass
    return result

def _arm_angle(rel_height_ft: float, rel_side_ft: float, height_in: float) -> float:
    """Return arm angle in Savant convention (90=overhand, 0=sidearm, <0=submarine)."""
    rel_h_in     = rel_height_ft * 12
    rel_s_in     = abs(rel_side_ft) * 12
    shoulder_pos = height_in * 0.70
    adj          = rel_h_in - shoulder_pos   # vertical above shoulder
    opp          = rel_s_in                  # horizontal from body
    raw          = math.degrees(math.atan2(opp, adj))
    return round(90 - raw, 1)

# Pitch type colour palette
PITCH_COLORS = {
    "Four-Seam": "#E63946",
    "Sinker":    "#F4A261",
    "Cutter":    "#E9C46A",
    "Slider":    "#2A9D8F",
    "Slurve":    "#3D7EAA",
    "Curveball": "#264653",
    "Changeup":  "#8338EC",
    "Splitter":  "#FB8500",
    "Undefined": "#AAAAAA",
    "Other":     "#CCCCCC",
}

HIT_TYPE_COLORS = {
    "GroundBall": "#E63946",
    "LineDrive":  "#2A9D8F",
    "FlyBall":    "#264653",
    "Popup":      "#F4A261",
    "Bunt":       "#AAAAAA",
    "Undefined":  "#CCCCCC",
}

PITCH_RESULT_COLORS_H = {
    "Ball":                "#4A90D9",
    "BallCalledStrike":    "#F4A261",
    "StrikeCalled":        "#E9C46A",
    "StrikeSwinging":      "#E63946",
    "FoulBallNotFieldable":"#FB8500",
    "FoulBallFieldable":   "#FB8500",
    "InPlay":              "#2A9D8F",
    "HitByPitch":          "#8338EC",
}


# ── Stuff+ Model ───────────────────────────────────────────────────────────────

def compute_stuff_plus(row, pitch_type):
    """Simple linear Stuff+ model. 100 = average, >100 = better than average."""
    bl = BASELINES.get(pitch_type, DEFAULT_BASELINE)
    velo = row.get("velo") or bl["velo"]
    ivb  = row.get("ivb")  if row.get("ivb")  is not None else bl["ivb"]
    hb   = row.get("hb")   if row.get("hb")   is not None else bl["hb"]
    vaa  = row.get("vaa")  if row.get("vaa")  is not None else bl["vaa"]
    velo_z = (velo - bl["velo"]) / 2.5
    ivb_z  = (abs(ivb)  - abs(bl["ivb"]))  / 2.5
    hb_z   = (abs(hb)   - abs(bl["hb"]))   / 2.0
    vaa_z  = (abs(vaa)  - abs(bl["vaa"]))  / 1.5

    # Weighted sum → scale to 100 baseline
    raw = (0.40 * velo_z + 0.30 * ivb_z + 0.20 * hb_z + 0.10 * vaa_z)
    return round(100 + raw * 12, 1)


def _bip_xlw(ev, la):
    """Expected linear weight (runs above average) for a ball in play."""
    if pd.isna(ev) or pd.isna(la):
        return 0.0   # unknown → treat as league-average BIP
    ev, la = float(ev), float(la)
    if ev >= 98 and 26 <= la <= 32:  return  0.85  # barrel
    if ev >= 95 and 15 <= la <= 50:  return  0.32  # hard hit, good launch window
    if la > 50:                       return -0.25  # pop-up
    if ev >= 90 and  5 <= la <= 45:  return  0.05  # solid contact
    if ev < 75:                       return -0.15  # weak contact
    return -0.03                                    # below-average / hard grounder


def xera_components(grp):
    """
    Returns (xlw_total, ip, runs_scored).
    xlw_total sums expected linear weights for every PA:
      K / BB / HBP use fixed lw constants; BIP use EV+LA buckets.
    """
    ip   = float(pd.to_numeric(grp["OutsOnPlay"], errors="coerce").fillna(0).sum()) / 3 if "OutsOnPlay" in grp.columns else 0.0
    runs = float(pd.to_numeric(grp["RunsScored"],  errors="coerce").fillna(0).sum()) if "RunsScored"  in grp.columns else 0.0

    k   = int((grp["KorBB"] == "Strikeout").sum()) if "KorBB"    in grp.columns else 0
    bb  = int((grp["KorBB"] == "Walk").sum())      if "KorBB"    in grp.columns else 0
    hbp = int((grp["PitchCall"] == "HitByPitch").sum()) if "PitchCall" in grp.columns else 0

    xlw = k * (-0.28) + bb * 0.30 + hbp * 0.33

    if "PitchCall" in grp.columns:
        bip = grp[grp["PitchCall"] == "InPlay"]
        if not bip.empty:
            ev_s = pd.to_numeric(bip["ExitSpeed"], errors="coerce") if "ExitSpeed" in bip.columns else pd.Series([float("nan")] * len(bip))
            la_s = pd.to_numeric(bip["Angle"],     errors="coerce") if "Angle"     in bip.columns else pd.Series([float("nan")] * len(bip))
            for ev_v, la_v in zip(ev_s, la_s):
                xlw += _bip_xlw(ev_v, la_v)

    return xlw, ip, runs


def compute_xera(xlw, ip, lg_era):
    """
    xERA = (expected LW above average per 9 IP) + league ERA.
    lg_era anchors the result to the actual run environment.
    """
    if ip < 1:
        return None
    return round(float(np.clip(xlw / ip * 9 + lg_era, 0.50, 12.0)), 2)


# ── Data helpers ───────────────────────────────────────────────────────────────

# Minimum expected velocity gap (mph) between a pitcher's fastest pitch and any
# off-speed pitch. A Changeup or Splitter closer than this to the pitcher's own
# fastest group is almost certainly mislabelled. Tune if needed.


def load_csv(path):
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    # Normalize name columns: "Smith , John" → "Smith, John"
    for col in ("Pitcher", "Batter"):
        if col in df.columns:
            df[col] = (df[col].astype(str)
                       .str.strip()
                       .str.replace(r"\s*,\s*", ", ", regex=True)
                       .replace("nan", pd.NA))
    if "AutoPitchType" in df.columns:
        df["PitchType"] = df["AutoPitchType"].fillna("Undefined")
    elif "TaggedPitchType" in df.columns:
        df["PitchType"] = df["TaggedPitchType"].fillna("Undefined")
    else:
        df["PitchType"] = "Undefined"
    return df


def pitcher_summary(df_p):
    """Return per-pitch-type summary dict for a pitcher's dataframe."""
    results = {}
    total_pitches = len(df_p)
    zone_x_lo, zone_x_hi = -0.7083, 0.7083
    zone_z_lo, zone_z_hi =  1.5,    3.5

    # Resolve pitcher height once for arm angle calculation
    pitcher_name = df_p["Pitcher"].dropna().mode().iloc[0] if "Pitcher" in df_p.columns and len(df_p) else ""
    height_in = _pitcher_height(pitcher_name)

    for pt, grp in df_p.groupby("PitchType"):
        if pt == "Undefined" or len(grp) < 1:
            continue

        def _avg(col, decimals=2):
            return round(grp[col].dropna().mean(), decimals) if col in grp.columns and grp[col].dropna().shape[0] > 0 else None

        def _avg_tilt():
            if "Tilt" not in grp.columns:
                return None
            vals = grp["Tilt"].dropna()
            if vals.empty:
                return None
            # Circular mean: convert clock position to angle, average sin/cos, convert back
            # Clock is 720 minutes (12 hrs) = 2π radians
            sins, coss = [], []
            for v in vals:
                try:
                    parts = str(v).split(":")
                    mins = int(parts[0]) * 60 + int(parts[1])
                    theta = (mins / 720) * 2 * math.pi
                    sins.append(math.sin(theta))
                    coss.append(math.cos(theta))
                except Exception:
                    pass
            if not sins:
                return None
            mean_angle = math.atan2(sum(sins) / len(sins), sum(coss) / len(coss))
            if mean_angle < 0:
                mean_angle += 2 * math.pi
            avg_min = round((mean_angle / (2 * math.pi)) * 720) % 720
            h, m = divmod(avg_min, 60)
            return f"{h}:{m:02d}"

        row = {
            "count":     len(grp),
            "usage":     round(len(grp) / total_pitches * 100, 1),
            "velo":      _avg("RelSpeed", 1),
            "max_velo":  round(grp["RelSpeed"].dropna().max(), 1) if "RelSpeed" in grp.columns else None,
            "ivb":       _avg("InducedVertBreak", 1),
            "hb":        _avg("HorzBreak", 1),
            "spin":      _avg("SpinRate", 0),
            "spin_axis": _avg("SpinAxis", 1),
            "ext":       _avg("Extension", 2),
            "vaa":       _avg("VertApprAngle", 1),
            "rel_h":     _avg("RelHeight", 2),
            "rel_s":     _avg("RelSide", 2),
            "loc_side":  _avg("PlateLocSide", 3),
            "loc_height":_avg("PlateLocHeight", 3),
            # optional extra cols
            "haa":       _avg("HorzApprAngle", 1),
            "eff_velo":  _avg("EffectiveVelo", 1),
            "zone_spd":  _avg("ZoneSpeed", 1),
            "tilt":      _avg_tilt(),
            "vert_break":_avg("VertBreak", 1),
            "speed_drop":_avg("SpeedDrop", 1),
        }

        # Spin efficiency via Nathan 2008 Magnus model (90 °F, 400 ft altitude)
        ivb  = row.get("ivb")
        hb   = row.get("hb")
        spin = row.get("spin")
        velo = row.get("velo")
        if all(v is not None for v in [ivb, hb, spin, velo]) and spin > 0 and velo > 0:
            _rho, _m, _r = 1.140, 0.14175, 0.036830
            _A = math.pi * _r ** 2
            v  = velo * 0.44704
            om = spin * 2 * math.pi / 60
            S  = om * _r / v
            CL = 1.0 / (2.32 + 0.4 / S)
            aM = CL * _rho * _A * v ** 2 / (2 * _m)
            T  = (60.5 - (row.get("ext") or 6.0)) * 0.3048 / v
            d_max_in = 0.5 * aM * T ** 2 / 0.0254
            actual_in = math.sqrt(ivb ** 2 + hb ** 2)
            row["spin_eff"] = round(min(110.0, actual_in / d_max_in * 100), 1) if d_max_in > 0 else None
        else:
            row["spin_eff"] = None

        # Arm angle (Savant convention: 90=overhand, 0=sidearm, <0=submarine)
        rel_h = row.get("rel_h")
        rel_s = row.get("rel_s")
        if rel_h is not None and rel_s is not None:
            row["arm_angle"] = _arm_angle(rel_h, rel_s, height_in)
        else:
            row["arm_angle"] = None

        # Ground ball % (in-play only)
        if "TaggedHitType" in grp.columns or "AutoHitType" in grp.columns:
            hit_col = "TaggedHitType" if "TaggedHitType" in grp.columns else "AutoHitType"
            in_play = grp[grp["PitchCall"] == "InPlay"] if "PitchCall" in grp.columns else grp
            if len(in_play):
                gb = (in_play[hit_col].str.lower().str.contains("ground", na=False)).sum()
                row["gb_pct"] = round(gb / len(in_play) * 100, 1)
            else:
                row["gb_pct"] = None
        else:
            row["gb_pct"] = None

        # Avg exit velocity against
        if "ExitSpeed" in grp.columns and "PitchCall" in grp.columns:
            ev_vals = pd.to_numeric(
                grp.loc[grp["PitchCall"] == "InPlay", "ExitSpeed"], errors="coerce"
            ).dropna()
            row["avg_ev"] = round(float(ev_vals.mean()), 1) if len(ev_vals) else None
        else:
            row["avg_ev"] = None

        # Chase % (swings on pitches outside zone)
        if "PlateLocSide" in grp.columns and "PlateLocHeight" in grp.columns and "PitchCall" in grp.columns:
            outside = grp[
                ~(grp["PlateLocSide"].between(zone_x_lo, zone_x_hi) &
                  grp["PlateLocHeight"].between(zone_z_lo, zone_z_hi))
            ]
            swings_outside = outside["PitchCall"].isin(
                ["StrikeSwinging", "FoulBallNotFieldable", "FoulBallFieldable", "InPlay"]
            ).sum()
            row["chase_pct"] = round(swings_outside / len(outside) * 100, 1) if len(outside) else None
        else:
            row["chase_pct"] = None

        row["stuff_plus"] = compute_stuff_plus(row, pt)
        results[pt] = row
    return results


# All available columns for the pitcher arsenal table.
# default=True → pre-checked (appears in the standard report).
# source="summary" → value from pitcher_summary(); "whiff" → from whiff_rate().
ALL_COL_DEFS = [
    # ── Core ──────────────────────────────────────────────────────────────────
    {"id": "count",       "label": "Count",     "group": "Core",     "default": True,  "source": "summary", "fmt": "{}"},
    {"id": "usage",       "label": "Usage%",    "group": "Core",     "default": True,  "source": "summary", "fmt": "{:.1f}%"},
    # ── Velocity ──────────────────────────────────────────────────────────────
    {"id": "velo",        "label": "Velo",      "group": "Velocity", "default": True,  "source": "summary", "fmt": "{:.1f}"},
    {"id": "max_velo",    "label": "Max Velo",  "group": "Velocity", "default": True,  "source": "summary", "fmt": "{:.1f}"},
    {"id": "eff_velo",    "label": "Eff Velo",  "group": "Velocity", "default": False, "source": "summary", "fmt": "{:.1f}"},
    {"id": "zone_spd",    "label": "Zone Spd",  "group": "Velocity", "default": False, "source": "summary", "fmt": "{:.1f}"},
    {"id": "speed_drop",  "label": "Spd Drop",  "group": "Velocity", "default": False, "source": "summary", "fmt": "{:.1f}"},
    # ── Movement ──────────────────────────────────────────────────────────────
    {"id": "ivb",         "label": "IVB",       "group": "Movement", "default": True,  "source": "summary", "fmt": "{:+.1f}"},
    {"id": "hb",          "label": "HB",        "group": "Movement", "default": True,  "source": "summary", "fmt": "{:+.1f}"},
    {"id": "vert_break",  "label": "Tot VB",    "group": "Movement", "default": False, "source": "summary", "fmt": "{:+.1f}"},
    {"id": "tilt",        "label": "Tilt",      "group": "Movement", "default": False, "source": "summary", "fmt": "{}"},
    # ── Spin ──────────────────────────────────────────────────────────────────
    {"id": "spin",        "label": "Spin",      "group": "Spin",     "default": True,  "source": "summary", "fmt": "{:.0f}"},
    {"id": "spin_axis",   "label": "Spin Axis", "group": "Spin",     "default": False, "source": "summary", "fmt": "{:.0f}°"},
    {"id": "spin_eff",    "label": "Spin Eff%", "group": "Spin",     "default": False, "source": "summary", "fmt": "{:.0f}%"},
    # ── Release ───────────────────────────────────────────────────────────────
    {"id": "ext",         "label": "Ext",       "group": "Release",  "default": True,  "source": "summary", "fmt": "{:.2f}"},
    {"id": "arm_angle",   "label": "Arm Angle", "group": "Release",  "default": False, "source": "summary", "fmt": "{:.1f}°"},
    {"id": "rel_h",       "label": "Rel Ht",    "group": "Release",  "default": False, "source": "summary", "fmt": "{:.2f}"},
    {"id": "rel_s",       "label": "Rel Side",  "group": "Release",  "default": False, "source": "summary", "fmt": "{:.2f}"},
    # ── Approach ──────────────────────────────────────────────────────────────
    {"id": "vaa",         "label": "VAA",       "group": "Approach", "default": True,  "source": "summary", "fmt": "{:.1f}"},
    {"id": "haa",         "label": "HAA",       "group": "Approach", "default": False, "source": "summary", "fmt": "{:.1f}°"},
    # ── Location ──────────────────────────────────────────────────────────────
    {"id": "loc_side",    "label": "Avg Loc X", "group": "Location", "default": False, "source": "summary", "fmt": "{:+.2f}"},
    {"id": "loc_height",  "label": "Avg Loc Z", "group": "Location", "default": False, "source": "summary", "fmt": "{:.2f}"},
    # ── Results ───────────────────────────────────────────────────────────────
    {"id": "whiff_pct",   "label": "Whiff%",    "group": "Results",  "default": True,  "source": "whiff",   "fmt": "{:.1f}%"},
    {"id": "csw_pct",     "label": "CSW%",      "group": "Results",  "default": True,  "source": "whiff",   "fmt": "{:.1f}%"},
    {"id": "in_zone_pct", "label": "Zone%",     "group": "Results",  "default": True,  "source": "whiff",   "fmt": "{:.1f}%"},
    {"id": "gb_pct",      "label": "GB%",       "group": "Results",  "default": False, "source": "summary", "fmt": "{:.1f}%"},
    {"id": "chase_pct",   "label": "Chase%",    "group": "Results",  "default": False, "source": "summary", "fmt": "{:.1f}%"},
    {"id": "avg_ev",      "label": "Avg EV",    "group": "Results",  "default": False, "source": "summary", "fmt": "{:.1f}"},
    {"id": "stuff_plus",  "label": "Stuff+",    "group": "Results",  "default": True,  "source": "summary", "fmt": "{:.0f}"},
]

# Keep a reference for the API endpoint (all defs exposed to the frontend)
EXTRA_COL_DEFS = ALL_COL_DEFS



def whiff_rate(df_p):
    """Swinging-strike rate, CSW%, and In-Zone% by pitch type.

    CSW (Called Strike + Whiff) = (called strikes + swinging strikes) / total pitches.
    In-Zone% = pitches landing in the strike zone / total pitches.
    """
    zone_side_lo, zone_side_hi   = -0.7083, 0.7083
    zone_ht_lo,   zone_ht_hi     =  1.5,    3.5

    has_pitch_call = "PitchCall" in df_p.columns
    out = {}
    for pt, grp in df_p.groupby("PitchType"):
        total  = len(grp)
        swings = grp["PitchCall"].isin(["StrikeSwinging", "FoulBallNotFieldable",
                                         "FoulBallFieldable", "InPlay"]).sum() if has_pitch_call else 0
        whiffs = (grp["PitchCall"] == "StrikeSwinging").sum() if has_pitch_call else 0
        csw    = (grp["PitchCall"].isin(["StrikeSwinging", "StrikeCalled"])).sum() if has_pitch_call else 0

        in_zone = (
            grp["PlateLocSide"].between(zone_side_lo, zone_side_hi) &
            grp["PlateLocHeight"].between(zone_ht_lo, zone_ht_hi)
        ).sum() if ("PlateLocSide" in grp.columns and "PlateLocHeight" in grp.columns) else 0

        out[pt] = {
            "whiff_pct":   round(whiffs  / swings * 100, 1) if swings else 0,
            "csw_pct":     round(csw     / total  * 100, 1) if total  else 0,
            "in_zone_pct": round(in_zone / total  * 100, 1) if total  else 0,
        }
    return out


# ── Film finder helpers ────────────────────────────────────────────────────────

def best_worst_pitches(df_p, n=3):
    """Return top-n and bottom-n pitches by velocity for each pitch type."""
    results = {}
    for pt, grp in df_p.groupby("PitchType"):
        if pt == "Undefined":
            continue
        valid = grp.dropna(subset=["RelSpeed"]).copy()
        if len(valid) < n:
            continue
        sorted_grp = valid.sort_values("RelSpeed", ascending=False).reset_index(drop=True)
        results[pt] = {
            "top":    sorted_grp.head(n),
            "bottom": sorted_grp.tail(n).sort_values("RelSpeed"),
        }
    return results


def _game_label(row):
    """Short MM/DD label from a row's Date or GameID column."""
    date = row.get("Date")
    if pd.notna(date) and date:
        s = str(date)
        try:
            if "-" in s and len(s) >= 10:
                parts = s.split("-")
                return f"{parts[1]}/{parts[2][:2]}"
            if len(s) >= 8 and s[:8].isdigit():
                return f"{s[4:6]}/{s[6:8]}"
        except Exception:
            pass
    gid = str(row.get("GameID", ""))
    if len(gid) >= 8 and gid[:8].isdigit():
        return f"{gid[4:6]}/{gid[6:8]}"
    return gid[:8] if gid else "?"


def _pitch_film_row(row, rank_label, show_game=False):
    """Extract one film-finder display row from a raw pitch row."""
    def safe(col, cast=str):
        val = row.get(col)
        try:
            return str(cast(float(val))) if pd.notna(val) else "?"
        except (TypeError, ValueError):
            return str(val) if val else "?"

    half    = str(row.get("Top/Bottom", row.get("Half", "?"))).strip()
    half    = "Top" if half.lower().startswith("t") else "Bot"
    inn     = safe("Inning", int)
    outs    = safe("Outs", int)
    balls   = safe("Balls", int)
    strikes = safe("Strikes", int)
    pa_num  = safe("PAofInning", int)
    pitch_n = safe("PitchofPA", int)
    batter  = str(row.get("Batter", "?"))
    result  = str(row.get("PitchCall", "?"))
    velo    = f"{float(row['RelSpeed']):.1f}" if pd.notna(row.get("RelSpeed")) else "-"

    base = [rank_label, velo, f"{half} {inn}", outs, f"{balls}-{strikes}",
            f"PA{pa_num}", f"#{pitch_n}", batter, result]
    if show_game:
        base.insert(1, _game_label(row))
    return base


_RESULT_ABBREV = {
    "StrikeSwinging":      "SwStr",
    "StrikeCalled":        "CStr",
    "FoulBallNotFieldable":"Foul",
    "FoulBallFieldable":   "Foul",
    "InPlay":              "InPlay",
    "Ball":                "Ball",
    "BallCalledStrike":    "PitOut",
    "HitByPitch":          "HBP",
}


def _abbrev_result(result_str):
    return _RESULT_ABBREV.get(result_str, result_str[:7])


# ── Chart helpers ──────────────────────────────────────────────────────────────

def fig_to_image(fig, dpi=130):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    plt.close(fig)
    return buf


def compact_movement_scatter(df_p):
    """Small HorzBreak vs IVB scatter for use in team scouting cards."""
    import matplotlib.lines as mlines
    df_p = df_p.dropna(subset=["HorzBreak", "InducedVertBreak"])
    fig, ax = plt.subplots(figsize=(4.35, 2.2), facecolor="white")
    ax.axhline(0, color="#BBBBBB", linewidth=0.7, zorder=1)
    ax.axvline(0, color="#BBBBBB", linewidth=0.7, zorder=1)
    pitch_types = (df_p.groupby("PitchType").size()
                   .sort_values(ascending=False).index.tolist())
    handles = []
    for pt in pitch_types:
        sub = df_p[df_p["PitchType"] == pt]
        clr = PITCH_COLORS.get(pt, "#999999")
        ax.scatter(sub["HorzBreak"], sub["InducedVertBreak"],
                   c=clr, s=6, alpha=0.65, linewidths=0, zorder=2)
        handles.append(mlines.Line2D([], [], color=clr, marker="o",
                                     linestyle="None", markersize=4, label=pt))
    ax.set_xlim(-25, 25)
    ax.set_ylim(-25, 25)
    ax.set_xlabel("HB (in)", fontsize=6)
    ax.set_ylabel("IVB (in)", fontsize=6)
    ax.set_title("Movement", fontsize=8, fontweight="bold", pad=3)
    ax.tick_params(labelsize=5.5)
    ax.legend(handles=handles, fontsize=5.5, loc="upper right",
              framealpha=0.7, markerscale=1.2, handlelength=0.8,
              borderpad=0.4, labelspacing=0.3)
    fig.tight_layout(pad=0.5)
    return fig_to_image(fig, dpi=140)


def pitch_mix_pie(summary):
    labels = list(summary.keys())
    sizes  = [summary[p]["usage"] for p in labels]
    clrs   = [PITCH_COLORS.get(p, "#CCCCCC") for p in labels]

    fig, ax = plt.subplots(figsize=(4, 3.2), facecolor="white")
    wedges, texts, autotexts = ax.pie(
        sizes, labels=None, colors=clrs,
        autopct=lambda p: f"{p:.0f}%" if p > 4 else "",
        startangle=90, pctdistance=0.75,
        wedgeprops={"linewidth": 1, "edgecolor": "white"}
    )
    for at in autotexts:
        at.set_fontsize(8)
    ax.legend(wedges, [f"{l} ({s}%)" for l, s in zip(labels, sizes)],
              loc="lower center", bbox_to_anchor=(0.5, -0.28),
              ncol=2, fontsize=7, frameon=False)
    ax.set_title("Pitch Mix", fontsize=10, fontweight="bold", pad=6)
    fig.tight_layout()
    return fig_to_image(fig)


def velo_trend_chart(df_p):
    fig, ax = plt.subplots(figsize=(6.5, 2.8), facecolor="white")
    for pt, grp in df_p.groupby("PitchType"):
        if pt == "Undefined" or len(grp) < 1:
            continue
        grp = grp.reset_index(drop=True)
        clr = PITCH_COLORS.get(pt, "#999")
        ax.plot(grp.index, grp["RelSpeed"], "o-", color=clr,
                linewidth=1.2, markersize=3, label=pt, alpha=0.85)
    ax.set_xlabel("Pitch # (within type)", fontsize=8)
    ax.set_ylabel("Velocity (mph)", fontsize=8)
    ax.set_title("Velocity Trend by Pitch Type", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, ncol=3, frameon=False)
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig_to_image(fig)


def _classify_result(df):
    """Add a '_res' column categorising each pitch: hit / out / strike / ball."""
    BALL_CALLS = {"BallCalled", "AutoBall", "BallIntentional", "PitchoutBall",
                  "HitByPitch", "BalledBall", "Ball"}
    HIT_RESULTS = {"Single", "Double", "Triple", "HomeRun"}
    OUT_RESULTS  = {"Out", "FieldersChoice", "Error", "Sacrifice", "SacFly", "SacBunt"}

    def _cat(row):
        play = str(row.get("PlayResult", "") or "")
        call = str(row.get("PitchCall",  "") or "")
        if play in HIT_RESULTS:
            return "hit"
        if play in OUT_RESULTS or call == "InPlay":
            return "out"
        if call in ("FoulBallNotFieldable", "FoulBallFieldable"):
            return "strike"
        if call in BALL_CALLS or "Ball" in call:
            return "ball"
        return "strike"

    df = df.copy()
    df["_res"] = df.apply(_cat, axis=1)
    return df


# marker / label for each result category
RESULT_MARKERS = {
    "hit":    ("^",  "Hit"),
    "out":    ("D",  "Out"),
    "strike": ("x",  "Strike"),
    "ball":   ("o",  "Ball"),
}


def movement_scatter(summary_df_p):
    """IVB vs HorzBreak scatter — colour = pitch type, shape = result."""
    import matplotlib.lines as mlines
    fig, ax = plt.subplots(figsize=(6.8, 4.0), facecolor="white")

    df = _classify_result(summary_df_p)
    used_types = []
    for pt, pt_grp in df.groupby("PitchType"):
        if pt == "Undefined" or len(pt_grp) < 1:
            continue
        used_types.append(pt)
        clr = PITCH_COLORS.get(pt, "#999")
        for res, res_grp in pt_grp.groupby("_res"):
            marker = RESULT_MARKERS.get(res, ("o", ""))[0]
            ax.scatter(res_grp["HorzBreak"], res_grp["InducedVertBreak"],
                       color=clr, marker=marker, s=28, alpha=0.75,
                       edgecolors="none" if marker != "x" else clr,
                       linewidths=1.4 if marker == "x" else 0)

    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.axvline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Horizontal Break (in)", fontsize=8)
    ax.set_ylabel("Induced Vert Break (in)", fontsize=8)
    ax.set_title("Movement Profile", fontsize=10, fontweight="bold")
    ax.tick_params(labelsize=7)
    ax.grid(linestyle="--", alpha=0.3)

    pt_handles = [mlines.Line2D([], [], color=PITCH_COLORS.get(pt, "#999"),
                                marker="o", linestyle="None", markersize=6, label=pt)
                  for pt in used_types]
    res_handles = [mlines.Line2D([], [], color="#555", marker=m,
                                 linestyle="None", markersize=6, label=lbl,
                                 markeredgecolor="#555", markeredgewidth=1.2)
                   for _, (m, lbl) in RESULT_MARKERS.items()]
    leg1 = ax.legend(handles=pt_handles, fontsize=7, ncol=2, frameon=False, loc="upper right")
    ax.add_artist(leg1)
    ax.legend(handles=res_handles, fontsize=7, ncol=2, frameon=False, loc="lower right")

    fig.tight_layout()
    return fig_to_image(fig)


def release_point_scatter(df_p):
    import matplotlib.lines as mlines
    fig, ax = plt.subplots(figsize=(5.5, 5.5), facecolor="white")
    df = _classify_result(df_p)
    used_types = []
    for pt, pt_grp in df.groupby("PitchType"):
        if pt == "Undefined" or len(pt_grp) < 1:
            continue
        used_types.append(pt)
        clr = PITCH_COLORS.get(pt, "#999")
        for res, res_grp in pt_grp.groupby("_res"):
            marker = RESULT_MARKERS.get(res, ("o", ""))[0]
            ax.scatter(res_grp["RelSide"], res_grp["RelHeight"],
                       color=clr, marker=marker, s=28, alpha=0.75,
                       edgecolors="none" if marker != "x" else clr,
                       linewidths=1.4 if marker == "x" else 0)
    ax.set_xlabel("Release Side (ft)", fontsize=8)
    ax.set_ylabel("Release Height (ft)", fontsize=8)
    ax.set_title("Release Point", fontsize=10, fontweight="bold")
    ax.tick_params(labelsize=7)
    pt_handles = [mlines.Line2D([], [], color=PITCH_COLORS.get(pt, "#999"),
                                marker="o", linestyle="None", markersize=6, label=pt)
                  for pt in used_types]
    res_handles = [mlines.Line2D([], [], color="#555", marker=m,
                                 linestyle="None", markersize=6, label=lbl,
                                 markeredgecolor="#555", markeredgewidth=1.2)
                   for _, (m, lbl) in RESULT_MARKERS.items()]
    leg1 = ax.legend(handles=pt_handles, fontsize=7, ncol=2, frameon=False, loc="upper right")
    ax.add_artist(leg1)
    ax.legend(handles=res_handles, fontsize=7, ncol=2, frameon=False, loc="lower right")
    ax.grid(linestyle="--", alpha=0.3)
    fig.tight_layout()
    return fig_to_image(fig)


def stuff_plus_bar(summary):
    pitches = list(summary.keys())
    scores  = [summary[p]["stuff_plus"] for p in pitches]
    clrs    = [PITCH_COLORS.get(p, "#CCCCCC") for p in pitches]

    fig, ax = plt.subplots(figsize=(4, 2.8), facecolor="white")
    bars = ax.barh(pitches, scores, color=clrs, edgecolor="white", height=0.55)
    ax.axvline(100, color="black", linewidth=1.2, linestyle="--", label="League Avg (100)")
    for bar, score in zip(bars, scores):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height()/2,
                f"{score:.0f}", va="center", fontsize=8)
    ax.set_xlabel("Stuff+", fontsize=8)
    ax.set_title("Stuff+ by Pitch Type", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, frameon=False)
    ax.tick_params(labelsize=8)
    ax.set_xlim(60, max(scores + [110]) + 10)
    fig.tight_layout()
    return fig_to_image(fig)


def zone_chart(df_p):
    """Strike zone plot — colour = pitch type, shape = result."""
    import matplotlib.lines as mlines
    fig, ax = plt.subplots(figsize=(6.8, 4.2), facecolor="white")
    zone = plt.Rectangle((-0.7083, 1.5), 1.4167, 2.0,
                         linewidth=2, edgecolor="#333333", facecolor="none")
    ax.add_patch(zone)

    df = _classify_result(df_p)
    used_types = []
    for pt, pt_grp in df.groupby("PitchType"):
        if pt == "Undefined":
            continue
        used_types.append(pt)
        clr = PITCH_COLORS.get(pt, "#999")
        for res, res_grp in pt_grp.groupby("_res"):
            marker = RESULT_MARKERS.get(res, ("o", ""))[0]
            ax.scatter(res_grp["PlateLocSide"], res_grp["PlateLocHeight"],
                       color=clr, marker=marker, s=30, alpha=0.75,
                       edgecolors="none" if marker != "x" else clr,
                       linewidths=1.4 if marker == "x" else 0)

    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(0.5, 5.0)
    ax.set_xlabel("Plate Side (ft)", fontsize=8)
    ax.set_ylabel("Height (ft)", fontsize=8)
    ax.set_title("Pitch Locations", fontsize=10, fontweight="bold")
    ax.tick_params(labelsize=7)

    pt_handles = [mlines.Line2D([], [], color=PITCH_COLORS.get(pt, "#999"),
                                marker="o", linestyle="None", markersize=6, label=pt)
                  for pt in used_types]
    res_handles = [mlines.Line2D([], [], color="#555", marker=m,
                                 linestyle="None", markersize=6, label=lbl,
                                 markeredgecolor="#555", markeredgewidth=1.2)
                   for _, (m, lbl) in RESULT_MARKERS.items()]
    leg1 = ax.legend(handles=pt_handles, fontsize=7, ncol=2, frameon=False, loc="upper right")
    ax.add_artist(leg1)
    ax.legend(handles=res_handles, fontsize=7, ncol=2, frameon=False, loc="lower right")

    fig.tight_layout()
    return fig_to_image(fig)


# ── PDF builder ────────────────────────────────────────────────────────────────

def _lr_heatmap_page(df_pitcher, styles):
    """Return flowables for a full page of pitch-location heatmaps split by batter side."""
    if "BatterSide" not in df_pitcher.columns:
        return []

    pitch_order = (
        df_pitcher[df_pitcher["PitchType"] != "Undefined"]
        .groupby("PitchType")["PitchType"].count()
        .sort_values(ascending=False).index.tolist()
    )
    if not pitch_order:
        return []

    MIN_N  = 5
    XLIM   = (-2.2, 2.2)
    ZLIM   = (0.5, 5.0)
    ZONE_X = 0.7083
    ZONE_Z_LO, ZONE_Z_HI = 1.5, 3.5

    def _draw_side(ax, pts, title):
        from scipy.ndimage import gaussian_filter
        ax.set_facecolor("white")
        ax.set_xlim(*XLIM)
        ax.set_ylim(*ZLIM)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
        ax.set_title(title, fontsize=8, fontweight="bold", pad=3)
        ax.set_xlabel("Plate Side (ft)", fontsize=6)
        ax.set_ylabel("Height (ft)", fontsize=6)

        if len(pts) < MIN_N:
            ax.text(0, 2.75, f"n = {len(pts)}\n(too few)", ha="center", va="center",
                    fontsize=8, color="#aaaaaa")
            zone = plt.Rectangle((-ZONE_X, ZONE_Z_LO), 2 * ZONE_X, ZONE_Z_HI - ZONE_Z_LO,
                                 linewidth=1.5, edgecolor="#222222", facecolor="none", zorder=3)
            ax.add_patch(zone)
            return

        x, z = pts["PlateLocSide"].values, pts["PlateLocHeight"].values
        BINS = 40
        density, xedges, zedges = np.histogram2d(
            x, z, bins=BINS, range=[list(XLIM), list(ZLIM)]
        )
        density = gaussian_filter(density.T, sigma=2.0)
        density = np.ma.masked_where(density == 0, density)
        im = ax.imshow(
            density, origin="lower", aspect="auto",
            extent=[*XLIM, *ZLIM], cmap="jet",
            interpolation="bilinear", alpha=0.85,
        )
        cb = plt.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
        cb.ax.tick_params(labelsize=5, length=0)
        cb.set_ticks([])
        cb.ax.text(0.5, -0.02, "Least", ha="center", va="top",
                   fontsize=5, transform=cb.ax.transAxes)
        cb.ax.text(0.5, 1.02, "Most", ha="center", va="bottom",
                   fontsize=5, transform=cb.ax.transAxes)

        zone = plt.Rectangle((-ZONE_X, ZONE_Z_LO), 2 * ZONE_X, ZONE_Z_HI - ZONE_Z_LO,
                             linewidth=1.5, edgecolor="#222222", facecolor="none", zorder=3)
        ax.add_patch(zone)

    head_style = ParagraphStyle("HmHead", parent=styles["Heading2"],
                                fontSize=11, spaceAfter=4,
                                textColor=colors.HexColor("#1a1a2e"), spaceBefore=4)
    flowables = [Paragraph("Pitch Heatmaps — vs LHB / RHB", head_style)]

    for pt in pitch_order:
        grp  = df_pitcher[df_pitcher["PitchType"] == pt].dropna(
                   subset=["PlateLocSide", "PlateLocHeight"])
        lhb  = grp[grp["BatterSide"].str.upper().str.startswith("L", na=False)]
        rhb  = grp[grp["BatterSide"].str.upper().str.startswith("R", na=False)]

        if len(lhb) < MIN_N and len(rhb) < MIN_N:
            continue

        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(6.8, 3.2), facecolor="white")
        fig.subplots_adjust(wspace=0.35)

        pt_color = PITCH_COLORS.get(pt, "#999999")
        fig.suptitle(pt, fontsize=9, fontweight="bold", color=pt_color, y=1.01)

        _draw_side(ax_l, lhb, f"vs LHB  (n={len(lhb)})")
        _draw_side(ax_r, rhb, f"vs RHB  (n={len(rhb)})")

        buf = fig_to_image(fig, dpi=130)
        img = RLImage(buf, width=6.8 * inch, height=3.2 * inch)
        flowables.append(img)
        flowables.append(Spacer(1, 0.1 * inch))

    return flowables


def _lr_splits_section(df_pitcher, styles):
    """Return a list of ReportLab flowables for the L/R batter-side splits section.
    Returns [] if BatterSide column is missing or has no usable data."""
    if "BatterSide" not in df_pitcher.columns:
        return []

    zone_x_lo, zone_x_hi = -0.7083, 0.7083
    zone_z_lo, zone_z_hi =  1.5,    3.5
    swinging    = {"StrikeSwinging", "FoulBallNotFieldable", "FoulBallFieldable", "InPlay"}
    out_results = {"Out", "FieldersChoice", "Error"}
    hit_results = {"Single", "Double", "Triple", "HomeRun"}

    dark = colors.HexColor("#1a1a2e")
    mid  = colors.HexColor("#2a2a4e")
    lt   = colors.HexColor("#DDDDDD")
    head_style = ParagraphStyle("SplitHead", parent=styles["Heading2"],
                                fontSize=11, spaceAfter=4,
                                textColor=dark, spaceBefore=8)

    def _pitch_stats(grp):
        total   = len(grp)
        swings  = grp["PitchCall"].isin(swinging).sum() if "PitchCall" in grp.columns else 0
        whiffs  = (grp["PitchCall"] == "StrikeSwinging").sum() if "PitchCall" in grp.columns else 0
        in_zone = 0
        if "PlateLocSide" in grp.columns and "PlateLocHeight" in grp.columns:
            in_zone = (
                grp["PlateLocSide"].between(zone_x_lo, zone_x_hi) &
                grp["PlateLocHeight"].between(zone_z_lo, zone_z_hi)
            ).sum()
        def _a(col, dec=1):
            s = grp[col].dropna() if col in grp.columns else pd.Series([], dtype=float)
            return round(float(s.mean()), dec) if len(s) else None
        def _mx(col, dec=1):
            s = pd.to_numeric(grp[col], errors="coerce").dropna() if col in grp.columns else pd.Series([], dtype=float)
            return round(float(s.max()), dec) if len(s) else None
        return {
            "n":     total,
            "velo":  _mx("RelSpeed"),
            "ivb":   _a("InducedVertBreak"),
            "hb":    _a("HorzBreak"),
            "whiff": round(whiffs / swings * 100, 1) if swings else 0,
            "zone":  round(in_zone / total * 100, 1)  if total  else 0,
        }

    def _counting_stats(grp):
        if "PitchCall" not in grp.columns:
            return {}
        pc = grp["PitchCall"]
        pr = grp.get("PlayResult", pd.Series("", index=grp.index)).fillna("")
        kb = grp.get("KorBB",      pd.Series("", index=grp.index)).fillna("")
        k       = int((kb == "Strikeout").sum())
        bb      = int((kb == "Walk").sum())
        hbp     = int((pc == "HitByPitch").sum())
        s1      = int(((pc == "InPlay") & (pr == "Single")).sum())
        s2      = int(((pc == "InPlay") & (pr == "Double")).sum())
        s3      = int(((pc == "InPlay") & (pr == "Triple")).sum())
        hr      = int(((pc == "InPlay") & (pr == "HomeRun")).sum())
        h       = s1 + s2 + s3 + hr
        tb      = s1 + 2*s2 + 3*s3 + 4*hr
        outs_ip = int(((pc == "InPlay") & pr.isin(out_results)).sum())
        pa      = k + bb + hbp + h + outs_ip
        ab      = pa - bb - hbp
        return {
            "pa":      pa,
            "avg":     round(h / ab, 3)              if ab else None,
            "obp":     round((h+bb+hbp) / pa, 3)     if pa else None,
            "slg":     round(tb / ab, 3)              if ab else None,
            "out_pct": round((k+outs_ip) / pa * 100, 1) if pa else None,
            "k_pct":   round(k / pa * 100, 1)         if pa else None,
        }

    # ── build per-pitch-type rows ──────────────────────────────────────────────
    pitch_order = (
        df_pitcher[df_pitcher["PitchType"] != "Undefined"]
        .groupby("PitchType")["PitchType"].count()
        .sort_values(ascending=False).index.tolist()
    )

    data_rows = []
    for pt in pitch_order:
        grp = df_pitcher[df_pitcher["PitchType"] == pt]
        lhb = _pitch_stats(grp[grp["BatterSide"].str.upper().str.startswith("L", na=False)])
        rhb = _pitch_stats(grp[grp["BatterSide"].str.upper().str.startswith("R", na=False)])
        if lhb["n"] == 0 and rhb["n"] == 0:
            continue

        def _f(s, key, fmt):
            v = s.get(key)
            return fmt.format(v) if v is not None else "—"

        data_rows.append([
            pt,
            str(lhb["n"]),
            _f(lhb, "velo",  "{:.1f}"),
            _f(lhb, "ivb",   "{:+.1f}"),
            _f(lhb, "hb",    "{:+.1f}"),
            f"{lhb['whiff']:.1f}%",
            f"{lhb['zone']:.1f}%",
            str(rhb["n"]),
            _f(rhb, "velo",  "{:.1f}"),
            _f(rhb, "ivb",   "{:+.1f}"),
            _f(rhb, "hb",    "{:+.1f}"),
            f"{rhb['whiff']:.1f}%",
            f"{rhb['zone']:.1f}%",
        ])

    if not data_rows:
        return []

    # ── overall counting stats footer rows ────────────────────────────────────
    lhb_all = df_pitcher[df_pitcher["BatterSide"].str.upper().str.startswith("L", na=False)]
    rhb_all = df_pitcher[df_pitcher["BatterSide"].str.upper().str.startswith("R", na=False)]
    lc = _counting_stats(lhb_all)
    rc = _counting_stats(rhb_all)

    def _cv(d, key, fmt):
        v = d.get(key)
        return fmt.format(v) if v is not None else "—"

    def _afmt(v):
        return f".{int(round(v * 1000)):03d}" if v is not None else "—"

    # Footer row 1: stat labels (same 13 cols, LHB side then RHB side)
    footer_labels = [
        "Overall",
        "PA", "AVG", "OBP", "SLG", "Out%", "K%",
        "PA", "AVG", "OBP", "SLG", "Out%", "K%",
    ]
    # Footer row 2: values
    footer_values = [
        "",
        str(lc.get("pa", 0)), _afmt(lc.get("avg")), _afmt(lc.get("obp")),
        _afmt(lc.get("slg")), _cv(lc, "out_pct", "{:.1f}%"), _cv(lc, "k_pct", "{:.1f}%"),
        str(rc.get("pa", 0)), _afmt(rc.get("avg")), _afmt(rc.get("obp")),
        _afmt(rc.get("slg")), _cv(rc, "out_pct", "{:.1f}%"), _cv(rc, "k_pct", "{:.1f}%"),
    ]

    header1 = ["", "vs LHB", "", "", "", "", "", "vs RHB", "", "", "", "", ""]
    header2 = ["Pitch", "n", "Max V", "IVB", "HB", "Whiff%", "Zone%",
                         "n", "Max V", "IVB", "HB", "Whiff%", "Zone%"]
    table_data = [header1, header2] + data_rows + [footer_labels, footer_values]

    n_data  = len(data_rows)
    lbl_row = 2 + n_data      # 0-indexed row index of footer_labels
    val_row = lbl_row + 1

    name_w = 1.0 * inch
    dat_w  = round((7.4 - 1.0) / 12, 3) * inch
    cw = [name_w] + [dat_w] * 12

    t = Table(table_data, colWidths=cw, repeatRows=2)
    t.setStyle(TableStyle([
        # Group header
        ("BACKGROUND",    (0,0),      (-1,0),      dark),
        ("TEXTCOLOR",     (0,0),      (-1,0),      colors.white),
        ("FONTNAME",      (0,0),      (-1,0),      "Helvetica-Bold"),
        ("FONTSIZE",      (0,0),      (-1,0),      7.5),
        ("SPAN",          (1,0),      (6,0)),
        ("SPAN",          (7,0),      (12,0)),
        ("ALIGN",         (0,0),      (-1,0),      "CENTER"),
        # Mid-line divider between sides
        ("LINEAFTER",     (6,0),      (6,-1),      1.2, colors.HexColor("#888888")),
        # Column header
        ("BACKGROUND",    (0,1),      (-1,1),      mid),
        ("TEXTCOLOR",     (0,1),      (-1,1),      colors.white),
        ("FONTNAME",      (0,1),      (-1,1),      "Helvetica-Bold"),
        ("FONTSIZE",      (0,1),      (-1,1),      7.0),
        # Data rows (alternating)
        ("ROWBACKGROUNDS",(0,2),      (-1, lbl_row-1), [colors.white, colors.HexColor("#F5F5F5")]),
        ("FONTSIZE",      (0,2),      (-1,-1),     7.0),
        ("FONTNAME",      (0,2),      (0,-1),      "Helvetica-Bold"),
        # Footer separator
        ("LINEABOVE",     (0,lbl_row),(-1,lbl_row), 1.5, colors.HexColor("#555555")),
        # Footer label row
        ("BACKGROUND",    (0,lbl_row),(-1,lbl_row), mid),
        ("TEXTCOLOR",     (0,lbl_row),(-1,lbl_row), colors.white),
        ("FONTNAME",      (0,lbl_row),(-1,lbl_row), "Helvetica-Bold"),
        # Footer value row
        ("BACKGROUND",    (0,val_row),(-1,val_row), colors.HexColor("#EAEAF4")),
        ("FONTNAME",      (0,val_row),(-1,val_row), "Helvetica-Bold"),
        # Global
        ("GRID",          (0,0),      (-1,-1),     0.4, lt),
        ("ALIGN",         (0,0),      (-1,-1),     "CENTER"),
        ("VALIGN",        (0,0),      (-1,-1),     "MIDDLE"),
        ("TOPPADDING",    (0,0),      (-1,-1),     3),
        ("BOTTOMPADDING", (0,0),      (-1,-1),     3),
    ]))

    return [Paragraph("L/R Splits", head_style), t]


def build_pdf(df_pitcher, pitcher_name, game_id, game_date, out_path, extra_cols=None, show_splits=False, show_heatmaps=False):
    """Create one PDF report for a single pitcher in a single game."""

    doc = SimpleDocTemplate(
        out_path,
        pagesize=letter,
        leftMargin=0.55*inch, rightMargin=0.55*inch,
        topMargin=0.55*inch,  bottomMargin=0.55*inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("Title2", parent=styles["Title"],
                                  fontSize=16, spaceAfter=2, textColor=colors.HexColor("#1a1a2e"))
    sub_style   = ParagraphStyle("Sub",   parent=styles["Normal"],
                                  fontSize=9,  spaceAfter=4, textColor=colors.HexColor("#555555"))
    head_style  = ParagraphStyle("Head",  parent=styles["Heading2"],
                                  fontSize=11, spaceAfter=4, textColor=colors.HexColor("#1a1a2e"),
                                  spaceBefore=8)
    cell_style  = ParagraphStyle("Cell",  parent=styles["Normal"], fontSize=8)

    story = []

    # ── Header ────────────────────────────────────────────────────────────────
    story.append(Paragraph(pitcher_name, title_style))
    total_pitches = len(df_pitcher)
    hand = df_pitcher["PitcherThrows"].mode()[0] if "PitcherThrows" in df_pitcher.columns else "?"
    team = df_pitcher["PitcherTeam"].mode()[0]   if "PitcherTeam"   in df_pitcher.columns else "?"
    story.append(Paragraph(
        f"{team} &nbsp;|&nbsp; {hand}HP &nbsp;|&nbsp; {game_date} &nbsp;|&nbsp; "
        f"Game: {game_id} &nbsp;|&nbsp; {total_pitches} pitches",
        sub_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CCCCCC"),
                             spaceAfter=6))

    # ── Compute summaries ─────────────────────────────────────────────────────
    summary = pitcher_summary(df_pitcher)
    whiffs  = whiff_rate(df_pitcher)
    if not summary:
        story.append(Paragraph("Not enough pitch data to generate report.", styles["Normal"]))
        doc.build(story)
        return

    # ── Pitch Mix Pie + Stuff+ bar side by side ───────────────────────────────
    story.append(Paragraph("Pitch Arsenal Overview", head_style))

    pie_buf  = pitch_mix_pie(summary)
    stuf_buf = stuff_plus_bar(summary)

    pie_img  = RLImage(pie_buf,  width=3.2*inch, height=2.6*inch)
    stuf_img = RLImage(stuf_buf, width=3.2*inch, height=2.6*inch)

    tbl = Table([[pie_img, stuf_img]], colWidths=[3.3*inch, 3.3*inch])
    tbl.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "TOP"),
                              ("LEFTPADDING",  (0,0), (-1,-1), 4),
                              ("RIGHTPADDING", (0,0), (-1,-1), 4)]))
    story.append(tbl)

    # ── Arsenal stats table ───────────────────────────────────────────────────
    story.append(Paragraph("Arsenal Metrics", head_style))

    # Build table dynamically from selected columns.
    # extra_cols = list of col IDs the user wants; None → use defaults.
    col_lookup = {d["id"]: d for d in ALL_COL_DEFS}
    if extra_cols is None:
        active_defs = [d for d in ALL_COL_DEFS if d["default"]]
    else:
        active_defs = [col_lookup[c] for c in extra_cols if c in col_lookup]

    header = ["Pitch"] + [d["label"] for d in active_defs]
    rows   = [header]
    for pt, m in sorted(summary.items(), key=lambda x: -x[1]["count"]):
        w = whiffs.get(pt, {})
        cells = [pt]
        for d in active_defs:
            v = m.get(d["id"]) if d["source"] == "summary" else w.get(d["id"])
            if v is None:
                cells.append("—")
            else:
                cells.append(d["fmt"].format(v))
        rows.append(cells)

    n_data_cols = len(active_defs)
    page_w      = 7.4        # usable inches
    name_w      = 1.05
    col_w_each  = round((page_w - name_w) / max(n_data_cols, 1), 3)
    col_w       = [name_w * inch] + [col_w_each * inch] * n_data_cols
    font_size   = 7.0 if n_data_cols > 14 else 7.5

    t = Table(rows, colWidths=col_w, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0),  colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR",     (0,0), (-1,0),  colors.white),
        ("FONTSIZE",      (0,0), (-1,-1), font_size),
        ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [colors.white, colors.HexColor("#F5F5F5")]),
        ("GRID",          (0,0), (-1,-1), 0.4, colors.HexColor("#DDDDDD")),
        ("ALIGN",         (0,0), (-1,-1), "CENTER"),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING",    (0,0), (-1,-1), 3),
        ("BOTTOMPADDING", (0,0), (-1,-1), 3),
    ]))
    story.append(t)

    if show_splits:
        for el in _lr_splits_section(df_pitcher, styles):
            story.append(el)

    # ════════════════════════════ PAGE 2 ════════════════════════════════════════
    story.append(PageBreak())

    # ── Movement chart (full width) ───────────────────────────────────────────
    story.append(Paragraph("Movement Profile", head_style))
    mov_buf = movement_scatter(df_pitcher)
    mov_img = RLImage(mov_buf, width=6.5*inch, height=3.8*inch)
    story.append(Table([[mov_img]], colWidths=[7.3*inch]))
    story.append(Spacer(1, 0.2*inch))

    # ── Zone chart (full width) ───────────────────────────────────────────────
    story.append(Paragraph("Pitch Locations", head_style))
    zone_buf = zone_chart(df_pitcher)
    zone_img = RLImage(zone_buf, width=6.5*inch, height=4.0*inch)
    story.append(Table([[zone_img]], colWidths=[7.3*inch]))

    # ════════════════════════════ PAGE 3 ════════════════════════════════════════
    story.append(PageBreak())

    # ── Release point (centred) ───────────────────────────────────────────────
    story.append(Paragraph("Release Point", head_style))
    rel_buf = release_point_scatter(df_pitcher)
    rel_img = RLImage(rel_buf, width=4.8*inch, height=4.8*inch)
    story.append(Table([[rel_img]], colWidths=[7.3*inch],
                       style=TableStyle([("ALIGN", (0,0), (-1,-1), "CENTER")])))
    story.append(Spacer(1, 0.15*inch))

    # ── Film Finder ──────────────────────────────────────────────────────────
    story.append(Paragraph("Film Finder — Best &amp; Worst Pitches by Velo", head_style))

    show_game = str(game_id).lower() in ("season", "season long")
    if show_game:
        film_col_w  = [0.46*inch, 0.50*inch, 0.52*inch, 0.60*inch, 0.40*inch,
                       0.50*inch, 0.46*inch, 0.46*inch, 1.1*inch,  1.20*inch]
        film_header = ["", "Game", "Velo", "Inning", "Outs", "Count",
                       "PA#", "Pitch#", "Batter", "Result"]
    else:
        film_col_w  = [0.46*inch, 0.52*inch, 0.60*inch, 0.40*inch,
                       0.50*inch, 0.46*inch, 0.46*inch, 1.3*inch,  1.44*inch]
        film_header = ["", "Velo", "Inning", "Outs", "Count",
                       "PA#", "Pitch#", "Batter", "Result"]

    bw = best_worst_pitches(df_pitcher)

    for pt, groups in sorted(bw.items(), key=lambda x: -summary.get(x[0], {}).get("usage", 0)):
        pt_color = colors.HexColor(PITCH_COLORS.get(pt, "#CCCCCC"))
        story.append(Spacer(1, 4))

        film_rows = [film_header]
        for i, (_, row) in enumerate(groups["top"].iterrows()):
            r = _pitch_film_row(row, f"▲ {i+1}", show_game=show_game)
            r[-1] = _abbrev_result(r[-1])
            film_rows.append(r)
        for i, (_, row) in enumerate(groups["bottom"].iterrows()):
            r = _pitch_film_row(row, f"▼ {i+1}", show_game=show_game)
            r[-1] = _abbrev_result(r[-1])
            film_rows.append(r)

        n_top = len(groups["top"])
        ft = Table(film_rows, colWidths=film_col_w, repeatRows=1)

        top_bg_cmds = [
            ("BACKGROUND", (0, r), (-1, r), colors.HexColor("#D4EDDA"))
            for r in range(1, n_top + 1)
        ]
        bot_bg_cmds = [
            ("BACKGROUND", (0, r), (-1, r), colors.HexColor("#F8D7DA"))
            for r in range(n_top + 1, len(film_rows))
        ]

        ft.setStyle(TableStyle([
            ("BACKGROUND",   (0,0), (-1,0),  colors.HexColor("#1a1a2e")),
            ("TEXTCOLOR",    (0,0), (-1,0),  colors.white),
            ("FONTSIZE",     (0,0), (-1,-1), 7.5),
            ("FONTNAME",     (0,0), (-1,0),  "Helvetica-Bold"),
            ("FONTNAME",     (0,0), (0,-1),  "Helvetica-Bold"),
            ("GRID",         (0,0), (-1,-1), 0.4, colors.HexColor("#CCCCCC")),
            ("ALIGN",        (0,0), (-1,-1), "CENTER"),
            ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
            ("TOPPADDING",   (0,0), (-1,-1), 3),
            ("BOTTOMPADDING",(0,0), (-1,-1), 3),
            ("LINEABOVE",    (0, n_top+1), (-1, n_top+1), 1.2, colors.HexColor("#999999")),
            *top_bg_cmds,
            *bot_bg_cmds,
        ]))

        # Pitch-type coloured label above the table
        label_tbl = Table(
            [[Paragraph(f"&nbsp; {pt}", ParagraphStyle("lbl", parent=styles["Normal"],
                         fontSize=8, fontName="Helvetica-Bold", textColor=colors.white))]],
            colWidths=[sum(film_col_w)]
        )
        label_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,-1), pt_color),
            ("TOPPADDING",    (0,0), (-1,-1), 2),
            ("BOTTOMPADDING", (0,0), (-1,-1), 2),
            ("LEFTPADDING",   (0,0), (-1,-1), 4),
        ]))
        story.append(label_tbl)
        story.append(ft)

    if show_heatmaps:
        hm = _lr_heatmap_page(df_pitcher, styles)
        if hm:
            story.append(PageBreak())
            story.extend(hm)

    doc.build(story)


# ── Opponent team report ───────────────────────────────────────────────────────

def compact_pitch_mix_pie(summary):
    """Smaller pie for team scouting cards."""
    labels = list(summary.keys())
    sizes  = [summary[p]["usage"] for p in labels]
    clrs   = [PITCH_COLORS.get(p, "#CCCCCC") for p in labels]

    fig, ax = plt.subplots(figsize=(3.0, 2.5), facecolor="white")
    wedges, _, autotexts = ax.pie(
        sizes, labels=None, colors=clrs,
        autopct=lambda p: f"{p:.0f}%" if p > 5 else "",
        startangle=90, pctdistance=0.72,
        wedgeprops={"linewidth": 1, "edgecolor": "white"}
    )
    for at in autotexts:
        at.set_fontsize(7)
    ax.legend(wedges, labels,
              loc="lower center", bbox_to_anchor=(0.5, -0.22),
              ncol=2, fontsize=6.5, frameon=False)
    fig.tight_layout()
    return fig_to_image(fig)


def build_championship_scouting_pdf(df, team_name, out_path, min_pitches=40, roster_numbers=None):
    """
    One-page-per-pitcher championship scouting PDF.
    Each page: movement scatter + L/R split tables with situational stats.
    roster_numbers: dict mapping "Last, First" -> jersey number string.
    """
    if roster_numbers is None:
        roster_numbers = {}
    ZONE_X  = 0.7083
    ZONE_ZL, ZONE_ZH = 1.5, 3.5

    pitcher_order = (
        df[df["PitchType"] != "Undefined"]
        .groupby("Pitcher").size()
        .sort_values(ascending=False).index.tolist()
    )

    doc = SimpleDocTemplate(out_path, pagesize=letter,
                            leftMargin=0.5*inch, rightMargin=0.5*inch,
                            topMargin=0.5*inch, bottomMargin=0.5*inch)
    styles = getSampleStyleSheet()

    name_style = ParagraphStyle("CSName", parent=styles["Normal"],
                                fontSize=13, fontName="Helvetica-Bold",
                                textColor=colors.HexColor("#1a1a2e"),
                                spaceBefore=0, spaceAfter=2)
    sub_style  = ParagraphStyle("CSSub", parent=styles["Normal"],
                                fontSize=8, textColor=colors.HexColor("#888888"),
                                spaceAfter=4)
    side_style = ParagraphStyle("CSSide", parent=styles["Normal"],
                                fontSize=9, fontName="Helvetica-Bold",
                                textColor=colors.HexColor("#BE1E2D"),
                                spaceBefore=6, spaceAfter=2)

    HDR_BG   = colors.HexColor("#1a1a2e")
    ALT_BG   = colors.HexColor("#F5F5F5")
    HDR_TEXT = colors.white

    def _zone_pct(grp):
        if "PlateLocSide" not in grp.columns or grp.empty:
            return "—"
        n = len(grp)
        iz = ((grp["PlateLocSide"].abs() <= ZONE_X) &
              (grp["PlateLocHeight"].between(ZONE_ZL, ZONE_ZH))).sum()
        return f"{iz/n*100:.1f}%" if n else "—"

    def _whiff_pct(grp):
        if "PitchCall" not in grp.columns or grp.empty:
            return "—"
        sw = grp["PitchCall"].isin(["StrikeSwinging","FoulBallNotFieldable",
                                    "FoulBallFieldable","InPlay"]).sum()
        wh = (grp["PitchCall"] == "StrikeSwinging").sum()
        return f"{wh/sw*100:.1f}%" if sw else "—"

    def _fps_pct(grp):
        if "PitchCall" not in grp.columns or grp.empty:
            return "—"
        n = len(grp)
        strikes = grp["PitchCall"].isin(["StrikeCalled","StrikeSwinging",
                                          "FoulBallNotFieldable","FoulBallFieldable","InPlay"]).sum()
        return f"{strikes/n*100:.1f}%" if n else "—"

    def _split_table(df_p, side_char):
        has_side = "BatterSide" in df_p.columns
        has_pc   = "PitchofPA"  in df_p.columns
        has_str  = "Strikes"    in df_p.columns

        side_df = df_p[df_p["BatterSide"].str.upper().str.startswith(side_char, na=False)] \
                  if has_side else df_p
        if len(side_df) < 5:
            return None

        total    = len(side_df)
        fp_df    = side_df[pd.to_numeric(side_df["PitchofPA"], errors="coerce") == 1] if has_pc else pd.DataFrame()
        ts_df    = side_df[pd.to_numeric(side_df["Strikes"],   errors="coerce") == 2] if has_str else pd.DataFrame()
        fp_total = len(fp_df)

        pitch_order = (side_df.groupby("PitchType").size()
                       .sort_values(ascending=False).index.tolist())

        # Overall side counting stats
        k_pct = bb_pct = "—"
        if "KorBB" in side_df.columns and "PitchCall" in side_df.columns:
            pa_ends = side_df[side_df["KorBB"].isin(["Strikeout","Walk"]) |
                              side_df["PitchCall"].isin(["InPlay","HitByPitch"])]
            n_pa = len(pa_ends)
            if n_pa:
                k_pct  = f"{(side_df['KorBB']=='Strikeout').sum()/n_pa*100:.1f}%"
                bb_pct = f"{(side_df['KorBB']=='Walk').sum()/n_pa*100:.1f}%"

        ts_total = len(ts_df)

        def _avg_mov(grp, col):
            if col not in grp.columns:
                return "—"
            v = pd.to_numeric(grp[col], errors="coerce").dropna()
            return f"{v.mean():+.1f}" if len(v) else "—"

        def _avg_vaa(grp):
            if "VertApprAngle" not in grp.columns:
                return "—"
            v = pd.to_numeric(grp["VertApprAngle"], errors="coerce").dropna()
            return f"{v.mean():.1f}" if len(v) else "—"

        rows = [["Pitch", "n", "Use%", "Max V", "IVB", "HB", "VAA", "Zone%", "Whiff%",
                 "FP Use%", "FP Zone%", "2K Use%", "2K Zone%"]]

        for pt in pitch_order:
            if pt == "Undefined":
                continue
            grp  = side_df[side_df["PitchType"] == pt]
            n    = len(grp)
            use  = f"{n/total*100:.1f}%"
            velo  = f"{pd.to_numeric(grp['RelSpeed'], errors='coerce').max():.1f}" if "RelSpeed" in grp.columns and grp["RelSpeed"].notna().any() else "—"
            ivb   = _avg_mov(grp, "InducedVertBreak")
            hb    = _avg_mov(grp, "HorzBreak")
            vaa   = _avg_vaa(grp)
            zone  = _zone_pct(grp)
            whiff = _whiff_pct(grp)

            fp_grp  = fp_df[fp_df["PitchType"] == pt] if not fp_df.empty else pd.DataFrame()
            fp_use  = f"{len(fp_grp)/fp_total*100:.1f}%" if fp_total else "—"
            fp_zone = _zone_pct(fp_grp)

            ts_grp  = ts_df[ts_df["PitchType"] == pt] if not ts_df.empty else pd.DataFrame()
            ts_use  = f"{len(ts_grp)/ts_total*100:.1f}%" if ts_total else "—"
            ts_zone = _zone_pct(ts_grp)

            rows.append([pt, str(n), use, velo, ivb, hb, vaa, zone, whiff, fp_use, fp_zone, ts_use, ts_zone])

        # Footer: overall totals across all pitch types
        ov_velo   = f"{pd.to_numeric(side_df['RelSpeed'], errors='coerce').max():.1f}" if "RelSpeed" in side_df.columns else "—"
        ov_ivb    = _avg_mov(side_df, "InducedVertBreak")
        ov_hb     = _avg_mov(side_df, "HorzBreak")
        ov_vaa    = _avg_vaa(side_df)
        ov_zone   = _zone_pct(side_df)
        ov_whiff  = _whiff_pct(side_df)
        ov_fpuse  = "100%" if fp_total else "—"
        ov_fpzone = _zone_pct(fp_df) if not fp_df.empty else "—"
        ov_2kuse  = "100%" if ts_total else "—"
        ov_2kz    = _zone_pct(ts_df) if not ts_df.empty else "—"
        rows.append(["OVERALL", f"{total}", "100%", ov_velo, ov_ivb, ov_hb, ov_vaa, ov_zone, ov_whiff, ov_fpuse, ov_fpzone, ov_2kuse, ov_2kz])
        rows.append([f"K% {k_pct}  |  BB% {bb_pct}", "", "", "", "", "", "", "", "", "", "", "", ""])

        COL_W = [1.10*inch, 0.33*inch, 0.42*inch, 0.45*inch, 0.42*inch, 0.42*inch, 0.42*inch,
                 0.50*inch, 0.52*inch, 0.52*inch, 0.52*inch, 0.50*inch, 0.58*inch]
        n_data = len(rows) - 2  # excludes 2 footer rows
        tbl = Table(rows, colWidths=COL_W, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND",     (0,0),  (-1,0),          HDR_BG),
            ("TEXTCOLOR",      (0,0),  (-1,0),          HDR_TEXT),
            ("FONTNAME",       (0,0),  (-1,0),          "Helvetica-Bold"),
            ("FONTSIZE",       (0,0),  (-1,-1),         7.5),
            ("ROWBACKGROUNDS", (0,1),  (-1,n_data),     [colors.white, ALT_BG]),
            ("GRID",           (0,0),  (-1,n_data),     0.35, colors.HexColor("#DDDDDD")),
            ("ALIGN",          (0,0),  (-1,-1),         "CENTER"),
            ("ALIGN",          (0,1),  (0,-1),          "LEFT"),
            ("VALIGN",         (0,0),  (-1,-1),         "MIDDLE"),
            ("TOPPADDING",     (0,0),  (-1,-1),         2.5),
            ("BOTTOMPADDING",  (0,0),  (-1,-1),         2.5),
            ("LEFTPADDING",    (0,1),  (0,-1),          5),
            # Footer separator
            ("LINEABOVE",      (0,-2), (-1,-2),         1.0, colors.HexColor("#555555")),
            ("BACKGROUND",     (0,-2), (-1,-1),         colors.HexColor("#1e1e2e")),
            ("TEXTCOLOR",      (0,-2), (-1,-1),         colors.HexColor("#aaaaaa")),
            ("FONTNAME",       (0,-2), (-1,-1),         "Helvetica-Bold"),
            ("SPAN",           (0,-1), (-1,-1)),
            ("ALIGN",          (0,-1), (-1,-1),         "LEFT"),
            ("LEFTPADDING",    (0,-2), (-1,-1),         5),
        ]))
        return tbl

    story = []
    first = True
    for pitcher in pitcher_order:
        df_p = df[df["Pitcher"] == pitcher].copy()
        if len(df_p) < min_pitches:
            continue
        if not first:
            story.append(PageBreak())
        first = False

        hand  = df_p["PitcherThrows"].mode()[0] if "PitcherThrows" in df_p.columns else "?"
        games = df_p["GameID"].nunique()        if "GameID"        in df_p.columns else "?"

        number = roster_numbers.get(pitcher, "")
        display_name = f"#{number}  {pitcher}" if number else pitcher

        story.append(Paragraph(display_name, name_style))
        story.append(Paragraph(
            f"{hand}HP  &nbsp;|&nbsp; {len(df_p)} pitches  &nbsp;|&nbsp; {games} games  &nbsp;|&nbsp; {team_name}",
            sub_style))
        story.append(HRFlowable(width="100%", thickness=1.2,
                                color=colors.HexColor("#BE1E2D"), spaceAfter=6))

        # Movement scatter centered
        mvmt_img = RLImage(compact_movement_scatter(df_p), width=4.5*inch, height=3.2*inch)
        story.append(mvmt_img)
        story.append(Spacer(1, 0.1*inch))

        # L/R split tables
        for side_label, side_char in [("vs LHB", "L"), ("vs RHB", "R")]:
            story.append(Paragraph(side_label, side_style))
            tbl = _split_table(df_p, side_char)
            if tbl:
                story.append(tbl)
            else:
                story.append(Paragraph("Insufficient data", sub_style))
            story.append(Spacer(1, 0.05*inch))

    doc.build(story)


def build_championship_hitter_pdf(df, team_name, out_path, roster_numbers=None, min_pitches=1):
    """
    One page per hitter championship scouting report.
    roster_numbers: dict mapping data name "Last, First" -> jersey number string.
    """
    if roster_numbers is None:
        roster_numbers = {}

    doc = SimpleDocTemplate(
        out_path,
        pagesize=letter,
        leftMargin=0.55*inch, rightMargin=0.55*inch,
        topMargin=0.50*inch,  bottomMargin=0.50*inch,
    )

    styles   = getSampleStyleSheet()
    HDR_BG   = colors.HexColor("#1a1a2e")
    ALT_BG   = colors.HexColor("#F5F5F5")
    HDR_TEXT = colors.white

    name_style = ParagraphStyle("CHName", parent=styles["Title"],
                                fontSize=18, spaceAfter=2,
                                textColor=colors.HexColor("#1a1a2e"))
    sub_style  = ParagraphStyle("CHSub",  parent=styles["Normal"],
                                fontSize=9, spaceAfter=4,
                                textColor=colors.HexColor("#555555"))
    sec_style  = ParagraphStyle("CHSec",  parent=styles["Heading2"],
                                fontSize=9, spaceBefore=4, spaceAfter=2,
                                textColor=colors.HexColor("#1a1a2e"))

    def fmt(val, suffix=""):
        return f"{val}{suffix}" if val is not None else "—"

    PITCH_GROUPS = {
        "Fastball":     ["Four-Seam", "Sinker", "Cutter", "Fastball",
                         "FourSeamFastBall", "TwoSeamFastBall"],
        "Breaking Ball":["Slider", "Curveball", "Sweeper", "Slurve",
                         "12-6", "11-5", "KnuckleCurve"],
        "Changeup":     ["Changeup", "Splitter", "ChangeUp", "Split-Finger"],
    }

    def _group_stats(grp):
        """Return (n, swing%, whiff%, chase%, iz_swing%, iz_whiff%, fp_swing%, avg_ev) for a pitch group df."""
        swing_calls = ["StrikeSwinging", "FoulBallNotFieldable", "FoulBallFieldable", "InPlay"]
        n = len(grp)
        if n == 0:
            return ["0", "—", "—", "—", "—", "—", "—", "—"]
        has_pc  = "PitchCall" in grp.columns
        has_loc = "PlateLocSide" in grp.columns and "PlateLocHeight" in grp.columns
        swings = grp["PitchCall"].isin(swing_calls).sum() if has_pc else 0
        whiffs = (grp["PitchCall"] == "StrikeSwinging").sum() if has_pc else 0
        sw_pct = f"{swings/n*100:.1f}%"      if n      else "—"
        wh_pct = f"{whiffs/swings*100:.1f}%" if swings else "—"
        chase = iz_sw = iz_wh = fp_sw = "—"
        if has_pc and has_loc:
            in_zone = (grp["PlateLocSide"].between(-0.7083, 0.7083) &
                       grp["PlateLocHeight"].between(1.5, 3.5))
            loc_ok  = grp["PlateLocSide"].notna() & grp["PlateLocHeight"].notna()
            ooz = grp[~in_zone & loc_ok]
            if len(ooz):
                chase = f"{grp.loc[ooz.index, 'PitchCall'].isin(swing_calls).sum()/len(ooz)*100:.1f}%"
            iz_g = grp[in_zone & loc_ok]
            if len(iz_g):
                iz_swings = iz_g["PitchCall"].isin(swing_calls).sum()
                iz_whiffs = (iz_g["PitchCall"] == "StrikeSwinging").sum()
                iz_sw = f"{iz_swings/len(iz_g)*100:.1f}%"
                iz_wh = f"{iz_whiffs/iz_swings*100:.1f}%" if iz_swings else "—"
        if has_pc and "PitchofPA" in grp.columns:
            fp = grp[pd.to_numeric(grp["PitchofPA"], errors="coerce") == 1]
            if len(fp):
                fp_sw = f"{fp['PitchCall'].isin(swing_calls).sum()/len(fp)*100:.1f}%"
        ev = "—"
        if has_pc and "ExitSpeed" in grp.columns:
            ip = grp[grp["PitchCall"] == "InPlay"]["ExitSpeed"].dropna()
            if len(ip):
                ev = f"{ip.mean():.1f}"
        return [str(n), sw_pct, wh_pct, chase, iz_sw, iz_wh, fp_sw, ev]

    def _hand_split_table(df_b, pitcher_hand):
        """Rows: Fastball / Breaking Ball / Changeup for pitches from pitcher_hand (L or R)."""
        if "PitcherThrows" not in df_b.columns or "PitchType" not in df_b.columns:
            return None
        side_df = df_b[df_b["PitcherThrows"].str.upper().str.startswith(pitcher_hand, na=False)]
        if len(side_df) < 3:
            return None
        rows = [["Pitch Group", "n", "Swing%", "Whiff%", "Chase%", "IZ Sw%", "IZ Whiff%", "FP Sw%", "Avg EV"]]
        for label, types in PITCH_GROUPS.items():
            grp = side_df[side_df["PitchType"].isin(types)]
            rows.append([label] + _group_stats(grp))
        # Overall row
        rows.append(["OVERALL"] + _group_stats(side_df))

        COL_W = [1.20*inch, 0.34*inch, 0.52*inch, 0.52*inch, 0.52*inch, 0.52*inch, 0.65*inch, 0.52*inch, 0.52*inch]
        tbl = Table(rows, colWidths=COL_W, repeatRows=1)
        n_data = len(rows) - 1
        tbl.setStyle(TableStyle([
            ("BACKGROUND",     (0,0),   (-1,0),      HDR_BG),
            ("TEXTCOLOR",      (0,0),   (-1,0),      HDR_TEXT),
            ("FONTNAME",       (0,0),   (-1,0),      "Helvetica-Bold"),
            ("FONTSIZE",       (0,0),   (-1,-1),     7.5),
            ("ROWBACKGROUNDS", (0,1),   (-1,n_data), [colors.white, ALT_BG]),
            ("GRID",           (0,0),   (-1,n_data), 0.35, colors.HexColor("#DDDDDD")),
            ("LINEABOVE",      (0,-1),  (-1,-1),     1.0, colors.HexColor("#555555")),
            ("BACKGROUND",     (0,-1),  (-1,-1),     colors.HexColor("#1e1e2e")),
            ("TEXTCOLOR",      (0,-1),  (-1,-1),     colors.HexColor("#aaaaaa")),
            ("FONTNAME",       (0,-1),  (-1,-1),     "Helvetica-Bold"),
            ("ALIGN",          (0,0),   (-1,-1),     "CENTER"),
            ("ALIGN",          (0,1),   (0,-1),      "LEFT"),
            ("VALIGN",         (0,0),   (-1,-1),     "MIDDLE"),
            ("TOPPADDING",     (0,0),   (-1,-1),     2.5),
            ("BOTTOMPADDING",  (0,0),   (-1,-1),     2.5),
            ("LEFTPADDING",    (0,1),   (0,-1),      5),
        ]))
        return tbl

    # Only include batters on the roster, sorted by pitches seen descending
    if roster_numbers:
        pitch_counts = df.groupby("Batter").size() if "Batter" in df.columns else {}
        batter_order = sorted(
            [b for b in roster_numbers if b in df["Batter"].values],
            key=lambda b: pitch_counts.get(b, 0), reverse=True
        )
    else:
        batter_order = (df.groupby("Batter").size()
                        .sort_values(ascending=False).index.tolist()
                        if "Batter" in df.columns else [])

    story = []
    first = True
    for batter in batter_order:
        df_b = df[df["Batter"] == batter].copy()
        if len(df_b) < min_pitches:
            continue
        if not first:
            story.append(PageBreak())
        first = False

        number = roster_numbers.get(batter, "")
        display_name = f"#{number}  {batter}" if number else batter

        hand  = df_b["BatterSide"].mode()[0] if "BatterSide" in df_b.columns else "?"
        games = df_b["GameID"].nunique()     if "GameID"     in df_b.columns else "?"

        story.append(Paragraph(display_name, name_style))
        story.append(Paragraph(
            f"{hand}HB  &nbsp;|&nbsp; {len(df_b)} pitches  &nbsp;|&nbsp; {games} games  &nbsp;|&nbsp; {team_name}",
            sub_style))
        story.append(HRFlowable(width="100%", thickness=1.2,
                                color=colors.HexColor("#BE1E2D"), spaceAfter=6))

        # Hard contact grid
        hc_buf = hard_contact_grid(df_b)
        if hc_buf:
            story.append(RLImage(hc_buf, width=5.2*inch, height=4.8*inch))
            story.append(Spacer(1, 0.05*inch))

        # vs LHP / vs RHP split tables
        for label, hand_char in [("vs LHP", "L"), ("vs RHP", "R")]:
            story.append(Paragraph(label, sec_style))
            tbl = _hand_split_table(df_b, hand_char)
            if tbl:
                story.append(tbl)
            else:
                story.append(Paragraph("Insufficient data", sub_style))
            story.append(Spacer(1, 0.05*inch))

    doc.build(story)


def build_opponent_team_pdf(df, out_path, exclude_pitcher=None, team_filter=None):
    """Single scouting PDF for an opposing team's pitching staff.

    Each pitcher gets a compact card (3 per page) showing pitch mix,
    usage%, and velocity breakdown.
    """
    if team_filter:
        df = df[df["PitcherTeam"] == team_filter].copy()

    if exclude_pitcher:
        df = df[df["Pitcher"] != exclude_pitcher].copy()

    if df.empty:
        print("No pitchers found after applying filters.")
        return

    game_id   = df["GameID"].iloc[0]   if "GameID"   in df.columns else "Unknown"
    game_date = df["Date"].iloc[0]     if "Date"     in df.columns else "Unknown"
    team_name = df["PitcherTeam"].mode()[0] if "PitcherTeam" in df.columns else "Opponent"

    pitcher_order = (df.groupby("Pitcher").size()
                       .sort_values(ascending=False).index.tolist())

    doc = SimpleDocTemplate(
        out_path,
        pagesize=letter,
        leftMargin=0.55*inch, rightMargin=0.55*inch,
        topMargin=0.55*inch,  bottomMargin=0.55*inch,
    )

    styles = getSampleStyleSheet()
    title_style   = ParagraphStyle("OppTitle",  parent=styles["Title"],
                                    fontSize=14, spaceAfter=2,
                                    textColor=colors.HexColor("#1a1a2e"))
    sub_style     = ParagraphStyle("OppSub",    parent=styles["Normal"],
                                    fontSize=8,  spaceAfter=4,
                                    textColor=colors.HexColor("#555555"))
    pitcher_style = ParagraphStyle("OppPitcher", parent=styles["Normal"],
                                    fontSize=10, fontName="Helvetica-Bold",
                                    textColor=colors.HexColor("#1a1a2e"),
                                    spaceBefore=4, spaceAfter=2)

    story = []

    excluded_note = f"  (excl. {exclude_pitcher})" if exclude_pitcher else ""
    story.append(Paragraph(f"{team_name} — Pitching Staff{excluded_note}", title_style))
    story.append(Paragraph(
        f"{game_date} &nbsp;|&nbsp; Game: {game_id} &nbsp;|&nbsp; {len(pitcher_order)} pitchers",
        sub_style))
    story.append(HRFlowable(width="100%", thickness=1.5,
                             color=colors.HexColor("#1a1a2e"), spaceAfter=8))

    cards_added = 0
    for pitcher in pitcher_order:
        df_p    = df[df["Pitcher"] == pitcher].copy()
        summary = pitcher_summary(df_p)
        if not summary:
            continue

        hand  = df_p["PitcherThrows"].mode()[0] if "PitcherThrows" in df_p.columns else "?"
        total = len(df_p)

        story.append(Paragraph(
            f"{pitcher} &nbsp; {hand}HP &nbsp;|&nbsp; {total} pitches",
            pitcher_style))
        story.append(HRFlowable(width="100%", thickness=0.5,
                                 color=colors.HexColor("#CCCCCC"), spaceAfter=4))

        mvmt_img = RLImage(compact_movement_scatter(df_p), width=4.5*inch, height=2.2*inch)

        w_stats = whiff_rate(df_p)
        stat_rows = [["Pitch", "Use%", "Velo", "Zone%"]]
        for pt, m in sorted(summary.items(), key=lambda x: -x[1]["usage"]):
            zone = w_stats.get(pt, {}).get("in_zone_pct", 0)
            stat_rows.append([pt, f"{m['usage']}%", f"{m['velo']}", f"{zone}%"])

        col_w = [1.2*inch, 0.6*inch, 0.6*inch, 0.65*inch]
        stat_tbl = Table(stat_rows, colWidths=col_w, repeatRows=1)
        stat_tbl.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,0),  colors.HexColor("#1a1a2e")),
            ("TEXTCOLOR",     (0,0), (-1,0),  colors.white),
            ("FONTSIZE",      (0,0), (-1,-1), 7),
            ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
            ("ROWBACKGROUNDS",(0,1), (-1,-1), [colors.white, colors.HexColor("#F5F5F5")]),
            ("GRID",          (0,0), (-1,-1), 0.4, colors.HexColor("#DDDDDD")),
            ("ALIGN",         (0,0), (-1,-1), "CENTER"),
            ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
            ("TOPPADDING",    (0,0), (-1,-1), 2),
            ("BOTTOMPADDING", (0,0), (-1,-1), 2),
        ]))

        card = Table([[stat_tbl, mvmt_img]],
                     colWidths=[3.05*inch, 4.35*inch])
        card.setStyle(TableStyle([
            ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
            ("LEFTPADDING",  (0,0), (-1,-1), 0),
            ("RIGHTPADDING", (0,0), (-1,-1), 4),
            ("TOPPADDING",   (0,0), (-1,-1), 0),
            ("BOTTOMPADDING",(0,0), (-1,-1), 0),
        ]))
        card.setStyle(TableStyle([
            ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
            ("LEFTPADDING",  (0,0), (-1,-1), 4),
            ("RIGHTPADDING", (0,0), (-1,-1), 4),
        ]))
        story.append(card)
        cards_added += 1

        if cards_added % 3 == 0 and pitcher != pitcher_order[-1]:
            story.append(PageBreak())
        else:
            story.append(Spacer(1, 0.18*inch))

    doc.build(story)


# ── Hitter report helpers ──────────────────────────────────────────────────────

def hitter_summary(df_b):
    total_pitches = len(df_b)

    pa_cols = [c for c in ["Inning", "Top/Bottom", "PAofInning"] if c in df_b.columns]
    n_pa = df_b.groupby(pa_cols).ngroups if pa_cols else total_pitches

    k  = int((df_b["KorBB"] == "Strikeout").sum()) if "KorBB" in df_b.columns else 0
    bb = int((df_b["KorBB"] == "Walk").sum())       if "KorBB" in df_b.columns else 0

    in_play = df_b[df_b["PitchCall"] == "InPlay"].copy() if "PitchCall" in df_b.columns else pd.DataFrame()
    ev_vals = in_play["ExitSpeed"].dropna() if "ExitSpeed" in in_play.columns else pd.Series(dtype=float)
    la_vals = in_play["Angle"].dropna()     if "Angle"     in in_play.columns else pd.Series(dtype=float)

    # GB% and FB% from batted ball type
    hit_col = "AutoHitType" if "AutoHitType" in in_play.columns else "TaggedHitType"
    bip = len(in_play)
    gb_pct = fb_pct = None
    if bip and hit_col in in_play.columns:
        gb_pct = round((in_play[hit_col] == "GroundBall").sum() / bip * 100, 1)
        fb_pct = round((in_play[hit_col] == "FlyBall").sum()    / bip * 100, 1)

    # Chase rate + in-zone swing rate
    chase_pct = None
    iz_swing_pct = None
    if "PlateLocSide" in df_b.columns and "PlateLocHeight" in df_b.columns and "PitchCall" in df_b.columns:
        swing_calls = ["StrikeSwinging", "FoulBallNotFieldable", "FoulBallFieldable", "InPlay"]
        in_zone = (
            df_b["PlateLocSide"].between(-0.7083, 0.7083) &
            df_b["PlateLocHeight"].between(1.5, 3.5)
        )
        loc_known = df_b["PlateLocSide"].notna() & df_b["PlateLocHeight"].notna()
        out_of_zone = df_b[~in_zone & loc_known]
        chases = out_of_zone["PitchCall"].isin(swing_calls).sum()
        if len(out_of_zone):
            chase_pct = round(chases / len(out_of_zone) * 100, 1)
        in_zone_pitches = df_b[in_zone & loc_known]
        iz_swings = in_zone_pitches["PitchCall"].isin(swing_calls).sum()
        if len(in_zone_pitches):
            iz_swing_pct = round(iz_swings / len(in_zone_pitches) * 100, 1)

    swings = df_b["PitchCall"].isin(["StrikeSwinging", "FoulBallNotFieldable",
                                      "FoulBallFieldable", "InPlay"]).sum() if "PitchCall" in df_b.columns else 0
    whiffs = (df_b["PitchCall"] == "StrikeSwinging").sum() if "PitchCall" in df_b.columns else 0

    # Pull rate: direction < -15° for RHB, > +15° for LHB
    pull_pct = None
    if bip and "Direction" in in_play.columns and "BatterSide" in in_play.columns:
        dir_vals = in_play["Direction"].dropna()
        side     = in_play["BatterSide"].mode()[0] if len(in_play) else None
        if side and len(dir_vals):
            pulled = (dir_vals < -15).sum() if side == "Right" else (dir_vals > 15).sum()
            pull_pct = round(pulled / len(dir_vals) * 100, 1)

    return {
        "pitches":     total_pitches,
        "pa":          n_pa,
        "k":           k,
        "bb":          bb,
        "k_pct":       round(k  / n_pa * 100, 1) if n_pa else 0,
        "bb_pct":      round(bb / n_pa * 100, 1) if n_pa else 0,
        "in_play":     bip,
        "avg_ev":      round(ev_vals.mean(), 1) if len(ev_vals) else None,
        "max_ev":      round(ev_vals.max(),  1) if len(ev_vals) else None,
        "hard_hit_pct":round((ev_vals >= 95).sum() / len(ev_vals) * 100, 1) if len(ev_vals) else None,
        "avg_la":      round(la_vals.mean(), 1) if len(la_vals) else None,
        "gb_pct":      gb_pct,
        "fb_pct":      fb_pct,
        "chase_pct":   chase_pct,
        "iz_swing_pct": iz_swing_pct,
        "pull_pct":    pull_pct,
        "swing_pct":   round(swings / total_pitches * 100, 1) if total_pitches else 0,
        "whiff_pct":   round(whiffs / swings        * 100, 1) if swings else 0,
    }


def hard_contact_grid(df_b):
    """
    3-row × 2-col grid of strike-zone scatter plots colored by exit velocity.
    Rows: Fastball / Breaking Ball / Changeup
    Cols: vs LHP / vs RHP
    Single shared colorbar on the right.
    """
    _GROUPS = {
        "Fastball":      ["Four-Seam", "Sinker", "Cutter", "Fastball",
                          "FourSeamFastBall", "TwoSeamFastBall"],
        "Breaking Ball": ["Slider", "Curveball", "Sweeper", "Slurve",
                          "12-6", "11-5", "KnuckleCurve"],
        "Changeup":      ["Changeup", "Splitter", "ChangeUp", "Split-Finger"],
    }
    ZONE_X  = 0.7083
    ZONE_ZL, ZONE_ZH = 1.5, 3.5
    XLIM = (-1.8, 1.8)
    ZLIM = (0.8, 4.5)

    has_pc  = "PitchCall"     in df_b.columns
    has_ev  = "ExitSpeed"     in df_b.columns
    has_loc = ("PlateLocSide" in df_b.columns and "PlateLocHeight" in df_b.columns)

    fig, axes = plt.subplots(3, 2, figsize=(5.2, 4.8), facecolor="white")
    fig.subplots_adjust(hspace=0.14, wspace=0.08, right=0.88)

    SWING_CALLS = ["StrikeSwinging", "FoulBallNotFieldable", "FoulBallFieldable", "InPlay"]
    MIN_SW = 1
    X_EDGES = [-1.5, -0.9, -0.3,  0.3,  0.9,  1.5]
    Z_EDGES = [ 1.0,  1.6,  2.2,  2.8,  3.4,  4.0]
    cmap = plt.cm.RdYlGn

    for row_i, (group_label, types) in enumerate(_GROUPS.items()):
        for col_i, (hand_label, hand_char) in enumerate([("vs LHP", "L"), ("vs RHP", "R")]):
            ax = axes[row_i][col_i]
            ax.set_facecolor("#eeeeee")
            ax.set_xlim(-1.6, 1.6)
            ax.set_ylim(0.8, 4.2)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            if has_pc and has_loc:
                cell = df_b[df_b["PlateLocSide"].notna() & df_b["PlateLocHeight"].notna()].copy()
                if "PitcherThrows" in cell.columns:
                    cell = cell[cell["PitcherThrows"].str.upper().str.startswith(hand_char, na=False)]
                if "PitchType" in cell.columns:
                    cell = cell[cell["PitchType"].isin(types)]
                swings = cell[cell["PitchCall"].isin(SWING_CALLS)]
                whiffs = cell[cell["PitchCall"] == "StrikeSwinging"]
            else:
                cell = swings = whiffs = pd.DataFrame()

            for xi in range(5):
                for zi in range(5):
                    x0, x1 = X_EDGES[xi], X_EDGES[xi + 1]
                    z0, z1 = Z_EDGES[zi], Z_EDGES[zi + 1]
                    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
                    in_sw = swings[swings["PlateLocSide"].between(x0, x1) &
                                   swings["PlateLocHeight"].between(z0, z1)]
                    in_wh = whiffs[whiffs["PlateLocSide"].between(x0, x1) &
                                   whiffs["PlateLocHeight"].between(z0, z1)]
                    n_sw, n_wh = len(in_sw), len(in_wh)
                    if n_sw >= MIN_SW:
                        rate = n_wh / n_sw
                        fc = cmap(rate)
                        tc = "white" if (rate > 0.55 or rate < 0.15) else "#222222"
                        ax.add_patch(plt.Rectangle((x0, z0), x1-x0, z1-z0,
                                                   facecolor=fc, edgecolor="white",
                                                   linewidth=0.8, zorder=2))
                        ax.text(cx, cz + 0.06, f"{rate*100:.0f}%",
                                ha="center", va="center", fontsize=6.5,
                                fontweight="bold", color=tc, zorder=4)
                        ax.text(cx, cz - 0.16, f"({n_sw})",
                                ha="center", va="center", fontsize=4.5,
                                color=tc, alpha=0.7, zorder=4)
                    else:
                        ax.add_patch(plt.Rectangle((x0, z0), x1-x0, z1-z0,
                                                   facecolor="#d8d8d8", edgecolor="white",
                                                   linewidth=0.8, zorder=2))
                        if n_sw > 0:
                            ax.text(cx, cz, f"({n_sw})", ha="center", va="center",
                                    fontsize=4.5, color="#aaaaaa", zorder=4)

            ax.add_patch(plt.Rectangle((-ZONE_X, ZONE_ZL), 2*ZONE_X, ZONE_ZH-ZONE_ZL,
                                       fill=False, edgecolor="#111111",
                                       linewidth=2.0, zorder=5))

            if len(swings) == 0:
                ax.text(0, 2.5, "No data", ha="center", va="center",
                        fontsize=7, color="#aaaaaa")
            if row_i == 0:
                ax.set_title(hand_label, fontsize=8, fontweight="bold",
                             pad=5, color="#1a1a2e")
            if col_i == 0:
                ax.set_ylabel(group_label, fontsize=7.5, fontweight="bold",
                              labelpad=4, color="#1a1a2e")
            ax.text(0.03, 0.97, f"n={len(swings)} sw", transform=ax.transAxes,
                    fontsize=5.5, va="top", color="#555555")

    import matplotlib.colors as mcolors
    legend_ax = fig.add_axes([0.90, 0.20, 0.022, 0.60])
    cb = plt.colorbar(plt.cm.ScalarMappable(
        norm=mcolors.Normalize(0, 1), cmap="RdYlGn"),
        cax=legend_ax)
    cb.set_label("Whiff%", fontsize=6, labelpad=3)
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(["0%", "50%", "100%"])
    cb.ax.tick_params(labelsize=5.5)
    cb.ax.tick_params(labelsize=5.5)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def ev_la_scatter(df_b):
    in_play = df_b[df_b["PitchCall"] == "InPlay"].copy() if "PitchCall" in df_b.columns else df_b.copy()
    hit_col = "AutoHitType" if "AutoHitType" in in_play.columns else "TaggedHitType"

    fig, ax = plt.subplots(figsize=(5.0, 3.8), facecolor="white")
    if len(in_play) and "ExitSpeed" in in_play.columns and "Angle" in in_play.columns:
        if hit_col in in_play.columns:
            for ht, grp in in_play.groupby(hit_col):
                clr = HIT_TYPE_COLORS.get(ht, "#CCCCCC")
                ax.scatter(grp["Angle"], grp["ExitSpeed"],
                           color=clr, s=30, alpha=0.8, label=ht, edgecolors="none")
        else:
            ax.scatter(in_play["Angle"], in_play["ExitSpeed"],
                       color="#2A9D8F", s=30, alpha=0.8, edgecolors="none")
        ax.axhline(95, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.axvspan(10, 30, alpha=0.06, color="green")
    ax.set_xlabel("Launch Angle (°)", fontsize=8)
    ax.set_ylabel("Exit Velocity (mph)", fontsize=8)
    ax.set_title("EV vs Launch Angle", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, ncol=2, frameon=False)
    ax.tick_params(labelsize=7)
    ax.grid(linestyle="--", alpha=0.3)
    fig.tight_layout()
    return fig_to_image(fig)


def hit_type_pie(df_b):
    in_play = df_b[df_b["PitchCall"] == "InPlay"].copy() if "PitchCall" in df_b.columns else df_b.copy()
    hit_col = "AutoHitType" if "AutoHitType" in in_play.columns else "TaggedHitType"

    fig, ax = plt.subplots(figsize=(3.5, 3.0), facecolor="white")
    if hit_col in in_play.columns and len(in_play):
        counts = in_play[hit_col].value_counts()
        counts = counts[counts.index != "Undefined"]
        if len(counts):
            clrs = [HIT_TYPE_COLORS.get(ht, "#CCCCCC") for ht in counts.index]
            wedges, _, autotexts = ax.pie(
                counts.values, labels=None, colors=clrs,
                autopct=lambda p: f"{p:.0f}%" if p > 5 else "",
                startangle=90, pctdistance=0.72,
                wedgeprops={"linewidth": 1, "edgecolor": "white"}
            )
            for at in autotexts:
                at.set_fontsize(8)
            ax.legend(wedges, [f"{l} ({v})" for l, v in zip(counts.index, counts.values)],
                      loc="lower center", bbox_to_anchor=(0.5, -0.22),
                      ncol=2, fontsize=7, frameon=False)
    else:
        ax.text(0.5, 0.5, "No contact data", ha="center", va="center", fontsize=9)
    ax.set_title("Batted Ball Distribution", fontsize=10, fontweight="bold", pad=6)
    fig.tight_layout()
    return fig_to_image(fig)


def hitter_zone_chart(df_b):
    fig, ax = plt.subplots(figsize=(3.5, 3.8), facecolor="white")
    zone = plt.Rectangle((-0.7083, 1.5), 1.4167, 2.0,
                         linewidth=2, edgecolor="#333333", facecolor="none")
    ax.add_patch(zone)
    if "PitchCall" in df_b.columns:
        for result, grp in df_b.groupby("PitchCall"):
            clr   = PITCH_RESULT_COLORS_H.get(result, "#CCCCCC")
            label = _RESULT_ABBREV.get(result, result[:7])
            ax.scatter(grp["PlateLocSide"], grp["PlateLocHeight"],
                       color=clr, s=14, alpha=0.65, label=label, edgecolors="none")
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(0.5, 5.0)
    ax.set_xlabel("Plate Side (ft)", fontsize=8)
    ax.set_ylabel("Height (ft)", fontsize=8)
    ax.set_title("Pitches Seen", fontsize=10, fontweight="bold")
    ax.legend(fontsize=6, ncol=2, frameon=False, loc="upper right")
    ax.tick_params(labelsize=7)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    return fig_to_image(fig)


def ev_by_pitch_type_bar(df_b):
    in_play = df_b[df_b["PitchCall"] == "InPlay"].copy() if "PitchCall" in df_b.columns else df_b.copy()

    fig, ax = plt.subplots(figsize=(4.0, 2.8), facecolor="white")
    if "PitchType" in in_play.columns and "ExitSpeed" in in_play.columns and len(in_play):
        stats = (in_play.groupby("PitchType")["ExitSpeed"]
                 .agg(["mean", "count"])
                 .rename(columns={"mean": "avg_ev", "count": "n"})
                 .query("n >= 2 and index != 'Undefined'")
                 .sort_values("avg_ev", ascending=True))
        if len(stats):
            clrs = [PITCH_COLORS.get(pt, "#CCCCCC") for pt in stats.index]
            bars = ax.barh(stats.index, stats["avg_ev"], color=clrs, edgecolor="white", height=0.55)
            for bar, (pt, row) in zip(bars, stats.iterrows()):
                ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                        f"{row['avg_ev']:.1f} ({int(row['n'])})", va="center", fontsize=7)
            ax.axvline(90, color="gray", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_xlabel("Avg Exit Velo (mph)", fontsize=8)
    ax.set_title("Exit Velo by Pitch Type Faced", fontsize=10, fontweight="bold")
    ax.tick_params(labelsize=8)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    fig.tight_layout()
    return fig_to_image(fig)


def best_worst_batted_balls(df_b, n=3):
    in_play = df_b[df_b["PitchCall"] == "InPlay"].copy() if "PitchCall" in df_b.columns else df_b.copy()
    valid   = in_play.dropna(subset=["ExitSpeed"])
    if len(valid) < 2:
        return None
    sorted_bip = valid.sort_values("ExitSpeed", ascending=False).reset_index(drop=True)
    return {
        "top":    sorted_bip.head(n),
        "bottom": sorted_bip.tail(n).sort_values("ExitSpeed"),
    }


def _bip_film_row(row, rank_label, show_game=False):
    def safe(col, cast=str):
        val = row.get(col)
        try:
            return str(cast(float(val))) if pd.notna(val) else "?"
        except (TypeError, ValueError):
            return str(val) if val else "?"

    half    = str(row.get("Top/Bottom", "?")).strip()
    half    = "Top" if half.lower().startswith("t") else "Bot"
    inn     = safe("Inning", int)
    outs    = safe("Outs",   int)
    balls   = safe("Balls",  int)
    strikes = safe("Strikes",int)
    ev      = f"{float(row['ExitSpeed']):.1f}" if pd.notna(row.get("ExitSpeed")) else "-"
    la      = f"{float(row['Angle']):.1f}°"    if pd.notna(row.get("Angle"))     else "-"
    hit_col = "AutoHitType" if "AutoHitType" in row.index else "TaggedHitType"
    ht      = str(row.get(hit_col, "?"))
    pitcher = str(row.get("Pitcher", "?"))
    result  = str(row.get("PlayResult", row.get("PitchCall", "?")))
    base = [rank_label, ev, la, ht, f"{half} {inn}", outs, f"{balls}-{strikes}", pitcher, result]
    if show_game:
        base.insert(1, _game_label(row))
    return base


def build_hitter_pdf(df_batter, batter_name, game_id, game_date, out_path):
    doc = SimpleDocTemplate(
        out_path,
        pagesize=letter,
        leftMargin=0.55*inch, rightMargin=0.55*inch,
        topMargin=0.55*inch,  bottomMargin=0.55*inch,
    )

    styles      = getSampleStyleSheet()
    title_style = ParagraphStyle("HTitle", parent=styles["Title"],
                                  fontSize=16, spaceAfter=2,
                                  textColor=colors.HexColor("#1a1a2e"))
    sub_style   = ParagraphStyle("HSub",   parent=styles["Normal"],
                                  fontSize=9,  spaceAfter=4,
                                  textColor=colors.HexColor("#555555"))
    head_style  = ParagraphStyle("HHead",  parent=styles["Heading2"],
                                  fontSize=11, spaceAfter=4,
                                  textColor=colors.HexColor("#1a1a2e"), spaceBefore=8)

    story = []

    # ── Header ────────────────────────────────────────────────────────────────
    story.append(Paragraph(batter_name, title_style))
    hand = df_batter["BatterSide"].mode()[0] if "BatterSide" in df_batter.columns else "?"
    team = df_batter["BatterTeam"].mode()[0] if "BatterTeam" in df_batter.columns else "?"
    total = len(df_batter)
    story.append(Paragraph(
        f"{team} &nbsp;|&nbsp; {hand}HB &nbsp;|&nbsp; {game_date} &nbsp;|&nbsp; "
        f"Game: {game_id} &nbsp;|&nbsp; {total} pitches seen",
        sub_style))
    story.append(HRFlowable(width="100%", thickness=1,
                             color=colors.HexColor("#CCCCCC"), spaceAfter=6))

    if total < 2:
        story.append(Paragraph("Not enough data to generate report.", styles["Normal"]))
        doc.build(story)
        return

    stats = hitter_summary(df_batter)

    def fmt(val, suffix=""):
        return f"{val}{suffix}" if val is not None else "—"

    # ── Key stats table ────────────────────────────────────────────────────────
    story.append(Paragraph("Plate Appearance Summary", head_style))

    stat_header = ["PA", "Pitches", "K%", "BB%", "Swing%", "Whiff%", "Chase%",
                   "IZ Sw%", "Avg EV", "Max EV", "Hard Hit%", "GB%", "FB%", "Pull%", "Avg LA"]
    stat_row = [
        str(stats["pa"]),
        str(stats["pitches"]),
        fmt(stats["k_pct"],        "%"),
        fmt(stats["bb_pct"],       "%"),
        fmt(stats["swing_pct"],    "%"),
        fmt(stats["whiff_pct"],    "%"),
        fmt(stats["chase_pct"],    "%"),
        fmt(stats["iz_swing_pct"], "%"),
        fmt(stats["avg_ev"]),
        fmt(stats["max_ev"]),
        fmt(stats["hard_hit_pct"], "%"),
        fmt(stats["gb_pct"],       "%"),
        fmt(stats["fb_pct"],       "%"),
        fmt(stats["pull_pct"],     "%"),
        fmt(stats["avg_la"],       "°"),
    ]

    col_w_stats = [0.46*inch] * len(stat_header)
    st = Table([stat_header, stat_row], colWidths=col_w_stats, repeatRows=1)
    st.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0),  colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR",     (0,0), (-1,0),  colors.white),
        ("FONTSIZE",      (0,0), (-1,-1), 7),
        ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
        ("BACKGROUND",    (0,1), (-1,1),  colors.HexColor("#F5F5F5")),
        ("GRID",          (0,0), (-1,-1), 0.4, colors.HexColor("#DDDDDD")),
        ("ALIGN",         (0,0), (-1,-1), "CENTER"),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING",    (0,0), (-1,-1), 4),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4),
    ]))
    story.append(st)
    story.append(Spacer(1, 0.1*inch))

    # ── EV/LA scatter + hit type pie ──────────────────────────────────────────
    story.append(Paragraph("Contact Quality", head_style))

    ev_img  = RLImage(ev_la_scatter(df_batter),  width=3.8*inch, height=2.9*inch)
    pie_img = RLImage(hit_type_pie(df_batter),   width=2.7*inch, height=2.6*inch)

    tbl = Table([[ev_img, pie_img]], colWidths=[4.0*inch, 3.0*inch])
    tbl.setStyle(TableStyle([
        ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
        ("LEFTPADDING",  (0,0), (-1,-1), 4),
        ("RIGHTPADDING", (0,0), (-1,-1), 4),
    ]))
    story.append(tbl)

    # ════════════════════════════ PAGE 2 ════════════════════════════════════════
    story.append(PageBreak())

    # ── Zone chart + EV by pitch type ─────────────────────────────────────────
    story.append(Paragraph("Pitch Location &amp; Contact by Pitch Type", head_style))

    zone_img  = RLImage(hitter_zone_chart(df_batter),    width=3.5*inch, height=3.8*inch)
    ev_pt_img = RLImage(ev_by_pitch_type_bar(df_batter), width=3.5*inch, height=2.8*inch)

    row2 = Table([[zone_img, ev_pt_img]], colWidths=[3.7*inch, 3.6*inch])
    row2.setStyle(TableStyle([
        ("VALIGN",       (0,0), (-1,-1), "TOP"),
        ("LEFTPADDING",  (0,0), (-1,-1), 4),
        ("RIGHTPADDING", (0,0), (-1,-1), 4),
    ]))
    story.append(row2)
    story.append(Spacer(1, 0.15*inch))

    # ── Film Finder ───────────────────────────────────────────────────────────
    story.append(Paragraph("Film Finder — Best &amp; Worst Batted Balls by EV", head_style))

    bw = best_worst_batted_balls(df_batter)
    if bw:
        show_game = str(game_id).lower() in ("season", "season long")
        if show_game:
            film_header = ["", "Game", "EV", "LA", "Type", "Inning", "Outs", "Count", "Pitcher", "Result"]
            film_col_w  = [0.46*inch, 0.50*inch, 0.52*inch, 0.52*inch, 0.72*inch,
                           0.55*inch, 0.40*inch, 0.50*inch, 1.10*inch, 0.93*inch]
        else:
            film_header = ["", "EV", "LA", "Type", "Inning", "Outs", "Count", "Pitcher", "Result"]
            film_col_w  = [0.46*inch, 0.52*inch, 0.52*inch, 0.80*inch,
                           0.60*inch, 0.40*inch, 0.50*inch, 1.30*inch, 1.10*inch]

        film_rows = [film_header]
        n_top = len(bw["top"])
        for i, (_, row) in enumerate(bw["top"].iterrows()):
            r = _bip_film_row(row, f"▲ {i+1}", show_game=show_game)
            r[-1] = _abbrev_result(r[-1])
            film_rows.append(r)
        for i, (_, row) in enumerate(bw["bottom"].iterrows()):
            r = _bip_film_row(row, f"▼ {i+1}", show_game=show_game)
            r[-1] = _abbrev_result(r[-1])
            film_rows.append(r)

        top_bg = [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#D4EDDA"))
                  for r in range(1, n_top + 1)]
        bot_bg = [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#F8D7DA"))
                  for r in range(n_top + 1, len(film_rows))]

        ft = Table(film_rows, colWidths=film_col_w, repeatRows=1)
        ft.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,0),  colors.HexColor("#1a1a2e")),
            ("TEXTCOLOR",     (0,0), (-1,0),  colors.white),
            ("FONTSIZE",      (0,0), (-1,-1), 7.5),
            ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
            ("FONTNAME",      (0,0), (0,-1),  "Helvetica-Bold"),
            ("GRID",          (0,0), (-1,-1), 0.4, colors.HexColor("#CCCCCC")),
            ("ALIGN",         (0,0), (-1,-1), "CENTER"),
            ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
            ("TOPPADDING",    (0,0), (-1,-1), 3),
            ("BOTTOMPADDING", (0,0), (-1,-1), 3),
            ("LINEABOVE",     (0, n_top+1), (-1, n_top+1), 1.2, colors.HexColor("#999999")),
            *top_bg,
            *bot_bg,
        ]))
        story.append(ft)
    else:
        story.append(Paragraph("No batted ball data available.", styles["Normal"]))

    doc.build(story)


# ── Team Hitting Scouting Report ───────────────────────────────────────────────

PITCH_CATEGORIES = {
    "Fastball": {"Four-Seam", "Sinker", "Cutter"},
    "Breaking": {"Slider", "Slurve", "Curveball"},
    "Offspeed": {"Changeup", "Splitter"},
}
_SWING_CALLS = {"StrikeSwinging", "FoulBallNotFieldable", "FoulBallFieldable", "InPlay"}
_WHIFF_CALLS = {"StrikeSwinging"}
_MIN_PITCHES = 5   # minimum pitches in category to show a stat


def _hitting_scouting_stats(df_batter: pd.DataFrame) -> dict:
    """Return chase%, iz_whiff%, whiff% for overall + each pitch category."""
    result = {}

    def _zone(sub):
        if "PlateLocSide" not in sub.columns or "PlateLocHeight" not in sub.columns:
            return pd.Series([None] * len(sub), index=sub.index)
        side = pd.to_numeric(sub["PlateLocSide"],   errors="coerce")
        ht   = pd.to_numeric(sub["PlateLocHeight"], errors="coerce")
        return side.between(-0.7083, 0.7083) & ht.between(1.5, 3.5)

    def _stats(sub):
        if len(sub) < _MIN_PITCHES:
            return {"chase": None, "iz_whiff": None, "whiff": None, "n": len(sub)}
        calls = sub["PitchCall"].astype(str) if "PitchCall" in sub.columns else pd.Series([""] * len(sub))
        in_z  = _zone(sub)

        # Whiff rate: whiffs / swings (all pitches)
        swings = calls.isin(_SWING_CALLS).sum()
        whiffs = calls.isin(_WHIFF_CALLS).sum()
        whiff  = round(whiffs / swings * 100, 1) if swings else None

        # Chase: swings on pitches outside zone / pitches outside zone
        out_mask = in_z == False
        out_pitches = out_mask.sum()
        out_swings  = (out_mask & calls.isin(_SWING_CALLS)).sum()
        chase = round(out_swings / out_pitches * 100, 1) if out_pitches >= _MIN_PITCHES else None

        # In-zone whiff: whiffs on pitches inside zone / swings on pitches inside zone
        in_mask = in_z == True
        iz_swings = (in_mask & calls.isin(_SWING_CALLS)).sum()
        iz_whiffs = (in_mask & calls.isin(_WHIFF_CALLS)).sum()
        iz_whiff  = round(iz_whiffs / iz_swings * 100, 1) if iz_swings >= _MIN_PITCHES else None

        return {"chase": chase, "iz_whiff": iz_whiff, "whiff": whiff, "n": len(sub)}

    result["Overall"] = _stats(df_batter)
    for cat, types in PITCH_CATEGORIES.items():
        sub = df_batter[df_batter["PitchType"].isin(types)] if "PitchType" in df_batter.columns else df_batter.iloc[0:0]
        result[cat] = _stats(sub)

    return result


def build_team_hitting_scouting_pdf(df: pd.DataFrame, out_path: str,
                                     team_label: str = "", game_label: str = "") -> None:
    """PDF scouting report: one row per opposing hitter, stats by pitch category."""
    from reportlab.lib.pagesizes import landscape

    NAVY  = colors.HexColor("#0a1628")
    GOLD  = colors.HexColor("#c9a84c")
    LIGHT = colors.HexColor("#f5f5f5")
    WHITE = colors.white
    GRAY  = colors.HexColor("#666666")
    RED   = colors.HexColor("#e84355")
    GREEN = colors.HexColor("#2e7d32")

    PAGE  = landscape(letter)
    LM = RM = 0.4 * inch
    TM = BM = 0.4 * inch
    W = PAGE[0] - LM - RM   # ~10.2 inch

    doc = SimpleDocTemplate(out_path, pagesize=PAGE,
                            leftMargin=LM, rightMargin=RM,
                            topMargin=TM, bottomMargin=BM)

    hdr_name = ParagraphStyle("hn", fontName="Helvetica-Bold", fontSize=20,
                               textColor=WHITE, alignment=TA_CENTER, spaceAfter=2)
    hdr_sub  = ParagraphStyle("hs", fontName="Helvetica",      fontSize=10,
                               textColor=GOLD,  alignment=TA_CENTER)

    def section_hdr(text, width=W):
        t = Table([[Paragraph(text, ParagraphStyle("sh", fontName="Helvetica-Bold",
                    fontSize=9, textColor=WHITE, alignment=TA_CENTER))]],
                  colWidths=[width])
        t.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,-1), NAVY),
            ("TOPPADDING",    (0,0), (-1,-1), 3),
            ("BOTTOMPADDING", (0,0), (-1,-1), 3),
        ]))
        return t

    # ── Compute stats per batter ───────────────────────────────────────────────
    from ask_report import merge_by_last_name

    numbers = _load_numbers()
    raw_batters = sorted(df["Batter"].dropna().unique().tolist())
    display_list, variants_map = merge_by_last_name(raw_batters)

    rows_data = []
    for batter in display_list:
        grp   = df[df["Batter"].isin(variants_map[batter])]
        stats = _hitting_scouting_stats(grp)
        num   = _player_number(batter, numbers)
        n_pitches = len(grp)
        base  = f"#{num}  {batter}" if num else batter
        label = f"{base}  ({n_pitches})"
        rows_data.append((label, stats))

    rows_data.sort(key=lambda x: x[0].split(",")[0].lstrip("#0123456789 "))

    # ── Build table ────────────────────────────────────────────────────────────
    CATS  = ["Overall", "Fastball", "Breaking", "Offspeed"]
    STATS = ["Chase%", "IZ Whiff%", "Whiff%"]

    # Header rows (2-row spanning header)
    cat_cw   = [W * 0.185]                          # Batter name col
    stat_cw  = [(W - cat_cw[0]) / (len(CATS) * 3)] * (len(CATS) * 3)
    col_widths = cat_cw + stat_cw

    header1 = [""] + [Paragraph(f"<b>{c}</b>",
                ParagraphStyle("ch", fontName="Helvetica-Bold", fontSize=8,
                               textColor=WHITE, alignment=TA_CENTER))
               for c in CATS for _ in STATS]

    header2 = [Paragraph("<b>Batter</b>",
                ParagraphStyle("bh", fontName="Helvetica-Bold", fontSize=7,
                               textColor=WHITE, alignment=TA_LEFT))] + \
              [Paragraph(f"<b>{s}</b>",
                ParagraphStyle("sh2", fontName="Helvetica-Bold", fontSize=7,
                               textColor=colors.HexColor("#cccccc"), alignment=TA_CENTER))
               for _ in CATS for s in STATS]

    def fmt_stat(val):
        if val is None:
            return "—"
        return f"{val:.1f}%"

    def pct_color(val, stat_key):
        """Return cell background based on good/bad thresholds."""
        if val is None:
            return None
        if stat_key == "Chase%":
            # High chase = good for pitcher, bad for hitter → red high, green low
            if val >= 35: return colors.HexColor("#fde8ea")
            if val <= 20: return colors.HexColor("#e8f5e9")
        elif stat_key in ("IZ Whiff%", "Whiff%"):
            # High whiff = bad for hitter → red high, green low
            if val >= 30: return colors.HexColor("#fde8ea")
            if val <= 10: return colors.HexColor("#e8f5e9")
        return None

    tbl_rows = [header1, header2]
    cell_styles = []

    for ri, (batter, stats) in enumerate(rows_data):
        row = [Paragraph(batter, ParagraphStyle("bn", fontName="Helvetica-Bold",
                          fontSize=8, textColor=NAVY, alignment=TA_LEFT))]
        col_idx = 1
        for cat in CATS:
            s = stats.get(cat, {})
            for skey in STATS:
                val = s.get(skey.replace("%","").replace(" ","_").lower()
                               .replace("iz_whiff", "iz_whiff")
                               .replace("chase", "chase")
                               .replace("whiff", "whiff"))
                # map stat label → dict key
                _key_map = {"Chase%": "chase", "IZ Whiff%": "iz_whiff", "Whiff%": "whiff"}
                val = s.get(_key_map[skey])
                row.append(fmt_stat(val))
                bg = pct_color(val, skey)
                if bg:
                    actual_row = ri + 2  # +2 for two header rows
                    cell_styles.append(("BACKGROUND", (col_idx, actual_row),
                                        (col_idx, actual_row), bg))
                col_idx += 1
        tbl_rows.append(row)

    tbl = Table(tbl_rows, colWidths=col_widths, repeatRows=2)

    base_style = [
        # Header row 1 backgrounds
        ("BACKGROUND",    (0, 0), (-1,  0), NAVY),
        ("BACKGROUND",    (0, 1), (-1,  1), colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR",     (0, 0), (-1,  1), WHITE),
        # Category span backgrounds (alternating shades)
        ("BACKGROUND",    (1,  0), (3,  0), NAVY),
        ("BACKGROUND",    (4,  0), (6,  0), colors.HexColor("#12204a")),
        ("BACKGROUND",    (7,  0), (9,  0), NAVY),
        ("BACKGROUND",    (10, 0), (12, 0), colors.HexColor("#12204a")),
        # Data rows
        ("ROWBACKGROUNDS", (0, 2), (-1, -1), [WHITE, LIGHT]),
        ("TEXTCOLOR",      (0, 2), (-1, -1), NAVY),
        ("FONTNAME",       (0, 2), (-1, -1), "Helvetica"),
        ("FONTSIZE",       (0, 2), (-1, -1), 8),
        # Grid
        ("GRID",           (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
        ("LINEBELOW",      (0, 1), (-1, 1),  1.2, NAVY),
        # Vertical separators between categories
        ("LINEAFTER",      (0,  0), (0,  -1), 1.2, NAVY),
        ("LINEAFTER",      (3,  0), (3,  -1), 1.0, colors.HexColor("#aaaaaa")),
        ("LINEAFTER",      (6,  0), (6,  -1), 1.0, colors.HexColor("#aaaaaa")),
        ("LINEAFTER",      (9,  0), (9,  -1), 1.0, colors.HexColor("#aaaaaa")),
        # Span header row 1 cells across 3 cols each
        ("SPAN",           (1,  0), (3,  0)),
        ("SPAN",           (4,  0), (6,  0)),
        ("SPAN",           (7,  0), (9,  0)),
        ("SPAN",           (10, 0), (12, 0)),
        # Padding
        ("TOPPADDING",     (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING",  (0, 0), (-1, -1), 3),
        ("LEFTPADDING",    (0, 0), (-1, -1), 4),
        ("RIGHTPADDING",   (0, 0), (-1, -1), 4),
        ("ALIGN",          (1, 0), (-1, -1), "CENTER"),
        ("VALIGN",         (0, 0), (-1, -1), "MIDDLE"),
    ]
    tbl.setStyle(TableStyle(base_style + cell_styles))

    # ── Story ──────────────────────────────────────────────────────────────────
    story = []

    banner = Table(
        [[Paragraph(f"{team_label} — Hitting Scouting Report", hdr_name)],
         [Paragraph(game_label or "Season Long", hdr_sub)]],
        colWidths=[W],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), NAVY),
        ("TOPPADDING",    (0,0), (-1,-1), 10),
        ("BOTTOMPADDING", (0,0), (-1,-1), 10),
    ]))
    story.append(banner)
    story.append(Spacer(1, 0.1 * inch))

    # Legend
    legend_style = ParagraphStyle("leg", fontName="Helvetica", fontSize=7,
                                   textColor=GRAY, alignment=TA_LEFT)
    story.append(Paragraph(
        "Chase% = swings on pitches outside zone / pitches outside zone  ·  "
        "IZ Whiff% = whiffs on in-zone swings / in-zone swings  ·  "
        "Whiff% = whiffs / all swings  ·  "
        "<font color='#e84355'>■</font> high (bad) &nbsp; "
        "<font color='#2e7d32'>■</font> low (good)  ·  "
        f"Min {_MIN_PITCHES} pitches to show stat",
        legend_style,
    ))
    story.append(Spacer(1, 0.06 * inch))
    story.append(tbl)
    story.append(Spacer(1, 0.08 * inch))
    story.append(Paragraph(
        "Fastball: Four-Seam, Sinker, Cutter  ·  Breaking: Slider, Slurve, Curveball  ·  Offspeed: Changeup, Splitter",
        legend_style,
    ))

    doc.build(story)


# ── Season accumulator ─────────────────────────────────────────────────────────

def update_season(df, season_path):
    if os.path.exists(season_path):
        existing = pd.read_csv(season_path, low_memory=False)
        # Avoid dupes by GameID + PitchUID if available
        if "PitchUID" in existing.columns and "PitchUID" in df.columns:
            new_rows = df[~df["PitchUID"].isin(existing["PitchUID"])]
        else:
            new_rows = df
        combined = pd.concat([existing, new_rows], ignore_index=True)
    else:
        combined = df.copy()
    combined.to_csv(season_path, index=False)
    return combined


# ── Main orchestration ─────────────────────────────────────────────────────────

def process_csv(csv_path, reports_dir, season_path):
    df = load_csv(csv_path)

    game_id   = df["GameID"].iloc[0]   if "GameID"   in df.columns else os.path.basename(csv_path)
    game_date = df["Date"].iloc[0]     if "Date"     in df.columns else "Unknown"

    update_season(df, season_path)

    os.makedirs(reports_dir, exist_ok=True)
    game_folder = os.path.join(reports_dir, game_id)
    os.makedirs(game_folder, exist_ok=True)

    pitchers = df["Pitcher"].dropna().unique()
    generated = []

    for pitcher in pitchers:
        df_p = df[df["Pitcher"] == pitcher].copy()
        safe_name = pitcher.replace(",", "").replace(" ", "_")
        out_pdf   = os.path.join(game_folder, f"{safe_name}.pdf")

        print(f"  Generating: {pitcher} ({len(df_p)} pitches)...")
        build_pdf(df_p, pitcher, game_id, game_date, out_pdf)
        generated.append(out_pdf)

    return generated


def main():
    parser = argparse.ArgumentParser(description="Generate pitching reports from Trackman CSVs")
    parser.add_argument("--csv-dir",          default=CSV_DIR,     help="Folder containing game CSVs")
    parser.add_argument("--reports-dir",      default=REPORTS_DIR, help="Where to save PDF reports")
    parser.add_argument("--season-file",      default=SEASON_FILE, help="Path to season accumulator CSV")
    parser.add_argument("--all",              action="store_true",  help="Reprocess all CSVs, not just new ones")
    parser.add_argument("--file",             default=None,         help="Process a single specific CSV file")
    parser.add_argument("--opponent-report",  default=None,         metavar="CSV_FILE",
                        help="Generate a team scouting PDF for all opposing pitchers in a CSV")
    parser.add_argument("--exclude-pitcher",  default=None,         metavar="NAME",
                        help="Pitcher name to exclude from --opponent-report (e.g. 'Last, First')")
    parser.add_argument("--team",             default=None,         metavar="TEAM_NAME",
                        help="Filter to a specific team for --opponent-report")
    args = parser.parse_args()

    if args.opponent_report:
        df = load_csv(args.opponent_report)
        team_label = (args.team or
                      (df["PitcherTeam"].mode()[0] if "PitcherTeam" in df.columns else "opponent"))
        game_id = df["GameID"].iloc[0] if "GameID" in df.columns else "game"
        safe_team = team_label.replace(" ", "_")
        os.makedirs(args.reports_dir, exist_ok=True)
        out_pdf = os.path.join(args.reports_dir, f"{safe_team}_pitching_{game_id}.pdf")
        print(f"Building opponent team report -> {out_pdf}")
        build_opponent_team_pdf(df, out_pdf,
                                exclude_pitcher=args.exclude_pitcher,
                                team_filter=args.team)
        print("Done.")
        return

    log_path = PROCESSED_LOG
    processed = set()
    if os.path.exists(log_path) and not args.all:
        with open(log_path) as f:
            processed = set(json.load(f))

    if args.file:
        csv_files = [args.file]
    else:
        csv_files = glob.glob(os.path.join(args.csv_dir, "**", "*.csv"), recursive=True) \
                    + glob.glob(os.path.join(args.csv_dir, "*.csv"))

    new_files = [f for f in csv_files if os.path.abspath(f) not in processed]

    if not new_files:
        print("No new CSVs to process.")
        return

    print(f"Processing {len(new_files)} new CSV(s)...\n")
    for csv_path in new_files:
        print(f"Game: {os.path.basename(csv_path)}")
        try:
            generated = process_csv(csv_path, args.reports_dir, args.season_file)
            print(f"  -> {len(generated)} reports written to {args.reports_dir}\n")
            processed.add(os.path.abspath(csv_path))
        except Exception as e:
            print(f"  ERROR: {e}\n")

    with open(log_path, "w") as f:
        json.dump(list(processed), f, indent=2)

    print("Done.")


if __name__ == "__main__":
    main()
