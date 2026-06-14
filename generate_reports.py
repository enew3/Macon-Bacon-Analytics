"""
Baseball Pitching Report Generator
Processes Trackman CSVs and generates per-pitcher PDF reports.
Run this after syncing new CSVs from FTP.
"""

import os
import sys
import json
import glob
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
    "Slider":    {"velo": 82.0, "ivb":  -2.0, "hb":   8.0, "vaa": -3.5},
    "Curveball": {"velo": 75.0, "ivb": -10.0, "hb":   6.0, "vaa": -2.5},
    "Changeup":  {"velo": 83.0, "ivb":   9.0, "hb": -11.0, "vaa": -5.5},
    "Splitter":  {"velo": 84.0, "ivb":   4.0, "hb":  -8.0, "vaa": -5.5},
}
DEFAULT_BASELINE = {"velo": 87.0, "ivb": 8.0, "hb": -5.0, "vaa": -5.0}

# Pitch type colour palette
PITCH_COLORS = {
    "Four-Seam": "#E63946",
    "Sinker":    "#F4A261",
    "Cutter":    "#E9C46A",
    "Slider":    "#2A9D8F",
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
    velo_z = (row.get("velo", bl["velo"]) - bl["velo"]) / 2.5
    ivb_z  = (abs(row.get("ivb",  bl["ivb"]))  - abs(bl["ivb"]))  / 2.5
    hb_z   = (abs(row.get("hb",   bl["hb"]))   - abs(bl["hb"]))   / 2.0
    vaa_z  = (abs(row.get("vaa",  bl["vaa"]))  - abs(bl["vaa"]))  / 0.8

    # Weighted sum → scale to 100 baseline
    raw = (0.40 * velo_z + 0.30 * ivb_z + 0.20 * hb_z + 0.10 * vaa_z)
    return round(100 + raw * 15, 1)


# ── Data helpers ───────────────────────────────────────────────────────────────

# Minimum expected velocity gap (mph) between a pitcher's fastest pitch and any
# off-speed pitch. A Changeup or Splitter closer than this to the pitcher's own
# fastest group is almost certainly mislabelled. Tune if needed.
_OFFSPEED_MIN_SEP = 5.0
_OFFSPEED_TYPES   = {"Changeup", "Splitter"}


def sanitize_pitch_types(df):
    """
    Per-pitcher, pitch-by-pitch velocity sanity check for off-speed labels.

    For every pitch tagged Changeup or Splitter: if its velocity is within
    _OFFSPEED_MIN_SEP mph of the pitcher's own fastest pitch-type median,
    reclassify it as that faster type. Everything is relative to the
    individual pitcher — no global velocity thresholds are used.
    """
    frames     = []
    n_fixed    = 0

    for pitcher, grp in df.groupby("Pitcher"):
        grp = grp.copy()

        # Fastest pitch-type by median velo for this pitcher
        type_meds = (
            grp[grp["PitchType"] != "Undefined"]
            .groupby("PitchType")["RelSpeed"]
            .median()
            .dropna()
        )
        if type_meds.empty:
            frames.append(grp)
            continue

        top_type = type_meds.idxmax()
        top_med  = type_meds.max()

        for pt in _OFFSPEED_TYPES:
            mask = grp["PitchType"] == pt
            if not mask.any():
                continue
            for idx in grp.index[mask]:
                v = grp.at[idx, "RelSpeed"]
                if pd.isna(v):
                    continue
                if top_med - v < _OFFSPEED_MIN_SEP:
                    grp.at[idx, "PitchType"] = top_type
                    n_fixed += 1

        frames.append(grp)

    if n_fixed:
        print(f"  [sanitize] Reclassified {n_fixed} pitch(es) whose velo was too close "
              f"to the pitcher's fastball (gap < {_OFFSPEED_MIN_SEP} mph).")

    return pd.concat(frames, ignore_index=True) if frames else df


def load_csv(path):
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    # Normalize name columns: "Grine , Jackson" → "Grine, Jackson"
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
    df = sanitize_pitch_types(df)
    return df


def pitcher_summary(df_p):
    """Return per-pitch-type summary dict for a pitcher's dataframe."""
    results = {}
    for pt, grp in df_p.groupby("PitchType"):
        if pt == "Undefined" or len(grp) < 1:
            continue
        row = {
            "count":  len(grp),
            "usage":  round(len(grp) / len(df_p) * 100, 1),
            "velo":   round(grp["RelSpeed"].dropna().mean(), 1),
            "max_velo": round(grp["RelSpeed"].dropna().max(), 1),
            "ivb":    round(grp["InducedVertBreak"].dropna().mean(), 1),
            "hb":     round(grp["HorzBreak"].dropna().mean(), 1),
            "spin":   round(grp["SpinRate"].dropna().mean(), 0),
            "ext":    round(grp["Extension"].dropna().mean(), 2),
            "vaa":    round(grp["VertApprAngle"].dropna().mean(), 1),
            "rel_h":  round(grp["RelHeight"].dropna().mean(), 2),
            "rel_s":  round(grp["RelSide"].dropna().mean(), 2),
        }
        row["stuff_plus"] = compute_stuff_plus(row, pt)
        results[pt] = row
    return results


def whiff_rate(df_p):
    """Swinging-strike rate, CSW%, and In-Zone% by pitch type.

    CSW (Called Strike + Whiff) = (called strikes + swinging strikes) / total pitches.
    In-Zone% = pitches landing in the strike zone / total pitches.
    """
    zone_side_lo, zone_side_hi   = -0.7083, 0.7083
    zone_ht_lo,   zone_ht_hi     =  1.5,    3.5

    out = {}
    for pt, grp in df_p.groupby("PitchType"):
        total  = len(grp)
        swings = grp["PitchCall"].isin(["StrikeSwinging", "FoulBallNotFieldable",
                                         "FoulBallFieldable", "InPlay"]).sum()
        whiffs = (grp["PitchCall"] == "StrikeSwinging").sum()
        csw    = (grp["PitchCall"].isin(["StrikeSwinging", "StrikeCalled"])).sum()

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

def build_pdf(df_pitcher, pitcher_name, game_id, game_date, out_path):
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

    header = ["Pitch", "Count", "Usage%", "Velo", "Max Velo", "IVB", "HB",
              "Spin", "Ext", "VAA", "Whiff%", "CSW%", "Zone%", "Stuff+"]
    rows = [header]
    for pt, m in sorted(summary.items(), key=lambda x: -x[1]["count"]):
        w = whiffs.get(pt, {})
        rows.append([
            pt,
            str(m["count"]),
            f"{m['usage']}%",
            f"{m['velo']}",
            f"{m['max_velo']}",
            f"{m['ivb']:+.1f}",
            f"{m['hb']:+.1f}",
            f"{int(m['spin'])}",
            f"{m['ext']:.2f}",
            f"{m['vaa']:.1f}",
            f"{w.get('whiff_pct',0)}%",
            f"{w.get('csw_pct',0)}%",
            f"{w.get('in_zone_pct',0)}%",
            f"{m['stuff_plus']:.0f}",
        ])

    col_w = [1.05*inch, 0.42*inch, 0.50*inch, 0.42*inch, 0.50*inch,
             0.42*inch, 0.42*inch, 0.52*inch, 0.42*inch, 0.42*inch,
             0.50*inch, 0.46*inch, 0.46*inch, 0.46*inch]
    t = Table(rows, colWidths=col_w, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND",   (0,0), (-1,0),  colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR",    (0,0), (-1,0),  colors.white),
        ("FONTSIZE",     (0,0), (-1,-1), 7.5),
        ("FONTNAME",     (0,0), (-1,0),  "Helvetica-Bold"),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white, colors.HexColor("#F5F5F5")]),
        ("GRID",         (0,0), (-1,-1), 0.4, colors.HexColor("#DDDDDD")),
        ("ALIGN",        (0,0), (-1,-1), "CENTER"),
        ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING",   (0,0), (-1,-1), 3),
        ("BOTTOMPADDING",(0,0), (-1,-1), 3),
    ]))
    story.append(t)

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

        pie_img = RLImage(compact_pitch_mix_pie(summary), width=2.2*inch, height=1.75*inch)

        w_stats = whiff_rate(df_p)
        stat_rows = [["Pitch", "Usage%", "Velo", "Zone%"]]
        for pt, m in sorted(summary.items(), key=lambda x: -x[1]["usage"]):
            zone = w_stats.get(pt, {}).get("in_zone_pct", 0)
            stat_rows.append([pt, f"{m['usage']}%", f"{m['velo']}", f"{zone}%"])

        col_w = [1.5*inch, 0.72*inch, 0.72*inch, 0.72*inch]
        stat_tbl = Table(stat_rows, colWidths=col_w, repeatRows=1)
        stat_tbl.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,0),  colors.HexColor("#1a1a2e")),
            ("TEXTCOLOR",     (0,0), (-1,0),  colors.white),
            ("FONTSIZE",      (0,0), (-1,-1), 7.5),
            ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
            ("ROWBACKGROUNDS",(0,1), (-1,-1), [colors.white, colors.HexColor("#F5F5F5")]),
            ("GRID",          (0,0), (-1,-1), 0.4, colors.HexColor("#DDDDDD")),
            ("ALIGN",         (0,0), (-1,-1), "CENTER"),
            ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
            ("TOPPADDING",    (0,0), (-1,-1), 3),
            ("BOTTOMPADDING", (0,0), (-1,-1), 3),
        ]))

        card = Table([[pie_img, stat_tbl]], colWidths=[2.75*inch, 3.7*inch])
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

    # Chase rate: swings on pitches outside the zone
    chase_pct = None
    if "PlateLocSide" in df_b.columns and "PlateLocHeight" in df_b.columns and "PitchCall" in df_b.columns:
        in_zone = (
            df_b["PlateLocSide"].between(-0.7083, 0.7083) &
            df_b["PlateLocHeight"].between(1.5, 3.5)
        )
        out_of_zone = df_b[~in_zone & df_b["PlateLocSide"].notna() & df_b["PlateLocHeight"].notna()]
        swing_calls = ["StrikeSwinging", "FoulBallNotFieldable", "FoulBallFieldable", "InPlay"]
        chases = out_of_zone["PitchCall"].isin(swing_calls).sum()
        if len(out_of_zone):
            chase_pct = round(chases / len(out_of_zone) * 100, 1)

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
        "pull_pct":    pull_pct,
        "swing_pct":   round(swings / total_pitches * 100, 1) if total_pitches else 0,
        "whiff_pct":   round(whiffs / swings        * 100, 1) if swings else 0,
    }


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
                   "BIP", "Avg EV", "Max EV", "Hard Hit%", "GB%", "FB%", "Pull%", "Avg LA"]
    stat_row = [
        str(stats["pa"]),
        str(stats["pitches"]),
        fmt(stats["k_pct"],       "%"),
        fmt(stats["bb_pct"],      "%"),
        fmt(stats["swing_pct"],   "%"),
        fmt(stats["whiff_pct"],   "%"),
        fmt(stats["chase_pct"],   "%"),
        str(stats["in_play"]),
        fmt(stats["avg_ev"]),
        fmt(stats["max_ev"]),
        fmt(stats["hard_hit_pct"],"%"),
        fmt(stats["gb_pct"],      "%"),
        fmt(stats["fb_pct"],      "%"),
        fmt(stats["pull_pct"],    "%"),
        fmt(stats["avg_la"],      "°"),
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
