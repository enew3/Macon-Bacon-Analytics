"""
Interactive Baseball Report Generator
Asks: team → pitcher → game (or season long), then builds the PDF.
"""

import os
import sys
import glob
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from generate_reports import (
    load_csv, build_pdf, build_opponent_team_pdf, build_hitter_pdf,
    sanitize_pitch_types, CSV_DIR, REPORTS_DIR, SEASON_FILE,
)


# ── CPL team registry ─────────────────────────────────────────────────────────
TEAM_NAMES = {
    "ASH_COP":  "Asheboro ZooKeepers",
    "BOO_BIG":  "Boone Bigfoots",
    "FC_OB":    "Forest City Owls",
    "FLO_RED":  "Florence Flamingos",
    "GRE_YAR":  "Greenville Yard Gnomes",
    "HIG_TOB":  "High Point-Thomasville HiToms",
    "HOL_SPR1": "Holly Springs Salamanders",
    "LEX_BLO":  "Lexington County Blowfish",
    "MAC_BAC":  "Macon Bacon",
    "MAR_MUS":  "Martinsville Mustangs",
    "MOR_HED":  "Morehead City Marlins",
    "PEN_PIL1": "Peninsula Pilots",
    "TRI_P":    "Tri-City Chili Peppers",
    "WLM_SHK":  "Wilmington Sharks",
    "ZEB_DEV":  "Zebulon Devil Dogz",
}

# Prefix map: first segment of code (before "_") → canonical code
_PREFIX_MAP = {k.split("_")[0]: k for k in TEAM_NAMES}

def resolve_team_code(raw):
    """Return canonical team code for a raw Trackman code, or None if unknown."""
    if raw in TEAM_NAMES:
        return raw
    prefix = raw.split("_")[0]
    return _PREFIX_MAP.get(prefix)

# ── Data loading ───────────────────────────────────────────────────────────────

def load_all_data():
    """Use season_data.csv if available, otherwise load all CSVs in csvs/."""
    if os.path.exists(SEASON_FILE):
        df = pd.read_csv(SEASON_FILE, low_memory=False)
        df.columns = df.columns.str.strip()
        if "AutoPitchType" in df.columns:
            df["PitchType"] = df["AutoPitchType"].fillna("Undefined")
        elif "TaggedPitchType" in df.columns:
            df["PitchType"] = df["TaggedPitchType"].fillna("Undefined")
        else:
            df["PitchType"] = "Undefined"
        df = sanitize_pitch_types(df)
        return df

    csv_files = glob.glob(os.path.join(CSV_DIR, "**", "*.csv"), recursive=True) \
                + glob.glob(os.path.join(CSV_DIR, "*.csv"))
    if not csv_files:
        sys.exit(f"No CSVs found in '{CSV_DIR}'. Run sync_ftp.py first.")

    frames = []
    for path in csv_files:
        try:
            df = load_csv(path)
            if "GameID" not in df.columns:
                df["GameID"] = os.path.splitext(os.path.basename(path))[0]
            frames.append(df)
        except Exception as e:
            print(f"  Warning: skipping {path}: {e}")

    if not frames:
        sys.exit("No valid CSVs could be loaded.")

    return pd.concat(frames, ignore_index=True)


# ── Menu helper ────────────────────────────────────────────────────────────────

def pick(prompt, options):
    """Print a numbered list and return the chosen item."""
    print(f"\n{prompt}")
    for i, opt in enumerate(options, 1):
        print(f"  {i:>2}.  {opt}")
    while True:
        raw = input("\nEnter number: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        print(f"  Please enter a number between 1 and {len(options)}.")


def merge_by_last_name(names):
    """Group name variants by last name.

    Returns (display_list, variants_map) where display_list is the deduplicated
    sorted list for the pick() menu and variants_map maps each display name to
    all raw CSV variants so data filtering catches every spelling.
    Prefers names with a real first name over placeholder '.' entries.
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for name in names:
        last = name.split(",")[0].strip()
        groups[last].append(name)

    display_list = []
    variants_map = {}
    for last, variants in sorted(groups.items()):
        def _quality(n):
            parts = n.split(",", 1)
            first = parts[1].strip() if len(parts) > 1 else ""
            return 0 if first in (".", "", " ") else 1
        best = max(variants, key=_quality)
        display_list.append(best)
        variants_map[best] = variants

    return display_list, variants_map


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print()
    print("╔══════════════════════════════════════════╗")
    print("║   Baseball Pitching Report Generator     ║")
    print("╚══════════════════════════════════════════╝")

    df = load_all_data()

    # ── Team ──────────────────────────────────────────────────────────────────
    team_code = None
    if "PitcherTeam" in df.columns:
        df["PitcherTeam"] = df["PitcherTeam"].map(
            lambda x: resolve_team_code(x) if pd.notna(x) else x
        )
        df = df[df["PitcherTeam"].isin(TEAM_NAMES)]
        raw_codes = sorted(df["PitcherTeam"].dropna().unique().tolist())
        display_names = [TEAM_NAMES[c] for c in raw_codes]
        code_by_name  = {TEAM_NAMES[c]: c for c in raw_codes}
    else:
        display_names = None

    if display_names and len(display_names) > 1:
        chosen_name = pick("WHAT TEAM?", display_names)
        team_code   = code_by_name[chosen_name]
    elif display_names:
        team_code = code_by_name[display_names[0]]
        print(f"\nTeam: {display_names[0]}")

    # ── Report type ───────────────────────────────────────────────────────────
    report_type = pick("WHAT REPORT TYPE?",
                       ["Individual pitcher report", "Individual hitter report",
                        "Team scouting report"])

    # ── Shared game-picker helper ─────────────────────────────────────────────
    def pick_game(df_slice):
        game_labels, game_ids = [], []
        if "GameID" in df_slice.columns:
            date_col  = "Date" if "Date" in df_slice.columns else None
            game_rows = []
            for gid, grp in df_slice.groupby("GameID"):
                raw = grp[date_col].iloc[0] if date_col else ""
                date = str(raw) if pd.notna(raw) else ""
                game_rows.append((date, gid))
            game_rows.sort(key=lambda x: (x[0] or "", str(x[1])))
            for date, gid in game_rows:
                label = f"{date}  |  {gid}" if date else str(gid)
                game_labels.append(label)
                game_ids.append(str(gid))
        game_labels.append("Season Long  (all games combined)")
        game_ids.append(None)
        chosen_label = pick("WHAT GAME?", game_labels)
        return game_ids[game_labels.index(chosen_label)]

    os.makedirs(REPORTS_DIR, exist_ok=True)

    # ── Branch: team scouting ─────────────────────────────────────────────────
    if report_type == "Team scouting report":
        df_scope = df[df["PitcherTeam"] == team_code] if team_code else df
        chosen_gid = pick_game(df_scope)

        if chosen_gid is None:
            df_report  = df_scope
            game_label = "Season"
        else:
            df_report  = df_scope[df_scope["GameID"].astype(str) == chosen_gid]
            game_label = chosen_gid

        team_name = df_report["PitcherTeam"].mode()[0] if "PitcherTeam" in df_report.columns else "team"
        out_path  = os.path.join(REPORTS_DIR, f"{team_name}_scouting_{game_label}.pdf")

        print(f"\nGenerating team scouting report for {team_name}...")
        build_opponent_team_pdf(df_report, out_path)
        print(f"\nDone!  →  {out_path}\n")
        os.startfile(out_path)
        return

    # ── Branch: individual pitcher ────────────────────────────────────────────
    if report_type == "Individual pitcher report":
        df_scope = df[df["PitcherTeam"] == team_code] if team_code else df
        raw_pitchers = sorted(df_scope["Pitcher"].dropna().unique().tolist())
        if not raw_pitchers:
            sys.exit("No pitchers found.")

        pitchers, pitcher_variants = merge_by_last_name(raw_pitchers)
        pitcher    = pick("WHAT PLAYER?", pitchers)
        df_pitcher = df_scope[df_scope["Pitcher"].isin(pitcher_variants[pitcher])]
        chosen_gid = pick_game(df_pitcher)

        safe = pitcher.replace(",", "").replace(" ", "_")
        if chosen_gid is None:
            df_report = df_pitcher
            game_id   = "Season"
            game_date = "Season Long"
            out_path  = os.path.join(REPORTS_DIR, f"{safe}_season.pdf")
        else:
            df_report = df_pitcher[df_pitcher["GameID"].astype(str) == chosen_gid]
            game_date = str(df_report["Date"].iloc[0]) if "Date" in df_report.columns else chosen_gid
            game_id   = chosen_gid
            out_path  = os.path.join(REPORTS_DIR, f"{safe}_{chosen_gid}.pdf")

        print(f"\nGenerating report for {pitcher}...")
        build_pdf(df_report, pitcher, game_id, game_date, out_path)
        print(f"\nDone!  →  {out_path}\n")
        os.startfile(out_path)
        return

    # ── Branch: individual hitter ─────────────────────────────────────────────
    if report_type == "Individual hitter report":
        df_scope = df[df["BatterTeam"] == team_code] if team_code and "BatterTeam" in df.columns else df
        raw_batters = sorted(df_scope["Batter"].dropna().unique().tolist())
        if not raw_batters:
            sys.exit("No batters found.")

        batters, batter_variants = merge_by_last_name(raw_batters)
        batter    = pick("WHAT PLAYER?", batters)
        df_batter = df_scope[df_scope["Batter"].isin(batter_variants[batter])]
        chosen_gid = pick_game(df_batter)

        safe = batter.replace(",", "").replace(" ", "_")
        if chosen_gid is None:
            df_report = df_batter
            game_id   = "Season"
            game_date = "Season Long"
            out_path  = os.path.join(REPORTS_DIR, f"{safe}_hitting_season.pdf")
        else:
            df_report = df_batter[df_batter["GameID"].astype(str) == chosen_gid]
            game_date = str(df_report["Date"].iloc[0]) if "Date" in df_report.columns else chosen_gid
            game_id   = chosen_gid
            out_path  = os.path.join(REPORTS_DIR, f"{safe}_hitting_{chosen_gid}.pdf")

        print(f"\nGenerating hitter report for {batter}...")
        build_hitter_pdf(df_report, batter, game_id, game_date, out_path)
        print(f"\nDone!  →  {out_path}\n")
        os.startfile(out_path)


if __name__ == "__main__":
    main()
