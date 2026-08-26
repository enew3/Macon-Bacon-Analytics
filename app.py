"""
Local Flask web app for baseball report generation.
First run: pulls CSVs from FTP, saves a small parquet cache.
Every run after: reads from cache instantly (< 2 seconds).
Click "Refresh Data" in the UI to re-pull from FTP when new games are added.
Run: python app.py  →  opens http://localhost:5000
"""

import io
import math
import os
import re
import sys
import ftplib
import tempfile
import threading
from collections import defaultdict

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file

sys.path.insert(0, os.path.dirname(__file__))
from generate_reports import (
    build_pdf, build_opponent_team_pdf, build_hitter_pdf,
    build_team_hitting_scouting_pdf,
    pitcher_summary, EXTRA_COL_DEFS,
)
from ask_report import TEAM_NAMES, resolve_team_code, merge_by_last_name

# ── Config ────────────────────────────────────────────────────────────────────
from config import FTP_USER, FTP_PASSWORD, NAME_CORRECTIONS, GAME_CORRECTIONS
FTP_HOST       = "ftp.trackmanbaseball.com"
FTP_PORT       = 21
FTP_REMOTE_DIR = "/v3/2026"
MIN_DATE       = "2026-05-28"
SKIP_PATTERNS       = ["playerposition", "player_position", "positions", "playertracking",
                        "_bp", "-bp", "battingpractice", "batting_practice", "private"]
LOCAL_SKIP_PATTERNS = ["playerposition", "player_position", "positions", "playertracking",
                        "_bp", "-bp", "battingpractice", "batting_practice"]

CACHE_FILE     = os.path.join(os.path.dirname(__file__), ".baseball_cache.parquet")
LOCAL_CSV_DIR  = os.path.join(os.path.dirname(__file__), "csvs")


def _merge_preferring_local(existing, ftp_df, local_df):
    """Merge data frames so local CSVs take priority over FTP for matching GameIDs."""
    local_ids = set()
    if local_df is not None and "GameID" in local_df.columns:
        local_ids = set(local_df["GameID"].dropna().unique())

    frames = []
    if existing is not None:
        frames.append(existing[~existing["GameID"].isin(local_ids)] if local_ids and "GameID" in existing.columns else existing)
    if ftp_df is not None:
        frames.append(ftp_df[~ftp_df["GameID"].isin(local_ids)] if local_ids and "GameID" in ftp_df.columns else ftp_df)
    if local_df is not None:
        frames.append(local_df)

    if not frames:
        return None
    return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]


def _load_local_csvs(skip_ids=None):
    """Read any CSVs in the local csvs/ folder not already in skip_ids."""
    skip_ids = skip_ids or set()
    frames = []
    if not os.path.isdir(LOCAL_CSV_DIR):
        return None
    for root, _, files in os.walk(LOCAL_CSV_DIR):
        for fname in sorted(files):
            if not fname.lower().endswith(".csv"):
                continue
            # Derive GameID from filename (strip _unverified)
            gid = re.sub(r"_unverified\.csv$", "", fname, flags=re.IGNORECASE)
            gid = os.path.splitext(gid)[0]
            if gid in skip_ids:
                continue
            # Date filter
            date = None
            if len(fname) >= 8 and fname[:8].isdigit():
                d = fname[:8]
                date = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
            if date and date < MIN_DATE:
                continue
            path = os.path.join(root, fname)
            try:
                df = pd.read_csv(path, low_memory=False)
                df.columns = df.columns.str.strip()
                df["GameID"] = gid  # always use filename-based ID so cache skip check matches
                frames.append(df)
                print(f"  loaded local: {fname}")
            except Exception as e:
                print(f"  warning: skipping {fname}: {e}")
    if not frames:
        return None
    return _process(pd.concat(frames, ignore_index=True))


def _save_cache(df):
    """Write DataFrame to parquet, coercing mixed-type columns to string first."""
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].where(df[col].isna(), df[col].astype(str))
    df.to_parquet(CACHE_FILE, index=False, compression="snappy")

# ── App + global state ────────────────────────────────────────────────────────
app        = Flask(__name__)
_df        = None
_loading   = True
_load_err  = None
_load_msg  = "Initializing…"


# ── FTP helpers ───────────────────────────────────────────────────────────────

def _walk_ftp(ftp, remote_dir, depth=0):
    if depth > 10:
        return
    entries = []
    try:
        ftp.retrlines(f"LIST {remote_dir}", entries.append)
    except Exception:
        return
    for line in entries:
        parts = line.split()
        if not parts:
            continue
        name = parts[-1]
        if name in (".", ".."):
            continue
        full = f"{remote_dir.rstrip('/')}/{name}"
        if line[0] in ("d", "D"):
            yield from _walk_ftp(ftp, full, depth + 1)
        elif name.lower().endswith(".csv"):
            if not any(p in name.lower() for p in SKIP_PATTERNS):
                yield full


def _prefer_verified(paths):
    # Group by GameID across ALL directories — prevents downloading the same
    # game twice when Trackman stores copies in multiple FTP locations.
    groups = defaultdict(list)
    for path in paths:
        groups[_path_to_game_id(path)].append(path)
    preferred = []
    for variants in groups.values():
        verified = [p for p in variants if "_unverified" not in p.lower()]
        preferred.append(verified[0] if verified else variants[0])
    return preferred


def _process(df):
    """Normalize a raw concatenated DataFrame into the form the app expects."""
    df.columns = df.columns.str.strip()

    for col in ("Pitcher", "Batter"):
        if col in df.columns:
            df[col] = (df[col].astype(str)
                       .str.strip()
                       .str.replace(r"\s*,\s*", ", ", regex=True)
                       .replace("nan", pd.NA))
            # Apply global name corrections
            df[col] = df[col].replace(NAME_CORRECTIONS)
            # Drop malformed names (empty last name: ", Williamson" or ",Williamson")
            bad = df[col].str.match(r"^\s*,", na=False)
            df.loc[bad, col] = pd.NA

    # Apply per-game corrections
    if "GameID" in df.columns:
        for game_prefix, col_fixes in GAME_CORRECTIONS.items():
            mask = df["GameID"].astype(str).str.startswith(game_prefix)
            for col, name_map in col_fixes.items():
                if col in df.columns:
                    df.loc[mask, col] = df.loc[mask, col].replace(name_map)

    if "AutoPitchType" in df.columns:
        df["PitchType"] = df["AutoPitchType"].fillna("Undefined")
    elif "TaggedPitchType" in df.columns:
        df["PitchType"] = df["TaggedPitchType"].fillna("Undefined")
    else:
        df["PitchType"] = "Undefined"

    if "PitcherTeam" in df.columns:
        df["PitcherTeam"] = df["PitcherTeam"].map(
            lambda x: resolve_team_code(x) if pd.notna(x) else x
        )

    return df


def _date_from_path(path):
    # Read date from filename (YYYYMMDD-...) — reliable regardless of folder structure
    fname = path.split("/")[-1]
    if len(fname) >= 8 and fname[:8].isdigit():
        d = fname[:8]
        return f"{d[:4]}-{d[4:6]}-{d[6:8]}"
    return None


def _path_to_game_id(path):
    fname = path.split("/")[-1]
    gid   = re.sub(r"_unverified\.csv$", "", fname, flags=re.IGNORECASE)
    return os.path.splitext(gid)[0]


def _pull_from_ftp(skip_ids=None):
    """Stream CSVs from FTP.

    skip_ids: set of GameIDs already in the cache — those files are skipped.
    Returns a processed DataFrame of only the newly downloaded games.
    """
    global _load_msg
    skip_ids = skip_ids or set()

    _load_msg = "Connecting to FTP…"
    ftp = ftplib.FTP()
    try:
        ftp.connect(FTP_HOST, FTP_PORT, timeout=30)
        ftp.login(FTP_USER, FTP_PASSWORD)
    except ftplib.all_errors as e:
        print(f"FTP unavailable ({e}); continuing with local csvs only.")
        return None
    ftp.set_pasv(True)

    _load_msg = "Scanning server for new games…"
    all_paths = list(_walk_ftp(ftp, FTP_REMOTE_DIR))
    csv_paths = [p for p in _prefer_verified(all_paths)
                 if _path_to_game_id(p) not in skip_ids
                 and (_date_from_path(p) or "") >= MIN_DATE]
    total = len(csv_paths)

    if total == 0:
        ftp.quit()
        return None  # nothing new

    print(f"{total} new game(s) to download.")
    frames = []
    for i, path in enumerate(csv_paths, 1):
        _load_msg = f"Downloading {i} of {total} new games…"
        buf = io.BytesIO()
        try:
            ftp.retrbinary(f"RETR {path}", buf.write)
            buf.seek(0)
            df = pd.read_csv(buf, low_memory=False)
            df.columns = df.columns.str.strip()
            gid = _path_to_game_id(path)
            df["GameID"] = gid  # always use filename-based ID so cache skip check matches
            frames.append(df)
            print(f"  downloaded {gid}")
        except Exception as e:
            print(f"  warning: skipping {path}: {e}")

    ftp.quit()

    if not frames:
        return None

    return _process(pd.concat(frames, ignore_index=True))


# ── Startup loader ────────────────────────────────────────────────────────────

def _load(force_ftp=False):
    global _df, _loading, _load_err, _load_msg
    _loading  = True
    _load_err = None
    try:
        # ── Normal startup: load cache then check for new games ──────────────
        if not force_ftp:
            if os.path.exists(CACHE_FILE):
                _load_msg = "Loading from cache…"
                print("Cache found — loading from parquet…")
                try:
                    existing = pd.read_parquet(CACHE_FILE)
                except Exception as e:
                    print(f"Cache corrupt ({e}), rebuilding from FTP…")
                    os.remove(CACHE_FILE)
                    existing = None
                if existing is None:
                    new_df = _pull_from_ftp()
                    if new_df is not None:
                        _df = new_df
                        _save_cache(_df)
                    return
                existing_ids = set(existing["GameID"].dropna().unique()) if "GameID" in existing.columns else set()
                print(f"Cache loaded ({len(existing_ids)} game(s)). Merging local csvs…")
                _load_msg = "Checking local csvs for new games…"
                local_df = _load_local_csvs()  # always load all local — local overrides cache
                combined = _merge_preferring_local(existing, None, local_df)
                if combined is not None and combined is not existing:
                    _load_msg = "Updating cache…"
                    _save_cache(combined)
                    _df = combined
                    added = local_df["GameID"].nunique() if local_df is not None and "GameID" in local_df.columns else 0
                    print(f"Merged {added} local game(s). Cache updated.")
                else:
                    _df = existing
                    print("Ready. (Click 'Refresh Data' to pull new games from FTP.)")
            else:
                _load_msg = "No cache — fetching from FTP + local (one-time setup)…"
                print("No cache — pulling from FTP + local csvs…")
                new_df   = _pull_from_ftp()
                local_df = _load_local_csvs()
                combined = _merge_preferring_local(None, new_df, local_df)
                if combined is not None:
                    _df = combined
                    _load_msg = "Saving cache…"
                    _save_cache(_df)
                    sz = os.path.getsize(CACHE_FILE) / 1024 / 1024
                    print(f"Cache saved ({sz:.1f} MB).")
            return

        # ── Refresh: fetch new games from FTP + local csvs/ folder ──────────────
        existing = None
        existing_ids = set()
        if os.path.exists(CACHE_FILE):
            _load_msg = "Loading cache…"
            existing = pd.read_parquet(CACHE_FILE)
            if "GameID" in existing.columns:
                existing_ids = set(existing["GameID"].dropna().unique())
            print(f"Cache has {len(existing_ids)} game(s). Checking for new ones…")

        _load_msg = "Checking FTP for new games…"
        new_df   = _pull_from_ftp(skip_ids=existing_ids)
        _load_msg = "Checking local csvs…"
        local_df = _load_local_csvs()  # always reload all local — local overrides FTP+cache

        combined = _merge_preferring_local(existing, new_df, local_df)
        if combined is None or combined is existing:
            _load_msg = "Already up to date."
            print("No new games found.")
            if existing is not None:
                _df = existing
            return

        _load_msg = "Updating cache…"
        _save_cache(combined)
        _df = combined
        added = (new_df["GameID"].nunique() if new_df is not None and "GameID" in new_df.columns else 0) + \
                (local_df["GameID"].nunique() if local_df is not None and "GameID" in local_df.columns else 0)
        print(f"Added/updated {added} game(s). Cache updated.")

    except Exception as e:
        _load_err = str(e)
        print(f"Load failed: {e}")
    finally:
        _loading = False


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/simulator")
def pitch_simulator():
    return render_template("pitch-simulator.html")


@app.route("/api/pitcher_pitches")
def api_pitcher_pitches():
    """Return per-pitch-type averages using the same pitcher_summary() as the PDF report."""
    team   = request.args.get("team", "")
    player = request.args.get("player", "")
    if _df is None or not player:
        return jsonify({})

    scope = _df[_df["PitcherTeam"] == team] if team else _df
    raw = sorted(scope["Pitcher"].dropna().unique().tolist())
    _, vmap = merge_by_last_name(raw)
    df_p = scope[scope["Pitcher"].isin(vmap.get(player, [player]))]
    if df_p.empty:
        return jsonify({})

    throws = None
    if "PitcherThrows" in df_p.columns:
        m = df_p["PitcherThrows"].dropna().mode()
        if len(m):
            throws = m.iloc[0]

    summary = pitcher_summary(df_p)
    pitches = {}
    for pt, m in summary.items():
        if m["count"] < 3:
            continue
        # Use exact TrackMan column names so applyRowToPitch() works without changes
        entry = {}
        _MAP = [
            ("RelSpeed",         "velo"),
            ("RelHeight",        "rel_h"),
            ("RelSide",          "rel_s"),
            ("Extension",        "ext"),
            ("SpinRate",         "spin"),
            ("SpinAxis",         "spin_axis"),
            ("SpinEfficiency",   "spin_eff"),   # computed field — simulator reads via CSV_MAP
            ("InducedVertBreak", "ivb"),
            ("HorzBreak",        "hb"),
            ("PlateLocSide",     "loc_side"),
            ("PlateLocHeight",   "loc_height"),
        ]
        for col, key in _MAP:
            if m.get(key) is not None:
                entry[col] = m[key]
        if throws:
            entry["PitcherThrows"] = throws
        pitches[pt] = entry

    return jsonify({"pitcher": player, "pitches": pitches})


@app.route("/api/status")
def api_status():
    return jsonify({"loading": _loading, "error": _load_err, "msg": _load_msg})


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    """Re-pull from FTP, update the cache."""
    if _loading:
        return jsonify({"error": "Already loading"}), 409
    threading.Thread(target=_load, kwargs={"force_ftp": True}, daemon=True).start()
    return jsonify({"ok": True})


@app.route("/api/teams")
def get_teams():
    if _df is None:
        return jsonify([])
    codes = sorted(_df["PitcherTeam"].dropna().unique().tolist()) if "PitcherTeam" in _df.columns else []
    return jsonify([{"code": c, "name": TEAM_NAMES.get(c, c)} for c in codes if c in TEAM_NAMES])


@app.route("/api/players")
def get_players():
    team = request.args.get("team", "")
    kind = request.args.get("type", "pitcher")
    game = request.args.get("game", "")
    if _df is None:
        return jsonify([])

    if kind == "pitcher":
        sub = _df[_df["PitcherTeam"] == team] if team else _df
        if game and game != "season" and "GameID" in sub.columns:
            sub = sub[sub["GameID"] == game]
        raw = sorted(sub["Pitcher"].dropna().unique().tolist())
    else:
        sub = _df[_df["BatterTeam"] == team] if team and "BatterTeam" in _df.columns else _df
        if game and game != "season" and "GameID" in sub.columns:
            sub = sub[sub["GameID"] == game]
        raw = sorted(sub["Batter"].dropna().unique().tolist())

    display, _ = merge_by_last_name(raw)
    return jsonify(display)


@app.route("/api/games")
def get_games():
    team   = request.args.get("team", "")
    player = request.args.get("player", "")
    kind   = request.args.get("type", "pitcher")
    if _df is None:
        return jsonify([])

    if kind == "pitcher":
        sub = _df[_df["PitcherTeam"] == team] if team else _df
        raw = sorted(sub["Pitcher"].dropna().unique().tolist())
        _, vmap = merge_by_last_name(raw)
        if player in vmap:
            sub = sub[sub["Pitcher"].isin(vmap[player])]
    elif kind == "hitter":
        sub = _df[_df["BatterTeam"] == team] if team and "BatterTeam" in _df.columns else _df
        raw = sorted(sub["Batter"].dropna().unique().tolist())
        _, vmap = merge_by_last_name(raw)
        if player in vmap:
            sub = sub[sub["Batter"].isin(vmap[player])]
    else:
        sub = _df[_df["PitcherTeam"] == team] if team else _df

    games = []
    if "GameID" in sub.columns:
        date_col = "Date" if "Date" in sub.columns else None
        for gid, grp in sub.groupby("GameID"):
            raw_date = grp[date_col].iloc[0] if date_col else None
            date  = str(raw_date) if raw_date and pd.notna(raw_date) else ""
            label = f"{date}  |  {gid}" if date else str(gid)
            games.append({"id": str(gid), "label": label})
        games.sort(key=lambda x: x["label"])

    games.append({"id": "season", "label": "Season Long (all games)"})
    return jsonify(games)


@app.route("/api/extra_cols")
def api_extra_cols():
    return jsonify(EXTRA_COL_DEFS)


@app.route("/api/generate", methods=["POST"])
def api_generate():
    data      = request.json or {}
    team      = data.get("team", "")
    kind      = data.get("type", "")
    player    = data.get("player", "")
    game      = data.get("game", "")
    extra_cols  = data.get("extra_cols") or None  # None → use defaults
    show_splits    = bool(data.get("show_splits", False))
    show_heatmaps  = bool(data.get("show_heatmaps", False))
    games_list  = [str(g) for g in (data.get("games") or [])]  # date-range game IDs

    if _df is None:
        return jsonify({"error": "Data not loaded yet"}), 503

    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    tmp.close()
    out = tmp.name

    try:
        if kind == "team":
            scope     = _df[_df["PitcherTeam"] == team] if team else _df
            if games_list:
                df_report = scope[scope["GameID"].astype(str).isin(games_list)]
            else:
                df_report = scope if game == "season" else scope[scope["GameID"].astype(str) == game]
            build_opponent_team_pdf(df_report, out)
            dl_name = f"{team}_scouting_{game}.pdf"

        elif kind == "team_hitting":
            from ask_report import TEAM_NAMES
            scope     = _df[_df["BatterTeam"] == team] if team and "BatterTeam" in _df.columns else _df
            if games_list:
                df_report = scope[scope["GameID"].astype(str).isin(games_list)]
            else:
                df_report = scope if game == "season" else scope[scope["GameID"].astype(str) == game]
            team_name = TEAM_NAMES.get(team, team)
            game_label = "Date Range" if games_list else ("Season Long" if game == "season" else game)
            build_team_hitting_scouting_pdf(df_report, out,
                                             team_label=team_name, game_label=game_label)
            safe = team.replace(" ", "_")
            dl_name = f"{safe}_hitting_scouting_{game}.pdf"

        elif kind == "pitcher":
            scope = _df[_df["PitcherTeam"] == team] if team else _df
            raw   = sorted(scope["Pitcher"].dropna().unique().tolist())
            _, vmap = merge_by_last_name(raw)
            df_p  = scope[scope["Pitcher"].isin(vmap.get(player, [player]))]
            if games_list:
                df_report, gdate = df_p[df_p["GameID"].astype(str).isin(games_list)], "Date Range"
            elif game == "season":
                df_report, gdate = df_p, "Season Long"
            else:
                df_report = df_p[df_p["GameID"].astype(str) == game]
                gdate = str(df_report["Date"].iloc[0]) if "Date" in df_report.columns and len(df_report) else game
            build_pdf(df_report, player, game, gdate, out, extra_cols=extra_cols, show_splits=show_splits, show_heatmaps=show_heatmaps)
            safe = player.replace(",", "").replace(" ", "_")
            dl_name = f"{safe}_{game}.pdf"

        elif kind == "hitter":
            scope = _df[_df["BatterTeam"] == team] if team and "BatterTeam" in _df.columns else _df
            raw   = sorted(scope["Batter"].dropna().unique().tolist())
            _, vmap = merge_by_last_name(raw)
            df_b  = scope[scope["Batter"].isin(vmap.get(player, [player]))]
            if games_list:
                df_report, gdate = df_b[df_b["GameID"].astype(str).isin(games_list)], "Date Range"
            elif game == "season":
                df_report, gdate = df_b, "Season Long"
            else:
                df_report = df_b[df_b["GameID"].astype(str) == game]
                gdate = str(df_report["Date"].iloc[0]) if "Date" in df_report.columns and len(df_report) else game
            build_hitter_pdf(df_report, player, game, gdate, out)
            safe = player.replace(",", "").replace(" ", "_")
            dl_name = f"{safe}_hitting_{game}.pdf"

        else:
            return jsonify({"error": "Unknown report type"}), 400

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return send_file(out, mimetype="application/pdf",
                     as_attachment=False, download_name=dl_name)


@app.route("/api/leaderboard")
def api_leaderboard():
    from generate_reports import hitter_summary
    kind  = request.args.get("type", "hitter")
    team  = request.args.get("team", "")
    game  = request.args.get("game", "")
    games = request.args.get("games", "")

    if _df is None:
        return jsonify([])

    df = _df.copy()
    if games:
        game_list = [g.strip() for g in games.split(",") if g.strip()]
        df = df[df["GameID"].astype(str).isin(game_list)]
    elif game:
        df = df[df["GameID"].astype(str) == game]

    rows = []

    if kind == "hitter":
        scope = df[df["BatterTeam"] == team] if team and "BatterTeam" in df.columns else df
        team_col = "BatterTeam" if "BatterTeam" in scope.columns else None
        team_groups = scope[team_col].dropna().unique().tolist() if team_col else [""]
        for tg in team_groups:
            tscope = scope[scope[team_col] == tg] if team_col else scope
            raw = sorted(tscope["Batter"].dropna().unique().tolist())
            display_list, variants_map = merge_by_last_name(raw)
            for batter in display_list:
                grp = tscope[tscope["Batter"].isin(variants_map[batter])]
                if grp.empty:
                    continue
                s = hitter_summary(grp)
                if s["pa"] < 1:
                    continue
                t = tg

                # Counting / rate stats
                singles = int((grp.get("PlayResult", pd.Series()) == "Single").sum())
                doubles = int((grp.get("PlayResult", pd.Series()) == "Double").sum())
                triples = int((grp.get("PlayResult", pd.Series()) == "Triple").sum())
                hr      = int((grp.get("PlayResult", pd.Series()) == "HomeRun").sum())
                bb      = int((grp["KorBB"] == "Walk").sum())      if "KorBB"     in grp.columns else 0
                hbp     = int((grp["PitchCall"] == "HitByPitch").sum()) if "PitchCall" in grp.columns else 0
                hits    = singles + doubles + triples + hr
                tb      = singles + 2*doubles + 3*triples + 4*hr
                pa      = s["pa"]
                ab      = max(pa - bb - hbp, 0)
                avg     = round(hits / ab,       3) if ab  > 0 else None
                obp     = round((hits + bb + hbp) / pa, 3) if pa  > 0 else None
                slg     = round(tb / ab,          3) if ab  > 0 else None
                ops     = round(obp + slg,        3) if (obp is not None and slg is not None) else None

                in_play_grp = grp[grp["PitchCall"] == "InPlay"] if "PitchCall" in grp.columns else pd.DataFrame()
                dist_vals   = pd.to_numeric(in_play_grp["Distance"], errors="coerce").dropna() if "Distance" in in_play_grp.columns else pd.Series(dtype=float)

                rows.append({
                    "name":       str(batter),
                    "team":       TEAM_NAMES.get(str(t), str(t)),
                    "pa":         pa,
                    "ab":         ab,
                    "h":          hits,
                    "hr":         hr,
                    "bb":         bb,
                    "avg":        avg,
                    "obp":        obp,
                    "slg":        slg,
                    "ops":        ops,
                    "k_pct":      s["k_pct"],
                    "bb_pct":     s["bb_pct"],
                    "avg_ev":     s["avg_ev"],
                    "max_ev":     s["max_ev"],
                    "hard_hit":   s["hard_hit_pct"],
                    "avg_la":     s["avg_la"],
                    "gb_pct":     s["gb_pct"],
                    "fb_pct":     s["fb_pct"],
                    "chase_pct":  s["chase_pct"],
                    "whiff_pct":  s["whiff_pct"],
                    "pull_pct":   s["pull_pct"],
                    "avg_dist":   round(float(dist_vals.mean()), 1) if len(dist_vals) else None,
                    "max_dist":   round(float(dist_vals.max()),  1) if len(dist_vals) else None,
                })

    else:  # pitcher — one row per pitcher+pitch type
        from generate_reports import compute_stuff_plus, xera_components, compute_xera as _compute_xera
        scope = df[df["PitcherTeam"] == team] if team else df
        team_col = "PitcherTeam" if "PitcherTeam" in scope.columns else None
        team_groups = scope[team_col].dropna().unique().tolist() if team_col else [""]
        for tg in team_groups:
            tscope = scope[scope[team_col] == tg] if team_col else scope
            raw = sorted(tscope["Pitcher"].dropna().unique().tolist())
            display_list, variants_map = merge_by_last_name(raw)

            # Compute league ERA to anchor xERA to the actual run environment
            _, lg_ip, lg_runs = xera_components(tscope)
            lg_era = lg_runs / lg_ip * 9 if lg_ip >= 9 else 4.50

            for pitcher in display_list:
                grp = tscope[tscope["Pitcher"].isin(variants_map[pitcher])]
                if grp.empty or len(grp) < 5:
                    continue
                t = tg

                # Pitcher-level stats (ERA, WHIP, K%, BB%, xERA)
                k  = int((grp["KorBB"] == "Strikeout").sum()) if "KorBB" in grp.columns else 0
                bb = int((grp["KorBB"] == "Walk").sum())      if "KorBB" in grp.columns else 0
                pa_cols = [c for c in ["Inning","Top/Bottom","PAofInning"] if c in grp.columns]
                n_pa    = grp.groupby(pa_cols).ngroups if pa_cols else len(grp)
                outs_recorded = pd.to_numeric(grp["OutsOnPlay"], errors="coerce").fillna(0).sum() if "OutsOnPlay" in grp.columns else 0
                ip = outs_recorded / 3
                runs_scored  = pd.to_numeric(grp["RunsScored"], errors="coerce").fillna(0).sum() if "RunsScored" in grp.columns else 0
                hits_allowed = int(grp["PlayResult"].isin(["Single","Double","Triple","HomeRun"]).sum()) if "PlayResult" in grp.columns else 0
                hbp  = int((grp["PitchCall"] == "HitByPitch").sum()) if "PitchCall" in grp.columns else 0
                era  = round(runs_scored / ip * 9, 2) if ip > 0 else None
                whip = round((hits_allowed + bb) / ip, 2) if ip > 0 else None
                k_pct  = round(k  / n_pa * 100, 1) if n_pa else None
                bb_pct = round(bb / n_pa * 100, 1) if n_pa else None

                p_xlw, p_ip, _ = xera_components(grp)
                xera = _compute_xera(p_xlw, p_ip, lg_era)

                # One row per pitch type
                for pt, pg in grp.groupby("PitchType"):
                    if pt == "Undefined" or len(pg) < 3:
                        continue
                    velos = pd.to_numeric(pg["RelSpeed"],          errors="coerce").dropna()
                    spins = pd.to_numeric(pg["SpinRate"],          errors="coerce").dropna()
                    ivbs  = pd.to_numeric(pg["InducedVertBreak"],  errors="coerce").dropna()
                    hbs   = pd.to_numeric(pg["HorzBreak"],         errors="coerce").dropna()

                    in_zone = None
                    if "PlateLocSide" in pg.columns and "PlateLocHeight" in pg.columns:
                        side = pd.to_numeric(pg["PlateLocSide"],   errors="coerce")
                        ht   = pd.to_numeric(pg["PlateLocHeight"], errors="coerce")
                        zm   = side.between(-0.7083, 0.7083) & ht.between(1.5, 3.5)
                        n_loc = zm.notna().sum()
                        in_zone = round(zm.sum() / n_loc * 100, 1) if n_loc else None

                    stf_vals = []
                    for _, r in pg.iterrows():
                        v = compute_stuff_plus(
                            {"velo": r.get("RelSpeed"), "ivb": r.get("InducedVertBreak"),
                             "hb":   r.get("HorzBreak"), "vaa": r.get("VertApprAngle")}, pt)
                        if v is not None: stf_vals.append(v)
                    avg_stf = round(float(np.mean(stf_vals)), 1) if stf_vals else None

                    usage = round(len(pg) / len(grp) * 100, 1)

                    rows.append({
                        "name":       str(pitcher),
                        "team":       TEAM_NAMES.get(str(t), str(t)),
                        "pitch_type": pt,
                        "pitches":    len(pg),
                        "usage":      usage,
                        "avg_velo":   round(float(velos.mean()), 1) if len(velos) else None,
                        "max_velo":   round(float(velos.max()),  1) if len(velos) else None,
                        "avg_spin":   round(float(spins.mean()), 0) if len(spins) else None,
                        "avg_ivb":    round(float(ivbs.mean()),  1) if len(ivbs)  else None,
                        "avg_hb":     round(float(hbs.mean()),   1) if len(hbs)   else None,
                        "zone_pct":   in_zone,
                        "stuff_plus": avg_stf,
                        "era":        era,
                        "xera":       xera,
                        "whip":       whip,
                        "hbp":        hbp,
                        "k_pct":      k_pct,
                        "bb_pct":     bb_pct,
                    })

    return jsonify(rows)



@app.route("/api/leaderboard/games")
def api_leaderboard_games():
    """Games available for leaderboard filtering, optionally scoped to a team."""
    if _df is None:
        return jsonify([])
    team = request.args.get("team", "")
    df = _df
    if team and "GameID" in df.columns:
        mask = pd.Series(False, index=df.index)
        if "PitcherTeam" in df.columns:
            mask |= df["PitcherTeam"] == team
        if "BatterTeam" in df.columns:
            mask |= df["BatterTeam"] == team
        df = df[mask]
    games = []
    if "GameID" in df.columns:
        date_col = "Date" if "Date" in df.columns else None
        for gid, grp in df.groupby("GameID"):
            raw = grp[date_col].iloc[0] if date_col else None
            date = str(raw) if raw and pd.notna(raw) else ""
            label = f"{date}  |  {gid}" if date else str(gid)
            games.append({"id": str(gid), "label": label})
        games.sort(key=lambda x: x["label"])
    games.insert(0, {"id": "", "label": "Season Long"})
    return jsonify(games)


# ── Spin efficiency (90 °F, 400 ft altitude) ──────────────────────────────────
_SE_RHO  = 1.140          # kg/m³  air density
_SE_MASS = 0.14175        # kg     baseball mass (5 oz)
_SE_R    = 0.036830       # m      ball radius (1.45 in)
_SE_AREA = math.pi * _SE_R ** 2

def _spin_efficiency(speed_mph, spin_rpm, ivb_in, hb_in, zone_time=None, extension_ft=None):
    """Active-spin fraction (%) via the Nathan 2008 Magnus model."""
    try:
        if not speed_mph or not spin_rpm or spin_rpm < 100:
            return None
        v     = float(speed_mph) * 0.44704          # m/s
        omega = float(spin_rpm)  * 2 * math.pi / 60 # rad/s
        S     = omega * _SE_R / v                    # spin ratio
        C_L   = 1.0 / (2.32 + 0.4 / S)             # Nathan lift coeff
        a_M   = C_L * _SE_RHO * _SE_AREA * v ** 2 / (2 * _SE_MASS)  # m/s²

        if zone_time and float(zone_time) > 0:
            T = float(zone_time)
        else:
            ext = float(extension_ft) if extension_ft else 6.0
            T   = (60.5 - ext) * 0.3048 / v         # rough flight time

        d_max = 0.5 * a_M * T ** 2  # m at 100 % efficiency

        if d_max < 0.001:
            return None

        ivb = float(ivb_in) if ivb_in is not None else 0.0
        hb  = float(hb_in)  if hb_in  is not None else 0.0
        actual_m = math.sqrt(ivb ** 2 + hb ** 2) * 0.0254  # inches → m

        eff = actual_m / d_max * 100.0
        return round(min(eff, 110.0), 1)
    except Exception:
        return None


@app.route("/api/pitch_log")
def api_pitch_log():
    """Per-pitch data for a single pitcher, used by the Explore tab."""
    if _df is None:
        return jsonify([])

    team        = request.args.get("team", "")
    player      = request.args.get("player", "")
    game        = request.args.get("game", "season")
    games_param = request.args.get("games", "")

    scope = _df[_df["PitcherTeam"] == team] if team else _df
    raw   = sorted(scope["Pitcher"].dropna().unique().tolist())
    _, vmap = merge_by_last_name(raw)
    df_p = scope[scope["Pitcher"].isin(vmap.get(player, [player]))]

    if games_param and "GameID" in df_p.columns:
        game_list = [g.strip() for g in games_param.split(",") if g.strip()]
        df_p = df_p[df_p["GameID"].astype(str).isin(game_list)]
    elif game and game != "season" and "GameID" in df_p.columns:
        df_p = df_p[df_p["GameID"].astype(str) == game]

    COLS = {
        "Date":             "Date",
        "PitchType":        "Pitch Type",
        "RelSpeed":         "Velo",
        "SpinRate":         "Spin",
        "InducedVertBreak": "IVB",
        "HorzBreak":        "HB",
        "RelHeight":        "Rel Ht",
        "RelSide":          "Rel Side",
        "Extension":        "Ext",
        "VertApprAngle":    "VAA",
        "PlateLocHeight":   "Plate Ht",
        "PlateLocSide":     "Plate Side",
        "PitchCall":        "Result",
        "PlayResult":       "Play",
        "Inning":           "Inn",
        "Top/Bottom":       "T/B",
        "Batter":           "Batter",
    }

    rows = []
    for _, r in df_p.iterrows():
        row = {}
        for col, key in COLS.items():
            val = r.get(col)
            if val is None or (isinstance(val, float) and pd.isna(val)):
                row[key] = None
            elif isinstance(val, float):
                row[key] = round(val, 2)
            else:
                row[key] = val
        row["Spin Eff"] = _spin_efficiency(
            r.get("RelSpeed"), r.get("SpinRate"),
            r.get("InducedVertBreak"), r.get("HorzBreak"),
            r.get("ZoneTime"), r.get("Extension"),
        )
        rows.append(row)

    return jsonify(rows)


@app.route("/api/game_pitchers")
def api_game_pitchers():
    """All pitchers who appear in a specific game's local CSV."""
    game = request.args.get("game", "")
    team = request.args.get("team", "")
    if not game or game == "season" or not os.path.isdir(LOCAL_CSV_DIR):
        return jsonify([])

    pitchers = set()
    for root, _, files in os.walk(LOCAL_CSV_DIR):
        for fname in sorted(files):
            if not fname.lower().endswith(".csv"):
                continue
            if any(p in fname.lower() for p in LOCAL_SKIP_PATTERNS):
                continue
            gid = re.sub(r"_unverified\.csv$", "", fname, flags=re.IGNORECASE)
            gid = os.path.splitext(gid)[0]
            if gid != game:
                continue
            try:
                raw_df = pd.read_csv(os.path.join(root, fname), low_memory=False)
                raw_df.columns = raw_df.columns.str.strip()
                if "Pitcher" not in raw_df.columns:
                    continue
                sub = raw_df
                if team and "PitcherTeam" in raw_df.columns:
                    sub = raw_df[raw_df["PitcherTeam"].astype(str).str.strip() == team]
                pitchers.update(sub["Pitcher"].dropna().astype(str).str.strip().unique())
            except Exception:
                pass

    # Use merge_by_last_name to return display names
    raw = sorted(p for p in pitchers if p and p != "nan")
    display, _ = merge_by_last_name(raw)
    return jsonify(display)


@app.route("/api/movement")
def api_movement():
    """Per-pitch movement data for the reclassifier tab (reads local CSVs directly)."""
    if _df is None:
        return jsonify([])

    team        = request.args.get("team", "")
    player      = request.args.get("player", "")
    game        = request.args.get("game", "season")
    games_param = request.args.get("games", "")
    game_list   = [g.strip() for g in games_param.split(",") if g.strip()] if games_param else []

    if not player:
        return jsonify([])

    # Resolve name variants using the in-memory data
    scope = _df[_df["PitcherTeam"] == team] if team else _df
    raw   = sorted(scope["Pitcher"].dropna().unique().tolist())
    _, vmap = merge_by_last_name(raw)
    name_variants = set(vmap.get(player, [player]))

    rows = []
    if not os.path.isdir(LOCAL_CSV_DIR):
        return jsonify([])

    for root, _, files in os.walk(LOCAL_CSV_DIR):
        for fname in sorted(files):
            if not fname.lower().endswith(".csv"):
                continue
            if any(p in fname.lower() for p in LOCAL_SKIP_PATTERNS):
                continue

            fpath = os.path.join(root, fname)
            gid   = re.sub(r"_unverified\.csv$", "", fname, flags=re.IGNORECASE)
            gid   = os.path.splitext(gid)[0]

            if game_list:
                if gid not in game_list:
                    continue
            elif game and game != "season" and gid != game:
                continue

            if len(fname) >= 8 and fname[:8].isdigit():
                d = fname[:8]
                if f"{d[:4]}-{d[4:6]}-{d[6:8]}" < MIN_DATE:
                    continue

            try:
                raw_df = pd.read_csv(fpath, low_memory=False)
                raw_df.columns = raw_df.columns.str.strip()
                if "Pitcher" not in raw_df.columns:
                    continue
                mask = raw_df["Pitcher"].astype(str).str.strip().isin(name_variants)
                if not mask.any():
                    continue
                rel_path = os.path.relpath(fpath, LOCAL_CSV_DIR)
                for orig_idx in raw_df.index[mask]:
                    row = raw_df.loc[orig_idx]
                    hb  = row.get("HorzBreak")
                    ivb = row.get("InducedVertBreak")
                    if pd.isna(hb) or pd.isna(ivb):
                        continue
                    pitch_type = str(row.get("AutoPitchType") or row.get("TaggedPitchType") or "Unknown").strip()
                    rows.append({
                        "id":     f"{rel_path}::{orig_idx}",
                        "hb":     round(float(hb), 2),
                        "ivb":    round(float(ivb), 2),
                        "type":   pitch_type,
                        "velo":   round(float(row["RelSpeed"]), 1) if pd.notna(row.get("RelSpeed")) else None,
                        "spin":   round(float(row["SpinRate"])) if pd.notna(row.get("SpinRate")) else None,
                        "result": str(row.get("PitchCall", "")) or None,
                    })
            except Exception as e:
                print(f"  movement: error in {fname}: {e}")

    return jsonify(rows)


def _reload_local():
    """Reload local CSVs into _df without hitting FTP."""
    global _df
    local_df = _load_local_csvs()
    if local_df is not None:
        combined = _merge_preferring_local(_df, None, local_df)
        if combined is not None:
            _df = combined
            _save_cache(_df)


@app.route("/api/reclassify", methods=["POST"])
def api_reclassify():
    """Update AutoPitchType and/or Pitcher for selected pitches in their source CSV files."""
    data        = request.json or {}
    pitches     = data.get("pitches", [])
    new_type    = data.get("new_type", "")
    new_pitcher = data.get("new_pitcher", "")

    if not pitches or (not new_type and not new_pitcher):
        return jsonify({"error": "Missing pitches or nothing to change"}), 400

    # Resolve new_pitcher display name → raw CSV name variants
    new_pitcher_variants = set()
    if new_pitcher and _df is not None:
        raw = sorted(_df["Pitcher"].dropna().unique().tolist())
        _, vmap = merge_by_last_name(raw)
        new_pitcher_variants = set(vmap.get(new_pitcher, [new_pitcher]))

    by_file = defaultdict(list)
    for p in pitches:
        pid = p.get("id", "")
        if "::" not in pid:
            continue
        rel_path, idx_str = pid.rsplit("::", 1)
        try:
            by_file[rel_path].append(int(idx_str))
        except ValueError:
            pass

    updated = 0
    for rel_path, indices in by_file.items():
        fpath = os.path.normpath(os.path.join(LOCAL_CSV_DIR, rel_path))
        if not fpath.startswith(os.path.normpath(LOCAL_CSV_DIR)):
            continue
        if not os.path.exists(fpath):
            continue
        try:
            raw_df = pd.read_csv(fpath, low_memory=False)
            raw_df.columns = raw_df.columns.str.strip()
            valid = [i for i in indices if i in raw_df.index]
            if not valid:
                continue
            if new_type:
                raw_df.loc[valid, "AutoPitchType"] = new_type
            if new_pitcher_variants:
                # Use the first variant as the canonical name to write
                raw_df.loc[valid, "Pitcher"] = next(iter(new_pitcher_variants))
            raw_df.to_csv(fpath, index=False)
            updated += len(valid)
        except Exception as e:
            return jsonify({"error": f"Failed to update {rel_path}: {e}"}), 500

    if updated > 0:
        threading.Thread(target=_reload_local, daemon=True).start()

    return jsonify({"updated": updated})


@app.route("/api/umpire/games")
def api_umpire_games():
    """Returns game IDs with labels for the umpire report card."""
    if _df is None or "GameID" not in _df.columns:
        return jsonify([])

    games = []
    date_col = "Date" if "Date" in _df.columns else None
    for gid, grp in _df.groupby("GameID"):
        # Parse date from GameID prefix (YYYYMMDD)
        m = re.match(r"^(\d{4})(\d{2})(\d{2})", str(gid))
        date_str = f"{m.group(2)}/{m.group(3)}" if m else ""
        sort_key = m.group(0) if m else ""
        all_teams = set(grp["PitcherTeam"].dropna().unique())
        if "BatterTeam" in grp.columns:
            all_teams.update(grp["BatterTeam"].dropna().unique())
        opponent = next((t for t in all_teams if t != "MAC_BAC"), "UNK")
        label = f"{date_str} vs {TEAM_NAMES.get(opponent, opponent)}" if date_str else str(gid)
        games.append({"id": str(gid), "label": label, "sort": sort_key})

    games.sort(key=lambda g: g["sort"], reverse=True)
    return jsonify([{"id": g["id"], "label": g["label"]} for g in games])


# Run value of correct call from pitcher's perspective (rv_ball, rv_strike) by count (balls, strikes)
_COUNT_RV = {
    (0,0): (-0.034,  0.053), (0,1): (-0.035,  0.073), (0,2): (-0.026,  0.147),
    (1,0): (-0.051,  0.059), (1,1): (-0.055,  0.084), (1,2): (-0.032,  0.162),
    (2,0): (-0.085,  0.073), (2,1): (-0.093,  0.102), (2,2): (-0.047,  0.193),
    (3,0): (-0.143,  0.085), (3,1): (-0.171,  0.118), (3,2): (-0.265,  0.266),
}

@app.route("/api/umpire")
def api_umpire():
    """Umpire report card: returns call accuracy and all missed calls for a game."""
    game = request.args.get("game", "")
    if not game or _df is None:
        return jsonify({"error": "No game specified"}), 400

    df_game = _df[_df["GameID"].astype(str) == game].copy()
    if df_game.empty:
        return jsonify({"error": "Game not found"}), 404

    called = df_game[df_game["PitchCall"].isin(["StrikeCalled", "BallCalled"])].copy()
    if called.empty:
        return jsonify({"error": "No called pitches in this game"}), 404

    # Drop obvious TrackMan mis-tags before zone analysis
    try:
        plx = pd.to_numeric(called["PlateLocSide"],   errors="coerce")
        plz = pd.to_numeric(called["PlateLocHeight"], errors="coerce")
        called = called[plx.abs().le(2.0) & plz.ge(0.5) & plz.le(5.5)]
    except Exception:
        pass

    # Zone bounds for ball CENTER (PlateLocSide / PlateLocHeight):
    # Width:  plate half (8.5 in) + ball radius (1.45 in) = 9.95 in each side
    # Height: 21.06–40.53 in ± ball radius (1.45 in) for "any part touches" rule
    ZONE_X   = round((8.5 + 1.45) / 12, 6)          # 0.829167 ft
    ZONE_BOT = round((21.06 - 1.45) / 12, 6)         # 1.634167 ft
    ZONE_TOP = round((40.53 + 1.45) / 12, 6)         # 3.498333 ft

    def in_zone(row):
        try:
            x = float(row["PlateLocSide"])
            y = float(row["PlateLocHeight"])
            if math.isnan(x) or math.isnan(y):
                return None
            return abs(x) <= ZONE_X and ZONE_BOT <= y <= ZONE_TOP
        except Exception:
            return None

    called["_in_zone"] = called.apply(in_zone, axis=1)
    valid = called[called["_in_zone"].notna()]

    missed_strike_df = valid[(valid["PitchCall"] == "BallCalled")   & (valid["_in_zone"] == True)]
    missed_ball_df   = valid[(valid["PitchCall"] == "StrikeCalled") & (valid["_in_zone"] == False)]
    total_called     = len(valid)
    n_ms = len(missed_strike_df)
    n_mb = len(missed_ball_df)
    correct  = total_called - n_ms - n_mb
    accuracy = round(correct / total_called * 100, 1) if total_called else 0.0

    def build_records(df_miss, miss_type):
        rows = []
        for _, row in df_miss.iterrows():
            pt = str(row.get("PitcherTeam", ""))
            balls   = int(float(row.get("Balls",   0) or 0))
            strikes = int(float(row.get("Strikes", 0) or 0))
            # Who benefits?
            if miss_type == "missed_strike":
                favors = "opponent" if pt == "MAC_BAC" else "MAC_BAC"
            else:
                favors = "MAC_BAC" if pt == "MAC_BAC" else "opponent"
            # At-bad-changing miss?
            try:
                key = (miss_type == "missed_strike" and strikes == 2) or \
                      (miss_type == "missed_ball"   and balls   == 3)
            except Exception:
                key = False
            # Run value of the missed call (impact on pitcher who threw it)
            try:
                rv_ball, rv_strike = _COUNT_RV.get((balls, strikes), (-0.05, 0.05))
                if miss_type == "missed_strike":
                    rv_pitcher = rv_ball - rv_strike   # pitcher lost a strike, got a ball instead
                else:
                    rv_pitcher = rv_strike - rv_ball   # pitcher got a free strike instead of a ball
                # Convert to MAC_BAC impact
                run_value = round(rv_pitcher if pt == "MAC_BAC" else -rv_pitcher, 3)
            except Exception:
                run_value = 0.0
            pitch_type = str(row.get("AutoPitchType") or row.get("TaggedPitchType") or "")
            rows.append({
                "inning":       str(row.get("Inning", "")),
                "side":         str(row.get("Top/Bottom", "")),
                "count":        f"{balls}-{strikes}",  # already ints now
                "pitcher":      str(row.get("Pitcher", "")),
                "pitcher_team": pt,
                "batter":       str(row.get("Batter", "")),
                "batter_team":  str(row.get("BatterTeam", "")),
                "pitch_type":   pitch_type,
                "plx":          round(float(row["PlateLocSide"]),   3),
                "plz":          round(float(row["PlateLocHeight"]), 3),
                "miss_type":    miss_type,
                "favors":       favors,
                "key":          bool(key),
                "run_value":    run_value,
            })
        return rows

    missed = build_records(missed_strike_df, "missed_strike") + \
             build_records(missed_ball_df,   "missed_ball")
    missed.sort(key=lambda r: (int(r["inning"]) if r["inning"].isdigit() else 99, r["side"]))

    fav_mac    = sum(1 for r in missed if r["favors"] == "MAC_BAC")
    fav_opp    = sum(1 for r in missed if r["favors"] == "opponent")
    net_runs   = round(sum(r["run_value"] for r in missed), 3)

    return jsonify({
        "summary": {
            "total_called":    total_called,
            "correct":         correct,
            "accuracy":        accuracy,
            "missed_strikes":  n_ms,
            "missed_balls":    n_mb,
            "favoring_mac_bac":  fav_mac,
            "favoring_opponent": fav_opp,
            "net_runs":          net_runs,
        },
        "missed_calls": missed,
        "zone": {"x": ZONE_X, "y_bot": ZONE_BOT, "y_top": ZONE_TOP},
    })


if __name__ == "__main__":
    threading.Thread(target=_load, kwargs={"force_ftp": True}, daemon=True).start()
    threading.Timer(1.2, lambda: __import__("webbrowser").open("http://localhost:5000")).start()
    app.run(host="0.0.0.0", port=5000, debug=False)
