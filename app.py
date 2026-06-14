"""
Local Flask web app for baseball report generation.
First run: pulls CSVs from FTP, saves a small parquet cache.
Every run after: reads from cache instantly (< 2 seconds).
Click "Refresh Data" in the UI to re-pull from FTP when new games are added.
Run: python app.py  →  opens http://localhost:5000
"""

import io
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
    sanitize_pitch_types,
)
from ask_report import TEAM_NAMES, resolve_team_code, merge_by_last_name

# ── Config ────────────────────────────────────────────────────────────────────
from config import FTP_USER, FTP_PASSWORD
FTP_HOST       = "ftp.trackmanbaseball.com"
FTP_PORT       = 21
FTP_REMOTE_DIR = "/v3/2026"
MIN_DATE       = "2026-05-28"
SKIP_PATTERNS  = ["playerposition", "player_position", "positions", "playertracking",
                   "_bp", "-bp", "battingpractice", "batting_practice", "private"]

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
            if any(p in fname.lower() for p in SKIP_PATTERNS):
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
                if "GameID" not in df.columns:
                    df["GameID"] = gid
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


# Global name corrections (misspellings that should always be fixed)
NAME_CORRECTIONS = {
    "Pronzy, Max": "Prozny, Max",
}

# Per-game corrections: {GameID_prefix: {column: {wrong: right}}}
# Use this for one-off data entry errors scoped to a single game.
GAME_CORRECTIONS = {
    "20260530-Macon-3": {"Batter": {"Eberly, Keller": "Lawley, Chase"}},
}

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

    return sanitize_pitch_types(df)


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
    ftp.connect(FTP_HOST, FTP_PORT, timeout=30)
    ftp.login(FTP_USER, FTP_PASSWORD)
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
            if "GameID" not in df.columns:
                df["GameID"] = gid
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
                print(f"Cache loaded ({len(existing_ids)} game(s)). Checking FTP + local for new games…")
                _load_msg = "Checking FTP for new games…"
                new_df   = _pull_from_ftp(skip_ids=existing_ids)
                _load_msg = "Checking local csvs for new games…"
                local_df = _load_local_csvs()  # always load all local — local overrides cache+FTP
                combined = _merge_preferring_local(existing, new_df, local_df)
                if combined is not None and combined is not existing:
                    _load_msg = "Updating cache with new games…"
                    _save_cache(combined)
                    _df = combined
                    added = (new_df["GameID"].nunique() if new_df is not None and "GameID" in new_df.columns else 0) + \
                            (local_df["GameID"].nunique() if local_df is not None and "GameID" in local_df.columns else 0)
                    print(f"Added/updated {added} game(s). Cache updated.")
                else:
                    _df = existing
                    print("Already up to date.")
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


@app.route("/api/generate", methods=["POST"])
def api_generate():
    data   = request.json or {}
    team   = data.get("team", "")
    kind   = data.get("type", "")
    player = data.get("player", "")
    game   = data.get("game", "")

    if _df is None:
        return jsonify({"error": "Data not loaded yet"}), 503

    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    tmp.close()
    out = tmp.name

    try:
        if kind == "team":
            scope     = _df[_df["PitcherTeam"] == team] if team else _df
            df_report = scope if game == "season" else scope[scope["GameID"].astype(str) == game]
            build_opponent_team_pdf(df_report, out)
            dl_name = f"{team}_scouting_{game}.pdf"

        elif kind == "pitcher":
            scope = _df[_df["PitcherTeam"] == team] if team else _df
            raw   = sorted(scope["Pitcher"].dropna().unique().tolist())
            _, vmap = merge_by_last_name(raw)
            df_p  = scope[scope["Pitcher"].isin(vmap.get(player, [player]))]
            if game == "season":
                df_report, gdate = df_p, "Season Long"
            else:
                df_report = df_p[df_p["GameID"].astype(str) == game]
                gdate = str(df_report["Date"].iloc[0]) if "Date" in df_report.columns and len(df_report) else game
            build_pdf(df_report, player, game, gdate, out)
            safe = player.replace(",", "").replace(" ", "_")
            dl_name = f"{safe}_{game}.pdf"

        elif kind == "hitter":
            scope = _df[_df["BatterTeam"] == team] if team and "BatterTeam" in _df.columns else _df
            raw   = sorted(scope["Batter"].dropna().unique().tolist())
            _, vmap = merge_by_last_name(raw)
            df_b  = scope[scope["Batter"].isin(vmap.get(player, [player]))]
            if game == "season":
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
    kind = request.args.get("type", "hitter")
    team = request.args.get("team", "")
    game = request.args.get("game", "")

    if _df is None:
        return jsonify([])

    df = _df.copy()
    if game:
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
                })

    else:  # pitcher — one row per pitcher+pitch type
        from generate_reports import compute_stuff_plus
        scope = df[df["PitcherTeam"] == team] if team else df
        team_col = "PitcherTeam" if "PitcherTeam" in scope.columns else None
        team_groups = scope[team_col].dropna().unique().tolist() if team_col else [""]
        for tg in team_groups:
            tscope = scope[scope[team_col] == tg] if team_col else scope
            raw = sorted(tscope["Pitcher"].dropna().unique().tolist())
            display_list, variants_map = merge_by_last_name(raw)
            for pitcher in display_list:
                grp = tscope[tscope["Pitcher"].isin(variants_map[pitcher])]
                if grp.empty or len(grp) < 5:
                    continue
                t = tg

                # Pitcher-level stats (ERA, WHIP, K%, BB%)
                k  = int((grp["KorBB"] == "Strikeout").sum()) if "KorBB" in grp.columns else 0
                bb = int((grp["KorBB"] == "Walk").sum())      if "KorBB" in grp.columns else 0
                pa_cols = [c for c in ["Inning","Top/Bottom","PAofInning"] if c in grp.columns]
                n_pa    = grp.groupby(pa_cols).ngroups if pa_cols else len(grp)
                outs_recorded = pd.to_numeric(grp["OutsOnPlay"], errors="coerce").fillna(0).sum() if "OutsOnPlay" in grp.columns else 0
                ip = outs_recorded / 3
                runs_scored  = pd.to_numeric(grp["RunsScored"], errors="coerce").fillna(0).sum() if "RunsScored" in grp.columns else 0
                hits_allowed = int(grp["PlayResult"].isin(["Single","Double","Triple","HomeRun"]).sum()) if "PlayResult" in grp.columns else 0
                era  = round(runs_scored / ip * 9, 2) if ip > 0 else None
                whip = round((hits_allowed + bb) / ip, 2) if ip > 0 else None
                k_pct  = round(k  / n_pa * 100, 1) if n_pa else None
                bb_pct = round(bb / n_pa * 100, 1) if n_pa else None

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
                        "whip":       whip,
                        "k_pct":      k_pct,
                        "bb_pct":     bb_pct,
                    })

    return jsonify(rows)


@app.route("/api/pitcher_availability")
def api_pitcher_availability():
    if _df is None:
        return jsonify({"games": [], "pitchers": []})
    team = request.args.get("team", "")
    if not team:
        return jsonify({"games": [], "pitchers": []})

    scope = _df[_df["PitcherTeam"] == team].copy()
    if scope.empty:
        return jsonify({"games": [], "pitchers": []})

    # Parse dates
    if "Date" in scope.columns:
        scope["_date"] = pd.to_datetime(scope["Date"], errors="coerce")
    else:
        scope["_date"] = pd.to_datetime(scope["GameID"].astype(str).str[:8], format="%Y%m%d", errors="coerce")

    # Build game list sorted by date, take last 8
    game_dates = {}
    for gid, grp in scope.groupby("GameID"):
        d = grp["_date"].dropna()
        game_dates[str(gid)] = d.iloc[0] if len(d) else None

    sorted_games = sorted(game_dates.items(),
                          key=lambda x: x[1] if x[1] is not None else pd.Timestamp.min)[-8:]
    game_ids  = [g[0] for g in sorted_games]
    game_list = [{"id": gid, "label": d.strftime("%m/%d") if d is not None else gid[:8]}
                 for gid, d in sorted_games]

    today = pd.Timestamp.now().normalize()
    pitchers_out = []

    for pitcher, pgrp in scope.groupby("Pitcher"):
        if pd.isna(pitcher):
            continue
        outings = {}
        last_date = None
        appeared = False
        for gid in game_ids:
            g = pgrp[pgrp["GameID"] == gid]
            if len(g) == 0:
                outings[gid] = None
            else:
                appeared = True
                pitches = len(g)
                outs = pd.to_numeric(g["OutsOnPlay"], errors="coerce").fillna(0).sum()
                ip   = round(float(outs) / 3, 1)
                outings[gid] = {"pitches": int(pitches), "ip": ip}
                d = game_dates.get(gid)
                if d is not None and (last_date is None or d > last_date):
                    last_date = d

        if not appeared:
            continue

        days_rest = int((today - last_date).days) if last_date is not None else None
        pitchers_out.append({
            "name":      str(pitcher),
            "outings":   outings,
            "days_rest": days_rest,
        })

    pitchers_out.sort(key=lambda x: -(x["days_rest"] if x["days_rest"] is not None else 0))
    return jsonify({"games": game_list, "pitchers": pitchers_out})


@app.route("/api/leaderboard/games")
def api_leaderboard_games():
    """Games available for leaderboard filtering."""
    if _df is None:
        return jsonify([])
    games = []
    if "GameID" in _df.columns:
        date_col = "Date" if "Date" in _df.columns else None
        for gid, grp in _df.groupby("GameID"):
            raw = grp[date_col].iloc[0] if date_col else None
            date = str(raw) if raw and pd.notna(raw) else ""
            label = f"{date}  |  {gid}" if date else str(gid)
            games.append({"id": str(gid), "label": label})
        games.sort(key=lambda x: x["label"])
    games.insert(0, {"id": "", "label": "Season Long"})
    return jsonify(games)


@app.route("/api/pitch_log")
def api_pitch_log():
    """Per-pitch data for a single pitcher, used by the Explore tab."""
    if _df is None:
        return jsonify([])

    team   = request.args.get("team", "")
    player = request.args.get("player", "")
    game   = request.args.get("game", "season")

    scope = _df[_df["PitcherTeam"] == team] if team else _df
    raw   = sorted(scope["Pitcher"].dropna().unique().tolist())
    _, vmap = merge_by_last_name(raw)
    df_p = scope[scope["Pitcher"].isin(vmap.get(player, [player]))]

    if game and game != "season" and "GameID" in df_p.columns:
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
        rows.append(row)

    return jsonify(rows)


if __name__ == "__main__":
    threading.Thread(target=_load, daemon=True).start()
    threading.Timer(1.2, lambda: __import__("webbrowser").open("http://localhost:5000")).start()
    app.run(host="0.0.0.0", port=5000, debug=False)
