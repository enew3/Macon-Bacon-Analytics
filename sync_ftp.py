"""
FTP Sync — downloads new Trackman CSVs from the server.
Edit the CONFIG section below with your FTP credentials.
Run manually or via run_all.bat / Task Scheduler.
"""

import ftplib
import os
import sys
import json
import argparse
from datetime import datetime

# ── CONFIG ──────────────────────────────────────────────────────────────────
from config import FTP_USER, FTP_PASSWORD
FTP_HOST     = "ftp.trackmanbaseball.com"
FTP_PORT     = 21
FTP_REMOTE_DIR = "/v3/2026"            # CSVs live under v3/Year/Month/Day/
LOCAL_CSV_DIR  = r"csvs"

USE_SFTP = False

# Trackman also exports player-positioning CSVs — skip those
SKIP_PATTERNS = ["playerposition", "player_position", "positions", "playertracking",
                  "_bp", "-bp", "battingpractice", "batting_practice", "private"]
# ────────────────────────────────────────────────────────────────────────────

SYNC_LOG = "synced_files.json"


def load_synced():
    if os.path.exists(SYNC_LOG):
        with open(SYNC_LOG) as f:
            return set(json.load(f))
    return set()


def save_synced(synced):
    with open(SYNC_LOG, "w") as f:
        json.dump(list(synced), f, indent=2)


def _walk_ftp(ftp, remote_dir, depth=0):
    """Recursively yield all .csv file paths under remote_dir."""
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
        is_dir = line[0] == "d" or line[0] == "D"
        full_path = f"{remote_dir.rstrip('/')}/{name}"
        if is_dir:
            yield from _walk_ftp(ftp, full_path, depth + 1)
        elif name.lower().endswith(".csv"):
            if not any(p in name.lower() for p in SKIP_PATTERNS):
                yield full_path


def _prefer_verified(csv_paths):
    """For each game, return the verified CSV if available, else unverified.

    Groups paths by directory + base game name (stripping '_unverified'),
    then picks the verified version when both exist.
    """
    import re
    from collections import defaultdict

    groups = defaultdict(list)
    for path in csv_paths:
        dir_part = "/".join(path.split("/")[:-1])
        fname    = path.split("/")[-1]
        base     = re.sub(r"_unverified\.csv$", ".csv", fname, flags=re.IGNORECASE)
        groups[f"{dir_part}/{base}"].append(path)

    preferred = []
    for paths in groups.values():
        verified = [p for p in paths if "_unverified" not in p.lower()]
        preferred.append(verified[0] if verified else paths[0])
    return preferred


def sync_ftp(host, port, user, password, remote_dir, local_dir, dry_run=False):
    os.makedirs(local_dir, exist_ok=True)
    synced    = load_synced()
    new_count = 0

    print(f"Connecting to FTP: {host}:{port}...")
    ftp = ftplib.FTP()
    ftp.connect(host, port, timeout=30)
    ftp.login(user, password)
    ftp.set_pasv(True)   # passive mode — required by most modern FTP servers

    print(f"Scanning {remote_dir} recursively for CSVs...")
    all_paths = list(_walk_ftp(ftp, remote_dir))
    csv_paths = _prefer_verified(all_paths)
    print(f"Found {len(all_paths)} CSV(s) on server, {len(csv_paths)} after preferring verified.")

    for remote_path in csv_paths:
        if remote_path in synced:
            continue

        # Mirror date folder structure: /v3/YYYY/MM/DD/file.csv → csvs/YYYY-MM-DD/file.csv
        parts = remote_path.lstrip("/").split("/")
        if len(parts) >= 5:
            year, month, day, filename = parts[1], parts[2], parts[3], parts[4]
            date_folder = f"{year}-{month}-{day}"
            dest_dir = os.path.join(local_dir, date_folder)
        else:
            dest_dir = local_dir
            filename = parts[-1]
        os.makedirs(dest_dir, exist_ok=True)
        local_path = os.path.join(dest_dir, filename)

        if os.path.exists(local_path):
            synced.add(remote_path)
            continue

        if dry_run:
            print(f"  [dry-run] Would download: {remote_path}")
        else:
            print(f"  Downloading: {remote_path} ...", end=" ", flush=True)
            with open(local_path, "wb") as f:
                ftp.retrbinary(f"RETR {remote_path}", f.write)
            print("done")
            synced.add(remote_path)
            new_count += 1

    ftp.quit()
    if not dry_run:
        save_synced(synced)

    print(f"\nSync complete. {new_count} new file(s) downloaded.")
    return new_count


def sync_sftp(host, port, user, password, remote_dir, local_dir, dry_run=False):
    try:
        import paramiko
    except ImportError:
        print("ERROR: paramiko not installed. Run: pip install paramiko")
        sys.exit(1)

    os.makedirs(local_dir, exist_ok=True)
    synced    = load_synced()
    new_count = 0

    print(f"Connecting to SFTP: {host}:{port}...")
    transport = paramiko.Transport((host, port))
    transport.connect(username=user, password=password)
    sftp = paramiko.SFTPClient.from_transport(transport)
    sftp.chdir(remote_dir)

    files = sftp.listdir_attr(".")
    csv_files = [f for f in files if f.filename.lower().endswith(".csv")]
    print(f"Found {len(csv_files)} CSV(s) on server.")

    for f_attr in csv_files:
        name        = f_attr.filename
        remote_path = f"{remote_dir.rstrip('/')}/{name}"
        if remote_path in synced:
            continue

        local_path = os.path.join(local_dir, name)
        if os.path.exists(local_path):
            synced.add(remote_path)
            continue

        if dry_run:
            print(f"  [dry-run] Would download: {name}")
        else:
            print(f"  Downloading: {name} ...", end=" ", flush=True)
            sftp.get(name, local_path)
            print("done")
            synced.add(remote_path)
            new_count += 1

    sftp.close()
    transport.close()

    if not dry_run:
        save_synced(synced)

    print(f"\nSync complete. {new_count} new file(s) downloaded.")
    return new_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sync Trackman CSVs from FTP/SFTP server")
    parser.add_argument("--dry-run", action="store_true", help="List new files without downloading")
    parser.add_argument("--host",     default=FTP_HOST)
    parser.add_argument("--port",     default=FTP_PORT, type=int)
    parser.add_argument("--user",     default=FTP_USER)
    parser.add_argument("--password", default=FTP_PASSWORD)
    parser.add_argument("--remote",   default=FTP_REMOTE_DIR)
    parser.add_argument("--local",    default=LOCAL_CSV_DIR)
    parser.add_argument("--sftp",     action="store_true", default=USE_SFTP)
    args = parser.parse_args()

    if args.sftp:
        sync_sftp(args.host, args.port, args.user, args.password,
                  args.remote, args.local, dry_run=args.dry_run)
    else:
        sync_ftp(args.host, args.port, args.user, args.password,
                 args.remote, args.local, dry_run=args.dry_run)
