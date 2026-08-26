# Macon Bacon Analytics

A TrackMan pitch-data pipeline: pulls game CSVs (from FTP or a local folder),
builds pitcher/hitter scouting reports as PDFs, and serves an interactive
web dashboard with a 3D pitch simulator.

This repo ships with **no real player or game data** — `examples/` has a
small fabricated sample game so you can try everything out immediately.

## Setup

```
pip install -r requirements.txt
cp config.example.py config.py
```

`config.py` holds FTP credentials and any name-correction overrides; it's
gitignored and stays local. You don't need real credentials to try the demo.

## Try it with the sample data

```
mkdir -p csvs
cp examples/20260615-DemoField-1.csv csvs/
cp examples/roster.csv roster.csv
cp examples/numbers.csv numbers.csv
```

Then either:

- **Web dashboard:** `python app.py`, then open http://localhost:5000
  (FTP will fail silently with placeholder credentials — it falls back to
  whatever's in `csvs/` automatically).
- **PDF reports:** `python generate_reports.py --csv-dir csvs --reports-dir reports`

## Using your own data

Drop your own TrackMan CSVs into `csvs/` (filenames must start with the
game date as `YYYYMMDD-...`, e.g. `20260530-Macon-3.csv` — the app reads
the game date from the filename, and the report/reclassify calendars won't
show a game whose filename doesn't start with a date). Optionally add `roster.csv`
(player heights, used for arm-angle calculations) and `numbers.csv` (jersey
numbers) in the same format as the files in `examples/`. To pull from your
own TrackMan FTP feed automatically, fill in `FTP_USER`/`FTP_PASSWORD` in
`config.py`.

Anything containing real player names or game data (`csvs/`, `roster.csv`,
`numbers.csv`, `season_data.csv`, `logs/`, `reports/`, `config.py`) is
gitignored and never pushed.

## More docs

See [pitch_simulator_guide.md](pitch_simulator_guide.md) for how the 3D
pitch simulator's physics engine works.
