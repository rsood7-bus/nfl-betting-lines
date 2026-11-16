# Are NFL Betting Lines Accurate?

CSE 163 final project by Rishabh Sood. This project tests whether NFL closing
point spreads and moneylines are accurate, using nflverse data for regular
season games from 2006 to 2025, plus 2026 games as they are played.

## Files

| File | What it does |
|---|---|
| `data_prep.py` | Loads the nflverse data and builds the cleaned games, team-level, and team EPA tables |
| `eda.py` | Runs the exploratory data analysis: prints every result and saves the five plots |
| `eda_test.py` | Tests the functions in `data_prep.py` and `eda.py` with assert statements |
| `test_games.csv`, `test_pbp.csv` | Small hand-made files with known answers, used by `eda_test.py` |

## How to run

```
pip install pandas matplotlib seaborn
python eda.py
python eda_test.py
```

`eda.py` downloads the data straight from nflverse, so it needs an internet
connection and takes about a minute. It saves `calibration.png`,
`cover_margin.png`, `home_field.png`, `epa_distribution.png`, and
`epa_vs_margin.png` in the folder it is run from.

## Data

- Schedules (one row per game):
  https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv
- Play-by-play (one row per play, one file per season, change the year):
  https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_2025.csv.gz
- Column descriptions:
  https://cloud.r-project.org/web/packages/nflreadr/vignettes/dictionary_schedules.html
  and
  https://cloud.r-project.org/web/packages/nflreadr/vignettes/dictionary_pbp.html
