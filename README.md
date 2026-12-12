# Are NFL Betting Lines Accurate?

CSE 163 final project by Rishabh Sood. This project tests whether NFL
closing point spreads and moneylines are accurate, using nflverse data for
regular season games from 2006 to 2025, plus 2026 games as they are played.
It answers four research questions:

- a. Are moneylines well calibrated? (`stats_analysis.py`)
- b. Do favorites cover the spread half the time? (`stats_analysis.py`)
- c. Does the market overreact to blowouts? (`stats_analysis.py`)
- d. Can a model pick who covers better than the 52.4% break-even rate?
  (`cover_model.py`)

The report explains the methods and results. This file explains how to
run the code.

## 1. Setup

You need Python 3.10 or newer (the code uses type hints like `int | None`)
and these packages:

```
pip install pandas matplotlib seaborn scipy scikit-learn
```

or, from the repository folder:

```
pip install -r requirements.txt
```

I ran everything with Python 3.13, pandas 3.0.5, matplotlib 3.11.2,
seaborn 0.13.2, scipy 1.18.1, and scikit-learn 1.9.1.

**No data download is needed.** The code reads the data straight from the
nflverse links in Section 4, so you need an internet connection. There is
no account, API key, or extra package to install.

## 2. Files

| File | What it does |
|---|---|
| `data_prep.py` | Shared module (not run on its own). Holds the data links and settings, loads the nflverse data, and builds the cleaned games table, the team-level table (two rows per game), and the team EPA table that every other file uses. |
| `eda.py` | Runnable. The exploratory data analysis: prints data sizes, missing values, summaries, and assumption checks, and saves the five EDA plots. |
| `stats_analysis.py` | Runnable. Answers questions a, b, and c with binomial and chi-square tests, Bonferroni corrections, and a rerun without 2020, and saves three plots. |
| `cover_model.py` | Runnable. Answers question d: builds pre-game features, tunes 14 models, tests the chosen model on 2025 and the 2026 games played so far, and saves three plots. |
| `eda_test.py` | Runnable tests (19 test functions) for `data_prep.py` and `eda.py`. |
| `analysis_test.py` | Runnable tests (20 test functions) for `stats_analysis.py`, `cover_model.py`, and `load_study_games` in `data_prep.py`. |
| `test_games.csv`, `test_pbp.csv` | Small hand-made data files with known answers, used by the test files. |
| `requirements.txt` | The packages to install. |
| `eda_output.txt`, `stats_output.txt`, `model_output.txt` | Saved copies of what `eda.py`, `stats_analysis.py`, and `cover_model.py` print, from the run used in the report (data as of December 7, 2026), so you can compare your output. |
| `*.png` | The figures the programs save (listed in Section 3). They are included so you can see them without running anything. |

## 3. How to run

1. Download or clone this repository and open a terminal in its folder:

   ```
   git clone https://github.com/rsood7-bus/nfl-betting-lines.git
   cd nfl-betting-lines
   ```

2. Install the packages from Section 1.

3. Run the tests. Each prints `All tests passed!` and needs no internet.
   Run them from the repository folder so they can find the test CSV files:

   ```
   python eda_test.py
   python analysis_test.py
   ```

4. Run the analyses. Each prints its results to the terminal and saves its
   plots in the folder it is run from. They can run in any order.

   | Command | Reads | Time | Saves |
   |---|---|---|---|
   | `python stats_analysis.py` | Schedules only | A few seconds | `calibration_tests.png`, `cover_tests.png`, `blowout_rates.png` |
   | `python cover_model.py` | Schedules and 21 seasons of play-by-play (about 390 MB) | About 1 minute on a fast connection, mostly downloading | `model_validation.png`, `model_test.png`, `live_accuracy.png` |
   | `python eda.py` | Schedules and 20 seasons of play-by-play | About 1 minute on a fast connection, mostly downloading | `calibration.png`, `cover_margin.png`, `home_field.png`, `epa_distribution.png`, `epa_vs_margin.png` |

   To save the printed results to a file, add `> output.txt` to the end of
   a command.

No file paths need to be changed. All the data links and settings (seasons,
the 14-point blowout cutoff, and so on) are constants at the top of
`data_prep.py`.

## 4. Data

- Schedules (one row per game, with scores and closing betting lines):
  https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv
- Play-by-play (one row per play, one file per season; change the year):
  https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_2025.csv.gz
- Column descriptions:
  https://cloud.r-project.org/web/packages/nflreadr/vignettes/dictionary_schedules.html
  and
  https://cloud.r-project.org/web/packages/nflreadr/vignettes/dictionary_pbp.html

## 5. Things to know about reproducing the results

- **The data changes over time.** nflverse adds 2026 games every week and
  sometimes revises older files. The numbers in my report come from the
  files as of December 7, 2026 (2026 season through week 13). The results
  for 2006 to 2025 should match exactly, but the 2026 live results will
  include any games played after that date.
- **The models are reproducible.** The random forest and gradient boosting
  models use `random_state=1`, so the same data always gives the same
  models and the same accuracy.
- If your internet connection is slow, `cover_model.py` and `eda.py` will
  take longer, since most of their time is spent downloading the
  play-by-play files.
