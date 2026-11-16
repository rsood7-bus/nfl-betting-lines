"""
Rishabh Sood
CSE 163 AF
This program runs the exploratory data analysis for my project on NFL
betting lines. It loads the nflverse schedules and play-by-play data,
reports their size and missing values, summarizes the variables of
interest, checks the assumptions of the statistical tests planned for each
research question, and saves five plots as png files. Used Claude to help
debug the code.
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from data_prep import (PBP_COLUMNS, add_betting_columns, add_previous_result,
                       build_team_games, clean_games, count_old_abbreviations,
                       join_epa, load_games, load_pbp, select_plays,
                       team_game_epa)


SCHEDULES_URL = ("https://github.com/nflverse/nflverse-data/releases/"
                 "download/schedules/games.csv")
PBP_BASE_URL = ("https://github.com/nflverse/nflverse-data/releases/"
                "download/pbp/")
FIRST_SEASON = 2006
LAST_SEASON = 2025
LIVE_SEASON = 2026
BLOWOUT = 14
BIG_SPREAD = 7
GAME_COLUMNS = ["result", "spread_line", "home_moneyline", "away_moneyline",
                "total_line", "div_game", "roof", "temp", "wind",
                "home_rest", "away_rest"]
QUANT_COLUMNS = ["result", "spread_line", "cover_margin", "home_prob",
                 "total_line", "temp", "wind"]


def count_columns(path: str) -> int:
    """
    Returns the number of columns in the CSV at the given file path or
    URL, without loading any of its rows.
    """
    return len(pd.read_csv(path, nrows=0).columns)


def missing_summary(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """
    Returns a DataFrame indexed by the given column names, with the number
    of missing values in each column (missing) and the percent of rows
    that are missing it (percent).
    """
    missing = data[columns].isna().sum()
    return pd.DataFrame({"missing": missing,
                         "percent": missing / len(data) * 100})


def missing_by_group(data: pd.DataFrame, column: str,
                     group: str) -> pd.Series:
    """
    Returns the percent of rows missing the given column within each value
    of the group column, indexed by the group's values.
    """
    is_missing = data[column].isna()
    return is_missing.groupby(data[group]).mean() * 100


def outcome_counts(games: pd.DataFrame) -> pd.Series:
    """
    Returns the number of games where the favorite covered the spread, the
    underdog covered, the game was a push, and the spread was 0 (no
    favorite). A push in a game with a spread of 0 is counted only as a
    spread of 0. Expects the columns from add_betting_columns.
    """
    has_favorite = games["spread_line"] != 0
    decided = has_favorite & ~games["push"]
    return pd.Series({
        "Favorite covered": games["favorite_covered"].sum(),
        "Underdog covered": (decided & ~games["favorite_covered"]).sum(),
        "Push": (has_favorite & games["push"]).sum(),
        "Spread of 0": (~has_favorite).sum()
    })


def favorites_agree(games: pd.DataFrame) -> float:
    """
    Returns the fraction of games where the team favored by the spread is
    also favored by the moneyline. Games missing a moneyline and games
    with a spread of 0 are left out. Expects the columns from
    add_betting_columns.
    """
    data = games[games["home_prob"].notna() & (games["spread_line"] != 0)]
    home_spread_favorite = data["spread_line"] > 0
    home_moneyline_favorite = data["home_prob"] > 0.5
    return (home_spread_favorite == home_moneyline_favorite).mean()


def calibration_table(games: pd.DataFrame) -> pd.DataFrame:
    """
    Groups games into bins by the home team's implied win probability
    (0 to 10%, 10 to 20%, and so on, labeled by the lower edge in percent)
    and returns a DataFrame indexed by bin with the number of games
    (games), the average implied probability (avg_implied), the actual
    home win rate (win_rate), and the standard deviation of the implied
    probabilities in the bin (implied_std, missing for a bin with one
    game). Games without a home_prob and tied games are left out. Expects
    the columns from add_betting_columns.
    """
    data = games[games["home_prob"].notna() & (games["result"] != 0)].copy()
    data["prob_bin"] = (data["home_prob"] * 10).astype(int) * 10
    grouped = data.groupby("prob_bin")
    return pd.DataFrame({
        "games": grouped["home_win"].count(),
        "avg_implied": grouped["home_prob"].mean(),
        "win_rate": grouped["home_win"].mean(),
        "implied_std": grouped["home_prob"].std()
    })


def favorite_cover_rates(games: pd.DataFrame,
                         big_spread: int) -> pd.DataFrame:
    """
    Returns a DataFrame indexed by group with the number of games (games)
    and the rate at which the favorite covered the spread (cover_rate),
    for all games, home underdog games (the away team favored), divisional
    games, and games with a favorite of at least big_spread points. Pushes
    and games with a spread of 0 are left out. Expects the columns from
    add_betting_columns.
    """
    decided = games[~games["push"] & (games["spread_line"] != 0)]
    is_big = decided["spread_line"].abs() >= big_spread
    groups = {
        "All games": decided,
        "Home underdogs": decided[decided["spread_line"] < 0],
        "Divisional games": decided[decided["div_game"] == 1],
        f"Favorites of {big_spread}+": decided[is_big]
    }
    counts = {}
    rates = {}
    for name, group in groups.items():
        counts[name] = len(group)
        rates[name] = group["favorite_covered"].mean()
    return pd.DataFrame({"games": counts, "cover_rate": rates})


def home_field_by_season(games: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame indexed by season with the average home margin of
    victory (avg_margin), the average number of points the home team was
    favored by (avg_spread), and the home team's win rate (home_win_rate,
    with ties counted as not winning). Expects the columns from
    add_betting_columns.
    """
    grouped = games.groupby("season")
    return pd.DataFrame({
        "avg_margin": grouped["result"].mean(),
        "avg_spread": grouped["spread_line"].mean(),
        "home_win_rate": grouped["home_win"].mean()
    })


def blowout_table(team_games: pd.DataFrame, is_home: bool) -> pd.DataFrame:
    """
    Builds the table for the chi-square test in research question c. Uses
    only home team rows if is_home is True, or only away team rows
    otherwise, so that each game is counted once, and leaves out pushes.
    Returns a DataFrame indexed by prev_result with the observed number of
    teams that covered (covered) and did not cover (not_covered) in the
    next game, and the numbers expected if every group covered at the same
    overall rate (expected_covered and expected_not_covered). Expects the
    columns from add_previous_result.
    """
    is_side = team_games["is_home"] == is_home
    side = team_games[is_side & ~team_games["push"]]
    grouped = side.groupby("prev_result")["covered"]
    totals = grouped.count()
    covered = grouped.sum()
    overall_rate = covered.sum() / totals.sum()
    return pd.DataFrame({
        "covered": covered,
        "not_covered": totals - covered,
        "expected_covered": totals * overall_rate,
        "expected_not_covered": totals * (1 - overall_rate)
    })


def count_decided_games(games: pd.DataFrame, season: int) -> int:
    """
    Returns the number of games in the given season that did not land
    exactly on the spread (were not pushes). Expects the columns from
    add_betting_columns.
    """
    in_season = games[games["season"] == season]
    return len(in_season[~in_season["push"]])


def plot_calibration(table: pd.DataFrame) -> None:
    """
    Plots the actual home win rate against the average implied win
    probability for each bin of the given calibration table, with a dashed
    diagonal where the two are equal, and saves it to calibration.png.
    """
    sns.lineplot(data=table, x="avg_implied", y="win_rate", marker="o",
                 label="Actual home win rate")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray",
             label="Perfect calibration")
    plt.title("Home Win Rate vs. Moneyline Implied Probability")
    plt.xlabel("Average implied home win probability in each 10% bin")
    plt.ylabel("Actual home win rate")
    plt.legend()
    plt.savefig("calibration.png", bbox_inches="tight")
    plt.clf()


def plot_cover_margin(games: pd.DataFrame) -> None:
    """
    Plots a histogram of the home team's margin minus the spread line, with
    a dashed line at 0 (a push), and saves it to cover_margin.png.
    """
    sns.histplot(data=games, x="cover_margin", binwidth=1, binrange=(-40, 40))
    plt.axvline(0, color="red", linestyle="--", label="Margin equals spread")
    plt.title("Home Margin Relative to the Closing Spread")
    plt.xlabel("Home margin minus spread line (points)")
    plt.ylabel("Number of games")
    plt.legend()
    plt.savefig("cover_margin.png", bbox_inches="tight")
    plt.clf()


def plot_home_field(by_season: pd.DataFrame) -> None:
    """
    Plots the average home margin and the average home spread for each
    season in the given table and saves it to home_field.png.
    """
    sns.lineplot(data=by_season, x="season", y="avg_margin", marker="o",
                 label="Average home margin of victory")
    sns.lineplot(data=by_season, x="season", y="avg_spread", marker="o",
                 label="Average home spread line")
    plt.axhline(0, color="gray", linewidth=1)
    plt.xticks(range(FIRST_SEASON, LAST_SEASON + 1, 2))
    plt.ylim(-0.5, 4.5)
    plt.title("Home-Field Advantage by Season")
    plt.xlabel("Season")
    plt.ylabel("Points")
    plt.legend(loc="upper center")
    plt.savefig("home_field.png", bbox_inches="tight")
    plt.clf()


def plot_epa_distribution(plays: pd.DataFrame) -> None:
    """
    Plots the distribution of EPA per play for pass plays and run plays,
    each scaled to its own total so their shapes can be compared, and saves
    it to epa_distribution.png.
    """
    sns.histplot(data=plays, x="epa", hue="play_type", binwidth=0.25,
                 binrange=(-6, 6), stat="density", common_norm=False,
                 element="step")
    plt.title("Distribution of EPA per Play, 2006-2025")
    plt.xlabel("Expected points added (EPA) on the play")
    plt.ylabel("Density")
    plt.savefig("epa_distribution.png", bbox_inches="tight")
    plt.clf()


def plot_epa_vs_margin(joined: pd.DataFrame) -> None:
    """
    Plots each team's margin of victory against its net EPA per play in
    the same game, with a fitted regression line, and saves it to
    epa_vs_margin.png.
    """
    sns.regplot(data=joined, x="net_epa", y="margin",
                scatter_kws={"alpha": 0.1, "s": 5},
                line_kws={"color": "red"})
    plt.title("Game Margin vs. Net EPA per Play")
    plt.xlabel("Net EPA per play (offense minus defense allowed)")
    plt.ylabel("Margin of victory (points)")
    plt.savefig("epa_vs_margin.png", bbox_inches="tight")
    plt.clf()


def main():
    sns.set_theme()
    pd.set_option("display.width", 120)
    pd.set_option("display.max_columns", None)

    print("========== Schedules dataset ==========")
    raw_games = load_games(SCHEDULES_URL)
    print(f"Full file: {raw_games.shape[0]} rows, {raw_games.shape[1]} "
          f"columns, seasons {raw_games['season'].min()}-"
          f"{raw_games['season'].max()}")
    games = add_betting_columns(clean_games(raw_games, FIRST_SEASON,
                                            LAST_SEASON))
    before_renaming = raw_games[raw_games["game_id"].isin(games["game_id"])]
    print("Team slots in the study sample that used old abbreviations "
          f"(OAK, SD, STL) before renaming: "
          f"{count_old_abbreviations(before_renaming)}")
    print(f"Study sample (regular season {FIRST_SEASON}-{LAST_SEASON}, "
          f"played, not neutral site): {len(games)} games")
    print(f"Each game_id appears once: {games['game_id'].is_unique}")
    print()
    print("Missing values in the study sample:")
    print(missing_summary(games, GAME_COLUMNS))
    print()
    by_season = missing_by_group(games, "home_moneyline", "season")
    print("Seasons with missing moneylines (% of games):")
    print(by_season[by_season > 0])
    has_moneyline = games["home_moneyline"].notna()
    print("Average absolute spread, games missing moneylines: "
          f"{games.loc[~has_moneyline, 'spread_line'].abs().mean():.2f}")
    print("Average absolute spread, games with moneylines: "
          f"{games.loc[has_moneyline, 'spread_line'].abs().mean():.2f}")
    print()
    print("Missing temperature by roof type (% of games):")
    print(missing_by_group(games, "temp", "roof"))
    print()
    print("Seven-number summaries:")
    print(games[QUANT_COLUMNS].describe().T)
    print()
    print("Games with the highest wind values:")
    windiest = games.sort_values("wind", ascending=False)
    print(windiest[["game_id", "wind", "temp", "roof"]].head(4))
    print()
    print("Spread outcomes:")
    print(outcome_counts(games))
    print()
    print("Home team cover results (pushes left out):")
    print(games.loc[~games["push"], "home_covered"].value_counts())
    print()
    print("Divisional games (1 = divisional):")
    print(games["div_game"].value_counts())
    print()
    print("Roof types:")
    print(games["roof"].value_counts())
    print()
    print("Fraction of games where the spread and moneyline agree on the "
          f"favorite: {favorites_agree(games):.4f}")
    print()
    print("Home-field advantage by season:")
    home_field = home_field_by_season(games)
    print(home_field)
    print()

    print("========== Play-by-play dataset ==========")
    seasons = list(range(FIRST_SEASON, LAST_SEASON + 1))
    pbp_columns = count_columns(f"{PBP_BASE_URL}play_by_play_"
                                f"{LAST_SEASON}.csv.gz")
    pbp = load_pbp(PBP_BASE_URL, seasons)
    print(f"Play-by-play {FIRST_SEASON}-{LAST_SEASON}: {len(pbp)} rows, "
          f"{pbp_columns} columns per file ({len(PBP_COLUMNS)} loaded)")
    print()
    print("Missing values in the loaded columns:")
    print(missing_summary(pbp, PBP_COLUMNS))
    print()
    print("Play types (all rows):")
    print(pbp["play_type"].value_counts(dropna=False))
    print()
    print("Season types (all rows):")
    print(pbp["season_type"].value_counts())
    print()
    plays = select_plays(pbp)
    print(f"Regular season pass and run plays with EPA: {len(plays)}")
    print("Missing values among these plays:")
    print(missing_summary(plays, ["posteam", "defteam", "epa"]))
    print()
    print("Seven-number summary of EPA per play by play type:")
    print(plays.groupby("play_type")["epa"].describe())
    print()
    epa = team_game_epa(pbp)
    print(f"Team-game EPA table: {len(epa)} rows")
    print(epa[["off_epa", "def_epa"]].describe().T)
    print()
    team_games = build_team_games(games)
    joined = join_epa(team_games, epa)
    print(f"Team-level table: {len(team_games)} rows "
          f"({len(games)} games x 2)")
    print("Missing EPA after joining to the team-level table:")
    print(missing_summary(joined, ["off_epa", "def_epa"]))
    print("Correlation between net EPA per play and margin: "
          f"{joined['net_epa'].corr(joined['margin']):.3f}")
    print()

    print("========== Result Validity assumption checks ==========")
    calibration = calibration_table(games)
    print("Question a, calibration bins:")
    print(calibration)
    print()
    print("Question b, favorite cover rates (pushes and spreads of 0 "
          "left out):")
    print(favorite_cover_rates(games, BIG_SPREAD))
    print()
    previous = add_previous_result(team_games, BLOWOUT)
    print("Question c, previous game results (team-level rows):")
    print(previous["prev_result"].value_counts())
    print()
    print("Question c, observed and expected counts, home team rows:")
    print(blowout_table(previous, True))
    print()
    print("Question c, observed and expected counts, away team rows:")
    print(blowout_table(previous, False))
    print()
    live = add_betting_columns(clean_games(raw_games, LIVE_SEASON,
                                           LIVE_SEASON))
    print(f"Question d, {LAST_SEASON} games that were not pushes: "
          f"{count_decided_games(games, LAST_SEASON)}")
    print(f"Question d, {LIVE_SEASON} games played so far: {len(live)}, "
          f"not pushes: {count_decided_games(live, LIVE_SEASON)}")

    plot_calibration(calibration)
    plot_cover_margin(games)
    plot_home_field(home_field)
    plot_epa_distribution(plays)
    plot_epa_vs_margin(joined)


if __name__ == "__main__":
    main()
