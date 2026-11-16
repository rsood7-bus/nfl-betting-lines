"""
Rishabh Sood
CSE 163 AF
This program tests the functions in data_prep.py and eda.py on two small
hand-made files, test_games.csv (11 games) and test_pbp.csv (11 plays),
where every expected answer was worked out by hand. Used Claude to help
debug the code.
"""

import math

import pandas as pd

from data_prep import (add_betting_columns, add_previous_result,
                       build_team_games, clean_games, count_old_abbreviations,
                       implied_probability, join_epa, select_plays,
                       team_game_epa)
from eda import (blowout_table, calibration_table, count_columns,
                 count_decided_games, favorite_cover_rates, favorites_agree,
                 home_field_by_season, missing_by_group, missing_summary,
                 outcome_counts)


TEST_GAMES = "test_games.csv"
TEST_PBP = "test_pbp.csv"
CLEAN_IDS = ["2024_01_BUF_KC", "2024_01_DEN_SEA", "2024_02_KC_DEN",
             "2024_02_SEA_BUF", "2024_03_BUF_DEN", "2024_03_KC_SEA",
             "2015_01_KC_OAK"]


def test_clean_games(raw: pd.DataFrame) -> None:
    """
    Tests the function clean_games.
    """
    games = clean_games(raw, 2006, 2025)
    # Drops the playoff, neutral site, unplayed, and 2005 games
    assert CLEAN_IDS == list(games["game_id"])
    # Renames OAK to its current abbreviation and leaves KC alone
    assert "LV" == games["home_team"].iloc[6]
    assert "KC" == games["away_team"].iloc[6]
    # Does not modify the original table
    assert 11 == len(raw)
    assert "OAK" == raw["home_team"].iloc[10]
    # Narrower season range
    assert ["2015_01_KC_OAK"] == list(clean_games(raw, 2015,
                                                  2015)["game_id"])


def test_count_old_abbreviations(raw: pd.DataFrame,
                                 games: pd.DataFrame) -> None:
    """
    Tests the function count_old_abbreviations.
    """
    assert 1 == count_old_abbreviations(raw)
    assert 0 == count_old_abbreviations(games)


def test_implied_probability() -> None:
    """
    Tests the function implied_probability.
    """
    odds = pd.Series([-150, 130, -110, 100, None])
    probabilities = implied_probability(odds)
    assert math.isclose(0.6, probabilities.iloc[0])
    assert math.isclose(100 / 230, probabilities.iloc[1])
    assert math.isclose(110 / 210, probabilities.iloc[2])
    assert math.isclose(0.5, probabilities.iloc[3])
    assert pd.isna(probabilities.iloc[4])


def test_add_betting_columns(games: pd.DataFrame) -> None:
    """
    Tests the function add_betting_columns.
    """
    home_prob = games["home_prob"]
    assert math.isclose(0.6 / (0.6 + 100 / 230), home_prob.iloc[0])
    # -110 on both sides is a coin flip once the margin is removed
    assert math.isclose(0.5, home_prob.iloc[5])
    # The game with no moneylines has no probability
    assert pd.isna(home_prob.iloc[3])
    assert [True, False, False, True, False, False,
            False] == list(games["home_win"])
    assert [17, -6, 0, 7, -14.5, 0, -17.5] == list(games["cover_margin"])
    assert [False, False, True, False, False, True,
            False] == list(games["push"])
    assert [True, False, False, True, False, False,
            False] == list(games["home_covered"])
    # Pushes and the spread of 0 game are not favorite covers
    assert [True, False, False, True, True, False,
            True] == list(games["favorite_covered"])


def test_build_team_games(games: pd.DataFrame) -> None:
    """
    Tests the function build_team_games.
    """
    team_games = build_team_games(games)
    assert 14 == len(team_games)
    assert 2 == (team_games["game_id"] == "2024_01_BUF_KC").sum()
    kc_at_den = team_games[(team_games["game_id"] == "2024_02_KC_DEN") &
                           (team_games["team"] == "KC")]
    assert 3 == kc_at_den["margin"].iloc[0]
    assert 3 == kc_at_den["team_spread"].iloc[0]
    assert not kc_at_den["is_home"].iloc[0]
    assert kc_at_den["push"].iloc[0]
    kc_2015 = team_games[(team_games["team"] == "KC") &
                         (team_games["season"] == 2015)]
    assert 20 == kc_2015["margin"].iloc[0]
    assert 2.5 == kc_2015["team_spread"].iloc[0]
    assert kc_2015["covered"].iloc[0]
    # Sorted by team, then date
    assert ["BUF", "BUF", "BUF"] == list(team_games["team"].iloc[0:3])
    assert ["2024-09-08", "2024-09-15",
            "2024-09-22"] == list(team_games["gameday"].iloc[0:3])


def test_add_previous_result(team_games: pd.DataFrame) -> None:
    """
    Tests the function add_previous_result.
    """
    previous = add_previous_result(team_games, 14)
    # 14 team-games minus each team's first game of its season
    assert 8 == len(previous)
    assert 2 == (previous["prev_result"] == "big win").sum()
    assert 2 == (previous["prev_result"] == "big loss").sum()
    assert 4 == (previous["prev_result"] == "other").sum()
    buf = previous[previous["team"] == "BUF"]
    # A margin of exactly 14 counts as a blowout
    assert [-20, 14] == list(buf["prev_margin"])
    assert ["big loss", "big win"] == list(buf["prev_result"])
    sea_week_3 = previous[(previous["team"] == "SEA") &
                          (previous["week"] == 3)]
    assert "big loss" == sea_week_3["prev_result"].iloc[0]
    # A previous margin of exactly 3 is not a blowout
    kc_week_3 = previous[(previous["team"] == "KC") &
                         (previous["week"] == 3)]
    assert "other" == kc_week_3["prev_result"].iloc[0]
    # Each team's first game of a season is left out, so KC's 2015 game
    # is never treated as the game before its first 2024 game
    assert 0 == (previous["season"] == 2015).sum()
    kc_week_1 = previous[(previous["team"] == "KC") &
                         (previous["week"] == 1)]
    assert 0 == len(kc_week_1)


def test_select_plays(pbp: pd.DataFrame) -> None:
    """
    Tests the function select_plays.
    """
    plays = select_plays(pbp)
    # Leaves out the punt, no play, missing EPA, timeout, and playoff rows
    assert 6 == len(plays)
    assert 11 == len(pbp)


def test_team_game_epa(pbp: pd.DataFrame) -> None:
    """
    Tests the function team_game_epa.
    """
    epa = team_game_epa(pbp)
    assert 4 == len(epa)
    kc = epa[epa["team"] == "KC"]
    assert math.isclose(0.25, kc["off_epa"].iloc[0])
    assert math.isclose(0.2, kc["def_epa"].iloc[0])
    buf = epa[epa["team"] == "BUF"]
    assert math.isclose(0.2, buf["off_epa"].iloc[0])
    assert math.isclose(0.25, buf["def_epa"].iloc[0])
    sea = epa[epa["team"] == "SEA"]
    assert math.isclose(0.3, sea["off_epa"].iloc[0])
    assert math.isclose(-0.3, sea["def_epa"].iloc[0])


def test_join_epa(team_games: pd.DataFrame, pbp: pd.DataFrame) -> None:
    """
    Tests the function join_epa.
    """
    joined = join_epa(team_games, team_game_epa(pbp))
    assert 14 == len(joined)
    # Only 4 of the 14 team-games have plays in the test file
    assert 10 == joined["off_epa"].isna().sum()
    kc = joined[(joined["game_id"] == "2024_01_BUF_KC") &
                (joined["team"] == "KC")]
    assert math.isclose(0.05, kc["net_epa"].iloc[0])


def test_count_columns() -> None:
    """
    Tests the function count_columns.
    """
    assert 21 == count_columns(TEST_GAMES)
    assert 8 == count_columns(TEST_PBP)


def test_missing_summary(games: pd.DataFrame) -> None:
    """
    Tests the function missing_summary.
    """
    summary = missing_summary(games, ["home_moneyline", "spread_line"])
    assert 1 == summary.loc["home_moneyline", "missing"]
    assert math.isclose(100 / 7, summary.loc["home_moneyline", "percent"])
    assert 0 == summary.loc["spread_line", "missing"]


def test_missing_by_group(games: pd.DataFrame) -> None:
    """
    Tests the function missing_by_group.
    """
    by_season = missing_by_group(games, "home_moneyline", "season")
    assert math.isclose(100 / 6, by_season.loc[2024])
    assert 0 == by_season.loc[2015]


def test_outcome_counts(games: pd.DataFrame) -> None:
    """
    Tests the function outcome_counts.
    """
    counts = outcome_counts(games)
    assert 4 == counts["Favorite covered"]
    assert 1 == counts["Underdog covered"]
    assert 1 == counts["Push"]
    assert 1 == counts["Spread of 0"]


def test_favorites_agree(games: pd.DataFrame) -> None:
    """
    Tests the function favorites_agree.
    """
    # In the 2015 game the spread favors KC but the moneyline favors OAK
    assert math.isclose(4 / 5, favorites_agree(games))


def test_calibration_table(games: pd.DataFrame) -> None:
    """
    Tests the function calibration_table.
    """
    table = calibration_table(games)
    # Leaves out the tie and the game with no moneylines
    assert [30, 40, 50] == list(table.index)
    assert [1, 1, 3] == list(table["games"])
    assert math.isclose(1 / 3, table.loc[50, "win_rate"])
    assert 0 == table.loc[40, "win_rate"]
    buf_kc = 0.6 / (0.6 + 100 / 230)
    den_sea = (160 / 260) / (160 / 260 + 100 / 240)
    sd_oak = (120 / 220) / (120 / 220 + 0.5)
    expected = (buf_kc + den_sea + sd_oak) / 3
    assert math.isclose(expected, table.loc[50, "avg_implied"])


def test_favorite_cover_rates(games: pd.DataFrame) -> None:
    """
    Tests the function favorite_cover_rates.
    """
    rates = favorite_cover_rates(games, 7)
    assert 5 == rates.loc["All games", "games"]
    assert math.isclose(4 / 5, rates.loc["All games", "cover_rate"])
    assert 2 == rates.loc["Home underdogs", "games"]
    assert 1 == rates.loc["Home underdogs", "cover_rate"]
    assert 2 == rates.loc["Divisional games", "games"]
    assert 0.5 == rates.loc["Divisional games", "cover_rate"]
    assert 1 == rates.loc["Favorites of 7+", "games"]
    assert 1 == rates.loc["Favorites of 7+", "cover_rate"]


def test_home_field_by_season(games: pd.DataFrame) -> None:
    """
    Tests the function home_field_by_season.
    """
    by_season = home_field_by_season(games)
    assert math.isclose(7 / 6, by_season.loc[2024, "avg_margin"])
    assert math.isclose(7 / 12, by_season.loc[2024, "avg_spread"])
    assert math.isclose(1 / 3, by_season.loc[2024, "home_win_rate"])
    assert -20 == by_season.loc[2015, "avg_margin"]
    assert 0 == by_season.loc[2015, "home_win_rate"]


def test_blowout_table(team_games: pd.DataFrame) -> None:
    """
    Tests the function blowout_table.
    """
    previous = add_previous_result(team_games, 14)
    home = blowout_table(previous, True)
    assert ["big loss", "other"] == list(home.index)
    assert [1, 0] == list(home["covered"])
    assert [0, 1] == list(home["not_covered"])
    assert [0.5, 0.5] == list(home["expected_covered"])
    assert [0.5, 0.5] == list(home["expected_not_covered"])
    away = blowout_table(previous, False)
    assert ["big win", "other"] == list(away.index)
    assert [1, 0] == list(away["covered"])
    assert [0, 1] == list(away["not_covered"])


def test_count_decided_games(games: pd.DataFrame) -> None:
    """
    Tests the function count_decided_games.
    """
    assert 4 == count_decided_games(games, 2024)
    assert 1 == count_decided_games(games, 2015)
    assert 0 == count_decided_games(games, 2026)


def main():
    raw = pd.read_csv(TEST_GAMES)
    games = add_betting_columns(clean_games(raw, 2006, 2025))
    team_games = build_team_games(games)
    pbp = pd.read_csv(TEST_PBP)

    test_clean_games(raw)
    test_count_old_abbreviations(raw, games)
    test_implied_probability()
    test_add_betting_columns(games)
    test_build_team_games(games)
    test_add_previous_result(team_games)
    test_select_plays(pbp)
    test_team_game_epa(pbp)
    test_join_epa(team_games, pbp)
    test_count_columns()
    test_missing_summary(games)
    test_missing_by_group(games)
    test_outcome_counts(games)
    test_favorites_agree(games)
    test_calibration_table(games)
    test_favorite_cover_rates(games)
    test_home_field_by_season(games)
    test_blowout_table(team_games)
    test_count_decided_games(games)
    print("All tests passed!")


if __name__ == "__main__":
    main()
