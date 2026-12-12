"""
Rishabh Sood
CSE 163 AF
This program tests the functions in stats_analysis.py and cover_model.py,
plus load_study_games in data_prep.py, using small hand-made tables and
test_games.csv. Every expected answer was worked out by hand, including
the p-values, which use small cases where the binomial and chi-square
probabilities can be added up directly.
"""

import math

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from cover_model import (FORM_COLUMNS, add_team_form, baseline_rates,
                         best_candidate, breakeven_p_value,
                         build_model_table, candidate_models, fill_weather,
                         guessing_range, seasons_between, strategy_rates,
                         tune_models, weekly_accuracy)
from data_prep import add_betting_columns, clean_games, load_study_games
from stats_analysis import (add_significance, binomial_summary,
                            blowout_cover_rates, blowout_tests,
                            calibration_tests, compare_p_values, cover_tests,
                            run_all_tests)


TEST_GAMES = "test_games.csv"


def make_previous() -> pd.DataFrame:
    """
    Returns a hand-made table shaped like the output of
    add_previous_result. Home rows: 10 big wins that all covered, 10 big
    losses that all failed to cover, 10 others with 5 covers, and 1 push
    that should be ignored. Away rows: 4 of each previous result, with 2
    covers in each.
    """
    home_results = ["big win"] * 10 + ["big loss"] * 10 + ["other"] * 11
    home_covered = ([True] * 10 + [False] * 10 + [True] * 5 + [False] * 6)
    home_push = [False] * 30 + [True]
    away_results = ["big win"] * 4 + ["big loss"] * 4 + ["other"] * 4
    away_covered = [True, True, False, False] * 3
    return pd.DataFrame({
        "is_home": [True] * 31 + [False] * 12,
        "prev_result": home_results + away_results,
        "covered": home_covered + away_covered,
        "push": home_push + [False] * 12
    })


def test_load_study_games() -> None:
    """
    Tests the function load_study_games.
    """
    expected = add_betting_columns(clean_games(pd.read_csv(TEST_GAMES),
                                               2006, 2025))
    assert expected.equals(load_study_games(TEST_GAMES, 2006, 2025))


def test_binomial_summary() -> None:
    """
    Tests the function binomial_summary.
    """
    # 2 of 2 at 50%: P(2) + P(0) = 0.25 + 0.25
    summary = binomial_summary(2, 2, 0.5)
    assert 1 == summary["rate"]
    assert math.isclose(0.5, summary["p_value"])
    # The exact interval's lower end for 2 of 2 is 0.025 ** (1 / 2)
    assert math.isclose(0.025 ** 0.5, summary["ci_low"])
    assert math.isclose(1, summary["ci_high"])
    # 1 of 2 at 50% is as likely as possible, so the p-value is 1
    assert math.isclose(1, binomial_summary(1, 2, 0.5)["p_value"])


def test_add_significance() -> None:
    """
    Tests the function add_significance.
    """
    table = pd.DataFrame({"p_value": [0.01, 0.02, 0.5]})
    result = add_significance(table, 0.05)
    assert all(math.isclose(0.05 / 3, value)
               for value in result["threshold"])
    assert [True, False, False] == list(result["significant"])
    # Does not modify the original table
    assert ["p_value"] == list(table.columns)


def test_calibration_tests() -> None:
    """
    Tests the function calibration_tests.
    """
    games = pd.DataFrame({
        "home_prob": [0.05, 0.15, 0.55, 0.58, np.nan, 0.52],
        "result": [3, -7, 10, 0, 3, -3],
        "home_win": [True, False, True, False, True, False]
    })
    table = calibration_tests(games)
    # The 5% game joins the 10% bin; the tie and missing odds are left out
    assert [10, 50] == list(table.index)
    assert [2, 2] == list(table["games"])
    assert [1, 1] == list(table["wins"])
    assert math.isclose(0.10, table.loc[10, "avg_implied"])
    assert math.isclose(0.535, table.loc[50, "avg_implied"])
    assert [0.5, 0.5] == list(table["rate"])
    # 1 win in 2 at 10%: P(1) = 0.18 and P(2) = 0.01 are no more likely
    # than the result, while P(0) = 0.81 is, so the p-value is 0.19
    assert math.isclose(0.19, table.loc[10, "p_value"])


def test_cover_tests(games: pd.DataFrame) -> None:
    """
    Tests the function cover_tests.
    """
    tests = cover_tests(games, 7)
    assert [5, 2, 2, 1] == list(tests["games"])
    assert [4, 2, 1, 1] == list(tests["covers"])
    # 4 of 5 at 50%: 2 * (P(4) + P(5)) = 2 * 6 / 32
    assert math.isclose(12 / 32, tests.loc["All games", "p_value"])
    assert math.isclose(0.5, tests.loc["Home underdogs", "p_value"])
    assert math.isclose(1, tests.loc["Divisional games", "p_value"])
    assert math.isclose(1, tests.loc["Favorites of 7+", "p_value"])


def test_blowout_tests() -> None:
    """
    Tests the function blowout_tests.
    """
    tests = blowout_tests(make_previous())
    # Home rows: every expected count is 5, and four cells are off by 5,
    # so chi2 = 4 * 5 ** 2 / 5 = 20, and with 2 degrees of freedom the
    # p-value is e ** (-20 / 2)
    assert math.isclose(20, tests.loc["Home teams", "chi2"])
    assert 2 == tests.loc["Home teams", "dof"]
    assert math.isclose(math.exp(-10), tests.loc["Home teams", "p_value"])
    assert math.isclose(5, tests.loc["Home teams", "min_expected"])
    # Away rows: every group covered at the same rate
    assert math.isclose(0, tests.loc["Away teams", "chi2"])
    assert math.isclose(1, tests.loc["Away teams", "p_value"])
    assert math.isclose(2, tests.loc["Away teams", "min_expected"])


def test_blowout_cover_rates() -> None:
    """
    Tests the function blowout_cover_rates.
    """
    rates = blowout_cover_rates(make_previous())
    home = rates[rates["side"] == "Home teams"].set_index("prev_result")
    away = rates[rates["side"] == "Away teams"].set_index("prev_result")
    assert 1 == home.loc["big win", "rate"]
    assert 0 == home.loc["big loss", "rate"]
    # The push is left out of the 11 other home rows
    assert 10 == home.loc["other", "games"]
    assert 0.5 == home.loc["other", "rate"]
    assert [4, 4, 4] == list(away["games"])
    assert [0.5, 0.5, 0.5] == list(away["rate"])


def test_run_all_tests(games: pd.DataFrame) -> None:
    """
    Tests the functions run_all_tests and compare_p_values.
    """
    results = run_all_tests(games)
    assert ["a", "b", "c"] == list(results.keys())
    # 3 calibration bins, 4 favorite groups, and 2 sides
    assert math.isclose(0.05 / 3, results["a"]["threshold"].iloc[0])
    assert math.isclose(0.05 / 4, results["b"]["threshold"].iloc[0])
    assert math.isclose(0.05 / 2, results["c"]["threshold"].iloc[0])
    compared = compare_p_values(results, results)
    assert 9 == len(compared)
    assert list(compared["p_full"]) == list(compared["p_reduced"])
    assert ["a"] * 3 + ["b"] * 4 + ["c"] * 2 == list(compared["question"])


def test_add_team_form() -> None:
    """
    Tests the function add_team_form, including that a game's own result
    is never used to describe the team's form before that game.
    """
    team_games = pd.DataFrame({
        "team": ["A", "A", "A", "A", "B"],
        "season": [2024, 2024, 2024, 2025, 2024],
        "off_epa": [0.2, 0.0, 0.4, 0.3, 0.1],
        "def_epa": [0.1, 0.3, -0.1, 0.0, 0.2],
        "margin": [7, -3, 10, 3, -7],
        "covered": [True, False, True, True, False]
    })
    form = add_team_form(team_games)
    # First games of a season get the league averages
    for row in [0, 3, 4]:
        assert [0, 0, 0, 0.5, 0] == list(form.loc[row, FORM_COLUMNS])
    # The second game only uses the first game
    assert [0.2, 0.1, 7, 1, 7] == list(form.loc[1, FORM_COLUMNS])
    # The third game averages the first two
    assert math.isclose(0.1, form.loc[2, "off_epa_avg"])
    assert math.isclose(0.2, form.loc[2, "def_epa_avg"])
    assert 2 == form.loc[2, "margin_avg"]
    assert 0.5 == form.loc[2, "cover_avg"]
    assert -3 == form.loc[2, "prev_margin"]
    # Does not modify the original table or leave a helper column
    assert "off_epa_avg" not in team_games.columns
    assert "covered_number" not in form.columns


def test_fill_weather() -> None:
    """
    Tests the function fill_weather.
    """
    games = pd.DataFrame({
        "roof": ["outdoors", "outdoors", "outdoors", "dome", "closed"],
        "temp": [60, 80, np.nan, np.nan, 50],
        "wind": [50, 10, np.nan, np.nan, 5]
    })
    filled = fill_weather(games, 72, 44)
    assert [1, 1, 1, 0, 0] == list(filled["is_outdoors"])
    # Outdoor gaps get the outdoor medians (70 and 30); the 50 mph wind is
    # capped at 44; indoor games get 72 degrees and no wind
    assert [60, 80, 70, 72, 72] == list(filled["temp"])
    assert [44, 10, 30, 0, 0] == list(filled["wind"])
    # Does not modify the original table
    assert games["temp"].isna().sum() == 2


def test_build_model_table() -> None:
    """
    Tests the function build_model_table.
    """
    games = pd.DataFrame({
        "game_id": ["g1", "g2"],
        "roof": ["dome", "dome"],
        "temp": [np.nan, np.nan],
        "wind": [np.nan, np.nan],
        "home_rest": [7, 10],
        "away_rest": [6, 7],
        "push": [False, True]
    })
    team_form = pd.DataFrame({
        "game_id": ["g1", "g1", "g2", "g2"],
        "is_home": [True, False, True, False],
        "off_epa_avg": [0.1, 0.2, 0.3, 0.4],
        "def_epa_avg": [0.5, 0.6, 0.7, 0.8],
        "margin_avg": [1, 2, 3, 4],
        "cover_avg": [0.5, 0.6, 0.7, 0.8],
        "prev_margin": [5, 6, 7, 8]
    })
    table = build_model_table(games, team_form)
    # The push is left out
    assert ["g1"] == list(table["game_id"])
    # Each team's form lands on its own side
    assert 0.1 == table["home_off_epa_avg"].iloc[0]
    assert 0.2 == table["away_off_epa_avg"].iloc[0]
    assert 6 == table["away_prev_margin"].iloc[0]
    assert 1 == table["rest_diff"].iloc[0]


def test_seasons_between() -> None:
    """
    Tests the function seasons_between.
    """
    data = pd.DataFrame({"season": [2020, 2021, 2022, 2023]})
    assert [2021, 2022] == list(seasons_between(data, 2021, 2022)["season"])
    assert [2023] == list(seasons_between(data, 2023, 2023)["season"])


def test_candidate_models() -> None:
    """
    Tests the function candidate_models.
    """
    candidates = candidate_models()
    assert 14 == len(candidates)
    types = [name for name, settings, model in candidates]
    assert (["Logistic regression"] * 4 + ["Random forest"] * 4 +
            ["Gradient boosting"] * 6) == types
    assert "C=0.001" == candidates[0][1]


def test_tune_models() -> None:
    """
    Tests the function tune_models on data that one split separates
    perfectly.
    """
    train = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6],
                          "home_covered": [False] * 3 + [True] * 3})
    valid = pd.DataFrame({"x": [0, 10], "home_covered": [False, True]})
    tree = DecisionTreeClassifier(max_depth=1)
    results = tune_models([("Tree", "max_depth=1", tree)], train, valid,
                          ["x"])
    assert ["Tree"] == list(results["model"])
    assert 1 == results.loc[0, "train_accuracy"]
    assert 1 == results.loc[0, "valid_accuracy"]
    # Trains a copy, so the candidate itself stays untrained
    assert not hasattr(tree, "tree_")


def test_best_candidate() -> None:
    """
    Tests the function best_candidate.
    """
    results = pd.DataFrame({"valid_accuracy": [0.50, 0.52, 0.52, 0.51]})
    # A tie goes to the candidate listed first
    assert 1 == best_candidate(results)


def test_baseline_rates() -> None:
    """
    Tests the function baseline_rates.
    """
    data = pd.DataFrame({"home_covered": [True, False, False, False]})
    rates = baseline_rates(data)
    assert 0.25 == rates["Always pick home"]
    assert 0.75 == rates["Always pick away"]


def test_breakeven_p_value() -> None:
    """
    Tests the function breakeven_p_value.
    """
    # P(3 of 3) at 50% is 1 / 8
    assert math.isclose(0.125, breakeven_p_value(3, 3, 0.5))
    # Getting at least 0 right is certain
    assert math.isclose(1, breakeven_p_value(0, 3, 0.5))


def test_weekly_accuracy() -> None:
    """
    Tests the function weekly_accuracy.
    """
    data = pd.DataFrame({"week": [1, 1, 2, 3],
                         "home_covered": [True, False, True, True]})
    predictions = np.array([True, True, False, True])
    table = weekly_accuracy(data, predictions)
    assert [1, 2, 3] == list(table.index)
    assert [2, 1, 1] == list(table["games"])
    assert [1, 0, 1] == list(table["correct"])
    assert [0.5, 1 / 3, 0.5] == list(table["cumulative_accuracy"])


def test_guessing_range() -> None:
    """
    Tests the function guessing_range.
    """
    low, high = guessing_range(100)
    # 1.96 * sqrt(0.25 / 100) = 1.96 * 0.05 = 0.098
    assert math.isclose(0.402, low)
    assert math.isclose(0.598, high)


def test_strategy_rates() -> None:
    """
    Tests the function strategy_rates.
    """
    data = pd.DataFrame({"home_covered": [True, True, False, False, True]})
    predictions = np.array([True, False, False, True, True])
    rates = strategy_rates(data, predictions, "test").set_index("strategy")
    assert [3, 3, 2] == list(rates["correct"])
    assert [0.6, 0.6, 0.4] == list(rates["rate"])
    assert [5, 5, 5] == list(rates["games"])
    assert all(rates["ci_low"] < rates["rate"])
    assert all(rates["rate"] < rates["ci_high"])


def main():
    games = load_study_games(TEST_GAMES, 2006, 2025)

    test_load_study_games()
    test_binomial_summary()
    test_add_significance()
    test_calibration_tests()
    test_cover_tests(games)
    test_blowout_tests()
    test_blowout_cover_rates()
    test_run_all_tests(games)
    test_add_team_form()
    test_fill_weather()
    test_build_model_table()
    test_seasons_between()
    test_candidate_models()
    test_tune_models()
    test_best_candidate()
    test_baseline_rates()
    test_breakeven_p_value()
    test_weekly_accuracy()
    test_guessing_range()
    test_strategy_rates()
    print("All tests passed!")


if __name__ == "__main__":
    main()
