"""
Rishabh Sood
CSE 163 AF
This program answers research questions a through c with hypothesis
tests. Question a uses a binomial test in each moneyline probability bin,
question b uses a binomial test against 50% for each group of favorites,
and question c uses chi-square tests of independence between a team's
previous result and whether it covers next. Each question uses a
Bonferroni correction, and every test is run again without the 2020
season. It prints every result and saves three plots as png files.
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest, chi2_contingency

from data_prep import (BIG_SPREAD, BLOWOUT, BREAK_EVEN, FIRST_SEASON,
                       LAST_SEASON, SCHEDULES_URL, add_previous_result,
                       build_team_games, load_study_games)
from eda import blowout_table, favorite_cover_rates


ALPHA = 0.05
LOWEST_BIN = 10
NO_FANS_SEASON = 2020


def binomial_summary(successes: int, trials: int,
                     null_rate: float) -> pd.Series:
    """
    Returns a Series with the observed rate (successes / trials), the
    lower and upper ends of its exact 95% confidence interval (ci_low and
    ci_high), and the p-value (p_value) of a two-sided binomial test of
    whether the true rate equals null_rate.
    """
    result = binomtest(int(successes), int(trials), null_rate)
    interval = result.proportion_ci(confidence_level=0.95)
    return pd.Series({"rate": successes / trials, "ci_low": interval.low,
                      "ci_high": interval.high, "p_value": result.pvalue})


def add_significance(table: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """
    Returns a copy of a table of tests (one row per test, with a p_value
    column) with two columns added: threshold, the Bonferroni-corrected
    cutoff (alpha divided by the number of tests in the table), and
    significant, whether the test's p-value is below that cutoff.
    """
    data = table.copy()
    data["threshold"] = alpha / len(data)
    data["significant"] = data["p_value"] < data["threshold"]
    return data


def _calibration_row(group: pd.DataFrame) -> pd.Series:
    """
    Returns the binomial test summary for one probability bin: the number
    of games, home wins, and average implied home win probability, plus
    the results of binomial_summary with that average as the null rate.
    """
    games = len(group)
    wins = group["home_win"].sum()
    avg_implied = group["home_prob"].mean()
    counts = pd.Series({"games": games, "wins": wins,
                        "avg_implied": avg_implied})
    return pd.concat([counts, binomial_summary(wins, games, avg_implied)])


def calibration_tests(games: pd.DataFrame) -> pd.DataFrame:
    """
    Tests research question a. Groups the games by the home team's implied
    win probability into 10% bins labeled by their lower edge in percent,
    with every game under LOWEST_BIN percent merged into the LOWEST_BIN
    bin, since the lowest bin is too small to test on its own. Returns a
    DataFrame indexed by bin with the columns from _calibration_row. Games
    without a home_prob and tied games are left out. Expects the columns
    from add_betting_columns.
    """
    data = games[games["home_prob"].notna() & (games["result"] != 0)].copy()
    bins = (data["home_prob"] * 10).astype(int) * 10
    data["prob_bin"] = bins.clip(lower=LOWEST_BIN)
    columns = ["home_win", "home_prob"]
    return data.groupby("prob_bin")[columns].apply(_calibration_row)


def cover_tests(games: pd.DataFrame, big_spread: int) -> pd.DataFrame:
    """
    Tests research question b. For each group from favorite_cover_rates
    in eda.py, returns the number of games (games) and of favorite covers
    (covers), plus the results of binomial_summary against a 50% cover
    rate, in a DataFrame indexed by group. Pushes and games with a spread
    of 0 are left out. Expects the columns from add_betting_columns.
    """
    rates = favorite_cover_rates(games, big_spread)
    covers = (rates["cover_rate"] * rates["games"]).round().astype(int)
    tests = pd.DataFrame({"games": rates["games"], "covers": covers})
    summaries = tests.apply(lambda row: binomial_summary(
        row["covers"], row["games"], 0.5), axis=1)
    return pd.concat([tests, summaries], axis=1)


def _chi_square_row(table: pd.DataFrame) -> pd.Series:
    """
    Returns the chi-square statistic (chi2), degrees of freedom (dof),
    p-value (p_value), and smallest expected count (min_expected) of a
    chi-square test of independence on the covered and not_covered
    columns of the given table, which has one row per group.
    """
    observed = table[["covered", "not_covered"]]
    result = chi2_contingency(observed)
    return pd.Series({"chi2": result.statistic, "dof": result.dof,
                      "p_value": result.pvalue,
                      "min_expected": result.expected_freq.min()})


def blowout_tests(previous: pd.DataFrame) -> pd.DataFrame:
    """
    Tests research question c. Runs a chi-square test of independence
    between the previous game's result (big win, big loss, or other) and
    covering the next game, once on home team rows and once on away team
    rows so each game counts once per test. Returns a DataFrame indexed by
    side ("Home teams" and "Away teams") with the columns from
    _chi_square_row. Expects the columns from add_previous_result.
    """
    return pd.DataFrame({
        "Home teams": _chi_square_row(blowout_table(previous, True)),
        "Away teams": _chi_square_row(blowout_table(previous, False))
    }).T


def blowout_cover_rates(previous: pd.DataFrame) -> pd.DataFrame:
    """
    Returns one row per side (Home teams or Away teams) and previous
    result, with the number of games (games), the rate at which the team
    covered its next game (rate), and that rate's 95% confidence interval
    (ci_low and ci_high). Pushes are left out. Expects the columns from
    add_previous_result.
    """
    sides = []
    for is_home, side in [(True, "Home teams"), (False, "Away teams")]:
        table = blowout_table(previous, is_home)
        rates = table.apply(lambda row: binomial_summary(
            row["covered"], row["covered"] + row["not_covered"], 0.5),
            axis=1)
        rates = rates.drop(columns="p_value")
        rates["games"] = table["covered"] + table["not_covered"]
        rates["side"] = side
        sides.append(rates.reset_index())
    return pd.concat(sides, ignore_index=True)


def run_all_tests(games: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Runs the tests for research questions a, b, and c on the given games
    and returns them in a dictionary with the keys "a", "b", and "c", each
    with the Bonferroni columns from add_significance. Expects the columns
    from add_betting_columns.
    """
    previous = add_previous_result(build_team_games(games), BLOWOUT)
    return {
        "a": add_significance(calibration_tests(games), ALPHA),
        "b": add_significance(cover_tests(games, BIG_SPREAD), ALPHA),
        "c": add_significance(blowout_tests(previous), ALPHA)
    }


def compare_p_values(full: dict[str, pd.DataFrame],
                     reduced: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Returns one row per test with its question, the test's label, its
    p-value in the full results (p_full) and in the reduced results
    (p_reduced), and whether it was significant in each (sig_full and
    sig_reduced). full and reduced are outputs of run_all_tests.
    """
    rows = []
    for question in ["a", "b", "c"]:
        both = pd.DataFrame({
            "question": question,
            "p_full": full[question]["p_value"],
            "p_reduced": reduced[question]["p_value"],
            "sig_full": full[question]["significant"],
            "sig_reduced": reduced[question]["significant"]
        })
        rows.append(both.rename_axis("test").reset_index())
    return pd.concat(rows, ignore_index=True)


def plot_calibration_tests(table: pd.DataFrame) -> None:
    """
    Plots each bin's actual home win rate, with its 95% confidence
    interval, against the bin's average implied probability, with a dashed
    diagonal where the two are equal, and saves it to
    calibration_tests.png.
    """
    fig, ax = plt.subplots(1, figsize=(7, 5.5))
    errors = [table["rate"] - table["ci_low"],
              table["ci_high"] - table["rate"]]
    ax.errorbar(table["avg_implied"], table["rate"], yerr=errors, fmt="o",
                capsize=4, label="Actual home win rate (95% CI)")
    ax.plot([0.1, 1], [0.1, 1], linestyle="--", color="gray",
            label="Perfect calibration")
    ax.set_title("Moneyline Calibration Test by Probability Bin")
    ax.set_xlabel("Average implied home win probability in the bin")
    ax.set_ylabel("Actual home win rate")
    ax.legend()
    fig.savefig("calibration_tests.png", bbox_inches="tight")
    plt.close(fig)


def plot_cover_tests(table: pd.DataFrame) -> None:
    """
    Plots each group's favorite cover rate with its 95% confidence
    interval, with a line at 50% and a shaded band between the two
    break-even rates (47.6% and 52.4%) where neither side of the bet makes
    money, and saves it to cover_tests.png.
    """
    fig, ax = plt.subplots(1, figsize=(7.5, 4))
    positions = range(len(table))
    errors = [table["rate"] - table["ci_low"],
              table["ci_high"] - table["rate"]]
    ax.errorbar(table["rate"], positions, xerr=errors, fmt="o", capsize=4)
    ax.axvspan(1 - BREAK_EVEN, BREAK_EVEN, color="gray", alpha=0.2,
               label="No profit at -110 odds (47.6% to 52.4%)")
    ax.axvline(0.5, color="black", linestyle="--", label="50%")
    ax.set_yticks(list(positions))
    ax.set_yticklabels([f"{name} (n={int(games)})" for name, games
                        in table["games"].items()])
    ax.invert_yaxis()
    ax.set_title("Favorite Cover Rate by Group, 2006-2025")
    ax.set_xlabel("Rate at which the favorite covered the spread")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.savefig("cover_tests.png", bbox_inches="tight")
    plt.close(fig)


def plot_blowout_rates(rates: pd.DataFrame) -> None:
    """
    Plots the rate at which teams covered after a big win, a big loss, or
    another result, for home team rows and away team rows, with 95%
    confidence intervals and a line at 50%, and saves it to
    blowout_rates.png.
    """
    fig, ax = plt.subplots(1, figsize=(7, 4.5))
    order = ["big win", "other", "big loss"]
    for offset, side in [(-0.1, "Home teams"), (0.1, "Away teams")]:
        side_rates = rates[rates["side"] == side].set_index("prev_result")
        side_rates = side_rates.loc[order]
        errors = [side_rates["rate"] - side_rates["ci_low"],
                  side_rates["ci_high"] - side_rates["rate"]]
        positions = [i + offset for i in range(len(order))]
        ax.errorbar(positions, side_rates["rate"], yerr=errors, fmt="o",
                    capsize=4, label=side)
    ax.axhline(0.5, color="gray", linestyle="--", label="50%")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["Won previous game by 14+", "Other",
                        "Lost previous game by 14+"])
    ax.set_title("Cover Rate in the Next Game by Previous Result")
    ax.set_xlabel("Result of the team's previous game")
    ax.set_ylabel("Rate of covering the next game")
    ax.legend()
    fig.savefig("blowout_rates.png", bbox_inches="tight")
    plt.close(fig)


def main():
    sns.set_theme()
    pd.set_option("display.width", 120)
    pd.set_option("display.max_columns", None)

    games = load_study_games(SCHEDULES_URL, FIRST_SEASON, LAST_SEASON)
    print(f"Study sample: {len(games)} games, {FIRST_SEASON}-{LAST_SEASON}")
    results = run_all_tests(games)
    print()
    print("========== Question a: moneyline calibration ==========")
    print(results["a"])
    print()
    print("========== Question b: favorite cover rates ==========")
    print(results["b"])
    underdog = 1 - results["b"].loc["All games", "rate"]
    print(f"Rate at which the underdog covered (all games): {underdog:.4f}, "
          f"break-even at -110 odds: {BREAK_EVEN:.4f}")
    print()
    print("========== Question c: overreaction to blowouts ==========")
    print(results["c"])
    previous = add_previous_result(build_team_games(games), BLOWOUT)
    rates = blowout_cover_rates(previous)
    print(rates)
    print()
    print(f"========== Sensitivity check without {NO_FANS_SEASON} "
          "==========")
    without = games[games["season"] != NO_FANS_SEASON]
    print(f"Games without {NO_FANS_SEASON}: {len(without)}")
    print(compare_p_values(results, run_all_tests(without)))

    plot_calibration_tests(results["a"])
    plot_cover_tests(results["b"])
    plot_blowout_rates(rates)


if __name__ == "__main__":
    main()
