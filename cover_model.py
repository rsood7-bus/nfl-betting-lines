"""
Rishabh Sood
CSE 163 AF
This program answers research question d: can a machine learning model
predict whether the home team covers the spread more often than the
52.4% break-even rate? It builds features known before kickoff, including
each team's average EPA per play in its earlier games, tunes logistic
regression, random forest, and gradient boosting models on a validation
set split by season, tests the chosen model once on 2025 games with a
one-sided binomial test, and scores it on the 2026 games played so far.
It prints every result and saves three plots as png files.
"""

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from data_prep import (BREAK_EVEN, FIRST_SEASON, LAST_SEASON, LIVE_SEASON,
                       PBP_BASE_URL, SCHEDULES_URL, build_team_games,
                       join_epa, load_pbp, load_study_games, team_game_epa)


TRAIN_END = 2021
VALID_END = 2024
INDOOR_TEMP = 70
WIND_CAP = 44
RANDOM_STATE = 1
FORM_COLUMNS = ["off_epa_avg", "def_epa_avg", "margin_avg", "cover_avg",
                "prev_margin"]
FORM_FILL = {"off_epa_avg": 0, "def_epa_avg": 0, "margin_avg": 0,
             "cover_avg": 0.5, "prev_margin": 0}
GAME_FEATURES = ["spread_line", "total_line", "div_game", "rest_diff",
                 "is_outdoors", "temp", "wind", "week"]
FEATURES = (GAME_FEATURES + [f"home_{column}" for column in FORM_COLUMNS] +
            [f"away_{column}" for column in FORM_COLUMNS])
LABEL = "home_covered"


def _earlier_mean(values: pd.Series) -> pd.Series:
    """
    Returns, for each position in the given Series, the average of the
    values before it (not including itself). The first position has no
    earlier values, so it is missing.
    """
    return values.shift(1).expanding().mean()


def add_team_form(team_games: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a copy of the team-level table (with EPA joined, like the
    output of join_epa) with columns describing each team's form before
    each game, using only its earlier games in the same season:
    off_epa_avg and def_epa_avg (average offensive and defensive EPA per
    play), margin_avg (average margin), cover_avg (share of games it
    covered, with pushes counted as not covering), and prev_margin (its
    margin in its previous game). A team's first game of a season has no
    earlier games, so those columns are set to the values in FORM_FILL,
    which are the league averages. Expects team_games to be sorted by team
    and date, like the output of build_team_games.
    """
    data = team_games.copy()
    data["covered_number"] = data["covered"].astype(float)
    by_team_season = data.groupby(["team", "season"])
    data["off_epa_avg"] = by_team_season["off_epa"].transform(_earlier_mean)
    data["def_epa_avg"] = by_team_season["def_epa"].transform(_earlier_mean)
    data["margin_avg"] = by_team_season["margin"].transform(_earlier_mean)
    data["cover_avg"] = (by_team_season["covered_number"]
                         .transform(_earlier_mean))
    data["prev_margin"] = by_team_season["margin"].shift(1)
    data[FORM_COLUMNS] = data[FORM_COLUMNS].fillna(FORM_FILL)
    return data.drop(columns="covered_number")


def fill_weather(games: pd.DataFrame, indoor_temp: float,
                 wind_cap: float) -> pd.DataFrame:
    """
    Returns a copy of the games table with is_outdoors (1 for outdoor
    games, 0 for domes and closed or open roofs) added and the missing
    weather filled in. Games that aren't outdoors get a temperature of
    indoor_temp and a wind of 0. Outdoor games missing weather get the
    median outdoor temperature or wind, and wind is capped at wind_cap.
    The medians use only weather values, not game results.
    """
    data = games.copy()
    outdoors = data["roof"] == "outdoors"
    data["is_outdoors"] = outdoors.astype(int)
    data.loc[~outdoors, "temp"] = indoor_temp
    data.loc[~outdoors, "wind"] = 0
    outdoor_games = data[outdoors]
    data["temp"] = data["temp"].fillna(outdoor_games["temp"].median())
    data["wind"] = data["wind"].fillna(outdoor_games["wind"].median())
    data["wind"] = data["wind"].clip(upper=wind_cap)
    return data


def build_model_table(games: pd.DataFrame,
                      team_form: pd.DataFrame) -> pd.DataFrame:
    """
    Returns one row per game that was not a push, with the weather filled
    in (see fill_weather), rest_diff (home rest days minus away rest
    days), and the home and away teams' form columns from add_team_form,
    named with a home_ or away_ prefix. The label is home_covered. Expects
    games to have the columns from add_betting_columns.
    """
    data = fill_weather(games, INDOOR_TEMP, WIND_CAP)
    data["rest_diff"] = data["home_rest"] - data["away_rest"]
    form = team_form.set_index("game_id")
    home = form[form["is_home"]][FORM_COLUMNS].add_prefix("home_")
    away = form[~form["is_home"]][FORM_COLUMNS].add_prefix("away_")
    data = data.merge(home, left_on="game_id", right_index=True)
    data = data.merge(away, left_on="game_id", right_index=True)
    return data[~data["push"]]


def seasons_between(data: pd.DataFrame, first: int,
                    last: int) -> pd.DataFrame:
    """
    Returns the rows of data from season first through season last, both
    included.
    """
    return data[(data["season"] >= first) & (data["season"] <= last)]


def candidate_models() -> list[tuple[str, str, Any]]:
    """
    Returns the models to compare as a list of (model type, settings,
    untrained model) tuples: logistic regression with 4 regularization
    strengths, random forests with 4 maximum depths, and gradient boosting
    with 2 learning rates and 3 maximum depths. Within each type, simpler
    settings come first.
    """
    candidates = []
    for strength in [0.001, 0.01, 0.1, 1.0]:
        model = LogisticRegression(C=strength, max_iter=5000)
        candidates.append(("Logistic regression", f"C={strength}", model))
    for depth in [2, 4, 6, 10]:
        model = RandomForestClassifier(n_estimators=300, max_depth=depth,
                                       min_samples_leaf=20,
                                       random_state=RANDOM_STATE)
        candidates.append(("Random forest", f"max_depth={depth}", model))
    for rate in [0.01, 0.1]:
        for depth in [1, 2, 3]:
            model = GradientBoostingClassifier(learning_rate=rate,
                                               max_depth=depth,
                                               random_state=RANDOM_STATE)
            settings = f"learning_rate={rate}, max_depth={depth}"
            candidates.append(("Gradient boosting", settings, model))
    return candidates


def accuracy(model: Any, data: pd.DataFrame, features: list[str]) -> float:
    """
    Returns the share of rows in data where the trained model's prediction
    from the given features matches the label.
    """
    return accuracy_score(data[LABEL], model.predict(data[features]))


def tune_models(candidates: list[tuple[str, str, Any]],
                train: pd.DataFrame, valid: pd.DataFrame,
                features: list[str]) -> pd.DataFrame:
    """
    Trains a fresh copy of each candidate model on the train rows and
    returns a DataFrame with one row per candidate, in the same order,
    with its type (model), settings, and accuracy on the train rows
    (train_accuracy) and the validation rows (valid_accuracy).
    """
    rows = []
    for name, settings, model in candidates:
        fitted = clone(model).fit(train[features], train[LABEL])
        rows.append({"model": name, "settings": settings,
                     "train_accuracy": accuracy(fitted, train, features),
                     "valid_accuracy": accuracy(fitted, valid, features)})
    return pd.DataFrame(rows)


def best_candidate(results: pd.DataFrame) -> int:
    """
    Returns the position of the candidate with the highest validation
    accuracy in the output of tune_models. Ties go to the candidate listed
    first, which is the simpler one.
    """
    return int(results["valid_accuracy"].idxmax())


def baseline_rates(data: pd.DataFrame) -> pd.Series:
    """
    Returns the accuracy of always picking the home team to cover and of
    always picking the away team, on the given rows.
    """
    home_rate = data[LABEL].mean()
    return pd.Series({"Always pick home": home_rate,
                      "Always pick away": 1 - home_rate})


def breakeven_p_value(correct: int, total: int, null_rate: float) -> float:
    """
    Returns the p-value of a one-sided binomial test of whether the true
    accuracy is greater than null_rate, given correct right picks out of
    total.
    """
    return binomtest(int(correct), int(total), null_rate,
                     alternative="greater").pvalue


def guessing_range(games: int) -> tuple[float, float]:
    """
    Returns the lowest and highest accuracy that random 50/50 guessing
    reaches in about 95% of samples of the given number of games, using
    the normal approximation to the binomial distribution.
    """
    margin = 1.96 * (0.25 / games) ** 0.5
    return 0.5 - margin, 0.5 + margin


def strategy_rates(data: pd.DataFrame, predictions: Any,
                   period: str) -> pd.DataFrame:
    """
    Returns one row per strategy (the chosen model, always picking home,
    and always picking away) for the given rows, with the period label
    (period), strategy name (strategy), number of games (games), right
    picks (correct), accuracy (rate), and the exact 95% confidence
    interval of the accuracy (ci_low and ci_high). predictions are the
    model's picks for the rows, in the same order.
    """
    home_covers = int(data[LABEL].sum())
    correct = {
        "Chosen model": int((predictions == data[LABEL].to_numpy()).sum()),
        "Always pick home": home_covers,
        "Always pick away": len(data) - home_covers
    }
    rows = []
    for strategy, right in correct.items():
        interval = binomtest(right, len(data)).proportion_ci(0.95)
        rows.append({"period": period, "strategy": strategy,
                     "games": len(data), "correct": right,
                     "rate": right / len(data), "ci_low": interval.low,
                     "ci_high": interval.high})
    return pd.DataFrame(rows)


def weekly_accuracy(data: pd.DataFrame, predictions: Any) -> pd.DataFrame:
    """
    Returns a DataFrame indexed by week with the number of games (games)
    and right picks (correct) in each week, and the accuracy over all
    games up to and including that week (cumulative_accuracy), for the
    given rows and the model's predictions for them, in the same order.
    """
    picks = pd.DataFrame({"week": data["week"].to_numpy(),
                          "correct": predictions == data[LABEL].to_numpy()})
    by_week = picks.groupby("week")["correct"]
    table = pd.DataFrame({"games": by_week.count(),
                          "correct": by_week.sum()})
    table["cumulative_accuracy"] = (table["correct"].cumsum() /
                                    table["games"].cumsum())
    return table


def plot_validation(results: pd.DataFrame, valid_games: int) -> None:
    """
    Plots each candidate model's validation accuracy as a point, colored by
    model type, with lines at 50% and the 52.4% break-even rate and a
    shaded band showing where 95% of accuracies would land from random
    guessing on valid_games games, and saves it to model_validation.png.
    """
    data = results.copy()
    data["label"] = data["model"] + " (" + data["settings"] + ")"
    low, high = guessing_range(valid_games)
    fig, ax = plt.subplots(1, figsize=(8, 6))
    ax.axvspan(low, high, color="gray", alpha=0.2,
               label=f"95% range from guessing (n={valid_games})")
    sns.scatterplot(data=data, x="valid_accuracy", y="label", hue="model",
                    s=80, ax=ax)
    ax.axvline(0.5, color="gray", linestyle="--", label="50%")
    ax.axvline(BREAK_EVEN, color="red", linestyle="--",
               label="Break-even (52.4%)")
    ax.set_xlim(0.45, 0.55)
    ax.set_title(f"Validation Accuracy, {TRAIN_END + 1}-{VALID_END} Games")
    ax.set_xlabel("Share of games where the model picked the right side")
    ax.set_ylabel("")
    ax.legend(loc="upper center", bbox_to_anchor=(0.3, -0.12), ncol=2)
    fig.savefig("model_validation.png", bbox_inches="tight")
    plt.close(fig)


def plot_test_results(summary: pd.DataFrame) -> None:
    """
    Plots the accuracy of each strategy in each evaluation period as a
    point with its 95% confidence interval, with a line at the 52.4%
    break-even rate, and saves it to model_test.png. summary has the
    columns from strategy_rates, for one or more periods.
    """
    fig, ax = plt.subplots(1, figsize=(7.5, 4))
    strategies = list(summary["strategy"].unique())
    periods = list(summary["period"].unique())
    for number, period in enumerate(periods):
        rows = summary[summary["period"] == period]
        offset = 0.15 * (number - (len(periods) - 1) / 2)
        positions = [strategies.index(name) + offset
                     for name in rows["strategy"]]
        errors = [rows["rate"] - rows["ci_low"],
                  rows["ci_high"] - rows["rate"]]
        ax.errorbar(rows["rate"], positions, xerr=errors, fmt="o",
                    capsize=4, label=period)
    ax.axvline(BREAK_EVEN, color="red", linestyle="--",
               label="Break-even (52.4%)")
    ax.set_yticks(range(len(strategies)))
    ax.set_yticklabels(strategies)
    ax.invert_yaxis()
    ax.set_title("Accuracy Picking the Side That Covers (95% CI)")
    ax.set_xlabel("Share of games picked correctly")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.savefig("model_test.png", bbox_inches="tight")
    plt.close(fig)


def plot_live(weekly: pd.DataFrame) -> None:
    """
    Plots the chosen model's cumulative accuracy on the live season's
    games week by week, with a line at the 52.4% break-even rate, and
    saves it to live_accuracy.png.
    """
    fig, ax = plt.subplots(1, figsize=(7, 4))
    sns.lineplot(data=weekly, x=weekly.index, y="cumulative_accuracy",
                 marker="o", label="Model, cumulative", ax=ax)
    ax.axhline(0.5, color="gray", linestyle="--", label="50%")
    ax.axhline(BREAK_EVEN, color="red", linestyle="--",
               label="Break-even (52.4%)")
    ax.set_ylim(0.4, 0.6)
    ax.set_title(f"Model Accuracy During the {LIVE_SEASON} Season")
    ax.set_xlabel("Week")
    ax.set_ylabel("Share of games picked correctly so far")
    ax.legend(loc="lower right")
    fig.savefig("live_accuracy.png", bbox_inches="tight")
    plt.close(fig)


def main():
    sns.set_theme()
    pd.set_option("display.width", 120)
    pd.set_option("display.max_columns", None)

    games = load_study_games(SCHEDULES_URL, FIRST_SEASON, LIVE_SEASON)
    seasons = list(range(FIRST_SEASON, LIVE_SEASON + 1))
    epa = team_game_epa(load_pbp(PBP_BASE_URL, seasons))
    team_form = add_team_form(join_epa(build_team_games(games), epa))
    table = build_model_table(games, team_form)
    print(f"Model table: {len(table)} games that were not pushes, "
          f"{len(FEATURES)} features")
    print(f"Missing feature values: {table[FEATURES].isna().sum().sum()}")
    train = seasons_between(table, FIRST_SEASON, TRAIN_END)
    valid = seasons_between(table, TRAIN_END + 1, VALID_END)
    test = seasons_between(table, LAST_SEASON, LAST_SEASON)
    live = seasons_between(table, LIVE_SEASON, LIVE_SEASON)
    print(f"Train {FIRST_SEASON}-{TRAIN_END}: {len(train)} games, "
          f"validation {TRAIN_END + 1}-{VALID_END}: {len(valid)}, "
          f"test {LAST_SEASON}: {len(test)}, live {LIVE_SEASON}: "
          f"{len(live)}")
    print()

    print("========== Tuning on the validation seasons ==========")
    candidates = candidate_models()
    results = tune_models(candidates, train, valid, FEATURES)
    print(results)
    print("Validation baselines:")
    print(baseline_rates(valid))
    best = best_candidate(results)
    name, settings, model = candidates[best]
    print(f"Chosen model: {name} ({settings})")
    print()

    print(f"========== Test on {LAST_SEASON} games ==========")
    before_test = seasons_between(table, FIRST_SEASON, VALID_END)
    final_model = clone(model).fit(before_test[FEATURES], before_test[LABEL])
    test_predictions = final_model.predict(test[FEATURES])
    test_correct = int((test_predictions == test[LABEL]).sum())
    print(f"Right picks: {test_correct} of {len(test)} "
          f"({test_correct / len(test):.4f})")
    print(f"Share of games where the model picked home: "
          f"{test_predictions.mean():.4f}")
    print("One-sided binomial test against break-even, p-value: "
          f"{breakeven_p_value(test_correct, len(test), BREAK_EVEN):.4f}")
    print(baseline_rates(test))
    if hasattr(final_model, "feature_importances_"):
        importances = pd.Series(final_model.feature_importances_,
                                index=FEATURES)
        print("Feature importances:")
        print(importances.sort_values(ascending=False))
    print()

    print(f"========== Live test on {LIVE_SEASON} games ==========")
    before_live = seasons_between(table, FIRST_SEASON, LAST_SEASON)
    live_model = clone(model).fit(before_live[FEATURES], before_live[LABEL])
    live_predictions = live_model.predict(live[FEATURES])
    live_correct = int((live_predictions == live[LABEL]).sum())
    print(f"Weeks played: {live['week'].min()}-{live['week'].max()}")
    print(f"Right picks: {live_correct} of {len(live)} "
          f"({live_correct / len(live):.4f})")
    print("One-sided binomial test against break-even, p-value: "
          f"{breakeven_p_value(live_correct, len(live), BREAK_EVEN):.4f}")
    print(baseline_rates(live))
    weekly = weekly_accuracy(live, live_predictions)
    print(weekly)

    summary = pd.concat([
        strategy_rates(test, test_predictions, f"{LAST_SEASON} (test)"),
        strategy_rates(live, live_predictions, f"{LIVE_SEASON} so far")
    ], ignore_index=True)
    print()
    print("Accuracy of each strategy with 95% confidence intervals:")
    print(summary)
    low, high = guessing_range(len(valid))
    print(f"95% range of validation accuracy from guessing: {low:.4f} to "
          f"{high:.4f}")
    plot_validation(results, len(valid))
    plot_test_results(summary)
    plot_live(weekly)


if __name__ == "__main__":
    main()
