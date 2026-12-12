"""
Rishabh Sood
CSE 163 AF
This module loads the nflverse schedules and play-by-play data and builds
the cleaned tables used throughout the project: a games table with implied
win probabilities and cover results, a team-level table with two rows per
game, and a table of each team's offensive and defensive EPA per play in
each game. In the schedules data, result is the home score minus the away
score, and spread_line is the number of points the home team is favored by
(negative when the away team is favored).
"""

import pandas as pd


SCHEDULES_URL = ("https://github.com/nflverse/nflverse-data/releases/"
                 "download/schedules/games.csv")
PBP_BASE_URL = ("https://github.com/nflverse/nflverse-data/releases/"
                "download/pbp/")
FIRST_SEASON = 2006
LAST_SEASON = 2025
LIVE_SEASON = 2026
BLOWOUT = 14
BIG_SPREAD = 7
BREAK_EVEN = 110 / 210
PBP_COLUMNS = ["game_id", "season", "season_type", "week", "posteam",
               "defteam", "play_type", "epa"]
TEAM_RENAMES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


def load_games(path: str) -> pd.DataFrame:
    """
    Reads the schedules CSV at the given file path or URL and returns it
    as a DataFrame with one row per game.
    """
    return pd.read_csv(path)


def load_study_games(path: str, first_season: int,
                     last_season: int) -> pd.DataFrame:
    """
    Reads the schedules CSV at the given file path or URL and returns the
    cleaned games from first_season through last_season (see clean_games)
    with the betting columns added (see add_betting_columns).
    """
    return add_betting_columns(clean_games(load_games(path), first_season,
                                           last_season))


def load_pbp(base_url: str, seasons: list[int]) -> pd.DataFrame:
    """
    Reads the play-by-play files for the given seasons and returns them
    combined into one DataFrame with one row per play, keeping only the
    columns in PBP_COLUMNS. base_url is the folder (ending in "/") that
    holds the files, which are named play_by_play_<season>.csv.gz.
    """
    season_data = []
    for season in seasons:
        path = f"{base_url}play_by_play_{season}.csv.gz"
        season_data.append(pd.read_csv(path, usecols=PBP_COLUMNS))
    return pd.concat(season_data, ignore_index=True)


def clean_games(games: pd.DataFrame, first_season: int,
                last_season: int) -> pd.DataFrame:
    """
    Returns a new DataFrame with only the regular season games from
    first_season through last_season (both included) that have been played
    and were not played at a neutral site. A game counts as played when its
    home score is not missing. Teams that moved are renamed to their
    current abbreviations (OAK to LV, SD to LAC, STL to LA) to match the
    play-by-play data. Does not modify games.
    """
    is_regular = games["game_type"] == "REG"
    is_played = games["home_score"].notna()
    is_home_site = games["location"] != "Neutral"
    in_seasons = ((games["season"] >= first_season) &
                  (games["season"] <= last_season))
    cleaned = games[is_regular & is_played & is_home_site & in_seasons].copy()
    cleaned["home_team"] = cleaned["home_team"].replace(TEAM_RENAMES)
    cleaned["away_team"] = cleaned["away_team"].replace(TEAM_RENAMES)
    return cleaned


def count_old_abbreviations(games: pd.DataFrame) -> int:
    """
    Returns the number of team slots (home or away) in the games table
    that use an old abbreviation for a team that moved (OAK, SD, or STL).
    """
    old_names = list(TEAM_RENAMES.keys())
    old_home = games["home_team"].isin(old_names).sum()
    old_away = games["away_team"].isin(old_names).sum()
    return old_home + old_away


def implied_probability(odds: pd.Series) -> pd.Series:
    """
    Converts American moneyline odds to implied win probabilities, before
    the sportsbook's margin is removed. Negative odds such as -150 become
    150 / (150 + 100), and positive odds such as +130 become
    100 / (130 + 100). Missing odds give a missing probability.
    """
    probabilities = 100 / (odds + 100)
    is_favorite = odds < 0
    probabilities.loc[is_favorite] = (-odds[is_favorite] /
                                      (-odds[is_favorite] + 100))
    return probabilities


def add_betting_columns(games: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a copy of the games table with these columns added:
    home_prob, the home team's implied win probability with the
    sportsbook's margin removed (missing if either moneyline is missing);
    home_win, whether the home team won (False for ties); cover_margin, the
    home team's margin minus the spread line; push, whether the margin
    landed exactly on the spread; home_covered, whether the home team beat
    the spread; and favorite_covered, whether the team favored by the
    spread beat it. favorite_covered is False for pushes and for games with
    a spread of 0, which have no favorite. Does not modify games.
    """
    data = games.copy()
    home_raw = implied_probability(data["home_moneyline"])
    away_raw = implied_probability(data["away_moneyline"])
    data["home_prob"] = home_raw / (home_raw + away_raw)
    data["home_win"] = data["result"] > 0
    data["cover_margin"] = data["result"] - data["spread_line"]
    data["push"] = data["cover_margin"] == 0
    data["home_covered"] = data["cover_margin"] > 0
    home_favorite_covered = (data["spread_line"] > 0) & data["home_covered"]
    away_favorite_covered = ((data["spread_line"] < 0) &
                             (data["cover_margin"] < 0))
    data["favorite_covered"] = home_favorite_covered | away_favorite_covered
    return data


def _team_view(games: pd.DataFrame, is_home: bool) -> pd.DataFrame:
    """
    Returns one row per game from the home team's point of view if is_home
    is True, or from the away team's point of view otherwise. margin and
    team_spread are flipped for the away team, since result and
    spread_line are measured from the home team's side.
    """
    if is_home:
        team, opponent, sign = "home_team", "away_team", 1
    else:
        team, opponent, sign = "away_team", "home_team", -1
    return pd.DataFrame({
        "game_id": games["game_id"],
        "season": games["season"],
        "week": games["week"],
        "gameday": games["gameday"],
        "team": games[team],
        "opponent": games[opponent],
        "is_home": is_home,
        "margin": sign * games["result"],
        "team_spread": sign * games["spread_line"]
    })


def build_team_games(games: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a team-level table with two rows per game, one from each
    team's point of view, sorted by team and then date. Its columns are
    game_id, season, week, gameday, team, opponent, is_home, margin (the
    team's points minus its opponent's), team_spread (the number of points
    the team was favored by, negative for an underdog), covered (whether
    margin was greater than team_spread), and push (whether margin equaled
    team_spread).
    """
    home = _team_view(games, True)
    away = _team_view(games, False)
    team_games = pd.concat([home, away], ignore_index=True)
    team_games["covered"] = team_games["margin"] > team_games["team_spread"]
    team_games["push"] = team_games["margin"] == team_games["team_spread"]
    return team_games.sort_values(["team", "gameday"], ignore_index=True)


def add_previous_result(team_games: pd.DataFrame,
                        blowout: int) -> pd.DataFrame:
    """
    Returns a copy of the team-level table with two columns added:
    prev_margin, the team's margin in its previous game of the same
    season, and prev_result, which is "big win" if prev_margin was at
    least blowout points, "big loss" if it was at most -blowout points,
    and "other" otherwise. A team's first game of each season has no
    previous game, so those rows are left out. Expects team_games to be
    sorted by team and date, like the output of build_team_games.
    """
    data = team_games.copy()
    by_team_season = data.groupby(["team", "season"])
    data["prev_margin"] = by_team_season["margin"].shift(1)
    data = data[data["prev_margin"].notna()].copy()
    data["prev_result"] = "other"
    data.loc[data["prev_margin"] >= blowout, "prev_result"] = "big win"
    data.loc[data["prev_margin"] <= -blowout, "prev_result"] = "big loss"
    return data


def select_plays(pbp: pd.DataFrame) -> pd.DataFrame:
    """
    Returns only the regular season pass and run plays that have a
    recorded EPA. Other rows, such as kickoffs, punts, penalties with no
    play, and timeouts, are left out. Does not modify pbp.
    """
    is_regular = pbp["season_type"] == "REG"
    is_play = pbp["play_type"].isin(["pass", "run"])
    has_epa = pbp["epa"].notna()
    return pbp[is_regular & is_play & has_epa]


def team_game_epa(pbp: pd.DataFrame) -> pd.DataFrame:
    """
    Returns one row per team per regular season game, with columns
    game_id, team, off_epa (the team's average EPA per pass or run play on
    offense), and def_epa (the average EPA per play its defense allowed).
    """
    plays = select_plays(pbp)
    offense = plays.groupby(["game_id", "posteam"], as_index=False)["epa"]
    defense = plays.groupby(["game_id", "defteam"], as_index=False)["epa"]
    offense = offense.mean().rename(columns={"posteam": "team",
                                             "epa": "off_epa"})
    defense = defense.mean().rename(columns={"defteam": "team",
                                             "epa": "def_epa"})
    return offense.merge(defense, on=["game_id", "team"])


def join_epa(team_games: pd.DataFrame, epa: pd.DataFrame) -> pd.DataFrame:
    """
    Returns the team-level table joined with the team EPA table on game_id
    and team, with net_epa (off_epa minus def_epa) added. Team-games with
    no matching EPA row are kept, with missing EPA values.
    """
    joined = team_games.merge(epa, on=["game_id", "team"], how="left")
    joined["net_epa"] = joined["off_epa"] - joined["def_epa"]
    return joined
