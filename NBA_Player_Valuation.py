#NBA Contract Valuation and Financial Risk Modeling
#Season: 2026-27
#Statistical cutoff: December 17, 2026

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("NBA Contract Valuation Project")

#Retrieve NBA player statistics

from nba_api.stats.endpoints import leaguedashplayerstats

stats = leaguedashplayerstats.LeagueDashPlayerStats(
    season="2026-27",
    season_type_all_star="Regular Season",
    date_to_nullable="12/17/2026",
    per_mode_detailed="Totals",
    timeout=60
    )

players = stats.get_data_frames()[0]

print(players.head())
print(players.shape)

#Select relevant player statistics

selected = players[[
    "PLAYER_ID",
    "PLAYER_NAME",
    "TEAM_ABBREVIATION",
    "AGE",
    "GP",
    "MIN",
    "PTS",
    "REB",
    "AST",
    "STL",
    "BLK",
    "TOV",
    "FGM",
    "FGA",
    "FG3M",
    "FTA",
    "FTM"
    ]].copy()

print(selected.head())
print(selected.shape)

#Data Quality Checks

print(selected.isnull().sum())
print(selected["PLAYER_ID"].duplicated().sum())
print(selected["GP"].describe())

#Advanced Performance Metrics

selected["PPG"] = selected["PTS"] / selected["GP"]
selected["RPG"] = selected["REB"] / selected["GP"]
selected["APG"] = selected["AST"] / selected["GP"]

selected["PTS_36"] = (
    selected["PTS"] / selected["MIN"].replace(0, np.nan)
    ) * 36

selected["TS_PCT"] = selected["PTS"] / (
    2 * (selected["FGA"] + 0.44 * selected["FTA"])
    ).replace(0, np.nan)

print(selected[["PLAYER_NAME", "PPG", "PTS_36", "TS_PCT"]].head(10))

#Import NBA Salary Data

from tkinter import Tk, filedialog

root = Tk()
root.withdraw()

salary_file = filedialog.askopenfilename()

root.destroy()

salaries = pd.read_excel(
    salary_file,
    header=1,
    usecols="B:D"
    )

salaries.columns = ["PLAYER_NAME", "SALARY_TEAM", "SALARY"]

print(salaries.head(10))
print(salaries.shape)

#Clean Salary Data

salaries["SALARY"] = pd.to_numeric(
    salaries["SALARY"].astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False),
    errors="coerce"
    )

salaries = salaries.dropna(subset=["SALARY"])

print(salaries.shape)

#Standardize Player names

from ftfy import fix_text
import unicodedata
import re

def clean_name(name):
    name = fix_text(str(name))
    name = unicodedata.normalize("NFKD", name)
    name = name.encode("ascii", "ignore").decode()
    name = name.lower()
    return re.sub(r"[^a-z0-9]", "", name)

selected["NAME_KEY"] = selected["PLAYER_NAME"].apply(clean_name)

salaries["NAME_KEY"] = salaries["PLAYER_NAME"].apply(clean_name)

#Check Duplicate Names

print("Duplicate performance names:")
print(selected["NAME_KEY"].duplicated().sum())

print("Duplicate salary names:")
print(salaries["NAME_KEY"].duplicated().sum())

#Correct Verified naming Differences

name_corrections = {
    "bobbyportis": "bobbyportisjr",
    "christianandersonjr": "christiananderson",
    "daronholmes": "daronholmesii",
    "ggjacksonii": "ggjackson",
    "robertwilliams": "robertwilliamsiii",
    "ronholland": "ronaldhollandii",
    "walterclayton": "walterclaytonjr"
    }

salaries["NAME_KEY"] = salaries ["NAME_KEY"].replace(name_corrections)
#Resolve Duplicate Salary Records

player_salaries = salaries[["NAME_KEY", "SALARY"]].drop_duplicates()

print("Unique salary records:")
print(player_salaries.shape)

print("Remaining duplicates:")
print(player_salaries["NAME_KEY"].duplicated().sum())

#Merge Datasets

nba = pd.merge(
    selected,
    player_salaries,
    on="NAME_KEY",
    how="left",
    validate="one_to_one"
    )

print("Matched players:")
print(nba["SALARY"].notna().sum())

print("Unmatched players:")
print(nba["SALARY"].isna().sum())

#Investigate Unmatched Players

unmatched = nba[nba["SALARY"].isna()]

print(unmatched[[
    "PLAYER_NAME",
    "TEAM_ABBREVIATION",
    "GP",
    "MIN"
    ]].sort_values("MIN", ascending=False).to_string(index=False))

#Investigate Unmatched Salary Records

unused = salaries[
    ~salaries["NAME_KEY"].isin(selected["NAME_KEY"])
    ]

print(unused[[
    "PLAYER_NAME",
    "SALARY_TEAM",
    "SALARY"
    ]].sort_values("SALARY", ascending=False).to_string(index=False))

#Find Potential Name Matches

from difflib import get_close_matches

for name in unmatched["NAME_KEY"]:
    matches = get_close_matches(
        name,
        unused["NAME_KEY"].tolist(),
        n=1,
        cutoff=0.75
        )

    if matches:
        print(name, "---->", matches[0])

#Export unmatched records for review

        unmatched.to_csv("Unmatched_Players.csv", index=False)
        unused.to_csv("Unused_Salaries.csv", index=False)
        nba.to_csv("NBA_Combined_Data.csv", index=False)
#Prepare Regression Dataset

        model_data = nba.dropna(subset=
        ["SALARY"]).copy()

        model_data["SALARY_M"] = model_data["SALARY"] / 1000000

        print(model_data.shape)
        print(model_data["SALARY_M"].describe())

#Select Regression Variables

        features = [
            "AGE",
            "GP",
            "MIN",
            "PTS",
            "REB",
            "AST",
            "STL",
            "BLK",
            "TOV",
            "TS_PCT"
            ]

        X = model_data[features]
        y = model_data["SALARY_M"]

        print(X.shape)
        print(y.shape)

#Machine learning tools

        from sklearn.linear_model import LinearRegression, Ridge
        from sklearn.dummy import DummyRegressor
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        from sklearn.model_selection import KFold, cross_val_predict
        from sklearn.metrics import mean_absolute_error

#Create Valuation Models
        baseline = DummyRegressor(strategy="median")

        linear = LinearRegression()

        ridge = make_pipeline(
            StandardScaler(),
            Ridge(alpha=10)
            )

#Five-fold cross-validation

        cv = KFold(
            n_splits=5,
            shuffle=True,
            random_state=42
            )

        baseline_pred = cross_val_predict(baseline, X, y, cv=cv)

        linear_pred = cross_val_predict(linear, X, y, cv=cv)

        ridge_pred = cross_val_predict(ridge, X, y, cv=cv)

#Evaluate Prediction Accuracy

        print("Baseline MAE:")
        print(mean_absolute_error(y, baseline_pred))

        print("Linear Regression MAE:")
        print(mean_absolute_error(y, linear_pred))

        print("Ridge Regression MAE:")
        print(mean_absolute_error(y, ridge_pred))

#Advanced Machine Learning Models

        from sklearn.ensemble import RandomForestRegressor
        from sklearn.ensemble import GradientBoostingRegressor

        forest = RandomForestRegressor(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=5,
            random_state=42
            )

        forest_pred = cross_val_predict(
            forest, X, y, cv=cv
            )

        print("Random Forest MAE:")
        print(mean_absolute_error(y, forest_pred))

#Gradient Boosting Model

        boost = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.03,
            max_depth=3,
            min_samples_leaf=5,
            random_state=42
            )

        boost_pred = cross_val_predict(
            boost, X, y, cv=cv
            )

        print("Gradient Boosting MAE:")
        print(mean_absolute_error(y, boost_pred))

#Compare Model Performance

        comparison = pd.DataFrame({
            "Model": [
                "Baseline",
                "Linear Regression",
                "Ridge Regression",
                "Random Forest",
                "Gradient Boosting"
                ],
            "MAE_Millions": [
                mean_absolute_error(y, baseline_pred),
                mean_absolute_error(y, linear_pred),
                mean_absolute_error(y, ridge_pred),
                mean_absolute_error(y, forest_pred),
                mean_absolute_error(y, boost_pred)
                ]
            })

        print(comparison.sort_values("MAE_Millions").to_string(index=False))

#Historical NBA Performance

        historical_2025 = leaguedashplayerstats.LeagueDashPlayerStats(
            season="2025-26",
            season_type_all_star="Regular Season",
            per_mode_detailed="Totals",
            timeout=60
            ).get_data_frames()[0]

        historical_2024 = leaguedashplayerstats.LeagueDashPlayerStats(
            season="2024-25",
            season_type_all_star="Regular Season",
            per_mode_detailed="Totals",
            timeout=60
            ).get_data_frames()[0]

        print(historical_2025.shape)
        print(historical_2024.shape)

        historical_2025.to_csv(
            "NBA_Stats_2025-26.csv", index=False
            )
        historical_2024.to_csv(
            "NBA_Stats_2024-25.csv", index=False
            )

#Historical Feature Engineering

        history_features = [
            "GP", "MIN", "PTS", "REB",
            "AST", "STL", "BLK", "TOV"
            ]

        expanded = model_data.copy()

        for year, data in [
            ("2025", historical_2025),
            ("2024", historical_2024)
            ]:
            history = data[["PLAYER_ID"] + history_features].copy()

            history = history.rename(
                columns={col: col + "_" + year
                         for col in
                         history_features}
                )

            expanded = expanded.merge(
                history,
                on="PLAYER_ID",
                how="left",
                validate="one_to_one"
                )

            expanded["PLAYED_" + year] = (
                expanded["GP_" + year].notna().astype(int)
                )

#Handle Missing Historical Records

new_features = [
    col for col in expanded.columns
    if col.endswith(("_2025", "_2024"))
]

expanded[new_features] = expanded[new_features].fillna(0)

X_expanded = expanded[features + new_features]

y_expanded = expanded["SALARY_M"]

print(X_expanded.shape)

#Evaluate Expanded Historical Model

expanded_pred = cross_val_predict(
    boost, X_expanded, y_expanded, cv=cv
)

print("Expanded Model MAE:")
print(mean_absolute_error(y_expanded, expanded_pred))

#Import Advanced NBA Statistics

advanced = leaguedashplayerstats.LeagueDashPlayerStats(
    season="2026-27",
    season_type_all_star="Regular Season",
    date_to_nullable="12/17/2026",

    measure_type_detailed_defense="Advanced",
    timeout=60
    ).get_data_frames()[0]

print(advanced.shape)
print(advanced.columns.tolist())

advanced.to_csv("NBA_Advanced_2026-12-17.csv", index=False)

#Merge Advanced Statistics

advanced_features = [
    "OFF_RATING",
    "DEF_RATING",
    "NET_RATING",
    "USG_PCT",
    "PIE",
    "AST_PCT",
    "REB_PCT",
    "EFG_PCT"
    ]

full_data = expanded.merge(
    advanced[["PLAYER_ID"] + advanced_features],
    on="PLAYER_ID",
    how="left",
    validate="one_to_one"
    )

print(full_data.shape)

#Full Model Features

all_features = features + new_features + advanced_features

X_full = full_data[all_features]

y_full = full_data["SALARY_M"]
print(X_full.shape)
print(X_full.isna().sum())

#Full Model Evaluation

from sklearn.impute import SimpleImputer

full_model = make_pipeline(
    SimpleImputer(strategy="median"),
    boost
    )

full_pred = cross_val_predict(
    full_model, X_full, y_full, cv=cv
    )

print("Full Model MAE:")
print(mean_absolute_error(y_full, full_pred))

#Model Optimization

from sklearn.model_selection import GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

selector = ColumnTransformer([
    ("keep", "passthrough", features + new_features)
    ])

pipeline = Pipeline([
    ("select", selector),
    ("imputer", SimpleImputer(strategy="median")),
    ("model", boost)
    ])

#Hyperparameter Grid

param_grid = {
    "select__transformers": [
        [("keep", "passthrough", features + new_features)],
        [("keep", "passthrough", all_features)]
        ],
    "model__n_estimators": [150, 300],
    "model__max_depth": [2, 3],
    "model__learning_rate": [0.03, 0.05]
    }

#Nested Cross-validation

inner_cv = KFold(
    n_splits=3,
    shuffle=True,
    random_state=123
    )

search = GridSearchCV(
    pipeline,
    param_grid,
    cv=inner_cv,
    scoring="neg_mean_absolute_error"
    )

optimized_pred = cross_val_predict(
    search, X_full, y_full, cv=cv
    )

print("Optimized Model MAE:")
print(mean_absolute_error(y_full, optimized_pred))

#Individual Contract Valuation

valuations = full_data.copy()

valuations["ESTIMATED_SALARY_M"] = optimized_pred

valuations["SURPLUS_M"]  = (
    valuations["ESTIMATED_SALARY_M"]
    - valuations["SALARY_M"]
)

valuations["VALUE_RATIO"] = (
    valuations["ESTIMATED_SALARY_M"]
    / valuations["SALARY_M"]
    )

valuations["VALUE_RANK"] = (
    valuations["SURPLUS_M"]
    .rank(ascending=False, method="min")
    .astype(int)
    )

#Rank NBA Contracts

rankings = valuations.sort_values(
    "SURPLUS_M", ascending=False
    )

display_columns = [
    "PLAYER_NAME",
    "TEAM_ABBREVIATION",
    "SALARY_M",
    "ESTIMATED_SALARY_M",
    "SURPLUS_M",
    "VALUE_RATIO"
    ]

print("TOP 25 UNDERVALUED CONTRACTS")

print(rankings[display_columns].head(25)
      .round(2).to_string(index=False))

print("TOP 25 OVERVALUED CONTRACTS")

print(rankings[display_columns].tail(25)

      .iloc[::-1].round(2).to_string(index=False)
      )

rankings.to_csv(
    "NBA_Contract_Valuations.csv",
    index=False
    )

#Team Financial Efficiency

teams = valuations.groupby("TEAM_ABBREVIATION").agg(
    PLAYERS=("PLAYER_ID", "count"),
    ACTUAL_M=("SALARY_M", "sum"),
    ESTIMATED_M=("ESTIMATED_SALARY_M", "sum"),
    SURPLUS_M=("SURPLUS_M", "sum")
    )

teams["EFFICIENCY"] = (
    teams["ESTIMATED_M"] / teams["ACTUAL_M"]
    )

teams = teams.sort_values(
    "EFFICIENCY", ascending=False
    )

teams["RANK"] = range(1, len(teams) + 1)

print(teams.round(3).to_string())

teams.to_csv("NBA_Team_Efficiency.csv")

#Import Actual NBA Game Results

from nba_api.stats.endpoints import leaguegamelog

games = leaguegamelog.LeagueGameLog(
    season="2026-27",
    season_type_all_star="Regular Season",
    player_or_team_abbreviation="T",
    date_to_nullable="12/17/2026",
    timeout=60
    ).get_data_frames()[0]

print(games.shape)
print(games["GAME_DATE"].max())

#Calculate Actual Standings

games["WIN"] = (games["WL"] == "W").astype(int)

standings = games.groupby("TEAM_ABBREVIATION").agg(
    GAMES=("GAME_ID", "nunique"),
    WINS=("WIN", "sum")
    )

standings["LOSSES"] = (
    standings["GAMES"] - standings["WINS"]
    )

standings["WIN_PCT"] = (
    standings["WINS"] / standings["GAMES"]
    )

print(standings.sort_values(
    "WIN_PCT", ascending=False
    ).to_string())

#Financial Efficiency Versus Winning

team_analysis = teams.join(standings)

coverage = (
    valuations.groupby("TEAM_ABBREVIATION") ["MIN"].sum()
    / selected.groupby("TEAM_ABBREVIATION") ["MIN"].sum()
    )

team_analysis["MINUTE_COVERAGE"] = coverage

print(team_analysis.round(3).to_string())

correlation = team_analysis["EFFICIENCY"].corr(
    team_analysis["WIN_PCT"]
    )

print("Efficiency and winning correlation:")
print(correlation)

team_analysis.to_csv("NBA_Team_Analysis.csv")

#Current Season Valuation

assert np.array_equal(
    valuations["PLAYER_ID"].to_numpy(),
    model_data["PLAYER_ID"].to_numpy()
    )

valuations["CURRENT_VALUE_M"] = boost_pred

valuations["CURRENT_SURPLUS_M"] = (
    valuations["CURRENT_VALUE_M"]
    - valuations["SALARY_M"]
    )

valuations["BENCHMARK_GAP_M"] = (
    valuations["ESTIMATED_SALARY_M"]
    - valuations["CURRENT_VALUE_M"]
    )

#Current Performance Index

valuations["IMPACT_INDEX"] = (
    valuations["PIE"] * valuations["MIN"]
    )

valuations["IMPACT_RANK"] = (
    valuations["IMPACT_INDEX"]
    .rank(ascending=False, method="min")
    .astype(int)
    )

#Compare Valuations Models

cols = [
    "PLAYER_NAME",
    "SALARY_M",
    "ESTIMATED_SALARY_M",
    "CURRENT_VALUE_M",
    "CURRENT_SURPLUS_M",
    "IMPACT_RANK"
    ]

print(valuations.sort_values(
    "CURRENT_SURPLUS_M", ascending=False
    )
[cols].head(25).round(2).to_string(index=False))

print(valuations.loc[
    valuations["NAME_KEY"] == "nikolavucevic", cols].round(2).to_string(index=False))

#Monte Carlo Risk Simulation

residuals = y.to_numpy() - boost_pred

rng = np.random.default_rng(42)

simulations=10000

lower_values = []
upper_values = []
downside_risk = []

for i in range(len(valuations)):
    errors = np.delete(residuals, i)

    sampled_errors = rng.choice(
        errors,
        size=simulations,
        replace=True
        )

    simulated_values = np.maximum(

valuations["CURRENT_VALUE_M"].iloc[i]
        + sampled_errors,
        0
    )

    lower_values.append(
        np.percentile(simulated_values, 5)
        )

    upper_values.append(
        np.percentile(simulated_values, 95)
        )

    downside_risk.append(
        np.mean(simulated_values <

valuations["SALARY_M"].iloc[i])
        )

valuations["LOWER_VALUE_M"] = lower_values
valuations["UPPER_VALUE_M"] = upper_values
valuations["DOWNSIDE_RISK"] = downside_risk

print(valuations[[
    "PLAYER_NAME",
    "SALARY_M",
    "CURRENT_VALUE_M",
    "LOWER_VALUE_M",
    "UPPER_VALUE_M",
    "DOWNSIDE_RISK"
]].head(10).round(3).to_string(index=False)
)

valuations.to_csv(
    "NBA_Final_Valuations.csv",
    index=False
    )

#Financial Stress Testing

from sklearn.base import clone

stress = X.copy()

volume_columns = [
    "GP", "MIN", "PTS", "REB",
    "AST", "STL", "BLK", "TOV"
]

stress[volume_columns] = stress[volume_columns] * 0.80

severe_stress = stress.copy()

production_columns = [
    "PTS", "REB", "AST", "STL", "BLK"
    ]

severe_stress[production_columns] = (
    severe_stress[production_columns] * 0.90
    )

stress_pred = np.zeros(len(X))
severe_pred = np.zeros(len(X))

for train_idx, test_idx in cv.split(X):
    stress_model = clone(boost)

    stress_model.fit(
        X.iloc[train_idx],
        y.iloc[train_idx]

    )

    stress_pred[test_idx] = stress_model.predict(
        stress.iloc[test_idx]
    )

    severe_pred[test_idx] = stress_model.predict(
        severe_stress.iloc[test_idx]
    )

valuations["STRESS_VALUE_M"] = np.maximum(
    stress_pred, 0
)

valuations["SEVERE_VALUE_M"] = np.maximum(
    severe_pred, 0
)

valuations["STRESS_LOSS_M"] = (

valuations["CURRENT_VALUE_M"].clip(lower=0)
    - valuations["STRESS_VALUE_M"]
)

valuations["SEVERE_LOSS_M"] = (

valuations["CURRENT_VALUE_M"].clip(lower=0)
    - valuations["SEVERE_VALUE_M"]
)

print("Total stressed value reduction:")
print(valuations["STRESS_LOSS_M"].sum())

print("Total severe value reduction:")
print(valuations["SEVERE_LOSS_M"].sum())

valuations.to_csv(
    "NBA_Final_Risk_Analysis.csv",
    index=False
    )

#Stress Testing Quality Control

valuations["STRESS_FLAG"] = (
    valuations["STRESS_LOSS_M"] < 0
)

valuations["SEVERE_FLAG"] = (
    valuations["SEVERE_LOSS_M"] < 0
)

print("Inconsistent moderate stress results:")
print(valuations["STRESS_FLAG"].sum())

print("Inconsistent severe stress results:")
print(valuations["SEVERE_FLAG"].sum())

#Proportional Financial Risk Model

valuations["BASE_VALUE_M"] = (

valuations["CURRENT_VALUE_M"].clip(lower=0)
)

valuations["ADJUSTED_STRESS_M"] = (
    valuations["BASE_VALUE_M"] * 0.80
)

valuations["ADJUSTED_SEVERE_M"] = (
    valuations["BASE_VALUE_M"] * 0.80 * 0.90
)

valuations["ADJUSTED_LOSS_M"] = (
    valuations["BASE_VALUE_M"]
    - valuations["ADJUSTED_SEVERE_M"]
)

print(valuations["ADJUSTED_LOSS_M"].sum())

valuations.to_csv(
    "NBA_Completed_Analysis.csv",
    index=False
)
