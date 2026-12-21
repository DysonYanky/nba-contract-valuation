#NBA Contract Valuation Dashboard

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

folder = Path(__file__).resolve().parent

players = pd.read_csv(
    folder / "NBA_Completed_Analysis.csv"
)

teams = pd.read_csv(
    folder / "NBA_Team_Analysis.csv"
)

models = pd.read_csv(
    folder / "NBA_Model_Comparison.csv"
)

print("Dashboard data loaded successfully")

#Create Financial Analytics Dashboard

fig, ax = plt.subplots(2, 2, figsize=(16, 10))

#Chart 1: Model Accuracy

models = models.sort_values("MAE_Millions", ascending=False)

ax[0, 0].barh(
    models["Model"],
    models["MAE_Millions"],
    color="steelblue"
)

ax[0, 0].set_title("Model Accuracy Comparison")
ax[0, 0].set_xlabel("Mean Absolute Error ($M)")

#Chart 2: Actual Versus Estimated Salaries

ax[0, 1].scatter(
    players["SALARY_M"],
    players["ESTIMATED_SALARY_M"],
    alpha=0.5
)

ax[0, 1].plot([0, 70], [0, 70], "--", color="gray")
ax[0, 1].set_title("Actual vs Estimated Salaries")
ax[0, 1].set_xlabel("Actual Salary ($M)")
ax[0, 1].set_ylabel("Estimated Salary ($M)")

#Chart 3: Financial Efficiency Versus Winning

ax[1, 0].scatter(
    teams["EFFICIENCY"],
    teams["WIN_PCT"]
)

ax[1, 0].set_title("Financial Efficiency vs Winning")
ax[1, 0].set_xlabel("Salary Efficiency Ratio")
ax[1, 0].set_ylabel("Winning Percentage (0-1)")

#Chart 4: Financial Stress Scenarios

scenarios = ["Normal", "Moderate", "Severe"]

values = [
    players["BASE_VALUE_M"].sum(),
    players["ADJUSTED_STRESS_M"].sum(),
    players["ADJUSTED_SEVERE_M"].sum()
]

ax[1, 1].bar(scenarios, values, color="steelblue")
ax[1, 1].set_title("Proportional Stress Scenarios")
ax[1, 1].set_ylabel("Modeled Salary Value ($M)")

fig.suptitle(
    "NBA Contract Valuation and Financial Risk Analysis",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()

fig.savefig(
    folder / "NBA_Financial_Dashboard.png",
    dpi=300,
    bbox_inches="tight"
)

#Export Professional Excel Workbook

player_columns = [
    "PLAYER_NAME",
    "TEAM_ABBREVIATION",
    "SALARY_M",
    "ESTIMATED_SALARY_M",
    "CURRENT_VALUE_M",
    "CURRENT_SURPLUS_M",
    "IMPACT_RANK",
    "LOWER_VALUE_M",
    "UPPER_VALUE_M",
    "DOWNSIDE_RISK",
    "ADJUSTED_SEVERE_M",
    "ADJUSTED_LOSS_M"
]

player_report = players[player_columns].sort_values(
    "CURRENT_SURPLUS_M", ascending=False
)

with pd.ExcelWriter(
    folder / "NBA_Financial_Report.xlsv",
    engine="openpyxl"
) as writer:
    player_report.round(3).to_excel(
        writer, sheet_name="Player Rankings", index=False
        )

    teams.round(3).to_excel(
        writer, sheet_name="Team Rankings", index=False
        )

    models.round(3).to_excel(
        writer, sheet_name="Model Accuracy", index=False
        )

    players.round(3).to_excel(
        writer, sheet_name="Full Database", index=False
        )

#Current Season Team Valuation

current_teams = players.groupby("TEAM_ABBREVIATION").agg(
    PLAYERS=("PLAYER_ID", "count"),
    ACTUAL_M=("SALARY_M", "sum"),
    CURRENT_M=("CURRENT_VALUE_M", "sum"),
    HISTORICAL_M=("ESTIMATED_SALARY_M", "sum")
)

current_teams["CURRENT_SURPLUS_M"] = (
    current_teams["CURRENT_M"]
    - current_teams["ACTUAL_M"]
)

current_teams["CURRENT_EFFICIENCY"] = (
    current_teams["CURRENT_M"]
                  / current_teams["ACTUAL_M"]
)
    
current_teams = current_teams.sort_values(
    "CURRENT_EFFICIENCY", ascending=False
)

current_teams["RANK"] = range(1, len(current_teams) + 1)

print(current_teams.round(3).to_string())

current_teams.to_csv(
        folder / "NBA_Current_Team_Rankings.csv"
)

with pd.ExcelWriter(
    folder / "NBA_Financial_Report.xlsx",
    engine="openpyxl",
    mode="w",
) as writer:

    players.round(3).to_excel(
        writer, sheet_name="Player Rankings", index=False
        )

    teams.round(3).to_excel(
        writer, sheet_name="Historical Team Rankinfs", index=False
        )
    
    current_teams.round(3).to_excel(
        writer, sheet_name="Current Team Rankings"
        )

    models.round(3).to_excel(
        writer, sheet_name="Model Accuracy", index=False
        )

print("Excel report created successfully")
    
plt.show()
