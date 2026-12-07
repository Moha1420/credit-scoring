from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "cs-training.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

TARGET = "SeriousDlqin2yrs"

# Scorecard scaling: 600 points at 50:1 good/bad odds, 20 points to double the odds
BASE_SCORE, BASE_ODDS, PDO = 600, 50, 20
CUTOFF_SCORE = 600  # approve at or above this score

RAW_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines", "age",
    "NumberOfTime30-59DaysPastDueNotWorse", "DebtRatio", "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans", "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines", "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]
