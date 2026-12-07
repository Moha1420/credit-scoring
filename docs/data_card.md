# Data Card: Give Me Some Credit (Kaggle)

- **Source**: Kaggle competition "Give Me Some Credit" (`cs-training.csv`). Download from kaggle.com/c/GiveMeSomeCredit (the copy used here came from a public GitHub mirror because Kaggle was not reachable from the build sandbox).
- **Size**: 150,000 borrowers, 10 features, binary target `SeriousDlqin2yrs` (90+ days past due within 2 years).
- **Class balance**: 6.68% positive (default).
- **Missing**: MonthlyIncome 19.8%, NumberOfDependents 2.6%.
- **Known issues handled in `src/features.py`**: delinquency columns contain placeholder codes 96/98 (set to missing); utilization and DebtRatio have extreme outliers (capped); implausible ages (<18, >100) set to missing; DebtRatio holds absolute amounts when income is missing.
- **Sensitive attributes**: age only. No gender, race, or location.
- **License**: Kaggle competition terms apply; check before redistribution (raw data is git-ignored).
