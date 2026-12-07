# Model Card: Credit Scoring (PD Scorecard)

## Intended use
Rank-order consumer applicants by probability of serious delinquency (90+ days past due) within 2 years, and convert to a score for approve/decline decisions. **Not** for pricing, collections, or populations unlike the training data (US-style consumer credit bureau features).

## Model
WoE-binned logistic regression (production). Score = Offset + Factor x ln(good:bad odds); 600 points = 50:1 odds, 20 points to double the odds. Challenger: calibrated LightGBM.

## Performance (20% stratified hold-out, n=30,000)
| Model | AUC | Gini | KS | Brier |
|---|---|---|---|---|
| Scorecard (production) | 0.851 | 0.703 | 0.558 | 0.0522 |
| LightGBM calibrated | 0.859 | 0.719 | 0.564 | 0.0495 |

The challenger gains about 0.008 AUC. The scorecard is kept for production because the gain is small and the scorecard gives auditable reason codes.

## Policy at cutoff 600
Approval rate 46.3%; bad rate among approved 0.9% vs 11.6% among declined.

## Top features by Information Value
|                                      |    iv |
|:-------------------------------------|------:|
| TotalPastDue                         | 1.184 |
| RevolvingUtilizationOfUnsecuredLines | 1.092 |
| NumberOfTime30-59DaysPastDueNotWorse | 0.662 |
| age                                  | 0.244 |
| IncomePerDependent                   | 0.098 |
| NumberOfOpenCreditLinesAndLoans      | 0.083 |

## Fairness check (by age band)
| band          |    n |   approval_rate |   bad_rate |
|:--------------|-----:|----------------:|-----------:|
| (0.0, 30.0]   | 2124 |           0.187 |      0.129 |
| (30.0, 40.0]  | 4832 |           0.267 |      0.099 |
| (40.0, 50.0]  | 7102 |           0.351 |      0.084 |
| (50.0, 60.0]  | 6916 |           0.484 |      0.059 |
| (60.0, 120.0] | 9020 |           0.706 |      0.027 |

Approval rates rise with age, tracking real differences in bad rates. **Age is a protected attribute in many lending regulations**; its use as a direct model input must be reviewed by legal/compliance before real deployment. Other protected attributes (gender, race) are not in the data, so fairness on them cannot be assessed.

## Limitations
- Public competition data (2011-era, US); no time column, so no out-of-time validation was possible.
- Target is observed only for approved applicants in the original data (reject-inference bias not addressed).
- Missing income (about 20% of rows) is its own WoE bin, which may encode data-collection patterns.
- Random split can overstate performance versus a time-based split.

## Monitoring
PSI on score distribution (src/monitor.py): <0.10 stable, 0.10-0.25 investigate, >0.25 retrain.
