from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict


class Applicant(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    RevolvingUtilizationOfUnsecuredLines: float = Field(ge=0, description="Balance / credit limit on revolving lines")
    age: int = Field(ge=18, le=110)
    NumberOfTime30_59DaysPastDueNotWorse: int = Field(0, ge=0, alias="NumberOfTime30-59DaysPastDueNotWorse")
    DebtRatio: float = Field(ge=0)
    MonthlyIncome: Optional[float] = Field(None, ge=0)
    NumberOfOpenCreditLinesAndLoans: int = Field(ge=0)
    NumberOfTimes90DaysLate: int = Field(0, ge=0)
    NumberRealEstateLoansOrLines: int = Field(0, ge=0)
    NumberOfTime60_89DaysPastDueNotWorse: int = Field(0, ge=0, alias="NumberOfTime60-89DaysPastDueNotWorse")
    NumberOfDependents: Optional[int] = Field(None, ge=0)


class Prediction(BaseModel):
    probability_of_default: float
    score: int
    decision: str
    reasons: List[str]
