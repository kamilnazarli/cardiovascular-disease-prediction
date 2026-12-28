"""Request and response shape for the API"""


from pydantic import BaseModel, Field, model_validator
from typing import Literal, Annotated

# Reusable constrained types
PositiveAge = Annotated[float, Field(ge=1, le=120, description="Age in years")]
HeightCm = Annotated[int, Field(ge=50, le=230, description="Height in centimeters")]
WeightKg = Annotated[float, Field(ge=20, le=300, description="Weight in kilograms")]
SystolicBP = Annotated[float, Field(ge=40, le=300, description="Systolic blood pressure")]
DiastolicBP = Annotated[float, Field(ge=20, le=200, description="Diastolic blood pressure")]

BinaryFlag = Literal[0, 1]
OrdinalLevel = Literal[1, 2, 3]


class PatientIn(BaseModel):
    """One patient's raw input fields"""


    age: PositiveAge
    gender: Literal[1, 2] = Field(..., description="1 = female, 2 = male")
    height: HeightCm
    weight: WeightKg
    ap_hi: SystolicBP
    ap_lo: DiastolicBP
    cholesterol: OrdinalLevel = Field(..., description="1 = normal, 2 = above normal, 3 = well above normal")
    gluc: OrdinalLevel = Field(..., description="1 = normal, 2 = above normal, 3 = well above normal")
    smoke: BinaryFlag = Field(..., description="0 = non-smoker, 1 = smoker")
    alco: BinaryFlag = Field(..., description="0 = does not drink, 1 = drinks alcohol")
    active: BinaryFlag = Field(..., description="0 = inactive, 1 = physically active")


    @model_validator(mode="after")
    def check_ap(self):
        if self.ap_hi <= self.ap_lo:
            raise ValueError("Systolic blood pressure(ap_hi) can not be less equal than diastolic blood pressure(ap_lo)")

        return self
        


class PatientOut(BaseModel):
    """One patient's output fields"""

    probability: float
    decision: Literal["Negative", "Positive", "Review"]
    confidence: float
    confidence_level: Literal["Low", "Medium", "High"]

