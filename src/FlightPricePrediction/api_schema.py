"""Request/response contracts for the prediction API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Airline = Literal["AirAsia", "Air_India", "GO_FIRST", "Indigo", "SpiceJet", "Vistara"]
City = Literal["Bangalore", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai"]
TimeOfDay = Literal["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]
Stops = Literal["zero", "one", "two_or_more"]
CabinClass = Literal["Economy", "Business"]


class FlightQuery(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "airline": "Vistara", "source_city": "Delhi", "destination_city": "Mumbai",
                "departure_time": "Morning", "arrival_time": "Afternoon", "stops": "zero",
                "class": "Economy", "duration": 2.25, "days_left": 14,
            }
        },
    )

    airline: Airline
    source_city: City
    destination_city: City
    departure_time: TimeOfDay
    arrival_time: TimeOfDay
    stops: Stops
    # "class" is a Python keyword, so the attribute is travel_class but the
    # JSON field keeps the dataset's name.
    travel_class: CabinClass = Field(alias="class")
    duration: float = Field(gt=0, le=50, description="Flight time in hours")
    days_left: int = Field(ge=1, le=60, description="Days between booking and departure")

    @model_validator(mode="after")
    def _different_cities(self):
        if self.source_city == self.destination_city:
            raise ValueError("source_city and destination_city must differ")
        return self

    def as_row(self) -> dict:
        row = self.model_dump(by_alias=True)
        return row


class FarePrediction(BaseModel):
    price: float = Field(description="Predicted fare")
    low: float = Field(description="10th percentile of the predicted range")
    high: float = Field(description="90th percentile of the predicted range")
    currency: str = "INR"
    model_version: str


class BatchRequest(BaseModel):
    flights: list[FlightQuery] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[FarePrediction]
