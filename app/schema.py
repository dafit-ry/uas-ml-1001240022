from pydantic import BaseModel


class CarInput(BaseModel):
    Make: str
    Model: str
    Year: int
    Fuel_Type: str
    Transmission: str
    Engine_Size: float
    Mileage: int
    Horsepower: float
    Torque: float
    Owners: int
    Accident_History: float
    Service_History: str
    Color: str
    Body_Type: str
    Drivetrain: str
    Fuel_Efficiency: float
    Location: str