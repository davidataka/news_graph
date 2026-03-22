from pydantic import BaseModel, Field


class Entity(BaseModel):
    id: str = Field(description="Unique identifier for entity referencing")
    name: str = Field(description="Canonical entity name")
    type: str = Field(description="Entity type in UPPER_CASE (PERSON, ORGANIZATION, LOCATION, EVENT, PRODUCT)")