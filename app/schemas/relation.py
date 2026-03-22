from pydantic import BaseModel, Field


class Relation(BaseModel):
    source: str = Field(description="Unique ID of source entity")
    target: str = Field(description="Unique ID of target entity")
    relation_type: str = Field(description="Relationship type in UPPER_CASE")
    description: str = Field(description="Detailed description of the relationship context")
