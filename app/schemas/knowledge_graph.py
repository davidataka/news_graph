from pydantic import BaseModel, Field
from typing import List
from schemas.relation import Relation
from schemas.entity import Entity



class KnowledgeGraph(BaseModel):
    entities: List[Entity] = Field(default_factory=list)
    relations: List[Relation] = Field(default_factory=list)
