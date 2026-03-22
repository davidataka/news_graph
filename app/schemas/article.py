from pydantic import BaseModel
from datetime import datetime


class Article(BaseModel):
    id: int
    title: str
    text: str
    date: datetime
    source: str
