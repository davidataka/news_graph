from pydantic import BaseModel
from datetime import datetime

class Chunk(BaseModel):
    article_id: int
    title: str
    date: datetime
    cluster_id: int = -1
    text: str