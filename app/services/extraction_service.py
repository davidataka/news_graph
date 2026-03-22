import asyncio

from clients.llm_client import LLMClient
from schemas import KnowledgeGraph


class ExtractionService:
    def __init__(self, llm_client: LLMClient, max_concurrent: int = 3):
        self.llm_client = llm_client
        self.semaphore = asyncio.Semaphore(max_concurrent)

    async def extract_from_article(self, text: str, title: str) -> KnowledgeGraph:
        return await self.llm_client.extract_knowledge_graph(text, title, self.semaphore)