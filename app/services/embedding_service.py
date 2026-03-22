import asyncio
from typing import List

from clients.llm_client import LLMClient


class EmbeddingService:
    def __init__(self, llm_client: LLMClient, max_concurrent: int = 5):
        self.llm_client = llm_client
        self.semaphore = asyncio.Semaphore(max_concurrent)

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return await self.llm_client.get_embeddings(texts, self.semaphore)

    async def embed_single(self, text: str) -> List[float]:
        results = await self.embed_texts([text])
        return results[0]