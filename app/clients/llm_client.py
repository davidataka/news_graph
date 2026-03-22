from openai import AsyncOpenAI
import httpx
from typing import List
import asyncio

from schemas import KnowledgeGraph


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, embedding_url: str):
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.embedding_url = embedding_url

    async def get_embeddings(self, texts: List[str], semaphore: asyncio.Semaphore) -> List[List[float]]:
        async with semaphore:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    self.embedding_url,
                    headers={"Content-Type": "application/json"},
                    json={"input": texts},
                    timeout=30.0
                )
                response.raise_for_status()
                data = response.json()
                return [item["embedding"] for item in data["data"]]

    async def extract_knowledge_graph(self, text: str, title: str, semaphore: asyncio.Semaphore) -> KnowledgeGraph:
        prompt = self._build_extraction_prompt(text, title)

        async with semaphore:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert knowledge graph extraction system. "
                            "Извлеки ключевые сущности и типы свзей между ними из новостей . "
                            "Return valid JSON strictly adhering to the provided schema. "
                            "Use relationship types in UPPER_CASE and specific, consistent entity types and ."
                        )
                    },
                    {"role": "user", "content": prompt}
                ],
                response_format={
                    "type": "json_object",
                    "schema": KnowledgeGraph.model_json_schema()
                },
                temperature=0.1,
            )

            print(response)

            content = response.choices[0].message.content
            return KnowledgeGraph.model_validate_json(content)

    def _build_extraction_prompt(self, text: str, title: str) -> str:
        return f"""Analyze the following news article and extract a comprehensive knowledge graph.

Article Title: {title}

Extraction Guidelines:
1. Identify all significant entities (people, organizations, locations, events, products, technologies, etc.)
2. Assign unique, descriptive IDs to each entity (e.g., "elon_musk", "tesla_inc")
3. Assign descriptive names to each entity (in the appropriate language)
4. Use standardized entity types: PERSON, ORGANIZATION, LOCATION, EVENT, PRODUCT, TECHNOLOGY, SECTOR, etc.
5. Extract directed relationships (коротко, например "ВЛАДЕЕТ", etc.)
6. Provide detailed descriptions relationship nature (in russian)

Article Content:
{text}

Output valid JSON matching the KnowledgeGraph schema."""
