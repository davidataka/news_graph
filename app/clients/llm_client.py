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
        return f"""Проанализируй новостную статью и извлеки граф знаний (только ключевые сущности новости и связи между ними).

        Заголовок статьи: {title}

        Инструкции по извлечению:
        1. СУЩНОСТИ (Entities):
           - Найди все значимые сущности: люди, компании, организации, локации, события, продукты, технологии.
           - id: Уникальный идентификатор на латинице с нижним подчеркиванием (например: "elon_musk", "gazprom", "moscow").
           - name: Официальное или полное имя сущности на русском языке (например: "Илон Маск", "ПАО Газпром").
           - type: Один из стандартных типов строго в UPPER_CASE: PERSON, ORGANIZATION, LOCATION, EVENT, PRODUCT, TECHNOLOGY, SECTOR, etc..

        2. СВЯЗИ (Relations):
           - source и target: Должны строго совпадать с `id` извлеченных сущностей.
           - relation_type: Короткий тип связи (глагол или отглагольное существительное) строго в UPPER_CASE. Примеры: ВЛАДЕЕТ, УЧАСТВУЕТ_В, РАСПОЛОЖЕН_В, ПРОИЗВОДИТ, ИНВЕСТИРУЕТ, КРИТИКУЕТ, СОЗДАЛ, ПОДПИСАЛ_СОГЛАШЕНИЕ.
           - description: Развернутое описание связи на русском языке. Объясни контекст: ПОЧЕМУ или КАК они связаны в рамках данной статьи. (Например: "Илон Маск инвестировал 1 млрд долларов в развитие новых технологий Tesla в 2023 году").

        Текст статьи:
        {text}

        Сформируй ответ в виде валидного JSON, соответствующего схеме KnowledgeGraph."""
