import asyncio
import json
from datetime import datetime
from typing import List, Dict, Any
import signal
import sys

from config import settings
from clients.weaviate_client import get_weaviate_client, get_weaviate_sync_client
from clients.neo4j_client import get_neo4j_client
from clients.llm_client import LLMClient
from services.embedding_service import EmbeddingService
from services.extraction_service import ExtractionService
from services.graph_service import GraphService
from services.article_service import ArticleService
from services.chunking_service import ChunkingService
from schemas import Article

import requests


async def process_single_article(
        article_data: Dict[str, Any],
        article_service: ArticleService,
        extraction_service: ExtractionService,
        graph_service: GraphService,
        embedding_service: EmbeddingService,
        semaphore: asyncio.Semaphore
) -> None:
    async with semaphore:
        try:
            article = Article(
                id=article_data["id"],
                title=article_data["title"],
                text=article_data["text"],
                date=datetime.fromisoformat(article_data["date"]),
                source=article_data.get("source", "unknown")
            )

            combined_text = f"Title: {article.title}\n\n{article.text}"
            embedding = await embedding_service.embed_single(combined_text)

            await article_service.store_article(article, embedding)
            graph = await extraction_service.extract_from_article(article.text, article.title)
            print(graph)
            await graph_service.store_graph(article.id, article.title, graph)

        except Exception as e:
            print(f"Error processing article {article_data.get('id')}: {e}")


def get_articles(status: str = "raw") -> list[dict]:
    response = requests.get(
        f"{settings.parsing_api_url}/articles",
        params={"status": status},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def transform_articles(raw_data: list[dict]) -> list[dict]:
    key_mapping = {
        "source_name": "source",
        "title": "title",
        "published_at": "date",
        "id": "id",
        "text": "text",
    }

    return [
        {key_mapping.get(k, k): v for k, v in item.items()}
        for item in raw_data
    ]


async def process_batch(articles: list[dict]) -> None:
    if not articles:
        print(f"[{datetime.now()}] Нет новых статей для обработки")
        return

    print(f"[{datetime.now()}] Начинаем обработку {len(articles)} статей...")

    llm_client = LLMClient(
        base_url=settings.vllm_base_url,
        api_key=settings.vllm_api_key,
        model=settings.vllm_model,
        embedding_url=settings.vllm_base_url_embeddings
    )

    async with get_weaviate_client() as weaviate_client:
        async with get_neo4j_client(
                settings.neo4j_base_url,
                settings.neo4j_user,
                settings.neo4j_pass
        ) as neo4j_client:
            article_service = ArticleService(weaviate_client)
            graph_service = GraphService(neo4j_client)
            embedding_service = EmbeddingService(
                llm_client,
                max_concurrent=settings.vllm_max_concurrent_requests_embeddings
            )
            extraction_service = ExtractionService(
                llm_client,
                max_concurrent=settings.vllm_max_concurrent_requests
            )

            semaphore = asyncio.Semaphore(settings.vllm_max_concurrent_requests)

            tasks = [
                process_single_article(
                    article, article_service, extraction_service,
                    graph_service, embedding_service, semaphore
                )
                for article in articles
            ]

            await asyncio.gather(*tasks)

    print(f"[{datetime.now()}] Обработка статей завершена")

    with get_weaviate_sync_client() as weaviate_client:
        print(f"[{datetime.now()}] Создание чанков...")
        chunk_service = ChunkingService(
            weaviate_client,
            settings.vllm_base_url_embeddings
        )
        num_chunks = await chunk_service.process_articles()
        print(f"[{datetime.now()}] Создано {num_chunks} чанков")


async def run_single_cycle() -> None:
    try:
        raw_data = get_articles("processed")
        articles = transform_articles(raw_data)

        await process_batch(articles)

    except requests.exceptions.RequestException as e:
        print(f"[{datetime.now()}] Ошибка при получении статей: {e}")
    except Exception as e:
        print(f"[{datetime.now()}] Неожиданная ошибка: {e}")


running = True


def signal_handler(sig, frame):
    global running
    print("\nПолучен сигнал остановки, завершаем работу...")
    running = False


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

async def run_scheduler():
    INTERVAL_SECONDS = 30 * 60

    print(f"[{datetime.now()}] Планировщик запущен. Интервал: {INTERVAL_SECONDS // 60} минут")

    await run_single_cycle()

    while running:
        print(f"[{datetime.now()}] Ожидание следующего цикла...")

        try:
            await asyncio.wait_for(
                asyncio.Future(),
                timeout=INTERVAL_SECONDS
            )
        except asyncio.TimeoutError:
            pass

        if not running:
            break

        await run_single_cycle()

    print(f"[{datetime.now()}] Планировщик остановлен")


if __name__ == "__main__":
    asyncio.run(run_scheduler())