import asyncio
import httpx
import json
import numpy as np
import umap
import hdbscan
from datetime import datetime
from typing import List, Dict, Any

import weaviate
import weaviate.classes.config as wv_config
from neo4j import AsyncGraphDatabase
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from config import settings
from rag import build_chunk_collection

async_llm_client = AsyncOpenAI(base_url=settings.vllm_base_url, api_key=settings.vllm_api_key)
neo4j_driver = AsyncGraphDatabase.driver(settings.neo4j_base_url, auth=(settings.neo4j_user, settings.neo4j_pass))


class Relation(BaseModel):
    source: str = Field(description="id соответствующего entity")
    target: str = Field(description="id соответствующего target entity")
    relation_type: str
    desc: str


class Entity(BaseModel):
    id: str = Field(description="придуманный id сущности для указания в связях")
    name: str
    type: str = Field(description="тип сущности на английском капсом")


class GraphExtraction(BaseModel):
    entities: List[Entity]
    relations: List[Relation]


# ==========================================
# 2. АСИНХРОННЫЕ КЛИЕНТЫ
# ==========================================

async def get_embeddings_async(texts: List[str], sem: asyncio.Semaphore) -> List[List[float]]:
    async with sem:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                settings.vllm_base_url_embeddings,
                headers={"Content-Type": "application/json"},
                json={"input": texts},
                timeout=30.0
            )
            response.raise_for_status()
            data = response.json()
            return [item["embedding"] for item in data["data"]]


async def extract_graph_async(full_text: str, article_title: str, sem: asyncio.Semaphore) -> GraphExtraction:
    """Извлекает граф знаний из всей статьи целиком."""
    prompt = f"""
    Проанализируй новостную статью целиком.
    Заголовок: {article_title}

    Извлеки все ключевые сущности (люди, компании, локации) и связи между ними.
    Каждая связь должна иметь 'source', 'target', 'relation_type' (коротко, например "ВЛАДЕЕТ") и 'desc' (детальное описание связи из текста).
    Верни результат строго в формате JSON.

    Текст статьи: {full_text}
    """
    async with sem:
        try:
            response = await async_llm_client.chat.completions.create(
                model=settings.vllm_model,
                messages=[
                    {"role": "system",
                     "content": "Ты эксперт-аналитик по извлечению графов знаний. Отвечай только валидным JSON."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object",
                                 "json_schema": {
                                     "name": 'graph_extraction',
                                     "schema": GraphExtraction.model_json_schema(),
                                 }
                                 },
                temperature=0.3
            )
            print(response.choices[0].message.content)
            raw_json = json.loads(response.choices[0].message.content)
            print(GraphExtraction(**raw_json))
            return GraphExtraction(**raw_json)
        except Exception as e:
            print(f"Ошибка LLM при обработке статьи '{article_title}': {e}")
            return GraphExtraction(entities=[], relations=[])


# ==========================================
# 3. WEAVIATE: ТОЛЬКО ОДНА КОЛЛЕКЦИЯ
# ==========================================

async def setup_weaviate_collections(client: weaviate.WeaviateAsyncClient):
    """Создает единую коллекцию Article для поиска и кластеризации."""
    if not await client.collections.exists("Article"):
        await client.collections.create(
            name="Article",
            properties=[
                wv_config.Property(name="article_id", data_type=wv_config.DataType.INT),
                wv_config.Property(name="title", data_type=wv_config.DataType.TEXT),
                wv_config.Property(name="date", data_type=wv_config.DataType.DATE),
                wv_config.Property(name="source", data_type=wv_config.DataType.TEXT),
                wv_config.Property(name="full_text", data_type=wv_config.DataType.TEXT),
                wv_config.Property(name="cluster_id", data_type=wv_config.DataType.INT),
            ]
        )


# ==========================================
# 4. ОБРАБОТКА СТАТЬИ
# ==========================================

async def process_article(article: Dict[str, Any], weaviate_client: weaviate.WeaviateAsyncClient,
                          llm_sem: asyncio.Semaphore, embed_sem: asyncio.Semaphore):
    collection = weaviate_client.collections.get("Article")
    title = article["title"]
    text = article["text"]
    date_str = article["date"]

    print(f"-> Начинаем обработку: {title}")

    # 1. Получаем эмбеддинг всей статьи (Для поиска и кластеризации)
    # Объединяем заголовок и текст для большей смысловой плотности
    combined_text = f"Title: {title}\n\n{text}"
    article_embed = (await get_embeddings_async([combined_text], embed_sem))[0]
    print(article_embed)
    # 2. Сохраняем в Weaviate
    dt_obj = datetime.fromisoformat(date_str)
    article_uuid_obj = await collection.data.insert(
        properties={
            "article_id": article['id'],
            "title": title,
            "date": dt_obj,
            "source": article["source"],
            "full_text": text,
            "cluster_id": -1
        },
        vector=article_embed
    )
    article_uuid = str(article_uuid_obj)

    # 3. Извлекаем граф из ВСЕЙ статьи
    graph = await extract_graph_async(text, title, llm_sem)

    entities = {e.id: [e.name, e.type] for e in graph.entities}

    # 2. Магия Cypher: Привязываем граф к ID статьи!
    async with neo4j_driver.session() as session:
        for rel in graph.relations:
            source_type = entities[rel.source][1]
            target_type = entities[rel.target][1]
            query = """
            // 1. Создаем узел самой статьи (мост к Weaviate)
            MERGE (a:Article {id: $article_id})
            ON CREATE SET a.title = $article_title

            // 2. Создаем сущности
            MERGE (s:Entity {name: $source, type: $source_type})
            MERGE (t:Entity {name: $target, type: $target_type})

            // 3. Статья "упоминает" эти сущности
            MERGE (a)-[:MENTIONS]->(s)
            MERGE (a)-[:MENTIONS]->(t)

            // 4. Связываем сущности и записываем, в каких статьях это было!
            // Используем type в MERGE, чтобы разные типы связей не слипались
            MERGE (s)-[r:RELATED_TO {type: $relation_type}]->(t)
            ON CREATE SET 
                r.desc = $desc, 
                r.article_ids = [$article_id] // Инициализируем массив
            ON MATCH SET 
                // Если связь уже есть, добавляем новый ID статьи в массив (если его там нет)
                r.article_ids = CASE 
                                WHEN $article_id IN r.article_ids THEN r.article_ids 
                                ELSE r.article_ids + $article_id 
                                END
            """
            await session.run(query,
                              article_id=article['id'],
                              article_title=title,
                              source=entities[rel.source][0],
                              target=entities[rel.target][0],
                              relation_type=rel.relation_type,
                              target_type=target_type,
                              source_type=source_type,
                              desc=rel.desc)


# ==========================================
# 5. КЛАСТЕРИЗАЦИЯ
# ==========================================

async def run_clustering(weaviate_client: weaviate.WeaviateAsyncClient):
    print("\n[КЛАСТЕРИЗАЦИЯ] Сбор данных...")
    collection = weaviate_client.collections.get("Article")

    all_articles = await collection.query.fetch_objects(include_vector=True, limit=10000)

    if len(all_articles.objects) < 3:  # Для HDBSCAN нужно хотя бы пару точек
        print("Слишком мало статей для кластеризации.")
        return

    uuids = [obj.uuid for obj in all_articles.objects]
    vectors = [obj.vector["default"] for obj in all_articles.objects]
    vectors_np = np.array(vectors)

    print(f"[КЛАСТЕРИЗАЦИЯ] UMAP + HDBSCAN для {len(vectors_np)} статей...")

    # UMAP сжимает векторы (например, с 384 до 5 размерностей), чтобы HDBSCAN не сошел с ума
    reducer = umap.UMAP(n_components=32, metric='cosine', random_state=42)
    reduced_embeddings = reducer.fit_transform(vectors_np)

    # min_cluster_size=2 означает, что 2 похожие новости уже образуют инфоповод
    clusterer = hdbscan.HDBSCAN(min_cluster_size=2, metric='euclidean', cluster_selection_method='eom')
    cluster_labels = clusterer.fit_predict(reduced_embeddings)

    num_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    print(f"[КЛАСТЕРИЗАЦИЯ] Найдено {num_clusters} инфоповодов.")

    # Обновляем cluster_id
    for uuid, cluster_id in zip(uuids, cluster_labels):
        await collection.data.update(
            uuid=uuid,
            properties={"cluster_id": int(cluster_id)}
        )
    print("[КЛАСТЕРИЗАЦИЯ] Weaviate успешно обновлен.")


# ==========================================
# 6. ЗАПУСК
# ==========================================

async def main():
    llm_sem = asyncio.Semaphore(settings.vllm_max_concurrent_requests)
    embed_sem = asyncio.Semaphore(settings.vllm_max_concurrent_requests_embeddings)

    # Пример новостей (2 про Дурова, 1 про ИИ)
    with open('data.json', 'r', encoding='utf-8') as f:
        data = json.load(f)

    key_mapping = {
        'source_name': 'source',
        'title': 'title',
        'published_at': 'date',
        'id': 'id',
        'text': 'text',
    }

    # Переименование ключей во всех словарях списка
    mock_news = []
    for item in data:
        new_item = {key_mapping.get(k, k): v for k, v in item.items()}
        mock_news.append(new_item)

    async with weaviate.use_async_with_local() as w_client:
        await setup_weaviate_collections(w_client)

        print("=== НАЧАЛО ИНЖЕСТА (АСИНХРОННО) ===")
        # Все статьи обрабатываются параллельно!
        tasks = [process_article(news, w_client, llm_sem, embed_sem) for news in mock_news]
        await asyncio.gather(*tasks)

        print("\n=== НАЧАЛО КЛАСТЕРИЗАЦИИ ===")
        await run_clustering(w_client)

    await neo4j_driver.close()

    await build_chunk_collection()


if __name__ == "__main__":
    asyncio.run(main())
