import asyncio
from typing import List, Dict, Any, TypedDict
from collections import Counter
from datetime import datetime
import json

from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
import weaviate
import weaviate.classes.config as wv_config
from weaviate.classes.query import Filter
from neo4j import AsyncGraphDatabase
from langchain_weaviate import WeaviateVectorStore
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langgraph.graph import StateGraph, END
from chonkie import TokenChunker

# Подключаем настройки (предполагаем, что они у вас в config.py)
from config import settings

app = FastAPI(title="Advanced GraphRAG API")

# ==========================================
# 1. КЛИЕНТЫ И ЭМБЕДДЕР
# ==========================================
from openai import AsyncOpenAI

async_llm_client = AsyncOpenAI(base_url=settings.vllm_base_url, api_key=settings.vllm_api_key)
neo4j_driver = AsyncGraphDatabase.driver(settings.neo4j_base_url, auth=(settings.neo4j_user, settings.neo4j_pass))


# Обертка для LangChain над вашим VLLM API
class VLLMEmbeddings(Embeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        import requests
        resp = requests.post(settings.vllm_base_url_embeddings, json={"input": texts})
        return [item["embedding"] for item in resp.json()["data"]]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


embeddings_model = VLLMEmbeddings()
chunker = TokenChunker(chunk_size=512, chunk_overlap=64)


# ==========================================
# 2. ПОДГОТОВКА БАЗЫ (ЧАНКИНГ)
# ==========================================
async def build_chunk_collection():
    """
    Берет кластеризованные статьи из Article, чанкует через Chonkie
    и сохраняет в коллекцию Chunk. Эту функцию можно вызывать через API.
    """
    print("[CHONKIE] Запуск нарезки статей на чанки...")
    with weaviate.connect_to_local() as client:
        # Создаем коллекцию чанков, если ее нет
        if not client.collections.exists("Chunk"):
            client.collections.create(
                name="Chunk",
                properties=[
                    wv_config.Property(name="article_id", data_type=wv_config.DataType.INT),
                    wv_config.Property(name="title", data_type=wv_config.DataType.TEXT),
                    wv_config.Property(name="date", data_type=wv_config.DataType.DATE),
                    wv_config.Property(name="cluster_id", data_type=wv_config.DataType.INT),
                    wv_config.Property(name="text", data_type=wv_config.DataType.TEXT),
                ]
            )

        article_col = client.collections.get("Article")
        vectorstore = WeaviateVectorStore(
            client=client, index_name="Chunk", text_key="text", embedding=embeddings_model
        )

        # Достаем все статьи
        articles = article_col.query.fetch_objects(limit=10000)
        documents = []

        for obj in articles.objects:
            props = obj.properties
            text = props["full_text"]

            # Нарезаем текст через Chonkie
            raw_chunks = chunker.chunk(text)

            for chunk in raw_chunks:
                doc = Document(
                    page_content=chunk.text,
                    metadata={
                        "article_id": props["article_id"],
                        "title": props["title"],
                        "date": props["date"].isoformat(),  # Сохраняем в ISO для сортировки
                        "cluster_id": props.get("cluster_id", -1)
                    }
                )
                documents.append(doc)

        if documents:
            # Синхронный вызов add_documents оборачиваем в поток
            await asyncio.to_thread(vectorstore.add_documents, documents)
            print(f"[CHONKIE] Успешно создано и сохранено {len(documents)} чанков.")


# ==========================================
# 3. LANGGRAPH: СОСТОЯНИЕ И УЗЛЫ
# ==========================================
class RAGState(TypedDict):
    question: str
    top_clusters: List[int]
    sorted_chunks: List[Dict[str, Any]]  # ВСЕ найденные чанки
    graph_context: str  # Граф по ТОП-кластерам
    graph_data: Dict[str, Any]  # Данные для UI
    answer: str


async def retrieve_and_filter(state: RAGState) -> RAGState:
    print("[NODE 1] Ретривер (Поиск чанков и Majority Voting)")
    question = state["question"]

    with weaviate.connect_to_local() as client:
        vectorstore = WeaviateVectorStore(
            client=client, index_name="Chunk", text_key="text", embedding=embeddings_model
        )

        # 1. Гибридный поиск чанков
        retrieved_docs = await asyncio.to_thread(
            vectorstore.similarity_search, question, k=15, alpha=0.5
        )

        print(retrieved_docs)

        # 2. Определяем Топ-2 кластера (Majority Voting)
        cluster_ids = [doc.metadata.get("cluster_id") for doc in retrieved_docs if
                       doc.metadata.get("cluster_id", -1) != -1]

        print(cluster_ids)

        if not cluster_ids:
            top_clusters = []
        else:
            counter = Counter(cluster_ids)
            top_clusters = [c[0] for c in counter.most_common(2)]
            print(f"   Топ кластеры из поиска: {top_clusters}")

        # 3. Сортируем ВСЕ чанки по дате (как вы и просили)

        retrieved_docs.sort(key=lambda d: d.metadata["date"])

        sorted_chunks = []
        for doc in retrieved_docs:
            sorted_chunks.append({
                "article_id": doc.metadata["article_id"],
                "date": doc.metadata["date"],
                "title": doc.metadata["title"],
                "text": doc.page_content,
                "cluster_id": doc.metadata.get("cluster_id")
            })

    return {"top_clusters": top_clusters, "sorted_chunks": sorted_chunks}


async def fetch_graph(state: RAGState) -> RAGState:
    print("[NODE 2] Извлечение глобального графа для кластеров")
    top_clusters = state["top_clusters"]

    if not top_clusters:
        return {"graph_context": "Граф связей не найден.", "graph_data": {"nodes": [], "links": []}}

    target_article_ids = []

    # 1. Идем в Weaviate и достаем ВСЕ article_id, которые входят в эти топ-кластеры
    async with weaviate.use_async_with_local() as client:
        article_col = client.collections.get("Article")
        # Фильтр: cluster_id IN top_clusters
        filters = Filter.by_property("cluster_id").contains_any(top_clusters)

        articles = await article_col.query.fetch_objects(
            filters=filters,
            return_properties=["article_id", 'full_text', 'title', 'date']
        )
        target_article_ids = [obj.properties["article_id"] for obj in articles.objects]
        articles = {a.properties['article_id']: {'title': a.properties['title'], 'full_text': a.properties['full_text'],
                                                 'date': a.properties['date']} for a in
                    articles.objects}

    print(f"   В Топ-2 кластерах найдено {len(target_article_ids)} статей. Строим граф по ним...")

    if not target_article_ids:
        return {"graph_context": "", "graph_data": {"nodes": [], "links": []}}

    # 2. Идем в Neo4j и достаем связи для ВСЕХ этих статей
    query = """
    MATCH (s:Entity)-[r:RELATED_TO]->(t:Entity)
    WHERE ANY(aid IN $article_ids WHERE aid IN r.article_ids)
    RETURN s.name AS source, s.type AS source_type, 
           t.name AS target, t.type AS target_type, 
           r.type AS rel_type, r.description AS desc,
           r.article_ids as article_ids
    """

    nodes_dict = {}
    links = []
    graph_context_lines = []

    print(target_article_ids)

    async with neo4j_driver.session() as session:
        result = await session.run(query, article_ids=target_article_ids)
        records = await result.data()
        print(records)

        for record in records:
            src = record["source"]
            tgt = record["target"]

            if src not in nodes_dict: nodes_dict[src] = {"id": src, "label": src, "type": record["source_type"]}
            if tgt not in nodes_dict: nodes_dict[tgt] = {"id": tgt, "label": tgt, "type": record["target_type"]}
            links.append({"source": src, "target": tgt, "label": record["rel_type"], "desc": record["desc"],
                          'title': articles[record['article_ids'][0]]['title'],
                          'full_text': articles[record['article_ids'][0]]['full_text'],
                          'date': articles[record['article_ids'][0]]['date'].isoformat()})

            graph_context_lines.append(f"{src} --[{record['rel_type']}]--> {tgt} ({record['desc']})")

    return {
        "graph_context": "\n".join(graph_context_lines),
        "graph_data": {"nodes": list(nodes_dict.values()), "links": links}
    }


async def generate_answer(state: RAGState) -> RAGState:
    print("[NODE 3] Генерация финального ответа")

    # Формируем текст из ВСЕХ найденных чанков (отсортированных по времени)
    text_context = ""
    for chunk in state["sorted_chunks"]:
        date_short = chunk['date'].strftime("%Y-%m-%d %H:%M:%S")  # Берем только YYYY-MM-DD
        text_context += f"[{date_short}] {chunk['title']} (Кластер: {chunk['cluster_id']})\n{chunk['text']}\n\n"

    prompt = f"""
    Ты старший аналитик. Ответь на вопрос пользователя.
    У тебя есть микро-контекст (хронология фрагментов текстов) и макро-контекст (карта связей из всего инфоповода).

    ВОПРОС: {state['question']}

    == МИКРО-КОНТЕКСТ: ХРОНОЛОГИЯ (Отсортировано по дате) ==
    {text_context}

    == МАКРО-КОНТЕКСТ: ГЛОБАЛЬНАЯ КАРТА СВЯЗЕЙ ==
    {state['graph_context']}

    Твоя задача: Дай точный, развернутый ответ, ссылаясь на связи и развитие событий во времени.
    """
    print(prompt)

    response = await async_llm_client.chat.completions.create(
        model=settings.vllm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    print(response)

    return {"answer": response.choices[0].message.content}


# ==========================================
# 4. СБОРКА LANGGRAPH И API
# ==========================================
workflow = StateGraph(RAGState)

workflow.add_node("retriever", retrieve_and_filter)
workflow.add_node("graph_fetcher", fetch_graph)
workflow.add_node("generator", generate_answer)

workflow.set_entry_point("retriever")
workflow.add_edge("retriever", "graph_fetcher")
workflow.add_edge("graph_fetcher", "generator")
workflow.add_edge("generator", END)

rag_app = workflow.compile()


class ChatRequest(BaseModel):
    question: str


@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    initial_state = {"question": request.question}
    result = await rag_app.ainvoke(initial_state)
    print(json.dumps({
        "answer": result["answer"],
        "graph": result["graph_data"]
    }, ensure_ascii=False))
    return {
        "answer": result["answer"],
        "graph": result["graph_data"]
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
