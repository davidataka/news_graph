import asyncio
from typing import List, Dict, Any, TypedDict
from collections import Counter
from datetime import datetime

from fastapi import FastAPI
from pydantic import BaseModel
from langgraph.graph import StateGraph, END

from config import settings
from clients.weaviate_client import get_weaviate_client, get_weaviate_sync_client
from clients.neo4j_client import get_neo4j_client
from clients.llm_client import LLMClient
from services.graph_service import GraphService
from services.article_service import ArticleService
from services.chunking_service import ChunkingService

app = FastAPI(title="GraphRAG API")


class RAGState(TypedDict):
    question: str
    top_clusters: List[int]
    sorted_chunks: List[Dict[str, Any]]
    graph_context: str
    graph_data: Dict[str, Any]
    answer: str


class ChatRequest(BaseModel):
    question: str


class RAGPipeline:
    def __init__(self):
        self.llm_client = LLMClient(
            base_url=settings.vllm_base_url,
            api_key=settings.vllm_api_key,
            model=settings.vllm_model,
            embedding_url=settings.vllm_base_url_embeddings
        )

    async def retrieve(self, state: RAGState) -> RAGState:
        with get_weaviate_sync_client() as weaviate_client:
            chunk_service = ChunkingService(
                weaviate_client,
                settings.vllm_base_url_embeddings
            )
            vectorstore = chunk_service.get_vectorstore()

            docs = await asyncio.to_thread(
                vectorstore.similarity_search,
                state["question"],
                k=15,
                alpha=0.5
            )

            cluster_ids = [
                doc.metadata.get("cluster_id")
                for doc in docs
                if doc.metadata.get("cluster_id", -1) != -1
            ]

            print(docs)

            print(cluster_ids)

            top_clusters = [
                c[0] for c in Counter(cluster_ids).most_common(2)
            ] if cluster_ids else []
            print(top_clusters)
            docs.sort(key=lambda d: d.metadata["date"])

            chunks = [
                {
                    "article_id": doc.metadata["article_id"],
                    "date": doc.metadata["date"],
                    "title": doc.metadata["title"],
                    "text": doc.page_content,
                    "cluster_id": doc.metadata.get("cluster_id", -1)
                }
                for doc in docs
            ]

            return {
                **state,
                "top_clusters": top_clusters,
                "sorted_chunks": chunks
            }

    async def fetch_graph(self, state: RAGState) -> RAGState:
        if not state["top_clusters"]:
            return {
                **state,
                "graph_context": "No relevant graph context found.",
                "graph_data": {"nodes": [], "links": []}
            }

        async with get_weaviate_client() as weaviate_client:
            async with get_neo4j_client(
                    settings.neo4j_base_url,
                    settings.neo4j_user,
                    settings.neo4j_pass
            ) as neo4j_client:
                article_service = ArticleService(weaviate_client)
                articles = await article_service.get_by_cluster_ids(state["top_clusters"])


                if not articles:
                    return {
                        **state,
                        "graph_context": "",
                        "graph_data": {"nodes": [], "links": []}
                    }

                article_ids = [a["article_id"] for a in articles]
                articles = {a['article_id']:a for a in articles}
                graph_service = GraphService(neo4j_client)
                graph_result = await graph_service.get_graph_for_articles(article_ids, articles)

                return {
                    **state,
                    "graph_context": graph_result["context"],
                    "graph_data": {
                        "nodes": graph_result["nodes"],
                        "links": graph_result["links"]
                    }
                }

    async def generate(self, state: RAGState) -> RAGState:
        text_context = "\n\n".join([
            f"[{chunk['date'].strftime('%Y-%m-%d %H:%M')}] {chunk['title']}\nТекст: {chunk['text']}"
            for chunk in state["sorted_chunks"]
        ])


        prompt = f"""Ты — умный и внимательный ИИ-ассистент. Твоя задача — дать пользователю понятный, развернутый и естественный ответ на его вопрос обычным текстом. 
Для ответа используй ТОЛЬКО предоставленный ниже контекст: хронологические фрагменты новостей и данные из графа знаний (связи между сущностями).

Вопрос пользователя: {state['question']}

--- ХРОНОЛОГИЧЕСКИЕ ДАННЫЕ (отсортированы по дате) ---
{text_context}

--- ГРАФ ЗНАНИЙ (Ключевые связи между сущностями) ---
{state['graph_context']}

Инструкции для формирования ответа:
1. Напиши ответ обычным, связным текстом (как если бы ты объяснял это человеку).
2. Органично объедини информацию из текстов новостей и графа знаний.
3. Упоминай важные даты и имена/названия компаний, чтобы ответ был точным, но не делай из ответа сухую таблицу.
4. Покажи развитие событий во времени (причинно-следственные связи), если они есть.
5. Если в данных есть противоречия или информации недостаточно для точного ответа, честно и мягко укажи на это.
6. Не используй фразы вроде "Согласно предоставленному графу знаний..." — просто используй эти знания как факты в своем рассказе.
"""

        print(prompt)

        response = await self.llm_client.client.chat.completions.create(
            model=settings.vllm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,  # Низкая температура для точности фактов
        )
        print(response)
        return {**state, "answer": response.choices[0].message.content}

    def build_workflow(self):
        workflow = StateGraph(RAGState)

        workflow.add_node("retrieve", self.retrieve)
        workflow.add_node("fetch_graph", self.fetch_graph)
        workflow.add_node("generate", self.generate)

        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "fetch_graph")
        workflow.add_edge("fetch_graph", "generate")
        workflow.add_edge("generate", END)

        return workflow.compile()


pipeline = RAGPipeline()
rag_workflow = pipeline.build_workflow()


@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    result = await rag_workflow.ainvoke({"question": request.question})
    print(result)
    return {
        "answer": result["answer"],
        "graph": result["graph_data"]
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)