import asyncio
from typing import List

from chonkie import TokenChunker
from langchain_core.documents import Document
from langchain_weaviate import WeaviateVectorStore
from langchain_core.embeddings import Embeddings

from clients.weaviate_client import WeaviateClient


class VLLMEmbeddings(Embeddings):
    def __init__(self, embedding_url: str):
        self.embedding_url = embedding_url

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        import requests
        resp = requests.post(self.embedding_url, json={"input": texts})
        return [item["embedding"] for item in resp.json()["data"]]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


class ChunkingService:
    def __init__(self, weaviate_client, embedding_url: str, chunk_size: int = 512):
        self.client = weaviate_client.client
        self.chunker = TokenChunker(chunk_size=chunk_size, chunk_overlap=64)
        self.embeddings = VLLMEmbeddings(embedding_url)

    def get_vectorstore(self) -> WeaviateVectorStore:
        return WeaviateVectorStore(
            client=self.client,
            index_name="Chunk",
            text_key="text",
            embedding=self.embeddings
        )

    async def process_articles(self) -> int:
        collection = self.client.collections.get("Article")
        articles = collection.query.fetch_objects(limit=10000)

        documents = []
        c = 0

        vectorstore = self.get_vectorstore()
        for obj in articles.objects:
            c += 1
            props = obj.properties
            chunks = self.chunker.chunk(props["full_text"])

            for chunk in chunks:
                doc = Document(
                    page_content=chunk.text,
                    metadata={
                        "article_id": props["article_id"],
                        "title": props["title"],
                        "date": props["date"].isoformat(),
                        "cluster_id": props.get("cluster_id", -1)
                    }
                )
                documents.append(doc)
            if c % 20 == 0:
                await asyncio.to_thread(vectorstore.add_documents, documents)
                documents = []

        if documents:
            await asyncio.to_thread(vectorstore.add_documents, documents)

        return len(documents)
