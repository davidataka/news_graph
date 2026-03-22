from typing import List, Dict
import numpy as np
import umap
import hdbscan

from clients.weaviate_client import WeaviateClient
from schemas import Article


class ArticleService:
    def __init__(self, weaviate_client: WeaviateClient):
        self.client = weaviate_client.client

    async def store_article(self, article: Article, vector: List[float]) -> str:
        collection = self.client.collections.get("Article")
        result = await collection.data.insert(
            properties={
                "article_id": article.id,
                "title": article.title,
                "date": article.date,
                "source": article.source,
                "full_text": article.text,
                "cluster_id": -1
            },
            vector=vector
        )
        return str(result)

    async def get_all_with_vectors(self, limit: int = 10000) -> List[Dict]:
        collection = self.client.collections.get("Article")
        result = await collection.query.fetch_objects(include_vector=True, limit=limit)

        return [
            {
                "uuid": obj.uuid,
                "vector": obj.vector["default"],
                "properties": obj.properties
            }
            for obj in result.objects
        ]

    async def update_cluster_ids(self, cluster_mapping: Dict[str, int]) -> None:
        collection = self.client.collections.get("Article")
        for uuid, cluster_id in cluster_mapping.items():
            await collection.data.update(
                uuid=uuid,
                properties={"cluster_id": int(cluster_id)}
            )

    async def get_by_cluster_ids(self, cluster_ids: List[int]) -> List[Dict]:
        from weaviate.classes.query import Filter

        collection = self.client.collections.get("Article")
        filters = Filter.by_property("cluster_id").contains_any(cluster_ids)

        result = await collection.query.fetch_objects(
            filters=filters,
            return_properties=["article_id", "title", "full_text", "date"]
        )

        return [
            {
                "article_id": obj.properties["article_id"],
                "title": obj.properties["title"],
                "full_text": obj.properties["full_text"],
                "date": obj.properties["date"]
            }
            for obj in result.objects
        ]

    async def perform_clustering(self) -> int:
        articles = await self.get_all_with_vectors()

        if len(articles) < 3:
            return 0

        uuids = [a["uuid"] for a in articles]
        vectors = np.array([a["vector"] for a in articles])

        reducer = umap.UMAP(n_components=32, metric="cosine", random_state=42)
        reduced = reducer.fit_transform(vectors)

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=2,
            metric="euclidean",
            cluster_selection_method="eom"
        )
        labels = clusterer.fit_predict(reduced)

        mapping = {uuid: int(label) for uuid, label in zip(uuids, labels)}
        await self.update_cluster_ids(mapping)

        return len(set(labels)) - (1 if -1 in labels else 0)
