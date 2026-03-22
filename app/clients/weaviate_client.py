import weaviate
from weaviate.classes.config import Property, DataType
from contextlib import asynccontextmanager, contextmanager
from typing import AsyncGenerator


class WeaviateClient:
    def __init__(self, host: str = "localhost", port: int = 8080):
        self.host = host
        self.port = port
        self._client: weaviate.WeaviateAsyncClient | None = None

    async def connect(self):
        self._client = weaviate.use_async_with_local()
        await self._client.connect()
        return self

    def connect_local(self):
        self._client = weaviate.connect_to_local()
        self._client.connect()
        return self

    async def close(self):
        if self._client:
            await self._client.close()

    def close_local(self):
        if self._client:
            self._client.close()

    @property
    def client(self) -> weaviate.WeaviateAsyncClient:
        if not self._client:
            raise RuntimeError("Client not connected")
        return self._client

    async def init_collections(self):
        if not await self.client.collections.exists("Article"):
            await self.client.collections.create(
                name="Article",
                properties=[
                    Property(name="article_id", data_type=DataType.INT),
                    Property(name="title", data_type=DataType.TEXT),
                    Property(name="date", data_type=DataType.DATE),
                    Property(name="source", data_type=DataType.TEXT),
                    Property(name="full_text", data_type=DataType.TEXT),
                    Property(name="cluster_id", data_type=DataType.INT),
                ]
            )

        if not await self.client.collections.exists("Chunk"):
            await self.client.collections.create(
                name="Chunk",
                properties=[
                    Property(name="article_id", data_type=DataType.INT),
                    Property(name="title", data_type=DataType.TEXT),
                    Property(name="date", data_type=DataType.DATE),
                    Property(name="cluster_id", data_type=DataType.INT),
                    Property(name="text", data_type=DataType.TEXT),
                ]
            )


@asynccontextmanager
async def get_weaviate_client(host: str = "localhost", port: int = 8080) -> AsyncGenerator[WeaviateClient, None]:
    client = WeaviateClient(host, port)
    try:
        await client.connect()
        await client.init_collections()
        yield client
    finally:
        await client.close()


@contextmanager
def get_weaviate_sync_client(host: str = "localhost", port: int = 8080):
    client = WeaviateClient(host, port)
    try:
        client.connect_local()
        yield client
    finally:
        client.close_local()
