from neo4j import AsyncGraphDatabase
from contextlib import asynccontextmanager
from typing import AsyncGenerator


class Neo4jClient:
    def __init__(self, uri: str, user: str, password: str):
        self.driver = AsyncGraphDatabase.driver(uri, auth=(user, password))

    async def close(self):
        await self.driver.close()

    @asynccontextmanager
    async def session(self):
        async with self.driver.session() as session:
            yield session


@asynccontextmanager
async def get_neo4j_client(uri: str, user: str, password: str) -> AsyncGenerator[Neo4jClient, None]:
    client = Neo4jClient(uri, user, password)
    try:
        yield client
    finally:
        await client.close()