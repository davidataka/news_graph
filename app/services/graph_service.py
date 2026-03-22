from typing import List, Dict, Any

from clients.neo4j_client import Neo4jClient
from schemas import KnowledgeGraph


class GraphService:
    def __init__(self, neo4j_client: Neo4jClient):
        self.neo4j_client = neo4j_client

    async def store_graph(self, article_id: int, article_title: str, graph: KnowledgeGraph) -> None:
        entities = {e.id: {"name": e.name, "type": e.type} for e in graph.entities}

        async with self.neo4j_client.session() as session:
            for relation in graph.relations:
                source_data = entities.get(relation.source)
                target_data = entities.get(relation.target)

                if not source_data or not target_data:
                    continue

                query = """
                MERGE (a:Article {id: $article_id})
                ON CREATE SET a.title = $article_title

                MERGE (s:Entity {name: $source_name, type: $source_type})
                MERGE (t:Entity {name: $target_name, type: $target_type})

                MERGE (a)-[:MENTIONS]->(s)
                MERGE (a)-[:MENTIONS]->(t)

                MERGE (s)-[r:RELATED_TO {type: $relation_type}]->(t)
                ON CREATE SET 
                    r.description = $description,
                    r.article_ids = [$article_id]
                ON MATCH SET 
                    r.article_ids = CASE 
                        WHEN $article_id IN r.article_ids THEN r.article_ids 
                        ELSE r.article_ids + $article_id 
                    END
                """

                await session.run(
                    query,
                    article_id=article_id,
                    article_title=article_title,
                    source_name=source_data["name"],
                    source_type=source_data["type"],
                    target_name=target_data["name"],
                    target_type=target_data["type"],
                    relation_type=relation.relation_type,
                    description=relation.description
                )

    async def get_graph_for_articles(self, article_ids: List[int], articles) -> Dict[str, Any]:
        query = """
        MATCH (s:Entity)-[r:RELATED_TO]->(t:Entity)
        WHERE ANY(aid IN $article_ids WHERE aid IN r.article_ids)
        RETURN s.name AS source, s.type AS source_type,
               t.name AS target, t.type AS target_type,
               r.type AS relation_type, r.desc AS description,
               r.article_ids AS article_ids
        """

        nodes: Dict[str, dict] = {}
        links = []
        context_lines = []

        async with self.neo4j_client.session() as session:
            result = await session.run(query, article_ids=article_ids)
            records = await result.data()

            for record in records:
                src = record["source"]
                tgt = record["target"]

                if src not in nodes:
                    nodes[src] = {"id": src, "label": src, "type": record["source_type"]}
                if tgt not in nodes:
                    nodes[tgt] = {"id": tgt, "label": tgt, "type": record["target_type"]}

                links.append({
                    "source": src,
                    "target": tgt,
                    "label": record["relation_type"],
                    "desc": record["description"],
                    'title': articles[record['article_ids'][0]]['title'],
                    'full_text': articles[record['article_ids'][0]]['full_text'],
                    'date': articles[record['article_ids'][0]]['date'].isoformat(),
                })

                context_lines.append(
                    f"{src} --[{record['relation_type']}]--> {tgt}: {record['description']}"
                )

        return {
            "nodes": list(nodes.values()),
            "links": links,
            "context": "\n".join(context_lines)
        }