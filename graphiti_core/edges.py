"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import json
import logging
import os
from abc import ABC, abstractmethod
from datetime import datetime
from time import time
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field
from typing_extensions import LiteralString

from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.edge_storage import RESERVED, decode_storage
from graphiti_core.embedder import EmbedderClient
from graphiti_core.errors import EdgeNotFoundError, GroupsEdgesNotFoundError
from graphiti_core.helpers import parse_db_date
from graphiti_core.models.edges.edge_db_queries import (
    COMMUNITY_EDGE_RETURN,
    EPISODIC_EDGE_RETURN,
    EPISODIC_EDGE_SAVE,
    get_community_edge_save_query,
    get_entity_edge_current_attributes_by_uuid_query,
    get_entity_edge_return_query,
    get_entity_edge_save_query,
    get_entity_edge_temporal_replace_from_snapshot_query,
    get_entity_edge_temporal_replace_query,
    get_episodic_edge_save_bulk_query,
)
from graphiti_core.nodes import Node

logger = logging.getLogger(__name__)


def compact_edges_enabled() -> bool:
    return os.getenv('FALKORDB_COMPACT_EDGES') == '1'


EDGE_MASK = '_logos_edge_mask'
EDGE_FIELDS = ('source_uuid', 'target_uuid', 'source_node_uuid', 'target_node_uuid', 'episodes')


def restore_edge_properties(data: dict[str, Any], source: str, target: str) -> dict[str, Any]:
    properties = decode_storage(data, 'RELATES_TO', {'uuid': source}, {'uuid': target})
    if EDGE_MASK not in properties:
        return properties
    mask = properties.pop(EDGE_MASK)
    if type(mask) is not int or not 1 <= mask <= 31 or not source or not target:
        raise ValueError('Invalid compact relationship metadata')
    for bit, (key, value) in enumerate(zip(EDGE_FIELDS, (source, target, source, target, []))):
        if mask & (1 << bit):
            if key in properties:
                raise ValueError('Conflicting compact relationship metadata')
            properties[key] = value
    return properties


def compact_edge_properties(
    data: dict[str, Any], source: str, target: str, *, enabled: bool | None = None
) -> dict[str, Any]:
    properties = data.copy()
    if EDGE_MASK in data:
        raise ValueError('Reserved compact relationship metadata')
    if enabled is None:
        enabled = compact_edges_enabled()
    if not enabled or not source or not target:
        return properties
    endpoints = {
        'source_uuid': source, 'source_node_uuid': source,
        'target_uuid': target, 'target_node_uuid': target,
    }
    if any(key in data and data[key] != value for key, value in endpoints.items()):
        return properties
    episodes = data.get('episodes', [])
    if not isinstance(episodes, list) or not all(isinstance(item, str) for item in episodes):
        return properties
    mask = 0
    for bit, key in enumerate(EDGE_FIELDS):
        if key in properties and (key != 'episodes' or not episodes):
            mask |= 1 << bit
            del properties[key]
    if mask:
        properties[EDGE_MASK] = mask
    return properties


class Edge(BaseModel, ABC):
    uuid: str = Field(default_factory=lambda: str(uuid4()))
    group_id: str = Field(description='partition of the graph')
    source_node_uuid: str
    target_node_uuid: str
    created_at: datetime

    @abstractmethod
    async def save(self, driver: GraphDriver): ...

    async def delete(self, driver: GraphDriver):
        if driver.graph_operations_interface:
            return await driver.graph_operations_interface.edge_delete(self, driver)

        if driver.provider == GraphProvider.KUZU:
            await driver.execute_query(
                """
                MATCH (n)-[e:MENTIONS|HAS_MEMBER {uuid: $uuid}]->(m)
                DELETE e
                """,
                uuid=self.uuid,
            )
            await driver.execute_query(
                """
                MATCH (e:RelatesToNode_ {uuid: $uuid})
                DETACH DELETE e
                """,
                uuid=self.uuid,
            )
        else:
            # EasyOps fix: Support deleting any edge type by UUID, not just MENTIONS|RELATES_TO|HAS_MEMBER
            # This supports custom edge types defined in Schema (e.g., HOSTS, MANAGES)
            await driver.execute_query(
                """
                MATCH (n)-[e]->(m)
                WHERE e.uuid = $uuid
                DELETE e
                """,
                uuid=self.uuid,
            )

        logger.debug(f'Deleted Edge: {self.uuid}')

    @classmethod
    async def delete_by_uuids(cls, driver: GraphDriver, uuids: list[str]):
        if driver.graph_operations_interface:
            return await driver.graph_operations_interface.edge_delete_by_uuids(cls, driver, uuids)

        if driver.provider == GraphProvider.KUZU:
            await driver.execute_query(
                """
                MATCH (n)-[e:MENTIONS|HAS_MEMBER]->(m)
                WHERE e.uuid IN $uuids
                DELETE e
                """,
                uuids=uuids,
            )
            await driver.execute_query(
                """
                MATCH (e:RelatesToNode_)
                WHERE e.uuid IN $uuids
                DETACH DELETE e
                """,
                uuids=uuids,
            )
        else:
            await driver.execute_query(
                """
                MATCH (n)-[e:MENTIONS|RELATES_TO|HAS_MEMBER]->(m)
                WHERE e.uuid IN $uuids
                DELETE e
                """,
                uuids=uuids,
            )

        logger.debug(f'Deleted Edges: {uuids}')

    def __hash__(self):
        return hash(self.uuid)

    def __eq__(self, other):
        if isinstance(other, Node):
            return self.uuid == other.uuid
        return False

    @classmethod
    async def get_by_uuid(cls, driver: GraphDriver, uuid: str): ...


class EpisodicEdge(Edge):
    async def save(self, driver: GraphDriver):
        result = await driver.execute_query(
            EPISODIC_EDGE_SAVE,
            episode_uuid=self.source_node_uuid,
            entity_uuid=self.target_node_uuid,
            uuid=self.uuid,
            group_id=self.group_id,
            created_at=self.created_at,
        )

        logger.debug(f'Saved edge to Graph: {self.uuid}')

        return result

    @classmethod
    async def save_bulk(cls, driver: GraphDriver, edges: list['EpisodicEdge']) -> list[str]:
        """一次写入多条 MENTIONS 边。

        Bulk upsert 每页会有数百个变更实体，逐条 save 会产生同样数量的
        独立查询；实测 qwen 客户图上一页 750 条实体的变更 Episode 需要
        约 30 秒。这里合并成一条 UNWIND 查询。
        """
        if not edges:
            return []
        rows = [
            {
                'uuid': edge.uuid,
                'source_node_uuid': edge.source_node_uuid,
                'target_node_uuid': edge.target_node_uuid,
                'group_id': edge.group_id,
                'created_at': edge.created_at,
            }
            for edge in edges
        ]
        records, _, _ = await driver.execute_query(
            get_episodic_edge_save_bulk_query(driver.provider),
            episodic_edges=rows,
        )
        return [record['uuid'] for record in records]

    @classmethod
    async def get_by_uuid(cls, driver: GraphDriver, uuid: str):
        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Episodic)-[e:MENTIONS {uuid: $uuid}]->(m:Entity)
            RETURN
            """
            + EPISODIC_EDGE_RETURN,
            uuid=uuid,
            routing_='r',
        )

        edges = [get_episodic_edge_from_record(record) for record in records]

        if len(edges) == 0:
            raise EdgeNotFoundError(uuid)
        return edges[0]

    @classmethod
    async def get_by_uuids(cls, driver: GraphDriver, uuids: list[str]):
        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Episodic)-[e:MENTIONS]->(m:Entity)
            WHERE e.uuid IN $uuids
            RETURN
            """
            + EPISODIC_EDGE_RETURN,
            uuids=uuids,
            routing_='r',
        )

        edges = [get_episodic_edge_from_record(record) for record in records]

        if len(edges) == 0:
            raise EdgeNotFoundError(uuids[0])
        return edges

    @classmethod
    async def get_by_group_ids(
        cls,
        driver: GraphDriver,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ):
        cursor_query: LiteralString = 'AND e.uuid < $uuid' if uuid_cursor else ''
        limit_query: LiteralString = 'LIMIT $limit' if limit is not None else ''

        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Episodic)-[e:MENTIONS]->(m:Entity)
            WHERE e.group_id IN $group_ids
            """
            + cursor_query
            + """
            RETURN
            """
            + EPISODIC_EDGE_RETURN
            + """
            ORDER BY e.uuid DESC
            """
            + limit_query,
            group_ids=group_ids,
            uuid=uuid_cursor,
            limit=limit,
            routing_='r',
        )

        edges = [get_episodic_edge_from_record(record) for record in records]

        if len(edges) == 0:
            raise GroupsEdgesNotFoundError(group_ids)
        return edges


class EntityEdge(Edge):
    name: str = Field(description='name of the edge, relation name')
    fact: str | None = Field(default=None, exclude=True)
    fact_embedding: list[float] | None = Field(default=None, description='embedding of the fact')
    episodes: list[str] = Field(
        default=[],
        description='list of episode ids that reference these entity edges',
    )
    expired_at: datetime | None = Field(
        default=None, description='datetime of when the node was invalidated'
    )
    valid_at: datetime | None = Field(
        default=None, description='datetime of when the fact became true'
    )
    invalid_at: datetime | None = Field(
        default=None, description='datetime of when the fact stopped being true'
    )
    attributes: dict[str, Any] = Field(
        default={}, description='Additional attributes of the edge. Dependent on edge name'
    )

    async def generate_embedding(self, embedder: EmbedderClient):
        start = time()

        if not self.fact:
            return None
        text = self.fact.replace('\n', ' ')
        self.fact_embedding = await embedder.create(input_data=[text])

        end = time()
        logger.debug(f'embedded {text} in {end - start} ms')

        return self.fact_embedding

    async def load_fact_embedding(self, driver: GraphDriver):
        if driver.graph_operations_interface:
            return await driver.graph_operations_interface.edge_load_embeddings(self, driver)

        query = """
            MATCH (n:Entity)-[e:RELATES_TO {uuid: $uuid}]->(m:Entity)
            RETURN e.fact_embedding AS fact_embedding
        """

        if driver.provider == GraphProvider.NEPTUNE:
            query = """
                MATCH (n:Entity)-[e:RELATES_TO {uuid: $uuid}]->(m:Entity)
                RETURN [x IN split(e.fact_embedding, ",") | toFloat(x)] as fact_embedding
            """

        if driver.provider == GraphProvider.KUZU:
            query = """
                MATCH (n:Entity)-[:RELATES_TO]->(e:RelatesToNode_ {uuid: $uuid})-[:RELATES_TO]->(m:Entity)
                RETURN e.fact_embedding AS fact_embedding
            """

        records, _, _ = await driver.execute_query(
            query,
            uuid=self.uuid,
            routing_='r',
        )

        if len(records) == 0:
            raise EdgeNotFoundError(self.uuid)

        self.fact_embedding = records[0]['fact_embedding']

    def _edge_data(self) -> dict[str, Any]:
        return {
            'source_uuid': self.source_node_uuid,
            'target_uuid': self.target_node_uuid,
            'uuid': self.uuid,
            'name': self.name,
            'group_id': self.group_id,
            'episodes': self.episodes,
            'created_at': self.created_at,
            'expired_at': self.expired_at,
            'valid_at': self.valid_at,
            'invalid_at': self.invalid_at,
        }

    def _revision_edge_data(self) -> dict[str, Any]:
        attributes = self.attributes or {}
        if RESERVED.intersection(attributes):
            raise ValueError('Reserved compact relationship metadata')
        identities = {
            'uuid': self.uuid,
            'group_id': self.group_id,
            'source_uuid': self.source_node_uuid,
            'target_uuid': self.target_node_uuid,
            'source_node_uuid': self.source_node_uuid,
            'target_node_uuid': self.target_node_uuid,
            'name': self.name,
            'created_at': self.created_at,
            'valid_at': self.valid_at,
            'invalid_at': self.invalid_at,
            'expired_at': self.expired_at,
        }
        if any(key in attributes and attributes[key] != value for key, value in identities.items()):
            raise ValueError(f'Edge revision identity conflict for {self.uuid}')
        edge_data = self._edge_data()
        edge_data.update(attributes)
        for key in ('_revision', 'source_node_uuid', 'target_node_uuid'):
            edge_data.pop(key, None)
        for key in (
            'uuid', 'group_id', 'source_uuid', 'target_uuid',
            'name', 'created_at', 'valid_at', 'invalid_at', 'expired_at',
        ):
            edge_data[key] = identities[key]
        return edge_data

    @staticmethod
    def _verify_revision_receipt(result: Any, **expected: str) -> None:
        records = result[0] if isinstance(result, tuple) and result else None
        if (
            not isinstance(records, list)
            or len(records) != 1
            or not isinstance(records[0], dict)
            or any(records[0].get(key) != value for key, value in expected.items())
        ):
            raise ValueError('Edge revision save rejected')

    @staticmethod
    def _verify_single_save_revision_receipt(result: Any, uuid: str) -> None:
        records = result[0] if isinstance(result, tuple) and result else None
        if (
            not isinstance(records, list)
            or len(records) != 1
            or not isinstance(records[0], dict)
            or set(records[0]) != {'uuid', 'revision', 'changed'}
            or records[0]['uuid'] != uuid
            or type(records[0]['changed']) is not bool
            or (records[0]['revision'] is None and records[0]['changed'])
            or (records[0]['revision'] is not None and
                (type(records[0]['revision']) is not int or records[0]['revision'] < 1))
        ):
            raise ValueError('Edge revision save rejected')

    async def save(self, driver: GraphDriver, *, maintain_revision: bool = False):
        if maintain_revision and (
            driver.provider != GraphProvider.FALKORDB
            or driver.graph_operations_interface is not None
        ):
            raise NotImplementedError('Edge revision maintenance requires the FalkorDB save query')
        edge_data = self._revision_edge_data() if maintain_revision else self._edge_data()

        # EasyOps: 向量外置模式（driver.external_vector_mode）下不把 fact_embedding
        # 写入图属性，向量由上层写外置向量库。
        include_vectors = driver.provider != GraphProvider.FALKORDB and not getattr(driver, 'external_vector_mode', False)
        if driver.provider != GraphProvider.FALKORDB:
            edge_data.update(fact=self.fact, fact_embedding=self.fact_embedding)
        if not include_vectors:
            edge_data.pop('fact_embedding', None)

        if driver.provider == GraphProvider.KUZU:
            edge_data['attributes'] = json.dumps(self.attributes)
            result = await driver.execute_query(
                get_entity_edge_save_query(driver.provider),
                **edge_data,
            )
        else:
            if not maintain_revision:
                edge_data.update(self.attributes or {})
            compact = driver.provider == GraphProvider.FALKORDB and compact_edges_enabled()
            endpoints = {}
            if driver.provider == GraphProvider.FALKORDB and RESERVED.intersection(edge_data):
                raise ValueError('Reserved compact relationship metadata')
            if driver.provider == GraphProvider.FALKORDB and maintain_revision:
                endpoints['compact_data'] = compact_edge_properties(
                    edge_data, self.source_node_uuid, self.target_node_uuid, enabled=True
                )
                endpoints['legacy_data'] = edge_data
            if compact:
                endpoints.update(source_uuid=edge_data['source_uuid'], target_uuid=edge_data['target_uuid'])
                edge_data = compact_edge_properties(edge_data, self.source_node_uuid, self.target_node_uuid)
            result = await driver.execute_query(
                get_entity_edge_save_query(
                    driver.provider,
                    maintain_revision=maintain_revision,
                    include_vectors=include_vectors,
                    compact=compact,
                ),
                edge_data=edge_data,
                **endpoints,
            )

        if maintain_revision:
            self._verify_single_save_revision_receipt(result, self.uuid)
            result = ([{'uuid': self.uuid}], ['uuid'] if result[1] is not None else None, *result[2:])

        logger.debug(f'Saved edge to Graph: {self.uuid}')

        return result

    async def replace_temporally(self, driver: GraphDriver, replacement: 'EntityEdge'):
        if (
            driver.provider != GraphProvider.FALKORDB
            or driver.graph_operations_interface is not None
        ):
            raise NotImplementedError('Temporal edge replacement requires FalkorDB')
        self._revision_edge_data()
        edge_data = replacement._revision_edge_data()
        if (
            self.uuid == replacement.uuid
            or self.group_id != replacement.group_id
            or self.name != replacement.name
            or self.source_node_uuid != replacement.source_node_uuid
            or self.target_node_uuid != replacement.target_node_uuid
            or self.invalid_at is None
            or self.expired_at is None
            or replacement.invalid_at is not None
            or replacement.expired_at is not None
        ):
            raise ValueError('Temporal edge replacement identity or timestamps conflict')
        result = await driver.execute_query(
            get_entity_edge_temporal_replace_query(driver.provider).replace(
                'SET new = $edge_data', 'SET new = $stored_properties'
            ),
            stored_properties=compact_edge_properties(
                edge_data, replacement.source_node_uuid, replacement.target_node_uuid
            ),
            old_data={
                'uuid': self.uuid,
                'group_id': self.group_id,
                'name': self.name,
                'source_uuid': self.source_node_uuid,
                'target_uuid': self.target_node_uuid,
                'invalid_at': self.invalid_at,
                'expired_at': self.expired_at,
            },
            edge_data=edge_data,
        )
        self._verify_revision_receipt(result, old_uuid=self.uuid, new_uuid=replacement.uuid)
        return result

    async def replace_temporally_from_snapshot(
        self, driver: GraphDriver, replacement: 'EntityEdge'
    ):
        """与 replace_temporally 语义相同，但不再重新读取旧边。

        调用方必须先用批量查询确认旧边属性与当前有效状态；本方法只做
        带安全门的单条写查询。Bulk 关系更新每页有数百条，逐条 get_by_uuid
        在高并发写入时会偶发查询超时。
        """
        if (
            driver.provider != GraphProvider.FALKORDB
            or driver.graph_operations_interface is not None
        ):
            raise NotImplementedError('Temporal edge replacement requires FalkorDB')
        self._revision_edge_data()
        edge_data = replacement._revision_edge_data()
        if (
            self.uuid == replacement.uuid
            or self.group_id != replacement.group_id
            or self.name != replacement.name
            or self.source_node_uuid != replacement.source_node_uuid
            or self.target_node_uuid != replacement.target_node_uuid
            or self.invalid_at is None
            or self.expired_at is None
            or replacement.invalid_at is not None
            or replacement.expired_at is not None
        ):
            raise ValueError('Temporal edge replacement identity or timestamps conflict')
        result = await driver.execute_query(
            get_entity_edge_temporal_replace_from_snapshot_query(driver.provider).replace(
                'SET new = $edge_data', 'SET new = $stored_properties'
            ),
            stored_properties=compact_edge_properties(
                edge_data, replacement.source_node_uuid, replacement.target_node_uuid
            ),
            old_data={
                'uuid': self.uuid,
                'group_id': self.group_id,
                'name': self.name,
                'source_uuid': self.source_node_uuid,
                'target_uuid': self.target_node_uuid,
                'invalid_at': self.invalid_at,
                'expired_at': self.expired_at,
            },
            edge_data=edge_data,
        )
        self._verify_revision_receipt(
            result, old_uuid=self.uuid, new_uuid=replacement.uuid
        )
        return result

    @classmethod
    async def get_by_uuid(cls, driver: GraphDriver, uuid: str):
        # EasyOps fix: Search for any edge type between Entity nodes, not just RELATES_TO
        # This supports custom edge types defined in Schema (e.g., LIKES, WORKS_AT)
        # 关系必须作为查询起点，且必须写明类型：以 (n:Entity) 开头时
        # FalkorDB 先扫节点；不写类型的 MATCH ()-[e]->() 同样走不了索引。
        # 指定 :RELATES_TO 后才有 uuid 索引可用（实测 0.4ms），
        # 端点标签仍在 WHERE 中校验。
        match_query = """
            MATCH (n:Entity)-[e]->(m:Entity)
            WHERE e.uuid = $uuid
        """
        if driver.provider == GraphProvider.FALKORDB:
            # 必须写明关系类型：FalkorDB 只会为具体类型建 uuid 索引，
            # MATCH ()-[e]->() 在 36 万条边上会全表扫描并超时（实测）。
            # Logos 的业务关系统一存为 RELATES_TO，业务类型在 e.name 上。
            match_query = """
                MATCH ()-[e:RELATES_TO]->()
                WHERE e.uuid = $uuid
            """
        if driver.provider == GraphProvider.KUZU:
            match_query = """
                MATCH (n:Entity)-[:RELATES_TO]->(e:RelatesToNode_ {uuid: $uuid})-[:RELATES_TO]->(m:Entity)
            """

        if driver.provider == GraphProvider.FALKORDB:
            # 使用 startNode/endNode 取端点，避免再次以 (n:Entity) 起步扫节点。
            return_query = """
                e.uuid AS uuid,
                startNode(e).uuid AS source_node_uuid,
                endNode(e).uuid AS target_node_uuid,
                e.group_id AS group_id,
                e.created_at AS created_at,
                e.name AS name,
                e.episodes AS episodes,
                e.expired_at AS expired_at,
                e.valid_at AS valid_at,
                e.invalid_at AS invalid_at,
                properties(e) AS attributes
            """
            # 端点必须都是 Entity，等价于原来 (n:Entity)-[e]->(m:Entity) 的约束
            filter_query = (
                'AND startNode(e):Entity AND endNode(e):Entity '
            )
        else:
            return_query = get_entity_edge_return_query(driver.provider)
            filter_query = ''

        records, _, _ = await driver.execute_query(
            match_query
            + filter_query
            + """
            RETURN
            """
            + return_query
            + (' LIMIT 1' if driver.provider == GraphProvider.FALKORDB else ''),
            uuid=uuid,
            routing_='r',
        )

        edges = [get_entity_edge_from_record(record, driver.provider) for record in records]

        if len(edges) == 0:
            raise EdgeNotFoundError(uuid)
        return edges[0]

    @classmethod
    async def get_current_attributes_by_uuid(
        cls, driver: GraphDriver, uuid: str
    ) -> dict[str, Any] | None:
        """读取当前关系的属性快照，用于属性比对（不加载 fact_embedding）。"""
        records, _, _ = await driver.execute_query(
            get_entity_edge_current_attributes_by_uuid_query(driver.provider),
            uuid=uuid,
            routing_='r',
        )
        if not records:
            return None
        record = records[0]
        attributes = restore_edge_properties(
            dict(record.get('attributes') or {}), record.get('source_id'), record.get('target_id')
        )
        attributes.pop('fact_embedding', None)
        attributes.pop('fact', None)
        return attributes

    @classmethod
    async def get_between_nodes(
        cls, driver: GraphDriver, source_node_uuid: str, target_node_uuid: str
    ):
        match_query = """
            MATCH (n:Entity {uuid: $source_node_uuid})-[e:RELATES_TO]->(m:Entity {uuid: $target_node_uuid})
        """
        if driver.provider == GraphProvider.KUZU:
            match_query = """
                MATCH (n:Entity {uuid: $source_node_uuid})
                      -[:RELATES_TO]->(e:RelatesToNode_)
                      -[:RELATES_TO]->(m:Entity {uuid: $target_node_uuid})
            """

        records, _, _ = await driver.execute_query(
            match_query
            + """
            RETURN
            """
            + get_entity_edge_return_query(driver.provider),
            source_node_uuid=source_node_uuid,
            target_node_uuid=target_node_uuid,
            routing_='r',
        )

        edges = [get_entity_edge_from_record(record, driver.provider) for record in records]

        return edges

    @classmethod
    async def get_by_uuids(cls, driver: GraphDriver, uuids: list[str]):
        if len(uuids) == 0:
            return []

        match_query = """
            MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
        """
        if driver.provider == GraphProvider.KUZU:
            match_query = """
                MATCH (n:Entity)-[:RELATES_TO]->(e:RelatesToNode_)-[:RELATES_TO]->(m:Entity)
            """

        records, _, _ = await driver.execute_query(
            match_query
            + """
            WHERE e.uuid IN $uuids
            RETURN
            """
            + get_entity_edge_return_query(driver.provider),
            uuids=uuids,
            routing_='r',
        )

        edges = [get_entity_edge_from_record(record, driver.provider) for record in records]

        return edges

    @classmethod
    async def get_by_group_ids(
        cls,
        driver: GraphDriver,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
        with_embeddings: bool = False,
    ):
        cursor_query: LiteralString = 'AND e.uuid < $uuid' if uuid_cursor else ''
        limit_query: LiteralString = 'LIMIT $limit' if limit is not None else ''
        with_embeddings_query: LiteralString = (
            """,
                e.fact_embedding AS fact_embedding
                """
            if with_embeddings
            else ''
        )

        match_query = """
            MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
        """
        if driver.provider == GraphProvider.KUZU:
            match_query = """
                MATCH (n:Entity)-[:RELATES_TO]->(e:RelatesToNode_)-[:RELATES_TO]->(m:Entity)
            """

        records, _, _ = await driver.execute_query(
            match_query
            + """
            WHERE e.group_id IN $group_ids
            """
            + cursor_query
            + """
            RETURN
            """
            + get_entity_edge_return_query(driver.provider)
            + with_embeddings_query
            + """
            ORDER BY e.uuid DESC
            """
            + limit_query,
            group_ids=group_ids,
            uuid=uuid_cursor,
            limit=limit,
            routing_='r',
        )

        edges = [get_entity_edge_from_record(record, driver.provider) for record in records]

        if len(edges) == 0:
            raise GroupsEdgesNotFoundError(group_ids)
        return edges

    @classmethod
    async def get_by_node_uuid(cls, driver: GraphDriver, node_uuid: str):
        match_query = """
            MATCH (n:Entity {uuid: $node_uuid})-[e:RELATES_TO]-(m:Entity)
        """
        if driver.provider == GraphProvider.KUZU:
            match_query = """
                MATCH (n:Entity {uuid: $node_uuid})-[:RELATES_TO]->(e:RelatesToNode_)-[:RELATES_TO]->(m:Entity)
            """

        records, _, _ = await driver.execute_query(
            match_query
            + """
            RETURN
            """
            + get_entity_edge_return_query(driver.provider),
            node_uuid=node_uuid,
            routing_='r',
        )

        edges = [get_entity_edge_from_record(record, driver.provider) for record in records]

        return edges


class CommunityEdge(Edge):
    async def save(self, driver: GraphDriver):
        result = await driver.execute_query(
            get_community_edge_save_query(driver.provider),
            community_uuid=self.source_node_uuid,
            entity_uuid=self.target_node_uuid,
            uuid=self.uuid,
            group_id=self.group_id,
            created_at=self.created_at,
        )

        logger.debug(f'Saved edge to Graph: {self.uuid}')

        return result

    @classmethod
    async def get_by_uuid(cls, driver: GraphDriver, uuid: str):
        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Community)-[e:HAS_MEMBER {uuid: $uuid}]->(m)
            RETURN
            """
            + COMMUNITY_EDGE_RETURN,
            uuid=uuid,
            routing_='r',
        )

        edges = [get_community_edge_from_record(record) for record in records]

        return edges[0]

    @classmethod
    async def get_by_uuids(cls, driver: GraphDriver, uuids: list[str]):
        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Community)-[e:HAS_MEMBER]->(m)
            WHERE e.uuid IN $uuids
            RETURN
            """
            + COMMUNITY_EDGE_RETURN,
            uuids=uuids,
            routing_='r',
        )

        edges = [get_community_edge_from_record(record) for record in records]

        return edges

    @classmethod
    async def get_by_group_ids(
        cls,
        driver: GraphDriver,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ):
        cursor_query: LiteralString = 'AND e.uuid < $uuid' if uuid_cursor else ''
        limit_query: LiteralString = 'LIMIT $limit' if limit is not None else ''

        records, _, _ = await driver.execute_query(
            """
            MATCH (n:Community)-[e:HAS_MEMBER]->(m)
            WHERE e.group_id IN $group_ids
            """
            + cursor_query
            + """
            RETURN
            """
            + COMMUNITY_EDGE_RETURN
            + """
            ORDER BY e.uuid DESC
            """
            + limit_query,
            group_ids=group_ids,
            uuid=uuid_cursor,
            limit=limit,
            routing_='r',
        )

        edges = [get_community_edge_from_record(record) for record in records]

        return edges


# Edge helpers
def get_episodic_edge_from_record(record: Any) -> EpisodicEdge:
    return EpisodicEdge(
        uuid=record['uuid'],
        group_id=record['group_id'],
        source_node_uuid=record['source_node_uuid'],
        target_node_uuid=record['target_node_uuid'],
        created_at=parse_db_date(record['created_at']),  # type: ignore
    )


def get_entity_edge_from_record(record: Any, provider: GraphProvider) -> EntityEdge:
    episodes = record.get('episodes') if provider == GraphProvider.FALKORDB else record['episodes']
    if provider == GraphProvider.FALKORDB and episodes is None:
        episodes = []
    if provider == GraphProvider.KUZU:
        attributes = json.loads(record['attributes']) if record['attributes'] else {}
    else:
        attributes = record['attributes']
        if provider == GraphProvider.FALKORDB:
            attributes = restore_edge_properties(
                attributes, record['source_node_uuid'], record['target_node_uuid']
            )
        attributes.pop('uuid', None)
        attributes.pop('source_node_uuid', None)
        attributes.pop('target_node_uuid', None)
        attributes.pop('fact', None)
        attributes.pop('fact_embedding', None)
        attributes.pop('name', None)
        attributes.pop('group_id', None)
        attributes.pop('episodes', None)
        attributes.pop('created_at', None)
        attributes.pop('expired_at', None)
        attributes.pop('valid_at', None)
        attributes.pop('invalid_at', None)

    edge = EntityEdge(
        uuid=record['uuid'],
        source_node_uuid=record['source_node_uuid'],
        target_node_uuid=record['target_node_uuid'],
        fact=None if provider == GraphProvider.FALKORDB else record.get('fact'),
        fact_embedding=None if provider == GraphProvider.FALKORDB else record.get('fact_embedding'),
        name=record['name'],
        group_id=record['group_id'],
        episodes=episodes,
        created_at=parse_db_date(record['created_at']),  # type: ignore
        expired_at=parse_db_date(record['expired_at']),
        valid_at=parse_db_date(record['valid_at']),
        invalid_at=parse_db_date(record['invalid_at']),
        attributes=attributes,
    )

    return edge


def get_community_edge_from_record(record: Any):
    return CommunityEdge(
        uuid=record['uuid'],
        group_id=record['group_id'],
        source_node_uuid=record['source_node_uuid'],
        target_node_uuid=record['target_node_uuid'],
        created_at=parse_db_date(record['created_at']),  # type: ignore
    )


async def create_entity_edge_embeddings(embedder: EmbedderClient, edges: list[EntityEdge]):
    # filter out falsey values from edges
    filtered_edges = [edge for edge in edges if edge.fact]

    if len(filtered_edges) == 0:
        return
    fact_embeddings = await embedder.create_batch([edge.fact for edge in filtered_edges])
    for edge, fact_embedding in zip(filtered_edges, fact_embeddings, strict=True):
        edge.fact_embedding = fact_embedding
