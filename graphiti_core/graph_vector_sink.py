"""
Graph 向量外置 sink 协议（EasyOps 定制）。

向量外置模式（FalkorDB 不写图向量属性，向量存 Qdrant 等外置库）下，
elevo_memory 通过本协议接收批量写入后的实体/边对象并负责向量同步。
sink 为 None 时保持历史行为（向量写入图属性）。
"""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class GraphVectorSink(Protocol):
    """episode/triplet 批量写库成功后的向量外置接收器。"""

    async def upsert_entity_vectors(self, nodes: list[Any]) -> None:
        """把实体（含 name_embedding/summary_embedding）写入外置向量库。"""
        ...

    async def upsert_edge_vectors(self, edges: list[Any]) -> None:
        """把边（含 fact_embedding）写入外置向量库。"""
        ...
