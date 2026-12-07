# FalkorDB Bulk Temporal Edge 优化

## 问题背景

连接器分页导入会反复调用 `add_entities_bulk`。旧路径在两个地方退化为大量单条查询：

1. 更新实体产生的变更 Episode 使用逐条 `EpisodicEdge.save()`；
2. 更新已存在关系时，`EntityEdge.replace_temporally()` 会重新按 UUID 读取整条旧边，再执行时态替换。

在几十万节点的租户里，单条 `get_by_uuid` 若不锚定关系类型会扫描旧图数据；批量页面在高并发下还可能触发图库查询超时。实测一页实体写入的图谱本体已经很快后，变更 Episode 和关系时态替换仍会占据大部分平台耗时。

## 修改内容

- `EntityEdge.get_by_uuid()` 的 FalkorDB 查询固定带 `:RELATES_TO`，让 UUID 条件命中关系索引。
- 新增 `get_entity_edge_current_attributes_by_uuid_query()`，只读取当前有效关系的业务属性和修订号。
- 新增 `EntityEdge.replace_temporally_from_snapshot()`：调用方已批量读取旧边属性时，跳过逐条读整边，用带安全门的单条写查询完成废弃旧边 + 创建新边。
- 新增 `EpisodicEdge.save_bulk()` 和 `get_episodic_edge_save_bulk_query()`，把一页 MENTIONS 边合并成一条 UNWIND 写入。
- 时间替换安全门保持不变：旧边必须唯一、同租户、同关系类型、同端点、当前有效且修订号合法；新边 UUID 必须不存在。

## 配置方法

这些方法由主项目 `EntityService._add_entities_bulk_internal()` 按批量快照自动选择；不需要额外开关。存量 FalkorDB 租户必须已有：

```cypher
CREATE INDEX FOR ()-[e:RELATES_TO]-() ON (e.uuid)
```

如果图库版本不支持关系索引，先升级 FalkorDB；否则旧路径会退化为扫描查询。

## 升级注意事项

升级 Graphiti 时需保留：

- `EntityEdge.get_by_uuid()` 的 `:RELATES_TO` 锚定；
- `get_entity_edge_current_attributes_by_uuid_query()`；
- `replace_temporally_from_snapshot()` 及其安全门；
- `EpisodicEdge.save_bulk()` 和对应 UNWIND 查询；
- 主项目对 `precomputed_edge_attributes` 的传递逻辑。
