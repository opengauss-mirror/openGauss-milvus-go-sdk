# 快速创建集合与附加索引

本 SDK 支持通过 `SimpleCreateCollectionOptions` 一键创建集合、默认索引并自动加载，也支持在自定义 Schema 创建集合时附带初始索引定义。

## 快速创建默认配置

调用 `SimpleCreateCollectionOptions(name, dim)` 时，默认生成如下集合结构：

| 配置项 | 默认行为 |
| --- | --- |
| 主键 | `id`，`INT64` 类型，开启 `AutoID=true`（写入时省略主键，从返回结果获取生成的 ID） |
| 向量字段 | `vector`，`FloatVector` 类型，维度由 `dim` 参数指定 |
| 动态字段 | 开启，支持在行式写入时携带 Schema 外自定义字段 |
| 默认索引 | 未显式指定索引时，默认为 `AUTOINDEX` + `COSINE`（对应物理 HNSW，`M=16`、`efConstruction=128`） |
| 加载状态 | 向量字段索引创建完成后自动加载集合，无需再手动调用 `LoadCollection` |

> 物理 HNSW 索引支持的维度上限为 `2000` 维，更多索引与参数范围见 [ANN 索引指南](14_ANN_Indexes.md)。

## 基本快速创建示例

连接与资源清理沿用[快速开始](01_QuickStart.md)，将创建与写入替换为：

```go
if err := client.CreateCollection(ctx, milvusclient.SimpleCreateCollectionOptions("fast_items", 3)); err != nil {
	return err
}
inserted, err := client.Insert(ctx, milvusclient.NewRowBasedInsertOption("fast_items",
	map[string]any{"vector": []float32{1, 0, 0}, "label": "first"}))
if err != nil {
	return err
}
_ = inserted.IDs // 在此读取生成的主键
```

使用 inserted.IDs 作为 Get 的 WithIDs 参数；搜索仍使用 vector 字段和三维 entity.FloatVector。以下展示需要显式更改的字段及索引选项。

## 自定义字段名、指标与显式索引

> **重要提示**：在官方 Go SDK v3.0.0 中，`SimpleCreateCollectionOptions(...).WithMetricType(...)` 不会生效（未显式传入索引时默认固定使用 `AUTOINDEX` + `COSINE`）。**如需使用 `L2`、`IP` 或自定义索引类型，请务必通过 `WithIndexOptions` 显式指定索引定义**。

以下示例自定义主键类型/字段名、向量字段名，并显式指定 `HNSW` + `L2` 索引：

```go
option := milvusclient.SimpleCreateCollectionOptions("named_fast", 3).
	WithPKFieldName("key").
	WithVectorFieldName("embedding").
	WithVarcharPK(true, 32).
	WithAutoID(false).
	WithDynamicSchema(false).
	WithIndexOptions(milvusclient.NewCreateIndexOption("named_fast", "embedding",
		index.NewHNSWIndex(entity.L2, 8, 32)).WithIndexName("embedding_l2"))

if err := client.CreateCollection(ctx, option); err != nil {
	return err
}

inserted, err := client.Insert(ctx, milvusclient.NewRowBasedInsertOption("named_fast",
	map[string]any{"key": "a", "embedding": []float32{1, 0, 0}}))
if err != nil {
	return err
}

rows, err := client.Get(ctx, milvusclient.NewQueryOption("named_fast").
	WithIDs(inserted.IDs).
	WithOutputFields("embedding"))
if err != nil {
	return err
}
_ = rows

hits, err := client.Search(ctx, milvusclient.NewSearchOption("named_fast", 1,
	[]entity.Vector{entity.FloatVector{1, 0, 0}}).
	WithANNSField("embedding").
	WithAnnParam(index.NewHNSWAnnParam(64)))
if err != nil {
	return err
}
_ = hits
```

> 如需精确扫描而非近似索引，可在 `WithIndexOptions` 中传入 `index.NewFlatIndex(entity.L2)`。

## 自定义 Schema 附加索引

使用 `NewCreateCollectionOption(name, schema).WithIndexOptions(...)` 可在自定义 Schema 创建集合时附带初始索引。**注意**：自定义 Schema 路径不会自动加载集合，创建完成后须显式调用 `LoadCollection`：

```go
schema := entity.NewSchema().WithName("schema_items").
	WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
	WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(3))

err := client.CreateCollection(ctx,
	milvusclient.NewCreateCollectionOption("schema_items", schema).WithIndexOptions(
		milvusclient.NewCreateIndexOption("schema_items", "vector",
			index.NewFlatIndex(entity.L2)).WithIndexName("vector_l2")))
if err != nil {
	return err
}

load, err := client.LoadCollection(ctx, milvusclient.NewLoadCollectionOption("schema_items"))
if err != nil {
	return err
}
if err = load.Await(ctx); err != nil {
	return err
}
```

## 参数校验与分步执行规则

- 附加索引的集合名称必须与本次新建的集合名一致，不能包含重复字段名或重复索引名。
- 快速创建模式下，若显式传入非 `nil` 的空切片（如 `WithIndexOptions(make([]milvusclient.CreateIndexOption, 0)...)`），会在预检阶段因缺少向量索引返回 `ErrInvalidArgument`（此时不会建表）。
- **分步执行与故障恢复**：预检通过后，系统依次执行“创建集合与目录 → 逐个创建附加索引 →（仅快速创建）自动加载集合”。若在后续建索引或加载阶段出错，已成功创建的基础集合和前置索引会保留，调用方可通过 `DescribeCollection`、`ListIndexes`、`GetLoadState` 查看当前状态后继续补建索引或加载。
