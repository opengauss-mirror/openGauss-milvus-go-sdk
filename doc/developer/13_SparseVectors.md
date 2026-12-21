# 稀疏向量与内积检索

连接、任务错误检查与 Await、加载及清理统一见[快速开始](01_QuickStart.md)；下文仅展示本类型的增量调用。

本 SDK 使用官方 `entity.SparseEmbedding`、`entity.NewSliceSparseEmbedding` 与 `column.ColumnSparseFloatVector` 处理稀疏向量（字段类型 `entity.FieldTypeSparseVector`）。

## 参数与容量规则

- **容量（`dim`）**：支持显式设置 `WithDim(n)`（范围 `1～1000000000`）；若创建 Schema 时省略 `dim`，本 SDK 会默认补入并持久化 `1000000000`（之后通过 `DescribeCollection` 可在字段 `TypeParams["dim"]` 中查看）。
- **坐标与权重**：
  - 坐标从 `0` 开始，须满足 `0 <= coordinate < dim`；写入和查询时每个向量最多 `32768` 个坐标（含显式零），其中非零项最多 `16000` 个。
  - 权重支持正/负有限 `float32` 值；SDK 在写入前会验证坐标、重复项与有限值，并自动剪除零权重项。
  - 支持可空（nullable）及有效空稀疏向量（0 个非零项），不支持向量默认值。

## 建集合、写入与空值示例

以下片段使用本 SDK `milvusclient` 及官方 `entity`、`column`、`index`；以下完整展示索引等待和加载步骤：

```go
schema := entity.NewSchema().WithName("sparse_items").
	WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
	WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64)).
	WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeSparseVector).WithNullable(true))
if err := client.CreateCollection(ctx, milvusclient.NewCreateCollectionOption("sparse_items", schema)); err != nil {
	return err
}

indexTask, err := client.CreateIndex(ctx, milvusclient.NewCreateIndexOption(
	"sparse_items", "vector", index.NewSparseInvertedIndex(entity.IP, 0)))
if err != nil {
	return err
}
if err := indexTask.Await(ctx); err != nil {
	return err
}
loadTask, err := client.LoadCollection(ctx, milvusclient.NewLoadCollectionOption("sparse_items"))
if err != nil {
	return err
}
if err := loadTask.Await(ctx); err != nil {
	return err
}

// 构造正常向量与有效空向量（注意：NewSliceSparseEmbedding 会就地排序传入切片）
populated, err := entity.NewSliceSparseEmbedding([]uint32{0, 2}, []float32{1, 0.5})
if err != nil {
	return err
}
empty, err := entity.NewSliceSparseEmbedding(nil, nil)
if err != nil {
	return err
}

// 行式写入正常稀疏向量
if _, err = client.Insert(ctx, milvusclient.NewRowBasedInsertOption("sparse_items",
	map[string]any{"id": int64(1), "label": "value", "vector": populated})); err != nil {
	return err
}

// 列式写入：id=2 为有效空向量（true），id=3 为 SQL NULL（false）
vectors, err := column.NewNullableColumnSparseFloatVector("vector",
	[]entity.SparseEmbedding{empty}, []bool{true, false})
if err != nil {
	return err
}
if _, err = client.Insert(ctx, milvusclient.NewColumnBasedInsertOption("sparse_items",
	column.NewColumnInt64("id", []int64{2, 3}),
	column.NewColumnVarChar("label", []string{"empty", "null"}), vectors)); err != nil {
	return err
}
```

> **读取与空值判断**：`Query` / `Get` 返回官方稀疏列，先调用 `IsNull(i)` 区分 `NULL`，再通过 `Get(i)` 读取 `entity.SparseEmbedding`（有效空稀疏向量的 `Len()` 为 `0`）。

## Upsert 与内积检索

### 完整与部分 Upsert

```go
// 部分更新：仅改 label，保留原 vector
if _, err = client.Upsert(ctx, milvusclient.NewRowBasedInsertOption("sparse_items",
	map[string]any{"id": int64(1), "label": "renamed"}).WithPartialUpdate(true)); err != nil {
	return err
}
// 完整替换
if _, err = client.Upsert(ctx, milvusclient.NewRowBasedInsertOption("sparse_items",
	map[string]any{"id": int64(1), "label": "replaced", "vector": populated})); err != nil {
	return err
}
```

### 索引与 Search

```go
ann := index.NewSparseAnnParam()
ann.WithDropRatio(0)
hits, err := client.Search(ctx, milvusclient.NewSearchOption("sparse_items", 3,
	[]entity.Vector{populated}).
	WithANNSField("vector").
	WithAnnParam(ann).
	WithOutputFields("label", "vector"))
if err != nil {
	return err
}
_ = hits
```

- **索引支持**：`index.NewSparseInvertedIndex(entity.IP, 0)`、`index.NewSparseWANDIndex(entity.IP, 0)` 及 `index.NewAutoIndex(entity.IP)` 均按精确内积（IP）检索执行，得分从高到低排序（零分与负分均有效，SQL `NULL` 向量不参与搜索）。
- **参数限制**：目前仅支持不丢弃坐标的配置（`drop_ratio_build=0`、`drop_ratio_search=0` 或省略），传入非零丢弃比例及 `search_algo`、`refine_factor`、`dim_max_score_ratio` 等参数会返回 `ErrUnsupported`；负数或越界数值返回 `ErrInvalidArgument`。

## 复用含 NULL 的 Sparse 查询结果列

含 `NULL` 的稀疏向量查询结果列保持官方的 expanded 布局。**若要将该结果列直接传回列式 `Insert`/`Upsert` 复用，调用前必须先显式执行 `CompactNullableValues()`**（未执行直接构造写入请求会返回含 `nullable Sparse inputs must call CompactNullableValues before reuse` 提示的 `ErrInvalidArgument`）：

```go
rows, err := client.Query(ctx, milvusclient.NewQueryOption("sparse_items").
	WithFilter("id in [1, 2, 3]").
	WithOutputFields("id", "label", "vector"))
if err != nil {
	return err
}

reusedVectors := rows.GetColumn("vector")
reusedVectors.CompactNullableValues() // 复用前必须压缩为紧凑布局

_, err = client.Upsert(ctx, milvusclient.NewColumnBasedInsertOption("sparse_items",
	rows.GetColumn("id"), rows.GetColumn("label"), reusedVectors))
if err != nil {
	return err
}
```

## 扩大已有稀疏字段容量（`UpgradeSparseField`）

当早期创建的普通稀疏向量字段需要扩大最大坐标容量时，可在维护窗口先停写并备份数据库，再通过 `UpgradeSparseField` 预演并执行升级（生成型 BM25 字段不可扩容，目标容量不能小于原容量）：

```go
options := milvusclient.SparseFieldUpgradeOptions{
	CollectionName: "sparse_items",
	FieldName:      "vector",
	Dimension:      1024,
}
// 1. 默认仅预演，返回原容量、目标容量、行数与索引名
plan, err := client.UpgradeSparseField(ctx, options)
if err != nil {
	return err
}
_ = plan

// 2. 确认后设置 Apply: true 与新清单文件路径执行扩容（不覆盖已有文件，事务提交前直接 O_EXCL + fsync 落盘；若提交结果未知会保留清单并在错误中提示路径）
// options.Apply = true
// options.ManifestPath = "/path/to/sparse_upgrade_manifest.json"
// plan, err = client.UpgradeSparseField(ctx, options)
// if err != nil {
// 	return err
// }
// _ = plan
```
