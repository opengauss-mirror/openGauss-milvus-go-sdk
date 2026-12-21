# ANN 索引与搜索参数

连接、任务错误检查与 Await、加载及清理统一见[快速开始](01_QuickStart.md)；下文仅展示本类型的增量调用。

本 SDK 复用官方 Go SDK v3.0.0 的 `index` 包创建与查询索引。`HNSW`、`IVF_FLAT`、`BIN_IVF_FLAT` 及相应 `AUTOINDEX` 在 openGauss 中创建物理向量索引；`FLAT` / `BIN_FLAT` 执行精确扫描；稀疏向量的 `SPARSE_INVERTED_INDEX` / `SPARSE_WAND` / `AUTOINDEX` 采用精确内积检索。

## 支持的索引类型与维度上限

| 请求类型 | 适用字段与指标 | 执行方式与维度范围 |
| --- | --- | --- |
| `HNSW` | `FloatVector`、`Float16Vector`、`BFloat16Vector`；`L2`/`IP`/`COSINE` | 物理 HNSW 索引，`1～2000` 维，FP16 最高 `4000` 维 |
| `IVF_FLAT` | `FloatVector`、`Float16Vector`、`BFloat16Vector`；`L2`/`IP`/`COSINE` | 物理 IVF 索引，`1～2000` 维 |
| `BIN_IVF_FLAT` | `BinaryVector`；`HAMMING` | 物理二进制 IVF 索引，`8～64000` 位（须为 8 的倍数） |
| `AUTOINDEX`（稠密） | `FloatVector`、`Float16Vector`、`BFloat16Vector`；`L2`/`IP`/`COSINE` | 物理 HNSW（固定 `M=16`、`efConstruction=128`），`1～2000` 维，FP16 最高 `4000` 维 |
| `AUTOINDEX`（二进制） | `BinaryVector`；`HAMMING` | 物理二进制 IVF（固定 `nlist=100`），`8～64000` 位 |
| `AUTOINDEX`（稀疏） | `SparseVector`；`IP` | 精确内积检索（`drop_ratio=0`） |

> **维度与指标说明**：普通精确存储支持最多 `16000` 维稠密向量，而常规 ANN 索引最高支持 `2000` 维，FP16 的 2001～4000 维 HNSW 使用 halfvec 表达式。此外，二进制 `BIN_IVF_FLAT` 与二进制 `AUTOINDEX` 当前仅支持 `HAMMING`；如需使用 `JACCARD`，请创建 `BIN_FLAT` 精确索引。

## 创建、加载与搜索示例

以下片段使用本 SDK `milvusclient` 及官方 `entity`、`column`、`index`；以下完整展示索引等待和加载步骤：

```go
schema := entity.NewSchema().WithName("ann_items").
	WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
	WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64)).
	WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
if err := client.CreateCollection(ctx, milvusclient.NewCreateCollectionOption("ann_items", schema)); err != nil {
	return err
}

if _, err := client.Insert(ctx, milvusclient.NewColumnBasedInsertOption("ann_items",
	column.NewColumnInt64("id", []int64{1, 2, 3}),
	column.NewColumnVarChar("label", []string{"a", "b", "c"}),
	column.NewColumnFloatVector("vector", 2, [][]float32{{1, 0}, {0, 1}, {1, 1}}))); err != nil {
	return err
}

// 1. 创建 HNSW 索引并加载
task, err := client.CreateIndex(ctx, milvusclient.NewCreateIndexOption(
	"ann_items", "vector", index.NewHNSWIndex(entity.L2, 16, 64)).WithIndexName("vector_ann"))
if err != nil {
	return err
}
if err := task.Await(ctx); err != nil {
	return err
}
loadTask, err := client.LoadCollection(ctx, milvusclient.NewLoadCollectionOption("ann_items"))
if err != nil {
	return err
}
if err := loadTask.Await(ctx); err != nil {
	return err
}

// 2. 带搜索参数 ef 执行 ANN 检索
hits, err := client.Search(ctx, milvusclient.NewSearchOption("ann_items", 2,
	[]entity.Vector{entity.FloatVector{1, 0}, entity.FloatVector{0, 1}}).
	WithANNSField("vector").
	WithAnnParam(index.NewHNSWAnnParam(64)).
	WithFilter("id >= 1").
	WithOutputFields("label").
	WithOffset(0))
if err != nil {
	return err
}
_ = hits

// 3. 查看索引描述
description, err := client.DescribeIndex(ctx, milvusclient.NewDescribeIndexOption("ann_items", "vector_ann"))
if err != nil {
	return err
}
_ = description.Params()
```

### 其他索引类型的构造器对照

| 场景 | 创建索引（`index.Index`） | 搜索参数（`index.AnnParam`） |
| --- | --- | --- |
| 稠密 IVF | `index.NewIvfFlatIndex(entity.COSINE, 100)` | `index.NewIvfAnnParam(10)` |
| 二进制 IVF | `index.NewBinIvfFlatIndex(entity.HAMMING, 100)` | `index.NewIvfAnnParam(10)` |
| 稠密 AUTO | `index.NewAutoIndex(entity.IP)` | `index.NewHNSWAnnParam(64)` |
| 二进制 AUTO | `index.NewAutoIndex(entity.HAMMING)` | `index.NewIvfAnnParam(10)` |
| Sparse AUTO | `index.NewAutoIndex(entity.IP)` | 省略，或 `index.NewSparseAnnParam()` 并设 `WithDropRatio(0)` |

> 使用 `NewGenericIndex` 或 `WithExtraParam` 时请使用扁平 KV 格式（如 `index_type`、`metric_type`、`M`、`efConstruction`），参数名大小写敏感。`index.NewAutoAnnParam(level)` 暂不支持，请按上表选择对应执行类型的搜索参数。

## 构建与搜索参数范围

| 参数 | 使用阶段 | 范围与说明 |
| --- | --- | --- |
| `M` | HNSW 构建 | 整数 `2～100`；省略默认 `16` |
| `efConstruction` | HNSW 构建 | 整数 `2*M～1000`；省略默认 `64`（须满足 `>= 2*M`） |
| `nlist` | IVF_FLAT / BIN_IVF_FLAT 构建 | 整数 `1～32768`；省略默认 `100` |
| `ef` | HNSW 搜索（含稠密 AUTO） | 整数 `1～1000000` |
| `nprobe` | IVF_FLAT / BIN_IVF_FLAT 搜索（含二进制 AUTO） | 整数 `1～32768` |

- `AUTOINDEX` 不接受自定义 `M`、`efConstruction` 或 `nlist`；显式构造器传 `0` 不会触发默认值。
- `ef` 与 `nprobe` 仅对当前这次 `Search` 请求生效，不会污染连接池中后续其他请求的参数；搜索时不能混传不匹配的调参（如 HNSW 传 `nprobe`），也不能把构建参数传给 `Search`。
- `Search` 返回的逻辑分数含义与普通搜索一致（`L2` 平方距离升序，`IP`/`COSINE` 相似度降序，`HAMMING` 位差升序）；`NQ` 上限为 `16384`，`TopK + offset <= 16384`，支持过滤、投影及已加载分区，范围与分组见 [范围与分组指南](16_Range_And_Group.md)。

## 查看与删除索引

- `DescribeIndex` 返回请求时的 `index_type` 与解析后的构建参数（例如稠密 `AUTOINDEX` 会显示 `M=16`、`efConstruction=128`）。
- 每个向量字段仅允许建立一个索引；相同配置重复创建幂等成功，不同配置返回 `ErrConflict`。
- 修改索引类型、指标或构建参数前，需先释放集合并删除旧索引：

```go
if err = client.ReleaseCollection(ctx, milvusclient.NewReleaseCollectionOption("ann_items")); err != nil {
	return err
}
if err = client.DropIndex(ctx, milvusclient.NewDropIndexOption("ann_items", "vector_ann")); err != nil {
	return err
}
```
