# 范围搜索与分组搜索

普通向量 `Search` 支持组合使用**范围过滤（Range Search）**、**单条分组（Group By）**、标量过滤、投影、分区筛选与批量查询。

## 范围搜索（Range Search）

以下片段假定 `items` 集合的 `vector` 字段已建立 L2 索引并完成加载，分组片段另需声明 `category` 标量字段；准备步骤见[索引与加载任务等待](01_QuickStart.md#索引与加载任务等待)。

通过官方 `index.NewCustomAnnParam()` 设置 `radius` 与 `range_filter`，边界条件按返回的逻辑分数判定：

| 索引指标 | 仅指定 `radius` | 同时指定 `radius` 与 `range_filter` |
| --- | --- | --- |
| `L2`（平方欧氏距离） | `score < radius` | `range_filter <= score < radius` |
| `HAMMING`、`JACCARD` | `score < radius` | `range_filter <= score < radius` |
| `IP`、`COSINE` | `score > radius` | `radius < score <= range_filter` |

- **边界合法性规则**：
  - 范围界须为有限数值，且不能单独只传 `range_filter`；
  - `L2`、`HAMMING`、`JACCARD` 的边界须非负，且双界满足 `range_filter < radius`；
  - `IP`、`COSINE` 双界须满足 `radius < range_filter`。
- `HNSW`、`IVF` 可在各自 `AnnParam` 上同时设置范围边界与 `ef`/`nprobe`；稀疏向量 `IP` 同样支持范围筛选（零分和负分均可参与边界比较）。

```go
rangeParams := index.NewCustomAnnParam()
rangeParams.WithRadius(9)       // L2 平方距离上限 9
rangeParams.WithRangeFilter(1)  // L2 平方距离下限 1

hits, err := client.Search(ctx, milvusclient.NewSearchOption("items", 10,
	[]entity.Vector{entity.FloatVector{0, 0}}).
	WithANNSField("vector").
	WithAnnParam(rangeParams).
	WithFilter("id > 0").
	WithOutputFields("label"))
if err != nil {
	return err
}
_ = hits
```

## 分组搜索（Group By，`group_size=1`）

分组搜索用于按指定标量字段对结果去重，每组返回得分最优的一条记录（`TopK` 表示返回的组数）：

```go
grouped, err := client.Search(ctx, milvusclient.NewSearchOption("items", 3,
	[]entity.Vector{entity.FloatVector{0, 0}}).
	WithANNSField("vector").
	WithGroupByField("category").
	WithGroupSize(1).
	WithStrictGroupSize(true).
	WithOutputFields("label").
	WithOffset(0))
if err != nil {
	return err
}

for _, batch := range grouped {
	for i := 0; i < batch.ResultCount; i++ {
		isNull, err := batch.GroupByValue.IsNull(i)
		if err != nil {
			return err
		}
		if !isNull {
			value, err := batch.GroupByValue.Get(i)
			if err != nil {
				return err
			}
			_ = value
		}
	}
}
```

### 分组规则与边界
- **支持字段类型**：分组键须为已声明的 `BOOL`、`INT8`/`16`/`32`/`64` 或 `VARCHAR` 字段（支持可空，`NULL` 值作为独立分组）；不支持动态字段、`JSON`、`ARRAY`、浮点与向量字段。
- **支持向量类型**：支持普通稠密向量、`BinaryVector` 及普通 `SparseVector`。
- **分组大小**：仅支持每组 1 条（省略 `group_size` 或设为 `1`，支持 `strict_group_size=true/false`）；设置 `group_size > 1` 或未指定分组字段却开启 `strict_group_size` 会返回错误。
- **返回结构**：组值保存在 `ResultSet.GroupByValue` 列中（包含完整的名称、类型与 `NULL` 位图，且随 `Slice` 同步切分）；若未在 `WithOutputFields` 中列出分组字段，它不会额外混入 `Fields`。
- **去重与执行顺序**：先按过滤条件、分区和范围筛选，并在每个主键中选取最优版本，再按分组键选最优记录、全局排序并应用 `TopK`/`offset`（同一条结果的 ID、分数、组值与投影字段均来自同一有效行）。
- **与 ANN 调参的关系**：分组检索采用全候选精确扫描路径，因此不可同时传入 `ef`、`nprobe` 等近似索引调参（传入返回 `ErrUnsupported`）。稀疏向量允许配合 `drop_ratio_search=0` 使用。
- **通用窗口与不支持项**：`NQ` 上限 `16384`，`TopK + offset <= 16384`；不支持与 BM25、`SearchByIDs` 或原生聚合参数组合使用，详情见 [公开兼容清单](00_Supported_API.md)。
