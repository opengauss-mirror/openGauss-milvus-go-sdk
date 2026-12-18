# 多路融合 HybridSearch

`HybridSearch` 在同一事务视图中执行多路向量或 BM25 文本检索，按主键对各路候选结果执行融合重排，并统一回表读取投影字段。

## 基本调用示例

以下示例假定集合 `items` 包含两个二维向量字段 `a`、`b`（分别已建立 `L2`、`IP` 索引）和标量字段 `label`，且集合已加载：

```go
routeA := milvusclient.NewAnnRequest("a", 10, entity.FloatVector{1, 0})
routeB := milvusclient.NewAnnRequest("b", 10, entity.FloatVector{0, 1})

hits, err := client.HybridSearch(ctx,
	milvusclient.NewHybridSearchOption("items", 3, routeA, routeB).
		WithReranker(milvusclient.NewRRFReranker()).
		WithOutputFields("label"))
if err != nil {
	return err
}
_ = hits
```

- **多路与查询规模**：支持 `1～1024` 路检索，每路支持 `1～1024` 个查询向量（所有路的查询数量 `NQ` 必须相等），外层 `limit + offset <= 16384`。省略 `WithReranker` 时默认使用 `RRF(k=60)`。
- **各路支持类型**：
  - 向量路：支持 `FLOAT_VECTOR`、`FP16`、`BF16`、`BinaryVector` 及普通 `SparseVector`（支持独立过滤、范围参数与匹配的 `ef`/`nprobe`）。
  - 文本路：使用 `milvusclient.NewAnnRequest("sparse", 10, entity.Text("database"))` 检索已建索引的 BM25 生成字段（支持外层分区与各路独立过滤）。

## 融合策略与分数计算

| 融合策略 | 分数计算与排序规则 |
| --- | --- |
| **RRF** | 每路按排名贡献 `weight / (k + rank)`（`rank` 从 `1` 开始），按主键累加后降序排列；默认 `k = 60`、每路权重为 `1`。支持 `WithK` 与 `WithWeights`。 |
| **Weighted（显式 `norm_score=false`）** | 全部路为距离型指标（`L2`/`HAMMING`/`JACCARD`）时按加权距离升序；全为相似度指标（`IP`/`COSINE`/`BM25`）时按加权分数降序；若混合不同方向指标，距离路会先转为 `1 - 2*atan(d)/π` 后再加权降序。 |
| **Weighted（默认 `norm_score=true`）** | 先按规则归一化：`COSINE` 转 `(1+s)/2`，`IP` 转 `0.5+atan(s)/π`，`BM25` 转 `2*atan(s)/π`，距离转 `1-2*atan(d)/π`，再加权降序排列。 |

- **权重设置**：使用 `milvusclient.NewWeightedReranker([]float64{0.4, 0.6})` 为每路传入 `[0, 1]` 范围内的权重（不强制总和为 `1`）；某路未命中的主键按 `0` 计入。同分时按主键升序排列。
- **关闭归一化的部分命中边界**：显式设置 `norm_score=false` 且全部路均为距离型指标（`L2`/`HAMMING`/`JACCARD`）时，当前实现将某路未命中的主键按 `0` 计入，并按加权距离升序排列。因此仅命中部分路的候选可能因缺失路记 `0` 获得更小的加权距离，排在全部路均命中的候选之前。各路候选可能存在部分命中时，建议使用默认 `norm_score=true` 或 `RRF` 策略。该场景的排序测试与行为确认将随 PR3 迁入实现时同步覆盖。
- **高级参数说明**：由于官方 Go `WeightedReranker` 构造器默认不传递 `norm_score`（且外层 builder 未提供 `WithRoundDecimal`），若需关闭归一化（显式 `norm_score=false`）或设置 `round_decimal`（`0～6`，先排序分页后按四舍五入取整），可通过实现官方 `Reranker.GetParams()` 传入对应参数 JSON。

## 分页、投影与事务说明

- **窗口与分页**：各 `AnnRequest` 的 `TopK` 决定该路召回候选数量；若对融合后的最终结果分页，请直接在外层 `HybridSearchOption` 上设置 `WithOffset`（子请求内的 `WithOffset` 按协议规则不单独分页）。
- **投影与事务一致性**：外层 `WithOutputFields` 与 `WithPartitions` 统一作用于整个请求；整次多路搜索与按选中主键的最终回表投影在同一个 `Repeatable Read` 事务内原子执行，任一阶段失败均整体回滚，不会返回部分结果。
- **暂不支持**：不支持在多路混合检索中使用 `group_by` 分组、服务端时间戳/token、自定义函数及 gRPC `CallOption`。
