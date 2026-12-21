# 写入、读取与向量搜索

本 SDK 沿用官方 Milvus Go SDK v3.0.0 的行/列数据构造器与检索 Options。完整可运行示例见 [`examples/basic/main.go`](../../examples/basic/main.go)。

## 基本示例

```go
// 1. 列式写入
inserted, err := client.Insert(ctx, milvusclient.NewColumnBasedInsertOption("items").
	WithInt64Column("id", []int64{1, 2}).
	WithVarcharColumn("label", []string{"red", "blue"}).
	WithFloatVectorColumn("vector", 2, [][]float32{{3, 4}, {1, 0}}))
if err != nil {
	return err
}
_ = inserted // 可在此读取写入计数与主键

// 2. 按主键读取
rows, err := client.Get(ctx, milvusclient.NewQueryOption("items").
	WithIDs(column.NewColumnInt64("id", []int64{1})).
	WithOutputFields("id", "label"))
if err != nil {
	return err
}
_ = rows // 可在此处理读取结果

// 3. 向量搜索
hits, err := client.Search(ctx, milvusclient.NewSearchOption("items", 2,
	[]entity.Vector{entity.FloatVector{0, 0}}).
	WithANNSField("vector").
	WithOutputFields("label"))
if err != nil {
	return err
}
_ = hits // 可在此处理搜索结果
```

## 索引与加载

在写入或检索前，通常需要为向量字段建立索引并加载集合（开放读取权限）：

索引、加载与 Await(ctx) 的完整错误处理见[快速开始：索引与加载任务等待](01_QuickStart.md#索引与加载任务等待)。

- `FLAT` 表示精确扫描（不建物理近似索引）：稠密向量支持 `L2`、`IP`、`COSINE`，二进制向量使用 `BIN_FLAT`（`HAMMING`/`JACCARD`，见 [二进制向量指南](12_Binary_Vectors.md)）。
- 构建物理近似索引（`HNSW`、`IVF_FLAT`、`BIN_IVF_FLAT`、`AUTOINDEX`）及调整搜索参数请参考 [ANN 索引指南](14_ANN_Indexes.md)。
- `CreateIndex`、`LoadCollection`、`RefreshLoad` 与 `Flush` 返回的 `Task` 保留了官方 `Await(ctx)` 调用方式，用于确认操作状态与上下文检查。

## 批量写入与事务（Insert）

- **支持形态**：行式（`NewRowBasedInsertOption`）与列式（`NewColumnBasedInsertOption`），覆盖全部支持标量、`JSON`、`ARRAY`、动态字段与各类向量，支持 `AutoID` 自动生成主键。
- **整批原子性**：单次最多写入 `100000` 行，写入前先完成整批校验；任一字段错误或数据库执行失败会整体回滚，返回的主键顺序与输入顺序一致。
- **多行参数化批量写入**：Go SDK 统一使用多行参数化 `INSERT` 分批写入（按扩展协议参数上限自动切分批次，A 兼容模式下完整保留空字符串 `""`），暂不支持 `COPY BINARY`。
- **AutoID 写回提示**：若行式写入后结构体主键回填失败，返回错误会标明写入已提交，同时保留 `InsertResult` 中的计数与主键列表以便核对，请勿直接重放写入。

## 条件查询与主键读取（Query & Get）

- `Query` 与 `Get` 共用 `QueryOption` 并返回兼容 `ResultSet`。
- 支持[过滤表达式与模板](06_Filter.md)、字段投影、通配符 `*`、分页（`limit` 范围 `1～16384`，`offset >= 0`，默认上限 `16384` 行）、分区筛选（`WithPartitions`）以及独立 `count(*)` 统计。
- **重复主键处理**：普通 `Query` 先按过滤条件筛选，再按主键保留最新写入的有效行，并按主键排序返回；`count(*)` 则统计匹配的物理版本总数，不支持与普通字段或分页混用。
- **行级视图访问**：除官方列式 `GetColumn` / `Unmarshal` 外，支持调用 `ResultSet.Row(i)` 获取 `map[string]any` 行对象。投影 `*` 或 `$meta` 时，动态字段会展开至行对象，缺失键省略、显式空值保留为 `nil`、大整数精度保留为 `json.Number`。

## 向量搜索（Search）

- **查询规模与窗口**：单次普通向量请求支持 `1～16384` 条查询向量（BM25 文本查询最多 `1024` 条），按输入顺序返回对应的 `[]ResultSet`。要求 `TopK + offset <= 16384`。
- **度量与排序**：`L2` 返回平方欧氏距离（越小越相似）；`IP` 和 `COSINE` 返回相似度（越大越相似）。
- **重复主键处理**：非分组 `Search` 先选取 `offset + TopK` 候选窗口，再按主键保留最优版本（同距离取最新写入），最后应用分页；存在大量重复主键时，单次返回条数可能少于 `TopK`。
- **支持参数**：支持过滤条件、模板、字段投影、分区、匹配的 `ef`/`nprobe`、`ignore_growing=false`、`round_decimal=-1`，以及[范围与单条分组](16_Range_And_Group.md)；`SearchByIDs`、自定义舍入位数、gRPC `CallOption` 等返回 `ErrUnsupported`。

## 索引管理与进阶能力导航

- **索引查看与变更**：`ListIndexes` 列举索引名（支持 `WithFieldName` 过滤）；`DescribeIndex` 返回索引配置与物理行统计。同配置重复创建幂等，修改索引配置前须先 `ReleaseCollection` 再 `DropIndex`。
- **加载、释放与统计**：`GetLoadState` 反映集合或分区是否开放读取；`ReleaseCollection` 关闭读取权限并保留数据；`GetCollectionStats` 返回的 `row_count` 为物理总行数（含未清理的历史版本）。
- **稀疏向量搜索**：详见 [Sparse 指南](13_SparseVectors.md)（支持精确 IP，支持零分/负分及含空值列复用）。
- **大结果集与进阶检索**：
  - 主键分批查询：详见 [QueryIterator 指南](17_Query_Iterator.md)（`1～16384` 固定快照或 `Unlimited (-1)` 游标）。
  - 向量分批搜索：详见 [SearchIterator 指南](18_Search_Iterator.md)（单向量 `1～16384` 有限快照）。
  - 多路混合检索：详见 [HybridSearch 指南](19_Hybrid_Search.md)（RRF / Weighted 融合）。
  - 全文检索：详见 [BM25 指南](20_BM25.md)。
