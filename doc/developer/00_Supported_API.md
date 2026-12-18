# Go SDK 公开兼容清单

> **当前 PR1 阶段说明**：本批 PR 仅交付 Go 模块骨架与设计/开发文档，尚未迁入客户端实现（此时调用 `New`、`ClientConfig` 等符号尚不可用）。下表为本 SDK 规划并对齐的公开接口范围，将在 PR2（底座与资源管理）和 PR3（过滤、写入、检索、BM25、混合重排与迭代器）合入后逐步启用。

本 SDK 的类型与 Options 接口计划对齐官方 `github.com/milvus-io/milvus/client/v3 v3.0.0`。下表列出规划支持的 API、典型用法及适用范围。表内调用仅展示签名与 Options 组合，并非可连续执行的示例；实际调用须检查每个返回错误，任务须在调用成功后执行 `Await(ctx)` 并查错，完整写法见[快速开始](01_QuickStart.md#索引与加载任务等待)。所有删除/清空调用仅用于确认归属的本次新建专用测试资源，须单独执行；分区创建幂等成功不能证明资源归属，详见[分区指南](10_Partitions.md#释放与删除分区)。

## 客户端与基础信息

| API | 典型用法 | 支持范围 |
| --- | --- | --- |
| `New(ctx, config)` | `client, err := milvusclient.New(ctx, &milvusclient.ClientConfig{DSN: dsn})` | 创建独立的 openGauss SQL 连接池并校验连通性；连接配置采用数据库 DSN 与专用 Schema。 |
| `Close(ctx)` | `err := client.Close(ctx)` | 停止接收新请求，等待在途请求完成后关闭连接池；重复调用安全且幂等。 |
| `GetServerVersion(ctx, option)` | `version, err := client.GetServerVersion(ctx, milvusclient.NewGetServerVersionOption())` | 返回连接的 openGauss 服务端版本信息。 |
| `Stats()` | `stats := client.Stats()` | 本 SDK 扩展方法，返回底层 `database/sql` 连接池统计信息。 |

## 集合、Schema 与字段管理

| API | 典型用法 | 支持范围 |
| --- | --- | --- |
| `CreateCollection(ctx, option)` | `client.CreateCollection(ctx, milvusclient.NewCreateCollectionOption(name, schema))` | 支持按自定义 Schema 或 `SimpleCreateCollectionOptions` 快速创建，支持附带初始索引（集合创建、附加索引与快速加载按步骤依次完成）。支持 INT64/VARCHAR 手工或自动主键、标量、可空与默认值、JSON/ARRAY、动态字段、各类向量及单个 BM25 Function，详见 [BM25 指南](20_BM25.md) 与 [快速创建指南](15_Fast_Create.md)。 |
| `DescribeCollection(ctx, option)` | `client.DescribeCollection(ctx, milvusclient.NewDescribeCollectionOption(name))` | 返回官方 `entity.Collection`，包含 Schema、加载状态与一致性配置。 |
| `HasCollection(ctx, option)` | `client.HasCollection(ctx, milvusclient.NewHasCollectionOption(name))` | 判断当前逻辑库中集合是否存在。 |
| `ListCollections(ctx, option)` | `client.ListCollections(ctx, milvusclient.NewListCollectionOption())` | 列出当前逻辑库内的全部集合名称。 |
| `DropCollection(ctx, option)` | `client.DropCollection(ctx, milvusclient.NewDropCollectionOption(name))` | 集合仍有关联别名时返回 `ErrConflict`，需先调用 `DropAlias` 解除所有别名。传入别名返回 `ErrInvalidArgument`。按集合名删除集合及其数据、索引与目录登记。含 BM25 时一并清理关联语料与文本索引，详见 [集合指南](03_Collections.md)。 |
| `RenameCollection(ctx, option)` | `client.RenameCollection(ctx, milvusclient.NewRenameCollectionOption(name, "items_v2"))` | 在当前逻辑库内重命名集合，保留数据、索引及已有别名指向。 |
| `TruncateCollection(ctx, option)` | `client.TruncateCollection(ctx, milvusclient.NewTruncateCollectionOption(name))` | 清空集合全部数据，保留 Schema、索引、加载状态与自动主键序列。 |
| `GetCollectionStats(ctx, option)` | `client.GetCollectionStats(ctx, milvusclient.NewGetCollectionStatsOption(name))` | 返回集合物理行数统计 `row_count`（包含未清理的历史版本）。 |
| `AddCollectionField(ctx, option)` | `client.AddCollectionField(ctx, milvusclient.NewAddCollectionFieldOption(name, field))` | 新增可空或带有效默认值的普通字段，历史数据同步回填。 |
| `DropCollectionField(ctx, option)` | `client.DropCollectionField(ctx, milvusclient.NewDropCollectionFieldOption(name, "priority"))` | 按名称或 FieldID 删除普通字段；受保护的主键、向量及函数字段不可删除。 |
| `AlterCollectionFieldProperty(ctx, option)` | `client.AlterCollectionFieldProperty(ctx, milvusclient.NewAlterCollectionFieldPropertiesOption(name, "label").WithProperty("max_length", 64))` | 严格扩大普通 VARCHAR 字段的 `max_length`，不支持缩短或其他属性修改。 |

## 索引与加载管理

| API | 典型用法 | 支持范围 |
| --- | --- | --- |
| `CreateIndex(ctx, option)` | `task, err := client.CreateIndex(ctx, milvusclient.NewCreateIndexOption(name, "vector", index.NewFlatIndex(entity.L2)))` | 支持精确扫描（`FLAT`、`BIN_FLAT`、Sparse `SPARSE_INVERTED_INDEX`/`SPARSE_WAND` 设 `drop=0`）、物理索引（`HNSW`、`IVF_FLAT`、`BIN_IVF_FLAT`、`AUTOINDEX`）及 BM25 文本索引；索引建立完成后返回，可调用 `task.Await(ctx)`。 |
| `ListIndexes(ctx, option)` | `client.ListIndexes(ctx, milvusclient.NewListIndexOption(name))` | 列出已创建的索引名称，支持按字段名筛选。 |
| `DescribeIndex(ctx, option)` | `client.DescribeIndex(ctx, milvusclient.NewDescribeIndexOption(name, indexName))` | 返回 `IndexDescription`，包含索引参数、完成状态及行数统计。 |
| `DropIndex(ctx, option)` | `client.DropIndex(ctx, milvusclient.NewDropIndexOption(name, indexName))` | 释放集合后删除对应索引（含关联的物理索引及 BM25 语料）。 |
| `LoadCollection(ctx, option)` | `task, err := client.LoadCollection(ctx, milvusclient.NewLoadCollectionOption(name))` | 开放集合读取权限；向量字段须先建立索引，可调用 `task.Await(ctx)`。 |
| `RefreshLoad(ctx, option)` | `task, err := client.RefreshLoad(ctx, milvusclient.NewRefreshLoadOption(name))` | 检查并确认已加载集合的读取状态。 |
| `ReleaseCollection(ctx, option)` | `client.ReleaseCollection(ctx, milvusclient.NewReleaseCollectionOption(name))` | 关闭集合读取权限，数据与索引保留。 |
| `GetLoadState(ctx, option)` | `client.GetLoadState(ctx, milvusclient.NewGetLoadStateOption(name))` | 返回官方 `entity.LoadState`，反映集合或分区的读取权限状态。 |
| `Flush(ctx, option)` | `task, err := client.Flush(ctx, milvusclient.NewFlushOption(name))` | 检查集合并确认已提交写入可见。 |

## 数据写入、更新与检索

| API | 典型用法 | 支持范围 |
| --- | --- | --- |
| `Insert(ctx, option)` | `client.Insert(ctx, milvusclient.NewColumnBasedInsertOption(name).WithInt64Column("id", ids).WithVarcharColumn("label", labels).WithFloatVectorColumn("vector", dim, vectors))` | 支持行式/列式输入、所有支持数据类型、动态字段、AutoID 回填及多行参数化批量写入（暂不支持 `COPY BINARY`）；BM25 生成字段由系统自动维护，禁止手动写入。 |
| `Upsert(ctx, option)` | `client.Upsert(ctx, milvusclient.NewColumnBasedInsertOption(name, columns...).WithPartialUpdate(true))` | 支持整行替换、部分更新、ARRAY 操作与 AutoID，返回写入行数与主键列表；同批禁止重复主键。 |
| `Delete(ctx, option)` | `client.Delete(ctx, milvusclient.NewDeleteOption(name).WithInt64IDs("id", ids))` | 支持按主键列表或过滤条件删除记录；无需加载集合即可执行。 |
| `Get(ctx, option)` | `client.Get(ctx, milvusclient.NewQueryOption(name).WithIDs(column.NewColumnInt64("id", ids)))` | 按主键读取记录，支持字段投影与分区筛选。 |
| `Query(ctx, option)` | `client.Query(ctx, milvusclient.NewQueryOption(name).WithOutputFields("id", "label"))` | 支持过滤表达式与模板参数、字段投影、`limit`/`offset` 分页与 `count(*)`。 |
| `Search(ctx, option)` | `client.Search(ctx, milvusclient.NewSearchOption(name, topK, vectors).WithANNSField("vector"))` | 支持稠密（L2/IP/COSINE）、二进制（HAMMING/JACCARD）、稀疏（IP）及 BM25 文本（`entity.Text`）检索，支持 ANN 调参、范围过滤、单条分组（`group_size=1`）、批量与分页。 |
| `HybridSearch(ctx, option)` | `client.HybridSearch(ctx, milvusclient.NewHybridSearchOption(name, topK, annReq1, annReq2).WithReranker(milvusclient.NewRRFReranker()))` | 支持向量与 BM25 多路混合检索，使用 RRF 或 Weighted 策略按主键融合排序，详见 [多路融合指南](19_Hybrid_Search.md)。 |
| `QueryIterator(ctx, option)` | `client.QueryIterator(ctx, milvusclient.NewQueryIteratorOption(name).WithBatchSize(1000).WithIteratorLimit(-1))` | 按主键递增分批读取；支持 `1～16384` 快照或 `Unlimited (-1)` 数据库游标，详见 [分批查询指南](17_Query_Iterator.md)。 |
| `SearchIterator(ctx, option)` | `client.SearchIterator(ctx, milvusclient.NewSearchIteratorOption(name, entity.FloatVector{1, 0}).WithANNSField("vector").WithBatchSize(1000).WithIteratorLimit(2000))` | 单向量精确分批搜索，须显式指定 `1～16384` 总量，构造时固定快照，详见 [分批搜索指南](18_Search_Iterator.md)。 |

## 分区、逻辑库与别名

| API | 典型用法 | 支持范围 |
| --- | --- | --- |
| `CreatePartition(ctx, option)` | `client.CreatePartition(ctx, milvusclient.NewCreatePartitionOption(name, "p1"))` | 创建集合内命名分区。 |
| `HasPartition(ctx, option)` | `client.HasPartition(ctx, milvusclient.NewHasPartitionOption(name, "p1"))` | 判断分区是否存在。 |
| `ListPartitions(ctx, option)` | `client.ListPartitions(ctx, milvusclient.NewListPartitionOption(name))` | 列出集合内所有分区（含默认分区 `_default`）。 |
| `GetPartitionStats(ctx, option)` | `client.GetPartitionStats(ctx, milvusclient.NewGetPartitionStatsOption(name, "p1"))` | 返回分区的物理行数统计 `row_count`。 |
| `DropPartition(ctx, option)` | `client.DropPartition(ctx, milvusclient.NewDropPartitionOption(name, "p1"))` | 删除已释放的非默认分区及其数据。 |
| `LoadPartitions(ctx, option)` | `task, err := client.LoadPartitions(ctx, milvusclient.NewLoadPartitionsOption(name, "p1"))` | 开放指定分区读取权限。 |
| `ReleasePartitions(ctx, option)` | `client.ReleasePartitions(ctx, milvusclient.NewReleasePartitionsOptions(name, "p1"))` | 关闭指定分区读取权限。 |
| `CreateDatabase(ctx, option)` | `client.CreateDatabase(ctx, milvusclient.NewCreateDatabaseOption("catalog"))` | 创建独立的逻辑库命名空间。 |
| `ListDatabase(ctx, option)` | `client.ListDatabase(ctx, milvusclient.NewListDatabaseOption())` | 列出当前实例下的全部逻辑库（含 `default`）。 |
| `DescribeDatabase(ctx, option)` | `client.DescribeDatabase(ctx, milvusclient.NewDescribeDatabaseOption("catalog"))` | 返回逻辑库详情 `entity.Database`。 |
| `UseDatabase(ctx, option)` | `client.UseDatabase(ctx, milvusclient.NewUseDatabaseOption("catalog"))` | 切换客户端后续请求的目标逻辑库；切换失败保持原库不变。 |
| `DropDatabase(ctx, option)` | `client.DropDatabase(ctx, milvusclient.NewDropDatabaseOption("catalog"))` | 删除空的非保留逻辑库。 |
| `CreateAlias(ctx, option)` | `client.CreateAlias(ctx, milvusclient.NewCreateAliasOption(name, "current"))` | 为当前库内集合创建别名。 |
| `DescribeAlias(ctx, option)` | `client.DescribeAlias(ctx, milvusclient.NewDescribeAliasOption("current"))` | 返回别名指向的集合及所属逻辑库。 |
| `AlterAlias(ctx, option)` | `client.AlterAlias(ctx, milvusclient.NewAlterAliasOption("current", name))` | 原子切换别名指向的集合。 |
| `DropAlias(ctx, option)` | `client.DropAlias(ctx, milvusclient.NewDropAliasOption("current"))` | 删除别名并保留原集合数据。 |
| `ListAliases(ctx, option)` | `client.ListAliases(ctx, milvusclient.NewListAliasesOption(name))` | 列出指定集合的所有别名。 |

## openGauss 运维与扩展

| API | 典型用法 | 支持范围 |
| --- | --- | --- |
| `AnalyzeCollection(ctx, name)` | `err := client.AnalyzeCollection(ctx, name)` | 显式刷新当前逻辑库内集合的 SQL 查询规划器统计信息，支持传入集合名或别名。 |
| `UpgradeSparseField(ctx, options)` | `plan, err := client.UpgradeSparseField(ctx, milvusclient.SparseFieldUpgradeOptions{CollectionName: name, FieldName: "vector", Dimension: 1024})` | 扩大已有普通稀疏向量字段容量，默认仅预演，执行时通过 `O_EXCL` 直接落盘并 `fsync` 迁移清单，详见 [Sparse 指南](13_SparseVectors.md)。 |
