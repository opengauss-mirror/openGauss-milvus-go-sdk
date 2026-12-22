# 集合、Schema 与运维管理

本 SDK 使用官方 `entity` 包构造集合 Schema，并在 openGauss 中完成表结构、索引元数据的管理。

---

## 一、日常集合与 Schema 管理

### 1. 创建与查看集合

建集合的 Schema 构造、错误检查和清理见[快速开始](01_QuickStart.md)。将示例集合名替换为 `items` 后，可查看定义：

```go
collection, err := client.DescribeCollection(ctx, milvusclient.NewDescribeCollectionOption("items"))
if err != nil {
	return err
}
_ = collection
```

- 创建集合及目录登记在同一事务内完成，参数或建表失败不会留下半成品集合；同名集合重复创建返回 `ErrConflict`。
- 支持在建集合时附带索引或使用快速创建，具体分步规则见 [快速创建指南](15_Fast_Create.md)。

### 2. 字段与 Schema 约束

- **集合与字段命名**：Go 新建集合支持 2～64 个字段；集合名须为 1～255 字节的 ASCII 标识符（字母或下划线开头）。新建集合与新增字段的全部字段名按统一 Unicode 标识符规则校验：1～63 个合法 UTF-8 字节、无 NUL、以 Unicode 字母开头（禁止 `_` 或数字开头）、后续允许 Unicode 字母/数字/`_`，且忽略大小写禁止 11 个过滤保留字（`and`/`or`/`not`/`in`/`like`/`is`/`null`/`none`/`true`/`false`/`exists`）；已存在的历史集合字段读取不受阻断。字段名与集合名相互独立，不能把 `schema.table` 作为单个名称传入。
- **主键规则**：支持 1 列 `INT64` 或 `VARCHAR` 主键（手工指定或开启 `AutoID`）。开启 `AutoID` 时使用集合独立序列生成主键：`VARCHAR` 主键在 `max_length >= 20` 时输出十进制字符串，`< 20` 时改用小写 base36（`0-9a-z`）扩大唯一空间并在空间耗尽时返回 `ErrInvalidArgument`；`VARCHAR` AutoID 插入允许整批省略主键或整批显式传入主键（显式主键原样保留不查重，混传报错），`INT64` AutoID 插入须省略主键。业务主键允许写入重复值（不建唯一约束），读取与搜索时按约定规则合并版本，物理行数统计不按业务主键去重。
- **支持的数据类型**：
  - 标量：`BOOL`、`INT8`/`16`/`32`/`64`、`FLOAT`、`DOUBLE`、`VARCHAR`（`max_length` 为 1～65535 字节）。
  - 复合：`JSON`、`ARRAY`（元素支持 `BOOL`、整数、`FLOAT`、`DOUBLE`、`VARCHAR`，`max_capacity` 为 1～4096；字符串元素须指定 `max_length`）。
  - 向量：`FLOAT_VECTOR`、`FP16`、`BF16`（稠密维度 1～16000）、`BINARY_VECTOR`（详见 [二进制向量指南](12_Binary_Vectors.md)）、`SPARSE_FLOAT_VECTOR`（详见 [Sparse 指南](13_SparseVectors.md)）。
- **可空、默认值与动态字段**：支持基础标量、`JSON`、`ARRAY` 可空（nullable）及标量默认值；`FLOAT_VECTOR` 当前须非空，`FP16`/`BF16`/`BINARY_VECTOR` 及普通 `SPARSE_FLOAT_VECTOR` 支持可空；所有向量字段不支持默认值。支持开启动态字段与单个 [BM25 文本函数](20_BM25.md)。
- **一致性级别与加载**：支持单分片集合，可配置 `Strong`、`Bounded`、`Session` 或 `Eventually`（读取均基于已提交数据的事务快照；不支持 `Customized` 与时间戳旅行）。读取与搜索前须先建索引并调用 `LoadCollection` 开放读取权限。

### 3. 删除集合

示例清理时仅对本次新建的专用测试集合单独执行 `DropCollection`；先确认创建前名称未占用和资源归属，不得删除已有业务集合。

- 集合仍有关联别名时，`DropCollection` 返回 `ErrConflict`。请先逐一调用 `DropAlias` 解除所有别名，再用集合名删除集合。直接向 `DropCollection` 传入别名会返回 `ErrInvalidArgument`。
- 调用 `DropCollection` 会一并清理集合数据、内部序列、索引及目录记录（不存在的集合返回 `ErrNotFound`）。若底层物理表已不存在，仍会清理对应目录行。
- 集合与数据库已有普通 SQL 表通过随机物理表名与目录映射隔离，不会接管或误删未登记的普通 SQL 表。
- 若存在依赖集合表或集合序列的外部 SQL 视图、物化视图或外键/默认表达式，删除操作会返回 `ErrConflict`，请先解除外部依赖后再删除。

---

## 二、规划器统计与运维维护

本 SDK 收敛运维扩展入口为 `AnalyzeCollection`（刷新规划器统计）与 `UpgradeSparseField`（普通稀疏向量容量扩容，详见 [Sparse 指南](13_SparseVectors.md)）。

### 1. 刷新查询规划器统计（`AnalyzeCollection`）

大批量写入或重建索引后，建议显式调用 `AnalyzeCollection` 更新 SQL 查询规划器统计（需数据库 `ANALYZE` 权限）：

```go
// 支持传入集合名或别名，加载前后均可调用
if err := client.AnalyzeCollection(ctx, "items"); err != nil {
	return err
}
```

请将 `AnalyzeCollection` 与同一物理表的改名、删除等 DDL 错开执行。SDK 在保护事务中锁定并核对物理表，由独立会话执行 `ANALYZE`。如果 DDL 在两个步骤之间排队，它会等待保护事务释放锁，而 `ANALYZE` 又可能排在该 DDL 之后。锁等待与统计收集共用最长 5 分钟的语句超时，调用方可通过 `context` 设置更短的期限。

> 常规写入、`Flush` 和 `LoadCollection` 不会隐式触发 `ANALYZE`。当操作超时或响应丢失时，会返回 `ErrAnalyzeOutcomeUnknown`，建议核对状态后再继续。
