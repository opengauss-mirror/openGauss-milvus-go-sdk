# 删除、更新与清空

本 SDK 复用官方 `DeleteOption` 与 `InsertOption`（Go 官方 v3 没有单独的 `NewUpsertOption`，Upsert 共用 Insert 构造器）。

## 基本示例

```go
// 按主键删除
removed, err := client.Delete(ctx, milvusclient.NewDeleteOption("items").
	WithInt64IDs("id", []int64{1, 999, 999}))
if err != nil {
	return err
}
_ = removed // 可在此读取 DeleteCount

// 部分更新（Partial Update）
updated, err := client.Upsert(ctx, milvusclient.NewColumnBasedInsertOption("items").
	WithInt64Column("id", []int64{2}).
	WithVarcharColumn("label", []string{"changed"}).
	WithPartialUpdate(true))
if err != nil {
	return err
}
_ = updated // 可在此读取 UpsertCount 与 IDs
```

## 删除（Delete）

- **删除方式**：支持通过 `WithInt64IDs`/`WithVarcharIDs` 按主键删除，或通过 `WithExpr` + `WithTemplateParam` 按条件删除（条件语法同 Query/Search）。无需预先加载集合即可执行删除。
- **多版本失效机制**：删除时会先选定匹配的主键，并将这些主键下的全部有效记录标记为逻辑失效；已删除的记录不再参与 `Get`、`Query`、`count(*)` 和 `Search`（但物理表中的历史行仍会保留在 `GetCollectionStats` 统计中）。
- **返回计数口径**：直接按主键列表删除时，`DeleteCount` 为去重后的输入主键个数（含不存在的主键，例如 `[1, 999, 999]` 返回 `2`）；按过滤条件删除时，返回实际匹配到的去重主键数。
- **安全约束**：禁止空过滤条件及恒真布尔表达式删除整表，整表清空请使用 `TruncateCollection`。

## 完整替换与部分更新（Upsert）

- **完整替换（默认）**：提供实体的全部必需字段；省略的可空或带默认值字段按 Schema 补齐，动态字段整体替换。
- **部分更新（`WithPartialUpdate(true)`）**：
  - 对已有主键：仅更新本次传入的字段，未传入字段（含动态字段）保持原值；对可空字段显式传入 `NULL` 或触发默认值回填会按 Schema 规则生效，且完整保留 64 位整数等高精度数值。
  - 对新主键：部分更新模式下仍须提供满足集合 Schema 的全部必填字段。
- **原子性与返回值**：同批内禁止包含重复主键；单批写入、旧版本标记失效与新版本写入在同一事务内完成，任何一行失败整批回滚。返回的 `UpsertCount` 为本次输入行数，`IDs` 对应写入主键。
- **AutoID 集合的 Upsert**：更新已有记录时必须传入定位主键（使用行式构造器时需显式开启 `WithKeepAutoIDPk(true)`）。完整更新会失效旧主键并生成新主键；部分更新会保留原主键且要求目标主键必须存在。Upsert 通过返回的 `IDs` 返回主键，不回写输入行对象。

## 数组字段局部操作（ARRAY FieldOp）

```go
option := milvusclient.NewColumnBasedInsertOption("items",
	column.NewColumnInt64("id", []int64{2}),
	column.NewColumnInt64Array("numbers", [][]int64{{2, 3}})).
	WithArrayAppend("numbers")

result, err := client.Upsert(ctx, option)
if err != nil {
	return err
}
_ = result
```

- `WithArrayAppend` 向数组末尾追加元素（保留重复项）；`WithArrayRemove` 从数组中移除所有匹配的元素；`WithArrayReplace`（或普通替换）须配合 `WithPartialUpdate(true)` 决定是否保留未传入字段（`Append`/`Remove` 构造器会自动开启部分更新）。
- 操作后仍校验数组元素类型与 `max_capacity`。对原本为 `NULL` 的数组执行追加会生成新数组，对 `NULL` 数组执行移除操作会返回参数错误；若传入的 `NULL` 操作数本身不提供元素，原有非空数组保持不变。

## 清空集合（TruncateCollection）

`TruncateCollection` 会物理清除集合内的全部数据行（含历史版本），同时保留集合 Schema、索引定义、加载状态与 AutoID 序列。

**仅对本次新建的专用测试集合，在确认要删除其全部数据后单独执行以下代码；不要接在常规删除或更新示例后运行，不得用于已有业务集合。**

```go
if err := client.TruncateCollection(ctx, milvusclient.NewTruncateCollectionOption("items")); err != nil {
	return err
}
```
