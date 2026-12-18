# FP16 与 BF16 低精度向量

连接、任务错误检查与 Await、加载及清理统一见[快速开始](01_QuickStart.md)；下文仅展示本类型的增量调用。

本 SDK 保留官方 `FLOAT16_VECTOR` 与 `BFLOAT16_VECTOR` 逻辑类型与列对象，支持维度 `1～16000`；支持可空（nullable），不支持向量默认值；支持 `FLAT` 精确扫描及物理 `HNSW`/`IVF_FLAT`/`AUTOINDEX`（`L2`、`IP`、`COSINE`）。

## 基本用法示例（FP16）

以下示例创建二维 FP16 向量（`[1, -2]` 按小端 16 位字节序保存），完成建索引、加载、写入与搜索：

```go
schema := entity.NewSchema().WithName("half_items").
	WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
	WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloat16Vector).WithDim(2))
if err := client.CreateCollection(ctx, milvusclient.NewCreateCollectionOption("half_items", schema)); err != nil {
	return err
}

indexTask, err := client.CreateIndex(ctx, milvusclient.NewCreateIndexOption("half_items", "vector", index.NewFlatIndex(entity.L2)))
if err != nil {
	return err
}
if err := indexTask.Await(ctx); err != nil {
	return err
}
loadTask, err := client.LoadCollection(ctx, milvusclient.NewLoadCollectionOption("half_items"))
if err != nil {
	return err
}
if err := loadTask.Await(ctx); err != nil {
	return err
}

raw := entity.Float16Vector{0x00, 0x3c, 0x00, 0xc0} // [1.0, -2.0] 的小端 FP16 字节
if _, err = client.Insert(ctx, milvusclient.NewColumnBasedInsertOption("half_items",
	column.NewColumnInt64("id", []int64{1}),
	column.NewColumnFloat16Vector("vector", 2, [][]byte{raw}))); err != nil {
	return err
}

hits, err := client.Search(ctx, milvusclient.NewSearchOption("half_items", 1, []entity.Vector{raw}).
	WithANNSField("vector").
	WithOutputFields("vector"))
if err != nil {
	return err
}
_ = hits
```

- **BF16 对应类型**：使用 `entity.FieldTypeBFloat16Vector`、`entity.BFloat16Vector` 与 `column.NewColumnBFloat16Vector`；同一个 `[1, -2]` 的小端 BF16 字节为 `{0x80, 0x3f, 0x00, 0xc0}`。两种 16 位编码不能混用。

## 构造、可空列与使用规范

- **从 float32 自动转换**：可直接调用官方 `column.NewColumnFloat16VectorFromFp32Vector` / `NewColumnBFloat16VectorFromFp32Vector`，或使用 `InsertOption` 的 `WithFloat16VectorColumn` / `WithBFloat16VectorColumn` 传入 `[][]float32`（FP16 采用最近偶数舍入，BF16 采用高 16 位截断）。
- **读取与精度保持**：`Query`、`Get`、`Search` 返回列保留 `Float16Vector` / `BFloat16Vector` 类型，调用 `Get(i)` 并通过 `Serialize()` 可取回原始小端字节（负零与可表示非规格化数的位模式均完整保留）。
- **可空列用法**：使用 `column.NewNullableColumnFloat16Vector` / `NewNullableColumnBFloat16Vector`，值切片仅放有效值，并传入完整的 `ValidData` 位图（`true` 的数量须等于有效值个数）。`NULL` 候选不参与搜索。
- **搜索校验与批量同型约束**：输入字节长度必须严格为 `2 * dim`，拒绝 `NaN`/`Inf` 或错误维度。**同一次批量搜索中的所有查询向量须保持同一类型**（全为 FP16 或全为 BF16），任一查询非法时整次请求返回错误。
