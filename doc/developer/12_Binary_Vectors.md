# 二进制向量与位距离

连接、任务错误检查与 Await、加载及清理统一见[快速开始](01_QuickStart.md)；下文仅展示本类型的增量调用。

本 SDK 使用官方 `entity.BinaryVector` 与 `column.ColumnBinaryVector` 处理二进制向量，支持 `BIN_FLAT`（`HAMMING`、`JACCARD`）与物理 `BIN_IVF_FLAT`（`HAMMING`，见 [ANN 索引指南](14_ANN_Indexes.md)）。

## 基本用法示例

以下示例假定已创建集合 `bits`（主键 `id` 为 `INT64`，向量字段 `vector` 声明为 `entity.FieldTypeBinaryVector`、`WithDim(16)`）：

```go
task, err := client.CreateIndex(ctx, milvusclient.NewCreateIndexOption("bits", "vector", index.NewBinFlatIndex(entity.HAMMING)))
if err != nil {
	return err
}
if err := task.Await(ctx); err != nil {
	return err
}
loadTask, err := client.LoadCollection(ctx, milvusclient.NewLoadCollectionOption("bits"))
if err != nil {
	return err
}
if err := loadTask.Await(ctx); err != nil {
	return err
}

if _, err = client.Insert(ctx, milvusclient.NewColumnBasedInsertOption("bits",
	column.NewColumnInt64("id", []int64{1}),
	column.NewColumnBinaryVector("vector", 16, [][]byte{{0x00, 0x80}}))); err != nil {
	return err
}

hits, err := client.Search(ctx, milvusclient.NewSearchOption("bits", 1,
	[]entity.Vector{entity.BinaryVector{0x00, 0x00}}).
	WithANNSField("vector").
	WithOutputFields("vector"))
if err != nil {
	return err
}
_ = hits
```

## 维度、编码与距离规则

- **维度与字节长度**：二进制向量维度单位为**位（bit）**，必须为 `8` 的倍数（精确存储范围 `8～83886080` 位，物理 `BIN_IVF_FLAT` 上限 `64000` 位）；每条向量传入的字节数须严格等于 `dim / 8`。
- **位序解释**：每字节按最高位到最低位（MSB-first）解释。例如 `{0x00, 0x80}` 表示 `0000000010000000`，前导零与全零向量均完整保留（与可空字段的 `NULL` 严格区分）。
- **度量规则**：
  - `HAMMING`：按不同位数排序（越小越相似，上例中 `{0x00, 0x80}` 与 `{0x00, 0x00}` 距离为 `1`）。
  - `JACCARD`：按 `1 - intersection / union` 计算（越小越相似；两个全零向量的距离规定为 `0`）。
  - **注意**：`BIN_FLAT` 支持 `HAMMING` 和 `JACCARD`；物理 `BIN_IVF_FLAT`（含二进制 `AUTOINDEX`）当前仅支持 `HAMMING`。变更指标须先释放集合并删除旧索引后再重建。
- **读取与可空列**：查询与搜索返回列保留 `entity.BinaryVector` 类型，通过 `Get(i)` 与 `Serialize()` 可取回完整字节。开启 `WithNullable(true)` 后，列式写入使用官方 `column.NewNullableColumnBinaryVector`（`NULL` 候选不参与搜索）。
- **常见校验**：向量维度非 8 的倍数、字节长度不匹配、设置向量默认值或索引与字段类型错配（如用 `FLAT` 建在二进制字段上）均会明确报错拒绝。
