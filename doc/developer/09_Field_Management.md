# 已有集合的字段变更

本 SDK 复用官方 Go v3 的字段定义与 Options，支持对已有集合**新增普通字段**、**删除普通字段**及**扩大 `VARCHAR` 长度**。主键、向量字段及函数引用字段受保护，不支持修改或删除。

## 基本操作流程

建议按照“释放集合 → 变更字段 → 重新加载”的顺序执行（以下假定集合 `items` 已存在，且字段 `label` 原长度小于 64）：

```go
if err := client.ReleaseCollection(ctx, milvusclient.NewReleaseCollectionOption("items")); err != nil {
	return err
}

// 1. 新增可空字段
field := entity.NewField().WithName("priority").WithDataType(entity.FieldTypeInt64).WithNullable(true)
if err := client.AddCollectionField(ctx, milvusclient.NewAddCollectionFieldOption("items", field)); err != nil {
	return err
}

// 2. 扩大 VARCHAR 最大长度（注意：方法名为单数，构造器为复数）
if err := client.AlterCollectionFieldProperty(ctx,
	milvusclient.NewAlterCollectionFieldPropertiesOption("items", "label").WithProperty("max_length", 64)); err != nil {
	return err
}

// 3. 删除普通字段
if err := client.DropCollectionField(ctx, milvusclient.NewDropCollectionFieldOption("items", "priority")); err != nil {
	return err
}

task, err := client.LoadCollection(ctx, milvusclient.NewLoadCollectionOption("items"))
if err != nil {
	return err
}
return task.Await(ctx)
```

## 字段变更规则与注意事项

- **新增字段（`AddCollectionField`）**：
  - 仅支持普通标量、`JSON` 与 `ARRAY` 字段，且**必须可空（`WithNullable(true)`）或配置有效的标量默认值**（默认值与类型约束见 [类型指南](05_Types.md)）。
  - 新增字段名按统一 Unicode 标识符规则校验（1～63 UTF-8 字节、Unicode 字母开头禁 `_`、后续字母/数字/`_`，无 NUL，忽略大小写禁 11 个过滤保留字）。
  - 执行时会自动为已有全部数据行（含历史版本）填充默认值或 SQL `NULL`。
  - 若开启了动态字段且动态数据中已存在同名键，新增同名静态字段会返回 `ErrConflict`。
  - > **迁移提示**：如需同时兼容 Milvus 与本 SDK 的新增字段规则，建议统一配置 `WithNullable(true)`。
- **删除字段（`DropCollectionField`）**：
  - 支持按字段名删除，也可传入 `DescribeCollection` 返回的真实 `FieldID` 调用 `NewDropCollectionFieldByIDOption("items", fieldID)`。
  - 已删除字段的 `FieldID` 不会复用，其余未删除字段的 `FieldID` 保持稳定。
  - 受保护字段（主键、向量、BM25 引用字段）、仍有索引或外部 SQL 依赖的字段不可删除。
- **修改字段属性（`AlterCollectionFieldProperty`）**：
  - 仅支持严格增大普通 `VARCHAR` 字段的 `max_length`（范围 `1～65535` 字节）；不支持保持原长度、缩短长度，也不支持修改数据类型、可空性或默认值。
- **事务原子性**：字段变更、历史数据回填与元数据更新在同一事务内完成，任何校验或执行失败均完整回滚并保留原状态。
