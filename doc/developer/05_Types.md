# 数据类型、空值与动态字段

本 SDK 直接使用官方 `entity` 和 `column` 类型对象构造字段与列数据，由 SDK 在写入前统一校验并在读写时自动完成数据库格式映射。

## 支持的数据类型对照

| Milvus 逻辑类型 | 支持空值 / 默认值 | 用法与数值/长度限制 |
| --- | --- | --- |
| `BOOL` | 可空 / 支持标量默认值 | 布尔值 `true`/`false` |
| `INT8` / `INT16` / `INT32` / `INT64` | 可空 / 支持标量默认值 | 写入前按声明位宽严格校验整数范围（如 `INT8` 为 `-128～127`） |
| `FLOAT` / `DOUBLE` | 可空 / 支持标量默认值 | 仅接受有限浮点数（拒绝 `NaN`/`Inf`），读取保持二进制精度 |
| `VARCHAR` | 可空 / 支持标量默认值 | `max_length` 为 `1～65535`（按 UTF-8 字节数校验），空字符串可正常读写 |
| `JSON` | 可空 / 不支持默认值 | 使用官方 JSON 列；保留大整数精度，区分 JSON `null` 与 SQL `NULL` |
| `ARRAY` | 可空 / 不支持默认值 | 支持标量元素（含 `VARCHAR`），`max_capacity` 为 `1～4096`；元素不可为 `null`，不支持嵌套数组 |
| `FLOAT_VECTOR` | 不可空 / 不支持默认值 | 有限 `float32` 向量，维数 `1～16000`，须与声明维数一致 |
| `FLOAT16_VECTOR` / `BFLOAT16_VECTOR` | 可空 / 不支持默认值 | 维数 `1～16000`，小端 16 位字节编码，详见 [低精度向量指南](11_Low_Precision_Vectors.md) |
| `BINARY_VECTOR` | 可空 / 不支持默认值 | 维数按位计（须为 8 的倍数），详见 [二进制向量指南](12_Binary_Vectors.md) |
| `SPARSE_FLOAT_VECTOR` | 可空 / 不支持默认值 | 坐标权重字典/切片，支持 0～999999999 坐标范围，详见 [Sparse 指南](13_SparseVectors.md) |

## 自动主键（AutoID）

```go
schema := entity.NewSchema().WithAutoID(true).
	WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).
		WithIsPrimaryKey(true).WithIsAutoID(true)).
	WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
_ = schema // 用于创建集合
```

- 支持 `INT64` 和 `VARCHAR`（须同时声明 `max_length`）两种自动主键。
- 调用 `Insert` 时省略主键列，生成的主键会按输入行顺序通过 `InsertResult.IDs` 返回。
- 每个集合使用独立的数据库序列生成主键（事务回滚可能产生序号间隔）。若行式写入时主键写回结构体的字段类型不匹配，会返回含已提交标识的错误，此时 `InsertResult` 中仍包含完整的计数和主键，可直接用于业务核对。

## 可空字段与默认值

```go
age := entity.NewField().WithName("age").WithDataType(entity.FieldTypeInt64).
	WithNullable(true).WithDefaultValueLong(42)
values, err := column.NewNullableColumnInt64("age", []int64{0}, []bool{true, false})
if err != nil {
	return err
}
_ = age // 可加入 Schema
_ = values // 可用于列式写入
```

- **可空列布局**：构造可空列时，值切片仅传入有效（非空）值，完整的 `ValidData` 位图（`[]bool`）对应全部逻辑行，其中 `true` 的数量须等于值切片长度。
- **默认值与空值规则**：
  - 写入时省略字段，若配置了默认值则自动填充默认值；未配置默认值且字段可空时填充 SQL `NULL`；非可空且无默认值的必填字段缺失时报错。
  - 若字段同时声明了可空（`WithNullable(true)`）和默认值，显式传入空值时也会回填默认值（与 Milvus 行为一致）。
  - 显式传入的 `0`、`false`、`""` 均按有效值正常保留。
- **JSON 空值区分**：`[]byte("null")` 是有效的 JSON 值，读取时 `IsNull(i)` 为 `false`；而整列缺失或 SQL 空值对应的 `IsNull(i)` 为 `true`。读取大整数时建议使用 JSON 解码器的 `UseNumber()` 保持精度。

## 动态字段

- 创建集合时调用 `schema.WithDynamicFieldEnabled(true)` 开启动态字段；未声明但传入的字段会自动存入动态扩展存储中（不能与静态字段重名，且未开启时传入未知字段会报错）。
- **读取方式**：
  - 指定动态键名称投影（如 `WithOutputFields("color")`）时，返回官方 `ColumnDynamic`，可调用 `GetAsString`/`GetAsInt64` 等方法读取；
  - 使用 `WithOutputFields("*")` 投影时，会额外返回 `$meta` 动态 JSON 列，或直接调用 `ResultSet.Row(i)` 自动将其展开为行内键值对。
