# 过滤条件、模板与计数

`Query`、`Get`、`Search` 与 `Delete` 共用同一套类型化过滤表达式编译器，所有字段名均按集合 Schema 校验，字符串、数值、模板参数及 JSON 路径键均通过参数安全绑定，避免 SQL 注入风险。

## 基本用法与计数

```go
// 带模板参数的条件查询
rows, err := client.Query(ctx, milvusclient.NewQueryOption("items").
	WithFilter("age >= {minimum} and id in {keys}").
	WithTemplateParam("minimum", int64(20)).
	WithTemplateParam("keys", []int64{1, 2, 3}).
	WithOutputFields("id", "label").
	WithLimit(100))
if err != nil {
	return err
}
_ = rows // 在此处理条件查询结果
```

以下为独立的计数示例：

```go
// 独立 count(*) 统计
count, err := client.Query(ctx, milvusclient.NewQueryOption("items").
	WithFilter("age >= 20").
	WithOutputFields("count(*)"))
if err != nil {
	return err
}
_ = count // 返回包含 count(*) 列的 ResultSet
```

- `count(*)` 须单独作为唯一输出字段，且不能与 `limit`/`offset` 分页同时使用；它返回单行 `INT64` 列（统计匹配的物理版本数，含未清理的重复主键历史版本）。
- 普通 `Query` 则先按过滤条件匹配，再按主键保留最新一条匹配记录（默认最多返回 `16384` 行）。

## 支持的过滤语法

| 语法类别 | 示例 |
| --- | --- |
| 比较、布尔与括号 | `age >= 20 and (active == true or id in [1, 2])`、`not (...)`、`&&`、`\|\|` |
| 数值算术运算 | `age + 5 >= 30`、`age / 4 == 7`、`age % 20 == 0` |
| 列表与模糊匹配 | `id not in [1, 2]`、`label like "中文%"` |
| 空值检查 | `age is null`、`payload["state"] is not null` |
| JSON 路径访问 | `payload["nested"]["value"] >= 3`、`payload["items"][0] == 1` |
| JSON 键存在性检查 | `EXISTS payload["state"]`、`NOT EXISTS color` |
| ARRAY 下标访问 | `numbers[0] == 1`、`tags[0] like "中%"` |
| JSON 包含函数 | `json_contains(payload["items"], [1, 2])`、`json_contains_all(...)`、`json_contains_any(...)` |
| ARRAY 包含与长度 | `array_contains(numbers, 2)`、`array_contains_all(...)`、`array_contains_any(...)`、`array_length(numbers) == 0` |
| 动态字段过滤 | 开启动态字段后，可直接使用 `color == "red"` 或动态 JSON 路径 |

## 语义与边界说明

### 1. 算术与精度规则
- 整数除法向零截断；`FLOAT` 字段过滤按单精度比较；`JSON` 数值保持十进制精度。
- `json_contains*` / `array_contains*` 按完整元素匹配，不支持嵌套子数组包含判断；遇到缺失路径、非数组或 `null` 时均不匹配（对其取反也不会变成匹配）。

### 2. 空值与存在性规则
- **存在性判断**：`EXISTS` 视显式 JSON `null` 为存在，路径缺失为不存在。
- **空值判断**：请统一使用 `is null` / `is not null`（对 JSON 路径会同时匹配路径缺失与 JSON `null`）；`== null` 与 `!= null` 会明确报错拒绝。

### 3. 模板参数与规模限制
- **模板参数**：使用 `WithTemplateParam` 传入标量或同类型切片；缺失模板、声明了未使用的模板或类型不匹配时会返回错误。
- **规模上限**：表达式最长 `65536` 字节、最大嵌套深度 `64`、绑定参数最多 `16384` 个；模板最多 `1024` 个，单个列表最多 `16384` 项，所有列表总元素数上限 `32768`。
- **暂不支持的语法**：二进制字段过滤、对象类型模板、计算下标或负数下标、JSON 字段直接算术运算、以及整列 `ARRAY` 的直接相等比较。
