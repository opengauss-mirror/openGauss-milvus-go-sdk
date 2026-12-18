# 分区读写与部分加载

分区用于在集合内部隔离读写范围。每个新建集合默认自带 `_default` 分区；写入时未指定分区默认进入 `_default`，未知分区不会自动创建。通过集合别名操作时，分区范围与原集合保持一致。

## 基本用法

以下示例假定集合 `items` 已创建并建立向量索引。`demo_partition` 为本次专用测试分区名，执行前须由调用方确保该名字未被使用（包括并发使用）；如已占用，请换一个未占用的名字并同步替换下文全部引用：

```go
// 1. 创建分区并写入数据
if err := client.CreatePartition(ctx, milvusclient.NewCreatePartitionOption("items", "demo_partition")); err != nil {
	return err
}
if _, err := client.Insert(ctx, milvusclient.NewRowBasedInsertOption("items",
	map[string]any{"id": int64(101), "label": "part-one", "vector": []float32{1, 0}},
).WithPartition("demo_partition")); err != nil {
	return err
}

// 2. 仅加载指定分区并查询
task, err := client.LoadPartitions(ctx, milvusclient.NewLoadPartitionsOption("items", "demo_partition"))
if err != nil {
	return err
}
if err = task.Await(ctx); err != nil {
	return err
}

rows, err := client.Query(ctx, milvusclient.NewQueryOption("items").
	WithPartitions("demo_partition").
	WithOutputFields("id", "label"))
if err != nil {
	return err
}
_ = rows

parts, err := client.ListPartitions(ctx, milvusclient.NewListPartitionOption("items"))
if err != nil {
	return err
}
_ = parts
```

> **参数命名差异**：写入与删除接口（`Insert`、`Upsert`、`Delete`）使用单数 `WithPartition("demo_partition")`；读取与搜索接口（`Query`、`Get`、`Search`）使用复数 `WithPartitions("demo_partition", ...)`。

## 加载、读写与统计规则

- **部分加载与读取准入**：
  - 未指定分区读取时，仅访问当前已加载的分区；显式指定了不存在或未加载的分区会报错拒绝。
  - `LoadCollection` 会开放集合下所有现有分区；`ReleaseCollection` 会关闭全部分区。集合已有任一已加载分区时，新建分区也会开放读取；集合全部释放后，新建分区处于未加载状态。
  - `LoadPartitions` 仅支持默认/单副本模式，不支持资源组或选择性字段加载；`GetLoadState(ctx, NewGetLoadStateOption("items", "demo_partition"))` 可查询指定分区或整表的读取准入状态。
- **写入、更新与删除范围**：
  - `Insert` 与 `Upsert` 省略分区时仅作用于 `_default`；指定分区时仅读写及更新该分区内的记录，不影响其他分区同主键数据。
  - `Delete` 省略分区时作用于全部分区；指定分区时仅筛选并删除该分区下的匹配主键。写入和删除不要求分区预先加载。
- **统计与幂等性**：
  - 重复创建已有分区或删除不存在的分区均幂等成功。
  - `GetPartitionStats` 返回的 `row_count` 为该分区的物理行数（包含历史未清理版本）。

## 释放与删除分区

以下清理片段须单独执行，**仅释放并删除本次新建的专用测试分区**。`CreatePartition` 对同名分区幂等成功，不能将创建成功作为分区归属证明；须事先确认名字未占用，避免删除已有业务数据。默认分区 `_default` 不可删除；删除其他已加载分区前须先调用 `ReleasePartitions`：

```go
if err := client.ReleasePartitions(ctx, milvusclient.NewReleasePartitionsOptions("items", "demo_partition")); err != nil {
	return err
}
if err := client.DropPartition(ctx, milvusclient.NewDropPartitionOption("items", "demo_partition")); err != nil {
	return err
}
```

> 删除分区的操作与数据清理在同一事务内完成。若需一次性清空所有分区数据并保留分区与索引定义，请使用 `TruncateCollection`。
