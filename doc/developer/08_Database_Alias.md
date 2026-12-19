# 逻辑库、别名与重命名

## 逻辑库管理

逻辑库（Database）用于在同一个客户端实例内隔离同名集合：
- 默认逻辑库为 `default`，直接映射到连接配置 `ClientConfig.Schema` 指定的 SQL Schema（DSN 中的 `dbname` 始终表示底层的物理 openGauss 数据库）。
- 创建新的逻辑库时，SDK 会自动分配独立的专用 SQL Schema，不接管外部已有的普通 Schema。

```go
if err := client.CreateDatabase(ctx, milvusclient.NewCreateDatabaseOption("catalog")); err != nil {
	return err
}
if err := client.UseDatabase(ctx, milvusclient.NewUseDatabaseOption("catalog")); err != nil {
	return err
}
names, err := client.ListDatabase(ctx, milvusclient.NewListDatabaseOption())
if err != nil {
	return err
}
database, err := client.DescribeDatabase(ctx, milvusclient.NewDescribeDatabaseOption("catalog"))
if err != nil {
	return err
}
_ = names
_ = database.Name
```

### 切库与删库规则
- **切库并发协调（`UseDatabase`）**：切库时会等待本客户端当前在途请求完成后，再验证目标库是否存在并切换后续请求路由。若等待被取消、目标不存在或权限不足，**客户端会保留原逻辑库不变**（多个 `Client` 实例的当前库相互独立）。
以下删库代码是独立清理片段，仅用于本次新建的专用测试逻辑库 `catalog`，执行前应确保创建前名字未占用并确认资源归属，不能删除已有业务库。

- **删除逻辑库（`DropDatabase`）**：`default` 不可删除；删除前须先清空或删除库内全部集合并切至其他库（删除不存在的逻辑库幂等成功）：

```go
if err := client.UseDatabase(ctx, milvusclient.NewUseDatabaseOption("default")); err != nil {
	return err
}
if err := client.DropDatabase(ctx, milvusclient.NewDropDatabaseOption("catalog")); err != nil {
	return err
}
```

> **支持边界**：`ListDatabase` 为单数方法名；`DescribeDatabase` 返回官方 `*entity.Database`（属性列表为空）。暂不支持数据库自定义属性与 `namespace` 参数。

## 集合别名与重命名

别名与集合共享当前逻辑库内的命名空间，读写及索引/加载操作均可直接传入别名。假定集合 `items` 与 `items_next` 已存在：

```go
if err := client.CreateAlias(ctx, milvusclient.NewCreateAliasOption("items", "current")); err != nil {
	return err
}
alias, err := client.DescribeAlias(ctx, milvusclient.NewDescribeAliasOption("current"))
if err != nil {
	return err
}
_ = alias.CollectionName

if err := client.AlterAlias(ctx, milvusclient.NewAlterAliasOption("current", "items_next")); err != nil {
	return err
}
aliases, err := client.ListAliases(ctx, milvusclient.NewListAliasesOption("items_next"))
if err != nil {
	return err
}
_ = aliases

if err := client.RenameCollection(ctx, milvusclient.NewRenameCollectionOption("items_next", "items_v2")); err != nil {
	return err
}
if err := client.DropAlias(ctx, milvusclient.NewDropAliasOption("current")); err != nil {
	return err
}
```

- **别名约束**：别名只能指向实际集合，不能指向另一个别名；删除别名只移除映射关系，保留原集合数据（删除不存在的别名幂等成功）。
- 集合仍有关联别名时，`DropCollection` 返回 `ErrConflict`。请先逐一调用 `DropAlias` 解除所有别名，再用集合名删除集合。直接向 `DropCollection` 传入别名会返回 `ErrInvalidArgument`。
- **重命名（`RenameCollection`）**：仅在当前逻辑库内变更集合名，完整保留数据、字段 ID、索引及已有别名指向；`ListCollections` 仅返回实际集合名称。
- **错误类别**：名称冲突返回 `ErrConflict`，集合或目标不存在返回 `ErrNotFound`。
