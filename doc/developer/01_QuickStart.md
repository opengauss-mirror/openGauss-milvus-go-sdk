# 快速开始与迁移指南

> **当前 PR1 阶段说明**：本批 PR 仅交付 Go 模块骨架（`go.mod`、`milvusclient` 包骨架与冒烟单测）和架构/开发文档。下文的客户端接入代码与 `examples/basic` 示例需待 PR2～PR4 对应实现与示例目录合入后再运行。
>
> 当前阶段可直接从仓库根目录运行的骨架校验命令：
> ```sh
> go vet ./...
> go test ./...
> ```
>
> 可选竞态检查为 `go test -race ./...`：需在支持的平台上运行（如 Linux/amd64、macOS/arm64、Windows/amd64），启用 CGO（`CGO_ENABLED=1`），非 macOS 系统还须安装 C 编译器；Windows/amd64 要求编译器包含 MinGW-w64 v8 或更新的运行库。详见 [Go Race Detector](https://go.dev/doc/articles/race_detector#requirements)。

本指南演示通过 openGauss Milvus Go 兼容 SDK 连接 openGauss 数据库，完成集合创建、索引构建、数据写入、向量检索与资源释放的目标用法，并说明从官方 Milvus Go SDK 迁移时的改动要点。

## 环境准备与运行完整示例（待 PR4 迁入示例目录后启用）

确保已安装 **Go 1.24.9 及以上**，并准备好可访问的 openGauss 数据库与专用测试 Schema（待 PR2～PR4 业务实现与 `examples/basic` 示例合入后执行）：

```sh
export OPENGAUSS_DSN='host=127.0.0.1 port=5432 dbname=postgres user=sdk_test sslmode=verify-full'
export OPENGAUSS_SCHEMA='milvus_go_example'
go run ./examples/basic
```

> 完整示例源码位于 `examples/basic/main.go` 与 `examples/basic/connect.go`。`OPENGAUSS_DSN` 中包含物理库、端口、认证及 TLS 配置，建议通过环境变量或安全配置注入。

## 示例结构与通用调用约定

完整可运行示例（`examples/basic/main.go`，随 PR4 示例工程迁入） 是连接、建集合、索引、加载、写入、读取、搜索与清理的统一入口；连接配置（`examples/basic/connect.go`，随 PR4 示例工程迁入） 从上述环境变量读取 DSN 与 Schema。示例逐一执行 L2、IP、COSINE，输出主键、查询行和搜索分数，并核对索引、加载状态及物理行数。

- 使用独立测试账号及专用 Schema；示例创建 go_business_L2、go_business_IP、go_business_COSINE，仅在创建成功后登记删除操作。不要预先删除同名集合以绕过冲突。
- 每次业务操作传入带期限的 ctx。CreateIndex、LoadCollection、RefreshLoad、Flush 返回任务时，先检查调用错误，再执行 task.Await(ctx) 并检查错误。
- 自定义 Schema 的集合在建索引后显式加载，随后执行读取和搜索；快速创建的自动加载规则见[快速创建指南](15_Fast_Create.md)。
- 集合清理及连接关闭使用独立于已取消业务请求的上下文。生产程序应检查清理错误并按需要设置独立期限，关闭语义见[连接指南](02_Connection.md)。

后续功能章节均为增量片段：复用示例中的 client、ctx 与错误处理，把集合名、Schema、索引或请求替换为该章定义；片段放在返回 error 的函数中。未展示的连接和清理仍按本节执行；片段中出现的任务调用须完整保留错误检查和等待步骤。

## 索引与加载任务等待

以下示例待 PR2～PR3 对应实现合入后运行，假定已连接客户端且集合 `items` 已创建，包含稠密向量字段 `vector`。代码放在返回 `error` 的函数中，使用 `context`、`time` 标准库、本 SDK 的 `milvusclient` 包及官方 `github.com/milvus-io/milvus/client/v3/entity`、`github.com/milvus-io/milvus/client/v3/index` 包。

```go
ctx, cancel := context.WithTimeout(parentCtx, 30*time.Second)
defer cancel()

indexTask, err := client.CreateIndex(ctx, milvusclient.NewCreateIndexOption(
	"items", "vector", index.NewFlatIndex(entity.L2)))
if err != nil {
	return err
}
if err := indexTask.Await(ctx); err != nil {
	return err
}

loadTask, err := client.LoadCollection(ctx, milvusclient.NewLoadCollectionOption("items"))
if err != nil {
	return err
}
if err := loadTask.Await(ctx); err != nil {
	return err
}
```

`parentCtx` 为调用方上下文；这里派生的 30 秒期限覆盖建索引、等待、加载和等待全过程。其他章节替换集合名、向量字段和索引定义后，仍须逐步检查调用与 `Await(ctx)` 的错误。

## 从官方 Milvus Go SDK 迁移

### 1. 从官方 v3 迁移

业务代码继续复用官方 `entity`、`column` 和 `index` 包，通常只需调整客户端包导入路径与连接初始化方式：

原官方 v3 代码：

```go
import "github.com/milvus-io/milvus/client/v3/milvusclient"

client, err := milvusclient.New(ctx, &milvusclient.ClientConfig{Address: address})
if err != nil {
	return err
}
_ = client // 按业务需要使用，并在结束时检查 Close(ctx) 的错误
```

替换为本 SDK：

```go
import "gitcode.com/opengauss/openGauss-milvus-go-sdk/milvusclient"

client, err := milvusclient.New(ctx, &milvusclient.ClientConfig{
	DSN:          dsn,
	Schema:       "milvus_go",
	MaxOpenConns: 4,
	MaxIdleConns: 4,
})
if err != nil {
	return err
}
_ = client // 按业务需要使用，并在结束时检查 Close(ctx) 的错误
```

迁移时还需注意以下几点：
- **类型签名适配**：如业务代码显式声明了官方包路径下的 `ResultSet`、`[]ResultSet`、`QueryIterator`、`SearchIterator` 或任务类型（例如作为函数参数或接口返回值），请将对应包引用切换为本 SDK 的 `milvusclient`。使用 `:=` 自动类型推导与常规字段访问（`IDs`、`Fields`、`Scores`、`GetColumn`、`Len`、`Unmarshal`、`Slice`）的代码无需改动。
- **元数据目录独立**：Go、Java、Python 三个兼容 SDK 的内部集合目录格式各自独立，通过 Go SDK 创建的集合与数据不会直接共享给 Java 或 Python SDK。

### 2. 从旧版 `milvus-sdk-go/v2` 迁移

旧版 `github.com/milvus-io/milvus-sdk-go/v2` 的客户端构造、关闭方法、多参数 `Search` 及列类型包与 v3 不同，迁移时需先对照官方 v3 接口规范更新调用方式。全部已支持方法与边界请参考 [公开兼容清单](00_Supported_API.md)。
