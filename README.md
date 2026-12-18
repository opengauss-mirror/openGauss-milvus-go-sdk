# openGauss Milvus Go 兼容 SDK

> **仓库迁入进度**：当前为 PR1（项目骨架、MulanPSL-2.0 开源合规与完整架构/开发者文档）。核心底座与资源管理（PR2）、过滤与读写检索/BM25/混合重排/迭代器（PR3）、实库集成测试与可运行示例（PR4）将按序合入。

本模块为独立的 Go SDK，复用官方 Milvus Go SDK v3.0.0 的公开类型与 Options 接口，底层通过 openGauss 数据库执行向量存储、索引与检索操作。支持范围以[公开兼容清单](doc/developer/00_Supported_API.md)为准。

## 环境与构建

- **Go 版本要求**：Go 1.24.9 及以上

当前 PR1 阶段可从仓库根目录直接运行骨架静态检查与冒烟单元测试：

```sh
go vet ./...
go test ./...
```

可选竞态检查：`go test -race ./...`。须在 Go Race Detector 支持的 OS/架构组合上运行（例如 Linux/amd64、macOS/arm64 或 Windows/amd64），启用 CGO（`CGO_ENABLED=1`），非 macOS 系统还须安装 C 编译器；Windows/amd64 要求编译器包含 MinGW-w64 v8 或更新的运行库。具体支持范围与工具链要求见 [Go Race Detector](https://go.dev/doc/articles/race_detector#requirements)。

> 待 PR4 迁入 openGauss 实库集成测试套件后，可通过独立测试账号与专用 Schema（请勿指向生产 Schema）运行实库回归：
> `OPENGAUSS_DSN='...' OPENGAUSS_SCHEMA='milvus_go_test' go test -race -tags integration ./...`
>
> 为避免口令长期残留在 Go 字符串内存中，请勿将密码写进 DSN，改用 `.pgpass` 口令文件（详见[避免在 DSN 中写入口令](doc/developer/02_Connection.md#避免在-dsn-中写入口令)）。

## 文档导航

### 入门与核心用法
- [快速开始与迁移指南](doc/developer/01_QuickStart.md)
- [公开兼容 API 清单](doc/developer/00_Supported_API.md)
- [连接与资源管理](doc/developer/02_Connection.md)
- [集合、Schema 与运维管理](doc/developer/03_Collections.md)
- [写入、读取与向量搜索](doc/developer/04_Data_Query_Search.md)
- [数据类型、空值与动态字段](doc/developer/05_Types.md)
- [过滤条件、模板与计数](doc/developer/06_Filter.md)
- [删除、更新与清空](doc/developer/07_Mutations.md)

### 命名空间与集合演进
- [逻辑库、别名与重命名](doc/developer/08_Database_Alias.md)
- [已有集合的字段变更](doc/developer/09_Field_Management.md)
- [分区读写与部分加载](doc/developer/10_Partitions.md)

### 向量类型与索引调优
- [FP16 与 BF16 低精度向量](doc/developer/11_Low_Precision_Vectors.md)
- [二进制向量与位距离](doc/developer/12_Binary_Vectors.md)
- [稀疏向量与内积检索](doc/developer/13_SparseVectors.md)
- [ANN 索引与搜索参数](doc/developer/14_ANN_Indexes.md)
- [快速创建集合与附加索引](doc/developer/15_Fast_Create.md)

### 进阶检索能力
- [范围搜索与分组搜索](doc/developer/16_Range_And_Group.md)
- [分批查询 QueryIterator](doc/developer/17_Query_Iterator.md)
- [分批搜索 SearchIterator](doc/developer/18_Search_Iterator.md)
- [多路融合 HybridSearch](doc/developer/19_Hybrid_Search.md)
- [BM25 全文检索](doc/developer/20_BM25.md)

### 架构参考（面向源码贡献者）
- [SDK 架构设计说明](doc/design/01_Architecture.md)

## 版本与兼容性说明

- 本 SDK 目前处于开发阶段，尚未发布独立版本 tag；其模块路径（`gitcode.com/opengauss/openGauss-milvus-go-sdk`）与 Go 版本要求独立于 openGauss Go 驱动仓库。
- 接口设计对齐官方 `github.com/milvus-io/milvus/client/v3 v3.0.0`。旧版 `milvus-sdk-go/v2` 的多参数接口与 v3 差异较大，迁移时需调整对应调用方式。
- 底层直接依赖已发布的 `gitcode.com/opengauss/openGauss-connector-go-pq` 驱动，无需额外替换上游驱动模块。
- Go 侧批量写入（`Insert` / `Upsert`）统一使用多行参数化 `INSERT` 在同一事务内分批执行，暂不支持 `COPY BINARY`。

## 开源许可证与第三方声明

- 本仓库源码遵循 [MulanPSL-2.0](LICENSE)（木兰宽松许可证，第 2 版）。
- 第三方开源组件清单及各自许可证说明详见 [NOTICE](NOTICE)。
