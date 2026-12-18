# Milvus Go 兼容 SDK 架构设计

> 本文档面向 SDK 维护者与源码贡献者，说明 openGauss Milvus Go 兼容 SDK 的模块分层、数据模型、事务与并发控制及各核心能力的设计取舍。日常接口使用请参考 [开发者指南](../developer/01_QuickStart.md)。

## 1. 概述

本 SDK 允许使用 Milvus Go SDK v3.0.0 接口语义的应用直接连接 openGauss，保留官方 `entity`、`column`、`index` 与 Options 构造体系，并将连接配置与后端执行映射为 openGauss SQL 操作。

- **适用模块**：`gitcode.com/opengauss/openGauss-milvus-go-sdk`（Go 1.24.9+）
- **接口基线**：`github.com/milvus-io/milvus/client/v3 v3.0.0`
- **驱动关系**：独立仓库维护 `go.mod`，与上游 `openGauss-connector-go-pq` 的 Go 1.13 声明相互独立；直接复用上游 `gitcode.com/opengauss/openGauss-connector-go-pq` 提供的连接、TLS、认证、取消与错误处理能力，不维护内部驱动副本。

## 2. 核心组件与职责

| 组件 | 核心职责 |
| --- | --- |
| 客户端门面 | 接收官方 Options，校验生命周期与支持范围，传播 `context`，调度领域操作。 |
| 连接执行器 | 基于 `database/sql` 管理独立 SQL 连接池、事务边界、请求取消与优雅关闭。 |
| 集合目录 | 持久化 Schema 协议字节、逻辑索引、加载状态与物理表身份，提供事务内元数据。 |
| 请求与数据转换 | 解析官方 protobuf 请求，校验类型、维度与约束，执行参数绑定与列构造。 |
| 查询与搜索引擎 | 将 Query、Get、Search、HybridSearch、BM25 与迭代器翻译为事务化 SQL 执行。 |
| 错误与结果适配 | 映射统一错误类别（保留底层 `SQLSTATE`），封装 `ResultSet` 以补全行视图与主键解码。 |

## 3. 核心设计决策

### 3.1 客户端门面
- 客户端采用独立结构体组合官方 Options 与结果类型，不嵌入未初始化的官方 `Client`。
- 所有公开入口接收 `context.Context`，在借用连接前检查预取消或关闭状态。
- 不支持的操作与 gRPC `CallOption` 显式返回 `ErrUnsupported`；未支持或未知的有效 protobuf 请求字段直接拒绝，避免静默忽略请求语义。

### 3.2 连接执行器与并发控制
- 每次调用 `New` 创建独立的 `sql.DB` 主连接池及用于长游标的 `cursorDB` 连接池，并在初始化阶段执行 `PingContext` 连通性验证。
- 明确区分 DSN 中的物理数据库（`dbname`）与 SDK 的逻辑命名空间（`ClientConfig.Schema` / 逻辑库）。
- 多语句操作使用 `BeginTx`/`Commit`/`Rollback` 保障原子性，已发出的写入失败不自动重放。
- 通过读写门闩协调 `Close` 与在途请求：`Close` 阻止新请求并等待在途操作排空，重复调用幂等。

### 3.3 集合目录与并发一致性
- 目录存放于用户指定的专用 SQL Schema 中，逻辑集合名作为数据字段保存，物理表使用系统生成的唯一标识（`_og_data_<uuid>`），避免重命名或别名切换时移动物理数据。
- 所有领域操作在事务内读取并锁定目录行，避免跨客户端本地缓存失效问题。
- 物理表内使用 `_og_row_id`（`BIGSERIAL`）与 `_og_deleted`（`BOOLEAN`）实现多版本与逻辑删除：业务主键允许重复，普通 Query 与 Search 按主键合并有效版本。

### 3.4 请求校验与 SQL 安全
- 写入前整批校验字段维度、数值有限性、整数位宽与 VARCHAR UTF-8 字节长度。
- 所有表名、列名、Schema 名经驱动标识符引用，字符串、数值、过滤模板值及 JSON 路径键均走参数绑定，杜绝 SQL 拼接注入。
- AutoID 使用独立集合序列并在事务提交后回填主键；若写回结构体因类型不匹配失败，返回包含已提交标志的错误并保留 `InsertResult.IDs`，防止业务侧盲目重放造成重复写入。

### 3.5 结果与错误体系
- 直接复用 `InsertResult`、`DeleteResult`、`UpsertResult`、`DataSet` 与 `entity.Collection`。
- 由于官方 `ResultSet.sch` 为私有字段，本 SDK 对外提供内嵌 `official.ResultSet` 的兼容包装类型 `ResultSet`，补充 `Unmarshal`、`Slice` 与行级视图 `Row(index)`。
- 统一暴露 `ErrUnsupported`、`ErrInvalidArgument`、`ErrClosed`、`ErrNotFound`、`ErrConflict`、`ErrPermissionDenied`、`ErrDatabase`、`ErrCommitUnknown`、`ErrAnalyzeOutcomeUnknown` 等错误类别，并通过 `*milvusclient.Error` 支持 `errors.As` 读取 `Op`、`Stage`、`Kind`、`SQLState()`、`ConnectionLost`、`TimedOut` 与脱敏诊断 `Diagnostic`。

## 4. 数据模型

目录表位于专用 SQL Schema 中，表结构与对象约束如下：

```sql
CREATE TABLE collections (
    name TEXT PRIMARY KEY,
    physical_name TEXT NOT NULL UNIQUE,
    schema_data BYTEA NOT NULL,
    loaded BOOLEAN NOT NULL DEFAULT FALSE,
    indexes TEXT NOT NULL DEFAULT '{}',
    consistency_level INTEGER NOT NULL DEFAULT 2
);
```

- 物理表包含内部行标识列 `_og_row_id`、逻辑删除标记 `_og_deleted`、分区列 `_og_partition`、可选动态字段列 `_og_dynamic` 及各声明业务列。
- 目录记录与物理表在同一事务内创建与销毁，建表时写入轻量受管注释，并在多阶段建表与 `AnalyzeCollection` 中校验物理表 OID，防止并发误操作。

| 对象 | 核心字段与约束 | 生命周期 |
| --- | --- | --- |
| `ClientConfig` | `DSN` 必填；`Schema` 为专用命名空间；连接池参数非负、`UpsertFillfactor` 范围 `50～100` | `New` 校验，持有至 `Close` |
| `collection` | `name` 逻辑名非空；`physical_name` 唯一；`schema_data` 为官方 Schema protobuf | 与物理表同事务 |
| `ResultSet` | `ResultCount`、`IDs`、`Fields`、`Scores`、`Err`；每次调用独立分配 | 调用返回即独立 |

## 5. 系统上下文与核心交互

```mermaid
flowchart LR
    Business[Go 业务应用] -->|Options / context| Client[客户端门面]
    Official[官方 v3 类型库] -->|Schema / column / Options| Client
    Client --> Convert[请求与数据转换]
    Client --> Query[查询与搜索引擎]
    Query --> Catalog[集合目录]
    Convert --> Execute[连接执行器]
    Catalog --> Execute
    Query --> Execute
    Execute -->|openGauss SQL 协议| DB[(openGauss)]
    Client --> Result[错误与结果适配]
```

### 批量写入流程

```mermaid
sequenceDiagram
    participant B as Go 业务
    participant C as 客户端门面
    participant E as 连接执行器
    participant D as openGauss
    B->>C: Insert(ctx, option)
    C->>E: BeginTx(ctx)
    E->>D: 读取并锁定集合目录
    C->>C: InsertRequest 与整批校验
    alt 参数或数据非法
        C->>E: Rollback
        C-->>B: ErrInvalidArgument / ErrUnsupported
    else 校验通过
        E->>D: 多行参数化 INSERT 批量写入
        E->>D: Commit
        C-->>B: InsertResult 与主键列表
    end
```

## 6. 核心子系统实现设计

### 6.1 逻辑库与路由隔离
- `Client` 固定初始化时的 `baseSchema` 作为根命名空间，逻辑库注册表映射逻辑库名与随机生成的 SQL Schema（`default` 固定映射至 `baseSchema`）。
- 切换逻辑库通过可取消读写路由门协调：排队切库期间阻塞新读请求、等待已有请求完成，待目标库校验通过后原子发布新路由；切库失败保持原路由不变。
- 别名通过外键绑定集合的 `collection_physical`，重命名集合时仅更新目录名与 `Schema.Name`，不移动底层物理表。

### 6.2 分区、写入与过滤编译
- **分区管理**：物理表使用 `_og_partition` 列标识所属分区（默认 `_default`），分区加载状态持久化于分区目录表。写入与部分更新限单分区，读取基于已加载分区范围生成谓词。
- **批量写入策略**：统一使用多行参数化 `INSERT` 分批写入（按扩展协议 65535 参数上限自动切分批次，A 兼容模式下完整保留空字符串 `""`），暂不支持 `COPY BINARY`。
- **过滤编译器**：`internal/filter` 采用词法分析、Pratt 优先级语法树与有类型 SQL 编译器，统一处理标量运算、JSON 路径提取、ARRAY 包含与长度检查及模板参数绑定。

### 6.3 向量编码与距离算子映射
- **低精度向量（FP16 / BF16）**：在数据库中以扩展后的 `float32` 存入 `pg_catalog.vector`，Schema 保留原始逻辑类型，读写阶段严格校验 16 位精确恢复与有限性。
- **二进制向量（BinaryVector）**：以固定位宽 `pg_catalog.bit(dim)` 存储（MSB-first），分别映射 `<~>`（HAMMING）与 `<%>`（JACCARD，全零向量通过 `CASE` 规范为距离 `0`）。
- **稀疏向量（SparseVector）**：以 `pg_catalog.sparsevec(dim)` 存储（零基坐标转一基文本），默认持久化容量 `1000000000`，使用负内积算子 `<#>` 取负排序。
- **距离排序统一**：SQL 算子距离按原始值升序以支持物理索引扫描（L2 取平方、IP 取反、COSINE 转为 `1 - distance`），返回前再还原为 Milvus 逻辑分数方向。

### 6.4 物理 ANN 索引与事务设置
- `HNSW`、`IVF_FLAT`、`BIN_IVF_FLAT` 及相应 `AUTOINDEX` 在 `pg_catalog` 校验访问方法与算子类后创建真实物理索引，并将物理索引名派生绑定至集合身份。
- 搜索参数 `ef` 与 `nprobe` 通过事务级 `SET LOCAL` 设置，事务结束自动复位，避免跨请求污染连接池。
- `CreateCollection` 附带索引与快速加载时，按“预检 → 基础表与目录事务 → 逐个创建索引 → 加载”分步提交，每步校验物理表 OID 防止并发篡改。

### 6.5 BM25 全文语料与多路融合
- **BM25 原生语料**：为包含合法 BM25 Function 的集合维护独立语料表（保存未逻辑删除的非 NULL 源文本）与原生 `bm25` 索引，使用 `<&>` 计算相关性；源表写入、更新、删除及删分区均在同一事务内持有源表写锁并同步更新语料。
- **多路融合（HybridSearch）**：外层与全部子路在同一 `Repeatable Read` 事务内执行，各路复原局部参数后将候选集交由纯 Go RRF / Weighted 排序层融合，最后按选中主键回表投影最新有效行。

### 6.6 迭代器设计
- **QueryIterator**：`1～16384` 总量在构造事务内读取为内存固定快照；`Unlimited (-1)` 启动独立 `cursorDB` 会话上的只读游标；`0` 或超过 `16384` 的显式总量返回 `ErrInvalidArgument`。
- **SearchIterator**：仅接收单查询向量与 `1～16384` 总量，在构造事务内执行一次有序去重检索并将固定结果切页为独立 `ResultSet` 内存快照交付。

### 6.7 质量与安全基线
- **可靠性**：整批校验前置、全事务原子执行、无业务级自动重放、`Close` 有界排空。
- **安全性**：认证与 TLS 由底层驱动承接，所有用户输入走参数绑定，错误文本与日志屏蔽 DSN 密码及敏感行数据。
- **集成验证**：通过环境变量注入独立测试库 DSN 与专用测试 Schema 执行完整单元测试、集成回归及双后端基准对比。

## 7. 技术选型与取舍

| 选型维度 | 设计选择与理由 |
| --- | --- |
| **接口复用策略** | 复用官方 v3 公开 Options、Schema 与列对象，搭配独立 SQL 客户端门面；避免维护官方私有 gRPC Client 的 fork。 |
| **连接池实现** | 基于标准库 `database/sql` 管理池与生命周期，直接复用已发布 openGauss Go 驱动的 TLS、认证、配置与上下文取消能力，无需额外维护内部协议扩展。 |
| **存储兼容边界** | 与 Python/Java 兼容 SDK 的内部表结构相互独立；不支持的旧存储布局或缺失元数据会直接明确拒绝，运维入口收敛为 `AnalyzeCollection` 与 `UpgradeSparseField`。 |
