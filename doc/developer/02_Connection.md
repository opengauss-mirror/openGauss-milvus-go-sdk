# 连接与资源管理

本 SDK 为每个客户端实例维护独立的 openGauss SQL 连接池，全部操作通过 `context.Context` 控制超时与取消，连接配置采用数据库 DSN 与专用 Schema。

连接、期限和关闭的完整示例见[快速开始](01_QuickStart.md)。按需要在 ClientConfig 中覆盖下列字段。

## 连接配置（`ClientConfig`）

### 基础连接与安全配置

| 字段 | 默认值与说明 |
| --- | --- |
| `DSN` | **必填**；openGauss Go 驱动连接字符串，支持 SHA256 认证、TLS 与多地址配置。 |
| `Schema` | 默认 `"milvus_go"`；独立于 DSN 中的物理数据库 `dbname`，请使用本 SDK 专用的 SQL Schema。 |
| `MaxOpenConns` | 默认 `16`；连接池最大打开连接数（正整数）。 |
| `MaxIdleConns` | 默认 `0`（不保留空闲连接）；范围 `0` ～ `MaxOpenConns`。高并发复用场景建议显式设置。 |
| `ConnMaxLifetime` | 默认 `0`（不限制连接存活时间）；不能为负数。 |
| `ConnectTimeout` | 默认 `10s`，覆盖网络建连与认证握手。多地址连接时，每次拨号和握手共用按剩余候选数均分的剩余时间；同时受调用 `New` 时传入的更短 `context` 期限约束。 |

> **安全与 TLS 建议**：TLS 参数直接由底层驱动处理，生产环境建议在 `DSN` 中显式配置 `sslmode=verify-full` 及受信证书，仅在隔离测试环境使用 `sslmode=disable`。请勿在代码或日志中明文保存数据库密码。

> **openGauss A 兼容模式会话配置**：当目标数据库为 openGauss 默认 A 兼容模式（`sql_compatibility = A`）时，SDK 会在每条新建 SQL 连接（含主池、扩容连接、游标池及分析连接）握手返回前自动在当前会话追加启用 `behavior_compat_options` 的 `accept_empty_str` 选项（保留其他已有选项），确保空字符串 `""` 在写入与查询路径中均不会转为 `NULL`。

#### 避免在 DSN 中写入口令

Go 语言的 `string` 不可修改，写在 `DSN` 中的口令用完后无法从内存清零。为降低口令泄露风险，建议不要把 `password` 写进 `DSN`，改用底层驱动支持的 `.pgpass` 口令文件。

**使用 `.pgpass` 口令文件**

当 `DSN`（及 `PGPASSWORD` 环境变量）未提供口令时，SDK 会通过底层驱动自动读取口令文件（Linux/macOS 默认路径为 `~/.pgpass`，也可通过 `PGPASSFILE` 环境变量或 `DSN` 中的 `passfile` 参数指定其他路径）。

口令文件每行采用 5 段格式，以 `#` 开头的行为注释，前 4 段均支持通配符 `*`（按从上到下第一条匹配项生效；字段内包含 `:` 或 `\` 时分别转义为 `\:` 和 `\\`）：

```text
host:port:database:user:password
```

**驱动限制**：`openGauss-connector-go-pq v1.0.9` 的 `pgpassfile/pgpass.go` 解析器会对整行执行 `strings.TrimSpace`，因此会截断密码末尾的空白字符。上游驱动修复前，请勿在 `.pgpass` 中使用末尾带空白字符的口令。

例如在可信目录中创建新的独立口令文件（例如 `/path/to/opengauss.pgpass`），在写入口令前通过子 shell 的 `umask 077` 将创建权限限制为 `0600`（仅属主可读写）。若目标文件已存在，须先确认属主并执行 `chmod 600 /path/to/opengauss.pgpass` 收紧权限，再写入口令；`umask` 不会收紧已有文件权限。下面用 `set -C` 防止意外覆盖已有文件：

以下命令使用交互式 Bash；口令通过终端无回显读取，不写入命令正文或 Shell 历史。先关闭子 shell 的命令追踪，写入时自动转义口令中的 `\` 和 `:`：

```bash
(
set +x
umask 077
set -C
trap 'unset pgpass_password pgpass_escaped' EXIT
IFS= read -r -s -p 'Database password: ' pgpass_password < /dev/tty || exit 1
printf '\n' > /dev/tty
pgpass_escaped=${pgpass_password//\\/\\\\}
pgpass_escaped=${pgpass_escaped//:/\\:}
printf 'db.example.internal:5432:app_db:app_user:%s\n' "$pgpass_escaped" > /path/to/opengauss.pgpass || exit 1
unset pgpass_password pgpass_escaped
) && export PGPASSFILE=/path/to/opengauss.pgpass
```

在 Go 代码中，`DSN` 不再填写 `password`，按正常方式初始化客户端即可：

```go
package main

import (
	"context"
	"log"
	"time"

	"gitcode.com/opengauss/openGauss-milvus-go-sdk/milvusclient"
)

func main() {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	// 运行前已通过 PGPASSFILE 指定 0600 权限的口令文件，DSN 中不写 password
	dsn := "host=db.example.internal port=5432 dbname=app_db user=app_user sslmode=verify-full sslrootcert=/path/to/ca.crt"
	client, err := milvusclient.New(ctx, &milvusclient.ClientConfig{
		DSN:    dsn,
		Schema: "milvus_go",
	})
	if err != nil {
		log.Fatal(err)
	}
	defer func() {
		closeCtx, stopClose := context.WithTimeout(context.Background(), 5*time.Second)
		defer stopClose()
		if err := client.Close(closeCtx); err != nil {
			log.Printf("close client: %v", err)
		}
	}()
}
```

> 使用 Unix 域套接字连接时，口令文件中的 `host` 字段须填写 `localhost`。此外，当前驱动在多主机 `DSN` 下仅按首地址匹配口令文件，不支持为多个主机分别配置不同口令。

### 高级写入调优配置

Go SDK 的批量 `Insert`/`Upsert` 统一使用多行参数化 `INSERT` 分批写入，暂不支持 `COPY BINARY`。可通过以下可选 `*int` 字段（未设置即 `nil` 时采用默认值）配置新建集合的表存储填充因子：

| 字段 | 默认值与说明 |
| --- | --- |
| `UpsertFillfactor` | 默认 `100`，支持范围 `50～100`；仅对配置后新建的集合生效（通过建表 `WITH (fillfactor = ...)` 下发）。 |

## 超时、取消、关闭与错误处理

- **请求超时与取消**：每次业务调用均绑定传入的 `context.Context`。若在 SQL 执行过程中触发取消或超时，SDK 保证及时终止当前物理连接并释放本地连接资源。服务端独立取消请求由固定驱动 openGauss-connector-go-pq v1.0.9 在其支持的路径上尽力发送；开启 TLS 或事务尚在启动阶段时，可能无法发出独立取消报文，服务端操作可能继续运行一段时间。已发出的业务写入不会自动重放，无法确认提交结果时仍明确提示结果未知。
- **优雅关闭 `Close(ctx)`**：阻止接收新请求，并等待在途请求完成后关闭连接池；重复调用安全幂等。若传入的 `ctx` 超时，函数返回超时错误并在后台继续释放资源，之后可再次调用 `Close` 等待完成。
- **错误识别**：
  - 使用 `errors.Is` 判断标准化错误类别：`ErrClosed`（客户端已关闭）、`ErrInvalidArgument`（参数非法）、`ErrUnsupported`（不支持的能力）、`ErrNotFound`（对象不存在）、`ErrConflict`（状态/名称冲突）、`ErrPermissionDenied`（权限不足或只读事务拒写）、`ErrDatabase`（数据库错误）。
  - 数据库及连接层错误统一包装为 `*milvusclient.Error`，可通过 `errors.As` 读取 `Op`、`Stage`（`connect`/`execute`/`commit`/`analyze`）、`Kind`、`SQLState()`、`ConnectionLost`、`TimedOut` 与脱敏诊断 `Diagnostic`，明确区分认证失败（`28*`）、建连超时、拒绝连接、执行超时、查询取消（`57014`）、锁不可用（`55P03`）与执行中断连；主错误消息与诊断文本均已脱敏，不会暴露口令、`DSN`、主机端口、用户名或业务行数据。
  - 若写入遇到 `errors.Is(err, milvusclient.ErrCommitUnknown)`，表示服务端可能已提交或回滚，请先查询核对数据库状态后再决定后续操作，切勿直接重放。
- **连接池监控**：调用 `client.Stats()` 可获取底层 `database/sql.DBStats`（当前连接数、池等待次数与累计等待耗时）。
