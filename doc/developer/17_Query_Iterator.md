# 分批查询 QueryIterator

`QueryIterator` 按 `INT64` 或 `VARCHAR` 主键升序分批读取集合数据，支持字段投影、过滤条件、可空列与已加载分区筛选。

## 基本用法

以下示例假定集合 `items` 已创建并加载（包含 `INT64` 主键 `id`、`VARCHAR` `label` 及可空 `INT64` `optional`）：

```go
package guide

import (
	"context"
	"errors"
	"fmt"
	"io"
	"time"

	"gitcode.com/opengauss/openGauss-milvus-go-sdk/milvusclient"
)

func ReadItems(ctx context.Context, client *milvusclient.Client) (resultErr error) {
	initCtx, stopInit := context.WithTimeout(ctx, 3*time.Second)
	iterator, err := client.QueryIterator(initCtx,
		milvusclient.NewQueryIteratorOption("items").
			WithBatchSize(32).
			WithIteratorLimit(100).
			WithFilter("id >= 0").
			WithOutputFields("label", "optional"))
	stopInit()
	if err != nil {
		return err
	}
	// 提前结束迭代时，通过 ClosableIterator.Close() 及时释放游标或快照资源
	if closer, ok := iterator.(milvusclient.ClosableIterator); ok {
		defer func() {
			if err := closer.Close(); err != nil {
				resultErr = errors.Join(resultErr, err)
			}
		}()
	}

	for {
		pageCtx, stopPage := context.WithTimeout(ctx, 2*time.Second)
		page, err := iterator.Next(pageCtx)
		stopPage()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}

		ids := page.GetColumn("id") // 主键即使未显式投影，也会自动返回
		optional := page.GetColumn("optional")
		for i := 0; i < page.Len(); i++ {
			id, err := ids.GetAsInt64(i)
			if err != nil {
				return err
			}
			isNull, err := optional.IsNull(i)
			if err != nil {
				return err
			}
			if isNull {
				fmt.Printf("id=%d optional=NULL\n", id)
				continue
			}
			value, err := optional.GetAsInt64(i)
			if err != nil {
				return err
			}
			fmt.Printf("id=%d optional=%d\n", id, value)
		}
	}
}
```

> **读取主键与批大小提示**：`QueryIterator` 的主键列保存在返回结果字段中（请用 `page.GetColumn(主键名)` 读取，`ResultSet.IDs` 可能为空）。`batch_size` 仅表示单批行数上限，请始终以 `errors.Is(err, io.EOF)` 作为迭代结束标志。

## 参数与两种迭代模式

| 选项 | 支持范围与说明 |
| --- | --- |
| `WithBatchSize(n)` | 每页返回条数上限 `1～16384`，默认 `1000`。 |
| `WithIteratorLimit(n)` | 支持 `1～16384` 或 `-1`（`Unlimited`），分别对应下表两种执行模式；`0` 或大于 `16384` 返回 `ErrInvalidArgument`（官方 option 将省略或任意负数归一为 `Unlimited`）。 |
| `WithFilter(expr)` | 复用统一过滤与模板规则；不支持传入 `count(*)`。 |
| `WithOutputFields(...)` | 按官方列类型返回，保留可空位图；主键自动包含一次。 |
| `WithPartitions(...)` | 仅限已加载分区；构造时校验并锁定范围。 |

### 两种总量的行为对比

| 总量模式 | 执行机制与一致性边界 | 资源与内存占用 |
| --- | --- | --- |
| **`1 ≤ limit ≤ 16384`（有限快照）** | 在构造阶段单一 `Repeatable Read` 事务内固定完整结果，后续 `Next` 直接从内存交付；不受后续写入或切库影响。 | 受 256 MiB 启发式快照负载预算保护（并非进程内存硬上限），超限返回 `ErrUnsupported`。 |
| **`Unlimited` / `-1`（数据库游标）** | 开启独立后台只读连接上的 `Repeatable Read` 游标，按 `batch_size` 逐批拉取；构造后的数据修改或切库不影响当前游标结果。 | 客户端内存仅保存当前批；游标池大小沿用 `MaxOpenConns`/`MaxIdleConns`。 |

> **重复主键合并规则**：与普通 `Query` 一致，先按过滤条件与分区筛选，再按主键保留最新匹配版本（`INT64` 按数值排序，`VARCHAR` 按数据库列排序规则排序）。

## 生命周期、取消与关闭

- **并发与串行**：同一个 `QueryIterator` 的并发 `Next` 调用在内部串行执行；取消或错误不会消耗未读页。`Unlimited` 游标在等待锁期间也响应 `context` 取消。
- **超时作用域**：
  - `Unlimited` 游标构造时的 `context` 绝对截止时间同时覆盖建连等待与后续全部 `Next` 拉取（手动取消构造 `context` 不会提前中断已创建成功的游标）；单次 `Next` 可传入更短的 `context`。
  - 迭代到达 `io.EOF` 后对象即终止，不会因后续新写入重新产生数据。
- **资源释放**：调用方在提前退出迭代时，建议通过 `iterator.(milvusclient.ClosableIterator)` 调用 `Close()` 立即回收数据库游标或快照；调用 `client.Close()` 后，未完成的迭代器调用统一返回 `ErrClosed`。
- **暂不支持**：`count(*)`、`offset`、`namespace` 及时间戳参数均返回错误。
