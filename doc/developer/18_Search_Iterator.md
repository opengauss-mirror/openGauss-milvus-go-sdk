# 分批搜索 SearchIterator

`SearchIterator` 对单个查询向量执行精确搜索，并将固定结果按指定批大小分批返回。

## 基本用法

以下示例假定集合已创建、建立对应向量字段的索引并完成加载：

```go
package example

import (
	"context"
	"errors"
	"fmt"
	"io"
	"time"

	"gitcode.com/opengauss/openGauss-milvus-go-sdk/milvusclient"
	"github.com/milvus-io/milvus/client/v3/entity"
)

func IterateExact(ctx context.Context, client *milvusclient.Client, query entity.FloatVector) (resultErr error) {
	initCtx, stopInit := context.WithTimeout(ctx, 5*time.Second)
	iterator, err := client.SearchIterator(initCtx,
		milvusclient.NewSearchIteratorOption("items", query).
			WithANNSField("vector").
			WithBatchSize(32).
			WithIteratorLimit(100).
			WithOutputFields("label"))
	stopInit()
	if err != nil {
		return err
	}
	if closer, ok := iterator.(milvusclient.ClosableIterator); ok {
		defer func() {
			if err := closer.Close(); err != nil {
				resultErr = errors.Join(resultErr, err)
			}
		}()
	}

	for {
		pageCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
		page, err := iterator.Next(pageCtx)
		cancel()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}

		for i := 0; i < page.Len(); i++ {
			id, err := page.IDs.Get(i)
			if err != nil {
				return err
			}
			label, err := page.GetColumn("label").Get(i)
			if err != nil {
				return err
			}
			fmt.Printf("id=%v score=%g label=%v\n", id, page.Scores[i], label)
		}
	}
}
```

- **结果访问**：主键始终位于 `page.IDs`，分数位于 `page.Scores`（`[]float32`），请求的投影字段位于 `page.Fields`（可通过 `page.GetColumn` 或 `page.Row(i)` 读取）。
- **期限范围**：构造调用的独立 5 秒期限覆盖完整精确搜索，返回后立即释放该上下文；每次 `Next` 再派生独立的 5 秒期限。

## 参数与排序规则

| 选项 | 支持范围与说明 |
| --- | --- |
| `WithBatchSize(n)` | 每页上限 `1～16384`，默认 `1000`。 |
| `WithIteratorLimit(n)` | **必填**，仅支持 `1～16384`；省略、`0`、负数或超出上限均返回 `ErrInvalidArgument`。 |
| `WithOffset(n)` | 可选非负整数，对去重排序后的候选应用偏移量。 |
| `WithFilter` / 模板参数 | 支持统一过滤语法，先过滤再按主键选优分页。 |
| `WithPartitions` | 仅限指定且已加载的分区；未指定则检索当前全部已加载分区。 |

- **排序与去重**：`L2`、`HAMMING`、`JACCARD` 按分数升序，`IP`、`COSINE` 按分数降序，同分按主键升序。同一主键存在多个版本时先选得分最佳的版本，再应用 `offset` 与总返回上限。
- **适用类型与范围过滤**：支持 `FloatVector`、`Float16Vector`、`BFloat16Vector`、`BinaryVector` 及普通稀疏向量（`NULL` 向量不参与搜索）。支持通过 `index.NewCustomAnnParam()` 设置 `radius` 与 `range_filter`（规则同 [范围与分组指南](16_Range_And_Group.md)），稀疏向量支持 `drop_ratio_search=0`。

## 快照一致性、限制与生命周期

- **快照固定**：`SearchIterator` 在构造阶段在同一事务内完成全部结果计算并释放数据库连接，之后 `Next` 从内存按页交付（受 256 MiB 内存预算保护）。构造后的写入、删除或切库操作不会改变迭代器返回的内容与顺序。
- **精确扫描路线**：`SearchIterator` 固定采用精确扫描（即使集合已建 `HNSW` 或 `IVF` 索引，也会校验索引存在性并以精确距离计算），不支持传入 `ef`、`nprobe` 等近似检索调参。
- **暂不支持**：多查询向量批量搜索、分组（`group_by`）、`BM25` 文本搜索以及服务端 checkpoint 续传均不支持。
- **取消与关闭**：`Next` 取消不会丢失待取页；遍历结束返回 `io.EOF`，客户端关闭后返回 `ErrClosed`；提前终止可调用 `ClosableIterator.Close()` 释放剩余内存页。
