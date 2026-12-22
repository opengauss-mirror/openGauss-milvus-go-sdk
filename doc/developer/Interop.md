# Go 与 Java 跨语言实库验收

在 Go 仓根目录执行 [scripts/interop.sh](../../scripts/interop.sh)。每个物理数据库运行两次，一次由 Go 创建、Java 接管，另一次交换角色。Go 创建时额外写入 83,886,080 维二进制向量，Java 使用 BIN_FLAT 和 HAMMING 检索，核对主键及零距离。每次使用随机根 Schema，两端写客户端从启动到清理保持打开。脚本会创建、改写和删除对象，只在隔离测试实例上运行。Go 测试连接使用 `sslmode=disable`，请使用本机或受信的隔离网络。

## 准备环境

- Linux、Bash、Python 3.8 及以上、Go 1.24.9 及以上、JDK 8 及以上（含 `javac`）和 Maven。将 `go`、`java`、`javac`、`mvn`、`python3` 加入 PATH。Python 需要启用断言。
- 准备支持向量 HNSW 和原生 BM25 的 openGauss 实例。提前创建待测数据库。验证 A 和 PG 两种兼容模式时，分别提供对应的数据库名。脚本不会修改兼容模式。
- 准备支持同一公共存储版本的 Java 仓，含测试类 `org.opengauss.milvus.integration.InteropRunner`。默认读取 Go 仓的同级目录 `openGauss-milvus-java-sdk`。
- 配置三个登录角色，均需能连接目标库。管理员负责创建根 Schema、授权、观察 `pg_locks`、持有事务锁及删除空目录。写角色 `milvus_writer` 需要在数据库中创建 Schema 的权限，并拥有测试对象。只读角色 `milvus_reader` 应启用 `default_transaction_read_only`，无需预先授予测试表权限。脚本对根和逻辑库 Schema 授予 USAGE、现有表 SELECT 及写角色后续建表的默认 SELECT 权限。
- 在仓库外建一个仅运行用户可读的凭据目录，分别将管理员、写角色和只读角色的口令保存为单行文件 `gs_admin_pw`、`writer_pw`、`reader_pw`。建议目录权限 700、文件权限 600。脚本将口令传入对应的本地子进程环境。使用独立运行账号，避免共享环境转储。

## 运行

以下示例中的主机、端口、目录、管理员及库名均按实际测试环境替换。

```bash
export INTEROP_HOST=127.0.0.1:5432
export INTEROP_ADMIN=test_admin
export INTEROP_SECRETS="$HOME/.interop-secrets"
export INTEROP_JAVA_ROOT="$PWD/../openGauss-milvus-java-sdk"
bash scripts/interop.sh test_a test_pg
```

可只传一个数据库名。名称限字母、数字和下划线，不能以数字开头。脚本以专用 `interop` 构建标签编译 Go 测试二进制，运行 Java 的 `IndexSetTest` 并从 Surefire XML 读取测试类路径。离线运行需先缓存两端依赖和构建插件，设置 `GOPROXY=off`，Maven 3.9 可用 `MAVEN_ARGS=-o`。不要对任一 SDK 启用跳过测试编译的选项。

## 验收结果

每个方向须出现 `PASS <数据库名> <创建端> -> <接管端>`，脚本最终退出码为 0。日志中的提交号来自 Git HEAD，未提交的变更不计入提交号。无 Git 元数据时显示 `unknown`。

| 阶段 | 通过条件 |
| --- | --- |
| 建库与接管 | 创建逻辑库、普通集合和 BM25 集合，增删字段、建分区和别名、建索引并加载。两端以写角色和独立只读角色通过别名执行 Get、Query、向量搜索、BM25、HybridSearch 和两类迭代，核对主键、投影、顺序、分值及集合 ID。目录格式为 1，字段版本为 3。 |
| 稀疏与半精度向量 | 创建端写入含显式零的普通稀疏向量和 2001 维 FP16 向量，建立 HNSW 表达式索引。接管端核对坐标和检索结果，仅修改标量字段进行部分 Upsert。两端再次核对原始坐标、更新后的标量值、命中主键和分值。 |
| 长游标 | 创建端获取第一页后暂挂。主表只有 AccessShareLock，接管端可完成新增、更新和删除。恢复后仍只读到原快照中的剩余行。 |
| 普通写入 | 观察连接持有主表 RowExclusiveLock 时，两端写入均能提交。 |
| BM25 写入 | 观察连接持有语料表 AccessShareLock。先发写端获得主表 ShareRowExclusiveLock 并等待语料表 AccessExclusiveLock，后发写端等待主表 ShareRowExclusiveLock。日志中锁模式后的 true 表示已授予，false 表示正在等待。释放屏障前新行不可见，提交后主表有效行和语料逐行匹配。 |
| 回查和清理 | 两端回查主键，核对并发写入的内容和集合标识。接管端删除别名、集合和逻辑库。观察连接确认物理 Schema 消失后删除本次根目录和空 Schema。 |

每个方向超时为 150 秒。失败时脚本退出并终止子进程，可能保留本次根 Schema 和逻辑库供排查。根据日志中的 `interop_` 随机名称确认归属，使用相同版本 SDK 在该根下删除 `bridge` 库中的别名 `articles`、集合 `docs`、`plain` 和 `vectors`，切回 `default` 后删除 `bridge`。由管理员核对剩余根目录并按别名、集合、数据库目录的顺序删除空表，最后删除空根 Schema。避免使用级联删除。
