# Go / Java 底层存储设计规范

共享存储的最低支持版本为 openGauss 8.0.0-RC1，覆盖 A 和 PG 两种模式。BM25 要求内核支持显式指定默认词典并在索引参数中保留 `dict_path=DEFAULT`。

## 根 Schema 与目录 DDL

同一物理数据库和根 Schema 构成一个存储命名空间。逻辑库、集合、分区、别名、索引、加载状态及业务数据在该命名空间内共享。各语言 SDK 按相同的目录格式、字段编号和锁顺序访问对象。下例使用管理员预先创建的根 Schema `milvus`。`default` 隐式使用根，不登记、不可删除。非默认库使用 `_og_db_<随机128位小写十六进制>`，只在根登记。每个逻辑库都有集合及别名目录。只检查目标 Schema 中的公共目录。公共表同名对象的类型或归属标记不符时拒绝访问。

`logicalSchema` 的标准 Base64 编码上限为 4 MiB，对应最多 3 MiB 的 Protobuf 数据。建集合、改字段及解码时均执行这一限制。字段 ID 从 100 起严格递增，删除后允许留空。普通字段不支持分区键、聚簇键或动态列标记。动态字段由集合开关管理。无法解释的默认值会改变写入结果，读取目录时直接拒绝。

```sql
CREATE TABLE milvus._og_milvus_databases (
  name TEXT PRIMARY KEY,
  physical_schema TEXT NOT NULL UNIQUE
);
CREATE TABLE milvus._og_milvus_collections (
  name TEXT PRIMARY KEY,
  physical_name TEXT NOT NULL UNIQUE,
  definition TEXT NOT NULL,
  loaded BOOLEAN NOT NULL DEFAULT FALSE,
  indexes TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE milvus._og_milvus_aliases (
  alias TEXT PRIMARY KEY,
  collection_physical TEXT NOT NULL
    REFERENCES milvus._og_milvus_collections(physical_name) ON DELETE CASCADE
);
COMMENT ON TABLE milvus._og_milvus_databases IS 'og_milvus:v1:catalog:databases';
COMMENT ON TABLE milvus._og_milvus_collections IS 'og_milvus:v1:catalog:collections';
COMMENT ON TABLE milvus._og_milvus_aliases IS 'og_milvus:v1:catalog:aliases';
```

```mermaid
erDiagram
  COLLECTIONS ||--o{ ALIASES : "按物理名关联"
  COLLECTIONS ||--|| DATA_TABLE : "集合映射"
  DATA_TABLE ||--o| AUTO_SEQUENCE : "业务自动主键"
  DATA_TABLE ||--o| BM25_CORPUS : "按行号关联"
  BM25_CORPUS ||--|| BM25_INDEX : "全文检索"
```

目录字段及约束

| 目录 | 字段含义 |
| --- | --- |
| databases | `name` 是逻辑库名，`physical_schema` 是受管物理 Schema。非默认 Schema 标记为 `og_milvus:v1:database:<随机标识>` |
| collections | `name` 为逻辑集合名，`physical_name` 为不可变表名。`definition` 保存集合定义，`loaded` 是任一分区已加载的摘要，`indexes` 保存字段索引配置。检索还需校验目标分区与索引可用性 |
| aliases | `alias` 与集合名共享命名空间，`collection_physical` 指向物理表，改名不影响别名。删除集合仍先检查别名，外键级联仅保障目录完整性 |

只有写侧按锁序初始化。读侧冷启动缺注册表时只识别默认库，缺别名表时无别名，缺集合表时视为空目录。存在同名异物、未知格式或损坏定义必须报错，不反推物理结构。缓存不得跨请求沿用未经复核的旧路由或集合定义。

## 集合定义与索引编码

以下为 `articles` 加载后的示意。`logicalSchema` 的占位字符串在写入时替换为标准带填充、无换行的 Base64。

```json
{
  "format": 1,
  "logicalSchema": "<CollectionSchema>",
  "sql": {
    "collectionId": "682937410526782910",
    "schemaRevision": 1,
    "nextFieldId": 106,
    "consistencyLevel": 2,
    "partitions": {"_default": true, "archive": true},
    "sparseCapacity": {"104": 1000000000}
  }
}
```

- 官方 Protobuf `CollectionSchema` 唯一保存业务字段名、字段 ID、类型、默认值、可空性、动态开关及函数定义。集合名与目录保持一致，改名同事务更新。主键和集合 AutoID 标志一致。函数输入输出名称和 ID 必须匹配，生成列标记 `isFunctionOutput`。比较解码后的语义，保留可安全透传的未知字段，影响写入却无法解释时拒绝操作。
- `collectionId` 为创建时生成的正 int64 十进制字符串，改名不变。`schemaRevision` 从 1 起随字段结构演进递增，区别于存储版本。`consistencyLevel` 使用官方枚举数值。字段声明顺序从 100 编号，`nextFieldId` 单调递增，删除后重加同名字段使用新号。每次修改锁定目录行，基于最新完整定义更新。
- `partitions` 始终包含不可删除的 `_default`。新集合初始未加载，新增分区继承当前加载摘要。修改分区与 `loaded` 同事务完成。创建请求限制与目录解码分离，不能因一端创建上限而拒绝另一端的合法集合。
- `sparseCapacity` 是普通稀疏容量的唯一来源，按字段 ID 保存，范围 1～10 亿，默认 10 亿。Go 的 dim 在入库时转入此处，返回时按 SDK 还原，不在公共 Protobuf 重复声明稀疏 dim。扩容只增不减，锁定后在同一事务改检索列、相关索引与目录，保留升级清单保护。

`indexes` 是按十进制字段 ID 索引的对象，每字段一个配置，索引名在集合内唯一。示例参数是本例选择值。

```json
{
  "103": {"indexName":"embedding_idx","indexType":"AUTOINDEX","metricType":"COSINE","executionMode":"HNSW","physicalName":"_og_idx_41a0a53c8c131fa55d322eb4847a57740873928c","params":{"M":16,"efConstruction":128}},
  "104": {"indexName":"keywords_idx","indexType":"SPARSE_INVERTED_INDEX","metricType":"IP","executionMode":"SPARSE_EXACT","physicalName":null,"params":{"drop_ratio_build":0}},
  "105": {"indexName":"text_idx","indexType":"SPARSE_INVERTED_INDEX","metricType":"BM25","executionMode":"BM25","physicalName":"_og_data_0123456789abcdef0123456789abcdef_bm25_idx","params":{"bm25_k1":1.2,"bm25_b":0.75}}
}
```

`indexType` 保留请求类型，`executionMode` 固化实际方式，`metricType` 固化度量。AUTOINDEX 仅在首次创建时选择默认参数，读取或以相同字段、索引名和度量重复创建时按记录的执行算法及有效参数校验，HNSW 的 efConstruction 至少为 2 × M。精确扫描无物理名。`SPARSE_EXACT` 不丢弃坐标，创建时省略 `drop_ratio_build` 按 0 处理，目录中必须显式保存数值 0。按原始十进制数值判零，拒绝 `1e-500` 等转换后可能舍入为零的非零值。`params` 保存规范化后的数值对象，禁止嵌套 JSON 字符串。普通索引物理名为 `_og_idx_` 加 SHA-256 摘要前 40 位小写十六进制。输入为物理表名、十进制字段 ID、逻辑索引名的 UTF-8 字节，依次以单个零字节分隔，无尾部分隔符。读取时核实物理对象与配置一致。

## articles 完整物理对象示例

集合开启动态字段和 Int64 AutoID。`id`、`content`（VarChar，max_length=4096，启用标准分析器）、`price`（可空 Double）、`embedding`（FP16，3 维）、`keywords`（普通稀疏）依次对应 f100～f104。BM25 从 content 生成 `content_bm25`，占用 ID 105，无可写列。分区 archive 通过目录注册。主表名由 `_og_data_` 与随机 128 位标识的 32 位小写十六进制组成。所有派生标识符按 UTF-8 不超过 63 字节。

```sql
CREATE TABLE milvus._og_data_0123456789abcdef0123456789abcdef (
  _og_row_id BIGSERIAL PRIMARY KEY,
  _og_deleted BOOLEAN NOT NULL DEFAULT FALSE,
  _og_partition TEXT NOT NULL DEFAULT '_default',
  _og_dynamic JSONB NOT NULL DEFAULT '{}'::jsonb,
  f100 BIGINT NOT NULL,
  f101 TEXT NOT NULL,
  f102 DOUBLE PRECISION,
  f103 pg_catalog.vector(3) NOT NULL,
  f104 JSONB NOT NULL,
  f104_sparse pg_catalog.sparsevec(1000000000) NOT NULL
);
COMMENT ON TABLE milvus._og_data_0123456789abcdef0123456789abcdef IS 'og_milvus:v1:collection:0123456789abcdef0123456789abcdef';
CREATE SEQUENCE milvus._og_data_0123456789abcdef0123456789abcdef_auto START WITH 1 INCREMENT BY 1 NO CYCLE;
ALTER SEQUENCE milvus._og_data_0123456789abcdef0123456789abcdef_auto OWNED BY milvus._og_data_0123456789abcdef0123456789abcdef.f100;
COMMENT ON SEQUENCE milvus._og_data_0123456789abcdef0123456789abcdef_auto IS 'og_milvus:v1:auto_id:0123456789abcdef0123456789abcdef';
CREATE INDEX _og_data_0123456789abcdef0123456789abcdef_pk_act ON milvus._og_data_0123456789abcdef0123456789abcdef (f100);
CREATE INDEX _og_idx_41a0a53c8c131fa55d322eb4847a57740873928c ON milvus._og_data_0123456789abcdef0123456789abcdef
  USING hnsw (f103 vector_cosine_ops) WITH (m=16, ef_construction=128);
COMMENT ON INDEX milvus._og_idx_41a0a53c8c131fa55d322eb4847a57740873928c IS 'og_milvus:v1:ann:0123456789abcdef0123456789abcdef:103';

CREATE TABLE milvus._og_data_0123456789abcdef0123456789abcdef_bm25 (
  _og_row_id BIGINT PRIMARY KEY,
  _og_text TEXT NOT NULL
);
COMMENT ON TABLE milvus._og_data_0123456789abcdef0123456789abcdef_bm25
  IS 'og_milvus:v1:bm25_corpus:0123456789abcdef0123456789abcdef:101:105';
INSERT INTO milvus._og_data_0123456789abcdef0123456789abcdef_bm25 (_og_row_id,_og_text)
SELECT _og_row_id,f101::text FROM milvus._og_data_0123456789abcdef0123456789abcdef
WHERE NOT _og_deleted AND f101 IS NOT NULL;
CREATE INDEX _og_data_0123456789abcdef0123456789abcdef_bm25_idx ON milvus._og_data_0123456789abcdef0123456789abcdef_bm25 USING bm25 (_og_text) WITH (dict_path='DEFAULT');
COMMENT ON INDEX milvus._og_data_0123456789abcdef0123456789abcdef_bm25_idx
  IS 'og_milvus:v1:bm25_index:0123456789abcdef0123456789abcdef:101:105';
```

1. 新建主表按 `_og_row_id`、`_og_deleted`、`_og_partition`、`_og_dynamic` 的顺序创建前四列，再按字段 ID 创建业务列。读写显式指定列名，新增字段追加到表尾。行号支撑版本排序与语料关联，删除标志控制可见性，分区默认 `_default`。动态功能关闭时仍有空对象，拒绝未声明输入，禁止业务直接引用系统列。字段映射统一用于过滤、排序、投影、COPY、字段 DDL 和索引检查。
2. 业务主键仅建非唯一辅助索引，长文本键保留表达式索引及原值等值复核。Int64 和 VarChar AutoID 均由 `_auto` 显式分配，与内部行号分离。序列绑定主键，删除前核验 OWNED BY 及依赖。
3. FP16 按小端解码为 FP32，回读按最近偶数舍入，覆盖符号零、次正规数、最大有限值并拒绝非有限输入。8.0.0-RC1 双模式实测 2001 和 4000 维 `vector` 转 `halfvec` 的 L2 HNSW 表达式索引命中 Ann Index Scan。高维 HNSW 优先使用相同强转表达式建索引和查询，避免增加辅助列。IVFFlat 在上述维度被内核拒绝，直接在 4000 维 halfvec 列建 IVFFlat 同样失败。超过支持范围时拒绝建索引。
4. 普通稀疏字段从同一已校验输入同时生成两列。JSONB 键是零基十进制坐标，保留显式零。检索列坐标加一，去零前先检查重复、范围和有限值，每个普通稀疏向量在写入和查询时均最多包含 32768 个坐标（含显式零），其中非零项最多 16000 个。分页估算按每个坐标 64 字节预留 2 MiB。可空时两列同为 SQL NULL，空向量为 `{}` 和 `{}/容量`。部分更新不得丢失未修改的原始坐标。按各 SDK 既有表示返回结果。二进制及稀疏可空字段不能在共享解码时被拒绝。
5. 删除、扩容及重建前持锁比对 Schema、对象类型、实际 OID、归属注释和列定义。BM25 另核对主键、从属表、索引列、方法、操作类和词典参数。默认词典对应 `dict_path=DEFAULT`，操作类为 `bm25_text_ops`。归属不符或外部依赖冲突即停止，禁止 CASCADE 删除用户对象。
6. 建议两端以同一受管所有者执行对象 DDL。不同写账号须具备对应所有权或角色授权。只读角色需根和目标 Schema 的 USAGE 及必要目录、主表和语料表的 SELECT。现有表单独授权。由每个实际建表角色在每个目标 Schema 执行 `ALTER DEFAULT PRIVILEGES IN SCHEMA milvus GRANT SELECT ON TABLES TO milvus_reader`，重建后复验，不向 PUBLIC 放开。只读用户执行 Load 等变更应明确失败。

## 并发与只读权限

两端使用双整数事务咨询锁。排他调用 `pg_catalog.pg_advisory_xact_lock(1330072906,pg_catalog.hashtext($1))`，共享调用对应的 `pg_advisory_xact_lock_shared`。第二参数在服务端对实际 Schema 名取哈希，不带 SQL 引号。JDBC 使用 `?`。哈希碰撞只允许增加等待，身份仍按目录复核。

| 取得顺序 | 类号 | 哈希输入 | 用途 |
| --- | --- | --- | --- |
| 1 | 1330072907 | 根 Schema | 注册表初始化、建库、删库排他 |
| 2 | 1330072906 | 目标物理 Schema | 写入及管理共享，创建与删除该库排他 |
| 3 | 1330072908 | 目标物理 Schema | 目录初始化、集合、分区、字段、索引、别名与加载变更排他 |
| 保留 | 1330072909～1330072911 | 无 | 不申请，不另设字段 ID 锁 |

跳过无关步骤。注册表行、集合目录行按需 `FOR UPDATE`，之后锁主表，再锁语料表。多对象同层按物理名排序。冷启动按相同顺序初始化，禁止持后级锁回头申请前级锁。下表 RX、SRE、AS、AX 分别表示 `ROW EXCLUSIVE`、`SHARE ROW EXCLUSIVE`、`ACCESS SHARE`、`ACCESS EXCLUSIVE`。

| 操作 | 生命周期 / 结构 | 目录行 | 主表 | 语料表 |
| --- | --- | --- | --- | --- |
| Get、Query、Search、HybridSearch、迭代器 | 无 / 无 | 无 | AS | 用到时 AS |
| 普通 Insert | 共享 / 无 | 无 | RX | 无 |
| 普通 Upsert、Delete | 共享 / 无 | 无 | SRE | 无 |
| 含 BM25 的写入 | 共享 / 无 | 无 | SRE | 已建索引时 AX |
| 创建分区、加载与释放、别名调整 | 共享 / 排他 | 更新目标行 | 仅目录变更无需数据锁，改变写入目标时锁相关主表 SRE | 无 |
| 删除分区 | 共享 / 排他 | 更新目标行 | SRE | 已建索引时 AX |
| 集合、字段、物理索引 DDL、清空和稀疏扩容 | 共享 / 排他 | 已有行按需锁定 | 既有目标 AX | 涉及时 AX |
| ANALYZE 保护事务 | 共享 / 无 | 无 | AS | 无 |
| 建库、删库 | 排他 / 按需排他 | 注册表行 | 按需 AX | 按需 AX |

**锁后复核。** 写事务用可见最新已提交目录的语句快照。锁前只用目录选择主表和锁模式，不检查语料表是否存在。显式取主表锁后重新读取库映射、别名指向、集合身份、字段版本、分区、容量和索引状态，再核对 BM25 索引与语料表是否一致。清空集合时先取主表 AX，核验对象类型、实际 OID 和归属注释，通过后才允许删除数据。身份变化立即失败，不能沿用旧执行计划或重定向到新集合。数据路径不得反向申请目录行锁。删除分区在 SRE 下复核存在且未加载，删除该分区全部物理版本并更新目录。先到的 Insert 由删除方清理，后到的 Insert 复核失败，不留下无目录的数据。

BM25 索引不支持 MVCC。写事务先取主表 SRE，避免并发写入后同时升级锁。修改主表后锁定语料表 AX，核验归属，再在本事务重建语料和索引。读事务先锁主表，再取语料表 AS。读者可以并行，语料重建会等待正在使用语料的读事务结束。

两个 SDK 须连接同一物理库，使用相同的根 Schema 和对象所有者。建议显式设置 Go 的 `ClientConfig.Schema` 和 Java 的 `rootSchema`。两端默认使用 `milvus`。Java 省略 `rootSchema` 且配置驱动属性 `currentSchema` 时，由数据库通过 `current_schema()` 解析搜索路径。首次部署使用空 Schema，不自动迁移旧开发数据。测试使用独立 Schema。
