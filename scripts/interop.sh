#!/usr/bin/env bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# openGauss is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# See doc/developer/Interop.md for required roles and connection settings.
set -euo pipefail
umask 077
: "${INTEROP_HOST:?Set INTEROP_HOST to host:port}"
: "${INTEROP_SECRETS:?Set INTEROP_SECRETS to the private credential directory}"
: "${INTEROP_ADMIN:?Set INTEROP_ADMIN to the database administrator role}"
if [[ $# == 0 ]]; then
    echo "Usage: bash scripts/interop.sh DATABASE [DATABASE ...]" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
java_root=$(cd "${INTEROP_JAVA_ROOT:-$root/../openGauss-milvus-java-sdk}" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for repo in "$root" "$java_root"; do
    echo "$(basename "$repo") revision $(git -C "$repo" rev-parse HEAD 2>/dev/null || echo unknown)"
done
(cd "$root" && go test -c -tags interop ./milvusclient -o "$work/go-worker")
# A single local unit test produces Surefire's resolved test classpath.
(cd "$java_root" && mvn -q -Dtest=IndexSetTest test)
report="$java_root/target/surefire-reports/TEST-org.opengauss.milvus.integration.IndexSetTest.xml"
cp=$(python3 - "$report" <<'PY'
import sys
import xml.etree.ElementTree as ET
print(ET.parse(sys.argv[1]).find(".//property[@name='java.class.path']").get("value"))
PY
)
export CLASSPATH="$work:$cp"
cat > "$work/Observer.java" <<'JAVA'
import java.io.*;
import java.sql.*;
class Observer {
    public static void main(String[] args) throws Exception {
        Class.forName("org.opengauss.Driver");
        String url = "jdbc:opengauss://" + System.getenv("INTEROP_HOST") + "/" + System.getenv("INTEROP_DB");
        try (Connection db = DriverManager.getConnection(url, System.getenv("INTEROP_ADMIN"), System.getenv("ADMIN"));
             Statement s = db.createStatement()) {
            BufferedReader in = new BufferedReader(new InputStreamReader(System.in));
            String line;
            while ((line = in.readLine()) != null) {
                if (line.equals("begin")) {
                    db.setAutoCommit(false);
                } else if (line.equals("commit")) {
                    db.commit();
                    db.setAutoCommit(true);
                } else if (s.execute(line)) {
                    try (ResultSet rs = s.getResultSet()) {
                        if (!rs.next()) throw new AssertionError(line);
                        System.out.println("VALUE " + rs.getString(1));
                        continue;
                    }
                }
                System.out.println("VALUE ok");
            }
        }
    }
}
JAVA
javac "$work/Observer.java"
go version
java -version
python3 - "$work" "$INTEROP_SECRETS" "$@" <<'PY'
import json,os,pathlib,re,signal,subprocess,sys,time,uuid
work,secrets=sys.argv[1:3]
def secret(name):
    return (pathlib.Path(secrets)/name).read_text().rstrip('\r\n')
def start(args, **env):
    p=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,universal_newlines=True,
                       env=dict(os.environ,**env))
    processes.append(p)
    return p
def send(p,line):
    p.stdin.write(line+'\n')
    p.stdin.flush()
def receive(p,prefix):
    for line in p.stdout:
        if line.startswith(prefix):
            return line[len(prefix):].strip()
        print(line.rstrip(),flush=True)
    raise RuntimeError('worker exited: '+str(p.args[0]))
def sql(line):
    send(observer,line)
    return receive(observer,'VALUE ')
def grant(schema):
    sql('grant usage on schema '+schema+' to milvus_reader')
    sql('grant select on all tables in schema '+schema+' to milvus_reader')
    sql('alter default privileges for role milvus_writer in schema '+schema+' grant select on tables to milvus_reader')
def done(p,cmd):
    result=receive(p,'PASS ')
    assert result==cmd,result
    print(p.args[0].split('/')[-1],cmd,'PASS',flush=True)
def run(p,cmd):
    send(p,cmd)
    done(p,cmd)
def worker(lang):
    args=[work+'/go-worker','-test.run=^TestInterop$','-test.v'] if lang=='go' else [
        'java','org.opengauss.milvus.integration.InteropRunner']
    return start(args,INTEROP_writer=secret('writer_pw'),INTEROP_reader=secret('reader_pw'))
def wait_lock(table,mode,granted):
    query=("select count(*) from pg_locks where relation='%s'::regclass and mode='%s' and granted=%s"
           %(table,mode,granted))
    for _ in range(150):
        if int(sql(query))>0:
            print(table,mode,granted,'PASS',flush=True)
            return
        time.sleep(.05)
    raise AssertionError(query)
def race(owner,peer,plain,docs):
    sql('begin')
    sql('lock table '+plain+' in row exclusive mode')
    send(owner,'plain')
    send(peer,'plain')
    done(peer,'plain')
    done(owner,'plain')
    sql('commit')
    sql('begin')
    sql('lock table '+docs+'_bm25 in access share mode')
    send(owner,'docs')
    wait_lock(docs,'ShareRowExclusiveLock','true')
    wait_lock(docs+'_bm25','AccessExclusiveLock','false')
    send(peer,'docs')
    wait_lock(docs,'ShareRowExclusiveLock','false')
    assert sql('select count(*) from '+docs+' where f100 >= 10')=='0'
    sql('commit')
    done(owner,'docs')
    done(peer,'docs')
    assert sql('select count(*) from '+docs+'_bm25')=='6'
    assert sql('select count(*) from '+docs+' d join '+docs+'_bm25 b using (_og_row_id) '
               'where not d._og_deleted and d.f101=b._og_text')=='6'
def scenario(first,second):
    root=os.environ['INTEROP_ROOT']
    sql('create schema '+root+' authorization milvus_writer')
    print(os.environ['INTEROP_DB'],first,second,root,flush=True)
    owner,peer=worker(first),worker(second)
    run(owner,'create')
    schema=sql("select physical_schema from "+root+"._og_milvus_databases where name='bridge'")
    assert re.fullmatch('_og_db_[a-f0-9]{32}',schema),schema
    grant(root)
    grant(schema)
    run(peer,'join')
    if first=='go':
        run(owner,'binary-limit')
        run(peer,'binary-limit')
    catalog=schema+'._og_milvus_collections'
    def physical(name):
        table=sql("select physical_name from "+catalog+" where name='"+name+"'")
        assert re.fullmatch('_og_data_[a-f0-9]{32}',table)
        return schema+'.'+table
    def definition():
        data=json.loads(sql("select definition from "+catalog+" where name='docs'"))
        assert data['format']==1 and data['sql']['schemaRevision']==3
        return str(data['sql']['collectionId'])
    cid=definition()
    for name in ('docs','plain','vectors'):
        system=sql("select string_agg(attname::text, ',' order by attnum) from pg_attribute "
                   "where attrelid='"+physical(name)+"'::regclass and attnum between 1 and 4")
        assert system=='_og_row_id,_og_deleted,_og_partition,_og_dynamic',(name,system)
    print(first,'system column order PASS',flush=True)
    for p in (owner,peer):
        send(p,'read')
        for role in ('writer','reader'):
            observed=receive(p,'ID ')
            assert observed==cid,(observed,cid)
            print(role,cid,'PASS',flush=True)
        done(p,'read')
    send(owner,'cursor')
    assert receive(owner,'READY ')=='cursor'
    docs=physical('docs')
    wait_lock(docs,'AccessShareLock','true')
    assert sql("select count(*) from pg_locks where relation='%s'::regclass and mode<>'AccessShareLock'"%docs)=='0'
    run(peer,'mutate')
    send(owner,'resume')
    done(owner,'cursor')
    race(owner,peer,physical('plain'),physical('docs'))
    run(owner,'verify')
    run(peer,'verify')
    assert definition()==cid
    run(peer,'clean')
    assert sql("select count(*) from pg_namespace where nspname='"+schema+"'")=='0'
    for name in ('aliases','collections','databases'):
        sql('drop table if exists '+root+'._og_milvus_'+name)
    sql('drop schema '+root)
    for p in processes:
        p.stdin.close()
        assert p.wait(timeout=10)==0
def timeout(signum,frame):
    raise TimeoutError('Interop scenario exceeded 150 seconds')
if not __debug__:
    raise RuntimeError('Python assertions must be enabled')
for db in sys.argv[3:]:
    if not re.fullmatch('[a-zA-Z_][a-zA-Z0-9_]*',db):
        raise ValueError('Expected a simple database name')
    for first,second in [('go','java'),('java','go')]:
        processes=[]
        os.environ.update(INTEROP_DB=db,INTEROP_ROOT='interop_'+uuid.uuid4().hex)
        observer=start(['java','Observer'],ADMIN=secret('gs_admin_pw'))
        signal.signal(signal.SIGALRM,timeout)
        signal.alarm(150)
        try:
            scenario(first,second)
            print('PASS',db,first,'->',second,flush=True)
        finally:
            signal.alarm(0)
            for p in processes:
                if p.poll() is None:
                    p.kill()
                p.wait()
PY
