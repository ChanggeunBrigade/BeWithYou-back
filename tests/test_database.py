import database


class MigrateCursor:
    def __init__(self, conn):
        self.conn = conn
        self.result = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, query, params=None):
        self.conn.queries.append(query)
        if "pg_attribute" in query:
            self.result = (self.conn.has_ts,)
        elif "l.ts is null" in query and query.startswith("select"):
            self.result = (self.conn.has_null_ts,)
        else:
            self.result = None

    def fetchone(self):
        return self.result


class MigrateConnection:
    def __init__(self, has_ts: bool, has_null_ts: bool):
        self.has_ts = has_ts
        self.has_null_ts = has_null_ts
        self.queries: list[str] = []

    def cursor(self):
        return MigrateCursor(self)

    def commit(self):
        pass


def run_migrate(conn) -> list[str]:
    db = object.__new__(database.Database)  # 실제 접속 없이 migrate만 실행
    db.conn = conn
    db.migrate()
    return conn.queries


def test_migrate_is_read_only_when_up_to_date():
    # 이미 마이그레이션된 DB에서는 잠금을 잡는 alter/update를 실행하지 않는다
    queries = run_migrate(MigrateConnection(has_ts=True, has_null_ts=False))
    assert not any(q.startswith(("alter", "update")) for q in queries)


def test_migrate_adds_column_and_backfills_old_db():
    queries = run_migrate(MigrateConnection(has_ts=False, has_null_ts=True))
    assert any(q.startswith("alter table label") for q in queries)
    assert any(q.startswith("update label") for q in queries)
