import datetime

import database
import retention

NOW = datetime.datetime(2026, 1, 10, 12, 0)
MINUTE = datetime.timedelta(minutes=1)


class FakeCursor:
    """database.Database가 보내는 쿼리를 파라미터 이름으로 구분해 메모리의 행에 적용한다."""

    def __init__(self, conn):
        self.conn = conn
        self.result = None
        self.rowcount = -1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, query, params=None):
        params = params or {}
        rows = self.conn.rows
        self.conn.executed.append(params)
        if "age" in params:  # select localtimestamp - %(age)s
            self.result = (NOW - params["age"],)
        elif "cutoff" in params:  # 남은 가장 오래된 행
            times = [t for t in rows if params["after"] <= t < params["cutoff"]]
            self.result = (min(times, default=None),)
        elif "lo" in params:  # 구간 삭제
            margin = params.get("margin")

            def keep(t):
                if not params["lo"] <= t < params["hi"]:
                    return True
                return margin is not None and any(
                    t - margin <= label <= t + margin for label in self.conn.labels
                )

            self.conn.rows = [t for t in rows if keep(t)]
            self.rowcount = len(rows) - len(self.conn.rows)
            self.conn.deletes += 1
        else:
            raise AssertionError(f"예상하지 못한 쿼리: {query}")

    def fetchone(self):
        return self.result


class FakeConnection:
    def __init__(self, rows, labels=()):
        self.rows = list(rows)
        self.labels = list(labels)
        self.executed = []
        self.deletes = 0
        self.commits = 0
        self.autocommit = False

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.commits += 1


def make_db(conn) -> database.Database:
    db = object.__new__(database.Database)  # 접속/마이그레이션 없이 만든다
    db.conn = conn
    return db


def test_delete_old_in_batches_keeps_recent_and_labeled_rows():
    # 4일 전부터 지금까지 1분마다 한 행, 그중 3일 전 시각에 라벨 하나
    start = NOW - datetime.timedelta(days=4)
    rows = [start + i * MINUTE for i in range(4 * 24 * 60)]
    label = NOW - datetime.timedelta(days=3, hours=6)
    conn = FakeConnection(rows, labels=[label])
    db = make_db(conn)

    deleted = db.delete_old("tcpdump", 2, 10 * 60, batch=datetime.timedelta(hours=1))

    cutoff = NOW - datetime.timedelta(days=2)
    kept_old = [t for t in conn.rows if t < cutoff]
    assert kept_old and all(abs(t - label) <= datetime.timedelta(minutes=10) for t in kept_old)
    assert len(kept_old) == 21  # 라벨 앞뒤 10분
    assert [t for t in conn.rows if t >= cutoff] == [t for t in rows if t >= cutoff]
    assert deleted == len(rows) - len(conn.rows)
    # 한 시간 구간씩 나눠 지우고 구간마다 커밋한다 (2일 = 48구간)
    assert conn.deletes == 48
    assert conn.commits >= conn.deletes


def test_delete_old_skips_gaps_and_handles_empty_tables():
    old = NOW - datetime.timedelta(days=30)
    rows = [old, old + MINUTE, NOW - datetime.timedelta(days=5)]
    conn = FakeConnection(rows)
    db = make_db(conn)
    assert db.delete_old("audio", 3, None, batch=datetime.timedelta(minutes=10)) == 3
    assert conn.rows == []
    # 공백 구간(25일)을 10분씩 훑지 않고 남은 가장 오래된 행으로 건너뛴다
    assert conn.deletes == 2
    assert make_db(FakeConnection([])).delete_old("audio", 3, None) == 0


def test_low_disk_shortens_retention(monkeypatch):
    monkeypatch.setattr(retention, "VIDEO_RETENTION_DAYS", 3.0)
    monkeypatch.setattr(retention, "SIGNAL_RETENTION_DAYS", 7.0)
    monkeypatch.setattr(retention, "DISK_MIN_FREE_PERCENT", 10.0)
    monkeypatch.setattr(retention, "LOW_DISK_RETENTION_DAYS", 1.0)
    monkeypatch.setattr(retention, "LABEL_MARGIN_SECONDS", 10.0)

    assert retention.plan(50.0) == [
        ("opencv", 3.0, None),
        ("audio", 7.0, 10.0),
        ("tcpdump", 7.0, 10.0),
    ]
    assert retention.plan(5.0) == [
        ("opencv", 1.0, None),
        ("audio", 1.0, 10.0),
        ("tcpdump", 1.0, 10.0),
    ]


def test_shorten_keeps_disabled_tables():
    assert retention.shorten(0, 1) == 0
    assert retention.shorten(7, 0) == 7
    assert retention.shorten(0.5, 1) == 0.5
