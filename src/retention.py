"""
PostgreSQL에 쌓이는 센서 데이터를 정리한다 (deploy/bewithyou-retention.timer로 매일 실행).

- opencv 프레임: 라벨링에만 쓰므로 VIDEO_RETENTION_DAYS(기본 3일)가 지나면 지운다.
  라벨은 label 테이블에 epoch ts와 함께 남으므로 프레임을 지워도 학습에는 지장이 없다.
- 오디오/CSI: SIGNAL_RETENTION_DAYS(기본 3일)가 지나면 지우되, 라벨 앞뒤
  LABEL_MARGIN_SECONDS(기본 10초) 이내의 데이터는 학습용으로 남긴다.
  CSI는 초당 약 100행(행당 약 1KB)이라 하루에 8GB 남짓 쌓인다. 라벨링은 이 기간 안에 한다.
- 디스크 여유 공간이 DISK_MIN_FREE_PERCENT(기본 10%) 미만이면 크게 경고하고,
  두 기간을 LOW_DISK_RETENTION_DAYS(기본 1일)로 줄여 지운다 (라벨 앞뒤 데이터는 그대로 남김).
  DISK_MIN_FREE_PERCENT=0이면 검사하지 않는다.

값을 0으로 주면 그 테이블은 지우지 않는다. 지운 뒤에는 VACUUM으로 공간을 바로 재사용하게
하지만, PostgreSQL은 파일을 줄여 OS에 돌려주지 않으므로 디스크 사용량 자체는 줄지 않고
더 늘지 않게 된다.
"""

import logging
import shutil
from pathlib import Path

import database
from settings import ROOT, config

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

VIDEO_RETENTION_DAYS = float(config.get("VIDEO_RETENTION_DAYS") or "3")
SIGNAL_RETENTION_DAYS = float(config.get("SIGNAL_RETENTION_DAYS") or "3")
LABEL_MARGIN_SECONDS = float(config.get("LABEL_MARGIN_SECONDS") or "10")
# PostgreSQL 데이터(./db)가 있는 파일 시스템의 여유 공간 기준
DISK_MIN_FREE_PERCENT = float(config.get("DISK_MIN_FREE_PERCENT") or "10")
LOW_DISK_RETENTION_DAYS = float(config.get("LOW_DISK_RETENTION_DAYS") or "1")
DISK_PATH = Path(config.get("DISK_CHECK_PATH") or ROOT)


def free_percent(path: Path = DISK_PATH) -> float:
    usage = shutil.disk_usage(path)
    return 100 * usage.free / usage.total


def shorten(days: float, limit: float) -> float:
    """보관 기간을 limit일로 줄인다. 0(지우지 않음)으로 준 테이블은 그대로 둔다."""
    if days <= 0 or limit <= 0:
        return days
    return min(days, limit)


def plan(free: float) -> list[tuple[str, float, float | None]]:
    """(테이블, 보관 일수, 라벨 앞뒤로 남길 초) 목록. 디스크가 부족하면 기간을 줄인다."""
    video, signal_days = VIDEO_RETENTION_DAYS, SIGNAL_RETENTION_DAYS
    if free < DISK_MIN_FREE_PERCENT:
        log.error(
            "!!! 디스크 여유 공간 %.1f%% (기준 %g%%, %s) — 보관 기간을 %g일로 줄여 지운다."
            " 계속 부족하면 SIGNAL_RETENTION_DAYS를 줄이거나 디스크를 늘리세요 !!!",
            free,
            DISK_MIN_FREE_PERCENT,
            DISK_PATH,
            LOW_DISK_RETENTION_DAYS,
        )
        video = shorten(video, LOW_DISK_RETENTION_DAYS)
        signal_days = shorten(signal_days, LOW_DISK_RETENTION_DAYS)
    return [
        ("opencv", video, None),
        ("audio", signal_days, LABEL_MARGIN_SECONDS),
        ("tcpdump", signal_days, LABEL_MARGIN_SECONDS),
    ]


def main():
    db = database.Database()
    for table, days, margin in plan(free_percent()):
        if days <= 0:
            continue
        deleted = db.delete_old(table, days, margin)
        log.info("%s: %g일 지난 행 %d개 삭제", table, days, deleted)
        if deleted:
            db.vacuum(table)
    log.info("디스크 여유 공간 %.1f%% (%s)", free_percent(), DISK_PATH)


if __name__ == "__main__":
    main()
