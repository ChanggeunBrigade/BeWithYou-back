"""
센서(ESP32, 마이크) 없이 백엔드 전체를 시험하기 위한 가짜 오디오/CSI 생성기.

모델 성능을 보려는 것이 아니라 배관(수집 → Kafka/PostgreSQL → 학습 → alerter → MQTT)이
끝까지 이어지는지 보려는 것이다. 그래서
1. 형식과 타이밍은 실제 수집기와 같게 만든다.
   - CSI는 ESP32 시리얼 한 줄(`[imag real ...]`, int8 I/Q 64쌍)을 만들어 esp.parse_csi로 바꾼다.
   - 오디오는 audio.py처럼 10ms RMS를 0.1초 블록 단위로 보낸다.
   - CSI 패킷 간격은 10ms 근처에서 흔들리고, 가끔 빠지거나 200ms 이하로 끊긴다.
2. 낙상은 일부러 구분하기 쉬운 패턴으로 넣는다 (큰 충격음 + 빠르고 큰 CSI 변동 후 다른 자세).
   충격음만 있는 경우(문 쾅)와 CSI 움직임만 있는 경우(앉기)도 섞어 한쪽 신호만 외우지 않게 한다.
이 데이터로 학습한 model.pt는 가짜 패턴만 외운 것이라 실제 낙상 감지 성능과 무관하다.

신호 모델
- CSI: 정적 다중경로 몇 개 + 사람 몸에서 반사된 경로 하나의 합. 몸 경로는 자세(서기/앉기/눕기)에
  따라 세기와 지연이 다르고, 움직이는 동안 도플러로 위상이 돈다. 여기에 패킷마다 무작위
  위상 오프셋(CFO)과 서브캐리어에 비례하는 기울기(STO/SFO), 이득 흔들림, 잡음을 넣고 int8로
  양자화한다. DC와 가드 밴드(|k| = 0, 27~32) 서브캐리어는 0이다.
- 오디오: 배경 잡음(로그정규) + 충격음(지수 감쇠) + 움직이는 동안의 부스럭거림을 전력으로 더한다.

사용법
  # 과거 2시간 분량을 PostgreSQL에 바로 넣고 라벨까지 단다 (학습용)
  uv run tools/simulate.py history --minutes 120
  # 실시간으로 fluent-bit(:30000)에 보낸다. 표준 입력 명령으로 낙상 등을 일으킨다
  uv run tools/simulate.py live
"""

import argparse
import datetime
import json
import math
import queue
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from esp import parse_csi  # noqa: E402
from features import N_SUBCARRIERS, SUBCARRIER_INDEX  # noqa: E402

AUDIO_STEP = 0.01  # audio.py의 FEATURE_DURATION
AUDIO_BLOCK = 0.1  # audio.py의 BLOCK_DURATION (실시간 모드에서 이 단위로 보낸다)
CSI_INTERVAL = 0.01  # 초당 100패킷 (esp.py의 ping 간격)
DELTA_F = 312.5e3  # 서브캐리어 간격 (Hz)
K = SUBCARRIER_INDEX.astype(np.float64)  # 배열 위치별 서브캐리어 번호
VALID = (np.abs(SUBCARRIER_INDEX) >= 1) & (np.abs(SUBCARRIER_INDEX) <= 26)
TARGET_AMPLITUDE = 20.0  # 유효 서브캐리어 평균 진폭 (int8 I/Q)
FALL_LABEL_STEP = 0.1  # labeler.py의 프레임 간격 (낙상은 프레임마다 라벨)
NORMAL_LABEL_STEP = 0.5

# 자세별 몸 반사 경로 (세기, 지연 ns)
POSTURES = {"stand": (0.55, 40.0), "sit": (0.45, 75.0), "lie": (0.30, 120.0)}

# 구간 종류: 길이(초) 범위, 시작/끝 자세. None이면 현재 자세 유지
KINDS = {
    "idle": ((5.0, 15.0), None, None),
    "walk": ((3.0, 10.0), "stand", "stand"),
    "slam": ((3.0, 5.0), None, None),  # 가만히 있는데 문이 쾅 닫힘 (충격음만)
    "sit": ((1.2, 1.2), "stand", "sit"),  # 빠르게 앉기 (CSI 움직임 + 작은 소리)
    "standup": ((1.5, 1.5), "sit", "stand"),
    "fall": ((0.8, 0.8), None, "lie"),
    "lying": ((10.0, 30.0), "lie", "lie"),
    "getup": ((2.5, 2.5), "lie", "stand"),
}


@dataclass
class Segment:
    kind: str
    start: float
    end: float
    p0: str  # 시작 자세
    p1: str  # 끝 자세
    sign: float = 1.0  # 걷는 방향 (도플러 부호)
    reported: bool = False  # advance 결과의 segments로 이미 알렸는지


@dataclass
class Chunk:
    csi_ts: np.ndarray  # (N,) epoch 초
    csi_iq: np.ndarray  # (N, 128) int8, 서브캐리어마다 imag, real 순서 (ESP32 출력 순서)
    audio_ts: np.ndarray  # (M,) epoch 초, 10ms 간격
    audio_rms: np.ndarray  # (M,)
    labels: list[tuple[float, int]] = field(default_factory=list)  # (ts, 0/1)
    segments: list[Segment] = field(default_factory=list)  # 이 묶음에서 새로 시작한 구간


def smoothstep(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


class Simulator:
    """
    시간 순서로 advance(until)을 부르면 [이전 until, until) 구간의 데이터를 만든다.
    구간(Segment)은 필요할 때 하나씩 정한다. inject()로 다음 구간을 강제할 수 있다.
    """

    def __init__(self, start: float, seed: int = 0, fall_every: float = 0.0, room: int = 0):
        """
        :param start: 시작 epoch 초
        :param seed: 동작 순서와 잡음의 난수 시드
        :param fall_every: 평균 낙상 간격(초). 0이면 저절로 넘어지지 않는다 (inject로만)
        :param room: 방(정적 다중경로) 번호. seed와 따로 정해 학습 데이터와 실시간 데이터가
            같은 방에서 나오게 한다. CSI 모델은 방마다 다르므로 다른 방이면 알림이 나가지 않는다
        """
        self.rng = np.random.default_rng(seed)
        self.t = float(start)
        self.fall_every = fall_every
        self.next_fall = start + self._fall_gap() if fall_every > 0 else math.inf
        self.posture = "stand"
        self.segments: list[Segment] = []
        self.forced: list[str] = []
        # 다음 CSI 패킷 시각, 몸 경로의 누적 도플러 위상
        self.next_packet = float(start)
        self.body_phase = 0.0
        # 오디오는 10ms 격자 번호로 들고 있어 오래 돌려도 간격이 어긋나지 않는다
        self.next_audio = math.ceil(round(start / AUDIO_STEP, 6))
        # (시각, 세기, 감쇠 시간)
        self.impulses: list[tuple[float, float, float]] = []

        # 정적 다중경로: 지연이 클수록 약하다
        room_rng = np.random.default_rng([room, 0x5EED])
        n_paths = 5
        delays = room_rng.uniform(0.0, 150e-9, n_paths)
        gains = room_rng.uniform(0.3, 1.0, n_paths) * np.exp(-delays / 100e-9)
        phases = room_rng.uniform(0, 2 * np.pi, n_paths)
        self.static = (
            gains[:, None]
            * np.exp(1j * (phases[:, None] - 2 * np.pi * DELTA_F * np.outer(delays, K)))
        ).sum(axis=0)
        a, tau = POSTURES["stand"]
        reference = self.static + a * np.exp(-2j * np.pi * DELTA_F * tau * 1e-9 * K)
        self.scale = TARGET_AMPLITUDE / np.abs(reference[VALID]).mean()

    def _fall_gap(self) -> float:
        return self.fall_every * self.rng.uniform(0.5, 1.5)

    # ---- 구간 정하기 ----

    def inject(self, kind: str) -> bool:
        """지금 구간을 끊고 다음 구간을 kind로 한다. 지금 자세로 할 수 없는 동작이면 False."""
        if kind not in KINDS:
            raise ValueError(f"알 수 없는 동작 {kind}")
        p0 = KINDS[kind][1]
        current = self._segment_at(self.t)
        posture = current.p1 if current is not None else self.posture
        if p0 is not None and p0 != posture:
            return False
        if kind == "fall" and posture == "lie":
            return False
        if current is not None:
            current.end = self.t
        self.posture = posture
        self.impulses = [i for i in self.impulses if i[0] < self.t]
        self.segments = [s for s in self.segments if s.start < self.t]
        self.forced = [kind]
        return True

    def _segment_at(self, t: float) -> Segment | None:
        for segment in self.segments:
            if segment.start <= t < segment.end:
                return segment
        return None

    def _choose(self, start: float) -> str:
        if self.forced:
            return self.forced.pop(0)
        last = self.segments[-1].kind if self.segments else None
        if self.posture == "lie":
            return "lying" if last == "fall" else "getup"
        if self.posture == "sit":
            return "idle" if last != "idle" else "standup"
        if start >= self.next_fall:
            self.next_fall = start + self._fall_gap()
            return "fall"
        kinds = ["idle", "walk", "sit", "slam"]
        return str(self.rng.choice(kinds, p=[0.35, 0.35, 0.15, 0.15]))

    def _extend(self, until: float):
        while not self.segments or self.segments[-1].end < until:
            start = self.segments[-1].end if self.segments else self.t
            kind = self._choose(start)
            (lo, hi), p0, p1 = KINDS[kind]
            p0 = p0 or self.posture
            p1 = p1 or p0
            segment = Segment(kind, start, start + float(self.rng.uniform(lo, hi)), p0, p1)
            segment.sign = float(self.rng.choice([-1.0, 1.0]))
            self.posture = p1
            self.segments.append(segment)
            self._add_impulses(segment)
        # 다 지난 구간은 버린다 (inject가 현재 구간을 찾을 수 있도록 하나는 남긴다)
        while len(self.segments) > 2 and self.segments[1].end <= self.t:
            self.segments.pop(0)

    def _add_impulses(self, s: Segment):
        rng = self.rng
        if s.kind == "walk":
            for t in np.arange(s.start + 0.2, s.end, 0.55):
                self.impulses.append((t + rng.normal(0, 0.03), rng.uniform(0.04, 0.08), 0.04))
        elif s.kind == "fall":
            self.impulses.append((s.start + 0.6, rng.uniform(0.35, 0.55), 0.08))
        elif s.kind == "sit":
            self.impulses.append((s.start + 0.9, 0.05, 0.05))
        elif s.kind == "slam":
            self.impulses.append(
                (s.start + rng.uniform(0.5, s.end - s.start - 0.5), rng.uniform(0.3, 0.5), 0.06)
            )

    # ---- 신호 만들기 ----

    def _body(self, s: Segment, t: np.ndarray):
        """구간 s 안의 시각 t에서 (도플러 Hz, 세기 배율, 세기, 지연 ns)"""
        u = (t - s.start) / max(s.end - s.start, 1e-6)
        bump = np.sin(np.pi * np.clip(u, 0, 1))
        doppler = np.zeros_like(t)
        boost = np.ones_like(t)
        if s.kind == "walk":
            doppler = s.sign * (6 + 1.5 * np.sin(2 * np.pi * 0.3 * (t - s.start)))
            boost = 1 + 0.15 * np.sin(2 * np.pi * 1.8 * t)
        elif s.kind == "fall":
            doppler = 35 * bump
            boost = 1 + 1.2 * bump
        elif s.kind == "sit":
            doppler = 12 * bump
            boost = 1 + 0.4 * bump
        elif s.kind == "standup":
            doppler = -12 * bump
            boost = 1 + 0.4 * bump
        elif s.kind == "getup":
            doppler = -10 * bump
            boost = 1 + 0.5 * bump
        a0, tau0 = POSTURES[s.p0]
        a1, tau1 = POSTURES[s.p1]
        w = smoothstep(u)
        return doppler, boost, a0 + (a1 - a0) * w, tau0 + (tau1 - tau0) * w

    def _rustle(self, s: Segment) -> float:
        return {"fall": 0.03, "getup": 0.02, "standup": 0.015, "sit": 0.01, "walk": 0.01}.get(
            s.kind, 0.0
        )

    def _packet_times(self, until: float) -> np.ndarray:
        times = []
        t = self.next_packet
        rng = self.rng
        while t < until:
            if rng.random() >= 0.01:  # 1%는 빠진다
                times.append(t)
            gap = CSI_INTERVAL * float(np.clip(1 + rng.normal(0, 0.2), 0.3, 2.5))
            if rng.random() < 0.0002:  # 대략 50초에 한 번 50~150ms 끊김 (보간 한도 안)
                gap += rng.uniform(0.05, 0.15)
            t += gap
        self.next_packet = t
        return np.asarray(times, dtype=np.float64)

    def _csi(self, times: np.ndarray) -> np.ndarray:
        n = len(times)
        if n == 0:
            return np.empty((0, 2 * N_SUBCARRIERS), dtype=np.int8)
        doppler = np.empty(n)
        boost = np.empty(n)
        amp = np.empty(n)
        tau = np.empty(n)
        for s in self.segments:
            mask = (times >= s.start) & (times < s.end)
            if mask.any():
                doppler[mask], boost[mask], amp[mask], tau[mask] = self._body(s, times[mask])
        # 도플러를 적분해 몸 경로 위상을 이어 간다. 가만히 있을 때는 숨쉬기만큼만 흔들린다
        dt = np.diff(np.concatenate([[times[0]], times]))
        phase = self.body_phase + np.cumsum(2 * np.pi * doppler * dt)
        self.body_phase = float(phase[-1]) % (2 * np.pi)
        phase = phase + 0.15 * np.sin(2 * np.pi * 0.25 * times)

        body = (amp * boost)[:, None] * np.exp(
            1j * (phase[:, None] - 2 * np.pi * DELTA_F * (tau * 1e-9)[:, None] * K[None, :])
        )
        h = (self.static[None, :] + body) * self.scale

        # 수신기 하드웨어: 패킷마다 무작위 위상 오프셋, 서브캐리어 비례 기울기, 이득 흔들림
        rng = self.rng
        offset = rng.uniform(-np.pi, np.pi, n)
        slope = rng.uniform(-0.4, 0.4, n)
        gain = 1 + rng.normal(0, 0.03, n)
        h = h * (gain[:, None] * np.exp(1j * (offset[:, None] + slope[:, None] * K[None, :])))
        h = h + rng.normal(0, 1.0, h.shape) + 1j * rng.normal(0, 1.0, h.shape)
        h[:, ~VALID] = 0

        iq = np.empty((n, 2 * N_SUBCARRIERS), dtype=np.int8)
        iq[:, 0::2] = np.clip(np.round(h.imag), -127, 127)
        iq[:, 1::2] = np.clip(np.round(h.real), -127, 127)
        return iq

    def _audio(self, until: float) -> tuple[np.ndarray, np.ndarray]:
        n = max(0, math.ceil(round(until / AUDIO_STEP, 6)) - self.next_audio)
        times = (self.next_audio + np.arange(n)) * AUDIO_STEP
        self.next_audio += n
        if n == 0:
            return times, np.empty(0)
        rng = self.rng
        power = (0.01 * np.exp(rng.normal(0, 0.25, n))) ** 2
        for s in self.segments:
            level = self._rustle(s)
            if level:
                mask = (times >= s.start) & (times < s.end)
                power[mask] += (level * rng.uniform(0.5, 1.5, int(mask.sum()))) ** 2
        for at, strength, decay in self.impulses:
            mask = (times >= at) & (times < at + 10 * decay)
            power[mask] += (strength * np.exp(-(times[mask] - at) / decay)) ** 2
        self.impulses = [i for i in self.impulses if i[0] + 10 * i[2] >= until]
        return times, np.minimum(np.sqrt(power), 1.0)

    def _labels(self, start: float, until: float) -> list[tuple[float, int]]:
        # label 테이블의 키는 마이크로초 단위 시각이므로 그 단위로 합친다
        # (구간 경계에서 겹치면 낙상 우선)
        labels: dict[float, int] = {}
        for s in self.segments:
            lo, hi = max(s.start, start), min(s.end, until)
            if lo >= hi:
                continue
            fall = s.kind == "fall"
            step = FALL_LABEL_STEP if fall else NORMAL_LABEL_STEP
            first = s.start + math.ceil(round((lo - s.start) / step, 6)) * step
            for t in np.arange(first, hi - 1e-6, step):
                key = round(float(t), 6)
                labels[key] = max(labels.get(key, 0), int(fall))
        return sorted(labels.items())

    def advance(self, until: float) -> Chunk:
        start = self.t
        self._extend(until)
        new = [s for s in self.segments if not s.reported and s.start < until]
        for s in new:
            s.reported = True
        csi_ts = self._packet_times(until)
        csi = self._csi(csi_ts)
        audio_ts, audio = self._audio(until)
        labels = self._labels(start, until)
        self.t = until
        return Chunk(csi_ts, csi, audio_ts, audio, labels, new)

    def current(self) -> Segment | None:
        return self._segment_at(self.t)


def csi_line(iq_row: np.ndarray) -> str:
    """ESP32 CSI 펌웨어가 시리얼로 내보내는 한 줄 (esp.parse_csi 입력)."""
    return "CSI_DATA,SIM,00:00:00:00:00:00,-40,[" + " ".join(map(str, iq_row.tolist())) + " ]\n"


def csi_records(chunk: Chunk) -> list[tuple[float, dict]]:
    """esp.py와 같은 경로(시리얼 한 줄 → parse_csi)로 만든 (ts, 레코드) 목록"""
    return [(float(ts), parse_csi(csi_line(row))) for ts, row in zip(chunk.csi_ts, chunk.csi_iq)]


def audio_records(chunk: Chunk) -> list[tuple[float, dict]]:
    return [(float(ts), {"rms": float(v)}) for ts, v in zip(chunk.audio_ts, chunk.audio_rms)]


def describe(segment: Segment) -> str:
    when = datetime.datetime.fromtimestamp(segment.start).strftime("%H:%M:%S.%f")[:-3]
    return f"{when} {segment.kind} ({segment.end - segment.start:.1f}초, {segment.p0}→{segment.p1})"


# ---- history: PostgreSQL에 바로 넣기 ----


def history(args):
    from psycopg2.extras import execute_values

    import database
    from settings import DB_TIMEZONE

    end = args.end if args.end is not None else time.time()
    start = end - args.minutes * 60
    db = database.Database()
    conn = db.conn
    to_time = "to_timestamp(%s) at time zone {}".format("'" + DB_TIMEZONE.replace("'", "''") + "'")
    with conn.cursor() as cursor:
        cursor.execute(
            "select count(*) from tcpdump where (data->>'ts')::float8 >= %s"
            " and (data->>'ts')::float8 < %s",
            (start, end),
        )
        existing = cursor.fetchone()[0]
        if existing and not args.replace:
            sys.exit(f"이 기간에 이미 CSI {existing}행이 있습니다. 지우고 넣으려면 --replace")
        if args.replace:
            for table in ("audio", "tcpdump"):
                cursor.execute(
                    f"delete from {table} where (data->>'ts')::float8 >= %s"
                    " and (data->>'ts')::float8 < %s",
                    (start, end),
                )
            cursor.execute("delete from label where ts >= %s and ts < %s", (start, end))
    conn.commit()

    sim = Simulator(start, seed=args.seed, fall_every=args.fall_every, room=args.room)
    counts = {"audio": 0, "tcpdump": 0, "label": 0, "fall": 0}
    t = start
    while t < end:
        until = min(t + 60.0, end)
        chunk = sim.advance(until)
        counts["fall"] += sum(s.kind == "fall" for s in chunk.segments)
        rows = {
            "tcpdump": [
                ("tcpdump.data", ts, json.dumps({**record, "ts": ts}))
                for ts, record in csi_records(chunk)
            ],
            "audio": [
                ("audio.data", ts, json.dumps({**record, "ts": ts}))
                for ts, record in audio_records(chunk)
            ],
        }
        with conn.cursor() as cursor:
            for table, values in rows.items():
                execute_values(
                    cursor,
                    f"insert into {table} (tag, time, data) values %s",
                    values,
                    template=f"(%s, {to_time}, %s::jsonb)",
                    page_size=2000,
                )
                counts[table] += len(values)
            execute_values(
                cursor,
                "insert into label (time, ts, label) values %s"
                " on conflict (time) do update set label = excluded.label, ts = excluded.ts",
                [(ts, ts, label) for ts, label in chunk.labels],
                template=f"({to_time}, %s, %s)",
                page_size=2000,
            )
            counts["label"] += len(chunk.labels)
        conn.commit()
        t = until
        print(
            f"\r{(t - start) / (end - start):6.1%}  CSI {counts['tcpdump']}  "
            f"오디오 {counts['audio']}  라벨 {counts['label']}  낙상 {counts['fall']}",
            end="",
            flush=True,
        )
    print()
    zone = __import__("zoneinfo").ZoneInfo(DB_TIMEZONE)
    fmt = "%Y-%m-%d %H:%M:%S"
    s = datetime.datetime.fromtimestamp(math.floor(start), zone).strftime(fmt)
    e = datetime.datetime.fromtimestamp(math.ceil(end), zone).strftime(fmt)
    print(f'학습: uv run src/model.py train --start "{s}" --end "{e}"')


# ---- live: fluent-bit으로 실시간 전송 ----

HELP = """명령 (엔터로 입력):
  fall | slam | sit | standup | walk | idle | getup   다음 동작을 바로 시작
  gap csi|audio|all <초>    그 스트림을 잠시 끊는다 (5초 넘으면 alerter가 degraded)
  bad                       서브캐리어 수가 틀린 CSI 한 건
  status                    현재 동작
  quit
SIGUSR1을 받으면 fall"""


def live(args):
    from fluent import sender

    csi_sender = sender.FluentSender(
        "tcpdump", host=args.host, port=args.port, nanosecond_precision=True
    )
    audio_sender = sender.FluentSender(
        "audio", host=args.host, port=args.port, nanosecond_precision=True
    )
    sim = Simulator(time.time(), seed=args.seed, fall_every=args.fall_every, room=args.room)
    commands: queue.Queue[str] = queue.Queue()
    signal.signal(signal.SIGUSR1, lambda *_: commands.put("fall"))
    signal.signal(signal.SIGTERM, lambda *_: commands.put("quit"))

    def read_stdin():
        for line in sys.stdin:
            commands.put(line.strip())

    if not args.no_stdin:
        threading.Thread(target=read_stdin, daemon=True).start()
        print(HELP, flush=True)
    paused = {"csi": 0.0, "audio": 0.0}
    sent = {"csi": 0, "audio": 0, "errors": 0}
    last_report = time.monotonic()
    last_iq = np.zeros(2 * N_SUBCARRIERS, dtype=np.int8)

    while True:
        now = time.time()
        while not commands.empty():
            words = commands.get().split()
            if not words:
                continue
            if words[0] == "quit":
                return
            if words[0] == "status":
                current = sim.current()
                print(f"현재: {describe(current) if current else '-'}", flush=True)
            elif words[0] == "gap" and len(words) == 3:
                for stream in ("csi", "audio") if words[1] == "all" else (words[1],):
                    paused[stream] = now + float(words[2])
                print(f"{words[1]} {words[2]}초 끊음", flush=True)
            elif words[0] == "bad":
                record = parse_csi(csi_line(last_iq[:104]))
                csi_sender.emit_with_time("data", now, record)
                print("서브캐리어 52개짜리 CSI 보냄", flush=True)
            elif words[0] in KINDS:
                ok = sim.inject(words[0])
                print(f"{words[0]}: {'시작' if ok else '지금 자세로는 할 수 없음'}", flush=True)
            else:
                print(HELP, flush=True)

        chunk = sim.advance(now)
        if len(chunk.csi_iq):
            last_iq = chunk.csi_iq[-1]
        for segment in chunk.segments:
            print(f"동작 {describe(segment)}", flush=True)
        if now >= paused["csi"]:
            for ts, record in csi_records(chunk):
                sent["errors"] += not csi_sender.emit_with_time("data", ts, record)
                sent["csi"] += 1
        if now >= paused["audio"]:
            for ts, record in audio_records(chunk):
                sent["errors"] += not audio_sender.emit_with_time("data", ts, record)
                sent["audio"] += 1
        if time.monotonic() - last_report >= 10:
            last_report = time.monotonic()
            print(
                f"보냄: CSI {sent['csi']}, 오디오 {sent['audio']}, 실패 {sent['errors']}",
                flush=True,
            )
            if sent["errors"]:
                print(f"fluent-bit 전송 오류: {csi_sender.last_error!r}", flush=True)
            sent = {"csi": 0, "audio": 0, "errors": 0}
        time.sleep(max(0.0, AUDIO_BLOCK - (time.time() - now)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)

    h = sub.add_parser("history", help="과거 데이터를 PostgreSQL에 바로 넣고 라벨을 단다")
    h.add_argument("--minutes", type=float, default=120)
    h.add_argument("--end", type=float, help="끝 epoch 초 (기본: 지금)")
    h.add_argument("--fall-every", type=float, default=120, help="평균 낙상 간격(초)")
    h.add_argument("--seed", type=int, default=0)
    h.add_argument(
        "--replace", action="store_true", help="그 기간의 기존 데이터/라벨을 지우고 넣는다"
    )

    lv = sub.add_parser("live", help="fluent-bit으로 실시간 전송")
    lv.add_argument("--host", default="localhost")
    lv.add_argument("--port", type=int, default=30000)
    lv.add_argument(
        "--fall-every", type=float, default=0, help="평균 낙상 간격(초), 0이면 명령으로만"
    )
    lv.add_argument("--seed", type=int, default=1)
    lv.add_argument("--no-stdin", action="store_true", help="표준 입력 명령을 읽지 않는다")

    for p in (h, lv):
        p.add_argument("--room", type=int, default=0, help="방 번호 (학습과 실시간에 같은 값)")

    args = parser.parse_args(argv)
    history(args) if args.mode == "history" else live(args)


if __name__ == "__main__":
    main()
