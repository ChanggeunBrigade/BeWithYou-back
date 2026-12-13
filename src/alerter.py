import ipaddress
import json
import logging
import os
import signal
import socket
import sys
import threading
import time
from collections import deque

import numpy as np
import paho.mqtt.client as mqtt_client
import torch
from kafka import KafkaConsumer
from paho.mqtt.packettypes import PacketTypes
from paho.mqtt.properties import Properties

import model
from features import (
    INTERPOLATE_LIMIT,
    WINDOW_SIZE,
    audio_record_to_power,
    build_signal_arrays,
    contiguous_window_starts,
    csi_features,
    csi_record_to_values,
    grid_bins,
    to_bins,
)
from settings import (
    ALERT_COOLDOWN,
    ALERT_EXPIRY,
    ALERT_VOTES,
    ALERT_WINDOW,
    DEVICE_ID,
    KAFKA_BOOTSTRAP,
    MQTT_ALLOW_INSECURE,
    MQTT_HOST,
    MQTT_PASS,
    MQTT_PORT,
    MQTT_TLS,
    MQTT_TOPIC_PREFIX,
    MQTT_USER,
    STATUS_INTERVAL,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

AUDIO_TOPIC = "audio.data"
CSI_TOPIC = "tcpdump.data"
STREAM_NAMES = {AUDIO_TOPIC: "오디오", CSI_TOPIC: "CSI"}
BUFFER_SECONDS = 3.0  # 윈도우(1.8초)보다 넉넉하게 최근 데이터만 들고 있는다
INFERENCE_INTERVAL = 0.1  # 학습 샘플 간격(stride 10스텝)과 같은 100ms마다 추론
# 윈도우 끝이 현재 시각보다 이만큼 이상 오래됐으면 추론하지 않는다 (fluent-bit flush 0.2초 + 여유)
MAX_LAG = 3.0
LOG_INTERVAL = 10.0  # 반복되는 문제는 이 간격으로 모아서 한 번만 로그를 남긴다
# 추론을 건너뛰는 상태가 이만큼 이어져야 degraded로 알린다
# (잠깐의 끊김으로 상태가 오락가락하지 않게)
DEGRADE_AFTER = 5.0
PAYLOAD_VERSION = 1  # 알림/상태 메시지 형식 버전 (앱과의 약속)


class SignalBuffer:
    """
    Kafka로 들어오는 오디오/CSI 레코드를 모아 두었다가 학습과 같은 방식
    (features.build_signal_frame)으로 10ms 격자 윈도우를 만든다.

    100ms마다 버퍼 전체를 pandas로 다시 격자화하지 않고, numpy로 윈도우에 영향을 주는
    최근 구간만 격자화한다. CSI 위상 정제는 패킷마다 독립이므로 새로 들어온 레코드만
    한 번씩 계산해 캐시한다. 결과는 학습 경로와 비트 단위로 같다 (tests/test_signal_buffer.py).
    """

    def __init__(self, horizon: float = BUFFER_SECONDS, max_lag: float = MAX_LAG):
        self.horizon = horizon
        self.max_lag = max_lag
        self.streams: dict[str, deque[tuple[float, float | np.ndarray]]] = {
            AUDIO_TOPIC: deque(),
            CSI_TOPIC: deque(),
        }
        self.last_window_end: float | None = None
        self.skip_reason: str | None = None
        # csi 앞쪽 레코드부터 차례로 features.csi_features를 계산해 둔 것 (csi와 같은 순서)
        self._csi_features: deque[np.ndarray] = deque()

    @property
    def audio(self):
        return self.streams[AUDIO_TOPIC]

    @property
    def csi(self):
        return self.streams[CSI_TOPIC]

    def add(self, topic: str, record: dict) -> str | None:
        """레코드를 버퍼에 넣는다. 넣지 못했으면 그 사유를, 성공하면 None을 돌려준다."""
        if topic not in self.streams:
            return f"알 수 없는 토픽 {topic}"
        ts = record.get("ts")
        if ts is None:
            return f"{STREAM_NAMES[topic]} 레코드에 ts 없음"
        if topic == AUDIO_TOPIC:
            value = audio_record_to_power(record)
            if value is None:
                return "오디오 레코드 형식 오류"
        else:
            value = csi_record_to_values(record)
            if value is None:
                return "CSI 서브캐리어 수 불일치 (ESP32 CSI 설정 확인)"
        self.streams[topic].append((float(ts), value))
        return None

    def prune(self):
        latest = max((buffer[-1][0] for buffer in self.streams.values() if buffer), default=None)
        if latest is None:
            return
        for buffer in self.streams.values():
            while buffer and buffer[0][0] < latest - self.horizon:
                buffer.popleft()
                if buffer is self.csi and self._csi_features:
                    self._csi_features.popleft()

    def latest_window(self, now: float) -> np.ndarray | None:
        """
        두 스트림이 모두 도착한 가장 최근 1.8초 윈도우 (채널, 시간).

        추론할 수 없으면 None을 돌려주고, 문제가 있는 경우 그 사유를 skip_reason에 남긴다.
        이미 추론한 구간이거나(새 데이터 없음) 윈도우가 오래된 경우에도 None이다.

        :param now: 현재 epoch 초. 센서 레코드의 ts와 같은 시계여야 한다.
        """
        self.prune()
        self.skip_reason = None
        for topic, buffer in self.streams.items():
            if not buffer or buffer[-1][0] < now - self.max_lag:
                self.skip_reason = f"{STREAM_NAMES[topic]} 데이터가 {self.max_lag:g}초 넘게 없음"
                return None

        # 늦게 도착하는 스트림 쪽을 보간으로 채우지 않도록 두 스트림이 모두 있는 시점까지만 쓴다
        end_ts = min(self.audio[-1][0], self.csi[-1][0])
        if self.last_window_end is not None and end_ts <= self.last_window_end:
            return None

        # 윈도우 [end - 179, end] 격자 값은 그보다 INTERPOLATE_LIMIT + 1 격자 앞까지의
        # 데이터로만 정해지므로 (보간은 양옆 데이터 격자로만 정해짐) 그 앞은 격자화하지 않는다
        end_bin = int(to_bins([end_ts])[0])
        first_bin = end_bin - WINDOW_SIZE - INTERPOLATE_LIMIT

        audio_ts = np.fromiter((ts for ts, _ in self.audio), np.float64, len(self.audio))
        audio_bins = to_bins(audio_ts)
        recent = audio_bins >= first_bin
        power = np.fromiter((p for _, p in self.audio), np.float64, len(self.audio))
        audio_bins, audio = grid_bins(audio_bins[recent], power[recent].astype(np.float32))

        csi_bins = to_bins(np.fromiter((ts for ts, _ in self.csi), np.float64, len(self.csi)))
        recent = np.flatnonzero(csi_bins >= first_bin)
        self._update_csi_features()
        values = np.stack([self._csi_features[i] for i in recent])
        csi_bins, csi = grid_bins(csi_bins[recent], values)

        bins, signal = build_signal_arrays((audio_bins, np.sqrt(audio)), (csi_bins, csi))
        end = int(np.searchsorted(bins, end_bin, side="right"))
        window = slice(max(end - WINDOW_SIZE, 0), end)
        bins, signal = bins[window], signal[window]
        if len(contiguous_window_starts(bins, WINDOW_SIZE, stride=1)) == 0:
            self.skip_reason = "연속된 1.8초 구간이 아직 없음"
            return None
        self.last_window_end = end_ts
        return signal.T.copy()

    def _update_csi_features(self):
        """아직 위상 정제를 하지 않은 CSI 레코드만 한꺼번에 계산해 캐시에 붙인다."""
        done = len(self._csi_features)
        if done > len(self.csi):  # csi를 밖에서 비운 경우 등: 처음부터 다시 계산한다
            self._csi_features.clear()
            done = 0
        if done < len(self.csi):
            new = np.stack([self.csi[i][1] for i in range(done, len(self.csi))])
            self._csi_features.extend(csi_features(new))


class ProblemLog:
    """같은 문제가 초당 수십 번 반복돼도 interval마다 건수를 모아 한 줄로 남긴다."""

    def __init__(self, interval: float = LOG_INTERVAL):
        self.interval = interval
        self.counts: dict[str, int] = {}
        self.last_flush = time.monotonic()

    def count(self, reason: str):
        self.counts[reason] = self.counts.get(reason, 0) + 1

    def flush(self, now: float) -> list[str]:
        if now - self.last_flush < self.interval:
            return []
        self.last_flush = now
        lines = [f"{reason} ({n}회/{self.interval:g}초)" for reason, n in self.counts.items()]
        for line in lines:
            logger.warning(line)
        self.counts.clear()
        return lines


class AlertThrottle:
    """낙상이 연속으로 감지되어도 cooldown 초에 한 번만 알림을 보낸다."""

    def __init__(self, cooldown: float = ALERT_COOLDOWN):
        self.cooldown = cooldown
        self.last_alert: float | None = None

    def should_alert(self, now: float) -> bool:
        if self.last_alert is not None and now - self.last_alert < self.cooldown:
            return False
        self.last_alert = now
        return True


class FallVote:
    """최근 window번의 추론 중 votes번 이상 낙상일 때만 낙상으로 본다."""

    def __init__(self, window: int = ALERT_WINDOW, votes: int = ALERT_VOTES):
        self.votes = votes
        self.history: deque[bool] = deque(maxlen=window)

    def add(self, fall: bool) -> bool:
        self.history.append(fall)
        return sum(self.history) >= self.votes

    def reset(self):
        self.history.clear()


STATUSES = ("online", "degraded", "offline")


def alert_topic(device_id: str = DEVICE_ID, prefix: str = MQTT_TOPIC_PREFIX) -> str:
    return f"{prefix}/{device_id}/alert"


def status_topic(device_id: str = DEVICE_ID, prefix: str = MQTT_TOPIC_PREFIX) -> str:
    return f"{prefix}/{device_id}/status"


def build_alert_payload(device_id: str, ts: float) -> bytes:
    """낙상 알림 메시지. ts는 알림을 보낸 시각이 아니라 낙상을 감지한 epoch 초."""
    payload = {"v": PAYLOAD_VERSION, "type": "fall", "device": device_id, "ts": float(ts)}
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def build_status_payload(device_id: str, status: str, reason: str | None, ts: float) -> bytes:
    if status not in STATUSES:
        raise ValueError(f"알 수 없는 상태 {status}")
    payload = {
        "v": PAYLOAD_VERSION,
        "device": device_id,
        "status": status,
        "reason": reason,
        "ts": float(ts),
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def alert_properties(expiry: int) -> Properties:
    """브로커가 expiry초 넘게 전달하지 못한 알림은 버리도록 MQTT v5 만료 시간을 붙인다."""
    properties = Properties(PacketTypes.PUBLISH)
    properties.MessageExpiryInterval = max(1, int(expiry))
    return properties


def is_loopback_host(host: str) -> bool:
    """DNS를 조회하지 않고 이름/주소만으로 이 기기 안의 브로커인지 본다."""
    host = host.strip().strip("[]").lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def insecure_settings(tls: bool, user: str | None) -> list[str]:
    missing = []
    if not tls:
        missing.append("TLS(MQTT_TLS=true)")
    if not user:
        missing.append("계정(MQTT_USER/MQTT_PASS)")
    return missing


def broker_security_error(
    host: str, tls: bool, user: str | None, allow_insecure: bool
) -> str | None:
    """
    외부 브로커에 TLS나 계정 없이 접속하려 하면 시작하지 않도록 그 이유를 돌려준다.
    누구나 가짜 낙상 알림을 보내거나 알림을 엿볼 수 있기 때문이다.
    """
    missing = insecure_settings(tls, user)
    if not missing or allow_insecure or is_loopback_host(host):
        return None
    return (
        f"MQTT 브로커({host})가 이 기기 밖에 있는데 {', '.join(missing)} 설정이 없어 "
        "시작하지 않습니다. "
        "누구나 알림을 엿보거나 가짜 알림을 보낼 수 있습니다. "
        ".env에 MQTT_TLS=true와 MQTT_USER/MQTT_PASS를 설정하거나, "
        "위험을 알고도 그대로 쓰려면 MQTT_ALLOW_INSECURE=true를 설정하세요."
    )


class DeviceStatus:
    """
    추론 상태를 online/degraded로 정하고,
    상태가 바뀔 때와 interval초마다(하트비트) 발행할지 알려 준다.

    추론을 건너뛰는 상태가 degrade_after초 넘게 이어져야 degraded가 되고,
    추론이 한 번이라도 정상적으로 돌면 바로 online으로 돌아온다.
    degraded 동안 사유만 바뀌면 바로 발행하지 않고 다음 하트비트에 담는다.
    """

    def __init__(self, interval: float = STATUS_INTERVAL, degrade_after: float = DEGRADE_AFTER):
        self.interval = interval
        self.degrade_after = degrade_after
        self.status: str | None = None  # 아직 판단 전
        self.reason: str | None = None
        self.problem_since: float | None = None
        self.changed = False
        self.last_publish: float | None = None

    def _set(self, status: str, reason: str | None):
        if status != self.status:
            self.changed = True
        self.status = status
        self.reason = reason

    def ok(self, now: float):
        """추론이 정상적으로 돌았다."""
        self.problem_since = None
        self._set("online", None)

    def problem(self, now: float, reason: str):
        """추론을 건너뛰었다 (센서 데이터 없음, 추론 오류 등)."""
        if self.problem_since is None:
            self.problem_since = now
        if now - self.problem_since >= self.degrade_after:
            self._set("degraded", reason)

    def force(self):
        """다음 확인 때 바로 발행한다 (브로커 재접속 후 Last Will의 offline을 덮어쓰기 위해)."""
        self.changed = True

    def should_publish(self, now: float) -> bool:
        if self.status is None:
            return False
        due = self.last_publish is None or now - self.last_publish >= self.interval
        if not (self.changed or due):
            return False
        self.changed = False
        self.last_publish = now
        return True


class AlertOutbox:
    """
    보낼 낙상 알림(감지 시각)을 들고 있다가 브로커에 연결돼 있을 때 내보낸다.

    연결이 끊긴 동안 paho에 맡기면 재접속 후 얼마나 늦었든 그대로 보내므로,
    직접 들고 있다가 expiry초가 지난 알림은 보내지 않고 버린다.
    """

    def __init__(self, expiry: float = ALERT_EXPIRY):
        self.expiry = expiry
        self.pending: deque[float] = deque()

    def add(self, ts: float):
        self.pending.append(ts)

    def drop_expired(self, now: float) -> list[float]:
        expired = [ts for ts in self.pending if now - ts >= self.expiry]
        self.pending = deque(ts for ts in self.pending if now - ts < self.expiry)
        return expired

    def take(self, now: float) -> list[tuple[float, int]]:
        """아직 유효한 알림을 (감지 시각, 남은 유효 시간 초)로 모두 꺼낸다."""
        self.drop_expired(now)
        ready = [(ts, max(1, int(self.expiry - (now - ts)))) for ts in self.pending]
        self.pending.clear()
        return ready


def connect_mqtt(on_connected=None) -> mqtt_client.Client:
    client = mqtt_client.Client(
        mqtt_client.CallbackAPIVersion.VERSION2,
        # 같은 ID로 접속하는 다른 클라이언트와 서로 끊어 내지 않도록 호스트/프로세스를 붙인다
        client_id=f"alerter-{socket.gethostname()}-{os.getpid()}",
        protocol=mqtt_client.MQTTv5,
    )
    if MQTT_USER:
        client.username_pw_set(MQTT_USER, MQTT_PASS)
    if MQTT_TLS:
        client.tls_set()
    missing = insecure_settings(MQTT_TLS, MQTT_USER)
    if missing and not is_loopback_host(MQTT_HOST):
        logger.warning(
            "MQTT 알림이 %s 없이 전송됩니다 (MQTT_ALLOW_INSECURE=true). "
            "누구나 알림을 엿보거나 가짜 알림을 보낼 수 있으니 "
            ".env에 MQTT_TLS=true와 MQTT_USER/MQTT_PASS를 설정하세요.",
            ", ".join(missing),
        )
    # 프로세스가 비정상 종료되거나 연결이 끊기면 브로커가 offline 상태를 대신 남긴다.
    # (Last Will은 접속 전에 정해지므로 ts는 접속을 시작한 시각이다)
    client.will_set(
        status_topic(),
        build_status_payload(DEVICE_ID, "offline", "연결 끊김", time.time()),
        qos=1,
        retain=True,
    )

    def on_connect(_client, _userdata, _flags, reason_code, _properties):
        if reason_code.is_failure:
            logger.error("MQTT 브로커 연결 거부: %s", reason_code)
            return
        logger.info("MQTT 브로커 연결됨 (%s:%s)", MQTT_HOST, MQTT_PORT)
        if on_connected is not None:
            on_connected()

    client.on_connect = on_connect
    # 브로커가 잠시 안 될 때 프로세스를 죽이지 않고 백그라운드에서 계속 다시 접속한다
    client.reconnect_delay_set(min_delay=1, max_delay=30)
    client.connect_async(MQTT_HOST, port=MQTT_PORT)
    client.loop_start()
    return client


def publish_status(client: mqtt_client.Client, status: str, reason: str | None):
    payload = build_status_payload(DEVICE_ID, status, reason, time.time())
    return client.publish(status_topic(), payload, qos=1, retain=True)


def publish_alerts(client: mqtt_client.Client, outbox: AlertOutbox):
    for ts, expiry in outbox.take(time.time()):
        info = client.publish(
            alert_topic(),
            build_alert_payload(DEVICE_ID, ts),
            qos=1,
            properties=alert_properties(expiry),
        )
        delay = time.time() - ts
        if info.rc == mqtt_client.MQTT_ERR_SUCCESS:
            logger.info("낙상 감지 알림 전송 (감지 후 %.1f초)", delay)
        else:
            # 확인 직후 연결이 끊긴 경우 paho가 보관했다가 재접속 후 보낸다.
            # 이때는 메시지의 ts와 MQTT 만료 시간으로 앱이 늦은 알림을 가려낸다.
            logger.error("낙상 감지 알림: 브로커 연결 끊김, 재접속 후 전송 (rc=%s)", info.rc)


def shutdown_mqtt(client: mqtt_client.Client):
    """정상 종료할 때는 Last Will이 발행되지 않으므로 offline을 직접 남기고 끊는다."""
    try:
        if client.is_connected():
            publish_status(client, "offline", "알리미 종료").wait_for_publish(timeout=3)
    except (RuntimeError, ValueError) as e:
        logger.warning("offline 상태 발행 실패: %r", e)
    client.disconnect()
    client.loop_stop()


def main():
    if MQTT_HOST is None:
        logger.error("MQTT_HOST가 설정되지 않았습니다. .env에 알림을 보낼 브로커 주소를 넣으세요.")
        sys.exit(2)
    error = broker_security_error(MQTT_HOST, MQTT_TLS, MQTT_USER, MQTT_ALLOW_INSECURE)
    if error is not None:
        logger.error(error)
        sys.exit(2)

    classifier = model.Net()
    classifier.load_model()
    classifier.eval()

    # 컨슈머 그룹/오프셋 커밋 없이 항상 최신 레코드부터 읽는다.
    # 그룹 오프셋을 이어 읽으면 재시작 시 멈춰 있던 동안의 데이터를 처리해 지난 낙상에 알림이 간다.
    consumer = KafkaConsumer(
        AUDIO_TOPIC,
        CSI_TOPIC,
        group_id=None,
        bootstrap_servers=KAFKA_BOOTSTRAP,
        auto_offset_reset="latest",
        enable_auto_commit=False,
    )

    status = DeviceStatus()
    # on_connect는 paho 스레드에서 불리므로 플래그만 세우고 발행은 메인 루프에서 한다
    reconnected = threading.Event()
    alerter = connect_mqtt(on_connected=reconnected.set)
    # systemd가 SIGTERM으로 멈출 때도 finally에서 offline을 남긴다
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    throttle = AlertThrottle()
    vote = FallVote()
    outbox = AlertOutbox()
    buffer = SignalBuffer()
    problems = ProblemLog()
    last_inference = 0.0
    disconnected_logged = False

    try:
        while True:
            for partition, messages in consumer.poll(timeout_ms=100).items():
                for message in messages:
                    try:
                        record = json.loads(message.value.decode("utf-8"))
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        problems.count(f"{partition.topic} JSON 파싱 오류")
                        continue
                    reason = buffer.add(partition.topic, record)
                    if reason is not None:
                        problems.count(reason)

            for ts in outbox.drop_expired(time.time()):
                logger.error(
                    "낙상 감지 알림 버림: %g초 안에 브로커에 연결되지 않음 (감지 시각 %s)",
                    outbox.expiry,
                    time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)),
                )
            if alerter.is_connected():
                disconnected_logged = False
                if reconnected.is_set():
                    reconnected.clear()
                    status.force()
                publish_alerts(alerter, outbox)
                if status.should_publish(time.monotonic()):
                    publish_status(alerter, status.status, status.reason)
            elif outbox.pending and not disconnected_logged:
                disconnected_logged = True
                logger.error(
                    "낙상 감지 알림: 브로커 연결 끊김, %g초 안에 재접속하면 전송", outbox.expiry
                )

            problems.flush(time.monotonic())
            if time.monotonic() - last_inference < INFERENCE_INTERVAL:
                continue
            last_inference = time.monotonic()

            window = buffer.latest_window(time.time())
            if window is None:
                if buffer.skip_reason is not None:
                    problems.count(f"추론 건너뜀: {buffer.skip_reason}")
                    status.problem(last_inference, buffer.skip_reason)
                    vote.reset()  # 끊긴 데이터 앞뒤의 판정을 이어서 세지 않는다
                continue
            detected_at = time.time()
            try:
                predicted = classifier.predict(torch.from_numpy(window).unsqueeze(0))
            except Exception as e:
                problems.count(f"추론 오류: {e!r}")
                status.problem(last_inference, f"추론 오류: {e!r}")
                continue
            status.ok(last_inference)
            elapsed = time.monotonic() - last_inference
            if elapsed > INFERENCE_INTERVAL:
                problems.count(f"추론이 {INFERENCE_INTERVAL * 1000:g}ms보다 오래 걸림")
            if vote.add(predicted.item() == 1) and throttle.should_alert(time.monotonic()):
                outbox.add(detected_at)
                if alerter.is_connected():
                    publish_alerts(alerter, outbox)
    except KeyboardInterrupt:
        pass
    finally:
        shutdown_mqtt(alerter)


if __name__ == "__main__":
    main()
