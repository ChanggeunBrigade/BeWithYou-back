import json

import numpy as np
import pytest

from alerter import (
    AUDIO_TOPIC,
    CSI_TOPIC,
    AlertOutbox,
    AlertThrottle,
    DeviceStatus,
    FallVote,
    ProblemLog,
    SignalBuffer,
    alert_properties,
    alert_topic,
    broker_security_error,
    build_alert_payload,
    build_status_payload,
    is_loopback_host,
    status_topic,
)
from audio import StreamWatchdog, block_rms
from features import N_FEATURES, N_SUBCARRIERS, WINDOW_SIZE

START = 1_700_000_000.0


def fill(buffer, seconds, csi_until=None, start=START):
    for i in range(int(seconds * 100)):
        ts = start + i / 100
        assert buffer.add(AUDIO_TOPIC, {"ts": ts, "rms": 0.2}) is None
        if i % 2 == 0 and (csi_until is None or ts <= start + csi_until):
            amplitudes = [float(i)] * N_SUBCARRIERS
            record = {"ts": ts, "amplitudes": amplitudes, "phases": [0.5] * N_SUBCARRIERS}
            assert buffer.add(CSI_TOPIC, record) is None


def test_window_matches_model_input():
    buffer = SignalBuffer()
    fill(buffer, seconds=2.5)
    window = buffer.latest_window(now=START + 2.5)
    assert window.shape == (N_FEATURES, WINDOW_SIZE)
    assert np.allclose(window[0], 0.2)  # 오디오 RMS 채널이 맨 앞
    # 모든 서브캐리어에 같은 위상은 패킷별 오프셋이므로 위상 보정에서 제거된다
    assert np.allclose(window[1 + N_SUBCARRIERS :], 0.0, atol=1e-6)


def test_not_enough_data():
    buffer = SignalBuffer()
    fill(buffer, seconds=1.0)
    assert buffer.latest_window(now=START + 1.0) is None
    assert "연속된" in buffer.skip_reason


def test_window_ends_where_both_streams_exist():
    buffer = SignalBuffer()
    fill(buffer, seconds=3.0, csi_until=2.0)
    window = buffer.latest_window(now=START + 3.0)
    # CSI가 끊긴 뒤의 구간을 마지막 값으로 채우지 않는다
    assert window[1, -1] == 200.0


def test_stale_data_is_not_inferred():
    buffer = SignalBuffer(max_lag=3.0)
    fill(buffer, seconds=2.5)
    # 센서가 멈춘 뒤(또는 재시작 후 지난 데이터)에는 추론하지 않는다
    assert buffer.latest_window(now=START + 60) is None
    assert "초 넘게 없음" in buffer.skip_reason


def test_one_stream_stopped():
    buffer = SignalBuffer(max_lag=1.0)
    fill(buffer, seconds=5.0, csi_until=2.0)
    assert buffer.latest_window(now=START + 5.0) is None
    assert buffer.skip_reason.startswith("CSI")


def test_same_window_is_not_inferred_twice():
    buffer = SignalBuffer()
    fill(buffer, seconds=2.5)
    assert buffer.latest_window(now=START + 2.5) is not None
    assert buffer.latest_window(now=START + 2.6) is None
    assert buffer.skip_reason is None  # 문제 상황이 아니라 새 데이터를 기다리는 것
    fill(buffer, seconds=0.1, start=START + 2.5)
    assert buffer.latest_window(now=START + 2.6) is not None


def test_rejects_malformed_records():
    buffer = SignalBuffer()
    assert buffer.add(AUDIO_TOPIC, {"rms": 0.1}) is not None  # ts 없음
    bad_csi = {"ts": START, "amplitudes": [1.0] * 10, "phases": [0.0] * 10}
    assert "서브캐리어" in buffer.add(CSI_TOPIC, bad_csi)
    assert buffer.add("unknown", {"ts": START}) is not None


def test_prune_keeps_recent_data_only():
    buffer = SignalBuffer(horizon=1.0)
    fill(buffer, seconds=5.0)
    buffer.prune()
    assert buffer.audio[-1][0] - buffer.audio[0][0] <= 1.0


def test_problem_log_aggregates():
    problems = ProblemLog(interval=10)
    # monotonic() 값에 따라 (t + 10) - t < 10이 될 수 있어 정확히 표현되는 값으로 고정한다
    problems.last_flush = 1000.0
    for _ in range(50):
        problems.count("CSI 서브캐리어 수 불일치")
    assert problems.flush(problems.last_flush + 1) == []
    assert problems.flush(problems.last_flush + 10) == ["CSI 서브캐리어 수 불일치 (50회/10초)"]
    assert problems.flush(problems.last_flush + 10) == []


def test_alert_throttle():
    throttle = AlertThrottle(cooldown=30)
    assert throttle.should_alert(100.0)
    assert not throttle.should_alert(110.0)
    assert throttle.should_alert(131.0)


def test_single_false_positive_does_not_alert():
    vote = FallVote(window=10, votes=5)
    assert not vote.add(True)
    assert not any(vote.add(False) for _ in range(9))
    assert [vote.add(True) for _ in range(5)] == [False] * 4 + [True]
    vote.reset()
    assert not vote.add(True)


def test_topics_include_device_id():
    assert alert_topic("pi-1", "bewithyou") == "bewithyou/pi-1/alert"
    assert status_topic("pi-1", "home") == "home/pi-1/status"


def test_alert_payload():
    payload = json.loads(build_alert_payload("pi-1", START + 0.25).decode("utf-8"))
    assert payload == {"v": 1, "type": "fall", "device": "pi-1", "ts": START + 0.25}


def test_status_payload():
    payload = json.loads(build_status_payload("pi-1", "degraded", "CSI 데이터 없음", START))
    assert payload == {
        "v": 1,
        "device": "pi-1",
        "status": "degraded",
        "reason": "CSI 데이터 없음",
        "ts": START,
    }
    online = json.loads(build_status_payload("pi-1", "online", None, START))
    assert online["reason"] is None
    with pytest.raises(ValueError):
        build_status_payload("pi-1", "broken", None, START)


def test_alert_properties_set_expiry():
    assert alert_properties(60).MessageExpiryInterval == 60
    assert alert_properties(0).MessageExpiryInterval == 1  # 0이면 만료 없음이 되므로 최소 1초


def test_status_waits_for_first_result():
    status = DeviceStatus(interval=30, degrade_after=5)
    assert not status.should_publish(0.0)  # 아직 판단 전에는 발행하지 않는다
    status.ok(1.0)
    assert status.status == "online"
    assert status.should_publish(1.0)
    assert not status.should_publish(1.1)


def test_status_degrades_only_after_persistent_problem():
    status = DeviceStatus(interval=30, degrade_after=5)
    status.ok(0.0)
    assert status.should_publish(0.0)
    status.problem(1.0, "CSI 데이터가 3초 넘게 없음")
    status.problem(5.0, "CSI 데이터가 3초 넘게 없음")
    assert status.status == "online"
    assert not status.should_publish(5.0)
    status.problem(6.0, "CSI 데이터가 3초 넘게 없음")
    assert status.status == "degraded"
    assert status.reason == "CSI 데이터가 3초 넘게 없음"
    assert status.should_publish(6.0)
    # degraded가 이어지는 동안 매 루프 발행하지 않는다
    status.problem(6.1, "오디오 데이터가 3초 넘게 없음")
    assert not status.should_publish(6.1)
    assert status.reason == "오디오 데이터가 3초 넘게 없음"  # 다음 하트비트에 담긴다
    status.ok(7.0)
    assert status.status == "online" and status.reason is None
    assert status.should_publish(7.0)


def test_brief_problems_do_not_flap():
    status = DeviceStatus(interval=30, degrade_after=5)
    status.ok(0.0)
    status.should_publish(0.0)
    for t in range(1, 20):
        status.problem(t, "연속된 1.8초 구간이 아직 없음")
        status.ok(t + 0.5)
    assert status.status == "online"
    assert not status.should_publish(19.5)


def test_status_heartbeat_and_force():
    status = DeviceStatus(interval=30, degrade_after=5)
    status.ok(0.0)
    assert status.should_publish(0.0)
    assert not status.should_publish(29.0)
    assert status.should_publish(30.0)
    status.force()  # 재접속 후 Last Will(offline)을 덮어쓴다
    assert status.should_publish(31.0)
    assert not status.should_publish(32.0)


def test_alert_outbox_drops_stale_alerts():
    outbox = AlertOutbox(expiry=60)
    outbox.add(START)
    outbox.add(START + 50)
    assert outbox.drop_expired(START + 70) == [START]
    assert outbox.take(START + 70) == [(START + 50, 40)]  # 남은 유효 시간만큼만 만료 시간을 준다
    assert outbox.take(START + 70) == []


def test_loopback_host():
    assert is_loopback_host("localhost")
    assert is_loopback_host("127.0.0.1")
    assert is_loopback_host("::1")
    assert is_loopback_host("[::1]")
    assert not is_loopback_host("osm-oracle.kro.kr")
    assert not is_loopback_host("100.64.0.1")


def test_insecure_external_broker_is_refused():
    error = broker_security_error("broker.example.com", tls=False, user=None, allow_insecure=False)
    assert error is not None and "MQTT_ALLOW_INSECURE" in error
    assert broker_security_error("broker.example.com", True, None, False) is not None
    assert broker_security_error("broker.example.com", False, "pi", False) is not None
    assert broker_security_error("broker.example.com", True, "pi", False) is None
    # 명시적으로 허용했거나 이 기기 안의 브로커면 시작한다
    assert broker_security_error("broker.example.com", False, None, True) is None
    assert broker_security_error("localhost", False, None, False) is None


def test_audio_block_rms():
    samples = np.concatenate([np.full(441, 0.5), np.full(441, -0.25), np.ones(10)])
    assert np.allclose(block_rms(samples, 44100, 0.01), [0.5, 0.25])


def test_audio_watchdog():
    watchdog = StreamWatchdog(now=0.0, timeout=5)
    assert watchdog.problem(4.0, active=True) is None
    assert "콜백" in watchdog.problem(6.0, active=True)  # 시작 후 콜백이 한 번도 없음
    watchdog.beat(6.0)
    assert watchdog.problem(10.0, active=True) is None
    assert "스트림" in watchdog.problem(10.0, active=False)
    assert watchdog.problem(11.5, active=True) is not None
