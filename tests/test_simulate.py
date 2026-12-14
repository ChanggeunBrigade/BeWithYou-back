import numpy as np
import pytest

from esp import parse_csi
from features import (
    FEATURE_COLUMNS,
    N_SUBCARRIERS,
    WINDOW_SIZE,
    audio_record_to_power,
    build_signal_frame,
    contiguous_window_starts,
    csi_features,
    csi_record_to_values,
    resample_audio,
    resample_csi,
)
from simulate import VALID, Simulator, audio_records, csi_line, csi_records

T0 = 1_700_000_000.0


def concat(chunks):
    return (
        np.concatenate([c.csi_ts for c in chunks]),
        np.concatenate([c.csi_iq for c in chunks]),
        np.concatenate([c.audio_ts for c in chunks]),
        np.concatenate([c.audio_rms for c in chunks]),
    )


def advance_to(sim: Simulator, until: float, step: float = 0.5):
    chunks = []
    while sim.t < until - 1e-9:
        chunks.append(sim.advance(min(sim.t + step, until)))
    return chunks


def segment_window(chunks, kind):
    for chunk in chunks:
        for segment in chunk.segments:
            if segment.kind == kind:
                return segment.start, segment.end
    raise AssertionError(f"{kind} 구간 없음")


def test_csi_matches_esp32_format():
    sim = Simulator(T0, seed=3)
    csi_ts, iq, _, _ = concat(advance_to(sim, T0 + 10))
    assert iq.dtype == np.int8 and iq.shape[1] == 2 * N_SUBCARRIERS
    amplitudes = np.hypot(iq[:, 0::2].astype(float), iq[:, 1::2].astype(float))
    # DC와 가드 밴드는 0, 나머지는 int8 범위 안의 그럴듯한 크기
    assert (amplitudes[:, ~VALID] == 0).all()
    assert 10 < amplitudes[:, VALID].mean() < 40
    # 시리얼 한 줄 → esp.parse_csi → features 경로로 64 서브캐리어가 나온다
    record = parse_csi(csi_line(iq[0]))
    assert len(record["amplitudes"]) == len(record["phases"]) == N_SUBCARRIERS
    assert csi_record_to_values(record) is not None


def test_timing_like_real_sensors():
    sim = Simulator(T0, seed=4)
    csi_ts, _, audio_ts, _ = concat(advance_to(sim, T0 + 60))
    # CSI는 초당 100건 근처, 간격이 흔들리지만 보간 한도(200ms)를 넘는 끊김은 없다
    assert 85 < len(csi_ts) / 60 < 105
    gaps = np.diff(csi_ts)
    assert gaps.std() > 0.001
    assert gaps.max() < 0.2
    # 오디오는 정확히 10ms 간격
    assert len(audio_ts) == 6000
    assert np.allclose(np.diff(audio_ts), 0.01, rtol=0, atol=1e-6)


def test_phase_hardware_noise_is_removed_by_sanitize():
    sim = Simulator(T0, seed=5)
    sim.inject("idle")
    chunks = advance_to(sim, T0 + 2)
    records = [r for chunk in chunks for _, r in csi_records(chunk)]
    values = np.stack([csi_record_to_values(r) for r in records])
    raw = values[:, N_SUBCARRIERS:][:, VALID]
    clean = csi_features(values)[:, N_SUBCARRIERS:][:, VALID]
    # 원시 위상은 패킷마다 무작위 오프셋/기울기 때문에 이웃 패킷끼리도 크게 다르다
    raw_change = np.abs(np.angle(np.exp(1j * np.diff(raw, axis=0)))).mean()
    clean_change = np.abs(np.diff(clean, axis=0)).mean()
    assert raw_change > 1.0
    assert clean_change < 0.2


def test_fall_is_loud_and_moves_csi():
    sim = Simulator(T0, seed=6)
    sim.inject("idle")
    idle = advance_to(sim, T0 + 3)
    assert sim.inject("fall")
    fall = advance_to(sim, T0 + 4)
    _, idle_iq, _, idle_audio = concat(idle)
    fall_ts, fall_iq, _, fall_audio = concat(fall)

    def motion(iq):
        amp = np.hypot(iq[:, 0::2].astype(float), iq[:, 1::2].astype(float))[:, VALID]
        return np.abs(np.diff(amp, axis=0)).mean()

    start, end = segment_window(fall, "fall")
    during = (fall_ts >= start) & (fall_ts < end)
    assert fall_audio.max() > 10 * np.median(idle_audio)
    assert motion(fall_iq[during]) > 2 * motion(idle_iq)
    # 넘어진 뒤에는 누운 자세
    assert sim.posture == "lie"
    assert not sim.inject("fall")


def test_slam_is_loud_without_csi_motion():
    sim = Simulator(T0, seed=7)
    sim.inject("idle")
    idle = advance_to(sim, T0 + 3)
    sim.inject("slam")
    slam = advance_to(sim, T0 + 8)
    _, idle_iq, _, idle_audio = concat(idle)
    slam_ts, slam_iq, audio_ts, slam_audio = concat(slam)
    start, end = segment_window(slam, "slam")
    slam_iq = slam_iq[(slam_ts >= start) & (slam_ts < end)]
    slam_audio = slam_audio[(audio_ts >= start) & (audio_ts < end)]

    def amp_std(iq):
        return np.hypot(iq[:, 0::2].astype(float), iq[:, 1::2]).std(axis=0).mean()

    idle_std, slam_std = amp_std(idle_iq), amp_std(slam_iq)
    assert slam_audio.max() > 10 * np.median(idle_audio)
    assert slam_std < 1.5 * idle_std


def test_labels_cover_fall_densely():
    sim = Simulator(T0, seed=8)
    sim.inject("idle")
    chunks = advance_to(sim, T0 + 2)
    sim.inject("fall")
    chunks += advance_to(sim, T0 + 10)
    labels = [label for chunk in chunks for label in chunk.labels]
    start, end = segment_window(chunks, "fall")
    falls = [ts for ts, label in labels if label == 1]
    assert falls and min(falls) == pytest.approx(start) and max(falls) < end
    assert np.allclose(np.diff(falls), 0.1)
    normal = [ts for ts, label in labels if label == 0]
    assert all(not (start <= ts < end) for ts in normal)
    assert np.diff(sorted(ts for ts, _ in labels)).max() <= 0.5 + 1e-6


def test_labels_have_unique_microsecond_times():
    # label 테이블의 키(time)는 마이크로초 단위다. 구간 경계에서 겹치면 insert가 실패한다
    sim = Simulator(T0, seed=0, fall_every=120)
    chunks = advance_to(sim, T0 + 3600, step=60)
    times = [round(ts, 6) for chunk in chunks for ts, _ in chunk.labels]
    assert len(times) == len(set(times))


def test_random_falls_and_reproducible():
    a = concat(advance_to(Simulator(T0, seed=9, fall_every=60), T0 + 600, step=5))
    b = concat(advance_to(Simulator(T0, seed=9, fall_every=60), T0 + 600, step=5))
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    sim = Simulator(T0, seed=9, fall_every=60)
    chunks = advance_to(sim, T0 + 600, step=5)
    kinds = [s.kind for chunk in chunks for s in chunk.segments]
    assert 4 <= kinds.count("fall") <= 20
    assert {"walk", "idle", "lying", "getup"} <= set(kinds)


def test_feeds_model_windows():
    sim = Simulator(T0, seed=10, fall_every=20)
    chunks = advance_to(sim, T0 + 30)
    csi = [(ts, csi_record_to_values(r)) for c in chunks for ts, r in csi_records(c)]
    audio = [(ts, audio_record_to_power(r)) for c in chunks for ts, r in audio_records(c)]
    frame = build_signal_frame(
        resample_audio([t for t, _ in audio], [p for _, p in audio]),
        resample_csi([t for t, _ in csi], np.stack([v for _, v in csi])),
    )
    assert list(frame.columns) == FEATURE_COLUMNS
    assert not frame.isna().any().any()
    starts = contiguous_window_starts(frame.index, WINDOW_SIZE, 10)
    assert len(starts) > 200


def test_room_does_not_depend_on_seed_or_fall_rate():
    # 학습(history)과 실시간(live)은 시드와 낙상 간격이 달라도 같은 방이어야 한다
    a = Simulator(T0, seed=0, fall_every=120)
    b = Simulator(T0, seed=1, fall_every=0)
    c = Simulator(T0, seed=0, room=1)
    assert np.allclose(a.static, b.static) and a.scale == b.scale
    assert not np.allclose(a.static, c.static)
