"""SignalBuffer(실시간 numpy 경로)가 학습 경로(build_signal_frame)와 같은 윈도우를 만드는지"""

import numpy as np
import pandas as pd
from test_features import synthetic_csi

from alerter import AUDIO_TOPIC, CSI_TOPIC, SignalBuffer
from features import (
    N_FEATURES,
    N_SUBCARRIERS,
    WINDOW_SIZE,
    build_signal_frame,
    contiguous_window_starts,
    csi_features,
    resample_audio,
    resample_csi,
    to_index,
)

START = 1_700_000_000.0


def training_window(audio, csi, end_ts):
    """학습과 같은 pandas 경로로, 지금까지 들어온 모든 레코드에서 end_ts까지의 윈도우"""
    frame = build_signal_frame(resample_audio(*zip(*audio)), resample_csi(*zip(*csi)))
    window = frame.loc[: to_index([end_ts])[0]].iloc[-WINDOW_SIZE:]
    if len(contiguous_window_starts(window.index, WINDOW_SIZE, stride=1)) == 0:
        return None
    return window.to_numpy(dtype=np.float32).T


def test_window_equals_training_path():
    rng = np.random.default_rng(0)
    seconds = 20.0
    csi_ts, csi_values, _ = synthetic_csi(
        int(seconds * 100), seed=11, gaps=[(4.0, 4.15), (8.0, 9.5), (13.0, 13.21)]
    )
    audio_ts = START + np.arange(int(seconds * 100)) * 0.01 + rng.uniform(0, 0.002, 2000)
    audio_ts = audio_ts[~((audio_ts >= START + 11.0) & (audio_ts < START + 11.1))]
    audio_rms = rng.uniform(0, 1, len(audio_ts))

    buffer = SignalBuffer()
    audio_all, csi_all = [], []
    ai = ci = 0
    compared = skipped = 0
    last_end = None
    for now in START + np.arange(0.5, seconds, 0.1):
        while ai < len(audio_ts) and audio_ts[ai] <= now:
            assert buffer.add(AUDIO_TOPIC, {"ts": audio_ts[ai], "rms": audio_rms[ai]}) is None
            audio_all.append((audio_ts[ai], float(audio_rms[ai]) ** 2))
            ai += 1
        while ci < len(csi_ts) and csi_ts[ci] <= now:
            amplitudes, phases = csi_values[ci, :N_SUBCARRIERS], csi_values[ci, N_SUBCARRIERS:]
            record = {
                "ts": csi_ts[ci],
                "amplitudes": amplitudes.tolist(),
                "phases": phases.tolist(),
            }
            assert buffer.add(CSI_TOPIC, record) is None
            csi_all.append((csi_ts[ci], np.asarray(record["amplitudes"] + record["phases"])))
            ci += 1

        window = buffer.latest_window(now)
        if buffer.skip_reason is not None and "초 넘게 없음" in buffer.skip_reason:
            continue  # 긴 결측 중: 학습 경로와 비교할 윈도우가 없다
        end_ts = min(audio_all[-1][0], csi_all[-1][0])
        if last_end is not None and end_ts <= last_end:
            assert window is None and buffer.skip_reason is None  # 새 데이터 없음
            continue
        expected = training_window(audio_all, csi_all, end_ts)
        if expected is None:
            assert window is None and "연속된" in buffer.skip_reason
            skipped += 1
        else:
            assert window is not None and window.shape == (N_FEATURES, WINDOW_SIZE)
            assert window.dtype == np.float32
            assert np.array_equal(window, expected)  # 비트 단위로 같음
            compared += 1
            last_end = end_ts
    assert compared > 100 and skipped > 10


def test_csi_feature_cache_follows_prune():
    buffer = SignalBuffer(horizon=1.0)
    ts, values, _ = synthetic_csi(500, seed=2)
    for t, row in zip(ts, values):
        buffer.add(AUDIO_TOPIC, {"ts": t, "rms": 0.1})
        record = {"ts": t, "amplitudes": row[:64].tolist(), "phases": row[64:].tolist()}
        buffer.add(CSI_TOPIC, record)
        if len(buffer.csi) % 37 == 0:
            buffer.latest_window(t)
    buffer.latest_window(ts[-1])
    assert len(buffer._csi_features) == len(buffer.csi)
    cached = np.stack(list(buffer._csi_features))
    recent = pd.Index(ts).get_indexer([t for t, _ in buffer.csi])
    assert np.array_equal(cached, csi_features(values[recent]))
