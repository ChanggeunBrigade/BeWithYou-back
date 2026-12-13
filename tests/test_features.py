import numpy as np
import pandas as pd
import pytest

import dataload
import features
from features import CSI_COLUMNS, N_SUBCARRIERS, SUBCARRIER_INDEX

START = 1_700_000_000.0
NULL = [0, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37]  # DC와 가드 밴드 (LLTF 배열 위치)


def synthetic_csi(n, seed=0, gaps=()):
    """
    서브캐리어마다 다른 '진짜' 위상(사람 움직임)에 패킷마다 무작위 오프셋과 기울기를 더하고
    ±π로 감은 원본 위상을 만든다. 시각은 약 100Hz에 지터, gaps의 (시작, 끝) 초 구간은 비운다.
    """
    rng = np.random.default_rng(seed)
    k = SUBCARRIER_INDEX.astype(np.float64)
    amp = rng.uniform(5, 30, (n, N_SUBCARRIERS))
    amp[:, NULL] = 0
    true = 0.4 * np.sin(k / 6.0 + rng.uniform(0, 1, (n, 1)))
    slope = rng.uniform(-0.6, 0.6, (n, 1))
    offset = rng.uniform(-np.pi, np.pi, (n, 1))
    phase = np.angle(np.exp(1j * (true + slope * k + offset)))
    phase[:, NULL] = 0
    ts = START + np.arange(n) * 0.01 + rng.uniform(-0.004, 0.004, n)
    keep = np.ones(n, dtype=bool)
    for lo, hi in gaps:
        keep &= ~((ts >= START + lo) & (ts < START + hi))
    values = np.concatenate([amp, phase], axis=1).astype(np.float32)
    return ts[keep], values[keep], true[keep]


def detrend(true, valid):
    """진짜 위상에서 유효 서브캐리어에 대한 최소제곱 직선을 뺀 것 (정제의 기대값)"""
    k = SUBCARRIER_INDEX[valid].astype(np.float64)
    design = np.stack([k, np.ones_like(k)], axis=1)
    coef = np.linalg.lstsq(design, true[:, valid].T, rcond=None)[0]
    out = np.zeros_like(true)
    out[:, valid] = true[:, valid] - (design @ coef).T
    return out


def test_sanitize_removes_offset_and_slope():
    _, values, true = synthetic_csi(300)
    sanitized = features.sanitize_phase(values[:, :N_SUBCARRIERS], values[:, N_SUBCARRIERS:])
    valid = values[0, :N_SUBCARRIERS] > 0
    # 감긴 원본 위상과 무작위 오프셋/기울기에도 진짜 위상의 모양이 그대로 남는다
    assert np.allclose(sanitized, detrend(true, valid), atol=1e-4)
    assert np.all(sanitized[:, ~valid] == 0)  # 진폭 0인 서브캐리어는 0


def test_sanitize_is_independent_per_packet():
    _, values, _ = synthetic_csi(97, seed=3)
    whole = features.csi_features(values)
    rows = np.concatenate([features.csi_features(values[i : i + 1]) for i in range(len(values))])
    chunks = np.concatenate([features.csi_features(values[i : i + 10]) for i in range(0, 97, 10)])
    assert np.array_equal(whole, rows) and np.array_equal(whole, chunks)
    assert np.array_equal(whole[:, :N_SUBCARRIERS], values[:, :N_SUBCARRIERS])  # 진폭은 그대로


def test_sanitize_edge_cases():
    amp = np.zeros((3, N_SUBCARRIERS))
    amp[1, 5] = 1.0  # 유효 서브캐리어 하나: 기울기를 알 수 없음
    amp[2] = 2.0
    phase = np.full((3, N_SUBCARRIERS), 3.0)
    out = features.sanitize_phase(amp, phase)
    assert out.dtype == np.float32 and np.isfinite(out).all()
    assert np.allclose(out, 0, atol=1e-6)  # 상수 위상 = 오프셋뿐


def test_phase_near_pi_is_not_averaged_as_wrapped_angle():
    # 같은 격자의 두 패킷이 오프셋만 달라 원본 위상이 +π 근처와 -π 근처로 갈린 경우:
    # 원본을 평균내면 0 근처의 엉뚱한 값이 되지만 정제 후에는 두 패킷이 같은 모양이다
    k = SUBCARRIER_INDEX.astype(np.float64)
    shape = 0.2 * np.cos(k / 4.0)
    amp = np.full((2, N_SUBCARRIERS), 10.0)
    phase = np.angle(np.exp(1j * (shape + np.array([[np.pi - 0.05], [-np.pi + 0.05]]))))
    values = np.concatenate([amp, phase], axis=1)
    bins, grid = features.resample_csi_arrays([START + 0.001, START + 0.002], values)
    assert len(bins) == 1
    expected = detrend(shape[None, :], np.ones(N_SUBCARRIERS, dtype=bool))[0]
    assert np.allclose(grid[0, N_SUBCARRIERS:], expected, atol=1e-5)


def old_to_grid(frame):
    """위상 정제 이전의 pandas 격자화 (평균 + 200ms 이하 결측만 보간)"""
    bins = frame.index.asi8 // features.STEP_NS
    gridded = frame.groupby(bins).mean()
    full = np.arange(gridded.index.min(), gridded.index.max() + 1)
    gridded = gridded.reindex(full)
    data = gridded.notna().all(axis=1).to_numpy()
    filled = gridded.interpolate(limit_area="inside")
    # 데이터가 있는 격자 사이 간격이 limit + 1 이하인 빈칸만 남긴다
    data_pos = np.flatnonzero(data)
    keep = data.copy()
    for a, b in zip(data_pos[:-1], data_pos[1:]):
        if 1 < b - a <= features.INTERPOLATE_LIMIT + 1:
            keep[a + 1 : b] = True
    return full[keep], filled.to_numpy()[keep]


def test_grid_matches_old_pandas_semantics():
    ts, values, _ = synthetic_csi(3000, seed=5, gaps=[(5.0, 5.15), (10.0, 13.0)])
    features_ = features.csi_features(values)
    bins, grid = features.grid_arrays(ts, features_)
    frame = pd.DataFrame(features_, columns=CSI_COLUMNS, index=features.to_index(ts))
    old_bins, old_grid = old_to_grid(frame)
    assert np.array_equal(bins, old_bins)
    assert np.allclose(grid, old_grid, rtol=1e-5, atol=1e-5)
    # 3초 결측은 지어내지 않는다
    gap = (bins > features.to_bins([START + 10.1])[0]) & (
        bins < features.to_bins([START + 12.9])[0]
    )
    assert not gap.any()


def iter_rows(ts, values):
    for t, row in zip(ts, values):
        yield float(t), row[:N_SUBCARRIERS].tolist(), row[N_SUBCARRIERS:].tolist()


@pytest.mark.parametrize("chunk_rows", [1, 7, 64, 333, 1000])
def test_chunked_csi_equals_unchunked(chunk_rows, monkeypatch):
    # 묶음 경계에 짧은 결측(보간)과 긴 결측, ts 뒤섞임이 걸쳐도 한꺼번에 처리한 것과 같다
    ts, values, _ = synthetic_csi(2500, seed=7, gaps=[(3.0, 3.12), (6.0, 9.0), (15.0, 15.05)])
    rng = np.random.default_rng(1)
    order = np.argsort(ts + rng.uniform(0, 0.05, len(ts)), kind="stable")  # DB time 순서 흉내
    ts, values = ts[order], values[order]
    expected_bins, expected = features.resample_csi_arrays(ts, values)

    # 확정을 늦추는 거리를 줄여 묶음마다 실제로 격자가 확정/전달되게 한다
    monkeypatch.setattr(
        dataload, "GridAccumulator", lambda n: features.GridAccumulator(n, hold_bins=20)
    )
    bins, grid = dataload.build_csi_arrays(iter_rows(ts, values), chunk_rows=chunk_rows)
    assert np.array_equal(bins, expected_bins)
    assert np.array_equal(grid, expected)  # 비트 단위로 같음

    frame = dataload.build_csi_frame(iter_rows(ts, values), chunk_rows=chunk_rows)
    pd.testing.assert_frame_equal(frame, features.resample_csi(ts, values))


def test_very_late_rows_are_dropped_and_counted():
    accumulator = features.GridAccumulator(1, hold_bins=10)
    accumulator.add(np.arange(100), np.ones((100, 1), dtype=np.float32))
    accumulator.add(np.array([5, 200]), np.ones((2, 1), dtype=np.float32))
    bins, _ = accumulator.finish()
    assert accumulator.dropped == 1
    assert list(bins[-1:]) == [200] and len(bins) == 101


def test_build_csi_skips_malformed_rows():
    ts, values, _ = synthetic_csi(50)
    rows = list(iter_rows(ts, values))
    rows[3] = (rows[3][0], rows[3][1][:10], rows[3][2])  # 서브캐리어 수 불일치
    rows[4] = (rows[4][0], None, rows[4][2])
    rows[5] = (rows[5][0], [None] * N_SUBCARRIERS, rows[5][2])
    keep = np.ones(50, dtype=bool)
    keep[3:6] = False
    bins, grid = dataload.build_csi_arrays(iter(rows), chunk_rows=8)
    expected_bins, expected = features.resample_csi_arrays(ts[keep], values[keep])
    assert np.array_equal(bins, expected_bins) and np.array_equal(grid, expected)


def test_to_ns_matches_pandas():
    rng = np.random.default_rng(0)
    on_grid = START + np.round(rng.uniform(0, 1e5, 20000), 2)
    ts = np.concatenate(
        [START + rng.uniform(0, 1e5, 20000), on_grid, on_grid + 1e-9, on_grid - 1e-9]
    )
    expected = pd.to_datetime(ts, unit="s").as_unit("ns").asi8
    assert np.array_equal(features.to_ns(ts), expected)
    assert features.to_index(ts).equals(
        pd.DatetimeIndex(pd.to_datetime(ts, unit="s")).as_unit("ns")
    )
