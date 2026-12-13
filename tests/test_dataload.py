import math

import numpy as np
import pytest

import dataload
import features
from features import N_FEATURES, N_SUBCARRIERS, WINDOW_SIZE

START = 1_700_000_000.0


class FakeDatabase:
    """database.Database와 같은 결과를 내는 메모리 구현 (기간 필터는 무시)"""

    def __init__(self, tables):
        self.tables = tables

    def get_audio_power(self, step, start=None, end=None):
        buckets = {}
        for _, _, record in self.tables["audio"]:
            bucket = math.floor(record["ts"] / step)
            buckets.setdefault(bucket, []).append(features.audio_record_to_power(record))
        return [(bucket, float(np.mean(values))) for bucket, values in sorted(buckets.items())]

    def iter_csi(self, start=None, end=None):
        for _, _, record in self.tables["tcpdump"]:
            yield record["ts"], record["amplitudes"], record["phases"]

    def get_labels(self, start=None, end=None):
        return self.tables["label"]


def make_tables(seconds=5.0, fall_from=None):
    audio = [
        ("audio.data", None, {"ts": START + i / 1000, "data": float(np.sin(i))})
        for i in range(int(seconds * 1000))
    ]
    csi = [
        (
            "tcpdump.data",
            None,
            {
                "ts": START + i / 50,
                "amplitudes": [float(i)] * N_SUBCARRIERS,
                "phases": [0.5] * N_SUBCARRIERS,
            },
        )
        for i in range(int(seconds * 50))
    ]
    # Database.get_labels와 같이 (epoch 초, 라벨)
    label = [
        (START + i / 10, int(fall_from is not None and i / 10 >= fall_from))
        for i in range(int(seconds * 10))
    ]
    return {"audio": audio, "tcpdump": csi, "label": label}


@pytest.fixture
def make_dataset(monkeypatch):
    def factory(**kwargs):
        tables = make_tables(**kwargs)
        monkeypatch.setattr(dataload.database, "Database", lambda: FakeDatabase(tables))
        return dataload.TrainDataset()

    return factory


def test_dataset_is_not_empty_and_has_model_shape(make_dataset):
    dataset = make_dataset(seconds=5.0)
    assert len(dataset) > 0
    x, y = dataset[0]
    assert tuple(x.shape) == (N_FEATURES, WINDOW_SIZE)
    assert y == 0.0


def test_channel_order_is_audio_then_amplitudes_then_phases(make_dataset):
    dataset = make_dataset(seconds=5.0)
    x, _ = dataset[0]
    # 위상 채널은 상수 0.5(패킷 공통 오프셋)라 정제 후 0, 진폭은 증가, 오디오는 -1~1 범위
    assert np.allclose(x[1 + N_SUBCARRIERS :].numpy(), 0.0, atol=1e-6)
    assert x[1, -1] > x[1, 0]
    assert np.abs(x[0].numpy()).max() <= 1.0


def test_fall_label(make_dataset):
    dataset = make_dataset(seconds=5.0, fall_from=3.0)
    assert dataset.y[0] == 0.0
    assert dataset.y[-1] == 1.0


def test_windows_do_not_span_gaps():
    import pandas as pd

    index = pd.date_range("2024-01-01", periods=400, freq="10ms")
    index = index.delete(range(200, 210))  # 100ms 결측
    starts = features.contiguous_window_starts(index, WINDOW_SIZE, stride=1)
    for s in starts:
        assert index[s + WINDOW_SIZE - 1] - index[s] == pd.Timedelta("1790ms")


def test_sparse_labels_are_extended():
    import pandas as pd

    index = features.to_index(START + np.arange(1000) / 100)  # 10초
    labeled = dataload.label_signal(index, [(START + 1.0, 0), (START + 9.0, 1)])
    assert labeled.iloc[0] == 0.0  # 첫 라벨 앞쪽은 뒤 라벨로 채움
    assert labeled.iloc[500] == 0.0  # 앞 라벨이 5초 이내
    assert labeled.iloc[-1] == 1.0
    assert labeled.index.equals(index)
    far = dataload.label_signal(index, [(START + 100.0, 1)])
    assert far.isna().all() and isinstance(far, pd.Series)


def test_long_gap_is_not_interpolated(monkeypatch):
    tables = make_tables(seconds=10.0)
    # CSI가 3~6초 사이 3초 동안 끊긴 경우: 그 구간은 보간으로 지어내지 않는다
    tables["tcpdump"] = [r for r in tables["tcpdump"] if not 3.0 <= r[2]["ts"] - START < 6.0]
    monkeypatch.setattr(dataload.database, "Database", lambda: FakeDatabase(tables))
    dataset = dataload.TrainDataset(stride=1)
    ts = dataset.index.asi8 / 1e9 - START
    assert not ((ts > 3.1) & (ts < 5.9)).any()
    for s in dataset.starts:
        assert not (ts[s] < 3.0 < ts[s + WINDOW_SIZE - 1])


def test_short_gap_is_interpolated():
    csi = features.resample_csi(
        [START + 0.005, START + 0.105], [np.zeros(2 * N_SUBCARRIERS), np.ones(2 * N_SUBCARRIERS)]
    )
    assert len(csi) == 11
    assert np.isclose(csi["amplitudes_0"].iloc[5], 0.5)


def test_grid_does_not_span_long_gaps():
    # 하루 간격의 두 레코드가 864만 행짜리 격자를 만들지 않는다
    csi = features.resample_csi([START, START + 86400], np.zeros((2, 2 * N_SUBCARRIERS)))
    assert len(csi) == 2


def test_legacy_raw_audio_becomes_rms(make_dataset):
    dataset = make_dataset(seconds=5.0)
    # 예전 형식(샘플 하나씩 `data`)도 10ms 구간 RMS로 변환된다: sin 파형이라 0보다 크다
    assert (dataset.x[0] > 0.1).all()


def test_fall_labels_spread_only_one_second():
    import pandas as pd

    index = features.to_index(START + np.arange(2000) / 100)  # 20초
    labeled = dataload.label_signal(index, [(START + 2.0, 0), (START + 10.0, 1)])
    t = index.asi8 / 1e9 - START
    # 평상시 라벨은 앞뒤 5초까지
    assert (labeled[(t >= 0) & (t <= 7.0)] == 0).all()
    # 낙상 라벨은 앞뒤 1초까지만: 낙상 뒤 가만히 누워 있는 구간까지 낙상이 되지 않는다
    assert (labeled[(t >= 9.0) & (t <= 11.0)] == 1).all()
    assert labeled[(t > 11.0) | ((t > 7.0) & (t < 9.0))].isna().all()
    assert isinstance(labeled, pd.Series) and labeled.index.equals(index)


def test_fall_label_does_not_borrow_older_normal_label():
    index = features.to_index(START + np.arange(1000) / 100)
    labeled = dataload.label_signal(index, [(START + 1.0, 0), (START + 3.0, 1)])
    t = index.asi8 / 1e9 - START
    # 4초 이후 가장 가까운 앞 라벨은 낙상(1초 밖)이므로 3초 전 평상시 라벨로 채우지 않는다
    assert labeled[t > 4.0].isna().all()
    assert (labeled[(t >= 1.0) & (t < 2.0)] == 0).all()  # 평상시 라벨 바로 뒤는 평상시
    assert (labeled[(t >= 3.0) & (t <= 4.0)] == 1).all()


def test_dense_fall_labels(make_dataset):
    # labeler.py의 S 키처럼 1초를 촘촘히 낙상으로 라벨링한 경우 그 앞뒤 1초까지만 낙상
    dataset = make_dataset(seconds=12.0)
    db = dataload.database.Database()
    db.tables["label"] = [
        (START + i / 10, int(50 <= i < 60)) for i in range(0, 120) if not 60 <= i < 80
    ]
    dataset = dataload.TrainDataset(stride=1)
    t = dataset.index.asi8 / 1e9 - START
    falls = dataset.y > 0
    # 낙상 구간은 5~6.9초 (앞쪽은 바로 앞 평상시 라벨, 6.9~8초는 8초의 평상시 라벨이 채움)
    ends = t[dataset.starts + WINDOW_SIZE - 1]
    assert falls.any() and (ends[falls] > 5.2).all() and (ends[falls] < 6.9 + 1.8).all()


def test_dataset_matches_dataframe_path(make_dataset):
    import pandas as pd

    dataset = make_dataset(seconds=6.0)
    db = dataload.database.Database()
    step = 0.01
    frame = features.build_signal_frame(
        dataload.build_audio_frame(db.get_audio_power(step), step),
        dataload.build_csi_frame(db.iter_csi()),
    )
    labels = dataload.label_signal(frame.index, db.get_labels())
    frame = frame[labels.notna().to_numpy()]
    assert dataset.index.equals(frame.index)
    assert np.array_equal(dataset.x.numpy(), frame.to_numpy(dtype=np.float32).T)
    assert isinstance(frame, pd.DataFrame)
