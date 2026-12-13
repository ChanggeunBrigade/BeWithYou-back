import logging

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import database
from features import (
    CSI_COLUMNS,
    N_FEATURES,
    N_SUBCARRIERS,
    RESAMPLE_RATE,
    WINDOW_SIZE,
    GridAccumulator,
    bins_to_index,
    contiguous_window_starts,
    csi_features,
    join_bins,
    resample_audio_arrays,
    to_bins,
    to_index,
)

logger = logging.getLogger(__name__)

# 윈도우(180스텝) 안에서 낙상 라벨이 이 스텝 수를 넘으면 낙상 윈도우로 본다 (0.3초)
LABEL_THRESHOLD = 30
# 평상시 라벨을 앞뒤로 이어 붙이는 최대 거리 (5초). 프레임마다 라벨을 달지 않아도 되게 한다
LABEL_FILL = pd.Timedelta(RESAMPLE_RATE) * 500
# 낙상 라벨은 짧게만 이어 붙인다 (1초). 길게 이으면 낙상 뒤 누워 있는 구간까지 낙상이 되어
# 모델이 낙상 동작이 아니라 "가만히 누워 있음"을 배우게 된다. labeler.py의 S 키가
# 1초(10프레임)를 촘촘히 라벨링하므로 1초면 충분하다
FALL_LABEL_FILL = pd.Timedelta(RESAMPLE_RATE) * 100
# CSI를 DB에서 읽어 격자로 만드는 묶음 크기 (행). 메모리는 이 크기와 결과 격자에만 비례한다
CSI_CHUNK_ROWS = 8192


def build_audio_arrays(power_rows: list[tuple[int, float]], step: float):
    """Database.get_audio_power 결과(격자 번호, 평균 전력)로 오디오 RMS 채널을 만든다."""
    buckets = np.array([row[0] for row in power_rows], dtype=np.float64)
    # 격자 중앙 시각을 써서 부동소수점 오차로 이웃 격자에 들어가는 일이 없게 한다
    power = np.array([row[1] for row in power_rows], dtype=np.float32)
    return resample_audio_arrays((buckets + 0.5) * step, power)


def build_audio_frame(power_rows: list[tuple[int, float]], step: float) -> pd.DataFrame:
    """build_audio_arrays 결과를 features.resample_audio와 같은 모양의 DataFrame으로"""
    bins, values = build_audio_arrays(power_rows, step)
    return pd.DataFrame(values, columns=["audio"], index=bins_to_index(bins))


def build_csi_arrays(csi_rows, chunk_rows: int = CSI_CHUNK_ROWS):
    """
    csi_rows: (ts, amplitudes, phases) 이터레이터 (Database.iter_csi)
    :return: (격자 번호, (B, 128) float32 특징). features.resample_csi_arrays와 같은 결과

    행마다 배열을 만들어 리스트에 쌓지 않고, 미리 잡아 둔 float32 묶음에 채운 뒤 묶음마다
    위상 정제/격자 평균을 해서 넘긴다. 하루치(수백만 행)도 원본 행 전체를 메모리에 올리지 않는다.
    """
    accumulator = GridAccumulator(len(CSI_COLUMNS))
    ts = np.empty(chunk_rows, dtype=np.float64)
    values = np.empty((chunk_rows, len(CSI_COLUMNS)), dtype=np.float32)
    n = skipped = 0

    def flush():
        accumulator.add(to_bins(ts[:n]), csi_features(values[:n]))

    for row_ts, amplitudes, phases in csi_rows:
        if (
            row_ts is None
            or amplitudes is None
            or phases is None
            or len(amplitudes) != N_SUBCARRIERS
            or len(phases) != N_SUBCARRIERS
        ):
            skipped += 1
            continue
        try:
            values[n, :N_SUBCARRIERS] = amplitudes
            values[n, N_SUBCARRIERS:] = phases
        except (TypeError, ValueError):
            skipped += 1
            continue
        if not np.isfinite(values[n]).all():
            skipped += 1
            continue
        ts[n] = row_ts
        n += 1
        if n == chunk_rows:
            flush()
            n = 0
    if n:
        flush()
    if skipped:
        logger.warning("형식이 맞지 않는 CSI 행 %d개를 건너뜀", skipped)
    if accumulator.dropped:
        logger.warning(
            "시간 순서에서 %d초 넘게 벗어난 CSI 행 %d개를 버림",
            accumulator.hold_bins // 100,
            accumulator.dropped,
        )
    return accumulator.finish()


def build_csi_frame(csi_rows, chunk_rows: int = CSI_CHUNK_ROWS) -> pd.DataFrame:
    """build_csi_arrays 결과를 features.resample_csi와 같은 모양의 DataFrame으로"""
    bins, values = build_csi_arrays(csi_rows, chunk_rows)
    return pd.DataFrame(values, columns=CSI_COLUMNS, index=bins_to_index(bins), copy=False)


def label_signal(index: pd.DatetimeIndex, label_rows: list[tuple[float, int]]) -> pd.Series:
    """
    신호 격자의 각 시점에 라벨을 붙인다. 바로 앞 라벨이 그 시점까지 닿으면 그 라벨을,
    아니면 바로 뒤 라벨이 닿으면 그 라벨을 쓰고, 둘 다 아니면 NaN이다.
    라벨이 닿는 거리는 평상시(0) LABEL_FILL, 낙상(1) FALL_LABEL_FILL이다.

    :param label_rows: Database.get_labels 결과 (epoch 초, 라벨)
    """
    labels = pd.DataFrame(
        {
            "time": to_index([row[0] for row in label_rows]),
            "label": np.asarray([row[1] for row in label_rows], dtype=np.float32),
        }
    ).sort_values("time", kind="stable")
    labels["label_time"] = labels["time"]
    grid = pd.DataFrame({"time": index})
    # 0/1 분류 데이터이므로 interpolate나 mean 대신 앞/뒤 라벨만 이어 붙인다
    result = None
    for direction in ("backward", "forward"):
        nearest = pd.merge_asof(grid, labels, on="time", direction=direction)
        distance = (nearest["time"] - nearest["label_time"]).abs()
        reach = np.where(nearest["label"] == 1, FALL_LABEL_FILL, LABEL_FILL)
        label = nearest["label"].where(distance <= pd.to_timedelta(reach))
        result = label if result is None else result.fillna(label)
    result.index = index
    return result


class TrainDataset(Dataset):
    def __init__(self, start=None, end=None, stride: int = 10):
        """
        :param start: 학습에 쓸 기간 시작 (DB_TIMEZONE 기준, 예: "2024-05-01 09:00").
            None이면 처음부터
        :param end: 학습에 쓸 기간 끝 (포함하지 않음). None이면 끝까지
        :param stride: 윈도우 시작 간격(스텝). 기본 10스텝(100ms)마다 하나의 샘플을 만든다.
        """
        self.db = database.Database()
        step = pd.Timedelta(RESAMPLE_RATE).total_seconds()

        # 오디오/CSI 격자를 DataFrame으로 합치지 않고 numpy로 바로 (채널, 시간) 배열을 채워
        # 결과 격자 크기의 복사본이 여러 개 생기지 않게 한다
        # (features.build_signal_frame / build_signal_arrays와 같은 결과)
        audio_bins, audio = build_audio_arrays(self.db.get_audio_power(step, start, end), step)
        csi_bins, csi = build_csi_arrays(self.db.iter_csi(start, end))
        bins, audio_pos, csi_pos = join_bins(audio_bins, csi_bins)
        del audio_bins, csi_bins
        labels = label_signal(bins_to_index(bins), self.db.get_labels(start, end)).to_numpy()
        keep = ~np.isnan(labels)
        bins, audio_pos, csi_pos = bins[keep], audio_pos[keep], csi_pos[keep]
        labels = labels[keep].astype(np.float32)
        self.index = bins_to_index(bins)

        # 윈도우를 미리 잘라 두지 않고 전체 시계열 하나만 들고 있다가 필요할 때 잘라 쓴다
        x = np.empty((N_FEATURES, len(bins)), dtype=np.float32)
        x[0] = audio[audio_pos, 0]
        del audio
        for lo in range(0, len(bins), CSI_CHUNK_ROWS):
            x[1:, lo : lo + CSI_CHUNK_ROWS] = csi[csi_pos[lo : lo + CSI_CHUNK_ROWS]].T
        del csi
        self.x = torch.from_numpy(x)
        self.starts = contiguous_window_starts(bins, WINDOW_SIZE, stride)

        label_cumsum = np.concatenate([[0.0], np.cumsum(labels)])
        label_sum = label_cumsum[self.starts + WINDOW_SIZE] - label_cumsum[self.starts]
        self.y = (label_sum > LABEL_THRESHOLD).astype(np.float32)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, item):
        start = self.starts[item]
        return self.x[:, start : start + WINDOW_SIZE], self.y[item]


if __name__ == "__main__":
    dataset = TrainDataset()
    print(f"samples: {len(dataset)}, positive: {int(dataset.y.sum())}")
