"""
학습(dataload.py)과 실시간 추론(alerter.py)이 공유하는 입력 특징 정의.

두 경로가 반드시 같은 격자 간격, 같은 채널 순서로 텐서를 만들도록 여기서만 정의한다.
모든 시각은 epoch 초(fluent-bit가 붙이는 `ts`)를 UTC 기준 naive datetime으로 바꿔 쓴다.

DB에는 esp.py가 보낸 원본 진폭/위상(atan2)을 그대로 두고, 위상 정제(sanitize_phase)는
격자로 묶기 전에 여기서 패킷마다 한다. 정제 방식이 바뀌면 FEATURE_VERSION을 올린다
(예전 model.pt는 model.load_model이 거부한다).
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

# 입력 특징의 의미가 바뀔 때마다 올린다. model.pt에 함께 저장되어 학습/추론 불일치를 막는다
#   1: 원본 위상(atan2)을 그대로 평균/보간 (버전 정보 없는 예전 model.pt)
#   2: 패킷마다 위상을 펼치고 선형 추세(CFO/SFO/패킷 검출 지연)와 오프셋을 제거
FEATURE_VERSION = 2

N_SUBCARRIERS = 64
RESAMPLE_RATE = "10ms"  # 모델 입력 한 스텝의 간격
WINDOW_SIZE = 180  # 10ms * 180 = 1.8초
# 센서 결측을 직선 보간으로 메우는 최대 스텝 수 (200ms).
# 이보다 긴 결측은 지어내지 않고 비워 두며, 그 구간에 걸친 윈도우는 쓰지 않는다.
INTERPOLATE_LIMIT = 20
STEP_NS = pd.Timedelta(RESAMPLE_RATE).value

AMPLITUDE_COLUMNS = [f"amplitudes_{sub}" for sub in range(N_SUBCARRIERS)]
PHASE_COLUMNS = [f"phases_{sub}" for sub in range(N_SUBCARRIERS)]
CSI_COLUMNS = AMPLITUDE_COLUMNS + PHASE_COLUMNS

# 모델 입력 채널 순서: 오디오 1채널 + 진폭 64채널 + 정제한 위상 64채널 = 129채널
FEATURE_COLUMNS = ["audio"] + CSI_COLUMNS
N_FEATURES = len(FEATURE_COLUMNS)

# ESP32 LLTF CSI 배열 위치 i의 서브캐리어 번호. ESP-IDF는 0~31, -32~-1 순서로 준다.
# 위상을 펼치고 기울기를 구할 때는 이 번호(주파수) 순서로 정렬해서 쓴다.
SUBCARRIER_INDEX = np.concatenate([np.arange(32), np.arange(-32, 0)])
_FREQ_ORDER = np.argsort(SUBCARRIER_INDEX, kind="stable")
_FREQ_K = SUBCARRIER_INDEX[_FREQ_ORDER].astype(np.float64)  # -32 ~ 31, 1씩 증가


def csi_record_to_values(record: dict) -> np.ndarray | None:
    """
    esp.py가 보낸 CSI 레코드를 CSI_COLUMNS 순서(원본 진폭 64 + 원본 위상 64)의 배열로 만든다.
    서브캐리어 수가 맞지 않거나 숫자가 아닌 값이 있으면 None.
    위상 정제는 csi_features에서 격자로 묶기 직전에 한다.
    """
    amplitudes = record.get("amplitudes")
    phases = record.get("phases")
    if (
        amplitudes is None
        or phases is None
        or len(amplitudes) != N_SUBCARRIERS
        or len(phases) != N_SUBCARRIERS
    ):
        return None
    try:
        values = np.asarray([*amplitudes, *phases], dtype=np.float32)
    except (TypeError, ValueError):
        return None
    return values if np.isfinite(values).all() else None


def audio_record_to_power(record: dict) -> float | None:
    """
    오디오 레코드의 평균 전력(진폭 제곱).

    audio.py는 10ms 블록의 RMS를 `rms`로 보낸다. 예전 데이터는 샘플 하나를 `data`로
    보냈으므로 그 제곱을 쓰면 리샘플링 후 같은 RMS 값이 된다.
    """
    if "rms" in record:
        return float(record["rms"]) ** 2
    if "data" in record:
        return float(record["data"]) ** 2
    return None


def sanitize_phase(amplitudes: np.ndarray, phases: np.ndarray) -> np.ndarray:
    """
    패킷(행)마다 원본 위상에서 하드웨어가 만드는 성분을 제거한 잔차 위상 (N, 64) float32.

    ESP32 CSI 위상에는 패킷마다 무작위인 오프셋(CFO, 위상 잡음)과 서브캐리어 번호에
    비례하는 기울기(SFO, 패킷 검출 지연)가 섞여 있어 원본 그대로는 거의 잡음이다.
    1. 진폭이 0인 서브캐리어(DC, 가드 밴드)는 위상이 의미 없으므로 계산에서 빼고 0으로 둔다.
    2. 이웃 서브캐리어 사이 위상 차이의 (진폭 가중) 원형 평균으로 기울기를 대략 구해 뺀다.
       원형 평균이라 ±π에서 감긴 값이나 서브캐리어당 π에 가까운 큰 기울기에도 안전하다.
    3. 남은 위상을 주파수 순서로 펼치고(unwrap) 최소제곱 직선(오프셋 + 남은 기울기)을 뺀다.
    결과는 감긴 각도가 아니라 0 근처의 실수이므로 격자 평균/직선 보간을 해도 된다.
    행마다 독립적으로 계산하므로 몇 행씩 묶어 부르든 결과가 같다.
    """
    amp = np.asarray(amplitudes, dtype=np.float64)[:, _FREQ_ORDER]
    phase = np.asarray(phases, dtype=np.float64)[:, _FREQ_ORDER]
    valid = amp > 0
    weight = np.where(valid, amp, 0.0)
    k = _FREQ_K

    # 2. 이웃 서브캐리어 위상 차이의 원형 평균으로 대략적인 기울기 (무효 서브캐리어는 가중치 0)
    re, im = weight * np.cos(phase), weight * np.sin(phase)
    # h[k+1] * conj(h[k])의 합의 각도
    slope = np.arctan2(
        (im[:, 1:] * re[:, :-1] - re[:, 1:] * im[:, :-1]).sum(axis=1),
        (re[:, 1:] * re[:, :-1] + im[:, 1:] * im[:, :-1]).sum(axis=1),
    )
    detrended = phase - slope[:, None] * k

    # 3. 기울기를 뺀 위상은 이웃끼리 차이가 작아 안전하게 펼칠 수 있다. 무효 서브캐리어는
    #    바로 앞 유효 값으로 채워 펼치기가 그 자리에서 끊기지 않게 한다
    previous = np.maximum.accumulate(np.where(valid, np.arange(N_SUBCARRIERS), 0), axis=1)
    unwrapped = np.unwrap(np.take_along_axis(detrended, previous, axis=1), axis=1)

    # 유효 서브캐리어에 대한 최소제곱 직선을 뺀다
    w = valid.astype(np.float64)
    count = w.sum(axis=1)
    safe = np.maximum(count, 1.0)
    k_mean = (w * k).sum(axis=1) / safe
    u_mean = (w * unwrapped).sum(axis=1) / safe
    dk = k - k_mean[:, None]
    var = (w * dk * dk).sum(axis=1)
    fit = np.where(var > 0, (w * dk * unwrapped).sum(axis=1) / np.where(var > 0, var, 1.0), 0.0)
    result = unwrapped - u_mean[:, None] - fit[:, None] * dk
    # 유효 서브캐리어가 2개 미만이면 기울기를 알 수 없으므로 위상 정보가 없는 것으로 본다
    result = np.where(valid & (count >= 2)[:, None], result, 0.0)

    out = np.empty_like(result, dtype=np.float32)
    out[:, _FREQ_ORDER] = result
    return out


def csi_features(values: np.ndarray) -> np.ndarray:
    """
    원본 CSI 행 (N, 128) [진폭 64 + 원본 위상 64]를 모델 특징 (N, 128) float32로 바꾼다.
    진폭은 그대로, 위상은 sanitize_phase로 정제한다.
    """
    values = np.asarray(values, dtype=np.float32).reshape(-1, len(CSI_COLUMNS))
    out = np.empty(values.shape, dtype=np.float32)
    out[:, :N_SUBCARRIERS] = values[:, :N_SUBCARRIERS]
    out[:, N_SUBCARRIERS:] = sanitize_phase(values[:, :N_SUBCARRIERS], values[:, N_SUBCARRIERS:])
    return out


def to_ns(ts: Sequence[float]) -> np.ndarray:
    """
    epoch 초(float)를 epoch ns(int64)로. pd.to_datetime(ts, unit="s")와 같은 반올림이지만
    pandas를 거치지 않아 실시간 경로에서 빠르고 pandas 버전에 따라 달라지지 않는다.
    """
    ts = np.asarray(ts, dtype=np.float64)
    seconds = ts.astype(np.int64)
    fraction = np.round(ts - seconds, 9)
    return seconds * 1_000_000_000 + (fraction * 1_000_000_000).astype(np.int64)


def to_index(ts: Sequence[float]) -> pd.DatetimeIndex:
    # 해상도를 ns로 고정한다 (asi8 // STEP_NS 계산)
    return pd.DatetimeIndex(to_ns(ts).view("M8[ns]"))


def to_bins(ts: Sequence[float]) -> np.ndarray:
    """epoch 초를 10ms 격자 번호(int64)로. 학습/추론 모두 이 함수로 격자를 나눈다."""
    return to_ns(ts) // STEP_NS


def bins_to_index(bins: np.ndarray) -> pd.DatetimeIndex:
    return pd.DatetimeIndex((np.asarray(bins, dtype=np.int64) * STEP_NS).view("M8[ns]"))


def bin_means(bins: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    같은 격자에 든 행의 평균. (정렬된 격자 번호, (B, C) float32 평균)

    같은 격자 안에서는 입력 순서대로 float64로 더하므로, 어떤 격자의 행들이 같은 순서로
    주어지기만 하면 다른 격자의 행이 함께 있든 없든 결과가 비트 단위로 같다.
    """
    bins = np.asarray(bins, dtype=np.int64)
    values = np.asarray(values).reshape(len(bins), -1)
    if len(bins) == 0:
        return bins, np.empty((0, values.shape[1]), dtype=np.float32)
    order = np.argsort(bins, kind="stable")
    sorted_bins = bins[order]
    starts = np.flatnonzero(np.concatenate([[True], sorted_bins[1:] != sorted_bins[:-1]]))
    sums = np.add.reduceat(values[order].astype(np.float64), starts, axis=0)
    counts = np.diff(np.append(starts, len(bins)))
    return sorted_bins[starts], (sums / counts[:, None]).astype(np.float32)


def fill_gaps(
    bins: np.ndarray, values: np.ndarray, limit: int = INTERPOLATE_LIMIT
) -> tuple[np.ndarray, np.ndarray]:
    """
    데이터가 있는 격자(정렬, 중복 없음) 사이의 빈칸 중 limit 스텝 이하인 것만 직선 보간한다.

    전체 기간을 10ms 격자로 펼치지 않으므로 데이터 사이에 긴 공백이 있어도
    메모리 사용량은 실제 데이터 양에만 비례한다. 보간값은 양옆 데이터 격자 두 개로만
    정해지므로 데이터를 나눠 처리해도 경계의 이웃만 넘겨주면 결과가 같다.
    """
    if len(bins) < 2:
        return bins, values
    gaps = np.diff(bins)
    fill = (gaps > 1) & (gaps <= limit + 1)
    if not fill.any():
        return bins, values
    # 각 출력 격자가 몇 번째 데이터 격자 뒤에 오는지
    repeats = np.ones(len(bins), dtype=np.int64)
    repeats[:-1][fill] = gaps[fill]
    left = np.repeat(np.arange(len(bins)), repeats)
    offset = np.arange(len(left)) - np.repeat(np.cumsum(repeats) - repeats, repeats)
    grid = bins[left] + offset
    out = values[left]  # 데이터 격자는 값을 그대로 쓴다
    gap_rows = np.flatnonzero(offset > 0)
    lo = left[gap_rows]
    v0 = values[lo].astype(np.float64)
    v1 = values[lo + 1].astype(np.float64)
    ratio = (offset[gap_rows] / gaps[lo])[:, None]
    out[gap_rows] = (v0 + (v1 - v0) * ratio).astype(values.dtype)
    return grid, out


def grid_bins(bins: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """격자 번호가 붙은 행을 격자별로 평균내고 짧은 결측만 보간한다 (긴 결측은 행이 없다)."""
    return fill_gaps(*bin_means(bins, values))


def grid_arrays(ts: Sequence[float], values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """레코드를 10ms 격자별로 평균내고 짧은 결측만 보간한다 (긴 결측은 행이 없다)."""
    return grid_bins(to_bins(ts), values)


class GridAccumulator:
    """
    시간 순서로 흘러오는 행을 조금씩 받아 격자로 만든다 (한꺼번에 grid_arrays와 같은 결과).

    DB 행은 `time` 순서라 `ts`가 조금 뒤섞일 수 있으므로, 최근 hold_bins 격자는 확정하지
    않고 들고 있다가 다음 묶음과 합친다. 그보다 늦게 도착한 행(이미 확정한 격자에 속함)은
    결과를 바꾸지 못하므로 버리고 dropped에 센다.
    """

    def __init__(self, n_columns: int, hold_bins: int = 3000):
        self.n_columns = n_columns
        self.hold_bins = hold_bins
        self.cutoff: int | None = None  # 이보다 작은 격자는 확정됨
        self.pending_bins = np.empty(0, dtype=np.int64)
        self.pending_values = np.empty((0, n_columns), dtype=np.float32)
        self.last: tuple[np.ndarray, np.ndarray] | None = None  # 마지막 확정 데이터 격자
        self.chunks_bins: list[np.ndarray] = []
        self.chunks_values: list[np.ndarray] = []
        self.dropped = 0

    def add(self, bins: np.ndarray, values: np.ndarray):
        """bins: 격자 번호, values: (N, n_columns) 특징 (스트림 순서)"""
        if len(bins) == 0:
            return
        if self.cutoff is not None:
            late = bins < self.cutoff
            if late.any():
                self.dropped += int(late.sum())
                bins, values = bins[~late], values[~late]
        self.pending_bins = np.concatenate([self.pending_bins, bins])
        self.pending_values = np.concatenate([self.pending_values, values])
        if len(bins) == 0:
            return
        # 튀는 ts 하나에 휘둘리지 않도록 마지막 행들의 중앙값을 현재 시각으로 본다
        cutoff = int(np.median(bins[-100:])) - self.hold_bins
        if self.cutoff is not None:
            cutoff = max(cutoff, self.cutoff)
        self.cutoff = cutoff
        done = self.pending_bins < cutoff
        if done.any():
            self._emit(self.pending_bins[done], self.pending_values[done])
            self.pending_bins = self.pending_bins[~done]
            self.pending_values = self.pending_values[~done]

    def _emit(self, bins: np.ndarray, values: np.ndarray):
        bins, means = bin_means(bins, values)
        if self.last is not None:
            # 앞 묶음의 마지막 데이터 격자를 붙여 경계의 짧은 결측도 똑같이 보간한다
            bins = np.concatenate([self.last[0], bins])
            means = np.concatenate([self.last[1], means])
        grid, filled = fill_gaps(bins, means)
        if self.last is not None:
            grid, filled = grid[1:], filled[1:]
        self.last = (bins[-1:], means[-1:])
        self.chunks_bins.append(grid)
        self.chunks_values.append(filled)

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self.pending_bins):
            self._emit(self.pending_bins, self.pending_values)
            self.pending_bins = self.pending_bins[:0]
            self.pending_values = self.pending_values[:0]
        if not self.chunks_bins:
            return np.empty(0, dtype=np.int64), np.empty((0, self.n_columns), dtype=np.float32)
        bins = np.concatenate(self.chunks_bins)
        self.chunks_bins = []
        # 묶음을 하나씩 옮기고 바로 놓아 결과 격자의 두 배가 한꺼번에 잡히지 않게 한다
        values = np.empty((len(bins), self.n_columns), dtype=np.float32)
        pos = 0
        self.chunks_values.reverse()
        while self.chunks_values:
            chunk = self.chunks_values.pop()
            values[pos : pos + len(chunk)] = chunk
            pos += len(chunk)
        return bins, values


def resample_audio_arrays(ts: Sequence[float], power: Sequence[float]):
    """오디오 전력을 격자별로 평균낸 뒤 제곱근을 취해 RMS 채널 (격자 번호, (B, 1))을 만든다."""
    bins, values = grid_arrays(ts, np.asarray(power, dtype=np.float32).reshape(-1, 1))
    return bins, np.sqrt(values)


def resample_csi_arrays(ts: Sequence[float], values) -> tuple[np.ndarray, np.ndarray]:
    """values: 레코드마다 csi_record_to_values 결과 (또는 (N, 128) 원본 배열)"""
    return grid_arrays(ts, csi_features(np.asarray(values, dtype=np.float32)))


def resample_audio(ts: Sequence[float], power: Sequence[float]) -> pd.DataFrame:
    bins, values = resample_audio_arrays(ts, power)
    return pd.DataFrame(values, columns=["audio"], index=bins_to_index(bins))


def resample_csi(ts: Sequence[float], values) -> pd.DataFrame:
    bins, features = resample_csi_arrays(ts, values)
    return pd.DataFrame(features, columns=CSI_COLUMNS, index=bins_to_index(bins))


def join_bins(audio_bins: np.ndarray, csi_bins: np.ndarray) -> tuple[np.ndarray, ...]:
    """두 스트림이 모두 있는 격자와 각 스트림에서의 위치 (격자, 오디오 위치, CSI 위치)"""
    return np.intersect1d(audio_bins, csi_bins, assume_unique=True, return_indices=True)


def build_signal_arrays(audio, csi) -> tuple[np.ndarray, np.ndarray]:
    """
    audio, csi: resample_*_arrays 결과. 두 스트림이 모두 있는 격자만 남긴
    (격자 번호, (B, 129) 모델 채널 순서) 배열. build_signal_frame의 numpy 버전.
    """
    bins, ia, ic = join_bins(audio[0], csi[0])
    values = np.empty((len(bins), N_FEATURES), dtype=np.float32)
    values[:, :1] = audio[1][ia]
    values[:, 1:] = csi[1][ic]
    return bins, values


def build_signal_frame(audio: pd.DataFrame, csi: pd.DataFrame) -> pd.DataFrame:
    """
    오디오와 CSI 격자를 합쳐 모델 채널 순서의 프레임을 만든다.
    두 스트림이 모두 있는 격자만 남긴다 (한쪽이 비는 구간을 보간으로 지어내지 않음).
    """
    return audio.join(csi, how="inner").dropna()[FEATURE_COLUMNS]


def contiguous_window_starts(index, window: int, stride: int) -> np.ndarray:
    """
    결측 구간을 건너뛰지 않고 window 스텝이 연속으로 이어지는 윈도우의 시작 위치.
    index: DatetimeIndex 또는 격자 번호 배열
    """
    if len(index) < window:
        return np.array([], dtype=np.int64)
    if isinstance(index, pd.DatetimeIndex):
        bins = index.as_unit("ns").asi8 // STEP_NS
    else:
        bins = np.asarray(index, dtype=np.int64)
    ok = bins[window - 1 :] - bins[: len(bins) - window + 1] == window - 1
    starts = np.flatnonzero(ok)
    return starts[starts % stride == 0]
