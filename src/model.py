import argparse
import copy
import math
import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

import dataload
from features import FEATURE_VERSION, N_FEATURES, N_SUBCARRIERS, WINDOW_SIZE
from settings import ROOT

torch.manual_seed(42)

if torch.cuda.is_available():
    device = torch.device("cuda:0")
else:
    device = torch.device("cpu")

MODEL_PATH = ROOT / "model.pt"


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        # 학습 데이터에서 계산한 채널별 평균/표준편차. state_dict에 함께 저장되어 추론에도 쓰인다
        self.register_buffer("mean", torch.zeros(N_FEATURES, 1))
        self.register_buffer("std", torch.ones(N_FEATURES, 1))
        # 낙상으로 판정할 확률 임계값. 학습이 끝나면 검증 구간에서 골라 함께 저장한다
        self.register_buffer("threshold", torch.tensor(0.5))
        # 학습에 쓴 입력 특징 버전 (features.FEATURE_VERSION). 다르면 load_model이 거부한다
        self.register_buffer("feature_version", torch.tensor(FEATURE_VERSION))
        self.cnn = nn.Conv1d(N_FEATURES, 200, kernel_size=3)
        self.lstm = nn.LSTM(200, 300, 3, batch_first=True)
        self.fc = nn.Linear(300, 1)

    def forward(self, x):
        """
        딥러닝 연산을 수행합니다.

        :param x: (batch, 129, 180)의 10ms 단위 시계열 데이터
        :return: (batch,) 낙상 logit (sigmoid를 거치면 0~1 확률)
        """
        x = (x - self.mean) / self.std
        x = self.cnn(x)  # (batch, 200, 178)
        x, _ = self.lstm(x.transpose(1, 2))  # 시간축(178)을 따라 LSTM을 돌린다
        return self.fc(x[:, -1]).squeeze(-1)

    def set_normalization(self, x: torch.Tensor):
        """x: (채널, 시간) 학습 구간 전체 시계열"""
        self.mean.copy_(x.mean(dim=1, keepdim=True))
        self.std.copy_(x.std(dim=1, keepdim=True).clamp_min(1e-6))

    @staticmethod
    def split_dataset(dataset, val_ratio: float = 0.15, test_ratio: float = 0.15):
        """
        시간 순서로 앞에서부터 학습 / 검증 / 테스트 구간으로 나눈다 (기본 70 / 15 / 15).

        - 윈도우가 서로 크게 겹치므로 무작위로 나누면 거의 같은 윈도우가 여러 구간에 동시에
          들어가 성능이 부풀려진다. 구간 경계에 걸친 윈도우는 어느 쪽에도 넣지 않는다.
        - 검증 구간은 early stopping(모델 선택)에만 쓰고, 최종 성능은 한 번도 모델 선택에
          쓰지 않은 테스트 구간으로 보고한다.

        :return: (train, val, test) Subset과 학습 구간 끝 위치
        """
        length = dataset.x.shape[1]
        bounds = [
            0,
            int(length * (1 - val_ratio - test_ratio)),
            int(length * (1 - test_ratio)),
            length,
        ]
        starts = dataset.starts
        subsets = [
            Subset(dataset, np.flatnonzero((starts >= lo) & (starts + WINDOW_SIZE <= hi)))
            for lo, hi in zip(bounds, bounds[1:])
        ]
        return *subsets, bounds[1]

    def train_model(
        self,
        start=None,
        end=None,
        max_epochs: int = 1000,
        patience: int = 20,
        batch_size: int = 32,
    ):
        dataset = dataload.TrainDataset(start, end)
        train_data, val_data, test_data, train_end = self.split_dataset(dataset)
        if min(len(train_data), len(val_data), len(test_data)) == 0:
            raise RuntimeError(
                f"데이터가 부족합니다 (학습 {len(train_data)}, 검증 {len(val_data)}, "
                f"테스트 {len(test_data)})"
            )

        spans = {"학습": train_data, "검증": val_data, "테스트": test_data}
        falls = {name: int(dataset.y[data.indices].sum()) for name, data in spans.items()}
        print(
            "낙상 윈도우 수: "
            + ", ".join(f"{name} {falls[name]}/{len(data)}" for name, data in spans.items())
        )
        if falls["학습"] == 0:
            raise RuntimeError("학습 구간에 낙상 윈도우가 없습니다. 낙상 라벨을 확인하세요")
        if falls["검증"] == 0:
            warnings.warn(
                "검증 구간에 낙상 윈도우가 없어 낙상 임계값을 고르지 못하고 0.5로 둡니다",
                stacklevel=2,
            )
        if falls["테스트"] == 0:
            warnings.warn(
                "테스트 구간에 낙상 윈도우가 없어 recall을 평가할 수 없습니다 (nan으로 표시)",
                stacklevel=2,
            )

        self.set_normalization(dataset.x[:, :train_end])
        self.to(device)
        model = nn.DataParallel(self) if torch.cuda.device_count() > 1 else self

        # 낙상 윈도우가 훨씬 적으므로 양성 샘플의 손실에 가중치를 준다
        train_y = dataset.y[train_data.indices]
        positives = train_y.sum()
        pos_weight = (len(train_y) - positives) / max(positives, 1.0)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
        optimizer = optim.NAdam(model.parameters(), lr=0.001)

        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=batch_size)

        min_loss = float("inf")
        best_state = None
        bad_epochs = 0
        val_loss = math.nan

        for epoch in range(max_epochs):
            model.train()
            for i, (x, y) in enumerate(train_loader):
                x, y = x.to(device), y.to(device)

                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()

                if i % 100 == 0:
                    print(
                        f"Train Epoch: {epoch} [{i * len(x)}/{len(train_data)} "
                        f"({100 * i / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}"
                    )

            val_loss, metrics = self.evaluate(val_loader, criterion)
            print(f"\nValidation: Average Loss: {val_loss:.4f}, {format_metrics(metrics)}\n")

            if not math.isfinite(val_loss):
                warnings.warn(f"{epoch}번째 epoch 검증 손실이 {val_loss}입니다", stacklevel=2)
            if math.isfinite(val_loss) and val_loss < min_loss:
                min_loss = val_loss
                bad_epochs = 0
                # 기존 model.pt는 새 모델이 끝까지 만들어질 때까지 덮어쓰지 않는다
                best_state = copy.deepcopy(self.state_dict())
                print(f"best : {min_loss}")
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break

        if best_state is None:
            raise RuntimeError(
                "검증 손실이 한 번도 유한한 값으로 나오지 않아 학습에 실패했습니다 "
                f"(마지막 검증 손실 {val_loss}). 기존 model.pt는 그대로 둡니다"
            )
        print(f"best validation loss : {min_loss}")
        self.load_state_dict(best_state)
        # pos_weight로 학습한 모델은 양성 쪽으로 기울어 있으므로 0.5 대신 검증 구간에서 고른다
        self.threshold.fill_(self.choose_threshold(val_loader))
        self.save_model()
        print(f"saved : {MODEL_PATH}, threshold : {self.threshold.item():.2f}")
        _, metrics = self.evaluate(DataLoader(test_data, batch_size=batch_size))
        print(f"Test: {format_metrics(metrics)}")
        return metrics

    @torch.no_grad()
    def evaluate(self, loader, criterion=None):
        self.eval()
        total_loss, tp, fp, fn, tn = 0.0, 0, 0, 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = self(x)
            if criterion is not None:
                total_loss += criterion(logits, y).item() * len(y)
            pred = (torch.sigmoid(logits) > self.threshold).float()
            tp += int(((pred == 1) & (y == 1)).sum())
            fp += int(((pred == 1) & (y == 0)).sum())
            fn += int(((pred == 0) & (y == 1)).sum())
            tn += int(((pred == 0) & (y == 0)).sum())
        total = max(tp + fp + fn + tn, 1)
        # 낙상 윈도우(또는 낙상 예측)가 하나도 없으면 0이 아니라 정의되지 않음(nan)으로 둔다
        metrics = {
            "accuracy": (tp + tn) / total,
            "precision": tp / (tp + fp) if tp + fp else math.nan,
            "recall": tp / (tp + fn) if tp + fn else math.nan,
        }
        return total_loss / total, metrics

    def eval_model(self, start=None, end=None):
        """학습 때와 같은 기간을 주면 모델 선택에 쓰지 않은 테스트 구간으로 평가한다."""
        dataset = dataload.TrainDataset(start, end)
        _, _, test_data, _ = self.split_dataset(dataset)
        if len(test_data) == 0:
            raise RuntimeError("테스트 구간에 윈도우가 없습니다")
        if dataset.y[test_data.indices].sum() == 0:
            warnings.warn(
                "테스트 구간에 낙상 윈도우가 없어 recall을 평가할 수 없습니다 (nan으로 표시)",
                stacklevel=2,
            )
        _, metrics = self.evaluate(DataLoader(test_data, batch_size=32))
        print(f"Test: {format_metrics(metrics)}")
        return metrics

    @torch.no_grad()
    def choose_threshold(self, loader) -> float:
        """
        검증 구간에서 F1이 가장 높은 임계값. 같으면 더 높은(오탐이 적은) 값을 고른다.
        검증 구간에 낙상이 없으면 0.5를 쓴다.
        """
        self.eval()
        probs, labels = [], []
        for x, y in loader:
            probs.append(torch.sigmoid(self(x.to(device))).cpu())
            labels.append(y)
        probs, labels = torch.cat(probs), torch.cat(labels).bool()
        if not labels.any():
            warnings.warn("검증 구간에 낙상 윈도우가 없어 임계값을 0.5로 둡니다", stacklevel=2)
            return 0.5
        best, best_f1 = 0.5, -1.0
        for threshold in np.linspace(0.05, 0.95, 19):
            pred = probs > threshold
            tp = int((pred & labels).sum())
            f1 = 2 * tp / max(int(pred.sum()) + int(labels.sum()), 1)
            if f1 >= best_f1:
                best, best_f1 = float(threshold), f1
        return best

    def predict(self, data, threshold: float | None = None):
        threshold = self.threshold if threshold is None else threshold
        with torch.no_grad():
            return (torch.sigmoid(self(data.to(device))) > threshold).float()

    def save_model(self, path=None):
        """임시 파일에 쓴 뒤 바꿔치기해서, 저장 중에 멈춰도 기존 model.pt가 깨지지 않게 한다."""
        path = path or MODEL_PATH
        tmp = path.with_name(path.name + ".tmp")
        torch.save(self.state_dict(), tmp)
        os.replace(tmp, path)

    def load_model(self, path=None):
        path = path or MODEL_PATH
        state = torch.load(path, map_location=device)
        version = state.get("feature_version")
        version = None if version is None else int(version)
        if version != FEATURE_VERSION:
            raise RuntimeError(
                f"{path}의 입력 특징 버전({version or '없음(예전 모델)'})이 현재 버전"
                f"({FEATURE_VERSION})과 다릅니다. 입력 특징(위상 정제 등)이 바뀌어 이 모델로는 "
                "올바르게 추론할 수 없으니 다시 학습하세요: uv run src/model.py train"
            )
        # 임계값을 저장하기 전에 학습한 model.pt도 그대로 읽는다
        state.setdefault("threshold", torch.tensor(0.5))
        self.load_state_dict(state)
        self.to(device)


def synthetic_records(start: float, seconds: float, rng: np.random.Generator):
    """벤치마크용 오디오(100Hz)/CSI(약 100Hz) 레코드 (토픽, 레코드)"""
    null = np.zeros(N_SUBCARRIERS, dtype=bool)
    null[[0, *range(27, 38)]] = True  # DC와 가드 밴드
    for i in range(int(round(seconds * 100))):
        ts = start + i / 100
        yield "audio.data", {"ts": ts, "rms": float(rng.uniform(0, 0.1))}
        amplitudes = np.where(null, 0.0, rng.uniform(1, 30, N_SUBCARRIERS))
        phases = np.where(null, 0.0, rng.uniform(-np.pi, np.pi, N_SUBCARRIERS))
        record = {"ts": ts + rng.uniform(0, 0.004), "amplitudes": amplitudes.tolist()}
        yield "tcpdump.data", {**record, "phases": phases.tolist()}


@torch.no_grad()
def benchmark(n: int = 50) -> dict[str, float]:
    """
    alerter.py가 100ms마다 하는 일의 평균 시간(초). 라즈베리파이에서 100ms 안에 끝나는지 확인용
    - window: SignalBuffer.latest_window (3초 버퍼에서 윈도우 만들기)
    - window_pandas: 같은 버퍼를 학습 경로(pandas build_signal_frame)로 통째로 격자화한 시간 (참고)
    - inference: 윈도우 하나 추론
    """
    from alerter import BUFFER_SECONDS, INFERENCE_INTERVAL, SignalBuffer
    from features import build_signal_frame, resample_audio, resample_csi

    rng = np.random.default_rng(0)
    net = Net().to(device).eval()
    buffer = SignalBuffer()
    now = 1_700_000_000.0
    for topic, record in synthetic_records(now, BUFFER_SECONDS, rng):
        buffer.add(topic, record)
    now += BUFFER_SECONDS

    times = {"window": 0.0, "window_pandas": 0.0, "inference": 0.0}
    for i in range(n + 3):  # 처음 3번은 워밍업
        for topic, record in synthetic_records(now, INFERENCE_INTERVAL, rng):
            buffer.add(topic, record)
        now += INFERENCE_INTERVAL
        t0 = time.perf_counter()
        window = buffer.latest_window(now)
        t1 = time.perf_counter()
        build_signal_frame(resample_audio(*zip(*buffer.audio)), resample_csi(*zip(*buffer.csi)))
        t2 = time.perf_counter()
        if window is None:
            raise RuntimeError(f"벤치마크 윈도우를 만들지 못함: {buffer.skip_reason}")
        torch.sigmoid(net(torch.from_numpy(window).unsqueeze(0).to(device)))
        t3 = time.perf_counter()
        if i >= 3:
            times["window"] += t1 - t0
            times["window_pandas"] += t2 - t1
            times["inference"] += t3 - t2
    return {name: total / n for name, total in times.items()}


def format_metrics(metrics: dict) -> str:
    return ", ".join(f"{name}: {value:.3f}" for name, value in metrics.items())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="낙상 감지 모델 학습/평가")
    parser.add_argument("command", choices=["train", "eval", "bench"])
    parser.add_argument("--start", help='데이터 기간 시작 (DB_TIMEZONE 기준, 예: "2024-05-01")')
    parser.add_argument("--end", help="데이터 기간 끝 (포함하지 않음)")
    args = parser.parse_args()

    model = Net()
    if args.command == "bench":
        result = {name: value * 1000 for name, value in benchmark().items()}
        print(
            f"윈도우 만들기 {result['window']:.2f}ms + 추론 {result['inference']:.1f}ms"
            f" = {result['window'] + result['inference']:.1f}ms (주기 100ms, "
            f"torch 스레드 {torch.get_num_threads()}개)\n"
            f"참고: 같은 윈도우를 pandas 학습 경로로 만들면 {result['window_pandas']:.2f}ms"
        )
    elif args.command == "train":
        model.train_model(args.start, args.end)
    else:
        model.load_model()
        model.eval_model(args.start, args.end)
