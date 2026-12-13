import os
import sys
import time

import numpy as np

SAMPLE_RATE = 44100  # 샘플링 레이트
BLOCK_DURATION = 0.1  # 사운드카드 콜백 단위 시간 (초)
FEATURE_DURATION = 0.01  # RMS를 계산해 전송하는 단위 시간 (초), features.RESAMPLE_RATE와 같음
FLUENT_BIT_HOST = "localhost"  # Fluent Bit 서버의 IP 주소 또는 호스트명
FLUENT_BIT_PORT = 30000  # Fluent Bit 서버의 포트
# 이 시간(초) 동안 사운드카드 콜백이 한 번도 오지 않으면 스트림이 멈춘 것으로 보고 종료한다.
# start.py가 다시 띄운다. 콜백은 BLOCK_DURATION(0.1초)마다 온다.
CALLBACK_TIMEOUT = 5.0
CHECK_INTERVAL_MS = 1000  # 스트림 상태 확인 간격


def block_rms(samples: np.ndarray, sample_rate: int, feature_duration: float) -> np.ndarray:
    """샘플을 feature_duration 단위로 나눠 각 구간의 RMS를 구한다."""
    size = int(sample_rate * feature_duration)
    usable = len(samples) - len(samples) % size
    chunks = samples[:usable].reshape(-1, size)
    return np.sqrt(np.mean(np.square(chunks, dtype=np.float64), axis=1))


def send_block(sender, indata: np.ndarray, block_end: float):
    rms = block_rms(indata[:, 0], SAMPLE_RATE, FEATURE_DURATION)
    block_start = block_end - len(rms) * FEATURE_DURATION
    for i, value in enumerate(rms):
        # 파형 샘플 하나하나(초당 44100건) 대신 10ms 구간의 RMS만 보낸다 (초당 100건)
        sender.emit_with_time("data", block_start + i * FEATURE_DURATION, {"rms": float(value)})


class StreamWatchdog:
    """
    입력 스트림이 멈췄는지 본다. 스트림이 비활성이 되었거나(장치 분리, 콜백 예외 등)
    timeout초 넘게 콜백이 오지 않으면 그 사유를 돌려준다.
    """

    def __init__(self, now: float, timeout: float = CALLBACK_TIMEOUT):
        self.timeout = timeout
        self.last_callback = now  # 시작 후 콜백이 한 번도 오지 않는 경우도 잡는다
        self.callbacks = 0

    def beat(self, now: float):
        self.last_callback = now
        self.callbacks += 1

    def problem(self, now: float, active: bool) -> str | None:
        if not active:
            return "오디오 입력 스트림이 더 이상 동작하지 않음"
        if now - self.last_callback > self.timeout:
            return f"오디오 콜백이 {self.timeout:g}초 넘게 오지 않음"
        return None


def record_and_send_continuous():
    # 사운드카드/Fluent Bit 없이도 위의 함수들을 테스트할 수 있도록 여기서 불러온다
    import sounddevice as sd
    from fluent import asyncsender

    sender = asyncsender.FluentSender(
        "audio",
        host=FLUENT_BIT_HOST,
        port=FLUENT_BIT_PORT,
        nanosecond_precision=True,
        queue_maxsize=1000,
        queue_circular=True,
    )
    watchdog = StreamWatchdog(time.monotonic())

    def callback(indata, _frames, _time, _status):
        watchdog.beat(time.monotonic())
        send_block(sender, indata, time.time())

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        blocksize=int(SAMPLE_RATE * BLOCK_DURATION),
        callback=callback,
    ) as stream:
        while True:
            sd.sleep(CHECK_INTERVAL_MS)
            problem = watchdog.problem(time.monotonic(), stream.active)
            if problem is not None:
                print(f"{problem}, 종료합니다 (start.py가 다시 시작)", file=sys.stderr, flush=True)
                # 멈춘 장치를 닫다가 걸려 프로세스가 남지 않도록 정리 없이 바로 종료한다
                os._exit(1)


if __name__ == "__main__":
    record_and_send_continuous()
