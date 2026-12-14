# BeWithYou-back

Raspberry Pi 4B에서 작동하는 백엔드입니다.

백엔드 시스템의 구성은 다음과 같습니다.
1. 데이터 수집(audio.py, esp.py, opencv.py, labeler.py)
2. 데이터 처리(database.py, dataload.py)
3. 딥러닝 모델(model.py)
4. 신호 발송(alerter.py)

## 데이터 흐름

```
esp.py (CSI) ─┐                         ┌─ Kafka audio.data / tcpdump.data ─→ alerter.py ─→ MQTT alert
audio.py ─────┼─→ Fluent Bit(:30000) ───┤
opencv.py ────┘                         └─ PostgreSQL audio / tcpdump / opencv
                                              └─ labeler.py → label ─→ dataload.py → model.py(학습)
```

- Fluent Bit이 모든 레코드에 epoch 초 단위 `ts`를 붙인다.
- 학습(`dataload.py`)과 추론(`alerter.py`)은 `src/features.py`의 같은 함수로 10ms 격자,
  129채널(오디오 RMS 1 + CSI 진폭 64 + 위상 64) 입력을 만든다.
- PostgreSQL의 `time` 컬럼은 `DB_TIMEZONE`(기본 `Asia/Seoul`) 기준으로 저장된다.
  라벨은 프레임의 epoch `ts`로 신호와 시각을 맞추므로 DB 시간대 설정과 무관하다.
- 센서 결측은 200ms까지만 보간한다. 그보다 긴 결측에 걸친 1.8초 윈도우는 학습/추론에 쓰지 않는다.

## 라즈베리파이 배포

`deploy/`의 systemd 유닛으로 수집기(`start.py`)와 알리미(`alerter.py`)를 띄운다.
두 프로세스 모두 종료되면 자동으로 다시 시작된다 (`start.py`도 자식 프로세스를 재시작).
라벨링용 카메라 수집(`opencv.py`)은 `.env`에 `COLLECT_VIDEO=true`를 준 동안에만 함께 뜬다.

```bash
# 부팅 시 tailscaled보다 Docker가 먼저 떠도 TAILSCALE_IP 포트 바인딩이 실패하지 않게 한다
sudo cp deploy/99-bewithyou-nonlocal-bind.conf /etc/sysctl.d/
sudo sysctl --system

# 라즈베리파이에는 RTC가 없으므로 시각이 맞춰진 뒤에 수집/추론을 시작한다.
# (인터넷이 없으면 10분 기다린 뒤 그대로 시작한다. `timedatectl`로 동기화 여부 확인)
sudo mkdir -p /etc/systemd/system/systemd-time-wait-sync.service.d
sudo cp deploy/systemd-time-wait-sync.service.d/bewithyou-timeout.conf \
    /etc/systemd/system/systemd-time-wait-sync.service.d/
sudo systemctl enable systemd-time-wait-sync.service

sudo cp deploy/bewithyou-*.service deploy/bewithyou-*.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now bewithyou-collector bewithyou-alerter bewithyou-retention.timer
```

알리미 유닛은 저장소 루트에 `model.pt`가 없으면 시작하지 않는다. 학습한 `model.pt`를 복사한 뒤
`sudo systemctl restart bewithyou-alerter`를 실행한다.

알림 브로커 주소/계정/TLS, 알림 최소 간격(`ALERT_COOLDOWN`), 알림 판정 기준
(`ALERT_WINDOW`/`ALERT_VOTES`: 최근 10번 추론 중 5번 이상 낙상)은 `.env`로 설정한다.

### 알림 규약 (MQTT)

앱(BeWithYou-front)은 "감지기 연결 설정"에 넣은 기기 ID의 토픽만 구독한다.
`DEVICE_ID`(기본: 호스트명)와 앱의 기기 ID가 같아야 한다.

| 토픽 | 설정 | 페이로드 (JSON) |
|---|---|---|
| `bewithyou/<DEVICE_ID>/alert` | QoS 1, 만료 `ALERT_EXPIRY`초 | `{"v":1,"type":"fall","device":"<id>","ts":<감지 시각 epoch 초>}` |
| `bewithyou/<DEVICE_ID>/status` | QoS 1, retained | `{"v":1,"device":"<id>","status":"online"\|"degraded"\|"offline","reason":<문자열 또는 null>,"ts":<epoch 초>}` |

- `status`는 상태가 바뀔 때와 `STATUS_INTERVAL`(기본 30초)마다 보낸다. 센서 데이터가 5초 넘게
  끊기는 등 추론을 못 하면 `degraded`, 프로세스가 죽거나 연결이 끊기면 브로커가 `offline`(Last Will)을 보낸다.
- 연결이 끊긴 동안의 알림은 `ALERT_EXPIRY`초가 지나면 버린다. 앱도 `ts`가 120초 넘게 지난 알림은 무시한다.
- `MQTT_HOST`는 기본값이 없다. localhost가 아닌 브로커에 `MQTT_TLS=true`와 `MQTT_USER`가 없으면
  `alerter.py`는 오류를 남기고 시작하지 않는다 (`MQTT_ALLOW_INSECURE=true`로 임시 허용).
- 로컬 Mosquitto(`mosquitto.conf`)는 익명 접속을 허용하므로 tailnet 안의 누구나 발행할 수 있다.

### 데이터 보존

`bewithyou-retention.timer`가 매일 오래된 데이터를 지운다 (`src/retention.py`).
카메라 프레임(`VIDEO_RETENTION_DAYS`)과 오디오/CSI(`SIGNAL_RETENTION_DAYS`)는 기본 3일이
지나면 지우되, 라벨 앞뒤 10초(`LABEL_MARGIN_SECONDS`) 데이터는 학습용으로 남긴다.
CSI만 하루 약 8GB가 쌓이므로 **라벨링은 보존 기간 안에** 해야 한다.

- 디스크 여유 공간이 `DISK_MIN_FREE_PERCENT`(기본 10%) 아래면 오류 로그를 남기고 보존 기간을
  `LOW_DISK_RETENTION_DAYS`(기본 1일)로 줄인다.
- 지운 공간은 다시 쓰이지만 파일 크기는 줄지 않는다. 디스크를 돌려받으려면 `VACUUM FULL`(테이블 잠금)이 필요하다.
- Kafka는 실시간 추론용 중계일 뿐이라 최근 10분(파티션당 64MB)만 `kafka-data` 볼륨에 둔다.
- `audio.py`는 입력 스트림이 멈추거나 5초 동안 콜백이 없으면 종료하고 `start.py`가 다시 띄운다.

`esp.py`는 CSI가 계속 나오도록 기본 게이트웨이(공유기)로 10ms 간격 ping을 보내고
(`CSI_PING_TARGET`, `CSI_PING_INTERVAL`로 변경), CSI 수신율을 10초마다 로그로 남긴다.
초당 50건 미만이면 경고한다.

`alerter.py`는 추론하지 않는 경우와 그 이유를 10초마다 한 줄로 모아 로그로 남긴다.
- 센서 데이터가 3초 넘게 들어오지 않으면 추론하지 않는다 (지난 데이터로 알림을 보내지 않음).
- Kafka 오프셋을 저장하지 않으므로 재시작하면 항상 최신 데이터부터 읽는다.
- 서브캐리어 수가 64가 아닌 CSI(ESP32 CSI 설정 불일치)는 버리고 그 건수를 로그로 남긴다.
- 추론 한 번이 100ms를 넘기면 그 건수를 로그로 남긴다. 라즈베리파이에서
  `uv run src/model.py bench`로 추론 시간을 미리 확인할 수 있다.

## 모델 학습

```bash
# opencv 프레임에 라벨 부여
#   a/s: 현재 프레임 평상시/낙상, A/S: 현재부터 1초(10프레임) 평상시/낙상
#   d: 1초 건너뛰기, z: 이전, q: 종료. 평상시 라벨은 앞뒤 5초까지 이어 붙지만
#   낙상 라벨은 1초까지만 이어 붙으므로 낙상 구간은 S로 촘촘히 단다
uv run src/labeler.py --start "2024-05-01 09:00" --end "2024-05-01 12:00"
# 저장소 루트에 model.pt 저장 (GPU가 있으면 사용). 기간을 생략하면 전체 데이터
# (데이터가 없는 공백 구간은 메모리에 펼치지 않으므로 메모리는 실제 데이터 양에 비례)
uv run src/model.py train --start 2024-05-01 --end 2024-06-01
# 학습 때와 같은 기간을 주면 테스트 구간의 accuracy / precision / recall 출력
uv run src/model.py eval --start 2024-05-01 --end 2024-06-01
```

- **입력 특징이 바뀌어(특징 버전 2) 예전 `model.pt`는 불러올 때 거부된다. 다시 학습해야 한다.**
  위상 채널은 원시 `atan2` 값 대신 패킷별로 보정한 값(서브캐리어 방향 unwrap, 선형 기울기/오프셋 제거)을 쓴다.
  DB에는 원시 위상이 그대로 저장된다. ESP-IDF LLTF 서브캐리어 순서(0..31, -32..-1)를 가정하며,
  펌웨어가 다르면 `features.SUBCARRIER_INDEX`를 바꾼다.
- 학습 구간에 낙상 윈도우가 없거나 검증 손실이 한 번도 유효하지 않으면 오류로 끝나고 기존 `model.pt`는
  건드리지 않는다. 검증/테스트 구간에 낙상이 없으면 경고하고 recall은 nan으로 나온다.
- 학습 메모리는 최종 텐서의 약 2배다 (CSI 100만 행 ≈ 2.8시간에 약 1GB). `ts` 순서가 30초 넘게 어긋난
  CSI 행은 경고와 함께 버린다.
- `uv run src/model.py bench`는 윈도우 생성과 추론을 합친 시간을 잰다.
- 입력: (129, 180) = 10ms × 1.8초 윈도우, 채널별 정규화 통계는 `model.pt`에 함께 저장
- 데이터를 시간 순서로 학습 70% / 검증 15% / 테스트 15%로 나눈다. 구간 경계에 걸친 윈도우는 버려
  겹치는 윈도우가 섞이지 않게 한다. 검증 구간은 early stopping에만 쓰고, 최종 성능은 테스트 구간으로 보고한다.
- 낙상 판정 임계값은 0.5로 고정하지 않고 검증 구간에서 F1이 가장 높은 값을 골라 `model.pt`에 저장한다
  (양성 가중치로 학습해 양성 쪽으로 기운 확률을 보정). 예전 `model.pt`는 0.5로 읽는다.

## 인프라

```bash
cp .env.example .env   # 값 수정 (TAILSCALE_IP는 `tailscale ip -4` 결과)
docker compose up -d   # fluent-bit, kafka(KRaft), postgres, mosquitto
```

### 네트워크 접근 제한 (Tailscale)

| 서비스 | 라즈베리파이 안 | 다른 PC (Tailscale) |
|---|---|---|
| Fluent Bit | `localhost:30000` | 열지 않음 |
| PostgreSQL | `localhost:5432` | `<TAILSCALE_IP>:5432` |
| Kafka | `localhost:9092` | `<TAILSCALE_IP>:9092` |
| Mosquitto | `localhost:1883` | `<TAILSCALE_IP>:1883` |

- 포트는 `127.0.0.1`과 `TAILSCALE_IP`에만 바인딩되므로 LAN 주소로는 접속할 수 없다.
- `deploy/tailscale-firewall.sh`는 여기에 더해 `TAILSCALE_IP`로 들어오는 새 연결 중
  출발지가 Tailscale 대역(`100.64.0.0/10`)이 아닌 것을 `DOCKER-USER` 체인에서 막는다.
  Docker가 공개한 포트는 ufw 같은 호스트 방화벽(INPUT 체인)을 거치지 않기 때문이다.
- 재부팅 직후 Tailscale 주소가 생기기 전에 Docker가 먼저 뜨면 바인딩에 실패하므로,
  아직 없는 주소에도 바인딩할 수 있게 설정해 둔다.

```bash
echo 'net.ipv4.ip_nonlocal_bind = 1' | sudo tee /etc/sysctl.d/99-bewithyou.conf
sudo sysctl --system
sudo cp deploy/tailscale-firewall.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now tailscale-firewall
```

학습용 PC의 `.env`에는 `PSQL_HOST=<TAILSCALE_IP 또는 MagicDNS 이름>`,
`KAFKA_BOOTSTRAP=<TAILSCALE_IP>:9092`를 넣는다.

## 센서 없이 시험하기 (시뮬레이터)

`tools/simulate.py`는 ESP32와 마이크 없이 가짜 오디오/CSI를 만들어 수집부터 알림까지 전체 경로를
시험한다. 형식과 타이밍은 실제 수집기와 같고(CSI는 ESP32 시리얼 줄을 만들어 `esp.parse_csi`로 변환,
패킷 간격 흔들림/누락 포함), 낙상은 일부러 구분하기 쉬운 패턴(큰 충격음 + 빠르고 큰 CSI 변동 후
누운 자세)으로 넣는다. 충격음만 있는 "문 쾅"과 CSI 움직임만 있는 "앉기"도 섞는다.
**이 데이터로 학습한 `model.pt`는 가짜 패턴만 외운 것이라 실제 낙상 감지 성능과는 무관하다.**

```bash
docker compose up -d
# 과거 2시간 분량을 PostgreSQL에 바로 넣고 라벨까지 단다 (평균 2분마다 낙상)
uv run tools/simulate.py history --minutes 120
# 마지막에 출력되는 기간으로 학습
uv run src/model.py train --start "..." --end "..."

# 실시간으로 fluent-bit(:30000)에 보내며 alerter를 시험한다
uv run src/alerter.py &
uv run tools/simulate.py live
#   fall / slam / sit / walk ... : 다음 동작을 바로 시작
#   gap csi 6                    : CSI를 6초 끊어 status가 degraded가 되는지 확인
#   bad                          : 서브캐리어 수가 틀린 CSI 한 건
mosquitto_sub -h localhost -t 'bewithyou/#' -v   # 알림/상태 확인
```

방의 정적 다중경로는 `--room`(기본 0)으로 정해지고 `--seed`/`--fall-every`와는 무관하다.
CSI 모델은 학습한 방에서만 맞으므로 `history`와 `live`에 같은 `--room`을 줘야 알림이 나온다
(실제 기기도 마찬가지로 설치한 방에서 모은 데이터로 학습해야 한다).

실제 센서 데이터와 섞이지 않도록 시뮬레이터는 따로 띄운 기기(또는 컨테이너)의 DB에서만 쓴다.

## 개발 환경

의존성은 [uv](https://docs.astral.sh/uv/)로 관리하며 `uv.lock`에 버전이 고정되어 있습니다.

```bash
# 공통 의존성 (학습/추론/라벨링)
uv sync

# 라즈베리파이에서 센서 수집까지 할 때 (gpiozero, pyserial, sounddevice)
sudo apt install libportaudio2   # sounddevice 런타임 의존성
uv sync --extra device

# 실행
uv run start.py
uv run src/alerter.py
```

테스트와 린트:

```bash
uv run pytest
uv run ruff check src tests
```

GitHub Actions(`.github/workflows/ci.yml`)가 같은 테스트와 린트를 돌린다.

의존성을 추가/변경할 때는 `uv add <패키지>` 후 `uv.lock`을 함께 커밋합니다.
