from math import atan2, isclose, pi, sqrt

from esp import RateMonitor, parse_csi


def test_parse_csi_line():
    data = parse_csi("CSI_DATA,1,aa:bb,-40,[3 4 0 -2 ]\n")
    assert data["amplitudes"] == [5.0, 2.0]
    assert isclose(data["phases"][1], pi, abs_tol=1e-3)


def test_parse_csi_rounds_to_keep_records_small():
    # 64 서브캐리어(I/Q 128개)도 같은 키/길이로 나오고, 반올림 오차는 I/Q 한 칸보다 훨씬 작다
    raw = [(-1) ** k * (k % 61) for k in range(128)]
    data = parse_csi("CSI_DATA,[" + " ".join(map(str, raw)) + "]")
    assert set(data) == {"amplitudes", "phases"}
    assert len(data["amplitudes"]) == len(data["phases"]) == 64
    for n, (i, r) in enumerate(zip(raw[0::2], raw[1::2])):
        assert abs(data["amplitudes"][n] - sqrt(i**2 + r**2)) <= 0.005
        assert abs(data["phases"][n] - atan2(i, r)) <= 0.0005
    # fluent-bit은 실수를 %.16g로 JSON에 쓴다 (정수 값은 %.1f). 반올림해도 일부 값은
    # 이진수 오차 때문에 16자리로 나오지만, 레코드 전체는 전체 정밀도의 절반 이하가 된다
    full = {
        "amplitudes": [sqrt(i**2 + r**2) for i, r in zip(raw[0::2], raw[1::2])],
        "phases": [atan2(i, r) for i, r in zip(raw[0::2], raw[1::2])],
    }
    assert fluent_json_size(data) < 0.5 * fluent_json_size(full)


def fluent_json_size(record: dict) -> int:
    def number(x: float) -> str:
        return "%.1f" % x if x == int(x) else "%.16g" % x

    return sum(len(key) + sum(len(number(x)) + 1 for x in values) for key, values in record.items())


def test_parse_csi_ignores_other_lines():
    assert parse_csi("I (1234) wifi: connected\n") is None
    assert parse_csi("[1 x 3]") is None


def test_rate_monitor():
    rate = RateMonitor(interval=10, min_rate=50)
    rate.started = 0.0
    assert all(rate.tick(i / 100) is None for i in range(999))
    assert rate.tick(10.0) == 100.0
    assert rate.flush(15.0) is None
    assert rate.flush(20.0) == 0.0
