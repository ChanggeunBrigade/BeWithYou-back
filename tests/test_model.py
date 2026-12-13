import torch
from test_dataload import START, FakeDatabase, make_tables

import dataload
import model
from features import N_FEATURES, WINDOW_SIZE


def test_forward_shape():
    net = model.Net()
    out = net(torch.randn(4, N_FEATURES, WINDOW_SIZE))
    assert out.shape == (4,)
    assert net.predict(torch.randn(1, N_FEATURES, WINDOW_SIZE)).shape == (1,)


def test_time_split_has_no_overlap(monkeypatch):
    tables = make_tables(seconds=20.0, fall_from=10.0)
    monkeypatch.setattr(dataload.database, "Database", lambda: FakeDatabase(tables))
    dataset = dataload.TrainDataset()
    train, val, test, train_end = model.Net.split_dataset(dataset)
    assert len(train) > 0 and len(val) > 0 and len(test) > 0
    assert (dataset.starts[train.indices] + WINDOW_SIZE <= train_end).all()
    # 구간끼리 윈도우가 겹치지 않는다
    assert dataset.starts[train.indices].max() + WINDOW_SIZE <= dataset.starts[val.indices].min()
    assert dataset.starts[val.indices].max() + WINDOW_SIZE <= dataset.starts[test.indices].min()


def test_train_saves_loadable_model(monkeypatch, tmp_path):
    tables = make_tables(seconds=20.0, fall_from=10.0)
    monkeypatch.setattr(dataload.database, "Database", lambda: FakeDatabase(tables))
    monkeypatch.setattr(model, "MODEL_PATH", tmp_path / "model.pt")

    net = model.Net()
    metrics = net.train_model(max_epochs=1)
    assert set(metrics) == {"accuracy", "precision", "recall"}
    assert (tmp_path / "model.pt").exists()

    loaded = model.Net()
    loaded.load_model(tmp_path / "model.pt")
    # 정규화 통계도 함께 저장/복원된다
    assert torch.allclose(loaded.mean, net.mean.cpu())
    assert not torch.allclose(loaded.std, torch.ones_like(loaded.std))


def test_threshold_is_saved_and_old_models_load(tmp_path):
    net = model.Net()
    net.threshold.fill_(0.8)
    torch.save(net.state_dict(), tmp_path / "new.pt")
    loaded = model.Net()
    loaded.load_model(tmp_path / "new.pt")
    assert abs(loaded.threshold.item() - 0.8) < 1e-6

    # 임계값 없이 저장된 예전 model.pt
    state = net.state_dict()
    del state["threshold"]
    torch.save(state, tmp_path / "old.pt")
    loaded.load_model(tmp_path / "old.pt")
    assert loaded.threshold.item() == 0.5


def test_choose_threshold_prefers_fewer_false_alarms():
    class Fixed(model.Net):
        def forward(self, x):
            return torch.logit(x[:, 0, 0])

    net = Fixed()
    x = torch.zeros(4, N_FEATURES, WINDOW_SIZE)
    x[:, 0, 0] = torch.tensor([0.1, 0.6, 0.9, 0.95])
    y = torch.tensor([0.0, 0.0, 1.0, 1.0])
    threshold = net.choose_threshold([(x, y)])
    assert 0.6 <= threshold < 0.9


def test_old_feature_version_is_refused(tmp_path):
    import pytest

    net = model.Net()
    state = net.state_dict()
    del state["feature_version"]  # 버전 정보가 없는 예전 model.pt
    torch.save(state, tmp_path / "old.pt")
    with pytest.raises(RuntimeError, match="다시 학습"):
        model.Net().load_model(tmp_path / "old.pt")

    state["feature_version"] = torch.tensor(1)
    torch.save(state, tmp_path / "v1.pt")
    with pytest.raises(RuntimeError, match="입력 특징 버전"):
        model.Net().load_model(tmp_path / "v1.pt")


def test_failed_training_keeps_existing_model(monkeypatch, tmp_path):
    import pytest

    tables = make_tables(seconds=20.0, fall_from=10.0)
    monkeypatch.setattr(dataload.database, "Database", lambda: FakeDatabase(tables))
    path = tmp_path / "model.pt"
    monkeypatch.setattr(model, "MODEL_PATH", path)
    good = model.Net()
    good.threshold.fill_(0.7)
    good.save_model()
    before = path.read_bytes()

    class Broken(model.Net):
        def forward(self, x):
            return super().forward(x) * float("nan")

    # 검증 손실이 계속 NaN이면 기존 model.pt를 읽어 성공한 것처럼 보고하지 않는다
    with pytest.raises(RuntimeError, match="학습에 실패"), pytest.warns(UserWarning):
        Broken().train_model(max_epochs=2)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


def test_missing_falls_are_reported(monkeypatch, tmp_path):
    import math

    import pytest

    # 낙상이 학습 구간(앞 70%)에만 있는 경우: 검증/테스트 구간에 낙상 윈도우가 없다
    tables = make_tables(seconds=20.0, fall_from=10.0)
    tables["label"] = [(ts, int(10.0 <= ts - START < 13.0)) for ts, _ in tables["label"]]
    monkeypatch.setattr(dataload.database, "Database", lambda: FakeDatabase(tables))
    monkeypatch.setattr(model, "MODEL_PATH", tmp_path / "model.pt")
    with pytest.warns(UserWarning) as record:
        metrics = model.Net().train_model(max_epochs=1)
    messages = [str(w.message) for w in record]
    assert any("검증 구간에 낙상" in m for m in messages)
    assert any("테스트 구간에 낙상" in m for m in messages)
    assert math.isnan(metrics["recall"])  # 0으로 보고하지 않는다

    tables["label"] = [(ts, 0) for ts, _ in tables["label"]]
    with pytest.raises(RuntimeError, match="학습 구간에 낙상"):
        model.Net().train_model(max_epochs=1)


def test_bench_times_window_and_inference():
    result = model.benchmark(n=2)
    assert set(result) >= {"window", "inference"}
    assert all(value > 0 for value in result.values())
