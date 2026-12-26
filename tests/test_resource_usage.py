import logging
import time

import pytest

from CREvaluator.metrics import ResourceMonitor


def test_report_has_time_and_cpu_fields():
    with ResourceMonitor("busy", interval=0.01) as monitor:
        end = time.perf_counter() + 0.1
        while time.perf_counter() < end:
            sum(range(1000))
    report = monitor.report
    assert report["name"] == "busy"
    assert report["seconds"] >= 0.1
    assert report["cpu_seconds"] > 0
    assert report["cpu_percent"] > 0
    assert report["gpu_backend"] in (None, "cuda", "mps")
    assert "busy" in monitor.format()


def test_logs_summary(caplog):
    with caplog.at_level(logging.INFO, logger="CREvaluator.resources"):
        with ResourceMonitor("logged"):
            pass
    assert any("logged" in record.message for record in caplog.records)


def test_log_can_be_disabled(caplog):
    with caplog.at_level(logging.INFO, logger="CREvaluator.resources"):
        with ResourceMonitor("quiet", log=False):
            pass
    assert not caplog.records


def test_report_is_filled_even_when_block_raises():
    monitor = ResourceMonitor("fails")
    with pytest.raises(ValueError):
        with monitor:
            raise ValueError("boom")
    assert monitor.report["seconds"] >= 0


def test_training_and_evaluation_are_logged(caplog):
    pytest.importorskip("torch")
    from CREvaluator.knowledge_graph.models import TransE, TripleIndex, evaluate_kg_model, train_link_predictor

    triples = [(f"e{i}", "r", f"e{(i + 1) % 6}") for i in range(6)]
    index = TripleIndex.from_triples(triples)
    model = index.create_model(TransE, dim=4)
    with caplog.at_level(logging.INFO, logger="CREvaluator.resources"):
        train_link_predictor(model, index.encode(triples), epochs=2, seed=0)
        evaluate_kg_model(model, index, triples[:2], known_triples=triples)
    messages = [r.message for r in caplog.records]
    assert any("train_link_predictor" in m for m in messages)
    assert any("evaluate_kg_model" in m for m in messages)
