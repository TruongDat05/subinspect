"""Public metric contracts, input validation and streaming resource lifetime."""

from contextlib import nullcontext

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from subinspect.evaluation.metrics import METRICS, StreamingEvaluator, compute_aupro, evaluate


def test_four_metrics_use_explicit_image_scores_and_raw_pooled_pixels():
    labels = [0, 1, 0, 1]
    maps = np.array([[[0, .1], [.2, .3]], [[0, .4], [.7, .8]],
                     [[0, .6], [.8, .9]], [[0, .3], [.4, .5]]], dtype=np.float32)
    masks = np.array([[[0, 0], [0, 0]], [[0, 0], [1, 1]],
                      [[0, 0], [0, 0]], [[0, 0], [0, 1]]], dtype=np.uint8)
    scores = [100., -2., 4., 3.]  # Deliberately unrelated to dense map maxima.
    actual = evaluate(labels, masks, maps, image_scores=scores)
    assert tuple(actual) == METRICS
    assert actual["image_auroc"] == roc_auc_score(labels, scores)
    assert actual["image_ap"] == average_precision_score(labels, scores)
    assert actual["pixel_auroc"] == pytest.approx(roc_auc_score(masks.ravel(), maps.ravel()))
    normalized = np.stack([(x - x.min()) / (x.max() - x.min()) for x in maps])
    assert actual["pixel_auroc"] != roc_auc_score(masks.ravel(), normalized.ravel())


def test_image_scores_are_required():
    with pytest.raises(TypeError, match="image_scores"):
        evaluate([], [], [])


def test_float64_raw_ranking_is_preserved():
    maps = np.array([[[1.0]], [[1.0 + 1e-9]]])
    masks = np.array([[[0]], [[1]]], dtype=np.uint8)
    actual = evaluate([0, 1], masks, maps, image_scores=[1., 1. + 1e-9])
    assert actual["image_auroc"] == actual["pixel_auroc"] == actual["au_pro"] == 1.0


@pytest.mark.parametrize("value", [0, 1])
def test_single_class_undefined_metrics(value):
    maps = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    masks = np.full(maps.shape, value, dtype=np.uint8)
    actual = evaluate([value, value], masks, maps, image_scores=[0., 1.])
    assert all(np.isnan(actual[key]) for key in METRICS)


def test_empty_evaluation_returns_nans():
    assert all(np.isnan(x) for x in evaluate([], [], [], image_scores=[]).values())


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_aupro_is_undefined(value):
    assert np.isnan(compute_aupro([np.array([[0, value]])], [np.array([[0, 1]])]))


@pytest.mark.parametrize("labels,masks,maps,scores", [
    ([0], np.zeros((2, 2, 2)), np.zeros((2, 2, 2)), [0.]),
    ([2], np.zeros((1, 2, 2)), np.zeros((1, 2, 2)), [0.]),
    ([0], np.zeros((1, 2, 3)), np.zeros((1, 2, 2)), [0.]),
    ([0], np.full((1, 2, 2), 255), np.zeros((1, 2, 2)), [0.]),
    ([1], np.zeros((1, 2, 2)), np.zeros((1, 2, 2)), [0.]),
    ([0], np.ones((1, 2, 2)), np.zeros((1, 2, 2)), [0.]),
    ([0], np.zeros((1, 0, 2)), np.zeros((1, 0, 2)), [0.]),
    ([0], np.zeros((1, 2, 2)), np.zeros((1, 2, 2)), []),
    ([0], np.zeros((1, 2, 2)), np.zeros((1, 2, 2)), [np.inf]),
    ([0], np.zeros((1, 2, 2)), np.full((1, 2, 2), np.nan), [0.]),
    ([0], np.zeros((1, 2, 2)), np.zeros((1, 2, 2), dtype=complex), [0.]),
    ([0], np.zeros((1, 2, 2)), np.zeros((1, 2, 2)), [[0.]]),
])
def test_invalid_evaluation_inputs_are_rejected(labels, masks, maps, scores):
    with pytest.raises(ValueError):
        evaluate(labels, masks, maps, image_scores=scores)


def test_context_cleanup_caching_and_lifecycle(tmp_path):
    evaluator = StreamingEvaluator(work_dir=tmp_path)
    with pytest.raises(RuntimeError, match="with block"):
        evaluator.compute()
    with evaluator:
        evaluator.update(1, np.array([[0, 1]]), np.array([[0., 1.]]), 4.)
        result = evaluator.compute()
        result["au_pro"] = 99.
        assert evaluator.compute()["au_pro"] == 1.
        assert len(list(tmp_path.iterdir())) == 1
        with pytest.raises(RuntimeError, match="after compute"):
            evaluator.update(0, np.array([[0]]), np.array([[0.]]), 0.)
    assert not list(tmp_path.iterdir())
    with pytest.raises(RuntimeError, match="with block"):
        evaluator.compute()
    with pytest.raises(RuntimeError, match="once"):
        with evaluator:
            pass
    evaluator.close()  # Idempotent.


@pytest.mark.parametrize("mode", ["empty", "nonfinite", "caller_exception", "compute_exception"])
def test_temporary_spool_cleanup_on_every_exit(tmp_path, monkeypatch, mode):
    error = RuntimeError if mode in ("caller_exception", "compute_exception") else ValueError
    expected = nullcontext() if mode == "empty" else pytest.raises(error)
    with expected:
        with StreamingEvaluator(work_dir=tmp_path) as evaluator:
            if mode == "empty":
                assert all(np.isnan(x) for x in evaluator.compute().values())
            elif mode == "nonfinite":
                evaluator.update(1, np.array([[0, 1]]), np.array([[np.nan, 1.]]), 0.)
            elif mode == "caller_exception":
                raise RuntimeError("caller failed")
            else:
                evaluator.update(1, np.array([[0, 1]]), np.array([[0., 1.]]), 0.)
                def fail(*args, **kwargs):
                    raise RuntimeError("search failed")
                monkeypatch.setattr(np, "searchsorted", fail)
                evaluator.compute()
    assert not list(tmp_path.iterdir())
