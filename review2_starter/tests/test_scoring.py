import numpy as np
import pytest
from src.scoring import hybrid_scores, binary_metrics, select_alpha_threshold

def test_hybrid_formula():
    lexical = np.array([0.2, 0.8])
    semantic = np.array([0.8, 0.2])
    assert np.allclose(hybrid_scores(lexical, semantic, 0.6), [0.56, 0.44])

def test_alpha_out_of_range():
    with pytest.raises(ValueError):
        hybrid_scores(np.array([0.2]), np.array([0.3]), 1.2)

def test_metrics():
    result = binary_metrics([1, 0, 1], [0.9, 0.2, 0.4], 0.5)
    assert result["precision"] == 1.0
    assert result["recall"] == 0.5
    assert result["f1"] == pytest.approx(2 / 3)

def test_validation_selection_returns_parameters():
    result = select_alpha_threshold(
        [1, 0, 1, 0],
        np.array([0.7, 0.2, 0.6, 0.1]),
        np.array([0.8, 0.1, 0.7, 0.2]),
        alphas=[0.0, 0.5, 1.0],
        thresholds=[0.3, 0.5, 0.7],
    )
    assert 0.0 <= result["alpha"] <= 1.0
    assert 0.0 <= result["threshold"] <= 1.0
