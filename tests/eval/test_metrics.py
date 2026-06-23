import pytest

from docseg.eval.metrics import boundary_precision_recall, pk, windiff


def test_boundary_precision_recall_tolerance():
    precision, recall = boundary_precision_recall([10, 20], [11, 30], tolerance=1)
    assert pytest.approx(precision, rel=1e-9) == 0.5
    assert pytest.approx(recall, rel=1e-9) == 0.5


def test_pk_windiff_identical():
    reference = [3, 6]
    predicted = [3, 6]
    n_units = 9
    window_size = 3
    assert pk(reference, predicted, n_units, window_size) == 0.0
    assert windiff(reference, predicted, n_units, window_size) == 0.0
