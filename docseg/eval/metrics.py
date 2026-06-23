from typing import List, Tuple


def _in_same_segment(boundaries: List[int], i: int, j: int) -> bool:
    """Return True if units i and j are in the same segment according to boundaries.

    Boundaries are interpreted as segment start indices (excluding 0). A unit x and y
    are in the same segment if there is no boundary b with i < b <= j.
    """
    if not boundaries:
        return True
    # boundaries expected sorted
    for b in boundaries:
        if i < b <= j:
            return False
    return True


def boundary_precision_recall(reference: List[int], predicted: List[int], tolerance: int = 0) -> Tuple[float, float]:
    """Compute precision and recall for boundary detection.

    A predicted boundary counts as a true positive if it matches (within tolerance)
    a reference boundary that has not already been matched.
    """
    ref = sorted(reference)
    pred = sorted(predicted)
    if not pred:
        precision = 1.0 if not ref else 0.0
    if not ref:
        recall = 1.0 if not pred else 0.0

    matched_refs = set()
    tp = 0
    for p in pred:
        for r in ref:
            if r in matched_refs:
                continue
            if abs(p - r) <= tolerance:
                tp += 1
                matched_refs.add(r)
                break

    precision = tp / len(pred) if pred else (1.0 if not ref else 0.0)
    recall = tp / len(ref) if ref else (1.0 if not pred else 0.0)
    return precision, recall


def pk(reference: List[int], predicted: List[int], n_units: int, window_size: int) -> float:
    """Compute P_k metric (probability that two units k apart are wrongly segmented).

    We compare units i and i+window_size for i in [0, n_units-window_size).
    """
    if n_units <= window_size:
        return 0.0
    ref = sorted(reference)
    pred = sorted(predicted)
    denom = n_units - window_size
    errors = 0
    for i in range(0, denom):
        ref_same = _in_same_segment(ref, i, i + window_size)
        pred_same = _in_same_segment(pred, i, i + window_size)
        if ref_same != pred_same:
            errors += 1
    return errors / denom


def windiff(reference: List[int], predicted: List[int], n_units: int, window_size: int) -> float:
    """Compute WindowDiff metric.

    For each window starting at i (length window_size), count boundaries inside the
    window (i < b <= i+window_size). WindowDiff is the proportion of windows where
    the counts differ between reference and predicted.
    """
    if n_units <= window_size:
        return 0.0
    ref = sorted(reference)
    pred = sorted(predicted)
    denom = n_units - window_size
    errors = 0
    for i in range(0, denom):
        ref_count = sum(1 for b in ref if i < b <= i + window_size)
        pred_count = sum(1 for b in pred if i < b <= i + window_size)
        if ref_count != pred_count:
            errors += 1
    return errors / denom
