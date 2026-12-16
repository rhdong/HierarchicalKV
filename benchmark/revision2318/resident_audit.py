"""Exact dense host oracle; no changes to the timed cache service or its policy."""

import numpy as np


def audit_residents_array(keys, scores, last_epoch, previous):
    assert keys.ndim == scores.ndim == 1 and keys.shape == scores.shape
    assert last_epoch.shape == previous.shape
    assert bool(((keys >= 0) & (keys < last_epoch.size)).all()), "resident key outside universe"
    current = np.zeros(last_epoch.size, dtype=np.bool_)
    current[keys] = True
    assert np.count_nonzero(current) == keys.size, "duplicate resident keys"
    assert bool((last_epoch[keys] > 0).all()), "unrequested resident key"
    assert np.array_equal(scores, last_epoch[keys]), "resident score mismatch"
    return current, int(np.count_nonzero(previous & ~current))
