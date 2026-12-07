"""Early stopping counts epochs, resumes its state, and rejects invalid metrics."""

import pytest

from camouflage.tcega_validation import EarlyStopping


def test_patience_counts_epochs_not_validation_calls():
    tracker = EarlyStopping(100, 0.001)
    assert tracker.update(1, 0.8) == (True, False)
    assert tracker.update(5, 0.7) == (True, False)
    for epoch in range(10, 105, 5):
        assert tracker.update(epoch, 0.6995) == (False, False)
    assert tracker.update(105, 0.6995) == (False, True)
    assert tracker.best_epoch == 5


def test_improvement_resets_patience_and_resume_keeps_history():
    tracker = EarlyStopping(10, 0.001)
    tracker.update(1, 0.8)
    tracker.update(5, 0.79)
    resumed = EarlyStopping(**tracker.state_dict())
    assert resumed.update(10, 0.78) == (True, False)
    assert resumed.update(15, 0.78) == (False, False)
    assert resumed.update(20, 0.78) == (False, True)
    assert resumed.best_epoch == 10


def test_invalid_score_and_repeated_epoch_are_rejected():
    tracker = EarlyStopping(5, 0.001)
    with pytest.raises(ValueError):
        tracker.update(1, float("nan"))
    tracker.update(1, 0.5)
    with pytest.raises(ValueError):
        tracker.update(1, 0.4)
