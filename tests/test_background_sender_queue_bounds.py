"""Batch 3B: Bounded export queue tests for BackgroundSender."""

from __future__ import annotations

import threading

from decimalai._config import BackgroundSender


def test_background_sender_drops_non_blockingly_past_max_queue_size():
    gate = threading.Event()
    executed: list[int] = []

    sender = BackgroundSender(max_queue_size=3)
    try:
        def _blocked(i: int):
            gate.wait(timeout=5.0)
            executed.append(i)

        results = [sender.submit(_blocked, i) for i in range(8)]
        assert results[:3] == [True, True, True]
        assert results[3:] == [False, False, False, False, False]

        st_full = sender.status()
        assert st_full.queue_depth <= 3
        assert st_full.dropped == 5

        # Release worker and flush: exactly the 3 queued items execute.
        gate.set()
        assert sender.flush(timeout=5.0) == 0
        assert sorted(executed) == [0, 1, 2]

        st_after = sender.status()
        assert st_after.sent == 3
        assert st_after.dropped == 5
        assert st_after.queue_depth == 0

        # Subsequent submissions succeed normally after draining.
        assert sender.submit(executed.append, 99) is True
        assert sender.flush(timeout=5.0) == 0
        assert 99 in executed
        assert sender.status().sent == 4
    finally:
        gate.set()
        sender.shutdown()


def test_background_sender_reads_max_queue_size_from_env(monkeypatch):
    monkeypatch.setenv("DECIMAL_MAX_EXPORT_QUEUE_SIZE", "42")
    sender = BackgroundSender()
    assert sender._max_queue_size == 42
    assert sender.status().dropped == 0
