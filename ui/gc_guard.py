"""Run Python's garbage collector in the UI thread only.

Python's cyclic garbage collector starts in WHICHEVER thread happens to allocate when
its threshold is reached. In this app that is often the measurement worker thread
(circuit fitting and the ML models allocate a lot). If it runs there while the UI
thread is changing Qt objects, PySide crashes at random (seen as a segmentation fault
inside gc_collect / shiboken). So automatic collection is switched off and the UI
thread collects on a timer instead - the same approach as pyqtgraph's GarbageCollector.

Normal memory release (reference counting) is not affected; only the collection of
reference cycles moves to the UI thread.
"""
from __future__ import annotations

import gc
from typing import Optional

from PySide6.QtCore import QObject, QTimer, Slot
from PySide6.QtWidgets import QApplication

INTERVAL_MS = 1000


class MainThreadGarbageCollector(QObject):
    def __init__(self, interval_ms: int = INTERVAL_MS, parent: Optional[QObject] = None):
        super().__init__(parent)
        self.threshold = gc.get_threshold()
        gc.disable()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.check)
        self.timer.start(interval_ms)

    @Slot()
    def check(self) -> None:
        """Collect the generation(s) whose threshold was passed, like automatic GC would."""
        count0, count1, count2 = gc.get_count()
        if count0 > self.threshold[0]:
            if count2 > self.threshold[2]:
                gc.collect(2)
            elif count1 > self.threshold[1]:
                gc.collect(1)
            else:
                gc.collect(0)


_guard: Optional[MainThreadGarbageCollector] = None


def install(app: Optional[QApplication] = None) -> MainThreadGarbageCollector:
    """Install once per application (calling it again returns the same guard)."""
    global _guard
    if _guard is None:
        _guard = MainThreadGarbageCollector(parent=app or QApplication.instance())
    return _guard
