"""Reader/writer lock: queries share the index; re-indexing swaps it atomically (writer-preferring)."""
import threading
from contextlib import contextmanager


class RWLock:
    def __init__(self):
        self._c = threading.Condition()
        self._readers = 0
        self._writer = False
        self._waiting_writers = 0

    @contextmanager
    def read(self):
        with self._c:
            while self._writer or self._waiting_writers:
                self._c.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._c:
                self._readers -= 1
                self._c.notify_all()

    @contextmanager
    def write(self):
        with self._c:
            self._waiting_writers += 1
            while self._writer or self._readers:
                self._c.wait()
            self._waiting_writers -= 1
            self._writer = True
        try:
            yield
        finally:
            with self._c:
                self._writer = False
                self._c.notify_all()


INDEX_LOCK = RWLock()
