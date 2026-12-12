"""Capturing the agent log for reports while still showing it in the console."""

import contextlib
import io
import os
import sys

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


class _Tee(io.StringIO):
    def write(self, text):
        sys.__stdout__.write(text)
        sys.__stdout__.flush()
        return super().write(text)


@contextlib.contextmanager
def capture_output():
    """Yield a buffer that receives everything printed inside the block."""
    log = _Tee()
    with contextlib.redirect_stdout(log):
        yield log
