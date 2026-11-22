"""
Pytest configuration.

On Windows with CUDA PyTorch, the Python interpreter can crash during shutdown after CUDA
has been used (exit status 0xC0000409), even when every test passed. That turns a green
test run into a failure for scripts like reproduce_all.py. After pytest has printed its
summary, exit explicitly with pytest's own status code instead of going through the
interpreter teardown.
"""
import os
import sys

_status = {"code": 0}


def pytest_sessionfinish(session, exitstatus):
    _status["code"] = int(exitstatus)


def pytest_unconfigure(config):
    if sys.platform == "win32":
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(_status["code"])
