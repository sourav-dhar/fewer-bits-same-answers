"""Fake torch: a Blackwell GPU, or none when QGATE_FAKE_NO_GPU is set."""

import os
from types import SimpleNamespace

version = SimpleNamespace(cuda="13.0")


class cuda:
    @staticmethod
    def is_available():
        return not os.environ.get("QGATE_FAKE_NO_GPU")

    @staticmethod
    def get_device_capability(index):
        major, minor = os.environ.get("QGATE_FAKE_CC", "12.0").split(".")
        return int(major), int(minor)

    @staticmethod
    def get_device_properties(index):
        return SimpleNamespace(total_memory=96 * 1024**3)

    @staticmethod
    def get_device_name(index):
        return "FAKE Blackwell GPU"

    @staticmethod
    def device_count():
        return 1

    @staticmethod
    def reset_peak_memory_stats(index):
        pass

    @staticmethod
    def max_memory_allocated(index):
        return 0
