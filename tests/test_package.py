"""Smoke tests for the SteelSight package."""

from importlib import import_module
from unittest import TestCase


class PackageTests(TestCase):
    def test_package_imports(self) -> None:
        import_module("steelsight")
