"""Probe: reaches the package by a computed name, which grep would miss and ast catches."""
import importlib

module = importlib.import_module("rdpress" + ".classify")
