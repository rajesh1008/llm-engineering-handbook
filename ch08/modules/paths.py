"""Shared set-up for Chapter 8 scripts: import paths (common/, ch07 evalkit for WikiText windows)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(CODE, "common"))
sys.path.insert(0, os.path.join(CODE, "ch07", "modules"))
sys.path.insert(0, HERE)
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))
