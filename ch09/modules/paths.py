"""Shared set-up for Chapter 9 scripts: import paths (common/, Chapter 8 synthetic claims data)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(CODE, "common"))
sys.path.insert(0, os.path.join(CODE, "ch08", "modules"))
sys.path.insert(0, HERE)
