"""Shared set-up for Chapter 7 scripts: import paths. Chapter 6 builds on kgpt (ch04) and the ch05 loop and corpus."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(CODE, "common"))
sys.path.insert(0, os.path.join(CODE, "ch04", "modules"))
sys.path.insert(0, os.path.join(CODE, "ch05", "modules"))
