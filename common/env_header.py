"""Print a reproducibility header at the top of every script's output."""
import platform, sys
def header(title):
    import importlib
    vers = []
    for m in ("torch", "transformers", "numpy"):
        try:
            vers.append(f"{m} {importlib.import_module(m).__version__}")
        except Exception:
            pass
    print(f"# {title}")
    print(f"# python {sys.version.split()[0]} | {' | '.join(vers)} | {platform.machine()} CPU")
    print()
