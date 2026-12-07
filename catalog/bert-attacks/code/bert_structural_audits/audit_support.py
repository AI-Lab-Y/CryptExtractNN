"""Import local forward models without running command-line entry points."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType


ROOT = Path(__file__).resolve().parents[3]


def load_model_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # Dataclasses resolve types via the module registry.
    try:
        if sys.platform == "win32" and importlib.util.find_spec("resource") is None:
            # Two upstream modules import resource for an unused RSS tracker.
            # Leave the shim empty so accidentally sampling RSS fails explicitly.
            sys.modules["resource"] = ModuleType("resource")
            try:
                spec.loader.exec_module(module)
            finally:
                del sys.modules["resource"]
        else:
            spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        raise
    return module
