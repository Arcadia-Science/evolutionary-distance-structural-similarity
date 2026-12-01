"""Identity of the loaded numerical builds, independent of installation paths.

Semantic versions alone do not identify a NumPy build: the same release may use
Accelerate or OpenBLAS, changing reductions and weakly identified fit parameters.
"""

import hashlib
import json
import platform
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy
from numpy._core import _multiarray_umath
from scipy.linalg import _fblas
from threadpoolctl import threadpool_info


def signature(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=1)
def numerical_environment():
    """Record compiled extensions and active backends, excluding prefix/thread count.

    Thread count is an execution setting; callers must still use the documented
    single-thread settings for exact replay. The signature is a conservative
    compatibility guard, not a proof of numerical equivalence across machines.
    """
    record = {
        "schema": "numerical-build/v1",
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numpy_build": np.__config__.CONFIG,
        "scipy_build": scipy.__config__.CONFIG,
        "extensions": {
            name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for name, module in [("numpy_multiarray", _multiarray_umath), ("scipy_fblas", _fblas)]
        },
        "backends": sorted(
            [
                {
                    key: item.get(key)
                    for key in (
                        "user_api",
                        "internal_api",
                        "prefix",
                        "version",
                        "threading_layer",
                        "architecture",
                    )
                }
                for item in threadpool_info()
                if item["user_api"] == "blas"
            ],
            key=lambda item: json.dumps(item, sort_keys=True),
        ),
    }
    # Detach nested build configuration from NumPy/SciPy's module dictionaries.
    encoded = json.dumps(record)
    prefixes = {
        prefix
        for module in (np, scipy)
        for prefix in (Path(module.__file__).parents[4], Path(module.__file__).resolve().parents[4])
    }
    for prefix in sorted(prefixes, key=lambda path: len(str(path)), reverse=True):
        encoded = encoded.replace(str(prefix), "<environment>")
    record = json.loads(encoded)
    return {**record, "signature": signature(record)}


def require_numerical_environment(expected):
    actual = numerical_environment()
    if expected.get("signature") != actual["signature"]:
        raise ValueError(
            "Numerical build differs from the required replay environment. "
            "Use publication/conda-replay-osx-64.lock followed by "
            "publication/requirements-analysis.txt; see docs/numerical-reproducibility.md. "
            f"Expected {expected.get('signature')}, found {actual['signature']}."
        )
    return actual
