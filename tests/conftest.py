"""Pin the test suite to CPU before jax initializes a backend.

The tests are demo-scale arrays; running them on CPU makes the suite independent of
GPU availability and keeps test runs from preallocating GPU memory out from under
notebooks or training. Override from the shell with JAX_PLATFORMS=cuda if ever
needed.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
