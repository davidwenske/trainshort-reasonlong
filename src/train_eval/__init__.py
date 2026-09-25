"""Training loops and evaluation runners for the tasks.

The modules here connect the task generators to FHM. Each builds its
task's codes, turns stories into device arrays, trains the task's
controller by answer cross-entropy alone with soft selection and one
training story per step, and evaluates hard-selection accuracy on
held-out evaluation stories. This module holds what both tasks share:
the number of bins and the presence floor.
"""

from typing import Any

# The optimizer's internal state, threaded through training but never
# inspected here. optax ships no type information, so this names the
# opacity explicitly rather than letting an unknown type spread.
OptimizerState = Any

# The number of frequency bins every task's codebooks draw at, and the
# presence floor of the create-vs-replace decision. At this width the
# computed presence capacity is two bindings per bundle, so every present
# read in a full bundle clears the floor.
N_BINS = 256
PRESENCE_FLOOR = 0.5
