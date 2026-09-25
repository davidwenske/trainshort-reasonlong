"""The tasks: possession stories and the CLUTRR benchmark.

Every task is generated as an abstract story, the ground-truth object, and
rendered into two views. The event view is the padded integer arrays FHM
reads from, while the text view is the byte-level text the sequence
baselines read. Both views of one story carry the same ground truth, and
the test suite pins that. The package is numpy and stdlib only.
"""

from typing import NamedTuple


class TextExample(NamedTuple):
    """A story's text view, the rendered byte string and its supervised answer span."""

    text: str
    answer_start: int
    answer: str
