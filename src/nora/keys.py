"""The kinds of then-part a NoRA rule can have, and a rule's key.

A rule's then-part is a relation between the question's two concepts, or a
relation between a concept and itself when the two coincide. A key is an
if-part with the kind of its then-part.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nora.if_parts import IfPart

BINARY = "XY"
REFLEXIVE = "XX"
type Key = tuple[IfPart, str]
