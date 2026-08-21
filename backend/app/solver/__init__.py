"""Layout generation (OR-Tools).

Searches for floor-plan geometries that satisfy the hard constraints:
room placement and sizing, circulation, wall/door/window positions.
Built on CP-SAT -- fully deterministic given a seed. Emits a set of
candidate layouts for scoring; makes no aesthetic judgements itself.
"""
