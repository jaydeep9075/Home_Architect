"""Superseded by :mod:`app.solver.layout_solver`.

Constraints are built directly against OR-Tools there -- ``add_minimum_size_constraints``,
``add_proportion_constraints``, ``add_envelope_constraints``,
``add_compactness_constraints``, ``add_habitability_constraints`` -- rather than
through a solver-agnostic intermediate layer.

That intermediate layer was worth having only if a second solver backend were
coming. None is, and the indirection cost real clarity: a constraint expressed
twice, once as a value object and once as CP-SAT calls, is a constraint that can
disagree with itself.

Kept as a signpost. Add nothing here.
"""
