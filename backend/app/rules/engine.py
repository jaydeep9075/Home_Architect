"""Superseded by :mod:`app.rules.priority` and :mod:`app.solver.layout_solver`.

Rule *selection and precedence* -- statute over byelaw over Vaastu preference,
and what to do when two rules of equal standing contradict -- lives in
``app.rules.priority``. Compiling the result into solver constraints happens in
``app.solver.layout_solver``, against OR-Tools directly.

Splitting it this way keeps the part that has to be explainable to a customer
("this rule won, and here is the one it overrode") separate from the part that
has to be fast.

Kept as a signpost. Add nothing here.
"""
