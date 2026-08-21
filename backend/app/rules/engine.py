"""Rule evaluation and constraint compilation.

Selects the knowledge-base rules applicable to a given requirement set and
site, resolves conflicts by precedence (statute > byelaw > vaastu preference)
and emits the hard/soft constraint bundle consumed by the solver and scorer.
"""
