"""Constraint / rule engine.

Compiles knowledge-base rules plus parsed requirements into concrete,
machine-checkable constraints: hard constraints handed to the solver
(setbacks, minimum room dimensions, FAR/coverage limits) and soft
constraints carried forward as scoring weights (vaastu orientation
preferences, adjacency wishes). Deterministic.
"""
