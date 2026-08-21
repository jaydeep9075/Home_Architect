"""Candidate layout generation.

Drives the CP-SAT search under a fixed seed and time budget, collecting a
diverse set of feasible layouts to hand to ``app.scoring``. Deterministic:
the same inputs and seed always produce the same candidates.
"""
