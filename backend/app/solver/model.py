"""CP-SAT model construction.

Translates constraint value objects into OR-Tools variables and constraints:
room rectangles, non-overlap, containment within the buildable envelope,
corridor connectivity and door placement.
"""
