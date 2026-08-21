"""Vaastu + code compliance scoring.

Ranks candidate layouts from the solver and produces one structured report per
candidate: a graded Vaastu score with its per-room breakdown, a binary building
-code verdict, and the solver's optimality flag.

The arithmetic is deterministic and has no LLM in it. :mod:`.explainer` is the
one exception and deliberately the last step: it is handed the finished report
and asked only to rephrase it, never to look at the layout or judge compliance
for itself.

Modules:
    vaastu_scorer   the Vaastu rules, shared with the CP-SAT objective
    code_validator  pass/fail against the standards KB
    report          the two combined into one object per candidate
    explainer       that object, put into plain language
"""
