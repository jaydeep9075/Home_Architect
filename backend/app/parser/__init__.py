"""Requirement parsing (LLM-backed).

The ONLY module permitted to call an LLM. Turns free-form client briefs
("3BHK, north-facing plot, 30x40, pooja room near kitchen") into a strict,
validated requirements structure. The LLM never emits geometry, coordinates
or scores -- it extracts intent, and its output is schema-checked before it
reaches the deterministic pipeline.
"""
