"""Pydantic schemas for knowledge-base rule files.

Defines the shape every YAML rule must conform to: id, source/citation,
applicability predicate, hard-vs-soft classification, parameters and weight.
Loading fails loudly on a malformed rule rather than silently skipping it.
"""
