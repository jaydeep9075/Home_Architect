"""YAML loading and caching for knowledge-base rule files.

Walks ``settings.knowledge_base_path``, parses every ``*.yaml`` under
``vaastu/`` and ``standards/``, validates it against the rule schema and
returns an in-memory, immutable registry keyed by rule id.
"""
