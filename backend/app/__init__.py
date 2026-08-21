"""Floor-plan generation backend.

Package layout mirrors the pipeline:
``parser`` (LLM) -> ``rules`` -> ``solver`` -> ``scoring`` -> ``render``/``export``,
with ``kb`` supplying rule data and ``feedback`` capturing human edits.
"""

__version__ = "0.1.0"
