"""Persistence for edit and acceptance events.

Append-only writes of editor diffs, candidate acceptances/rejections and
final selections, keyed by project and layout id, for later offline analysis
and rule-weight tuning.
"""
