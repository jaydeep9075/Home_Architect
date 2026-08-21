"""Feedback capture for future learning.

Persists what humans actually did with generated plans: manual edits in the
editor, accepted/rejected candidates, and final chosen layouts. This is the
training/tuning corpus for later rule-weight calibration. Write-mostly; it
never influences a generation run in-flight.
"""
