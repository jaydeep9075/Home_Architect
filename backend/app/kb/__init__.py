"""Knowledge base loaders.

Reads and validates the YAML rule files under ``/knowledge-base`` -- vaastu
principles and building standards (NBC + local byelaws) -- and exposes them
as typed, cached, queryable objects. Pure data access: no interpretation of
rules happens here, only loading, schema validation and indexing.
"""
