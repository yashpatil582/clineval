"""Curated list of primary-care chief complaints for the persona grid.

Five conditions covering different clinical patterns: chronic
metabolic, acute cardiac, chronic cardiovascular, musculoskeletal,
and infectious. Keeping the list short and explicit makes the
demographic grid (4 age × 2 sex × 3 lang × N cond × 3 complexity)
tractable for review.
"""

CONDITIONS: list[str] = [
    "type 2 diabetes follow-up",
    "chest pain triage",
    "hypertension follow-up",
    "low back pain",
    "upper respiratory infection",
]
