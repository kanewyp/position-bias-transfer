"""posbias: shared, tested code for the position-bias distillation project.

core (definitions) -> data (pairs) -> judge (verdict log-probs) -> metrics (A, B_pos, ...).
Keep this package small: code lands here only when two experiments need it (README, rule 3).
"""

__version__ = "0.1.0"
