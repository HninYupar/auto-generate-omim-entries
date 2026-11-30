"""SHELDON + candidate triage: the same search, plus a final pass that judges every
paper the run retrieved, not only the ones the finalize stage chose to list.

Importing this package registers the method as `sheldon_triage`.
Run it like SHELDON:  sheldon run -b omim -m sheldon_triage ...
"""

from sheldon.methods.sheldon_triage.method import SheldonTriage

__all__ = ["SheldonTriage"]
