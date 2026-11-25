"""rowsolve: the solution of a row system on its space, as a client of gsvk
(docs/ROWSYSTEM.md).

    system = rowsolve.RowSystem(space, n_ch, [rowsolve.Term(...), ...])
    solution = rowsolve.solve(system, device=gsvk.device(1))
    v = solution(x)

A RowSystem states the objective (docs/ROWSYSTEM.md §2); the solver owns how
it is reached (§3).
"""

from . import losses
from .solve import Solution, Stop, solve
from .system import RowSystem, Term

__version__ = '0.2.0'

__all__ = ['RowSystem', 'Solution', 'Stop', 'Term', 'losses', 'solve']
