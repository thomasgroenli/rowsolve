"""rowsolve: Gauss–Newton fits of tensor-product splines with a BPX
preconditioner, as a client of gsvk (DESIGN.md)."""

from .field import Field
from .term import Term, cell_samples

__version__ = '0.1.0'

__all__ = ['Field', 'Term', 'cell_samples']
