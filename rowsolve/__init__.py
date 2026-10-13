"""rowsolve: Gauss–Newton fits of tensor-product splines with a BPX
preconditioner, as a client of gsvk (DESIGN.md)."""

from . import fit, losses
from .fit import Fit
from .field import Field
from .solve import BPX, GaussNewton, Jacobi, Result, solve
from .term import Term, cell_samples

__version__ = '0.1.0'

__all__ = ['BPX', 'Field', 'Fit', 'GaussNewton', 'Jacobi', 'Result', 'Term', 'cell_samples',
           'fit', 'losses', 'solve']
