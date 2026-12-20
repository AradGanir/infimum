"""The Moré–Garbow–Hillstrom unconstrained test set ([more1981]).

Problems 1–18 of [more1981] Section 3, the fixed-dimension ones, each a
:class:`MGHProblem` in residual (sum-of-squares) form with value, gradient
and Hessian. Problem 1 (Rosenbrock) already exists as
:class:`infimum.problems.analytic.Rosenbrock` (id ``mgh/rosenbrock``) and is
listed here rather than duplicated.

Sources and verification: function definitions, data, ``m`` for the
variable-``m`` problems and starting points follow the authors' Fortran
(ACM TOMS Algorithm 566) and the Argonne report ANL-AMD-TM-324 (1978), the
preprint of [more1981] with the same numbering, starting points and minima.
Where the paper prints only some digits of ``f*`` (``8.21487…·10⁻³``) or of
``x*``, ``f_star`` and ``x_star`` hold full-precision values computed here:
a least-squares solve from ``x₀`` (scipy, offline), polished by Newton steps
on ``∇f = 0`` with the exact Hessian; the tests check that they agree with
every printed digit and with the report's 7-digit final residual norms.
"""

from infimum.problems.analytic import Rosenbrock
from infimum.problems.mgh._base import MGHProblem
from infimum.problems.mgh.bard import Bard
from infimum.problems.mgh.beale import Beale
from infimum.problems.mgh.biggs_exp6 import BiggsEXP6
from infimum.problems.mgh.box3d import Box3D
from infimum.problems.mgh.brown_badly_scaled import BrownBadlyScaled
from infimum.problems.mgh.brown_dennis import BrownDennis
from infimum.problems.mgh.freudenstein_roth import FreudensteinRoth
from infimum.problems.mgh.gaussian import Gaussian
from infimum.problems.mgh.gulf import GulfResearch
from infimum.problems.mgh.helical_valley import HelicalValley
from infimum.problems.mgh.jennrich_sampson import JennrichSampson
from infimum.problems.mgh.kowalik_osborne import KowalikOsborne
from infimum.problems.mgh.meyer import Meyer
from infimum.problems.mgh.osborne1 import Osborne1
from infimum.problems.mgh.powell_badly_scaled import PowellBadlyScaled
from infimum.problems.mgh.powell_singular import PowellSingular
from infimum.problems.mgh.wood import Wood

#: Problems 1–18 of [more1981], in the paper's order.
MGH_PROBLEMS = (
    Rosenbrock,
    FreudensteinRoth,
    PowellBadlyScaled,
    BrownBadlyScaled,
    Beale,
    JennrichSampson,
    HelicalValley,
    Bard,
    Gaussian,
    Meyer,
    GulfResearch,
    Box3D,
    PowellSingular,
    Wood,
    KowalikOsborne,
    BrownDennis,
    Osborne1,
    BiggsEXP6,
)

__all__ = [
    "MGH_PROBLEMS",
    "Bard",
    "Beale",
    "BiggsEXP6",
    "Box3D",
    "BrownBadlyScaled",
    "BrownDennis",
    "FreudensteinRoth",
    "Gaussian",
    "GulfResearch",
    "HelicalValley",
    "JennrichSampson",
    "KowalikOsborne",
    "MGHProblem",
    "Meyer",
    "Osborne1",
    "PowellBadlyScaled",
    "PowellSingular",
    "Rosenbrock",
    "Wood",
]
