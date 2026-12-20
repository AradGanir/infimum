"""Step-size rules: given ``x``, ``f(x)``, ``∇f(x)`` and a direction ``d``, choose ``α``."""

from infimum.methods.components.stepsize._base import Step, StepSize
from infimum.methods.components.stepsize.armijo import Armijo
from infimum.methods.components.stepsize.constant import Constant
from infimum.methods.components.stepsize.exact import ExactQuadratic

__all__ = ["Armijo", "Constant", "ExactQuadratic", "Step", "StepSize"]
