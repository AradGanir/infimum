from dataclasses import dataclass

import pytest

from infimum.core import Capability, IncompatibleProblem, run
from infimum.methods import REGISTRY, GradientDescent, Hyperparameter, Method, MethodInfo, register
from infimum.methods.components.stepsize import ExactQuadratic
from infimum.problems import Rosenbrock

INFO = MethodInfo(name="test method", category="test", requires=Capability.VALUE, reference="X")


def test_gradient_descent_is_registered():
    assert REGISTRY["Gradient descent"] is GradientDescent
    info = GradientDescent.info
    assert info.category == "firstorder" and info.reference == "Cauchy1847"
    assert info.requires == Capability.VALUE | Capability.GRADIENT


def test_register_rejects_classes_that_break_the_contract():
    class NotAMethod:
        info = INFO

    @dataclass
    class NotFrozen(Method):
        info = INFO

    @dataclass(frozen=True)
    class NoInfo(Method):
        pass

    @dataclass(frozen=True)
    class UnknownHyperparameter(Method):
        info = MethodInfo(
            name="u",
            category="t",
            requires=Capability.VALUE,
            reference="X",
            hyperparameters=(Hyperparameter(name="eta", meaning="m"),),
        )

    for cls in (NotAMethod, NotFrozen, NoInfo, UnknownHyperparameter):
        with pytest.raises(TypeError):
            register(cls)


def test_register_rejects_duplicate_names():
    @dataclass(frozen=True)
    class Impostor(Method):
        info = MethodInfo(
            name="Gradient descent", category="t", requires=Capability.VALUE, reference="X"
        )

    with pytest.raises(ValueError):
        register(Impostor)
    assert REGISTRY["Gradient descent"] is GradientDescent


def test_required_capabilities_include_the_components():
    assert GradientDescent().required_capabilities == Capability.VALUE | Capability.GRADIENT
    assert GradientDescent(ExactQuadratic()).required_capabilities == (
        Capability.VALUE | Capability.GRADIENT | Capability.HESSIAN
    )


def test_runner_refuses_a_problem_without_a_required_capability():
    class NoHessian(Rosenbrock):
        def __init__(self):
            super().__init__()
            self.capabilities = Capability.VALUE | Capability.GRADIENT

    with pytest.raises(IncompatibleProblem):
        run(GradientDescent(ExactQuadratic()), NoHessian())


def test_base_run_is_abstract():
    with pytest.raises(NotImplementedError):
        Method().run(None, None, None)
