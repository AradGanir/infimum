import numyp as np

class StepSize:
    def __call__(self, obj, state, d) -> float:
        raise NotImplementedError
