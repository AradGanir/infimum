class LineSearchSolver:
    def __init__(self, direction, step, stop, callbacks=()):
        raise NotImplementedError
    def solve(self, obj, x0):
        raise NotImplementedError