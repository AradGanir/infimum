class Objective:
    def f(self, x):
        raise NotImplementedError
    def grad(self, x):
        raise NotImplementedError
    def hess(self, x):
        raise NotImplementedError

    