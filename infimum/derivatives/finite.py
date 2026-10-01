def grad_forward(f, x, h):
    return (f(x+h) - f(x)) / h

def grad_backward(f, x, h):
    return (f(x) - f(x-h)) / h

def grad_central(f, x, h):
    return (f(x+h) - f(x - h)) / (2*h)

def hess_from_f(f, x, h):
    numerator = f(x+h) - 2*f(x) + f(x-h)
    return numerator / h**2

def hess_from_grad(f, x, h):
    numerator = f(x+h) - f(x-h)
    H = numerator / h**2
    return (H + H.T) / 2
