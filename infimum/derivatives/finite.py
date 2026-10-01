from infimum.core.objective import Objective

h = 1e-8

def forward_difference_approximation(f, x):
    return (f(x+h) - f(x)) / h

def backward_difference_approximation(f, x):
    return (f(x) - f(x-h)) / h

def central_difference_approximation(f, x):
    return (f(x+h) - f(x - h)) / (2*h)

def central_diff_approximation_2nd_derivative(f, x):
    numerator = f(x+h) - 2*f(x) + f(x-h)
    return numerator / h**2