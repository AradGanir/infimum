import numpy as np


def _steps(x, h):
    return h*np.maximum(1.0, np.abs(x))

def grad_forward(f, x, h=1e-8):
    x = np.asarray(x, dtype=np.float64)
    steps = _steps(x, h)
    f0 = f(x)
    g = np.empty_like(x)
    for i in range(x.size):
        xp = x.copy()
        xp[i] += steps[i]
        g[i] = (f(xp)-f0) / steps[i]
    return g

def grad_backward(f, x, h=1e-8):
    x = np.asarray(x, dtype=np.float64)
    steps = _steps(x, h)
    f0 = f(x)
    g = np.empty_like(x)
    for i in range(x.size):
        xm = x.copy()
        xm[i] -= steps[i]
        g[i] = (f0 - f(xm)) / steps[i]
    return g

def grad_central(f, x, h=1e-6):
    x = np.asarray(x, dtype=np.float64)
    steps = _steps(x, h)
    f0 = f(x)
    g = np.empty_like(x)
    for i in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp[i] += steps[i]
        xm[i] -= steps[i]
        g[i] = (f(xp) - f(xm)) / (2*steps[i])
    return g

def hess_from_f(f, x, h=1e-4):
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    steps = _steps(x, h)
    H = np.empty((n, n))
    for i in range(n):
        for j in range(i, n):
            xpp, xpm, xmp, xmm = x.copy(), x.copy(), x.copy(), x.copy()
            xpp[i] += steps[i]
            xpp[j] += steps[j]
            xpm[i] += steps[i]
            xpm[j] -= steps[j]
            xmp[i] -= steps[i]
            xmp[j] += steps[j]
            xmm[i] -= steps[i]
            xmm[j] -= steps[j]
            H[i, j] = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4 * steps[i] * steps[j])
            H[j, i] = H[i, j]
    return H


def hess_from_grad(grad, x, h=1e-6):
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    steps = _steps(x, h)
    H = np.empty((n, n))
    for j in range(n):
        xp, xm = x.copy(), x.copy()
        xp[j] += steps[j]
        xm[j] -= steps[j]
        H[:, j] = (grad(xp) - grad(xm)) / (2 * steps[j])
    return (H + H.T) / 2

