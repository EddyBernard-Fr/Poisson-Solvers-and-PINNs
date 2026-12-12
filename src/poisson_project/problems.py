import numpy as np
import torch

def u_exacte_1d(x, alpha = 0, beta = 0):
    return np.sin(np.pi * x) + (alpha+(beta-alpha)*x)

def f_poisson_1d(x):
    return (np.pi**2)*np.sin(np.pi * x) 

def u_exacte_2d(x, y):
    return np.sin(np.pi * x) * np.sin(np.pi * y)

def f_poisson_2d(x, y):
    return 2*np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)


def u_exacte_2d_points(points):
    points = np.asarray(points)

    if points.ndim < 1 or points.shape[-1] != 2:
        raise ValueError(
            "La dernière dimension doit être de taille 2."
        )

    return u_exacte_2d(
        points[..., 0],
        points[..., 1]
    )

def gradient_u_exacte_2d(x, y):
    
    return np.stack((np.pi*np.cos(np.pi*x)*np.sin(np.pi*y), np.pi*np.sin(np.pi*x)*np.cos(np.pi*y)), axis=-1)


