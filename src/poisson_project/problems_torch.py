"""Solutions analytiques et seconds membres PyTorch du problème de Poisson 2D.

Ce module est facultatif pour les solveurs classiques NumPy/SciPy.
Il emploie exclusivement des opérations PyTorch afin de permettre
la différentiation automatique par rapport aux coordonnées.
"""

import torch


def u_exacte_torch(X):
    """Évalue la solution exacte sin(pi*x)*sin(pi*y) sur le carré unité.

    Parameters
    ----------
    X : torch.Tensor, shape (N, 2)
        Points d'évaluation, avec coordonnées dans les deux colonnes.

    Returns
    -------
    torch.Tensor, shape (N, 1)
        Valeurs de la solution exacte. Le graphe autograd est préservé.

    Notes
    -----
    La solution satisfait les conditions de Dirichlet homogènes
    sur le bord de [0, 1]^2 et -Delta(u) = 2*pi**2*u.
    """
    x = X[:, 0:1]
    y = X[:, 1:2]
    return torch.sin(torch.pi * x) * torch.sin(torch.pi * y)


def f_poisson_2d_torch(X):
    """Évalue le second membre du problème de Poisson trigonométrique.

    Parameters
    ----------
    X : torch.Tensor, shape (N, 2)
        Points d'évaluation (x, y).

    Returns
    -------
    torch.Tensor, shape (N, 1)
        Valeurs de 2*pi**2*sin(pi*x)*sin(pi*y).

    Notes
    -----
    Les calculs restent différentiables et conservent le type et
    l'appareil du tenseur d'entrée.
    """
    x = X[:, 0:1]
    y = X[:, 1:2]
    return 2 * torch.pi**2 * torch.sin(torch.pi * x) * torch.sin(torch.pi * y)
