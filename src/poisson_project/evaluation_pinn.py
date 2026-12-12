"""Évaluation de l'erreur des réseaux PINN pour le problème de Poisson 2D.

Les erreurs sont mesurées sur des ensembles finis de points ; elles ne sont
pas assimilées aux normes fonctionnelles continues sur le domaine.
"""

import torch
import numpy as np

from poisson_project.problems_torch import u_exacte_torch


def grille_validation_pinn(n=51, dtype=torch.float64):
    """Construit une grille cartésienne uniforme sur le carré unité.

    Parameters
    ----------
    n : int, optional
        Nombre de points dans chaque direction, bord compris. ``n >= 2``.
    dtype : torch.dtype, optional
        Type flottant des coordonnées, ``torch.float64`` par défaut.

    Returns
    -------
    torch.Tensor, shape (n*n, 2)
        Coordonnées de la grille, rangées avec l'indice de ``y`` variant
        le plus rapidement (``indexing='ij'`` et mise à plat standard).

    Raises
    ------
    TypeError
        Si ``n`` n'est pas un entier (booléens exclus).
    ValueError
        Si ``n < 2``.
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("n doit être un entier supérieur ou égal à 2.")
    if n < 2:
        raise ValueError("n doit être supérieur ou égal à 2.")

    t = torch.linspace(0, 1, n, dtype=dtype)
    x, y = torch.meshgrid(t, t, indexing="ij")
    return torch.stack((x, y), dim=-1).reshape(-1, 2)


def erreurs_pinn(model, X_val, X_bord):
    """Calcule trois mesures discrètes de l'erreur d'un PINN.

    Parameters
    ----------
    model : callable
        Fonction PyTorch ``model(X)`` renvoyant une valeur scalaire par
        point de coordonnées ``X``.
    X_val : torch.Tensor, shape (N, 2)
        Points de validation du domaine, avec ``N >= 1``.
    X_bord : torch.Tensor, shape (M, 2)
        Points de validation du bord, avec ``M >= 1``.

    Returns
    -------
    dict[str, numpy.float64]
        ``E_inf`` : maximum des erreurs absolues sur ``X_val``.
        ``E_EQM`` : moyenne des erreurs au carré sur ``X_val``.
        ``E_bord_inf`` : maximum des valeurs absolues sur ``X_bord``.

    Notes
    -----
    La fonction suppose une condition de Dirichlet homogène. Les trois
    erreurs sont discrètes. Le contexte ``torch.no_grad()`` est valide,
    puisque seules les valeurs des modèles sont évaluées (sans dérivées).
    """
    with torch.no_grad():
        u_num = model(X_val)
        u_exact = u_exacte_torch(X_val)
        valeurs_bord = model(X_bord)
        difference = (u_num - u_exact).abs()
        return {
            "E_inf": np.float64(difference.max().item()),
            "E_EQM": np.float64(difference.square().mean().item()),
            "E_bord_inf": np.float64(valeurs_bord.abs().max().item()),
        }
