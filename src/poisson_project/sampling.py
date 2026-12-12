"""Échantillonnage spatial pour les expériences PINN sur un domaine carré.

Ce module génère les points de collocation intérieurs et les points
régulièrement répartis sur le bord, sans entraîner de réseau.
"""

import torch

from poisson_project._validation import _valider_n


def generate_square_perimeter_points(
    points_per_side=101,
    x_min=0.0,
    x_max=1.0,
    *,
    dtype=torch.float64,
    device=None,
):
    """Construit des points régulièrement espacés sur le bord d'un carré.

    Parameters
    ----------
    points_per_side : int, optional
        Nombre de positions par côté, avant omission du point terminal ;
        doit être supérieur ou égal à 2.
    x_min, x_max : float, optional
        Bornes du carré ``[x_min, x_max]**2``, avec ``x_min < x_max``.
    dtype : torch.dtype, optional
        Type des coordonnées (par défaut ``torch.float64``).
    device : torch.device, str or None, optional
        Appareil sur lequel créer le tenseur (CPU par défaut).

    Returns
    -------
    torch.Tensor, shape (4*(points_per_side-1), 2)
        Points successifs sur les quatre côtés, parcourus dans le sens
        trigonométrique à partir du coin inférieur gauche. Les quatre
        coins figurent une fois chacun dans le résultat.

    Raises
    ------
    TypeError
        Si ``points_per_side`` n'est pas un entier (hors booléens).
    ValueError
        Si ``points_per_side < 2`` ou ``x_min >= x_max``.

    Notes
    -----
    Chaque côté est échantillonné sur un intervalle semi-ouvert.
    Les points sont générés sans inclure le point final de chaque côté,
    ce qui évite de répéter les coins.
    """
    if isinstance(points_per_side, bool) or not isinstance(points_per_side, int):
        raise TypeError("points_per_side doit être un entier >= 2.")
    if points_per_side < 2:
        raise ValueError("points_per_side doit être >= 2.")
    if not x_min < x_max:
        raise ValueError("Il faut x_min < x_max.")

    lin = torch.linspace(
        x_min, x_max, points_per_side, dtype=dtype, device=device
    )[:-1]
    bas = torch.full_like(lin, x_min)
    haut = torch.full_like(lin, x_max)
    reverse_lin = x_min + x_max - lin

    bottom = torch.stack((lin, bas), dim=1)
    right = torch.stack((haut, lin), dim=1)
    top = torch.stack((reverse_lin, haut), dim=1)
    left = torch.stack((bas, reverse_lin), dim=1)
    return torch.cat((bottom, right, top, left), dim=0)


def generate_interior_points(
    n,
    generator=None,
    dtype=torch.float64,
    *,
    device=None,
):
    """Tire uniformément des points de collocation dans le carré unité.

    Parameters
    ----------
    n : int
        Nombre de points à générer ; entier strictement positif.
    generator : torch.Generator or None, optional
        Générateur aléatoire PyTorch. Un générateur initialisé avec une
        graine fixe permet de reproduire le même échantillon.
    dtype : torch.dtype, optional
        Type numérique des coordonnées, ``torch.float64`` par défaut.
    device : torch.device, str or None, optional
        Appareil de création des points (CPU par défaut). Le générateur,
        s'il est fourni, doit être compatible avec cet appareil.

    Returns
    -------
    torch.Tensor, shape (n, 2)
        Coordonnées (x, y) de n points uniformes dans ``[0, 1)**2``.

    Raises
    ------
    ValueError
        Si ``n`` n'est pas un entier strictement positif.

    Notes
    -----
    Pour les tirages pseudo-aléatoires en virgule flottante, les
    coordonnées valent 0 <= x, y < 1 ; la probabilité de tomber sur
    le bord est nulle dans le modèle continu, mais 0 reste possible
    dans les valeurs discrètes produites par ``torch.rand``.
    Les points sont tirés une fois, puis conservés au cours d'un
    entraînement si le même tenseur est réutilisé.
    """
    _valider_n(n)
    return torch.rand(n, 2, generator=generator, dtype=dtype, device=device)
