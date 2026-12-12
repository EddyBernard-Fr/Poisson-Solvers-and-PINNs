"""Reconstruction continue des solutions DF et EF sur un maillage carré structuré.

La grille de sommets comprend n+2 points par direction, avec le pas
h = 1/(n+1). Les valeurs nodales sont rangées selon k = j*(n+2)+i :
l'abscisse i varie le plus rapidement. Les points sont de forme (N, 2).
"""

import numpy as np


def _donnees_cellules(U_noeuds, X, n):
    """Prépare les indices des cellules et les coordonnées locales.

    Parameters
    ----------
    U_noeuds : array_like, shape ((n+2)**2,) or (n+2, n+2)
        Valeurs de la solution aux sommets, bord compris, dans l'ordre
        ``k = j*(n+2)+i``. Le tableau 2D a l'ordonnée en premier axe.
    X : array_like, shape (N, 2)
        Points du carré fermé [0, 1]**2.
    n : int
        Nombre de sommets strictement intérieurs dans chaque direction.

    Returns
    -------
    V : numpy.ndarray, shape (n+2, n+2)
        Valeurs nodales avec ``V[j, i] = u(i*h, j*h)``.
    i, j : numpy.ndarray, shape (N,)
        Indices de la cellule à laquelle appartient le point.
    s, t : numpy.ndarray, shape (N,)
        Coordonnées locales dans cette cellule, comprises entre 0 et 1.
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        raise TypeError("n doit être un entier strictement positif.")
    if n < 1:
        raise ValueError("n doit être strictement positif.")

    V = np.asarray(U_noeuds, dtype=np.float64)
    if V.size != (n + 2)**2:
        raise ValueError("U_noeuds doit contenir (n+2)**2 valeurs, bord compris.")
    V = V.reshape(n + 2, n + 2)

    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("X doit être de forme (N, 2).")
    if not np.all(np.isfinite(X)) or np.any(X < 0) or np.any(X > 1):
        raise ValueError("Les points doivent appartenir au carré [0, 1]**2.")

    h = 1.0 / (n + 1)
    x, y = X[:, 0], X[:, 1]
    # À x=1 ou y=1, sélectionner la dernière cellule et s=1 ou t=1.
    i = np.clip(np.floor(x / h).astype(int), 0, n)
    j = np.clip(np.floor(y / h).astype(int), 0, n)
    s = np.clip((x - i * h) / h, 0.0, 1.0)
    t = np.clip((y - j * h) / h, 0.0, 1.0)
    return V, i, j, s, t


def interpoler_df_bilineaire(U_noeuds, X, n):
    """Évalue la reconstruction bilinéaire Q1 d'une solution DF 2D.

    Parameters
    ----------
    U_noeuds : array_like, shape ((n+2)**2,) or (n+2, n+2)
        Valeurs aux sommets de la grille, bord compris. Pour le solveur
        ``resoudre_poisson_df_2d`` qui retourne n*n inconnues intérieures,
        former d'abord ``np.pad(U_int.reshape(n, n), 1)``.
    X : array_like, shape (N, 2)
        Points d'évaluation du carré unité, y compris le bord.
    n : int
        Nombre de sommets intérieurs dans chaque direction.

    Returns
    -------
    numpy.ndarray, shape (N,)
        Valeurs interpolées en chaque point de ``X``.

    Notes
    -----
    Sur une cellule, avec les coordonnées locales (s, t), la formule est

        (1-s)(1-t)*u00 + s(1-t)*u10 + st*u11 + (1-s)t*u01.

    Il s'agit d'une reconstruction choisie pour comparer les méthodes
    sur une grille commune ; le schéma DF lui-même n'impose pas de
    reconstruction entre ses nœuds.
    """
    V, i, j, s, t = _donnees_cellules(U_noeuds, X, n)
    u00, u10 = V[j, i], V[j, i + 1]
    u01, u11 = V[j + 1, i], V[j + 1, i + 1]
    return ((1 - s) * (1 - t) * u00
            + s * (1 - t) * u10
            + s * t * u11
            + (1 - s) * t * u01)


def interpoler_ef_p1(U_noeuds, X, n):
    """Évalue la fonction EF P1 sur la triangulation structurée du projet.

    Parameters
    ----------
    U_noeuds : array_like, shape ((n+2)**2,) or (n+2, n+2)
        Valeurs nodales de ``resoudre_poisson_ef_2d``, bord compris.
    X : array_like, shape (N, 2)
        Points d'évaluation du carré unité, y compris le bord.
    n : int
        Nombre de sommets strictement intérieurs par direction.

    Returns
    -------
    numpy.ndarray, shape (N,)
        Valeurs de la fonction EF P1 continue aux points demandés.

    Notes
    -----
    Chaque cellule est divisée selon la diagonale sud-ouest / nord-est,
    conformément à ``construire_maillage`` dans ``finite_elements.py``.
    En coordonnées locales (s, t), les triangles sont :

      - t <= s : (SO, SE, NE), de poids (1-s, s-t, t) ;
      - t > s  : (SO, NE, NO), de poids (1-t, s, t-s).

    Cette routine suppose cette triangulation et n'est pas un
    interpolateur pour un maillage triangulaire quelconque.
    """
    V, i, j, s, t = _donnees_cellules(U_noeuds, X, n)
    u00, u10 = V[j, i], V[j, i + 1]
    u01, u11 = V[j + 1, i], V[j + 1, i + 1]
    bas = (1 - s) * u00 + (s - t) * u10 + t * u11
    haut = (1 - t) * u00 + s * u11 + (t - s) * u01
    return np.where(t <= s, bas, haut)
