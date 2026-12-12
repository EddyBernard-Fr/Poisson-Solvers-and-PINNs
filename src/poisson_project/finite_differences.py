
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from poisson_project.problems import f_poisson_2d
from poisson_project._validation import _valider_n


def points_interieurs_df_2d(n):
    """
    Construit les points intérieurs d'une grille uniforme sur (0, 1)^2.

    Paramètres
    ----------
    n : int
        Nombre de points intérieurs dans chaque direction, n >= 1.

    Retour
    ------
    XY : ndarray de forme (n*n, 2)
        Coordonnées des points intérieurs.
        Chaque ligne contient un couple (x, y).

    Notes
    -----
    Le pas de discrétisation est h = 1/(n+1).

    Les coordonnées des points sont données par

        x_i = (i+1)*h,  y_j = (j+1)*h,

    pour 0 <= i,j < n.

    La numérotation des points suit la convention

        k = j*n + i.

    L'indice associé à x varie donc en premier.

    Cette convention est obtenue avec meshgrid(indexing="ij")
    et un aplatissement en ordre Fortran (order="F").
    """
    _valider_n(n)

    h = 1.0 / (n + 1)

    x = h * np.arange(1, n + 1)
    y = h * np.arange(1, n + 1)

    X, Y = np.meshgrid(x, y, indexing="ij")

    return np.column_stack((
        X.ravel(order="F"),
        Y.ravel(order="F")
    ))


def construire_matrice_df_2d(n):
    """
    Construit la matrice du Laplacien discret en dimension 2.

    Paramètres
    ----------
    n : int
        Nombre de points intérieurs par direction, n >= 1.

    Retour
    ------
    A : scipy.sparse.csr_matrix
        Matrice creuse de forme (n*n, n*n), symétrique
        définie positive, au format CSR.

    Notes
    -----
    La matrice représente l'opérateur -Delta sur (0, 1)^2,
    discrétisé par le schéma centré à cinq points avec des
    conditions de Dirichlet homogènes.

    Le pas est h = 1/(n+1).

    La matrice s'écrit

        A = (I_n ⊗ T_n + T_n ⊗ I_n) / h**2,

    où T_n est la matrice tridiagonale de coefficients
    (-1, 2, -1), et I_n est la matrice identité.

    Les inconnues sont ordonnées selon k = j*n + i.

    Pour deux points intérieurs voisins, le coefficient de
    couplage vaut -1/h**2. Les coefficients diagonaux valent
    4/h**2.

    Les valeurs imposées sur le bord étant nulles, elles ne
    produisent aucun terme supplémentaire dans le second membre.
    """
    _valider_n(n)

    h = 1.0 / (n + 1)

    diagonales = [
        -np.ones(n - 1),
        2 * np.ones(n),
        -np.ones(n - 1)
    ]

    T = sp.diags(
        diagonales,
        offsets=[-1, 0, 1],
        format="csr"
    )

    I = sp.eye(n, format="csr")

    A = (
        sp.kron(I, T, format="csr")
        + sp.kron(T, I, format="csr")
    )

    return A / h**2


def construire_second_membre_df_2d(n, f=f_poisson_2d):
    """
    Construit le vecteur du second membre du problème discret.

    Paramètres
    ----------
    n : int
        Nombre de points intérieurs par direction, n >= 1.

    f : callable, optionnel
        Fonction du second membre f(x, y).

        Elle doit accepter deux tableaux NumPy de même forme
        et renvoyer les valeurs correspondantes dans un tableau
        de forme (n*n,).

        Par défaut, on utilise f_poisson_2d.

    Retour
    ------
    F : ndarray de forme (n*n,)
        Valeurs de f aux points intérieurs, dans l'ordre
        de numérotation k = j*n + i.

    Notes
    -----
    Le second membre est évalué directement aux points de la
    grille, sans quadrature numérique.

    Les conditions de Dirichlet sont supposées homogènes.
    """
    XY = points_interieurs_df_2d(n)

    return f(XY[:, 0], XY[:, 1])


def resoudre_poisson_df_2d(n, f=f_poisson_2d):
    """
    Résout le problème de Poisson 2D par différences finies.

    Paramètres
    ----------
    n : int
        Nombre de points intérieurs par direction, n >= 1.

    f : callable, optionnel
        Second membre de l'équation -Delta u = f.

        La fonction doit accepter deux tableaux NumPy de
        coordonnées et renvoyer un tableau de forme (n*n,).

        Par défaut, on utilise f_poisson_2d.

    Retour
    ------
    U : ndarray de forme (n*n,)
        Solution du système linéaire discret A U = F.

        U[k] approxime u(x_i, y_j), où k = j*n + i.

    Notes
    -----
    Le problème considéré est

        -Delta u = f  dans (0, 1)^2,
                u = 0  sur le bord.

    La discrétisation utilise le schéma centré à cinq points.

    Le système linéaire creux est résolu par
    scipy.sparse.linalg.spsolve.

    Le vecteur U contient uniquement les valeurs intérieures.
    Les valeurs sur le bord, nulles, ne sont pas incluses.

    Pour reconstruire la grille intérieure :

        U_grille = U.reshape(n, n, order="F")
    """
    A = construire_matrice_df_2d(n)
    F = construire_second_membre_df_2d(n, f)

    return spsolve(A, F)
