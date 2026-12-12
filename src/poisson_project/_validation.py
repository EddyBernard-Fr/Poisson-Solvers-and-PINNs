import numpy as np

def _valider_n(n):
    """
    Vérifie que le nombre de points intérieurs est valide.

    Paramètres
    ----------
    n : int
        Nombre de points intérieurs par direction.

    Exceptions
    ----------
    ValueError
        Si n n'est pas un entier strictement positif.

    Notes
    -----
    Les entiers NumPy sont acceptés, mais les booléens sont
    explicitement exclus.

    Cette fonction ne renvoie aucune valeur lorsque n est valide.
    """
    if (
        isinstance(n, (bool, np.bool_))
        or not isinstance(n, (int, np.integer))
        or n < 1
    ):
        raise ValueError(
            "n doit être un entier strictement positif."
        )
