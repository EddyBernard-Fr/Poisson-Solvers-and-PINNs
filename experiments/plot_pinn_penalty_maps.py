"""Régénère les cartes PINN à partir du fichier NPZ, sans entraînement.

Exécuter le script d'expérience ``step3_penalty_comparison.py`` au moins
une fois pour produire ``results/generated/pinn_penalty_error_maps.npz``.
"""

from pathlib import Path

import numpy as np

from step3_penalty_comparison import (
    tracer_carte_dirichlet_exact,
    tracer_cartes_penalisation,
)


def main():
    racine = Path(__file__).resolve().parents[1]
    chemin_donnees = racine / "results" / "generated" / "pinn_penalty_error_maps.npz"
    dossier_figures = racine / "figures" / "generated"
    dossier_figures.mkdir(parents=True, exist_ok=True)

    with np.load(chemin_donnees) as archive:
        cartes = {
            1: archive["lambda_1"],
            10: archive["lambda_10"],
            100: archive["lambda_100"],
            1000: archive["lambda_1000"],
        }
        carte_dirichlet_exact = archive["dirichlet_exact"]

    tracer_cartes_penalisation(
        cartes,
        dossier_figures / "pinn_penalty_error_maps.png",
    )
    tracer_carte_dirichlet_exact(
        carte_dirichlet_exact,
        dossier_figures / "pinn_exact_dirichlet_error_map.png",
    )
    print("Figures régénérées sans entraînement.")


if __name__ == "__main__":
    main()
