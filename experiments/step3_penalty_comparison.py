"""Compare les PINNs pénalisés (quatre lambda) et Dirichlet exact.

Produit un tableau CSV, les cartes d'erreur sur la grille de validation,
une figure à quatre panneaux et une figure pour Dirichlet exact.
"""

import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from poisson_project.evaluation_pinn import erreurs_pinn, grille_validation_pinn
from poisson_project.pinn import PINN, PINN_Dirichlet
from poisson_project.problems_torch import u_exacte_torch
from poisson_project.sampling import (
    generate_interior_points,
    generate_square_perimeter_points,
)
from poisson_project.training import entrainer_adam


def tracer_cartes_penalisation(cartes_erreurs, chemin):
    """Trace les quatre cartes avec une échelle colorimétrique commune."""
    valeurs_lambda = [1, 10, 100, 1000]
    vmax = max(float(cartes_erreurs[lam].max()) for lam in valeurs_lambda)
    if vmax == 0:
        vmax = 1.0

    fig, axes = plt.subplots(
        2, 2, figsize=(10, 8), sharex=True, sharey=True,
        constrained_layout=True,
    )

    for ax, lam in zip(axes.flat, valeurs_lambda):
        erreur = cartes_erreurs[lam]
        im = ax.imshow(
            erreur,
            origin="lower",
            extent=(0, 1, 0, 1),
            cmap="viridis",
            vmin=0,
            vmax=vmax,
            interpolation="nearest",
            aspect="equal",
        )
        ax.set_title(rf"$\lambda={lam}$ — $E_\infty={erreur.max():.2e}$")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.colorbar(
        im, ax=axes.ravel().tolist(), shrink=0.82,
        label=r"Erreur absolue $|u_\theta-u|$",
    )
    fig.suptitle("PINN : influence de la pénalisation de Dirichlet")
    fig.savefig(chemin, dpi=300, bbox_inches="tight")
    plt.close(fig)


def tracer_carte_dirichlet_exact(erreur, chemin):
    """Trace la carte d'erreur du PINN à Dirichlet exact."""
    fig, ax = plt.subplots(figsize=(6.3, 5.2), constrained_layout=True)
    vmax = max(float(erreur.max()), 1e-16)
    im = ax.imshow(
        erreur,
        origin="lower",
        extent=(0, 1, 0, 1),
        cmap="viridis",
        vmin=0,
        vmax=vmax,
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_title(rf"Dirichlet exact — $E_\infty={erreur.max():.2e}$")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, label=r"Erreur absolue $|u_\theta-u|$")
    fig.savefig(chemin, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    racine = Path(__file__).resolve().parents[1]
    dossier_resultats = racine / "results" / "generated"
    dossier_figures = racine / "figures" / "generated"
    dossier_resultats.mkdir(parents=True, exist_ok=True)
    dossier_figures.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    modele_reference = PINN().double()
    parametres_initiaux = copy.deepcopy(modele_reference.state_dict())

    valeurs_lambda = [1, 10, 100, 1000]
    generateur = torch.Generator().manual_seed(42)
    X_int = generate_interior_points(1000, generator=generateur)
    n_val = 51
    X_val = grille_validation_pinn(n_val)
    X_bord = generate_square_perimeter_points(101)

    # Une seule évaluation de la solution exacte pour toute l'expérience.
    # indexing='ij' : .T place y en lignes et x en colonnes pour imshow.
    with torch.no_grad():
        U_exact = u_exacte_torch(X_val).reshape(n_val, n_val).T.cpu().numpy()

    resultats = {"lambda_bord": [], "E_inf": [], "E_EQM": [], "E_bord_inf": []}
    cartes_erreurs = {}

    for lambda_bord in valeurs_lambda:
        model = PINN().double()
        model.load_state_dict(parametres_initiaux)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        model, _ = entrainer_adam(
            model, X_int, optimizer,
            K=3000, X_bord=X_bord,
            lambda_bord=lambda_bord, log_every=50,
        )

        erreurs = erreurs_pinn(model, X_val, X_bord)
        resultats["lambda_bord"].append(lambda_bord)
        for cle in ("E_inf", "E_EQM", "E_bord_inf"):
            resultats[cle].append(erreurs[cle])

        # Recalcul de la sortie du réseau pour la visualisation seulement.
        # Pas besoin de modifier les valeurs retournées par erreurs_pinn.
        with torch.no_grad():
            U_num = model(X_val).reshape(n_val, n_val).T.cpu().numpy()
        cartes_erreurs[lambda_bord] = np.abs(U_num - U_exact)

    # Expérience distincte : Dirichlet exact.
    model = PINN_Dirichlet().double()
    model.load_state_dict(parametres_initiaux)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model, _ = entrainer_adam(model, X_int, optimizer, K=3000, log_every=50)

    erreurs = erreurs_pinn(model, X_val, X_bord)
    resultats["lambda_bord"].append("")
    for cle in ("E_inf", "E_EQM", "E_bord_inf"):
        resultats[cle].append(erreurs[cle])

    with torch.no_grad():
        U_num_exact = model(X_val).reshape(n_val, n_val).T.cpu().numpy()
    carte_dirichlet_exact = np.abs(U_num_exact - U_exact)

    # Tableau et données réutilisables sans réentraîner les réseaux.
    df = pd.DataFrame(resultats)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.6e}"))
    df.to_csv(dossier_resultats / "pinn_penalty_comparison.csv", index=False)

    np.savez_compressed(
        dossier_resultats / "pinn_penalty_error_maps.npz",
        u_exact=U_exact,
        lambda_1=cartes_erreurs[1],
        lambda_10=cartes_erreurs[10],
        lambda_100=cartes_erreurs[100],
        lambda_1000=cartes_erreurs[1000],
        dirichlet_exact=carte_dirichlet_exact,
    )

    tracer_cartes_penalisation(
        cartes_erreurs,
        dossier_figures / "pinn_penalty_error_maps.png",
    )
    tracer_carte_dirichlet_exact(
        carte_dirichlet_exact,
        dossier_figures / "pinn_exact_dirichlet_error_map.png",
    )
    print("Figures et cartes sauvegardées dans figures/generated et results/generated.")


if __name__ == "__main__":
    main()
