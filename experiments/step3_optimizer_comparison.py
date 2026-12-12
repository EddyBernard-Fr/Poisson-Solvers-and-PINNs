"""Compare Adam et L-BFGS depuis le même checkpoint PINN Dirichlet."""

import copy
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from poisson_project.checkpoints import charger_checkpoint
from poisson_project.evaluation_pinn import erreurs_pinn, grille_validation_pinn
from poisson_project.pinn import PINN_Dirichlet
from poisson_project.problems_torch import u_exacte_torch
from poisson_project.sampling import generate_square_perimeter_points
from poisson_project.training import entrainer_adam, entrainer_lbfgs, loss_edp


def main():
    racine = Path(__file__).resolve().parents[1]
    dossier_resultats = racine / "results" / "generated"
    dossier_figures = racine / "figures" / "generated"
    dossier_resultats.mkdir(parents=True, exist_ok=True)
    dossier_figures.mkdir(parents=True, exist_ok=True)

    chemin_checkpoint = racine / "results" / "checkpoints" / "pinn_dirichlet_adam_3000.pt"
    if not chemin_checkpoint.is_file():
        raise FileNotFoundError(
            "Checkpoint absent : exécuter d'abord step3_pretrain_checkpoint.py."
        )

    # Branche Adam : restaurer les poids ET les moments de l'optimiseur.
    model_adam = PINN_Dirichlet().double()
    optimizer_adam = torch.optim.Adam(model_adam.parameters(), lr=1e-3)
    model_adam, optimizer_adam, infos = charger_checkpoint(
        chemin_checkpoint, model_adam, optimizer_adam
    )
    X_int = infos["X_int"]
    iteration_initiale = infos["iteration"]

    # Branche L-BFGS : mêmes poids, mais nouvel optimiseur.
    model_lbfgs = copy.deepcopy(model_adam)
    optimizer_lbfgs = torch.optim.LBFGS(
        model_lbfgs.parameters(),
        lr=1.0,
        max_iter=5,
        history_size=20,
        line_search_fn="strong_wolfe",
    )

    perte_commune = loss_edp(model_adam, X_int).item()
    X_val = grille_validation_pinn(51)
    X_bord = generate_square_perimeter_points(101)

    # Reprise d'Adam pendant 300 itérations.
    t0 = perf_counter()
    model_adam, hist_adam = entrainer_adam(
        model_adam,
        X_int,
        optimizer_adam,
        K=300,
        log_every=1,
        iteration_initiale=iteration_initiale,
    )
    temps_adam = perf_counter() - t0
    perte_adam = loss_edp(model_adam, X_int).item()

    # Raffinement L-BFGS pendant 20 appels à step.
    t0 = perf_counter()
    model_lbfgs, hist_lbfgs = entrainer_lbfgs(
        model_lbfgs, X_int, optimizer_lbfgs, K=20
    )
    temps_lbfgs = perf_counter() - t0
    perte_lbfgs = loss_edp(model_lbfgs, X_int).item()

    erreurs_adam = erreurs_pinn(model_adam, X_val, X_bord)
    erreurs_lbfgs = erreurs_pinn(model_lbfgs, X_val, X_bord)

    comparaison = pd.DataFrame([
        {
            "optimiseur": "Adam",
            "appels_step": 300,
            "evaluations_gradient": 300,
            "perte_edp_initiale": perte_commune,
            "perte_edp_finale": perte_adam,
            "duree_s": temps_adam,
            **erreurs_adam,
        },
        {
            "optimiseur": "L-BFGS",
            "appels_step": 20,
            "evaluations_gradient": hist_lbfgs["evaluation"][-1],
            "perte_edp_initiale": perte_commune,
            "perte_edp_finale": perte_lbfgs,
            "duree_s": temps_lbfgs,
            **erreurs_lbfgs,
        },
    ])
    print(comparaison.to_string(index=False, float_format=lambda x: f"{x:.6e}"))
    comparaison.to_csv(
        dossier_resultats / "pinn_optimizer_comparison.csv", index=False
    )

    # Adam journalise les pertes AVANT step : elles correspondent à 0,...,299
    # évaluations de gradients depuis le checkpoint. On ajoute la perte finale.
    evaluations_adam = np.arange(301)
    pertes_adam = hist_adam["loss_edp"] + [perte_adam]

    # L-BFGS journalise les pertes APRÈS step, en comptant les closures.
    evaluations_lbfgs = [0] + hist_lbfgs["evaluation"]
    pertes_lbfgs = [perte_commune] + hist_lbfgs["loss_edp"]

    pd.DataFrame({
        "evaluation_gradient": evaluations_adam,
        "loss_edp": pertes_adam,
    }).to_csv(dossier_resultats / "pinn_optimizer_adam_history.csv", index=False)
    pd.DataFrame({
        "evaluation_gradient": evaluations_lbfgs,
        "loss_edp": pertes_lbfgs,
    }).to_csv(dossier_resultats / "pinn_optimizer_lbfgs_history.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.semilogy(evaluations_adam, pertes_adam, label="Adam (moments restaurés)")
    ax.semilogy(evaluations_lbfgs, pertes_lbfgs, "o-", label="L-BFGS")
    ax.set_xlabel("Évaluations de gradients depuis le checkpoint")
    ax.set_ylabel(r"Perte $\mathcal{L}_{\mathrm{EDP}}$")
    ax.set_title("Continuation Adam et raffinement L-BFGS")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        dossier_figures / "pinn_optimizer_loss_vs_evaluations.png", dpi=300
    )
    plt.close(fig)

    # Les deux cartes utilisent la même échelle de couleur.
    with torch.no_grad():
        u_exact = u_exacte_torch(X_val).reshape(51, 51).T.cpu().numpy()
        u_adam = model_adam(X_val).reshape(51, 51).T.cpu().numpy()
        u_lbfgs = model_lbfgs(X_val).reshape(51, 51).T.cpu().numpy()

    carte_adam = np.abs(u_adam - u_exact)
    carte_lbfgs = np.abs(u_lbfgs - u_exact)
    vmax = max(carte_adam.max(), carte_lbfgs.max())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    for ax, titre, carte in zip(
        axes,
        ("Adam", "L-BFGS"),
        (carte_adam, carte_lbfgs),
    ):
        image = ax.imshow(
            carte, origin="lower", extent=[0, 1, 0, 1],
            cmap="viridis", vmin=0, vmax=vmax,
        )
        ax.set_title(titre)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.colorbar(image, ax=axes, label="Erreur absolue")
    fig.savefig(
        dossier_figures / "pinn_optimizer_error_maps.png",
        dpi=300, bbox_inches="tight",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
