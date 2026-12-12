"""Validation expérimentale : 300 étapes Adam suivies de 20 étapes L-BFGS."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from poisson_project.pinn import PINN_Dirichlet
from poisson_project.sampling import generate_interior_points
from poisson_project.training import entrainer_adam, entrainer_lbfgs, loss_edp


def main():
    racine = Path(__file__).resolve().parents[1]
    dossier_resultats = racine / "results" / "generated"
    dossier_figures = racine / "figures" / "generated"
    dossier_resultats.mkdir(parents=True, exist_ok=True)
    dossier_figures.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    model = PINN_Dirichlet().double()
    generator = torch.Generator().manual_seed(42)
    X_int = generate_interior_points(1000, generator=generator)

    optim_adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    perte_initiale = loss_edp(model, X_int).item()
    model, hist_adam = entrainer_adam(
        model, X_int, optim_adam, K=300, log_every=50
    )
    perte_apres_adam = loss_edp(model, X_int).item()

    optim_lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=5,
        history_size=20,
        line_search_fn="strong_wolfe",
    )
    model, hist_lbfgs = entrainer_lbfgs(
        model, X_int, optim_lbfgs, K=20
    )
    perte_finale = loss_edp(model, X_int).item()

    # Deux historiques distincts : l'entraînement Adam n'est pas écrasé.
    pd.DataFrame(hist_adam).to_csv(
        dossier_resultats / "historique_adam_pretraining.csv", index=False
    )
    df_lbfgs = pd.DataFrame(hist_lbfgs)
    df_lbfgs.to_csv(
        dossier_resultats / "historique_lbfgs.csv", index=False
    )

    print(f"Perte initiale          : {perte_initiale:.8e}")
    print(f"Perte après Adam        : {perte_apres_adam:.8e}")
    print(f"Perte après L-BFGS      : {perte_finale:.8e}")
    print(f"Appels à step L-BFGS    : {len(hist_lbfgs['iteration'])}")
    print(f"Appels à la closure     : {hist_lbfgs['evaluation'][-1]}")
    print(df_lbfgs.to_string(index=False, float_format=lambda x: f"{x:.6e}"))

    fig, ax = plt.subplots(figsize=(9, 6))
    # Origine de la courbe : modèle obtenu après les 300 étapes Adam.
    x = [0] + hist_lbfgs["evaluation"]
    y = [perte_apres_adam] + hist_lbfgs["loss_edp"]
    ax.semilogy(x, y, "o-", linewidth=1.8, markersize=4, label="Raffinement L-BFGS")
    ax.set_title("PINN Dirichlet : raffinement L-BFGS après Adam")
    ax.set_xlabel("Évaluations de la closure L-BFGS (cumulées)")
    ax.set_ylabel(r"Perte $\mathcal{L}_{\mathrm{EDP}}$")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(dossier_figures / "pinn_dirichlet_lbfgs_loss_edp.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
