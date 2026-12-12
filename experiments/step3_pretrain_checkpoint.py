"""Préentraîne le PINN à Dirichlet exact et sauvegarde l'état d'Adam."""

from pathlib import Path

import pandas as pd
import torch

from poisson_project.checkpoints import sauvegarder_checkpoint
from poisson_project.pinn import PINN_Dirichlet
from poisson_project.sampling import generate_interior_points
from poisson_project.training import entrainer_adam, loss_edp


def main():
    racine = Path(__file__).resolve().parents[1]
    dossier_resultats = racine / "results" / "generated"
    dossier_checkpoint = racine / "results" / "checkpoints"
    dossier_resultats.mkdir(parents=True, exist_ok=True)
    dossier_checkpoint.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    model = PINN_Dirichlet().double()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    generateur = torch.Generator().manual_seed(42)
    X_int = generate_interior_points(1000, generator=generateur)

    perte_initiale = loss_edp(model, X_int).item()
    model, historique = entrainer_adam(
        model, X_int, optimizer, K=3000, log_every=50
    )
    perte_finale = loss_edp(model, X_int).item()

    chemin_checkpoint = dossier_checkpoint / "pinn_dirichlet_adam_3000.pt"
    sauvegarder_checkpoint(
        chemin_checkpoint,
        model,
        optimizer,
        iteration=3000,
        X_int=X_int,
        config={
            "architecture": "PINN_Dirichlet",
            "optimiseur": "Adam",
            "graine": 42,
            "n_points": 1000,
            "lr": 1e-3,
            "precision": "float64",
        },
    )
    pd.DataFrame(historique).to_csv(
        dossier_resultats / "pinn_pretraining_adam_history.csv", index=False
    )

    print(f"Perte EDP avant Adam : {perte_initiale:.8e}")
    print(f"Perte EDP après Adam : {perte_finale:.8e}")
    print(f"Checkpoint enregistré : {chemin_checkpoint}")


if __name__ == "__main__":
    main()
