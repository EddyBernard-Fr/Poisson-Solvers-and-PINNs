import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import torch

from poisson_project.pinn import PINN_Dirichlet
from poisson_project.training import loss_edp
from poisson_project.training import entrainer_adam
from poisson_project.sampling import generate_interior_points




def main():

    RACINE = Path(__file__).resolve().parents[1]

    DOSSIER_RESULTATS = RACINE / "results" / "generated"
    DOSSIER_FIGURES = RACINE / "figures" / "generated"

    DOSSIER_RESULTATS.mkdir(parents=True, exist_ok=True)
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)


    torch.manual_seed(42)
    model = PINN_Dirichlet().double()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(42)
    X_int = generate_interior_points(1000, generator=generator)    

    perte_initiale = loss_edp(model, X_int).item()
    
    model, historique = entrainer_adam(
        model, X_int, optimizer, K=300, log_every=50
    )

    perte_finale = loss_edp(model, X_int).item()

    print(f"Perte initiale : {perte_initiale:.8e}")
    print(f"Perte finale   : {perte_finale:.8e}")
    print(f"Rapport initial/final : {perte_initiale/perte_finale:.2f}")

    df = pd.DataFrame(historique)

    print(df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6e}"
    ))

    df.to_csv(
        DOSSIER_RESULTATS / "historique_training_adam.csv",
        index=False, encoding="utf-8"
    )


    fig, ax = plt.subplots(figsize=(9, 6))

    ax.semilogy(
        historique["iteration"],
        historique["loss_edp"],
        "o-",
        color="blue",
        linewidth=2,
        markersize=5,
        label="Perte EDP — Adam"
    )

    ax.set_title("Entraînement du PINN avec Dirichlet exact")
    ax.set_xlabel("Itérations d'Adam")
    ax.set_ylabel(r"$\mathcal{L}_{\mathrm{EDP}}$")

    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        DOSSIER_FIGURES / "pinn_dirichlet_loss_edp.png",
        dpi=300,
        bbox_inches="tight"
    )
    
    plt.show()
    plt.close(fig)



if __name__ == "__main__":
    main()