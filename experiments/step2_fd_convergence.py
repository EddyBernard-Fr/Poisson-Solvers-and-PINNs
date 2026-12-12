
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

from poisson_project.finite_differences import  resoudre_poisson_df_2d, points_interieurs_df_2d
from poisson_project.problems import f_poisson_2d, u_exacte_2d




def main():

    RACINE = Path(__file__).resolve().parents[1]

    DOSSIER_RESULTATS = RACINE / "results" / "generated"
    DOSSIER_FIGURES = RACINE / "figures" / "generated"

    DOSSIER_RESULTATS.mkdir(parents=True, exist_ok=True)
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)

    # Construction des expériences

    Liste_n = [10, 20, 40, 80]
    E = np.zeros((len(Liste_n), 2))

    # Calcul des erreurs

    for i, n in enumerate(Liste_n):

        h=1./(n+1)

        U = resoudre_poisson_df_2d(n, f_poisson_2d)
        XY = points_interieurs_df_2d(n)
        U_exacte = u_exacte_2d(XY[:,0], XY[:,1])
            
        E[i] = h, np.max(abs(U - U_exacte))

    # Affichage des résultats

    P = (np.log(E[:-1, 1] / E[1:, 1])/ np.log(E[:-1, 0] / E[1:, 0]))

    df = pd.DataFrame({
        "n": Liste_n,
        "h": E[:, 0],
        "Erreur maximale": E[:, 1],
        "Ordre expérimental": np.r_[np.nan, P]
    })

    print(df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6e}"
    ))

    df.to_csv(
        DOSSIER_RESULTATS / "convergence_fd_2d.csv",
        index=False
    )

    
    # Construction des graphiques

    h = E[:, 0]
    erreurs = E[:, 1]

    # Courbe théorique de référence C*h²,
    # normalisée sur le maillage le plus fin.
    C_ref = erreurs[-1] / h[-1]**2
    erreurs_reference = C_ref * h**2

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.loglog(
        h,
        erreurs,
        "o-",
        color="blue",
        linewidth=2,
        markersize=7,
        label="Erreur nodale maximale (différences finies)"
    )

    ax.loglog(
        h,
        erreurs_reference,
        "--",
        color="red",
        linewidth=2,
        label=r"Référence : $O(h^2)$"
    )

    ax.set_title(
        "Convergence du schéma à cinq points en dimension 2"
    )

    ax.set_xlabel("Pas de discrétisation h")
    ax.set_ylabel("Erreur nodale maximale")

    ax.grid(True, which="both", linestyle="--", alpha=0.5)

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        DOSSIER_FIGURES / "convergence_fd_2d.png",
        dpi=300,
        bbox_inches="tight"
    )
    
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()






