import copy
import torch


from poisson_project.training import entrainer_adam
from poisson_project.sampling import generate_interior_points
from poisson_project.checkpoints import sauvegarder_checkpoint, charger_checkpoint
from poisson_project.pinn import PINN_Dirichlet


def test_checkpoint(tmp_path):
    chemin = tmp_path / "checkpoint_adam.pt"
    torch.manual_seed(42)
    model1 = PINN_Dirichlet().double()
    model2 = PINN_Dirichlet().double()
    model2.load_state_dict(copy.deepcopy(model1.state_dict()))
    optimizer1 = torch.optim.Adam(model1.parameters(), lr=1e-3)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3)

    generator = torch.Generator().manual_seed(42)
    X_int = generate_interior_points(1000, generator=generator)    

    model1, hist1 = entrainer_adam(
        model1, X_int, optimizer1, K=20, log_every=5
    )
    model2, hist2a = entrainer_adam(
        model2, X_int, optimizer2, K=12, log_every=5
    )


    sauvegarder_checkpoint(chemin, model2, optimizer2, 12, X_int, config=None)

    model3 = PINN_Dirichlet().double()
    optimizer3 = torch.optim.Adam(model3.parameters(), lr=1e-3)

    model3, optimizer3, infos = charger_checkpoint(
        chemin, model3, optimizer3
    )

    assert infos["iteration"] == 12

    torch.testing.assert_close(
        infos["X_int"],
        X_int,
        rtol=0,
        atol=0
    )

    model3, hist3 = entrainer_adam(
        model3,
        infos["X_int"],
        optimizer3,
        K=8,
        log_every=5,
        iteration_initiale=infos["iteration"]
    )

    for p1, p3 in zip(model1.parameters(), model3.parameters()):

        torch.testing.assert_close(
            p1, p3, rtol=0, atol=0
        )

        etat1 = optimizer1.state[p1]
        etat3 = optimizer3.state[p3]

        for cle in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                etat1[cle],
                etat3[cle],
                rtol=0,
                atol=0
            )
