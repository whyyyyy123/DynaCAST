import torch

from dynacast.config import EnvironmentConfig
from dynacast.environment import DeliverySCM, Intervention


def test_executable_interventions_preserve_declared_coordinates():
    environment = DeliverySCM(EnvironmentConfig())
    generator = torch.Generator().manual_seed(3)
    state = environment.sample_states(8, generator)
    changed_goal = environment.intervene(state, Intervention.GOAL)
    assert torch.equal(changed_goal.world, state.world)
    assert torch.equal(changed_goal.route, state.route)
    changed_world = environment.intervene(state, Intervention.WORLD)
    assert torch.equal(changed_world.goal, state.goal)
    assert torch.equal(changed_world.route, state.route)
    changed_route = environment.intervene(state, Intervention.ROUTE)
    assert torch.equal(changed_route.goal, state.goal)
    assert torch.equal(changed_route.world, state.world)


def test_factual_transition_produces_a_new_history():
    environment = DeliverySCM(EnvironmentConfig())
    generator = torch.Generator().manual_seed(5)
    batch = environment.factual_batch(4, generator)
    assert batch["next_history"].shape == batch["history"].shape
    assert not torch.equal(batch["next_history"], batch["history"])


def test_hidden_gate_and_valid_routes():
    from dynacast.environment import Action, PhysicalState

    env = DeliverySCM(EnvironmentConfig())
    state = PhysicalState(torch.tensor([1, 1]), torch.tensor([0, 1]), torch.tensor([0, 0]))
    tokens = env.render_history(state, torch.Generator())
    assert torch.equal(tokens[0, :4], tokens[1, :4])
    _, effects = env.step(state, torch.full((2,), Action.MOVE))
    assert effects[:, 1].tolist() == [1, 0]
    for reset in [state, env.intervene(state, Intervention.ROUTE)]:
        for _ in range(4):
            reset, effects = env.step(reset, env.optimal_action(reset))
        assert effects[:, 0].all()
        assert torch.equal(reset.world // 4, state.goal)
