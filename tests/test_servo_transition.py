"""验证硬前向、延迟梯度、首令回填和环形回放的边界。"""

import torch

from supermimic.data.replay_buffer import ReplayBuffer
from supermimic.robots.dog import HOME
from supermimic.robots.htd45h import Response
from supermimic.robots.servo_transition import ServoState, servo_step


def test_mixed_lags_match_physics_and_do_not_anticipate():
    torch.manual_seed(17)
    home = torch.tensor(list(HOME.values()))
    xi = torch.randn(9, 17) * 0.01
    xi[:, -1] = torch.arange(36, 45)
    q = home + 0.1 * torch.randn(9, 12)
    state = ServoState(
        q, torch.zeros_like(q), q, torch.zeros(9, 1, dtype=torch.bool), torch.zeros(9, 11, 12)
    )
    refs = [Response(torch, lag, True, 0.005) for lag in range(36, 45)]
    for _ in range(32):
        a = torch.randn_like(q)
        state, ctrl = servo_step(state, a, xi, home)
        target = a * 0.25 + home - xi[:, 1:13]
        for i, ref in enumerate(refs):
            expected = torch.stack([ref.step(target[i], q[i]) for _ in range(4)])
            torch.testing.assert_close(ctrl[i], expected, atol=1e-7, rtol=0)

    # 稳态下打一条脉冲。梯度和控制值都只能从到达的物理子步开始改变。
    state = ServoState(
        home.expand_as(q),
        torch.zeros_like(q),
        home.expand_as(q),
        torch.ones(9, 1, dtype=torch.bool),
        torch.zeros(9, 11, 12),
    )
    xi[:, 1:13] = 0
    pulse = torch.full_like(q, 0.3, requires_grad=True)
    outputs = []
    for i in range(12):
        state, ctrl = servo_step(state, pulse if i == 0 else torch.zeros_like(q), xi, home)
        outputs.append(ctrl)
    trace = torch.cat(outputs, 1)
    for i in range(9):
        lag = 36 + i
        assert (trace[i, :lag] == home).all()
        before = torch.autograd.grad(trace[i, :lag].sum(), pulse, retain_graph=True)[0]
        after = torch.autograd.grad(trace[i, lag].sum(), pulse, retain_graph=True)[0]
        assert before.abs().max() == 0
        assert torch.isfinite(after).all() and (after[i] > 0).all()


def test_wrapped_fifo_excludes_cuts_and_terminal():
    b = ReplayBuffer(1, 18, 37, 12, 17, "cpu", servo_lag=44)
    ids = torch.tensor([0])

    def add(i, *, cut=False, terminal=False):
        a = torch.full((1, 12), float(i))
        b.add(
            ids,
            torch.zeros(1, 37),
            -a,
            a,
            torch.zeros(1, 17),
            ids.float(),
            ids.float(),
            ids,
            ids,
            torch.tensor([terminal]),
            torch.tensor([i == 0]),
            cut=torch.tensor([cut]),
            servo=None
            if terminal
            else (torch.zeros(1, 3, 12), torch.tensor([i != 0]), torch.zeros(1, 4, 12)),
        )

    for i in range(21):
        add(i)
    assert b.window_mask(1).sum() == 6
    torch.testing.assert_close(
        b._servo_start(ids, ids + 2).history[0, :, 0], torch.arange(9, 20).float()
    )
    add(21, cut=True)
    for i in range(22, 33):
        add(i)
    assert not b.window_mask(1).any()
    add(33)
    add(34, terminal=True)
    assert b.window_mask(1).sum() == 1
    b.end_episode(ids)
    add(0)
    add(1)
    add(2)
    t = (b.ptr - 1) % b.T
    assert b._servo_start(ids, t).history[0, :, 0].tolist() == [0.0] * 10 + [1.0]
    assert not b.window_mask(2)[0, (t - 4) % b.T]


def test_compiled_transition_matches_eager():
    q = torch.zeros(2, 12)
    xi = torch.zeros(2, 17)
    xi[:, -1] = torch.tensor([37, 44])
    state = ServoState(q, q, q, torch.zeros(2, 1, dtype=torch.bool), torch.zeros(2, 11, 12))
    a = torch.full_like(q, 0.2, requires_grad=True)
    step = torch.compile(servo_step, backend="aot_eager", fullgraph=True)
    eager = servo_step(state, a, xi, q[0])
    compiled = step(state, a, xi, q[0])
    torch.testing.assert_close(compiled, eager)
    grad = torch.autograd.grad(compiled[1].sum(), a)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(eager[1].sum(), a)[0])
