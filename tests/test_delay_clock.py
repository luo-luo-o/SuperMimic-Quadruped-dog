"""两行共用物理时钟，另一行的复位刷新不得改变斜坡与脉冲。"""
from types import SimpleNamespace

import pytest
import torch
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.utils.buffers import DelayBuffer

from supermimic.robots.dog import dog_spec
from supermimic.robots.htd45h import Response


@pytest.mark.parametrize("period,lag", [(1, 36), (3, 40), (7, 44)])
def test_refresh_is_not_a_substep(monkeypatch, period, lag):
    monkeypatch.setenv("DOG_PROFILE", "servo")
    monkeypatch.setenv("DOG_DELAY_MS", str(5 * lag))
    spec = dog_spec()
    cfg = spec.entity_cfg_fn(True).articulation.actuators[0]
    act = cfg.build(None, list(range(12)), list(spec.joint_names))
    act._delay_buffer = DelayBuffer(min_lag=lag, max_lag=lag, batch_size=2, device="cpu", hold_prob=1.0)
    act.response = Response(torch, 0, True, .005)
    ref = Response(torch, lag, True, .005)
    clock = SimpleNamespace(_sim_step_counter=0)
    act.bind_physics_clock(clock)
    pos = torch.full((2, 12), -1.5)
    zero = torch.zeros_like(pos)

    def write(target):
        cmd = ActuatorCmd(target, zero, zero, pos, zero)
        delayed = act.apply_delay(cmd)
        return delayed.position_target, act.compute(delayed)

    ids = torch.arange(2)
    act.reset(ids)
    act.bind_episode_delay(ids)
    assert torch.equal(write(zero)[1], pos)
    assert act.response.valid is None
    for i in range(400):
        clock._sim_step_counter += 1
        target = pos + .1 + .001 * (i // 4)
        target[:, 0] = float(i == 4)
        delayed, ctrl = write(target)
        assert delayed[0, 0] == float(i == lag + 4)
        torch.testing.assert_close(ctrl[:1], ref.step(target[:1], pos[:1]))
        torch.testing.assert_close(act.response.accepted[:1], ref.accepted)
        if (i + 1) % (4 * period) == 0:
            act.reset(ids[1:])
            act.bind_episode_delay(ids[1:])
            refreshed = write(zero)[1]
            assert torch.equal(refreshed[0], ctrl[0])
            assert torch.equal(refreshed[1], pos[1])
            assert act._delay_buffer.current_lags.tolist() == [lag, lag]
    assert act.last_step == 400
