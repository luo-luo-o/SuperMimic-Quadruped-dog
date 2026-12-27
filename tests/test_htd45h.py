"""检查训练侧原生 DelayBuffer + Servo 与 ROS 侧单一总延迟响应的一致性。"""
import numpy as np
import torch
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.utils.buffers import DelayBuffer

from supermimic.robots.dog import dog_spec
from supermimic.robots.htd45h import delay_substeps_from_env, response_from_env


def test_default_delay_and_range_configuration(monkeypatch):
    monkeypatch.delenv("DOG_PROFILE", raising=False)
    monkeypatch.delenv("DOG_DELAY_MS", raising=False)
    baseline = dog_spec()
    assert baseline.dr.action_delay_substeps == (0, 0)
    assert not baseline.has_action_delay
    assert type(baseline.entity_cfg_fn(True).articulation.actuators[0]) is BuiltinPositionActuatorCfg

    # 默认训练总延迟为 0.1 s（20 个 5 ms 物理子步）。
    monkeypatch.setenv("DOG_PROFILE", "timing")
    timing = dog_spec()
    assert timing.dr.action_delay_substeps == (20, 20)
    assert timing.has_action_delay
    t_act = timing.entity_cfg_fn(True).articulation.actuators[0]
    assert type(t_act) is BuiltinPositionActuatorCfg
    assert (t_act.delay_min_lag, t_act.delay_max_lag, t_act.delay_hold_prob) == (20, 20, 1.0)
    assert timing.state_scales.xi_delay == (20.0, 1.0)

    # 支持区间配置，评估模式取区间中点。
    monkeypatch.setenv("DOG_PROFILE", "servo")
    monkeypatch.setenv("DOG_DELAY_MS", "50,100")
    servo = dog_spec()
    assert delay_substeps_from_env(0.005) == (10, 20)
    assert servo.dr.action_delay_substeps == (10, 20)
    assert servo.state_scales.xi_delay == (15.0, 5.0)
    s_train = servo.entity_cfg_fn(True).articulation.actuators[0]
    s_eval = servo.entity_cfg_fn(False).articulation.actuators[0]
    assert (s_train.delay_min_lag, s_train.delay_max_lag, s_train.delay_hold_prob) == (10, 20, 1.0)
    assert (s_eval.delay_min_lag, s_eval.delay_max_lag, s_eval.delay_hold_prob) == (15, 15, 1.0)


def test_delay_buffer_and_servo_match_ros_response(monkeypatch):
    monkeypatch.setenv("DOG_PROFILE", "servo")
    monkeypatch.setenv("DOG_DELAY_MS", "100")
    spec = dog_spec()
    assert spec.sim.control_dt == 0.02
    cfg = spec.entity_cfg_fn(True).articulation.actuators[0]
    act = cfg.build(None, list(range(12)), list(spec.joint_names))
    act._delay_buffer = DelayBuffer(
        min_lag=cfg.delay_min_lag, max_lag=cfg.delay_max_lag, batch_size=2, device="cpu", hold_prob=1.0
    )
    act.response = response_from_env(torch, spec.sim.timestep, include_delay=False)
    ref = response_from_env(np, spec.sim.timestep, include_delay=True)
    assert ref.lag == 20

    pos = np.ones((2, 12), dtype=np.float32)
    zeros = torch.zeros((2, 12), dtype=torch.float32)
    for i in range(45):
        # 前 4 步保持复位角附近，随后每步递增以检验延迟队列和阶跃响应。
        delta = 0.0 if i < 4 else (10 + i) * ref.unit
        target = pos + np.array([[delta], [1.5 * delta]], dtype=np.float32)
        expected = ref.step(target, pos)
        cmd = ActuatorCmd(
            position_target=torch.from_numpy(target),
            velocity_target=zeros,
            effort_target=zeros,
            pos=torch.from_numpy(pos),
            vel=zeros,
        )
        delayed_cmd = act.apply_delay(cmd)
        actual = act.compute(delayed_cmd)
        np.testing.assert_allclose(actual.numpy(), expected, atol=1e-6)

    # 验证单环境复位后不泄漏上一回合队列与工作点。
    reset_ids = torch.tensor([0])
    act.reset(reset_ids)
    ref.reset(np.array([0]))
    fresh_target = pos + 5 * ref.unit
    expected_after = ref.step(fresh_target, pos)
    cmd_after = ActuatorCmd(
        position_target=torch.from_numpy(fresh_target),
        velocity_target=zeros,
        effort_target=zeros,
        pos=torch.from_numpy(pos),
        vel=zeros,
    )
    actual_after = act.compute(act.apply_delay(cmd_after))
    np.testing.assert_allclose(actual_after.numpy(), expected_after, atol=1e-6)
