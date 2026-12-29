"""在同一段短回放上比较 B0 和 B1。只评估执行链和开环误差，不导出策略。"""

import json
import os
from dataclasses import replace
from pathlib import Path

import torch

from supermimic.kinematics.rotations import heading_yaw, quat_apply, wrap_to_pi
from supermimic.robots.dog import LEGS
from supermimic.robots.servo_transition import servo_step
from supermimic.training.loop import TrainConfig, Trainer
from supermimic.world_model.wm_trainer import WorldModelTrainer
from supermimic.world_model.world_model import WorldModel


@torch.no_grad()
def metrics(trainer, batch, model):
    # 足球底端到平面 <= 1 mm 作为几何接触代理，不代表测得的接触力。
    wm = trainer.wm
    fk = wm.heads.fk
    feet = fk.body_indices([leg + "_calf" for leg in LEGS])
    geoms = [model.geom(leg + "_foot_collision") for leg in LEGS]
    offsets = torch.tensor([g.pos.tolist() for g in geoms], device=fk.device)
    radius = torch.tensor([float(g.size[0]) for g in geoms], device=fk.device)

    def contact(s):
        body = fk(s[:, : fk.nq])
        pos = body["pos"][:, feet]
        center = pos + quat_apply(body["quat"][:, feet], offsets.expand_as(pos))
        return center[..., 2] <= radius + 0.001

    s = batch.states[0]
    result = {}
    for i, action in enumerate(trainer.inputs(batch, rebuild=True), 1):
        s = wm.step(s, action, batch.xi)
        if i in (1, 4, 8, 12, 16, 24, 32):
            ref = batch.states[i]
            yaw = wrap_to_pi(heading_yaw(s[:, 3:7]) - heading_yaw(ref[:, 3:7]))
            velocity = s[:, fk.nq : fk.nq + 3] - ref[:, fk.nq : fk.nq + 3]
            result[i] = {
                "nse": float(wm.spec.normalized_sq_error(s, ref).mean()),
                "yaw_rad": float(yaw.abs().mean()),
                "velocity_m_s": float(velocity.norm(dim=1).mean()),
                "contact_disagreement": float((contact(s) != contact(ref)).float().mean()),
            }
    return result


def main():
    os.environ.update(DOG_PROFILE="servo", DOG_DELAY_MS="180,220", DOG_WM_INPUT="servo")
    cfg = TrainConfig(robot="dog", run_name="servo_probe", log_root=Path("out"))
    cfg.data.npz_dir = Path("data/npz/dog")
    cfg.data.manifest = cfg.data.npz_dir / "manifest.csv"
    cfg.data.group = "train"
    cfg.data.clips = ["ai4a_D1_001_KAN01_001_s0", "ai4a_D1_004_KAN01_001_s0"]
    cfg.env.num_envs = 32
    cfg.env.replay_capacity = 224
    cfg.env.sampling_mode = "start"
    cfg.env.reset_noise = False
    cfg.env.immune_probability = 1.0
    cfg.wm_trainer.compile = cfg.policy_trainer.compile = None
    cfg.policy_trainer.horizon = 32
    cfg.policy_trainer.batch_size = 32
    tr = Trainer(cfg)
    env, buf = tr.env, tr.buffer
    try:
        obs, _ = env.reset()
        assert obs["policy"].shape == (32, 420) and obs["goal"].shape == (32, 340)
        act = tr.recorder.servo
        assert act.response.valid is None
        lag = act._delay_buffer.current_lags.clone()
        reset_lags = []
        for _ in range(100):
            reset_lags.append(act._delay_buffer.current_lags[1].clone())
            env.episode_length_buf[1] = env.max_episode_length
            env.step(0.25 * torch.randn(32, 12, device=env.device))
        assert act.last_step == 400 and buf.ep_counter[1] == 100
        assert torch.equal(buf.xi[:, 0, -1], lag.float())
        assert torch.equal(buf.xi[1, :200:2, -1], torch.stack(reset_lags).float())
        assert torch.equal(lag[2:], act._delay_buffer.current_lags[2:])
        # 最后 8 个环境留作验证，预跑至少 11 帧。另验首帧冷启动。
        val = torch.arange(32, device=env.device)[:, None] >= 24
        warm = torch.arange(buf.T, device=env.device)[None] >= buf.depth
        test = buf.sample_windows(128, 32, rows=val & warm)
        errors = []
        for w in (test, buf.sample_windows(128, 32, rows=buf.ep_start)):
            state = w.servo
            for a, real in zip(w.a_exec, w.ctrl):
                state, ctrl = servo_step(state, a, w.xi, tr.lib.default_joint_pos)
                errors.append((ctrl - real).abs().max())
        worst = float(torch.stack(errors).max())
        print("max_ctrl_error_rad", worst)
        assert worst < 1e-6

        raw_model = WorldModel(cfg.world_model, tr.wm.heads, env.device)
        raw_model.load_state_dict(tr.wm.state_dict())
        raw = WorldModelTrainer(raw_model, tr.lib, cfg.wm_trainer)
        for _ in range(64):
            w = buf.sample_windows(128, 8, rows=~val)
            for trainer, batch in ((raw, replace(w, servo=None, ctrl=None)), (tr.wm_trainer, w)):
                trainer.opt.zero_grad(set_to_none=True)
                loss, _ = trainer.loss_on(batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    trainer.wm.parameters(), cfg.wm_trainer.grad_clip, error_if_nonfinite=True
                )
                trainer.opt.step()
        model = tr.spec.load_model()
        report = {
            "b0": metrics(raw, replace(test, servo=None, ctrl=None), model),
            "b1": metrics(tr.wm_trainer, test, model),
            "max_ctrl_error_rad": worst,
        }
        report["actor"] = tr.policy_trainer.update(buf)
        report["peak_gib"] = torch.cuda.max_memory_reserved() / 2**30
        result = json.dumps(report, indent=2, allow_nan=False)
        (tr.log_dir / "metrics.json").write_text(result, encoding="utf8")
        print(result)
    finally:
        tr.writer.close()
        env.close()


if __name__ == "__main__":
    main()
