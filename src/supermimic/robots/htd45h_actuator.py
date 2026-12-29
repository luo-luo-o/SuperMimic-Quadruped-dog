"""保留原生位置执行器的物理参数，在原生延迟队列之后模拟 HTD-45H 舵机响应。"""
import torch
from mjlab.actuator.actuator import Actuator
from mjlab.actuator.builtin_actuator import BuiltinPositionActuator, BuiltinPositionActuatorCfg

from .htd45h import response_from_env


class ServoCfg(BuiltinPositionActuatorCfg):
    def build(self, entity, target_ids, target_names):
        return Servo(self, entity, target_ids, target_names)


class Servo(Actuator):
    # 避免被 mjlab 作为恒等映射合并，仍使用相同的位置执行器。
    edit_spec = BuiltinPositionActuator.edit_spec

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        # 命令延迟由 mjlab 原生 DelayBuffer (apply_delay) 统一处理，这里仅做舵机动力学响应。
        self.response = response_from_env(torch, mj_model.opt.timestep, include_delay=False)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if self.response is not None:
            self.response.reset(env_ids)

    def bind_episode_delay(self, ids):
        if self.has_delay:
            lo, hi = self.cfg.delay_min_lag, self.cfg.delay_max_lag
            lags = torch.randint(lo, hi + 1, ids.shape, device=ids.device)
            self.set_lags(lags, ids)

    def bind_physics_clock(self, env):
        self.clock = env
        self.last_step = env._sim_step_counter

    def apply_delay(self, cmd):
        # mjlab 在积分前递增计数。复位刷新也会写全批 ctrl，不能消耗队列。
        if hasattr(self, "clock"):
            step = self.clock._sim_step_counter
            self.refresh = step == self.last_step
            if self.refresh:
                return cmd
            if step != self.last_step + 1:
                raise RuntimeError("Discontinuous servo physics clock")
            self.last_step = step
        return super().apply_delay(cmd)

    def compute(self, cmd):
        if getattr(self, "refresh", False):
            if self.response.valid is None:
                return cmd.pos
            return torch.where(self.response.valid, self.response.output, cmd.pos)
        if self.response is None:
            return cmd.position_target
        if not getattr(self, "record_ctrl", False):
            return self.response.step(cmd.position_target, cmd.pos)
        r = self.response
        if (self.last_step - 1) % 4 == 0:
            # 在响应更新前保存工作点。复位行不保留上一回合的任何状态。
            q = cmd.pos
            valid = r.valid if r.valid is not None else torch.zeros_like(q, dtype=torch.bool)
            self.started = valid[:, 0].clone()
            self.initial = torch.stack((
                torch.where(valid, r.origin, q) if r.valid is not None else q,
                torch.where(valid, r.accepted, 0.) if r.valid is not None else torch.zeros_like(q),
                torch.where(valid, r.output, q) if r.valid is not None else q,
            ), 1)
            self.controls = []
        ctrl = r.step(cmd.position_target, cmd.pos)
        self.controls.append(ctrl)
        if len(self.controls) == 4:
            self.ctrl = torch.stack(self.controls, 1)
        return ctrl
