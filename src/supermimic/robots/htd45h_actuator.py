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

    def compute(self, cmd):
        if self.response is None:
            return cmd.position_target
        return self.response.step(cmd.position_target, cmd.pos)
