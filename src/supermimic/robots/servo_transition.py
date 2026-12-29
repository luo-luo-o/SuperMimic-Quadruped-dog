"""HTD-45H 的函数式转移。每个控制周期保持一条命令，延迟按物理子步索引。"""

from typing import NamedTuple

import torch

from .htd45h import Response


class ServoState(NamedTuple):
    origin: torch.Tensor
    accepted: torch.Tensor
    output: torch.Tensor
    valid: torch.Tensor  # (N, 1)
    history: torch.Tensor  # (N, ceil(max_lag/4), 12)，带噪动作，最旧在前


# 与仿真读取同一份标定参数，不使用 Response 的可变状态。
PARAMS = Response(torch, 0, True, 0.005)


def servo_step(state: ServoState, action, xi, home):
    """返回新状态与四次真实量纲的 ctrl。首条有效动作回填，后续动作不能提前影响物理。"""
    origin, accepted, output, valid, history = state
    history = torch.where(valid[:, :, None], history, action[:, None, :])
    fifo = torch.cat((history, action[:, None, :]), dim=1)
    lag = xi[:, -1:].long()
    offsets = torch.arange(4, device=action.device) - lag
    idx = history.size(1) + torch.div(offsets, 4, rounding_mode="floor")
    delayed = fifo.gather(1, idx[..., None].expand(-1, -1, action.size(-1)))
    targets = delayed * 0.25 + home - xi[:, None, 1:13]
    p = PARAMS
    controls = []
    for target in targets.unbind(1):
        # 硬量化和死区决定前向值，反向使用单位斜率与平滑门控。
        delta = target - origin
        quantized = (delta / p.unit).round() * p.unit
        quantized = quantized.detach() + (delta - delta.detach())
        diff = (quantized - accepted).abs()
        hard = torch.where(diff >= p.threshold, quantized, accepted)
        if torch.is_grad_enabled():
            soft = torch.lerp(accepted, quantized, torch.sigmoid((diff - p.threshold) / p.unit))
            accepted = hard.detach() + (soft - soft.detach())
        else:
            accepted = hard
        change = p.alpha * (origin + p.gain * accepted - output)
        output = output + change.clamp(-p.speed_step, p.speed_step)
        controls.append(output)
    new = ServoState(origin, accepted, output, torch.ones_like(valid), fifo[:, 1:])
    return new, torch.stack(controls, 1)


def effective_action(ctrl, home):
    return (ctrl.mean(dim=-2) - home) / 0.25
