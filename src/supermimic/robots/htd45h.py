"""训练与 ROS 仿真共用的单一总延迟及 HTD-45H 目标角响应近似。"""
import json
import math
import os
from pathlib import Path

DEFAULT_DELAY_MS = 100.0


def profile() -> str:
    mode = os.getenv("DOG_PROFILE", "baseline")
    if mode not in ("baseline", "timing", "servo"):
        raise ValueError("Invalid DOG_PROFILE; expected baseline, timing, or servo")
    return mode


def delay_substeps_from_env(dt: float = 0.005) -> tuple[int, int]:
    """解析单一总延迟 DOG_DELAY_MS（单值或 min,max 毫秒），返回物理子步区间。"""
    if not math.isclose(dt, 0.005, rel_tol=1e-6):
        raise ValueError("Expected 5 ms physics steps")
    if profile() == "baseline":
        return (0, 0)
    raw = os.getenv("DOG_DELAY_MS")
    if raw is None or not raw.strip():
        params = json.loads(Path(__file__).with_name("htd45h_parameters.json").read_text("utf8"))
        default_s = params.get("left_rear_estimates", {}).get("fopdt", {}).get("training_total_delay_s")
        lo_ms = hi_ms = DEFAULT_DELAY_MS if default_s is None else float(default_s) * 1000.0
    else:
        parts = [part.strip() for part in raw.split(",")]
        if len(parts) == 1:
            lo_ms = hi_ms = float(parts[0])
        elif len(parts) == 2:
            lo_ms, hi_ms = float(parts[0]), float(parts[1])
        else:
            raise ValueError("DOG_DELAY_MS must be a single value or min,max in ms")
    if not (math.isfinite(lo_ms) and math.isfinite(hi_ms) and 0.0 <= lo_ms <= hi_ms <= 1000.0):
        raise ValueError("Expected DOG_DELAY_MS in [0, 1000] ms with min <= max")
    step_ms = dt * 1000.0
    lo = math.ceil(round(lo_ms / step_ms, 9))
    hi = math.ceil(round(hi_ms / step_ms, 9))
    return (lo, hi)


def eval_delay_substeps(dt: float = 0.005) -> int:
    lo, hi = delay_substeps_from_env(dt)
    return round((lo + hi) / 2)


def response_from_env(xp, dt: float = 0.005, *, include_delay: bool = True):
    mode = profile()
    if mode == "baseline":
        return None
    lag = eval_delay_substeps(dt) if include_delay else 0
    return Response(xp, lag, mode == "servo", dt)


class Response:
    def __init__(self, xp, lag: int, servo: bool, dt: float):
        self.xp, self.lag, self.servo = xp, int(lag), bool(servo)
        params = json.loads(Path(__file__).with_name("htd45h_parameters.json").read_text("utf8"))
        estimates = params["left_rear_estimates"]
        self.unit = math.radians(params["angle_scale_deg_per_unit"])
        self.threshold = estimates["startup_threshold_unit"] * self.unit
        self.speed_step = math.radians(estimates["nominal_speed_deg_s"]) * dt
        self.alpha = -math.expm1(-dt / estimates["fopdt"]["T_s"])
        self.gain = estimates["fopdt"]["K"]
        self.reset()

    def reset(self, ids=None):
        if ids is None:
            self.valid = None
        elif self.valid is not None:
            self.valid[ids] = False

    def step(self, target, position):
        xp = self.xp
        if self.valid is None:
            self.valid = xp.zeros_like(position) > 0
            self.origin = xp.zeros_like(position)
            self.accepted = xp.zeros_like(position)
            self.output = xp.zeros_like(position)
            self.queue = xp.stack([self.origin] * self.lag, -1) if self.lag else None
        # 各并行环境独立复位，避免泄漏上一回合动作或工作点。
        self.origin = xp.where(self.valid, self.origin, position)
        if self.lag:
            # 与 mjlab DelayBuffer 保持一致：复位后的首个子步用首条目标回填延迟队列。
            self.queue = xp.where(self.valid[..., None], self.queue, target[..., None])
            delayed = self.queue[..., 0]
            self.queue = xp.roll(self.queue, -1, -1)
            self.queue[..., -1] = target
            target = delayed
        if self.servo:
            # 局部阶跃模型以复位角为工作点，不能把 K 直接乘到绝对关节角。
            delta = xp.round((target - self.origin) / self.unit) * self.unit
            previous = xp.where(self.valid, self.accepted, 0.0)
            self.accepted = xp.where(abs(delta - previous) >= self.threshold, delta, previous)
            last = xp.where(self.valid, self.output, self.origin)
            change = self.alpha * (self.origin + self.gain * self.accepted - last)
            target = last + xp.clip(change, -self.speed_step, self.speed_step)
            self.output = target
        self.valid[...] = True
        return target
