"""
Multi-Scale Frame Stacking for 120Hz SumoBot Control (0 extra GPIO pins).

Ở 120 Hz, 4 frame liên tiếp chỉ dài 33 ms — quá ngắn để phát hiện deadlock (0.3-0.5s)
hay nhớ hướng đối thủ vừa biến mất khỏi ToF.
MultiScaleFrameStack giữ một ring buffer nhỏ 49 frame (~0.40s, chỉ tốn ~3.5 KB RAM trên ESP32)
và trích 5 lát cắt theo nhiều thang thời gian:
    offsets = (0, 4, 12, 24, 48)  <->  (0 ms, 33 ms, 100 ms, 200 ms, 400 ms)

Mỗi lát cắt gồm 16 tín hiệu cảm biến thật trên ESP32 + 2 lệnh điều khiển gần nhất [last_v, last_omega]
= 18 chiều/frame -> 5 x 18 = 90 chiều đầu vào.
"""

from collections import deque
import numpy as np
from src.env.config import OBS_SIZE

DEFAULT_STACK_OFFSETS = (0, 4, 12, 24, 48)


class MultiScaleFrameStack:
    def __init__(
        self,
        obs_dim: int = OBS_SIZE,
        act_dim: int = 2,
        offsets: tuple[int, ...] = DEFAULT_STACK_OFFSETS,
    ):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.offsets = tuple(int(o) for o in offsets)
        self.max_offset = max(self.offsets)
        self.frame_dim = self.obs_dim + self.act_dim
        self.stacked_dim = self.frame_dim * len(self.offsets)
        self._buf = deque(maxlen=self.max_offset + 1)
        self._last_action = np.zeros(self.act_dim, dtype=np.float32)

    def reset(self, initial_obs: np.ndarray) -> np.ndarray:
        self._last_action = np.zeros(self.act_dim, dtype=np.float32)
        frame = self._pack_frame(initial_obs, self._last_action)
        self._buf.clear()
        for _ in range(self.max_offset + 1):
            self._buf.append(frame)
        return self.get_stacked()

    def push(self, obs: np.ndarray, prev_action: np.ndarray | list[float]) -> np.ndarray:
        self._last_action = np.asarray(prev_action, dtype=np.float32).reshape(self.act_dim)
        frame = self._pack_frame(obs, self._last_action)
        self._buf.append(frame)
        return self.get_stacked()

    def _pack_frame(self, obs: np.ndarray, prev_action: np.ndarray) -> np.ndarray:
        obs_arr = np.asarray(obs, dtype=np.float32).reshape(self.obs_dim)
        return np.concatenate([obs_arr, prev_action], axis=0)

    def get_stacked(self) -> np.ndarray:
        # _buf[-1] là frame hiện tại (offset 0), _buf[-1 - k] là frame cách đây k bước
        n = len(self._buf)
        parts = [self._buf[max(0, n - 1 - off)] for off in self.offsets]
        return np.concatenate(parts, axis=0).astype(np.float32, copy=False)
