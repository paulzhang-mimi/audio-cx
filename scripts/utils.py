"""公共工具: 配置、路径、时间重叠、相似度、JSON、音频加载。

执行环境: WSL2 conda audio_extract。脚本通过 /mnt/c/... 访问 Windows 文件。
所有路径基于 __file__ 自动定位,无需命令行传参(规避中文路径传参问题)。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

# 强制离线,阻止 pyannote/whisper 联网(必须在 import 这些库前设置)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def load_config(config_path: str | Path | None = None):
    """加载 config.yaml 并做 schema 校验(返回 AppConfig dataclass)。

    返回对象同时支持属性访问(config.paths.work_dir)和字典访问(config["paths"]["work_dir"]),
    故旧代码无需改动即可继续工作。缺键补默认+warning, 类型错启动即报清晰错误。
    """
    from pipeline.config_schema import validate_config
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return validate_config(raw)


def get_project_root(config: dict | None = None) -> Path:
    """项目根 = scripts 目录的父目录(即 音频项目/ 或 audio_project/)。"""
    return Path(__file__).resolve().parent.parent


def video_stem(video_path: Path) -> str:
    """视频文件名去扩展名,如 01.mp4 -> 01。用作 work 子目录名。"""
    return video_path.stem


def work_dir_for(root: Path, config: dict, video_path: Path) -> Path:
    """某条视频的中间产物目录: <root>/work/<video_stem>/"""
    return root / config["paths"]["work_dir"] / video_stem(video_path)


def ensure_dir(path: Path) -> Path:
    """确保目录存在(不删除已有内容)。"""
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_ffmpeg(cmd: list, err_ctx: str = "ffmpeg") -> None:
    """运行 ffmpeg 命令, 失败抛 RuntimeError(含 stderr 末尾)。

    统一错误处理, 消除各 stage 散落的 subprocess.run(["ffmpeg",...]) + 手写 returncode 检查。
    cmd 是完整参数列表(含 "ffmpeg" 在首位)。
    """
    import subprocess
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"{err_ctx}: {r.stderr[-300:]}")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def overlap_seconds(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """两段时间区间的重叠秒数,无重叠返回 0。"""
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """两个向量的余弦相似度,返回 [-1, 1]。"""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def get_processing_audio(vdir: Path, config: dict) -> Path:
    """选择后续阶段(s2/s3)要用的音频文件。

    优先用 Demucs 分离出的 vocals.wav(更干净),没有则用原始 audio.wav。
    vdir 是 work/<video>/ 目录。
    """
    if config.get("demucs", {}).get("enabled", False):
        vocals = vdir / "vocals.wav"
        if vocals.exists():
            return vocals
    return vdir / "audio.wav"


def load_audio_as_dict(audio_path: Path) -> dict:
    """用 soundfile 读 WAV,转成 pyannote 需要的 waveform dict。

    pyannote 4.x 默认用 torchcodec 读音频(Linux 下可装但为统一行为仍用 soundfile)。
    返回 {'waveform': (1, time) tensor, 'sample_rate': int}。
    """
    import soundfile as sf
    data, sr = sf.read(str(audio_path))
    if data.ndim == 1:
        wav = torch.from_numpy(data).float().unsqueeze(0)        # (1, time)
    else:
        wav = torch.from_numpy(data[:, 0]).float().unsqueeze(0)  # 多声道取第一声道
    return {"waveform": wav, "sample_rate": sr}


def trim_silence(clip_path: Path, threshold: float = 0.02,
                  padding: float = 0.1) -> float:
    """裁掉音频首尾静音,原地覆盖文件。返回裁剪后时长(秒)。

    供 s4b(审核拼接)和 s5(TTS切片)共用,保证审核听到的与训练数据一致。

    threshold: RMS 低于此值视为静音。
      去伴奏后残余噪声约 0.005-0.015,正常人声 RMS > 0.05,故取 0.02 区分。
    padding: 首尾保留的缓冲秒数(避免削掉语音起音)
    """
    import soundfile as sf
    data, sr = sf.read(str(clip_path))
    mono = data[:, 0] if data.ndim == 2 else data
    if len(mono) == 0:
        return 0.0
    win = max(1, int(0.02 * sr))
    n_windows = len(mono) // win
    if n_windows == 0:
        return len(mono) / sr
    rms = np.array([
        np.sqrt(np.mean(mono[i*win:(i+1)*win]**2))
        for i in range(n_windows)
    ])
    voice_idx = np.where(rms >= threshold)[0]
    if len(voice_idx) == 0:
        return len(mono) / sr  # 整段静音,保留原样
    start_sample = max(0, (voice_idx[0] * win) - int(padding * sr))
    end_sample = min(len(mono), (voice_idx[-1] + 1) * win + int(padding * sr))
    full_data, full_sr = sf.read(str(clip_path))
    trimmed = full_data[start_sample:end_sample]
    sf.write(str(clip_path), trimmed, full_sr)
    return len(trimmed) / full_sr
