"""语音预处理：重采样 / 降噪 / 增益，借鉴 Sherpa 侧抗噪实践。"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

TARGET_SR = 16000


@dataclass
class AudioTensor:
    samples: np.ndarray  # float32 mono [-1, 1]
    sample_rate: int


def load_audio_bytes(raw: bytes, suffix: str = ".wav") -> AudioTensor:
    """从字节加载音频，统一为 float32 mono。

    支持 WAV / OGG / FLAC 等 libsndfile 原生格式。
    对 WebM/Opus（浏览器 MediaRecorder 默认格式）尝试用 ffmpeg 转码。
    """
    import io
    import subprocess
    import tempfile
    from pathlib import Path

    import soundfile as sf

    suffix = suffix if suffix.startswith(".") else f".{suffix}"

    # 1) 直接尝试 soundfile 解码
    try:
        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        return AudioTensor(samples=data[:, 0].astype(np.float32, copy=False), sample_rate=int(sr))
    except Exception:
        pass

    # 2) 写临时文件后用 soundfile 重试（某些格式需要 seek）
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name
    try:
        data, sr = sf.read(tmp_path, dtype="float32", always_2d=True)
        return AudioTensor(samples=data[:, 0].astype(np.float32, copy=False), sample_rate=int(sr))
    except Exception:
        pass
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    # 3) ffmpeg 转码兜底（WebM/Opus → WAV 16k mono）
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as src:
        src.write(raw)
        src_path = src.name
    wav_path = src_path + ".wav"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", src_path, "-ar", "16000", "-ac", "1", "-f", "wav", wav_path],
            capture_output=True, timeout=10,
        )
        data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        return AudioTensor(samples=data[:, 0].astype(np.float32, copy=False), sample_rate=int(sr))
    except FileNotFoundError:
        logger.warning("[ASR][预处理] ffmpeg 未安装，无法转码 %s 格式", suffix)
        raise ValueError(f"无法解码音频格式 {suffix}，请安装 ffmpeg 或使用 WAV 格式")
    except Exception as exc:
        raise ValueError(f"音频解码失败: {exc}") from exc
    finally:
        Path(src_path).unlink(missing_ok=True)
        Path(wav_path).unlink(missing_ok=True)


def load_audio_file(path: str) -> AudioTensor:
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return AudioTensor(samples=data[:, 0].astype(np.float32, copy=False), sample_rate=int(sr))


def resample(audio: AudioTensor, target_sr: int = TARGET_SR) -> AudioTensor:
    if audio.sample_rate == target_sr or len(audio.samples) == 0:
        return AudioTensor(samples=audio.samples, sample_rate=target_sr)

    # 线性插值重采样（无额外依赖，边缘场景够用）
    duration = len(audio.samples) / float(audio.sample_rate)
    n = max(1, int(duration * target_sr))
    x_old = np.linspace(0.0, 1.0, num=len(audio.samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n, endpoint=False)
    samples = np.interp(x_new, x_old, audio.samples).astype(np.float32)
    return AudioTensor(samples=samples, sample_rate=target_sr)


def highpass(samples: np.ndarray, sr: int, cutoff_hz: float = 80.0) -> np.ndarray:
    """高通滤波，削弱低频嗡嗡/风噪。"""
    try:
        from scipy.signal import butter, filtfilt

        nyq = 0.5 * sr
        wn = min(max(cutoff_hz / nyq, 1e-4), 0.99)
        b, a = butter(N=2, Wn=wn, btype="highpass")
        out = filtfilt(b, a, samples).astype(np.float32)
        return out
    except Exception as exc:
        logger.debug("[ASR][预处理] highpass 跳过: %s", exc)
        return samples


def spectral_gate(samples: np.ndarray, sr: int, strength: float = 0.7) -> np.ndarray:
    """简易谱门限降噪：用开头静音估计噪声谱，抑制稳态噪声。"""
    if len(samples) < sr // 5:
        return samples
    try:
        from scipy.signal import stft, istft

        n_fft = 512
        hop = 128
        # 噪声估计：取能量最低的前 300ms 窗口近似
        win = max(1, int(0.3 * sr))
        n_frames = max(1, len(samples) // win)
        energies = [
            float(np.mean(samples[i * win : (i + 1) * win] ** 2))
            for i in range(n_frames)
        ]
        quiet_i = int(np.argmin(energies))
        noise_clip = samples[quiet_i * win : (quiet_i + 1) * win]
        if len(noise_clip) < n_fft:
            noise_clip = samples[: min(len(samples), win)]

        _, _, noise_stft = stft(noise_clip, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        noise_mag = np.mean(np.abs(noise_stft), axis=1, keepdims=True) + 1e-8

        f, t, Z = stft(samples, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        mag = np.abs(Z)
        phase = np.exp(1j * np.angle(Z))
        # 功率谱减 + 软门限
        clean_mag = np.maximum(mag - strength * noise_mag, 0.15 * mag)
        _, x = istft(clean_mag * phase, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        out = x[: len(samples)].astype(np.float32)
        return out
    except Exception as exc:
        logger.debug("[ASR][预处理] spectral_gate 跳过: %s", exc)
        return samples


def normalize_gain(samples: np.ndarray, target_peak: float = 0.9, max_gain: float = 6.0) -> np.ndarray:
    """峰值归一 + 软限幅（借鉴 Sherpa 测试里的增益/压缩思路，默认更温和）。"""
    if len(samples) == 0:
        return samples
    peak = float(np.max(np.abs(samples)) + 1e-8)
    gain = min(target_peak / peak, max_gain)
    out = samples * gain
    # soft clip
    out = np.tanh(out * 1.2).astype(np.float32) / np.tanh(1.2)
    return out


def preprocess(
    audio: AudioTensor,
    *,
    enable_denoise: bool = True,
    enable_normalize: bool = True,
) -> AudioTensor:
    """完整预处理流水线 → 16k mono。"""
    audio = resample(audio, TARGET_SR)
    samples = audio.samples
    if enable_denoise:
        samples = highpass(samples, TARGET_SR, cutoff_hz=80.0)
        samples = spectral_gate(samples, TARGET_SR, strength=0.65)
    if enable_normalize:
        samples = normalize_gain(samples, target_peak=0.9, max_gain=6.0)
    return AudioTensor(samples=samples, sample_rate=TARGET_SR)
