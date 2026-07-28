"""跨平台音频播放抽象层 — Windows(MCI/WMP/SAPI) 和 Linux(ALSA/aplay) 自动切换。"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"
IS_LINUX = sys.platform.startswith("linux")

_PLAY_TIMEOUT_S = 30.0


class AudioPlayer(ABC):
    """音频播放抽象接口。"""

    @abstractmethod
    def play_wav(self, wav_data: bytes, timeout: float = _PLAY_TIMEOUT_S) -> bool:
        """播放 WAV 音频，阻塞直到播完或超时。返回是否成功。"""

    @abstractmethod
    def play_mp3(self, mp3_data: bytes, timeout: float = _PLAY_TIMEOUT_S) -> bool:
        """播放 MP3 音频。"""

    @abstractmethod
    def stop(self) -> None:
        """停止当前播放。"""

    @abstractmethod
    def is_available(self) -> bool:
        """当前平台是否可用。"""


class LinuxAudioPlayer(AudioPlayer):
    """Linux 音频播放 — 优先 paplay(PulseAudio)，回退 aplay(ALSA)。"""

    def __init__(self):
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._player_cmd = self._detect_player()

    @staticmethod
    def _detect_player() -> list[str] | None:
        for cmd in [["paplay"], ["aplay"]]:
            try:
                subprocess.run(
                    cmd + ["--help"],
                    capture_output=True,
                    timeout=3,
                )
                return cmd
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue
        return None

    def is_available(self) -> bool:
        return self._player_cmd is not None

    def play_wav(self, wav_data: bytes, timeout: float = _PLAY_TIMEOUT_S) -> bool:
        if not self._player_cmd or not wav_data:
            return False
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                f.write(wav_data)
                tmp = f.name
            with self._lock:
                self._proc = subprocess.Popen(
                    self._player_cmd + [tmp],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            try:
                self._proc.wait(timeout=timeout)
                return self._proc.returncode == 0
            except subprocess.TimeoutExpired:
                logger.warning("[AudioPlayer][Linux] wav 播放超时 %.0fs", timeout)
                self._proc.kill()
                return False
        except Exception as exc:
            logger.warning("[AudioPlayer][Linux] wav 播放失败: %s", exc)
            return False
        finally:
            if tmp:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    def play_mp3(self, mp3_data: bytes, timeout: float = _PLAY_TIMEOUT_S) -> bool:
        if not mp3_data:
            return False
        # mpv/ffplay 支持 mp3，paplay/aplay 仅支持 wav
        for cmd in [["mpv", "--no-video", "--really-quiet"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]]:
            try:
                subprocess.run([cmd[0], "--help"], capture_output=True, timeout=2)
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                    f.write(mp3_data)
                    tmp = f.name
                with self._lock:
                    self._proc = subprocess.Popen(
                        cmd + [tmp],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                try:
                    self._proc.wait(timeout=timeout)
                    return self._proc.returncode == 0
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    return False
            finally:
                if tmp:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
        logger.warning("[AudioPlayer][Linux] 无 mp3 播放器(需 mpv 或 ffplay)")
        return False

    def stop(self) -> None:
        with self._lock:
            if self._proc and self._proc.poll() is None:
                self._proc.kill()


class WindowsAudioPlayer(AudioPlayer):
    """Windows 音频播放 — WMP(mp3) + MCI(wav)，需要 COM 已初始化。"""

    def __init__(self):
        self._tmp_path: str | None = None
        self._mci_alias = "energy_player"

    def is_available(self) -> bool:
        return IS_WINDOWS

    def play_wav(self, wav_data: bytes, timeout: float = _PLAY_TIMEOUT_S) -> bool:
        if not wav_data:
            return False
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                f.write(wav_data)
                tmp = f.name
            self._tmp_path = tmp
            err = self._mci(f'open "{tmp}" type waveaudio alias {self._mci_alias}')
            if err:
                return False
            err = self._mci(f"play {self._mci_alias}")
            if err:
                return False
            deadline = time.time() + timeout
            while time.time() < deadline:
                mode = self._mci(f"status {self._mci_alias} mode")
                if mode == "stopped" or mode == "":
                    return True
                time.sleep(0.05)
            return False
        except Exception as exc:
            logger.warning("[AudioPlayer][Win] wav 播放失败: %s", exc)
            return False
        finally:
            self._cleanup_mci(tmp)

    def play_mp3(self, mp3_data: bytes, timeout: float = _PLAY_TIMEOUT_S) -> bool:
        if not mp3_data:
            return False
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                f.write(mp3_data)
                tmp = f.name
            self._tmp_path = tmp
            import win32com.client
            wmp = win32com.client.Dispatch("WMPlayer.OCX")
            wmp.settings.volume = 100
            wmp.URL = tmp
            wmp.controls.play()
            deadline = time.time() + timeout
            while time.time() < deadline:
                state = int(wmp.playState)
                if state in (1, 8):  # Stopped, MediaEnded
                    return True
                time.sleep(0.05)
            try:
                wmp.controls.stop()
            except Exception:
                pass
            return False
        except Exception as exc:
            logger.warning("[AudioPlayer][Win] mp3 播放失败: %s", exc)
            return False
        finally:
            if tmp:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    def stop(self) -> None:
        try:
            self._mci(f"stop {self._mci_alias}")
            self._mci(f"close {self._mci_alias}")
        except Exception:
            pass

    def _cleanup_mci(self, tmp: str | None) -> None:
        try:
            self._mci(f"stop {self._mci_alias}")
        except Exception:
            pass
        try:
            self._mci(f"close {self._mci_alias}")
        except Exception:
            pass
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    @staticmethod
    def _mci(cmd: str) -> str:
        import ctypes
        from ctypes import wintypes
        winmm = ctypes.WinDLL("winmm")
        mci_send = winmm.mciSendStringW
        mci_send.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.UINT, wintypes.HANDLE]
        mci_send.restype = wintypes.DWORD
        buf = ctypes.create_unicode_buffer(512)
        rc = mci_send(cmd, buf, 512, None)
        if rc:
            return buf.value.strip() or f"mci error {rc}"
        return ""


def create_player() -> AudioPlayer:
    """工厂方法：根据平台创建合适的播放器。"""
    if IS_WINDOWS:
        return WindowsAudioPlayer()
    if IS_LINUX:
        player = LinuxAudioPlayer()
        if player.is_available():
            return player
        logger.warning("[AudioPlayer] Linux 无可用播放器(需 paplay/aplay)")
    logger.warning("[AudioPlayer] 未知平台: %s，音频播放不可用", sys.platform)
    return _NullPlayer()


class _NullPlayer(AudioPlayer):
    def play_wav(self, wav_data, timeout=_PLAY_TIMEOUT_S):
        return False

    def play_mp3(self, mp3_data, timeout=_PLAY_TIMEOUT_S):
        return False

    def stop(self):
        pass

    def is_available(self):
        return False
