"""TTS — 本地 SpVoice 优先；支持打断、按句入队、Edge 回退。跨平台。"""

from __future__ import annotations

import asyncio
import logging
import os
import queue
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field

from app.core.config import get_settings
from app.voice.domain.tts_interface import TTSInterface
from app.voice.infrastructure.audio_player import (
    IS_WINDOWS,
    AudioPlayer,
    create_player,
)

logger = logging.getLogger(__name__)

_MCI_ALIAS = "energy_tts"
_SENTENCE_END = re.compile(r"[。！？!?；;\n]")
_MCI_PLAY_TIMEOUT_S = 30.0


@dataclass
class _Segment:
    gen: int
    index: int
    text: str
    kind: str = "local"  # local | edge | piper
    tuned: bool = False
    future: Future | None = None
    audio: bytes | None = None
    ready: threading.Event = field(default_factory=threading.Event)
    error: str = ""
    created_at: float = field(default_factory=time.time)


class EdgeTTSImpl(TTSInterface):
    """并行调度 + 本地 SpVoice；新请求可打断旧播报。"""

    def __init__(self):
        self._loaded = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread = None
        self._lock = threading.Lock()
        self._generation = 0
        self._next_index = 0
        self._segments: dict[int, _Segment] = {}
        self._play_index = 0
        self._tmp_path: str | None = None
        self._play_event = threading.Event()
        self._player_started = False
        self._playing = False
        self._play_gen = -1
        self._play_seg = -1
        self._inflight_synth = 0
        self._sapi = None
        self._sapi_lock = threading.Lock()
        self._local_available = False
        self._sapi_cmd_q: queue.Queue = queue.Queue()
        self._sapi_worker_started = False
        self._sapi_active_gen = -1
        self._synth_futures: list[Future] = []
        self._waiters: list[threading.Event] = []
        self._reply_t0: float | None = None
        self._first_play_gen: int = -1
        self._audio_player: AudioPlayer = create_player()

    def load(self):
        try:
            import edge_tts  # noqa: F401

            self._loop = asyncio.new_event_loop()
            self._loop_thread = threading.Thread(target=self._run_loop, daemon=True)
            self._loop_thread.start()
        except ImportError:
            logger.warning("edge-tts 未安装")

        try:
            from app.voice.infrastructure.tts_runtime import set_engine

            engine = get_settings().tts_engine
            if not IS_WINDOWS and engine in ("sapi", "sapi_tuned"):
                engine = "piper"
                logger.info("[TTS] Linux 环境，SAPI 不可用，切换默认引擎为 piper")
            set_engine(engine)
        except Exception as exc:
            logger.warning("[TTS] 初始引擎设置失败: %s", exc)

        self._ensure_player()
        if IS_WINDOWS:
            self._warmup_local()
        else:
            self._local_available = False
            logger.info("[TTS] Linux 环境，跳过 SAPI 预热")
        self._loaded = True
        logger.info(
            "TTS 已加载 | platform=%s | local=%s | audio_player=%s",
            sys.platform,
            self._local_available,
            type(self._audio_player).__name__,
        )

    def _warmup_local(self):
        if not IS_WINDOWS:
            self._local_available = False
            return
        try:
            self._ensure_sapi_worker()
            ready = threading.Event()
            err: list[BaseException] = []
            self._sapi_cmd_q.put(("warmup", ready, err))
            if not ready.wait(timeout=8.0):
                raise TimeoutError("SAPI warmup timeout")
            if err:
                raise err[0]
            self._local_available = True
            logger.info("[TTS] 本地语音引擎已就绪")
        except Exception as exc:
            self._local_available = False
            logger.warning("[TTS] 本地语音不可用: %s", exc)

    def _run_loop(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _ensure_player(self):
        if self._player_started:
            return
        self._player_started = True
        threading.Thread(target=self._play_worker, daemon=True, name="tts-player").start()

    def _state_snapshot(self) -> str:
        with self._lock:
            segs = sorted(self._segments.keys())
            return (
                f"gen={self._generation} play_idx={self._play_index} "
                f"next_idx={self._next_index} segs={segs} "
                f"inflight_synth={self._inflight_synth} "
                f"playing={self._playing}(gen={self._play_gen},seg={self._play_seg})"
            )

    def _has_pending_playback(self) -> bool:
        with self._lock:
            return self._play_index < self._next_index or bool(self._segments)

    def begin_reply(self, request_t0: float | None = None):
        t0 = time.time()
        with self._lock:
            old_gen = self._generation
            self._generation += 1
            new_gen = self._generation
            self._next_index = 0
            self._play_index = 0
            old_segs = list(self._segments.values())
            self._segments.clear()
            old_futures = list(self._synth_futures)
            self._synth_futures.clear()
            was_playing = self._playing
            play_gen = self._play_gen
            play_seg = self._play_seg
            waiters = list(self._waiters)
            self._waiters.clear()
            if IS_WINDOWS:
                self._stop_mci()
            else:
                self._audio_player.stop()
            self._reply_t0 = request_t0 if request_t0 is not None else time.perf_counter()
            self._first_play_gen = -1

        for w in waiters:
            w.set()

        cancelled = 0
        for fut in old_futures:
            if fut.cancel():
                cancelled += 1

        for seg in old_segs:
            if seg.future and not seg.future.done():
                try:
                    seg.future.cancel()
                except Exception:
                    pass
            seg.ready.set()

        if self._loop is not None:
            try:
                asyncio.run_coroutine_threadsafe(self._cancel_pending_tasks(), self._loop)
            except Exception as exc:
                logger.warning("[TTS] 取消协程失败: %s", exc)

        if was_playing:
            threading.Thread(
                target=self._stop_local_async,
                args=(old_gen,),
                daemon=True,
                name="tts-sapi-stop",
            ).start()
        self._play_event.set()

        logger.info(
            "[TTS][打断] old_gen=%s -> new_gen=%s | 取消future=%d | 丢弃片段=%d | "
            "唤醒waiters=%d | 打断时playing=%s(g=%s,s=%s) | %.1fms | %s",
            old_gen,
            new_gen,
            cancelled,
            len(old_segs),
            len(waiters),
            was_playing,
            play_gen,
            play_seg,
            (time.time() - t0) * 1000,
            self._state_snapshot(),
        )

    def _wait_or_interrupt(self, event: threading.Event, gen: int, timeout: float | None = None) -> bool:
        if gen != self._generation:
            return False
        if event.is_set():
            return gen == self._generation

        wake = threading.Event()

        def _forward_event():
            event.wait()
            wake.set()

        with self._lock:
            if gen != self._generation:
                return False
            self._waiters.append(wake)

        threading.Thread(target=_forward_event, daemon=True, name="tts-wait-fwd").start()
        try:
            wake.wait(timeout=timeout)
            if gen != self._generation:
                return False
            return event.is_set()
        finally:
            with self._lock:
                try:
                    self._waiters.remove(wake)
                except ValueError:
                    pass

    def _stop_local_async(self, interrupted_gen: int):
        if not IS_WINDOWS:
            self._audio_player.stop()
            return
        logger.info(
            "[TTS][打断] 请求SAPI purge（active_gen=%s interrupted=%s）",
            self._sapi_active_gen,
            interrupted_gen,
        )
        self._ensure_sapi_worker()
        done = threading.Event()
        self._sapi_cmd_q.put(("purge", interrupted_gen, done))
        done.wait(timeout=2.0)

    async def _cancel_pending_tasks(self):
        current = asyncio.current_task()
        cancelled = 0
        for task in asyncio.all_tasks(self._loop):
            if task is current:
                continue
            name = task.get_name() if hasattr(task, "get_name") else ""
            if name.startswith("tts-synth-"):
                task.cancel()
                cancelled += 1
        if cancelled:
            logger.info("[TTS][打断] 已取消事件循环合成任务 %d 个", cancelled)

    def stop(self):
        self.begin_reply()

    def speak(self, text: str):
        if not text.strip():
            return
        self.begin_reply()
        buf = self.enqueue_from_buffer(text)
        if buf.strip():
            self.enqueue(buf)

    def enqueue(self, text: str):
        text = (text or "").strip()
        if not text or not self._loaded:
            return

        from app.voice.infrastructure.tts_runtime import get_engine

        engine = get_engine()
        kind = "local"
        tuned = False
        if engine == "edge":
            kind = "edge"
        elif engine == "piper":
            kind = "piper"
        elif engine == "sapi_tuned":
            kind = "local"
            tuned = True
        else:
            kind = "local"

        # 本地不可用时回退 Edge
        if kind == "local" and not self._local_available:
            kind = "edge"
        if kind == "piper":
            from app.voice.infrastructure.piper_tts import status as piper_status

            if not piper_status().get("available"):
                logger.warning("[TTS] Piper 不可用，回退 SAPI | %s", piper_status().get("reason"))
                kind = "local" if self._local_available else "edge"

        with self._lock:
            gen = self._generation
            idx = self._next_index
            self._next_index += 1
            seg = _Segment(gen=gen, index=idx, text=text, kind=kind, tuned=tuned)
            self._segments[idx] = seg

        if kind == "local":
            logger.info(
                "[TTS][入队] LOCAL%s #%d gen=%d | %d字 | %s | %s",
                "(调速)" if tuned else "",
                idx,
                gen,
                len(text),
                text[:36],
                self._state_snapshot(),
            )
            seg.ready.set()
            self._play_event.set()
            return

        if self._loop is None and kind == "edge":
            logger.error("[TTS][入队] Edge 不可用 #%d", idx)
            seg.ready.set()
            self._play_event.set()
            return

        logger.info(
            "[TTS][入队] %s #%d gen=%d | %d字 | %s | %s",
            kind.upper(),
            idx,
            gen,
            len(text),
            text[:36],
            self._state_snapshot(),
        )
        with self._lock:
            self._inflight_synth += 1
        threading.Thread(
            target=self._synth_worker,
            args=(seg,),
            daemon=True,
            name=f"tts-synth-{kind}-{idx}",
        ).start()
        self._play_event.set()

    def _synth_worker(self, seg: _Segment):
        t0 = time.time()
        try:
            if seg.gen != self._generation:
                seg.audio = b""
                return
            if seg.kind == "edge":
                if self._loop is None:
                    seg.audio = b""
                    seg.error = "no edge loop"
                else:
                    fut = asyncio.run_coroutine_threadsafe(self._synthesize_async(seg.text), self._loop)
                    seg.future = fut
                    with self._lock:
                        self._synth_futures.append(fut)
                    try:
                        # Edge 网络易卡住；短超时失败后回退本地，避免整页假死
                        seg.audio = fut.result(timeout=8) or b""
                    except Exception as exc:
                        try:
                            fut.cancel()
                        except Exception:
                            pass
                        seg.audio = b""
                        seg.error = f"edge timeout/fail: {exc}"
                        logger.warning("[TTS][Edge] 合成超时/失败，回退本地 | %s", exc)
                        if self._local_available:
                            seg.kind = "local"
            elif seg.kind == "piper":
                from app.voice.infrastructure.piper_tts import synthesize_wav

                seg.audio = synthesize_wav(seg.text) or b""
                if not seg.audio and self._local_available:
                    logger.warning("[TTS][Piper] 合成失败，回退本地")
                    seg.kind = "local"
            logger.info(
                "[TTS][合成完成] #%d gen=%d kind=%s | %.1fms | audio=%dB",
                seg.index,
                seg.gen,
                seg.kind,
                (time.time() - t0) * 1000,
                len(seg.audio or b""),
            )
        except Exception as exc:
            seg.audio = b""
            seg.error = str(exc)
            logger.error("[TTS][合成失败] #%d kind=%s | %s", seg.index, seg.kind, exc)
        finally:
            with self._lock:
                self._inflight_synth = max(0, self._inflight_synth - 1)
                if seg.future:
                    try:
                        self._synth_futures.remove(seg.future)
                    except ValueError:
                        pass
            seg.ready.set()
            self._play_event.set()

    def enqueue_from_buffer(self, buffer: str) -> str:
        while True:
            m = _SENTENCE_END.search(buffer)
            if not m:
                return buffer
            sentence = buffer[: m.end()].strip()
            buffer = buffer[m.end() :]
            if sentence:
                self.enqueue(sentence)

    def _play_worker(self):
        if IS_WINDOWS:
            import pythoncom
            pythoncom.CoInitialize()
        logger.info("[TTS][播放线程] 已启动 | platform=%s", sys.platform)
        try:
            while True:
                try:
                    if not self._has_pending_playback():
                        self._play_event.wait(timeout=0.3)
                        if not self._has_pending_playback():
                            self._play_event.clear()
                            continue

                    while True:
                        with self._lock:
                            gen = self._generation
                            idx = self._play_index
                            seg = self._segments.get(idx)

                        if seg is None:
                            break
                        if seg.gen != gen:
                            with self._lock:
                                self._segments.pop(idx, None)
                                if self._play_index == idx:
                                    self._play_index += 1
                            continue

                        if not self._wait_or_interrupt(seg.ready, gen, timeout=60.0):
                            with self._lock:
                                if self._generation != gen:
                                    break
                                logger.warning(
                                    "[TTS][播放跳过] #%d gen=%d 合成等待超时 | %s",
                                    idx,
                                    gen,
                                    self._state_snapshot(),
                                )
                                self._segments.pop(idx, None)
                                if self._play_index == idx:
                                    self._play_index += 1
                            continue

                        with self._lock:
                            if self._generation != gen:
                                break
                            self._segments.pop(idx, None)
                            if self._play_index == idx:
                                self._play_index += 1
                            self._playing = True
                            self._play_gen = gen
                            self._play_seg = idx

                        t0 = time.time()
                        logger.info(
                            "[TTS][播放开始] #%d gen=%d kind=%s %d字 | %s",
                            idx,
                            gen,
                            seg.kind,
                            len(seg.text),
                            seg.text[:40],
                        )
                        try:
                            played = False
                            if seg.kind == "local":
                                self._play_local(gen, seg.text, tuned=seg.tuned)
                                played = True
                            elif seg.audio:
                                suffix = ".wav" if seg.kind == "piper" else ".mp3"
                                played = self._play_audio_bytes(
                                    gen,
                                    seg.audio,
                                    suffix=suffix,
                                    fallback_text=seg.text,
                                )
                            if (
                                not played
                                and gen == self._generation
                                and seg.text.strip()
                                and self._local_available
                            ):
                                logger.warning("[TTS][播放回退] #%d -> 本地SAPI", idx)
                                self._play_local(gen, seg.text, tuned=seg.tuned)
                        finally:
                            with self._lock:
                                self._playing = False
                                self._play_gen = -1
                                self._play_seg = -1
                        logger.info(
                            "[TTS][播放结束] #%d gen=%d | %.1fms | %s",
                            idx,
                            gen,
                            (time.time() - t0) * 1000,
                            self._state_snapshot(),
                        )
                except Exception as exc:
                    logger.exception("[TTS][播放线程异常] %s", exc)
                    time.sleep(0.2)
                finally:
                    if not self._has_pending_playback():
                        self._play_event.clear()
        finally:
            if IS_WINDOWS:
                try:
                    import pythoncom
                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def synthesize(self, text: str) -> bytes:
        if not self._loop or not text.strip():
            return b""
        fut = asyncio.run_coroutine_threadsafe(self._synthesize_async(text), self._loop)
        return fut.result(timeout=20)

    async def _synthesize_async(self, text: str) -> bytes:
        import edge_tts

        settings = get_settings()
        if len(text) > settings.tts_max_chars:
            text = text[: settings.tts_max_chars] + "..."
        communicate = edge_tts.Communicate(
            text,
            settings.tts_voice,
            proxy=None,
            connect_timeout=5,
            receive_timeout=8,
        )
        audio_data = b""
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_data += chunk["data"]
        return audio_data

    def _ensure_sapi_worker(self):
        if not IS_WINDOWS:
            return
        if self._sapi_worker_started:
            return
        self._sapi_worker_started = True
        threading.Thread(target=self._sapi_worker_loop, daemon=True, name="tts-sapi-worker").start()

    def _create_sapi_engine(self):
        import win32com.client

        eng = win32com.client.Dispatch("SAPI.SpVoice")
        try:
            eng.Rate = 1
            eng.Volume = 100
        except Exception:
            pass
        voice = self._pick_chinese_voice(eng)
        if voice is not None:
            eng.Voice = voice
            try:
                logger.info("[TTS] 选用声线: %s", voice.GetDescription())
            except Exception:
                pass
        return eng

    @staticmethod
    def _pick_chinese_voice(eng):
        import win32com.client

        prefer = ("yaoyao", "瑶瑶", "huihui", "慧慧", "kangkang", "康康")

        def _score(desc: str) -> int:
            d = desc.lower()
            for i, key in enumerate(prefer):
                if key in d:
                    return i
            if "chinese" in d or "zh-cn" in d:
                return 50
            return 999

        candidates = []
        try:
            cat = win32com.client.Dispatch("SAPI.SpObjectTokenCategory")
            cat.SetId(r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices", False)
            tokens = cat.EnumerateTokens()
            for i in range(tokens.Count):
                tok = tokens.Item(i)
                desc = str(tok.GetDescription())
                sc = _score(desc)
                if sc < 999:
                    candidates.append((sc, 0, tok))
        except Exception:
            pass
        try:
            voices = eng.GetVoices()
            for i in range(voices.Count):
                tok = voices.Item(i)
                desc = str(tok.GetDescription())
                sc = _score(desc)
                if sc < 999:
                    candidates.append((sc, 1, tok))
        except Exception:
            pass
        if not candidates:
            return None
        candidates.sort(key=lambda x: (x[0], x[1]))
        return candidates[0][2]

    _ABBR_TO_CHINESE: dict[str, str] = {
        "SOC": "S O C",
        "SOH": "S O H",
        "BMS": "B M S",
        "PCS": "P C S",
        "EMS": "E M S",
        "ESS": "E S S",
        "HVAC": "H VAC",
        "OTA": "O T A",
        "SCADA": "SCADA",
        "SoC": "S O C",
        "SoH": "S O H",
    }
    _ABBR_SPEAK_RE = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in _ABBR_TO_CHINESE) + r")\b",
        re.IGNORECASE,
    )

    @classmethod
    def _normalize_speak_text(cls, text: str) -> str:
        if not text:
            return text
        out = text

        # 英文缩写 → 逐字母拼读（用空格隔开让 SAPI 逐字母念）
        def _abbr_repl(m: re.Match) -> str:
            return cls._ABBR_TO_CHINESE.get(m.group(0).upper(), m.group(0))
        out = cls._ABBR_SPEAK_RE.sub(_abbr_repl, out)

        # 常见英文术语 → 中文
        out = re.sub(r"(?i)\bvoltage\b", "电压", out)
        out = re.sub(r"(?i)\bcurrent\b", "电流", out)
        out = re.sub(r"(?i)\btemperature\b", "温度", out)
        out = re.sub(r"(?i)\bpower\b", "功率", out)
        out = re.sub(r"(?i)\bwarning\b", "警告", out)
        out = re.sub(r"(?i)\bcritical\b", "严重", out)
        out = re.sub(r"(?i)\berror\b", "故障", out)
        out = re.sub(r"(?i)\bState\s+of\s+Charge\b", "荷电状态", out)
        out = re.sub(r"(?i)\bState\s+of\s+Health\b", "健康状态", out)
        out = re.sub(r"(?i)\bBattery\s+Management\s+System\b", "电池管理系统", out)
        out = re.sub(r"(?i)\bPower\s+Conversion\s+System\b", "功率转换系统", out)
        out = re.sub(r"(?i)\bEnergy\s+Management\s+System\b", "能量管理系统", out)
        out = re.sub(r"(?i)\bEnergy\s+Storage\s+System\b", "储能系统", out)

        # 单位和符号
        out = out.replace("°C", "摄氏度")
        out = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"百分之\1", out)
        out = re.sub(r"(\d+(?:\.\d+)?)\s*V\b", r"\1伏", out)
        out = re.sub(r"(\d+(?:\.\d+)?)\s*A\b", r"\1安", out)
        out = re.sub(r"(\d+(?:\.\d+)?)\s*kWh?\b", r"\1千瓦", out, flags=re.I)
        out = out.replace(":", "，")
        out = re.sub(r"([\u4e00-\u9fff])(\d)", r"\1\2", out)
        out = re.sub(r"(\d)([\u4e00-\u9fff])", r"\1\2", out)

        # 剩余 2~5 字母的纯英文缩写 → 逐字母加空格（让 SAPI 拼读而非猜词）
        def _spell_out(m: re.Match) -> str:
            return " ".join(m.group(0).upper())
        out = re.sub(r"\b[A-Z]{2,5}\b", _spell_out, out)

        return re.sub(r"\s+", " ", out).strip()

    def _sapi_worker_loop(self):
        import pythoncom

        pythoncom.CoInitialize()
        eng = None
        SVSFlagsAsync = 1
        SVSFPurgeBeforeSpeak = 2
        try:
            while True:
                cmd = self._sapi_cmd_q.get()
                if not cmd:
                    continue
                op = cmd[0]
                if op == "shutdown":
                    break
                if op == "warmup":
                    _, ready, err = cmd
                    try:
                        if eng is None:
                            eng = self._create_sapi_engine()
                            self._sapi = eng
                            logger.info("[TTS] 本地SAPI引擎已创建(SpVoice)")
                    except BaseException as exc:  # noqa: BLE001
                        err.append(exc)
                        eng = None
                        self._sapi = None
                    finally:
                        ready.set()
                    continue
                if op == "purge":
                    _, _interrupted_gen, done = cmd
                    try:
                        if eng is not None:
                            eng.Speak("", SVSFPurgeBeforeSpeak)
                            eng.WaitUntilDone(2000)
                            logger.info("[TTS][本地] worker purge 完成")
                    except BaseException as exc:  # noqa: BLE001
                        logger.warning("[TTS][本地] purge 失败: %s", exc)
                        eng = None
                        self._sapi = None
                    finally:
                        if self._sapi_active_gen >= 0:
                            self._sapi_active_gen = -1
                        done.set()
                    continue
                if op == "say":
                    _, gen, text, tuned, done, errors = cmd
                    try:
                        if gen != self._generation:
                            continue
                        if eng is None:
                            eng = self._create_sapi_engine()
                            self._sapi = eng
                            logger.info("[TTS] 本地SAPI引擎已创建(SpVoice)")
                        if gen != self._generation:
                            continue
                        try:
                            eng.Rate = -2 if tuned else 1
                        except Exception:
                            pass
                        self._sapi_active_gen = gen
                        # Speak 调用瞬间即认为开始出声（首字播放）
                        speak_text = self._normalize_speak_text(str(text))
                        if tuned:
                            # 逗号处略增停顿感
                            speak_text = speak_text.replace("，", "，…").replace("。", "。……")
                        self._mark_first_play(gen, local=True, text=text, stage="Speak")
                        eng.Speak(speak_text, SVSFlagsAsync)
                        while True:
                            finished = bool(eng.WaitUntilDone(50))
                            if finished:
                                break
                            if gen != self._generation:
                                eng.Speak("", SVSFPurgeBeforeSpeak)
                                eng.WaitUntilDone(2000)
                                logger.info("[TTS][本地] worker 自行 purge gen=%s", gen)
                                break
                    except BaseException as exc:  # noqa: BLE001
                        errors.append(exc)
                        logger.error("[TTS][本地失败] %s", exc)
                        eng = None
                        self._sapi = None
                    finally:
                        if self._sapi_active_gen == gen:
                            self._sapi_active_gen = -1
                        done.set()
        finally:
            self._sapi = None
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass

    def _mark_first_play(
        self,
        gen: int,
        *,
        local: bool,
        text: str,
        stage: str = "play",
    ) -> None:
        """每个 generation 只记录一次首字播放时延。"""
        with self._lock:
            if self._first_play_gen == gen or self._reply_t0 is None:
                return
            if gen != self._generation:
                return
            self._first_play_gen = gen
            t0 = self._reply_t0
        ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "[METRIC] 首字播放=%.1fms | stage=%s | local=%s | gen=%d | text=%r",
            ms,
            stage,
            local,
            gen,
            (text or "")[:40],
        )

    def _play_local(self, gen: int, text: str, tuned: bool = False):
        if gen != self._generation:
            return
        if not IS_WINDOWS or not self._local_available:
            logger.warning("[TTS][本地跳过] 引擎不可用 (platform=%s)", sys.platform)
            return
        self._ensure_sapi_worker()
        done = threading.Event()
        errors: list[BaseException] = []
        self._sapi_cmd_q.put(("say", gen, text, bool(tuned), done, errors))
        ok = self._wait_or_interrupt(done, gen, timeout=60.0)
        if not ok:
            if gen != self._generation:
                logger.info(
                    "[TTS][本地事件打断] 原gen=%d 当前gen=%d，等待 worker purge",
                    gen,
                    self._generation,
                )
            done.wait(timeout=2.0)
            return
        if errors:
            logger.error("[TTS][本地失败] %s", errors[0])

    def _play_audio_bytes(
        self,
        gen: int,
        audio_data: bytes,
        suffix: str = ".mp3",
        *,
        fallback_text: str = "",
    ) -> bool:
        with self._lock:
            if gen != self._generation or not audio_data:
                return False

        if not IS_WINDOWS:
            return self._play_audio_bytes_linux(gen, audio_data, suffix, fallback_text)

        with self._lock:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
                f.write(audio_data)
                tmp_path = f.name
            self._tmp_path = tmp_path

        played = False
        try:
            if suffix.lower() == ".mp3":
                played = self._play_mp3_wmp(gen, tmp_path)
            else:
                played = self._play_wav_mci(gen, tmp_path)
            if played:
                self._mark_first_play(gen, local=False, text=fallback_text, stage="audio")
        finally:
            with self._lock:
                self._stop_mci()
                if self._tmp_path == tmp_path:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                    self._tmp_path = None

        if not played and gen == self._generation:
            logger.warning("[TTS][音频播放失败] suffix=%s len=%d", suffix, len(audio_data))
        elif gen != self._generation:
            logger.info("[TTS][音频事件打断] gen %d -> %d", gen, self._generation)
        return played

    def _play_audio_bytes_linux(
        self, gen: int, audio_data: bytes, suffix: str, fallback_text: str
    ) -> bool:
        """Linux 跨平台播放：通过 AudioPlayer 抽象层。"""
        if gen != self._generation:
            return False
        played = False
        if suffix.lower() == ".mp3":
            played = self._audio_player.play_mp3(audio_data)
        else:
            played = self._audio_player.play_wav(audio_data)
        if played:
            self._mark_first_play(gen, local=False, text=fallback_text, stage="audio")
        elif gen == self._generation:
            logger.warning("[TTS][Linux播放失败] suffix=%s len=%d", suffix, len(audio_data))
        return played

    def _play_mp3_wmp(self, gen: int, tmp_path: str) -> bool:
        """Edge mp3 用 WMP 播放，比 MCI mpegvideo 更可靠。"""
        try:
            import win32com.client

            wmp = win32com.client.Dispatch("WMPlayer.OCX")
            wmp.settings.volume = 100
            wmp.URL = tmp_path
            wmp.controls.play()
            deadline = time.time() + _MCI_PLAY_TIMEOUT_S
            while time.time() < deadline:
                if gen != self._generation:
                    try:
                        wmp.controls.stop()
                    except Exception:
                        pass
                    return False
                state = int(wmp.playState)
                # 1=Stopped, 8=MediaEnded
                if state in (1, 8):
                    return True
                time.sleep(0.05)
            logger.warning("[TTS][WMP] mp3 播放超时 %.0fs | %s", _MCI_PLAY_TIMEOUT_S, tmp_path)
            try:
                wmp.controls.stop()
            except Exception:
                pass
            return False
        except Exception as exc:
            logger.warning("[TTS][WMP] mp3 播放失败: %s", exc)
            return False

    def _play_wav_mci(self, gen: int, tmp_path: str) -> bool:
        with self._lock:
            if gen != self._generation:
                return False
            err = self._mci(f'open "{tmp_path}" type waveaudio alias {_MCI_ALIAS}')
            if err:
                logger.warning("[TTS][MCI] open wav 失败: %s", err)
                return False
            err = self._mci(f"play {_MCI_ALIAS}")
            if err:
                logger.warning("[TTS][MCI] play wav 失败: %s", err)
                return False

        stopped = threading.Event()
        deadline = time.time() + _MCI_PLAY_TIMEOUT_S

        def _watch_mci():
            while time.time() < deadline:
                if gen != self._generation or stopped.is_set():
                    break
                mode = self._mci(f"status {_MCI_ALIAS} mode")
                if mode == "stopped":
                    stopped.set()
                    break
                time.sleep(0.05)
            stopped.set()

        threading.Thread(target=_watch_mci, daemon=True, name="tts-mci-watch").start()
        ok = self._wait_or_interrupt(stopped, gen, timeout=_MCI_PLAY_TIMEOUT_S + 1.0)
        if not ok and gen != self._generation:
            return False
        if not stopped.is_set():
            logger.warning("[TTS][MCI] wav 播放超时 %.0fs", _MCI_PLAY_TIMEOUT_S)
            return False
        return True

    def _play_edge_bytes(self, gen: int, audio_data: bytes):
        self._play_audio_bytes(gen, audio_data, suffix=".mp3")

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
            err = buf.value.strip() or f"mci error {rc}"
            return err
        return ""

    def _stop_mci(self):
        err = self._mci(f"stop {_MCI_ALIAS}")
        if err and "cannot find" not in err.lower() and "未找到" not in err:
            logger.debug("[TTS][MCI] stop: %s", err)
        err = self._mci(f"close {_MCI_ALIAS}")
        if err and "cannot find" not in err.lower() and "未找到" not in err:
            logger.debug("[TTS][MCI] close: %s", err)
        if self._tmp_path:
            try:
                os.unlink(self._tmp_path)
            except OSError:
                pass
            self._tmp_path = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded


tts = EdgeTTSImpl()
