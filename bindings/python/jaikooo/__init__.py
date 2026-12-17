"""
jaikooo — Zero-dependency Python bindings for libjaikooo.so (Ninmu Labs)

Example:
    from jaikooo import Engine
    with Engine("/path/to/Qwen4-35B-A3B-strix-halo-lossless.jko", draft="/path/to/DFlash2.gguf") as llm:
        for piece in llm.stream("Explain AMD RDNA 3.5 WMMA", max_tokens=256):
            print(piece, end="", flush=True)
        print(llm.stats())
"""
from __future__ import annotations

import ctypes
import os
import queue
import threading
from pathlib import Path
from typing import Dict, Iterator, Optional, Sequence

ABI_VERSION = 1


class _JkoConfig(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("model_path", ctypes.c_char_p),
        ("draft_path", ctypes.c_char_p),
    ]


class _JkoGenParams(ctypes.Structure):
    _fields_ = [
        ("max_tokens", ctypes.c_int32),
        ("use_chat_template", ctypes.c_bool),
        ("enable_thinking", ctypes.c_bool),
        ("stop_seqs", ctypes.POINTER(ctypes.c_char_p)),
        ("n_stop_seqs", ctypes.c_size_t),
    ]


class _JkoStats(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", ctypes.c_int32),
        ("generated_tokens", ctypes.c_int32),
        ("context_pos", ctypes.c_uint32),
        ("prefix_cached_toks", ctypes.c_uint32),
        ("prefill_ms", ctypes.c_double),
        ("ttft_ms", ctypes.c_double),
        ("decode_s", ctypes.c_double),
        ("decode_tps", ctypes.c_double),
        ("gpu_ms_per_tok", ctypes.c_double),
        ("eff_gbs", ctypes.c_double),
        ("spec_accept_len", ctypes.c_double),
        ("spec_verify_steps", ctypes.c_uint64),
        ("spec_accepted_toks", ctypes.c_uint64),
        ("dflash_draft_ms", ctypes.c_double),
        ("dflash_inject_ms", ctypes.c_double),
        ("load_s", ctypes.c_double),
        ("vram_gib", ctypes.c_double),
        ("rss_mib", ctypes.c_double),
        ("watts", ctypes.c_double),
        ("is_jko", ctypes.c_bool),
        ("dflash2_active", ctypes.c_bool),
        ("model_name", ctypes.c_char * 128),
    ]

    def to_dict(self) -> Dict[str, object]:
        return {
            "model_name": self.model_name.decode("utf-8", errors="replace"),
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "context_pos": self.context_pos,
            "prefix_cached_toks": self.prefix_cached_toks,
            "prefill_ms": self.prefill_ms,
            "ttft_ms": self.ttft_ms,
            "decode_s": self.decode_s,
            "decode_tps": self.decode_tps,
            "gpu_ms_per_tok": self.gpu_ms_per_tok,
            "eff_gbs": self.eff_gbs,
            "spec_accept_len": self.spec_accept_len,
            "spec_verify_steps": self.spec_verify_steps,
            "spec_accepted_toks": self.spec_accepted_toks,
            "dflash_draft_ms": self.dflash_draft_ms,
            "dflash_inject_ms": self.dflash_inject_ms,
            "load_s": self.load_s,
            "vram_gib": self.vram_gib,
            "rss_mib": self.rss_mib,
            "watts": self.watts,
            "is_jko": self.is_jko,
            "dflash2_active": self.dflash2_active,
        }


_STREAM_CB = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_void_p)


def _load_library(lib_path: Optional[str] = None) -> ctypes.CDLL:
    candidates = []
    if lib_path:
        candidates.append(lib_path)
    if env := os.environ.get("JAIKOOO_LIB"):
        candidates.append(env)
    repo_lib = Path(__file__).resolve().parents[3] / "build" / "libjaikooo.so"
    candidates.extend([
        str(repo_lib),
        str(Path.home() / ".local/lib/libjaikooo.so"),
        "/usr/local/lib/libjaikooo.so",
        "/usr/lib/libjaikooo.so",
        "libjaikooo.so",
    ])
    last_err = None
    for cand in candidates:
        if cand != "libjaikooo.so" and not os.path.exists(cand):
            continue
        try:
            lib = ctypes.CDLL(cand)
            lib.jko_version.restype = ctypes.c_char_p
            lib.jko_abi_version.restype = ctypes.c_uint32
            lib.jko_open.argtypes = [ctypes.POINTER(_JkoConfig)]
            lib.jko_open.restype = ctypes.c_void_p
            lib.jko_close.argtypes = [ctypes.c_void_p]
            lib.jko_reset.argtypes = [ctypes.c_void_p]
            lib.jko_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_JkoStats)]
            lib.jko_generate.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.POINTER(_JkoGenParams),
                _STREAM_CB,
                ctypes.c_void_p,
                ctypes.POINTER(_JkoStats),
            ]
            lib.jko_generate.restype = ctypes.c_int32
            lib.jko_compile_jko.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_bool]
            lib.jko_compile_jko.restype = ctypes.c_int32
            lib.jko_read_watts.restype = ctypes.c_double
            lib.jko_read_rss_mib.restype = ctypes.c_double
            if lib.jko_abi_version() != ABI_VERSION:
                raise RuntimeError(f"libjaikooo ABI mismatch: expected {ABI_VERSION}, got {lib.jko_abi_version()}")
            return lib
        except OSError as e:
            last_err = e
    raise RuntimeError(f"Could not load libjaikooo.so (run `make lib` or set JAIKOOO_LIB): {last_err}")


class Engine:
    """In-process bare-metal AMD Strix Halo LLM inference engine."""

    def __init__(self, model_path: str, draft: Optional[str] = None, lib_path: Optional[str] = None) -> None:
        self._lib = _load_library(lib_path)
        cfg = _JkoConfig(
            abi_version=ABI_VERSION,
            model_path=os.fsencode(model_path),
            draft_path=os.fsencode(draft) if draft else None,
        )
        self._ctx = self._lib.jko_open(ctypes.byref(cfg))
        if not self._ctx:
            raise RuntimeError(f"Failed to open jaikooo engine for {model_path}")
        self._last_stats: Optional[Dict[str, object]] = None

    @property
    def version(self) -> str:
        return self._lib.jko_version().decode("utf-8")

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self._lib.jko_close(self._ctx)
            self._ctx = None

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def reset(self) -> None:
        self._lib.jko_reset(self._ctx)

    def stats(self) -> Dict[str, object]:
        st = _JkoStats()
        self._lib.jko_get_stats(self._ctx, ctypes.byref(st))
        return st.to_dict()

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 256,
        chat_template: bool = True,
        thinking: bool = False,
        stop: Optional[Sequence[str]] = None,
    ) -> str:
        return "".join(
            self.stream(
                prompt,
                max_tokens=max_tokens,
                chat_template=chat_template,
                thinking=thinking,
                stop=stop,
            )
        )

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int = 256,
        chat_template: bool = True,
        thinking: bool = False,
        stop: Optional[Sequence[str]] = None,
    ) -> Iterator[str]:
        q: "queue.Queue[Optional[str]]" = queue.Queue()
        cancel = threading.Event()
        st = _JkoStats()

        stop_arr = None
        n_stop = 0
        if stop:
            enc = [s.encode("utf-8") for s in stop if s]
            n_stop = len(enc)
            if n_stop:
                stop_arr = (ctypes.c_char_p * n_stop)(*enc)

        params = _JkoGenParams(
            max_tokens=max_tokens,
            use_chat_template=chat_template,
            enable_thinking=thinking,
            stop_seqs=stop_arr,
            n_stop_seqs=n_stop,
        )

        @_STREAM_CB
        def _cb(piece: bytes, _tok_id: int, _ud: int) -> bool:
            if cancel.is_set():
                return False
            q.put(piece.decode("utf-8", errors="replace"))
            return True

        def _worker() -> None:
            try:
                self._lib.jko_generate(
                    self._ctx,
                    prompt.encode("utf-8"),
                    ctypes.byref(params),
                    _cb,
                    None,
                    ctypes.byref(st),
                )
                self._last_stats = st.to_dict()
            finally:
                q.put(None)

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                yield item
        finally:
            cancel.set()
            t.join()
