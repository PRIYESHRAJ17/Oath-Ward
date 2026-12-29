"""Offline Clinical Audio PII Bleeping/Muting & VoicePrivacy Speaker Anonymization Pipeline.

100% air-gapped CPU DSP (NumPy + SciPy + stdlib `wave` + lazy PyAV), zero cloud APIs:
  1. Multi-Format Audio Decode: fast stdlib WAV path (8/16/24/32-bit PCM) plus lazy
     PyAV (`av`) decode for MP3, M4A/AAC, OGG/Opus, FLAC, and IEEE float WAV,
     resampled cleanly to 16 kHz mono float32 with strict size/duration/corruption guards.
  2. Word-Level PII Bleep / Mute + Padding: identifies EN/HI/KN PII tokens via OathWard's
     trilingual sanitizer + offline ONNX NER + DIRI and replaces padded `[t_start, t_end]`
     spans (default `pad_ms=50`) with either a pure 1000 Hz raised-cosine-faded tone
     (`redact_mode="bleep"`) or strict zero silence (`redact_mode="mute"`).
  3. Post-Redaction VAD Remnant Check: verifies every redacted window drops to near-zero
     RMS (mute) or pure-tone energy with zero residual speech bandleak (bleep).
  4. VoicePrivacy DSP Speaker Anonymization:
     - Phase-vocoder time-scale modification with instantaneous-frequency phase unwrapping
       and Laroche-Dolson identity phase locking + polyphase resampling (`pitch_semitones`),
     - Cepstral-liftered McAdams spectral-envelope formant warping (`mcadams_alpha`),
     - Measurable acoustic shift metrics (`pitch_shift_semitones`, `spectral_centroid_ratio`,
       `rms_delta_db`, `clipping_ratio`) + 24-dim speaker Re-ID cosine similarity audit.
  5. Offline Faster-Whisper ASR with env/parameter model selector (defaulting to local
     `models/whisper_tiny`, strictly `local_files_only=True`) and zero-PII Indian clinical
     `initial_prompt` templates (EN/HI/KN).
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import io
import json
import math
import os
import re
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from src.indic.contextual_firewall import compute_diri_uniqueness
from src.multimodal.provenance import create_media_provenance_manifest
from src.sanitize.text import sanitize_text_doc
from src.security.prompt_firewall import scan_and_neutralize_text

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_WHISPER_MODEL_NAME = "whisper_tiny"
DEFAULT_INDIC_KN_ASR_DIR = "indicconformer_kn_onnx"
TARGET_SAMPLE_RATE = 16000
MAX_AUDIO_BYTES = 50 * 1024 * 1024  # 50 MiB raw payload cap
MAX_AUDIO_DURATION_SEC = 600.0  # 10 min decoded duration cap (compression-bomb guard)

# Zero-PII Indian clinical prompts for offline Whisper ASR.
# NOTE: On whisper_tiny with language=None (auto-detect), mixed Devanagari/Kannada
# tokens in initial_prompt can trigger early EOS truncation on pure-EN audio;
# therefore EN Latin-script prompt is used when language is unset/"en", and
# script-matched HI/KN prompts are selected when language="hi"/"kn".
INDIAN_CLINICAL_INITIAL_PROMPTS: dict[str, str] = {
    "en": (
        "Clinical dictation: Patient vitals BP, SpO2, HbA1c, Metformin, "
        "Paracetamol, Malaria, Dengue, fever, prescribed, milligrams, OD, BD, TDS."
    ),
    "hi": (
        "क्लीनिकल नोट: बुखार, डेंगू, मलेरिया, मधुमेह, रक्तचाप, "
        "HbA1c, Metformin, Paracetamol, BP, SpO2, mg, OD, BD, TDS."
    ),
    "kn": (
        "ವೈದ್ಯಕೀಯ ಟಿಪ್ಪಣಿ: ಜ್ವರ, ಡೆಂಗ್ಯೂ, ಮಲೇರಿಯಾ, ಮಧುಮೇಹ, ರಕ್ತದೊತ್ತಡ, "
        "HbA1c, Metformin, Paracetamol, BP, SpO2, mg, OD, BD, TDS."
    ),
}
DEFAULT_INDIAN_CLINICAL_INITIAL_PROMPT = INDIAN_CLINICAL_INITIAL_PROMPTS["en"]

_DEFAULT_CLINICAL_LEXICON: frozenset[str] = frozenset(
    {
        "malaria",
        "dengue",
        "fever",
        "diabetes",
        "hypertension",
        "asthma",
        "paracetamol",
        "perisetimal",
        "parasetimal",
        "paracetable",
        "metformin",
        "azithromycin",
        "amoxicillin",
        "insulin",
        "hba1c",
        "bp",
        "spo2",
        "ecg",
        "cxr",
        "cbc",
        "platelet",
        "creatinine",
        "milligrams",
        "milligram",
        "mg",
        "mcg",
        "ml",
        "od",
        "bd",
        "tds",
        "500",
        "diagnosed",
        "prescribed",
    }
)

_UNSET: Any = object()
_ASR_LOCK = threading.Lock()
_ASR_INFER_LOCK = threading.Lock()
_ASR_MODEL_CACHE: dict[Path, Any] = {}
_INDIC_KN_ASR_LOCK = threading.Lock()
_INDIC_KN_ASR_CACHE: dict[Path, Any] = {}


class _UnsupportedWavFormatError(ValueError):
    """Raised internally when a RIFF/WAVE header uses a codec stdlib `wave` cannot decode (e.g. IEEE float)."""


def get_indian_clinical_initial_prompt(language: str | None = None) -> str:
    """Return a zero-PII Indian clinical `initial_prompt` suited to the target ASR language."""
    if not language:
        return DEFAULT_INDIAN_CLINICAL_INITIAL_PROMPT
    lang_code = str(language).strip().lower().replace("_", "-").split("-", 1)[0]
    return INDIAN_CLINICAL_INITIAL_PROMPTS.get(lang_code, DEFAULT_INDIAN_CLINICAL_INITIAL_PROMPT)


def _resolve_whisper_model_dir(
    models_dir: Path | None = None,
    *,
    model_name: str | None = None,
    model_dir: Path | str | None = None,
) -> Path:
    """Resolve the offline Faster-Whisper model directory without downloading anything."""
    if model_dir is not None and str(model_dir).strip():
        return Path(model_dir).resolve()
    if models_dir is None:
        env_dir = os.environ.get("OATHWARD_WHISPER_MODEL_DIR", "").strip()
        if env_dir:
            return Path(env_dir).resolve()
    chosen_name = (
        str(model_name).strip()
        if model_name is not None and str(model_name).strip()
        else os.environ.get("OATHWARD_WHISPER_MODEL", "").strip() or DEFAULT_WHISPER_MODEL_NAME
    )
    if (
        chosen_name in (".", "..")
        or "/" in chosen_name
        or "\\" in chosen_name
        or ".." in chosen_name
        or Path(chosen_name).is_absolute()
    ):
        raise ValueError(f"Invalid offline Whisper model_name: {chosen_name!r}")
    return ((models_dir or MODELS_DIR) / chosen_name).resolve()


def get_asr_backend_status(
    models_dir: Path | None = None,
    *,
    model_name: str | None = None,
    model_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Check whether offline Faster-Whisper & IndicConformer KN ONNX weights are cached locally (0ms, no load)."""
    mdir = _resolve_whisper_model_dir(models_dir=models_dir, model_name=model_name, model_dir=model_dir)
    weights_present = (mdir / "model.bin").is_file() and (mdir / "config.json").is_file()
    kn_dir = ((models_dir or MODELS_DIR) / DEFAULT_INDIC_KN_ASR_DIR).resolve()
    kn_present = (kn_dir / "model.int8.onnx").is_file() and (kn_dir / "vocab.txt").is_file()
    return {
        "offline_whisper_cached": weights_present,
        "model_name": mdir.name,
        "model_dir": str(mdir) if weights_present else None,
        "loaded": _ASR_MODEL_CACHE.get(mdir) is not None,
        "indicconformer_kn_cached": kn_present,
    }


def _get_asr_model(
    models_dir: Path | None = None,
    *,
    model_name: str | None = None,
    model_dir: Path | str | None = None,
) -> Any:
    """Lazy-load offline Faster-Whisper INT8 model strictly from local disk (path-keyed cache)."""
    mdir = _resolve_whisper_model_dir(models_dir=models_dir, model_name=model_name, model_dir=model_dir)
    if mdir in _ASR_MODEL_CACHE:
        return _ASR_MODEL_CACHE[mdir]
    with _ASR_LOCK:
        if mdir in _ASR_MODEL_CACHE:
            return _ASR_MODEL_CACHE[mdir]
        if not ((mdir / "model.bin").is_file() and (mdir / "config.json").is_file()):
            _ASR_MODEL_CACHE[mdir] = None
            return None
        try:
            from faster_whisper import WhisperModel  # noqa: PLC0415

            cpu_cnt = max(1, os.cpu_count() or 2)
            raw_threads = os.environ.get("OATHWARD_WHISPER_THREADS", "").strip()
            try:
                whisper_threads = max(1, min(cpu_cnt, int(raw_threads))) if raw_threads else min(4, max(1, cpu_cnt // 2))
            except ValueError:
                whisper_threads = min(4, max(1, cpu_cnt // 2))
            model = WhisperModel(
                str(mdir),
                device="cpu",
                compute_type="int8",
                cpu_threads=whisper_threads,
                num_workers=1,
                local_files_only=True,
            )
        except Exception:
            model = None
        _ASR_MODEL_CACHE[mdir] = model
        return model


def _is_kannada_lang_code(language: str | None) -> bool:
    if not language:
        return False
    code = str(language).strip().lower().replace("_", "-").split("-", 1)[0]
    return code in ("kn", "kan", "kannada")


def _slaney_mel_filterbank(
    sr: int = TARGET_SAMPLE_RATE,
    n_fft: int = 512,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Build Slaney area-normalized mel filterbank matching NeMo's AudioToMelSpectrogramPreprocessor."""
    hi_hz = float(sr / 2.0 if fmax is None else fmax)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def _hz_to_mel(hz: float) -> float:
        return min_log_mel + math.log(hz / min_log_hz) / logstep if hz >= min_log_hz else hz / f_sp

    def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return np.where(mel >= min_log_mel, min_log_hz * np.exp(logstep * (mel - min_log_mel)), f_sp * mel)

    mels = np.linspace(_hz_to_mel(fmin), _hz_to_mel(hi_hz), n_mels + 2)
    freqs = _mel_to_hz(mels)
    fftfreqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    fdiff = np.diff(freqs)
    ramps = freqs[:, None] - fftfreqs[None, :]
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        fb[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / np.maximum(1e-12, freqs[2 : n_mels + 2] - freqs[:n_mels])
    fb *= enorm[:, None]
    return fb


_SLANEY_FB_80_CACHE: np.ndarray | None = None


def _compute_nemo_logmel_features(
    audio_f32: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    n_mels: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute NeMo-compatible (1, n_mels, T) log-mel features and int64 length vector."""
    global _SLANEY_FB_80_CACHE
    x = np.asarray(audio_f32, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return np.zeros((1, n_mels, 1), dtype=np.float32), np.array([1], dtype=np.int64)
    x = np.append(x[:1], x[1:] - 0.97 * x[:-1])
    n_fft, win_len, hop = 512, 400, 160
    pad = n_fft // 2
    pad_mode = "reflect" if x.size > pad else "constant"
    x_pad = np.pad(x, (pad, pad), mode=pad_mode)
    win = np.hanning(win_len + 1)[:-1]
    win_padded = np.zeros(n_fft, dtype=np.float64)
    left = (n_fft - win_len) // 2
    win_padded[left : left + win_len] = win
    n_frames = max(1, 1 + (len(x_pad) - n_fft) // hop)
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = x_pad[idx] * win_padded[None, :]
    spec = np.abs(np.fft.rfft(frames, n=n_fft, axis=-1)) ** 2
    if sr == TARGET_SAMPLE_RATE and n_mels == 80:
        if _SLANEY_FB_80_CACHE is None:
            _SLANEY_FB_80_CACHE = _slaney_mel_filterbank(sr, n_fft, n_mels, 0.0, sr / 2.0)
        fb = _SLANEY_FB_80_CACHE
    else:
        fb = _slaney_mel_filterbank(sr, n_fft, n_mels, 0.0, sr / 2.0)
    mel = fb @ spec.T
    log_mel = np.log(mel + (2.0 ** -24))
    if log_mel.shape[1] >= 2:
        mu = log_mel.mean(axis=1, keepdims=True)
        sd = log_mel.std(axis=1, ddof=1, keepdims=True) + 1e-5
        log_mel = (log_mel - mu) / sd
    else:
        log_mel = np.zeros_like(log_mel)
    return log_mel[None, :, :].astype(np.float32), np.array([log_mel.shape[1]], dtype=np.int64)


def _decode_nemo_ctc_with_timestamps(
    logprobs: np.ndarray,
    vocab: list[str],
    duration_sec: float,
    subsampling_factor: int = 4,
) -> tuple[str, list[dict[str, Any]]]:
    """Greedy CTC decode with SentencePiece word reconstruction and per-word timestamps."""
    lp = np.asarray(logprobs[0], dtype=np.float32)
    t_out, vocab_dim = lp.shape
    if t_out == 0:
        return "", []
    blank_id = vocab_dim - 1
    if vocab and vocab[-1] == "<blk>":
        blank_id = len(vocab) - 1
    ids = np.argmax(lp, axis=-1)
    frame_sec = duration_sec / float(max(1, t_out)) if duration_sec > 0 else 0.01 * subsampling_factor

    events: list[tuple[str, int, int, float]] = []
    prev = -1
    for t_idx in range(t_out):
        tok_id = int(ids[t_idx])
        if tok_id == prev:
            if events and tok_id != blank_id:
                tok_s, st_t, _en_t, pr_v = events[-1]
                cur_p = float(math.exp(min(0.0, float(lp[t_idx, tok_id]))))
                events[-1] = (tok_s, st_t, t_idx, max(pr_v, cur_p))
            continue
        prev = tok_id
        if tok_id == blank_id or tok_id >= len(vocab):
            continue
        tok_str = vocab[tok_id]
        if tok_str in ("<unk>", "<blk>"):
            continue
        prob = float(math.exp(min(0.0, float(lp[t_idx, tok_id]))))
        events.append((tok_str, t_idx, t_idx, prob))

    if not events:
        return "", []

    words_ts: list[dict[str, Any]] = []
    cur_text = ""
    cur_start = 0
    cur_end = 0
    cur_probs: list[float] = []

    def _flush() -> None:
        cleaned = cur_text.strip()
        if cleaned:
            words_ts.append(
                {
                    "word": cleaned,
                    "start": round(cur_start * frame_sec, 3),
                    "end": round((cur_end + 1) * frame_sec, 3),
                    "probability": round(float(sum(cur_probs) / max(1, len(cur_probs))), 3),
                }
            )

    for tok_str, st_t, en_t, pr_v in events:
        if tok_str.startswith("\u2581"):
            if cur_text:
                _flush()
            cur_text = tok_str[1:]
            cur_start = st_t
            cur_end = en_t
            cur_probs = [pr_v]
        else:
            if not cur_text:
                cur_start = st_t
            cur_text += tok_str
            cur_end = en_t
            cur_probs.append(pr_v)
    if cur_text:
        _flush()

    full_text = " ".join(w["word"] for w in words_ts).strip()
    return full_text, words_ts


def _get_indicconformer_kn_bundle(models_dir: Path | None = None) -> tuple[Any, list[str], dict[str, Any]] | None:
    """Lazy-load offline AI4Bharat IndicConformer Kannada INT8 ONNX session & vocab."""
    kdir = ((models_dir or MODELS_DIR) / DEFAULT_INDIC_KN_ASR_DIR).resolve()
    if kdir in _INDIC_KN_ASR_CACHE:
        return _INDIC_KN_ASR_CACHE[kdir]
    with _INDIC_KN_ASR_LOCK:
        if kdir in _INDIC_KN_ASR_CACHE:
            return _INDIC_KN_ASR_CACHE[kdir]
        onnx_path = kdir / "model.int8.onnx"
        vocab_path = kdir / "vocab.txt"
        cfg_path = kdir / "config.json"
        if not (onnx_path.is_file() and vocab_path.is_file()):
            _INDIC_KN_ASR_CACHE[kdir] = None
            return None
        try:
            import onnxruntime as ort  # noqa: PLC0415

            cpu_cnt = max(1, os.cpu_count() or 2)
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = min(4, max(1, cpu_cnt // 2))
            sess_opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(onnx_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            vocab: list[str] = []
            for ln in vocab_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                vocab.append(ln.rsplit(" ", 1)[0])
            cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
            bundle: tuple[Any, list[str], dict[str, Any]] | None = (sess, vocab, cfg)
        except Exception:
            bundle = None
        _INDIC_KN_ASR_CACHE[kdir] = bundle
        return bundle


def _transcribe_indicconformer_kn_offline(
    audio_f32: np.ndarray,
    *,
    audio_format: str,
    models_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Run offline AI4Bharat IndicConformer Kannada INT8 ONNX ASR with word-level timestamps."""
    bundle = _get_indicconformer_kn_bundle(models_dir=models_dir)
    if bundle is None:
        return None
    sess, vocab, cfg = bundle
    n_mels = int(cfg.get("features_size", 80))
    subsampling = int(cfg.get("subsampling_factor", 4))
    feat, flen = _compute_nemo_logmel_features(audio_f32, sr=TARGET_SAMPLE_RATE, n_mels=n_mels)
    in_names = [i.name for i in sess.get_inputs()]
    feed: dict[str, Any] = {in_names[0]: feat}
    if len(in_names) > 1:
        feed[in_names[1]] = flen
    with _ASR_INFER_LOCK:
        logprobs = sess.run(None, feed)[0]
    duration_sec = float(audio_f32.size) / float(TARGET_SAMPLE_RATE)
    transcript, word_ts = _decode_nemo_ctc_with_timestamps(
        logprobs,
        vocab,
        duration_sec=duration_sec,
        subsampling_factor=subsampling,
    )
    return {
        "used_asr": True,
        "engine": "ai4bharat-indicconformer-kn-int8-onnx-offline",
        "audio_format": audio_format,
        "initial_prompt_used": False,
        "detected_language": "kn",
        "language_probability": 1.0,
        "transcript": transcript,
        "word_timestamps": word_ts,
    }


def _normalize_audio_format(fmt_name: str | None) -> str:
    raw = (fmt_name or "unknown").lower()
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    for preferred in ("mp3", "m4a", "aac", "ogg", "opus", "flac", "wav"):
        if preferred in parts:
            return preferred
    if "mov" in parts or "mp4" in parts:
        return "m4a"
    return parts[0] if parts else "unknown"


def _resample_mono_f32(samples: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float64).reshape(-1)
    if arr.size == 0 or sr == target_sr:
        return arr.astype(np.float32)
    g = math.gcd(int(sr), int(target_sr))
    up = int(target_sr) // g
    down = int(sr) // g
    return signal.resample_poly(arr, up, down).astype(np.float32)


def _decode_wav_stdlib(
    audio_bytes: bytes,
    *,
    max_duration_sec: float = MAX_AUDIO_DURATION_SEC,
) -> tuple[np.ndarray, int, str]:
    """Fast stdlib `wave` decoder for 8/16/24/32-bit integer PCM WAV (zero PyAV import overhead)."""
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            if n_channels < 1 or n_channels > 16:
                raise ValueError(f"Unsupported WAV channel count: {n_channels}.")
            if sr < 4000 or sr > 192000:
                raise ValueError(f"Unsupported WAV sample rate: {sr} Hz.")
            if sampwidth not in (1, 2, 3, 4):
                raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes (8/16/24/32-bit PCM required).")
            if n_frames <= 0:
                raise ValueError("Corrupt or empty WAV audio: zero frames.")
            if n_frames / float(sr) > max_duration_sec:
                raise ValueError(f"Audio duration exceeds maximum allowed limit ({max_duration_sec:.0f}s).")
            raw = wf.readframes(n_frames)
    except wave.Error as exc:
        msg = str(exc).lower()
        if "unknown format" in msg or "compression" in msg or "format tag" in msg:
            raise _UnsupportedWavFormatError(str(exc)) from exc
        raise ValueError(f"Corrupt or invalid WAV audio: {exc}") from exc
    except EOFError as exc:
        raise ValueError("Truncated WAV audio payload.") from exc

    frame_bytes = n_channels * sampwidth
    expected_bytes = n_frames * frame_bytes
    if not raw:
        raise ValueError("Corrupt or truncated WAV audio: empty PCM payload.")
    if len(raw) < expected_bytes:
        raise ValueError(f"Truncated WAV audio: expected {expected_bytes} PCM bytes, got {len(raw)}.")
    usable = (len(raw) // frame_bytes) * frame_bytes
    if usable == 0:
        raise ValueError("Truncated WAV audio: incomplete sample frame.")
    raw = raw[:usable]

    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        vals = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
        vals = np.where((vals & 0x800000) != 0, vals - 0x1000000, vals)
        arr = vals.astype(np.float64) / 8388608.0
    else:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Decoded WAV audio contains NaN or infinite samples.")
    return arr, sr, f"wav_pcm{sampwidth * 8}"


def _decode_with_pyav(
    audio_bytes: bytes,
    *,
    target_sr: int = TARGET_SAMPLE_RATE,
    max_duration_sec: float = MAX_AUDIO_DURATION_SEC,
) -> tuple[np.ndarray, int, str]:
    """Strictly lazy PyAV decoder supporting MP3, M4A/AAC, OGG/Opus, FLAC, and float/compressed WAV."""
    try:
        import av  # noqa: PLC0415
        from av.audio.resampler import AudioResampler  # noqa: PLC0415
    except ImportError as exc:
        raise ValueError("PyAV (`av`) is required to decode non-PCM audio formats.") from exc

    max_samples = int(max_duration_sec * target_sr)
    chunks: list[np.ndarray] = []
    total_samples = 0

    try:
        with av.open(io.BytesIO(audio_bytes)) as container:
            if not container.streams.audio:
                raise ValueError("Audio container contains no audio stream.")
            fmt_label = _normalize_audio_format(getattr(container.format, "name", None))
            if container.duration is not None and av.time_base:
                dur_sec = float(container.duration) / float(av.time_base)
                if dur_sec > max_duration_sec:
                    raise ValueError(f"Audio duration ({dur_sec:.1f}s) exceeds maximum allowed limit ({max_duration_sec:.0f}s).")
            resampler = AudioResampler(format="flt", layout="mono", rate=target_sr)
            for frame in container.decode(audio=0):
                for rframe in resampler.resample(frame):
                    arr = np.asarray(rframe.to_ndarray(), dtype=np.float32).reshape(-1)
                    if arr.size == 0:
                        continue
                    total_samples += arr.size
                    if total_samples > max_samples:
                        raise ValueError(f"Decoded audio exceeds maximum allowed duration ({max_duration_sec:.0f}s).")
                    chunks.append(arr.copy())
            # Flush buffered resampler tail so end-of-stream consonants are preserved.
            for rframe in resampler.resample(None):
                arr = np.asarray(rframe.to_ndarray(), dtype=np.float32).reshape(-1)
                if arr.size == 0:
                    continue
                total_samples += arr.size
                if total_samples > max_samples:
                    raise ValueError(f"Decoded audio exceeds maximum allowed duration ({max_duration_sec:.0f}s).")
                chunks.append(arr.copy())
    except (av.error.FFmpegError, EOFError, OSError) as exc:
        raise ValueError(f"Corrupt, truncated, or unsupported audio payload: {exc}") from exc
    except ValueError:
        raise

    if not chunks or total_samples == 0:
        raise ValueError("Corrupt or empty audio payload: zero decoded samples.")
    out = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError("Decoded audio contains NaN or infinite samples.")
    out = np.clip(out, -1.0, 1.0)
    return out, target_sr, fmt_label


def decode_audio_bytes(
    audio_bytes: bytes,
    *,
    target_sr: int | None = TARGET_SAMPLE_RATE,
    max_bytes: int = MAX_AUDIO_BYTES,
    max_duration_sec: float = MAX_AUDIO_DURATION_SEC,
) -> tuple[np.ndarray, int, str]:
    """Decode WAV (8/16/24/32-bit PCM or float), MP3, M4A/AAC, OGG/Opus, or FLAC into mono samples.

    Uses the fast stdlib `wave` path for integer PCM WAV (zero PyAV import overhead) and falls
    back lazily to PyAV for compressed or IEEE float formats. Fails closed on corrupt, truncated,
    empty, or oversized audio.
    """
    if not isinstance(audio_bytes, (bytes, bytearray, memoryview)):
        raise ValueError("Audio payload must be bytes.")
    raw = bytes(audio_bytes)
    if not raw:
        raise ValueError("Empty audio payload.")
    if len(raw) > max_bytes:
        raise ValueError(f"Audio payload size ({len(raw)} bytes) exceeds maximum limit ({max_bytes} bytes).")
    if target_sr is not None and (isinstance(target_sr, bool) or not isinstance(target_sr, int) or target_sr < 1 or target_sr > 384000):
        raise ValueError(f"Invalid target_sr: {target_sr!r} (expected integer in 1..384000 or None).")

    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        try:
            samples, sr, fmt_label = _decode_wav_stdlib(raw, max_duration_sec=max_duration_sec)
            if target_sr is not None:
                if sr != target_sr:
                    return _resample_mono_f32(samples, sr, target_sr), target_sr, fmt_label
                return samples.astype(np.float32, copy=False), sr, fmt_label
            return samples, sr, fmt_label
        except _UnsupportedWavFormatError:
            pass

    effective_sr = TARGET_SAMPLE_RATE if target_sr is None else int(target_sr)
    return _decode_with_pyav(raw, target_sr=effective_sr, max_duration_sec=max_duration_sec)


def transcribe_clinical_audio_offline(
    wav_bytes: bytes,
    *,
    language: str | None = None,
    models_dir: Path | None = None,
    model_name: str | None = None,
    model_dir: Path | str | None = None,
    initial_prompt: Any = _UNSET,
) -> dict[str, Any]:
    """Run 100% offline CPU ASR (IndicConformer KN ONNX for Kannada; Faster-Whisper otherwise)."""
    explicit_whisper = bool(
        (model_dir is not None and str(model_dir).strip())
        or (model_name is not None and str(model_name).strip() and str(model_name).strip() != DEFAULT_INDIC_KN_ASR_DIR)
    )
    want_indic_kn = (
        (model_name is not None and str(model_name).strip() == DEFAULT_INDIC_KN_ASR_DIR)
        or (_is_kannada_lang_code(language) and not explicit_whisper)
    )
    if want_indic_kn:
        samples_kn, sr_kn, fmt_kn = decode_audio_bytes(wav_bytes, target_sr=TARGET_SAMPLE_RATE)
        audio_kn = _resample_mono_f32(samples_kn, sr_kn, TARGET_SAMPLE_RATE) if sr_kn != TARGET_SAMPLE_RATE else samples_kn.astype(np.float32, copy=False)
        kn_res = _transcribe_indicconformer_kn_offline(audio_kn, audio_format=fmt_kn, models_dir=models_dir)
        if kn_res is not None:
            return kn_res

    model = _get_asr_model(models_dir=models_dir, model_name=model_name, model_dir=model_dir)
    if model is None:
        return {
            "used_asr": False,
            "engine": "unavailable",
            "detected_language": None,
            "language_probability": 0.0,
            "transcript": "",
            "word_timestamps": [],
        }
    samples, sr, audio_format = decode_audio_bytes(wav_bytes, target_sr=TARGET_SAMPLE_RATE)
    if sr != TARGET_SAMPLE_RATE and samples.size > 0:
        audio_f32 = _resample_mono_f32(samples, sr, TARGET_SAMPLE_RATE)
    else:
        audio_f32 = samples.astype(np.float32, copy=False)

    resolved_prompt: str | None
    if initial_prompt is _UNSET:
        resolved_prompt = get_indian_clinical_initial_prompt(language)
    elif initial_prompt is None or str(initial_prompt).strip() == "":
        resolved_prompt = None
    else:
        resolved_prompt = str(initial_prompt).strip()

    resolved_mdir = _resolve_whisper_model_dir(models_dir=models_dir, model_name=model_name, model_dir=model_dir)
    engine_label = (
        "faster-whisper-tiny-int8-offline"
        if resolved_mdir.name == DEFAULT_WHISPER_MODEL_NAME
        else f"faster-whisper-{resolved_mdir.name}-int8-offline"
    )

    with _ASR_INFER_LOCK:
        segments, info = model.transcribe(
            audio_f32,
            language=language,
            word_timestamps=True,
            vad_filter=False,
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=resolved_prompt,
        )
        detected_lang = getattr(info, "language", None)
        seg_texts: list[str] = []
        word_ts: list[dict[str, Any]] = []
        for seg in segments:
            if seg.text:
                seg_texts.append(seg.text.strip())
            for w in seg.words or []:
                tok = (w.word or "").strip()
                if tok:
                    word_ts.append(
                        {
                            "word": tok,
                            "start": round(float(w.start), 3),
                            "end": round(float(w.end), 3),
                            "probability": round(float(getattr(w, "probability", 1.0)), 3),
                        }
                    )
    # Auto-upgrade to native IndicConformer Kannada ONNX when Whisper auto-detects Kannada
    if language is None and not explicit_whisper and _is_kannada_lang_code(detected_lang):
        kn_res = _transcribe_indicconformer_kn_offline(audio_f32, audio_format=audio_format, models_dir=models_dir)
        if kn_res is not None:
            return kn_res

    full_text = " ".join(seg_texts).strip()
    return {
        "used_asr": True,
        "engine": engine_label,
        "audio_format": audio_format,
        "initial_prompt_used": bool(resolved_prompt),
        "detected_language": detected_lang,
        "language_probability": round(float(getattr(info, "language_probability", 0.0)), 3),
        "transcript": full_text,
        "word_timestamps": word_ts,
    }


def synthesize_test_clinical_wav(
    duration_sec: float = 2.0,
    sample_rate: int = 16000,
    f0_hz: float = 135.0,
) -> bytes:
    """Synthesize a realistic multi-formant voiced clinical speech-like WAV buffer for offline testing."""
    n = int(duration_sec * sample_rate)
    t = np.arange(n, dtype=np.float64) / sample_rate
    # Harmonic glottal source with speech-like amplitude modulation (3 syllables/sec)
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 3.0 * t)
    sig = np.zeros(n, dtype=np.float64)
    for k, amp in ((1, 0.50), (2, 0.35), (3, 0.25), (4, 0.18), (5, 0.12), (7, 0.08)):
        sig += amp * np.sin(2.0 * np.pi * (f0_hz * k) * t)
    sig = sig * env
    sig = sig / max(1e-9, np.max(np.abs(sig))) * 0.75
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _read_wav(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Backward-compatible mono audio reader supporting PCM WAV and PyAV-backed formats."""
    samples, sr, _ = decode_audio_bytes(wav_bytes, target_sr=None)
    return samples, sr


def _write_wav(samples: np.ndarray, sr: int) -> bytes:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def extract_speaker_embedding(samples: np.ndarray, sr: int) -> np.ndarray:
    """Compute a 24-dim cepstral + spectral-band speaker voiceprint vector."""
    if samples.size < 256:
        return np.zeros(24, dtype=np.float64)
    nperseg = min(512, max(64, samples.size // 4))
    freqs, _, Zxx = signal.stft(samples, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    mag = np.abs(Zxx) + 1e-9
    log_mag = np.log(mag)
    # 16 log-frequency band energies + 8 low-order cepstral coefficients
    band_edges = np.linspace(0, len(freqs) - 1, 17, dtype=int)
    band_feats = [float(np.mean(log_mag[band_edges[i] : max(band_edges[i] + 1, band_edges[i + 1]), :])) for i in range(16)]
    cep = np.fft.irfft(log_mag, axis=0)
    cep_feats = [float(np.mean(cep[k, :])) for k in range(1, 9)]
    vec = np.array(band_feats + cep_feats, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


def estimate_fundamental_hz(samples: np.ndarray, sr: int) -> float:
    """Estimate dominant pitch F0 (Hz) via autocorrelation in human vocal range (70-360 Hz)."""
    if samples.size < 512:
        return 0.0
    seg = samples[: min(samples.size, sr)]
    seg = seg - np.mean(seg)
    ac = np.correlate(seg, seg, mode="full")[len(seg) - 1 :]
    lo = max(1, int(sr / 360.0))
    hi = min(len(ac) - 1, int(sr / 70.0))
    if hi <= lo:
        return 0.0
    lag = lo + int(np.argmax(ac[lo:hi]))
    return round(float(sr / max(1, lag)), 2)


def compute_spectral_centroid_hz(samples: np.ndarray, sr: int) -> float:
    """Compute magnitude-weighted mean spectral centroid (Hz) across active signal frames."""
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    if x.size < 128 or sr <= 0:
        return 0.0
    nperseg = min(512, max(64, x.size // 4))
    freqs, _, Zxx = signal.stft(x, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    mag = np.abs(Zxx)
    frame_energy = np.sum(mag, axis=0)
    peak_e = float(np.max(frame_energy)) if frame_energy.size else 0.0
    if peak_e <= 1e-12:
        return 0.0
    active = frame_energy >= (0.10 * peak_e)
    mag_act = mag[:, active] if np.any(active) else mag
    denom = np.sum(mag_act, axis=0) + 1e-12
    centroids = np.sum(freqs[:, None] * mag_act, axis=0) / denom
    return round(float(np.mean(centroids)), 2)


def compute_audio_shift_metrics(
    before: np.ndarray,
    after: np.ndarray,
    sr: int,
    *,
    requested_pitch_semitones: float | None = None,
    mcadams_alpha: float | None = None,
) -> dict[str, Any]:
    """Measure pitch, spectral-centroid, loudness, clipping, and speaker-embedding shift."""
    x0 = np.asarray(before, dtype=np.float64).reshape(-1)
    x1 = np.asarray(after, dtype=np.float64).reshape(-1)

    f0_before = estimate_fundamental_hz(x0, sr)
    f0_after = estimate_fundamental_hz(x1, sr)
    f0_shift_ratio = round(f0_after / max(1.0, f0_before), 3) if f0_before > 0 else 1.0
    if f0_before > 0 and f0_after > 0:
        pitch_shift_st = round(12.0 * math.log2(f0_after / f0_before), 3)
    else:
        pitch_shift_st = 0.0

    c_before = compute_spectral_centroid_hz(x0, sr)
    c_after = compute_spectral_centroid_hz(x1, sr)
    c_ratio = round(c_after / max(1e-6, c_before), 4) if c_before > 0 else 1.0

    rms_before = float(np.sqrt(np.mean(x0 ** 2))) if x0.size else 0.0
    rms_after = float(np.sqrt(np.mean(x1 ** 2))) if x1.size else 0.0
    rms_delta_db = round(20.0 * math.log10((rms_after + 1e-12) / (rms_before + 1e-12)), 3)

    clipping_ratio = round(float(np.mean(np.abs(x1) >= 0.999)) if x1.size else 0.0, 6)

    emb_before = extract_speaker_embedding(x0, sr)
    emb_after = extract_speaker_embedding(x1, sr)
    speaker_cosine = round(float(np.dot(emb_before, emb_after)), 4)

    return {
        "f0_before_hz": f0_before,
        "f0_after_hz": f0_after,
        "f0_shift_ratio": f0_shift_ratio,
        "pitch_shift_semitones": pitch_shift_st,
        "requested_pitch_semitones": round(float(requested_pitch_semitones), 3) if requested_pitch_semitones is not None else None,
        "mcadams_alpha": round(float(mcadams_alpha), 4) if mcadams_alpha is not None else None,
        "spectral_centroid_before_hz": c_before,
        "spectral_centroid_after_hz": c_after,
        "spectral_centroid_ratio": c_ratio,
        "rms_delta_db": rms_delta_db,
        "clipping_ratio": clipping_ratio,
        "speaker_reid_cosine_similarity": speaker_cosine,
    }


def _choose_stft_size(n_samples: int, max_nfft: int = 1024) -> int:
    target = min(max_nfft, max(64, n_samples // 2))
    nfft = 64
    while (nfft << 1) <= target:
        nfft <<= 1
    return nfft


def _phase_vocoder_time_stretch(samples: np.ndarray, rate: float) -> np.ndarray:
    """Pure-NumPy STFT phase vocoder with phase unwrapping & Laroche-Dolson identity phase locking.

    Stretches duration by factor `rate` (>1 lengthens, <1 shortens) while preserving pitch.
    """
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    n_in = x.size
    if n_in < 128 or abs(rate - 1.0) < 1e-6:
        return x.copy()

    nfft = _choose_stft_size(n_in, max_nfft=1024)
    hop = max(16, nfft // 4)
    win = np.hanning(nfft).astype(np.float64)
    pad_len = nfft
    padded = np.pad(x, (pad_len, pad_len), mode="constant")

    n_frames = 1 + max(0, (padded.size - nfft) // hop)
    if n_frames < 2:
        return x.copy()

    # Vectorized analysis STFT
    frame_starts = np.arange(n_frames) * hop
    idx = frame_starts[:, None] + np.arange(nfft)[None, :]
    frames = padded[idx] * win[None, :]
    spec = np.fft.rfft(frames, axis=1)
    mag = np.abs(spec)
    phase = np.angle(spec)
    n_bins = spec.shape[1]

    # Expected phase advance per hop for each bin
    omega_hop = (2.0 * np.pi * hop / float(nfft)) * np.arange(n_bins, dtype=np.float64)
    target_n_out = max(n_in // 4, int(round(n_in * rate)))
    # Align synthesis window center to analysis window center so speech timestamps have ~0 ms drift at any rate.
    start_out = int(round(rate * (pad_len - 0.5 * nfft) + 0.5 * nfft))
    out_frames = max(2, int(math.ceil((start_out + target_n_out + nfft) / float(hop))))

    sum_phase = phase[0].copy()
    bin_indices = np.arange(n_bins, dtype=np.int64)
    synth_spec = np.empty((out_frames, n_bins), dtype=np.complex128)
    max_pos = float(n_frames - 1) - 1e-6

    for m in range(out_frames):
        pos = min(max(0.0, m / rate), max_pos)
        i0 = int(pos)
        i1 = min(i0 + 1, n_frames - 1)
        frac = pos - i0

        mag_m = (1.0 - frac) * mag[i0] + frac * mag[i1]
        if m == 0:
            synth_phase = sum_phase
        else:
            ph0 = phase[i0]
            dphi = phase[i1] - ph0 - omega_hop
            dphi = (dphi + np.pi) % (2.0 * np.pi) - np.pi
            inst_advance = omega_hop + dphi

            # Laroche & Dolson identity phase locking around spectral magnitude peaks
            if n_bins >= 4:
                inner = (mag_m[1:-1] >= mag_m[:-2]) & (mag_m[1:-1] >= mag_m[2:])
                peaks = np.flatnonzero(inner) + 1
            else:
                peaks = np.empty(0, dtype=np.int64)

            if peaks.size == 0:
                sum_phase += inst_advance
                synth_phase = sum_phase
            else:
                sum_phase[peaks] += inst_advance[peaks]
                if peaks.size == 1:
                    nearest_peak = np.full(n_bins, peaks[0], dtype=np.int64)
                else:
                    boundaries = (peaks[:-1] + peaks[1:]) // 2
                    region = np.searchsorted(boundaries, bin_indices, side="left")
                    nearest_peak = peaks[region]
                synth_phase = sum_phase[nearest_peak] + (ph0 - ph0[nearest_peak])
                # Keep non-peak accumulator synchronized so future newly-formed peaks stay smooth
                sum_phase = synth_phase.copy()

        synth_spec[m] = mag_m * np.exp(1j * synth_phase)

    synth_frames = np.fft.irfft(synth_spec, n=nfft, axis=1) * win[None, :]
    out_buf_len = (out_frames - 1) * hop + nfft
    out_buf = np.zeros(out_buf_len, dtype=np.float64)
    win_sq = win * win
    norm_buf = np.zeros(out_buf_len, dtype=np.float64)
    for m in range(out_frames):
        s0 = m * hop
        out_buf[s0 : s0 + nfft] += synth_frames[m]
        norm_buf[s0 : s0 + nfft] += win_sq

    valid = norm_buf > 1e-8
    out_buf[valid] /= norm_buf[valid]
    trimmed = out_buf[start_out : start_out + target_n_out]
    if trimmed.size < target_n_out:
        trimmed = np.pad(trimmed, (0, target_n_out - trimmed.size))
    return trimmed


def _apply_cepstral_formant_warp(samples: np.ndarray, sr: int, mcadams_alpha: float) -> np.ndarray:
    """Warp the smooth cepstral vocal-tract spectral envelope while preserving harmonic phase."""
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    n_in = x.size
    if n_in < 128 or abs(mcadams_alpha - 1.0) < 1e-6:
        return x.copy()

    nfft = _choose_stft_size(n_in, max_nfft=1024)
    hop = max(16, nfft // 4)
    win = np.hanning(nfft).astype(np.float64)
    pad_len = nfft
    padded = np.pad(x, (pad_len, pad_len), mode="constant")

    n_frames = 1 + max(0, (padded.size - nfft) // hop)
    if n_frames < 1:
        return x.copy()

    frame_starts = np.arange(n_frames) * hop
    idx = frame_starts[:, None] + np.arange(nfft)[None, :]
    frames = padded[idx] * win[None, :]
    spec = np.fft.rfft(frames, axis=1)
    mag = np.abs(spec)
    n_bins = spec.shape[1]

    # Low-order real cepstrum liftering extracts smooth formant envelope
    log_mag = np.log(np.maximum(mag, 1e-8))
    cep = np.fft.irfft(log_mag, n=nfft, axis=1)
    lifter_order = max(12, min(n_bins // 4, int(sr / 600)))
    taper = max(2, lifter_order // 4)
    lifter = np.zeros(nfft, dtype=np.float64)
    lifter[0] = 1.0
    lifter[1 : lifter_order + 1] = 1.0
    lifter[nfft - lifter_order :] = 1.0
    # Smooth cosine edge prevents Gibbs ringing in the spectral envelope
    fade_idx = np.arange(taper, dtype=np.float64)
    fade_curve = 0.5 * (1.0 + np.cos(np.pi * (fade_idx + 1.0) / float(taper + 1)))
    lo_start = max(1, lifter_order - taper + 1)
    lifter[lo_start : lo_start + fade_curve.size] *= fade_curve[: min(fade_curve.size, lifter_order + 1 - lo_start)]
    hi_end = nfft - lo_start + 1
    lifter[hi_end - fade_curve.size : hi_end] *= fade_curve[::-1][: fade_curve.size]

    env = np.fft.rfft(cep * lifter[None, :], n=nfft, axis=1).real

    # McAdams power-law frequency warp on the smooth spectral envelope:
    # forward map f_out = f_in ** alpha requires gather index src_f = f_out ** (1 / alpha)
    # so alpha < 1 raises formant frequencies and alpha > 1 lowers them.
    alpha = float(mcadams_alpha)
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"mcadams_alpha must be a finite positive number, got {mcadams_alpha!r}.")
    norm_f = np.linspace(0.0, 1.0, n_bins, dtype=np.float64)
    src_f = np.clip(np.power(norm_f, 1.0 / alpha), 0.0, 1.0) * float(n_bins - 1)
    lo = np.floor(src_f).astype(np.int64)
    hi = np.minimum(lo + 1, n_bins - 1)
    frac = (src_f - lo)[None, :]
    env_warped = (1.0 - frac) * env[:, lo] + frac * env[:, hi]

    # Clamp envelope gain delta to +/- 18 dB so quiet high-freq noise never explodes
    gain_delta = np.clip(env_warped - env, -2.07, 2.07)
    warped_spec = spec * np.exp(gain_delta)

    synth_frames = np.fft.irfft(warped_spec, n=nfft, axis=1) * win[None, :]
    out_buf_len = (n_frames - 1) * hop + nfft
    out_buf = np.zeros(out_buf_len, dtype=np.float64)
    win_sq = win * win
    norm_buf = np.zeros(out_buf_len, dtype=np.float64)
    for m in range(n_frames):
        s0 = m * hop
        out_buf[s0 : s0 + nfft] += synth_frames[m]
        norm_buf[s0 : s0 + nfft] += win_sq

    valid = norm_buf > 1e-8
    out_buf[valid] /= norm_buf[valid]
    trimmed = out_buf[pad_len : pad_len + n_in]
    if trimmed.size < n_in:
        trimmed = np.pad(trimmed, (0, n_in - trimmed.size))
    return trimmed


def voiceprivacy_anonymize(
    samples: np.ndarray,
    sr: int,
    pitch_semitones: float = 3.5,
    mcadams_alpha: float = 0.93,
) -> np.ndarray:
    """Apply phase-locked STFT phase-vocoder pitch shift + cepstral McAdams formant warping."""
    if not math.isfinite(float(pitch_semitones)):
        raise ValueError(f"pitch_semitones must be finite, got {pitch_semitones!r}.")
    if not math.isfinite(float(mcadams_alpha)) or float(mcadams_alpha) <= 0.0:
        raise ValueError(f"mcadams_alpha must be a finite positive number, got {mcadams_alpha!r}.")
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    if x.size < 128:
        return x.copy()
    if abs(pitch_semitones) < 1e-6 and abs(mcadams_alpha - 1.0) < 1e-6:
        return np.clip(x, -0.99, 0.99)

    y = x
    if abs(pitch_semitones) >= 1e-6:
        pitch_ratio = math.pow(2.0, float(pitch_semitones) / 12.0)
        y_tsm = _phase_vocoder_time_stretch(y, pitch_ratio)
        frac = Fraction(1.0 / pitch_ratio).limit_denominator(200)
        y = signal.resample_poly(y_tsm, frac.numerator, frac.denominator)
        if y.size > x.size:
            y = y[: x.size]
        elif y.size < x.size:
            y = np.pad(y, (0, x.size - y.size))

    if abs(mcadams_alpha - 1.0) >= 1e-6:
        y = _apply_cepstral_formant_warp(y, sr, float(mcadams_alpha))

    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    # Match input RMS loudness while strictly preventing digital clipping (clipping_ratio == 0.0)
    in_rms = float(np.sqrt(np.mean(x ** 2)))
    out_rms = float(np.sqrt(np.mean(y ** 2)))
    if in_rms > 1e-9 and out_rms > 1e-9:
        y = y * (in_rms / out_rms)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.98:
        y = y * (0.98 / peak)
    return y


def _expand_and_merge_spans(
    spans: list[tuple[float, float]],
    sr: int,
    n_samples: int,
    pad_ms: float = 50.0,
) -> tuple[list[tuple[int, int]], int]:
    """Expand spans by `pad_ms` on both edges and merge overlapping windows.

    Returns `(merged_sample_intervals, original_valid_span_count)`.
    """
    pad_val = float(pad_ms)
    if not math.isfinite(pad_val) or pad_val < 0.0:
        raise ValueError(f"pad_ms must be a finite non-negative number, got {pad_ms!r}.")
    pad_sec = pad_val / 1000.0
    expanded: list[tuple[int, int]] = []
    valid_count = 0
    for t0, t1 in spans:
        tf0 = float(t0)
        tf1 = float(t1)
        if not (math.isfinite(tf0) and math.isfinite(tf1)):
            raise ValueError(f"Span timestamps must be finite, got ({t0!r}, {t1!r}).")
        raw_i0 = max(0, int(round(tf0 * sr)))
        raw_i1 = min(n_samples, int(round(tf1 * sr)))
        if raw_i1 <= raw_i0:
            continue
        valid_count += 1
        i0 = max(0, int(round((tf0 - pad_sec) * sr)))
        i1 = min(n_samples, int(round((tf1 + pad_sec) * sr)))
        if i1 > i0:
            expanded.append((i0, i1))
    if not expanded:
        return [], 0
    expanded.sort()
    merged: list[tuple[int, int]] = [expanded[0]]
    for i0, i1 in expanded[1:]:
        prev0, prev1 = merged[-1]
        if i0 <= prev1:
            merged[-1] = (prev0, max(prev1, i1))
        else:
            merged.append((i0, i1))
    return merged, valid_count


def bleep_time_spans(
    samples: np.ndarray,
    sr: int,
    spans: list[tuple[float, float]],
    tone_hz: float = 1000.0,
    *,
    pad_ms: float = 50.0,
    redact_mode: str = "bleep",
) -> tuple[np.ndarray, int]:
    """Replace padded `[t_start, t_end]` spans with a pure 1000 Hz tone (`bleep`) or silence (`mute`)."""
    mode = str(redact_mode).strip().lower()
    if mode not in ("bleep", "mute"):
        raise ValueError(f"Unsupported redact_mode: {redact_mode!r} (expected 'bleep' or 'mute').")

    out = np.asarray(samples, dtype=np.float64).copy()
    merged, valid_count = _expand_and_merge_spans(spans, sr, out.size, pad_ms=pad_ms)
    fade_n = max(1, int(0.005 * sr))
    taper_n = max(1, int(0.002 * sr))

    for i0, i1 in merged:
        length = i1 - i0
        if mode == "mute":
            out[i0:i1] = 0.0
            # Tiny raised-cosine click-suppression taper OUTSIDE the muted span so interior RMS stays strictly 0.0
            if i0 > 0:
                l_len = min(taper_n, i0)
                ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, l_len)))
                out[i0 - l_len : i0] *= ramp
            if i1 < out.size:
                r_len = min(taper_n, out.size - i1)
                ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, r_len)))
                out[i1 : i1 + r_len] *= ramp
        else:
            t_vec = np.arange(length, dtype=np.float64) / float(sr)
            tone = 0.35 * np.sin(2.0 * np.pi * float(tone_hz) * t_vec)
            if length > 2 * fade_n:
                ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n)))
                tone[:fade_n] *= ramp
                tone[-fade_n:] *= ramp[::-1]
            out[i0:i1] = tone
    return out, valid_count


def verify_redaction_remnants(
    processed: np.ndarray,
    sr: int,
    spans: list[tuple[float, float]],
    *,
    redact_mode: str = "bleep",
    tone_hz: float = 1000.0,
    pad_ms: float = 50.0,
    mute_rms_threshold: float = 1e-4,
    bleep_purity_threshold: float = 0.97,
) -> dict[str, Any]:
    """Post-redaction VAD remnant audit verifying zero speech bleed inside every redacted window."""
    mode = str(redact_mode).strip().lower()
    if mode not in ("bleep", "mute"):
        raise ValueError(f"Unsupported redact_mode: {redact_mode!r} (expected 'bleep' or 'mute').")
    arr = np.asarray(processed, dtype=np.float64).reshape(-1)
    merged, _ = _expand_and_merge_spans(spans, sr, arr.size, pad_ms=pad_ms)
    fade_n = max(1, int(0.005 * sr))

    windows: list[dict[str, Any]] = []
    max_rms = 0.0
    max_leak = 0.0
    min_purity = 1.0

    for i0, i1 in merged:
        seg = arr[i0:i1]
        rms = float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0
        max_rms = max(max_rms, rms)
        if mode == "mute":
            # Measure active speech-energy ratio (fraction of 10ms frames, incl. tail frame, above RMS threshold)
            frame_sz = max(1, int(0.01 * sr))
            starts = range(0, seg.size, frame_sz) if seg.size > 0 else range(0, 1)
            n_f = 0
            active_f = 0
            for s0 in starts:
                sub = seg[s0 : s0 + frame_sz]
                n_f += 1
                if sub.size and float(np.sqrt(np.mean(sub ** 2))) > mute_rms_threshold:
                    active_f += 1
            leak_ratio = active_f / float(max(1, n_f))
            max_leak = max(max_leak, leak_ratio)
            windows.append(
                {
                    "start_sec": round(i0 / float(sr), 3),
                    "end_sec": round(i1 / float(sr), 3),
                    "rms": round(rms, 6),
                    "speech_activity_ratio": round(leak_ratio, 6),
                    "tone_purity_ratio": None,
                    "clean": bool(rms <= mute_rms_threshold and leak_ratio == 0.0),
                }
            )
        else:
            # Inspect the steady un-faded interior whenever bleep_time_spans applied raised-cosine edge fades
            core = seg[fade_n:-fade_n] if seg.size > 2 * fade_n + 16 else seg
            core_energy = float(np.sum(core ** 2))
            if core.size == 0 or core_energy <= 1e-12:
                purity = 0.0
                leak_ratio = 0.0
            elif core.size >= 64 and (2.0 * float(sr) / float(core.size)) <= 40.0:
                # Hann main-lobe half-width fits comfortably inside +/- 50 Hz around tone_hz
                win = np.hanning(core.size)
                nfft = max(256, 1 << (core.size - 1).bit_length())
                spec = np.fft.rfft(core * win, n=nfft)
                power = np.abs(spec) ** 2
                freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sr))
                total_p = float(np.sum(power)) + 1e-18
                tone_mask = np.abs(freqs - float(tone_hz)) <= 50.0
                tone_p = float(np.sum(power[tone_mask]))
                speech_band_mask = (freqs >= 100.0) & (freqs <= 4000.0) & (~tone_mask)
                speech_leak_p = float(np.sum(power[speech_band_mask]))
                purity = tone_p / total_p
                leak_ratio = speech_leak_p / total_p
            else:
                # Short/high-SR windows: exact least-squares sinusoidal projection avoids FFT lobe leakage
                t_vec = np.arange(core.size, dtype=np.float64) / float(sr)
                ref = np.sin(2.0 * np.pi * float(tone_hz) * t_vec)
                ref_c = np.cos(2.0 * np.pi * float(tone_hz) * t_vec)
                basis = np.column_stack([ref, ref_c])
                coef, _, _, _ = np.linalg.lstsq(basis, core, rcond=None)
                resid = core - basis @ coef
                total_p = core_energy + 1e-18
                leak_ratio = float(np.sum(resid ** 2)) / total_p
                purity = max(0.0, 1.0 - leak_ratio)
            min_purity = min(min_purity, purity)
            max_leak = max(max_leak, leak_ratio)
            windows.append(
                {
                    "start_sec": round(i0 / float(sr), 3),
                    "end_sec": round(i1 / float(sr), 3),
                    "rms": round(rms, 6),
                    "speech_activity_ratio": round(leak_ratio, 6),
                    "tone_purity_ratio": round(purity, 6),
                    "clean": bool(purity >= bleep_purity_threshold and leak_ratio <= (1.0 - bleep_purity_threshold)),
                }
            )

    return {
        "redact_mode": mode,
        "pad_ms": float(pad_ms),
        "windows_checked": len(windows),
        "all_windows_clean": all(w["clean"] for w in windows),
        "max_residual_rms": round(max_rms, 6),
        "max_speech_bandleak_ratio": round(max_leak, 6),
        "min_tone_purity_ratio": round(min_purity, 6) if (mode == "bleep" and windows) else None,
        "windows": windows,
    }


def _tokenize_for_wer(text: str) -> list[str]:
    return [tok for tok in re.findall(r"[\w\u0900-\u097f\u0c80-\u0cff]+", text.casefold()) if tok]


def _levenshtein_distance(ref: list[str], hyp: list[str]) -> int:
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, start=1):
        curr = [i] + [0] * len(hyp)
        for j, h_tok in enumerate(hyp, start=1):
            cost = 0 if r_tok == h_tok else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def evaluate_anonymization_intelligibility(
    raw_audio_bytes: bytes,
    *,
    pitch_semitones: float = 4.0,
    mcadams_alpha: float = 0.93,
    language: str | None = "en",
    models_dir: Path | None = None,
    model_name: str | None = None,
    model_dir: Path | str | None = None,
    initial_prompt: Any = _UNSET,
    clinical_terms: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Measure Whisper token retention & WER proxy before vs after VoicePrivacy anonymization (read-only)."""
    samples, sr, audio_format = decode_audio_bytes(raw_audio_bytes, target_sr=TARGET_SAMPLE_RATE)
    before_wav = _write_wav(samples, sr)
    asr_before = transcribe_clinical_audio_offline(
        before_wav,
        language=language,
        models_dir=models_dir,
        model_name=model_name,
        model_dir=model_dir,
        initial_prompt=initial_prompt,
    )
    if not asr_before["used_asr"]:
        return {
            "ok": False,
            "reason": "offline_whisper_unavailable",
            "audio_format": audio_format,
        }

    anon_samples = voiceprivacy_anonymize(
        samples,
        sr,
        pitch_semitones=pitch_semitones,
        mcadams_alpha=mcadams_alpha,
    )
    anon_wav = _write_wav(anon_samples, sr)
    asr_after = transcribe_clinical_audio_offline(
        anon_wav,
        language=language,
        models_dir=models_dir,
        model_name=model_name,
        model_dir=model_dir,
        initial_prompt=initial_prompt,
    )

    ref_tokens = _tokenize_for_wer(asr_before["transcript"])
    hyp_tokens = _tokenize_for_wer(asr_after["transcript"])
    dist = _levenshtein_distance(ref_tokens, hyp_tokens)
    wer_proxy = round(dist / float(max(1, len(ref_tokens))), 4) if ref_tokens else 0.0

    ref_counts = Counter(ref_tokens)
    hyp_counts = Counter(hyp_tokens)
    matched = sum((ref_counts & hyp_counts).values())
    token_retention = round(matched / float(max(1, len(ref_tokens))), 4) if ref_tokens else 1.0

    if clinical_terms is not None:
        target_lex = {t.casefold() for t in clinical_terms if t.strip()}
        clin_before = [t for t in ref_tokens if t in target_lex]
    else:
        clin_before = [t for t in ref_tokens if t in _DEFAULT_CLINICAL_LEXICON]
    # Deduplicate preserving order
    seen: set[str] = set()
    clin_unique = [t for t in clin_before if not (t in seen or seen.add(t))]
    hyp_set = set(hyp_tokens)
    clin_retained = [t for t in clin_unique if t in hyp_set]
    clin_lost = [t for t in clin_unique if t not in hyp_set]
    clin_retention = round(len(clin_retained) / float(len(clin_unique)), 4) if clin_unique else None

    acoustics = compute_audio_shift_metrics(
        samples,
        anon_samples,
        sr,
        requested_pitch_semitones=pitch_semitones,
        mcadams_alpha=mcadams_alpha,
    )

    return {
        "ok": True,
        "audio_format": audio_format,
        "sample_rate": sr,
        "duration_sec": round(samples.size / float(sr), 3),
        "engine": asr_before["engine"],
        "transcript_before": asr_before["transcript"],
        "transcript_after": asr_after["transcript"],
        "ref_token_count": len(ref_tokens),
        "hyp_token_count": len(hyp_tokens),
        "edit_distance": dist,
        "wer_proxy": wer_proxy,
        "token_retention_ratio": token_retention,
        "clinical_terms_before": clin_unique,
        "clinical_terms_retained": clin_retained,
        "clinical_terms_lost": clin_lost,
        "clinical_term_retention_ratio": clin_retention,
        "acoustics": acoustics,
    }


_SPOKEN_SEP = r"[-\s,.]+"
_D_LEAD = r"[6-9\u096c-\u096f\u0cec-\u0cef]"
_D_ANY = r"[0-9\u0966-\u096f\u0ce6-\u0cef]"
# Catch spoken Indian mobile numbers with commas/spaces/dashes/periods (e.g. "984, 501, 2345", "98450-12345", "9 8 4 5 0 1 2 3 4 5")
_SPOKEN_PHONE_RE = re.compile(
    rf"(?<!{_D_ANY})(?:\+?91{_SPOKEN_SEP})?(?:"
    rf"{_D_LEAD}{_D_ANY}{{2}}{_SPOKEN_SEP}{_D_ANY}{{3}}{_SPOKEN_SEP}{_D_ANY}{{4}}|"
    rf"{_D_LEAD}{_D_ANY}{{4}}{_SPOKEN_SEP}{_D_ANY}{{5}}|"
    rf"{_D_LEAD}{_D_ANY}(?:{_SPOKEN_SEP}{_D_ANY}{{2}}){{4}}|"
    rf"{_D_LEAD}(?:{_SPOKEN_SEP}{_D_ANY}){{9}}"
    rf")(?!{_D_ANY})"
)
_SPOKEN_PHONE_CUED_RE = re.compile(
    rf"(?i)(\b(?:Phone|Mobile|Tel|Telephone|Call|Contact|Ph|Mob)\b|फोन|मोबाइल|ದೂರವಾಣಿ|ಮೊಬೈಲ್)"
    rf"(\s*[:.,=-]*\s*)((?:{_D_ANY}+(?:{_SPOKEN_SEP}{_D_ANY}+){{1,9}}))"
)


def _redact_cued_spoken_phone(text: str) -> str:
    """Redact noisy Whisper-split digit groups (e.g. 'Phone: 984, 5-01, 2-345' or '984, 501, 235')."""

    def _repl(match: re.Match[str]) -> str:
        raw_digits = re.sub(rf"[^{_D_ANY}]", "", match.group(3))
        if len(raw_digits) >= 7:
            return f"{match.group(1)}{match.group(2)}[PHONE]"
        return match.group(0)

    return _SPOKEN_PHONE_CUED_RE.sub(_repl, text)


_SPOKEN_AADHAAR_RE = re.compile(
    rf"(?<!{_D_ANY})[2-9\u0968-\u096f\u0ce8-\u0cef]{_D_ANY}{{3}}{_SPOKEN_SEP}{_D_ANY}{{4}}{_SPOKEN_SEP}{_D_ANY}{{4}}(?!{_D_ANY})"
)
_SPOKEN_ABHA_RE = re.compile(
    rf"(?<!{_D_ANY}){_D_ANY}{{2}}{_SPOKEN_SEP}{_D_ANY}{{4}}{_SPOKEN_SEP}{_D_ANY}{{4}}{_SPOKEN_SEP}{_D_ANY}{{4}}(?!{_D_ANY})"
)
# Insert sentence break before spoken field headers so "Patient Name: Ramesh Kumar" never swallows "Phone:"
_SPOKEN_FIELD_SPLIT_RE = re.compile(
    r"(?i)(?<=[^\n.:;])\s+\b(Phone|Mobile|Aadhaar|ABHA|Email|Address|PIN|Pincode)\b(?=\s*[,:]|\s+\d)"
)
_SPOKEN_LABEL_COMMA_RE = re.compile(r"(?i)\b(Patient\s+Name|Name|Mobile|Phone|Aadhaar|ABHA)\s*(?:,|\bis\b)\s*")
_AUDIO_NER_LOCK = threading.Lock()
_AUDIO_NER_ENGINE: Any = None


def _sanitize_audio_transcript_with_ner(transcript: str, psn: str, policy: dict[str, Any] | None) -> str:
    """Sanitize spoken ASR transcript with A15 firewall, trilingual sanitizer, spoken ID regex, DIRI & offline ONNX NER."""
    global _AUDIO_NER_ENGINE
    if _AUDIO_NER_ENGINE is None:
        with _AUDIO_NER_LOCK:
            if _AUDIO_NER_ENGINE is None:
                from src.indic.ner_onnx import IndicNEREngine

                _AUDIO_NER_ENGINE = IndicNEREngine()

    fw = scan_and_neutralize_text(transcript)
    normalized_spoken = _SPOKEN_FIELD_SPLIT_RE.sub(r". \1", fw.sanitized_text)
    normalized_spoken = _SPOKEN_LABEL_COMMA_RE.sub(r"\1: ", normalized_spoken)
    # Redact Whisper comma/space-grouped spoken ABHA, Aadhaar, and mobile numbers BEFORE & AFTER sanitize_text_doc
    normalized_spoken = _SPOKEN_ABHA_RE.sub("[ABHA]", normalized_spoken)
    normalized_spoken = _SPOKEN_AADHAAR_RE.sub("[AADHAAR]", normalized_spoken)
    normalized_spoken = _SPOKEN_PHONE_RE.sub("[PHONE]", normalized_spoken)
    normalized_spoken = _redact_cued_spoken_phone(normalized_spoken)
    cleaned_tr, _, _, _ = sanitize_text_doc(
        normalized_spoken, "audio_transcript.txt", psn, lambda _k: 60, policy or {}
    )
    cleaned_tr = _SPOKEN_ABHA_RE.sub("[ABHA]", cleaned_tr)
    cleaned_tr = _SPOKEN_AADHAAR_RE.sub("[AADHAAR]", cleaned_tr)
    cleaned_tr = _SPOKEN_PHONE_RE.sub("[PHONE]", cleaned_tr)
    cleaned_tr = _redact_cued_spoken_phone(cleaned_tr)
    # Catch unlabeled spoken names/phones/addresses produced by Whisper punctuation
    ner_spans = _AUDIO_NER_ENGINE.detect_spans(cleaned_tr, use_onnx=True)
    if ner_spans:
        accepted = []
        for sp in ner_spans:
            if accepted and sp.start < accepted[-1].end:
                continue
            accepted.append(sp)
        buf = cleaned_tr
        for sp in sorted(accepted, key=lambda s: s.start, reverse=True):
            buf = buf[: sp.start] + f"[{sp.kind}]" + buf[sp.end :]
        cleaned_tr = buf
    # Also abstract spoken indirect PII (DIRI)
    cleaned_tr = compute_diri_uniqueness(cleaned_tr).sanitized_text
    return cleaned_tr


def sanitize_clinical_audio(
    wav_bytes: bytes,
    psn: str,
    *,
    transcript: str = "",
    word_timestamps: list[dict[str, Any]] | None = None,
    bleep_spans: list[tuple[float, float]] | None = None,
    enable_voiceprivacy: bool = True,
    pitch_semitones: float = 4.0,
    mcadams_alpha: float = 0.93,
    auto_transcribe: bool = True,
    asr_language: str | None = None,
    policy: dict[str, Any] | None = None,
    pad_ms: float = 50.0,
    redact_mode: str = "bleep",
    model_name: str | None = None,
    model_dir: Path | str | None = None,
    initial_prompt: Any = _UNSET,
) -> dict[str, Any]:
    """Run full offline clinical audio sanitization: multi-format decode + Whisper ASR + PII bleep/mute + VoicePrivacy + C2PA."""
    mode = str(redact_mode).strip().lower()
    if mode not in ("bleep", "mute"):
        raise ValueError(f"Unsupported redact_mode: {redact_mode!r} (expected 'bleep' or 'mute').")
    if not math.isfinite(float(pad_ms)) or float(pad_ms) < 0.0:
        raise ValueError(f"pad_ms must be a finite non-negative number, got {pad_ms!r}.")

    samples, sr, audio_format = decode_audio_bytes(wav_bytes, target_sr=None)
    duration_sec = round(samples.size / float(sr), 3)

    spans_to_bleep: list[tuple[float, float]] = list(bleep_spans or [])
    asr_info: dict[str, Any] = {
        "used_asr": False,
        "engine": "caller_supplied_transcript" if transcript else "skipped",
        "detected_language": asr_language,
        "language_probability": 1.0 if transcript else 0.0,
        "words_transcribed": len(word_timestamps or []),
    }

    if not transcript and auto_transcribe:
        asr_res = transcribe_clinical_audio_offline(
            wav_bytes,
            language=asr_language,
            model_name=model_name,
            model_dir=model_dir,
            initial_prompt=initial_prompt,
        )
        asr_info = {
            "used_asr": bool(asr_res["used_asr"]),
            "engine": asr_res["engine"],
            "detected_language": asr_res["detected_language"],
            "language_probability": asr_res["language_probability"],
            "words_transcribed": len(asr_res["word_timestamps"]),
        }
        if asr_res["used_asr"] and asr_res["transcript"]:
            transcript = asr_res["transcript"]
            if not word_timestamps:
                word_timestamps = asr_res["word_timestamps"]

    sanitized_transcript = transcript
    pii_words_redacted: list[str] = []

    if transcript:
        cleaned_tr = _sanitize_audio_transcript_with_ner(transcript, psn, policy)
        sanitized_transcript = cleaned_tr
        # Align word timestamps using word boundaries so short PII names (e.g. "Ram")
        # are NEVER missed due to clinical substrings (e.g. "milligram", "diagram")!
        if word_timestamps:
            cleaned_lower = cleaned_tr.casefold()
            cleaned_digits_only = re.sub(r"\D+", "", cleaned_tr)
            for wt in word_timestamps:
                raw_word = str(wt.get("word") or "").strip()
                word = raw_word.strip(".,!?;:\"'()[]{}")
                if not word:
                    continue
                word_pat = re.compile(rf"(?<!\w){re.escape(word.casefold())}(?!\w)")
                missing_in_clean = not bool(word_pat.search(cleaned_lower))
                # Also catch multi-digit phone/ID chunks broken up by Whisper punctuation (e.g. "98450-12345")
                if not missing_in_clean:
                    word_digits = re.sub(r"\D+", "", word)
                    if len(word_digits) >= 4 and word_digits not in cleaned_digits_only:
                        missing_in_clean = True
                if missing_in_clean:
                    t0 = float(wt.get("start", 0.0))
                    t1 = float(wt.get("end", t0 + 0.25))
                    spans_to_bleep.append((t0, t1))
                    pii_words_redacted.append("[REDACTED_TOKEN]")

    # Apply VoicePrivacy speaker anonymization first, then padded PII bleep/mute
    actions: list[str] = []
    if asr_info["used_asr"]:
        actions.append("oathward.audio.offline_whisper_asr_transcription")
    vp_processed = np.asarray(samples, dtype=np.float64).copy()
    if enable_voiceprivacy:
        vp_processed = voiceprivacy_anonymize(
            vp_processed, sr, pitch_semitones=pitch_semitones, mcadams_alpha=mcadams_alpha
        )
        actions.append("oathward.audio.voiceprivacy_phase_vocoder_formant_warp")

    # Measure VoicePrivacy acoustic shift cleanly BEFORE bleep/mute energy replacement
    vp_metrics = compute_audio_shift_metrics(
        samples,
        vp_processed,
        sr,
        requested_pitch_semitones=pitch_semitones if enable_voiceprivacy else 0.0,
        mcadams_alpha=mcadams_alpha if enable_voiceprivacy else 1.0,
    )

    processed, bleep_count = bleep_time_spans(
        vp_processed, sr, spans_to_bleep, pad_ms=pad_ms, redact_mode=mode
    )
    if bleep_count > 0:
        actions.append(f"oathward.audio.word_level_pii_{mode}")

    final_clipping = round(float(np.mean(np.abs(processed) >= 0.999)) if processed.size else 0.0, 6)
    vp_metrics["clipping_ratio"] = max(vp_metrics["clipping_ratio"], final_clipping)

    remnant_check = verify_redaction_remnants(
        processed, sr, spans_to_bleep, redact_mode=mode, pad_ms=pad_ms
    )

    f0_before = vp_metrics["f0_before_hz"]
    f0_after = vp_metrics["f0_after_hz"]
    speaker_cosine = vp_metrics["speaker_reid_cosine_similarity"]

    sanitized_wav = _write_wav(processed, sr)
    manifest = create_media_provenance_manifest(
        asset_type="audio/wav",
        raw_bytes=wav_bytes,
        sanitized_bytes=sanitized_wav,
        actions_applied=actions or ["oathward.audio.inspected_clean"],
        psn=psn,
        extra_assertions={
            "audio_format_in": audio_format,
            "asr_engine": asr_info["engine"],
            "redact_mode": mode,
            "pad_ms": float(pad_ms),
            "bleeped_spans": bleep_count,
            "vad_remnants_clean": remnant_check["all_windows_clean"],
            "voiceprivacy_enabled": enable_voiceprivacy,
            "speaker_reid_cosine_similarity": speaker_cosine,
            "pitch_shift_semitones": vp_metrics["pitch_shift_semitones"],
        },
    )

    return {
        "sanitized_wav_bytes": sanitized_wav,
        "audio_format": audio_format,
        "sample_rate": sr,
        "duration_sec": duration_sec,
        "redact_mode": mode,
        "pad_ms": float(pad_ms),
        "asr": asr_info,
        "bleeped_spans_count": bleep_count,
        "sanitized_transcript": sanitized_transcript,
        "pii_words_redacted_count": len(pii_words_redacted),
        "vad_remnant_check": remnant_check,
        "voiceprivacy": {
            "enabled": enable_voiceprivacy,
            "method": "phase_vocoder_cepstral_formant_warp" if enable_voiceprivacy else "disabled",
            **vp_metrics,
            "speaker_anonymized": bool(
                enable_voiceprivacy and (speaker_cosine < 0.96 or abs(f0_after - f0_before) >= 15.0)
            ),
        },
        "provenance_manifest": manifest,
    }
