"""Движок обработки голоса.

Цепочка для каждого файла:
  1. декодирование (любой формат, включая видео) → моно 48 кГц;
  2. восстановление клиппинга (только если он найден) и срез гула ниже 70 Гц;
     щелчки и причмокивания рта: поиск острых всплесков и дорисовка звука на их
     месте по соседним участкам (LSAR);
  3. анализ: уровень шума, отношение сигнал/шум, профиль шума во времени,
     тональный баланс голоса, уровень шипящих;
  4. один проход STFT: шумоподавление (Wiener с решением по направлению,
     мягкий «пол» — шум приглушается, а не вырезается), де-эссер, корректирующий EQ;
  5. выравнивание громкости фраз и мягкая компрессия (вдохи не подтягиваются),
     затем вдохи опускаются до уровня шума комнаты, паузы слегка приглушаются;
  6. нормализация по EBU R128 / ITU-R BS.1770 до целевых LUFS
     с true-peak лимитером (4× передискретизация);
  7. запись: стерео (две одинаковые дорожки), чтобы голос был по центру.

Весь DSP — numpy/scipy; ffmpeg используется только для чтения и записи файлов.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage, signal
from scipy.linalg import solve, solve_toeplitz

SR = 48000
N_FFT = 2048
HOP = N_FFT // 4
F_BINS = N_FFT // 2 + 1
FREQS = np.fft.rfftfreq(N_FFT, 1 / SR)
STEREO_OFFSET_DB = 10 * np.log10(2)  # двойное моно в стерео громче моно на 3.01 LU

OUT_DIR_NAME = "Готово"
OUT_SUFFIX = "_clean"

PRESETS = {
    "video": {"label": "Видео · −14 LUFS", "hint": "YouTube, Instagram Reels, TikTok, VK, Telegram",
              "lufs": -14.0, "tp": -1.0},
    "podcast": {"label": "Подкаст · −16 LUFS", "hint": "Apple Podcasts, Яндекс Музыка, аудиоподкасты",
                "lufs": -16.0, "tp": -1.0},
}
FORMATS = {
    "wav": {"label": "WAV 24 бит", "hint": "48 кГц / 24 бит — лучший вариант для монтажа", "ext": ".wav"},
    "mp3": {"label": "MP3 320", "hint": "MP3 320 кбит/с — компактно, для телефона", "ext": ".mp3"},
    "m4a": {"label": "AAC (.m4a)", "hint": "AAC 256 кбит/с — компактно, хорошо для iPhone", "ext": ".m4a"},
}

AUDIO_EXTS = {
    ".wav", ".wave", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus",
    ".aif", ".aiff", ".aifc", ".caf", ".wma", ".amr", ".3gp", ".webm",
    ".mp4", ".mov", ".m4v", ".mkv", ".avi", ".mts",
}

# ITU-R BS.1770: K-фильтр для 48 кГц (полка + RLB high-pass)
K_SOS = np.array([
    [1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
    [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621],
])

# Ориентир тонального баланса: стандартный спектр речи ANSI S3.5 (дБ/Гц, 1/3 октавы)
# плюс «эфирная» поправка — чуть меньше гула, чуть больше разборчивости и воздуха.
EQ_BANDS = np.array([100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250,
                     1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500], float)
_SPEECH_SPECTRUM = np.array([28.0, 30.5, 32.41, 34.48, 34.75, 33.98, 34.59, 34.27, 32.06, 28.30,
                             25.01, 23.00, 20.15, 17.32, 13.18, 11.55, 9.33, 5.31, 2.59, 1.13,
                             -1.0, -3.5])
_POLISH = np.array([-3, -2, -1, -0.5, 0, 0, 0, 0, 0, 0, 0, 0,
                    0.5, 1, 1.5, 2, 2, 2, 2, 2, 2, 2], float)
EQ_TARGET = _SPEECH_SPECTRUM + _POLISH


class ProcessingError(Exception):
    """Понятная пользователю ошибка обработки."""


# ───────────────────────────── ввод / вывод ─────────────────────────────

def find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    # Desktop launchers can inherit a smaller PATH than an interactive shell.
    if sys.platform == "darwin":
        return shutil.which(name, path="/opt/homebrew/bin:/usr/local/bin:/opt/local/bin")
    return shutil.which(name, path=os.defpath)


def ffmpeg_install_hint() -> str:
    command = "brew install ffmpeg" if sys.platform == "darwin" else "sudo pacman -S ffmpeg"
    return f"FFmpeg не найден. Выполните в терминале команду {command}"


def is_audio_file(path: str) -> bool:
    name = os.path.basename(path)
    return not name.startswith(".") and os.path.splitext(name)[1].lower() in AUDIO_EXTS


def probe_duration(path: str) -> float | None:
    ffprobe = find_tool("ffprobe")
    if not ffprobe:
        return None
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", path],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
        return float(out) if out and out != "N/A" else None
    except (subprocess.SubprocessError, ValueError, OSError):
        return None


def probe_channels(path: str) -> int | None:
    """Число каналов первой аудиодорожки; None — если ffprobe недоступен."""
    ffprobe = find_tool("ffprobe")
    if not ffprobe:
        return None
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
             "-of", "default=nw=1:nk=1", path],
            capture_output=True, text=True, timeout=20,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    if proc.returncode != 0:
        raise ProcessingError("Файл повреждён или это не аудио/видео")
    lines = proc.stdout.strip().splitlines()
    if not lines:
        raise ProcessingError("В файле нет звуковой дорожки")
    try:
        return int(lines[0])
    except ValueError:
        return None


def decode(path: str, ffmpeg: str) -> np.ndarray:
    """Первая аудиодорожка файла → float32 (N, C), C = 1 или 2, 48 кГц."""
    channels = probe_channels(path)
    # моно оставляем моно (иначе ffmpeg при апмиксе опустит уровень на 3 дБ),
    # многоканальное сводим в стерео
    layout = ["-ac", "2"] if channels is None or channels > 2 else []
    out_ch = 2 if layout else channels
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-i", path,
           "-map", "0:a:0", "-vn", "-sn", "-dn", *layout, "-ar", str(SR),
           "-f", "f32le", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not proc.stdout:
        lines = proc.stderr.decode(errors="replace").strip().splitlines()
        detail = f" ({lines[-1]})" if lines else ""
        raise ProcessingError("Не удалось прочитать звук из файла" + detail)
    data = np.frombuffer(proc.stdout, dtype="<f4")
    n = len(data) // out_ch
    return data[: out_ch * n].reshape(n, out_ch)


def ffmpeg_filter(x: np.ndarray, ffmpeg: str, af: str) -> np.ndarray:
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1",
           "-i", "-", "-af", af, "-f", "f32le", "-"]
    proc = subprocess.run(cmd, input=x.astype("<f4").tobytes(),
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        return x
    y = np.frombuffer(proc.stdout, dtype="<f4").copy()
    if len(y) < len(x):
        y = np.concatenate([y, np.zeros(len(x) - len(y), np.float32)])
    return y[: len(x)]


_AAC_ENCODER: str | None = None


def _aac_encoder(ffmpeg: str) -> str:
    global _AAC_ENCODER
    if sys.platform != "darwin":
        return "aac"
    if _AAC_ENCODER is None:
        # AudioToolbox может быть указан в сборке FFmpeg, но недоступен процессу.
        probe = subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i",
             f"anullsrc=r={SR}:cl=stereo", "-frames:a", "1", "-c:a", "aac_at",
             "-b:a", "256k", "-f", "null", "-"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        _AAC_ENCODER = "aac_at" if probe.returncode == 0 else "aac"
    return _AAC_ENCODER


def encode(y: np.ndarray, out_path: str, fmt: str, ffmpeg: str) -> None:
    if fmt == "m4a":
        codec = ["-c:a", _aac_encoder(ffmpeg), "-b:a", "256k", "-f", "ipod"]
    else:
        codec = {
            "wav": ["-c:a", "pcm_s24le", "-f", "wav"],
            "mp3": ["-c:a", "libmp3lame", "-b:a", "320k", "-f", "mp3"],
        }[fmt]
    tmp = out_path + ".part"
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR),
           "-ac", "2", "-i", "-", *codec, tmp]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    mono = y.astype("<f4", copy=False)
    chunk = 1 << 20
    try:
        for s in range(0, len(mono), chunk):
            part = mono[s:s + chunk]
            proc.stdin.write(np.repeat(part[:, None], 2, axis=1).tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode(errors="replace").strip()
    if proc.wait() != 0:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise ProcessingError("Не удалось сохранить файл" + (f" ({err.splitlines()[-1]})" if err else ""))
    os.replace(tmp, out_path)


# ───────────────────────────── измерения ─────────────────────────────

def sosfilt_chunked(sos: np.ndarray, x: np.ndarray, chunk: int = SR * 25) -> np.ndarray:
    """Каузальный IIR-фильтр кусками: память не растёт с длиной файла."""
    zi = np.zeros((sos.shape[0], 2))
    out = np.empty(len(x), np.float32)
    for s in range(0, len(x), chunk):
        y, zi = signal.sosfilt(sos, x[s:s + chunk].astype(np.float64), zi=zi)
        out[s:s + chunk] = y
    return out


def _subblock_power(x: np.ndarray) -> np.ndarray:
    """K-взвешенная мощность 100-мс блоков, суммированная по каналам."""
    chans = [x] if x.ndim == 1 else [x[:, c] for c in range(x.shape[1])]
    step = SR // 10
    chunk = step * 250  # 25 с — целое число блоков
    total = None
    for ch in chans:
        zi = np.zeros((K_SOS.shape[0], 2))
        parts = []
        for s in range(0, len(ch), chunk):
            z, zi = signal.sosfilt(K_SOS, ch[s:s + chunk].astype(np.float64), zi=zi)
            nb = len(z) // step
            if nb:
                blk = z[: nb * step].reshape(nb, step)
                parts.append(np.einsum("ij,ij->i", blk, blk) / step)
            elif not parts:
                parts.append(np.array([np.mean(z ** 2)]))
        p = np.concatenate(parts) if parts else np.zeros(1)
        total = p if total is None else total + p
    return total


def integrated_loudness(x: np.ndarray) -> float:
    """Интегральная громкость LUFS по ITU-R BS.1770-4 (стробирование −70 / −10 LU)."""
    sub = _subblock_power(x)
    if len(sub) < 4:
        return float(-0.691 + 10 * np.log10(np.mean(sub) + 1e-20))
    blocks = (sub[:-3] + sub[1:-2] + sub[2:-1] + sub[3:]) / 4  # 400 мс, перекрытие 75 %
    lk = -0.691 + 10 * np.log10(blocks + 1e-20)
    gated = blocks[lk > -70]
    if len(gated) == 0:
        return -70.0
    rel = -0.691 + 10 * np.log10(gated.mean()) - 10
    gated = blocks[(lk > -70) & (lk > rel)]
    return float(-0.691 + 10 * np.log10(gated.mean()))


_TP_FIR = signal.firwin(81, 1 / 4, window=("kaiser", 5.0))  # тот же фильтр, что у resample_poly
_TP_CHUNK, _TP_PAD = 1 << 15, 64
_TP_HEADROOM = 10 ** (-4 / 20)  # межсэмпловый пик почти никогда не выше сэмплового на 4 дБ


def _oversampled_peaks(x: np.ndarray, a: int, b: int) -> np.ndarray:
    """|x| после 4× передискретизации, максимум по каждому исходному сэмплу [a, b)."""
    lo, hi = max(0, a - _TP_PAD), min(len(x), b + _TP_PAD)
    up = signal.resample_poly(x[lo:hi].astype(np.float64), 4, 1, window=_TP_FIR)
    up = np.abs(up[: 4 * (hi - lo)]).reshape(-1, 4).max(axis=1)
    return up[a - lo:b - lo]


def true_peak_envelope(x: np.ndarray, skip_below: float = 0.0) -> np.ndarray:
    """Для каждого сэмпла — модуль с учётом межсэмпловых пиков. Куски, где сэмплы
    тише skip_below, не передискретизируются (там пика всё равно нет)."""
    out = np.abs(x).astype(np.float32)
    for a in range(0, len(x), _TP_CHUNK):
        b = min(len(x), a + _TP_CHUNK)
        if out[a:b].max() >= skip_below:
            np.maximum(out[a:b], _oversampled_peaks(x, a, b), out=out[a:b])
    return out


def true_peak_db(x: np.ndarray) -> float:
    chans = [x] if x.ndim == 1 else [x[:, c] for c in range(x.shape[1])]
    peak = 0.0
    for ch in chans:
        sample_peak = max(float(ch.max()), -float(ch.min()))
        for a in range(0, len(ch), _TP_CHUNK):
            b = min(len(ch), a + _TP_CHUNK)
            seg = ch[a:b]
            if max(float(seg.max()), -float(seg.min())) >= sample_peak * _TP_HEADROOM:
                peak = max(peak, float(_oversampled_peaks(ch, a, b).max()), sample_peak)
    return 20 * np.log10(peak + 1e-12)


# ───────────────────────────── подготовка ─────────────────────────────

def pick_mono(st: np.ndarray) -> tuple[np.ndarray, str | None]:
    if st.shape[1] == 1:
        if float(np.max(np.abs(st))) <= 1e-6:
            raise ProcessingError("В файле тишина")
        return st[:, 0].copy(), None
    left, right = st[:, 0], st[:, 1]
    e_l, e_r = float(np.dot(left, left)), float(np.dot(right, right))
    if e_l + e_r <= 1e-9:
        raise ProcessingError("В файле тишина")
    quiet = 10 ** (-12 / 10)
    if e_l < e_r * quiet:
        return right.copy(), "голос только в правом канале — взят он"
    if e_r < e_l * quiet:
        return left.copy(), "голос только в левом канале — взят он"
    corr = float(np.dot(left, right)) / np.sqrt(e_l * e_r)
    if corr > 0.3:
        return (0.5 * (left + right)).astype(np.float32), None
    if corr < -0.5:
        return (0.5 * (left - right)).astype(np.float32), "каналы были в противофазе — исправлено"
    return (left if e_l >= e_r else right).copy(), "каналы сильно различаются — взят более громкий"


def clip_levels(x: np.ndarray) -> tuple[float | None, float | None]:
    """Ищет перегруз по «скоплению» сэмплов у самого пика (отдельно для + и −).
    Возвращает уровни, по которым срезаны вершины, или None."""
    levels = []
    for sign in (1.0, -1.0):
        peak = float(x.max()) if sign > 0 else -float(x.min())
        if peak < 0.05:
            levels.append(None)
            continue
        hi, lo = sign * 0.97 * peak, sign * 0.94 * peak
        if sign > 0:
            top = int(np.count_nonzero(x >= hi))
            below = int(np.count_nonzero(x >= lo)) - top
        else:
            top = int(np.count_nonzero(x <= hi))
            below = int(np.count_nonzero(x <= lo)) - top
        clipped = top > 3 * below and top > 1e-4 * len(x)
        levels.append(0.97 * peak if clipped else None)
    return levels[0], levels[1]


def declip(x: np.ndarray, ffmpeg: str, pos: float | None, neg: float | None) -> np.ndarray:
    # Вершины после перегруза обычно «шумные» (шум, сжатие) — выравниваем их,
    # чтобы adeclip точно нашёл срезанные участки и дорисовал волну.
    x = np.clip(x, -neg if neg else -np.inf, pos if pos else np.inf)
    return ffmpeg_filter(x, ffmpeg, "adeclip")


def highpass(x: np.ndarray, fc: float = 70.0) -> np.ndarray:
    return sosfilt_chunked(signal.butter(4, fc, "highpass", fs=SR, output="sos"), x)


# ───────────────────────────── анализ ─────────────────────────────

AN_HOP = 1024
CHUNK_SEC = 5.0


@dataclass
class Analysis:
    noise_psd: np.ndarray      # (чанки, F) — профиль шума во времени
    chunk_centers: np.ndarray  # центры чанков, сэмплы
    noise_global: np.ndarray   # (F,)
    noise_db: float            # уровень шума, dBFS RMS
    speech_db: float           # уровень громкой речи, dBFS RMS
    snr_db: float
    pauses_ok: bool            # в записи есть паузы, по которым надёжно меряется шум
    ltas: np.ndarray           # усреднённый спектр речи без шума (F,)
    speech_frames: int
    body_ref_db: float         # опорный уровень «тела» голоса для де-эссера
    sib_thr_db: float          # порог де-эссера: выше него «с» считается резким


def _sqrt_hann() -> np.ndarray:
    return np.sqrt(signal.get_window("hann", N_FFT)).astype(np.float32)


def _bins(lo: float, hi: float) -> slice:
    return slice(int(np.searchsorted(FREQS, lo)), int(np.searchsorted(FREQS, hi)))


BODY_BINS = _bins(200, 4000)
SIB_BINS = _bins(5000, 10000)


def analyze(x: np.ndarray) -> Analysis:
    n = len(x)
    nb = n // AN_HOP
    if nb < 4:
        raise ProcessingError("Файл слишком короткий")
    blk = x[: nb * AN_HOP].reshape(nb, AN_HOP)
    eb = np.einsum("ij,ij->i", blk, blk).astype(np.float64) / AN_HOP
    e = 0.5 * (eb[:-1] + eb[1:])  # кадр i = сэмплы [i·hop, i·hop + N_FFT)
    nf = len(e)
    e_db = 10 * np.log10(e + 1e-12)
    valid = e_db > -100  # цифровую тишину не считаем шумом
    if not valid.any():
        raise ProcessingError("В файле тишина")

    speech_db = float(np.percentile(e_db[valid], 95))

    # Тихие кадры ищем локально (окно ~25 с), чтобы следить за меняющимся шумом.
    chunk_frames = int(CHUNK_SEC * SR / AN_HOP)
    n_chunks = max(1, int(np.ceil(nf / chunk_frames)))
    chunk_of = np.minimum(np.arange(nf) // chunk_frames, n_chunks - 1)
    quiet = np.zeros(nf, bool)
    for c in range(n_chunks):
        lo, hi = max(0, (c - 2) * chunk_frames), min(nf, (c + 3) * chunk_frames)
        win_db = e_db[lo:hi][valid[lo:hi]]
        if len(win_db) == 0:
            continue
        # 15-й перцентиль, но не выше «дна» записи: если пауз мало, тихие кадры —
        # это хвосты слов, а не шум, и шум по ним сильно завышается
        p3, p15 = np.percentile(win_db, [3, 15])
        thr = min(p15, p3 + 4)
        f0, f1 = c * chunk_frames, min(nf, (c + 1) * chunk_frames)
        quiet[f0:f1] = valid[f0:f1] & (e_db[f0:f1] <= thr)

    noise_db = float(10 * np.log10(e[quiet].mean() + 1e-12))
    snr_db = speech_db - noise_db
    speech = valid & (e_db > max(noise_db + 10, speech_db - 30))

    win = _sqrt_hann()
    frames = sliding_window_view(x, N_FFT)[::AN_HOP]
    nf = min(nf, len(frames))
    chunk_sum = np.zeros((n_chunks, F_BINS))
    chunk_cnt = np.zeros(n_chunks)
    ltas_sum = np.zeros(F_BINS)
    body = np.zeros(nf)
    sib = np.zeros(nf)
    for s in range(0, nf, 1024):
        e_ = min(nf, s + 1024)
        spec = np.fft.rfft(frames[s:e_] * win, axis=1)
        p = (spec.real ** 2 + spec.imag ** 2).astype(np.float64)
        q, sp, ch = quiet[s:e_], speech[s:e_], chunk_of[s:e_]
        for c in np.unique(ch[q]):
            m = q & (ch == c)
            chunk_sum[c] += p[m].sum(axis=0)
            chunk_cnt[c] += m.sum()
        ltas_sum += p[sp].sum(axis=0)
        body[s:e_] = p[:, BODY_BINS].sum(axis=1)
        sib[s:e_] = p[:, SIB_BINS].sum(axis=1)

    noise_global = chunk_sum.sum(axis=0) / max(chunk_cnt.sum(), 1)
    noise_psd = np.empty((n_chunks, F_BINS))
    for c in range(n_chunks):
        lo, hi = max(0, c - 1), min(n_chunks, c + 2)
        cnt = chunk_cnt[lo:hi].sum()
        noise_psd[c] = chunk_sum[lo:hi].sum(axis=0) / cnt if cnt >= 8 else noise_global
    chunk_centers = (np.arange(n_chunks) * chunk_frames + chunk_frames / 2) * AN_HOP + N_FFT / 2

    speech_n = int(speech[:nf].sum())
    if speech_n:
        raw = ltas_sum / speech_n
        ltas = np.maximum(raw - noise_global, 0.05 * raw)
        body_ref_db = float(np.percentile(10 * np.log10(body[speech[:nf]] + 1e-20), 75))
    else:
        ltas = np.zeros(F_BINS)
        body_ref_db = 0.0
    # Резкими считаем только самые громкие «с» этого голоса (выше 75-го перцентиля
    # на 2 дБ), но порог не ниже «тело − 6 дБ» и не выше уровня тела голоса.
    sib_db = 10 * np.log10(sib + 1e-20)
    is_s = speech[:nf] & (sib > body)
    p75 = float(np.percentile(sib_db[is_s], 75)) if is_s.sum() > 20 else body_ref_db
    sib_thr_db = float(np.clip(p75 + 2, body_ref_db - 6, body_ref_db))

    return Analysis(noise_psd, chunk_centers, noise_global, noise_db, speech_db, snr_db,
                    snr_db > 15, ltas, speech_n, body_ref_db, sib_thr_db)


def design_eq(an: Analysis) -> tuple[np.ndarray, np.ndarray]:
    """Мягкая коррекция тонального баланса к эталону речи: 40 % разницы, не больше ±3 дБ."""
    n = len(EQ_BANDS)
    meas = np.empty(n)
    band_snr = np.empty(n)
    for i, fc in enumerate(EQ_BANDS):
        m = (FREQS >= fc * 2 ** (-1 / 6)) & (FREQS < fc * 2 ** (1 / 6))
        if not m.any():
            m = np.abs(FREQS - fc) == np.abs(FREQS - fc).min()
        meas[i] = 10 * np.log10(an.ltas[m].mean() + 1e-20)
        band_snr[i] = meas[i] - 10 * np.log10(an.noise_global[m].mean() + 1e-20)
    mid = (EQ_BANDS >= 250) & (EQ_BANDS <= 4000)
    diff = (meas - meas[mid].mean()) - (EQ_TARGET - EQ_TARGET[mid].mean())
    corr = -0.4 * diff
    for _ in range(2):
        padded = np.concatenate([corr[:1], corr, corr[-1:]])
        corr = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
    boost_cap = np.full(n, 2.5)
    boost_cap[EQ_BANDS <= 160] = 1.0
    boost_cap[EQ_BANDS >= 10000] = 1.5
    boost_cap[band_snr < 10] = 0.0  # не поднимаем полосы, где в основном шум
    boost_cap[meas - meas[mid].mean() < -45] = 0.0  # и полосы, где голоса просто нет
    corr = np.clip(corr, -3.0, boost_cap)
    corr[EQ_BANDS >= 3500] = np.maximum(corr[EQ_BANDS >= 3500], -1.0)  # резкость — забота де-эссера

    logf = np.log2(np.maximum(FREQS, 1.0))
    g_db = np.interp(logf, np.log2(EQ_BANDS), corr)
    g_db *= np.clip((logf - np.log2(50)) / (np.log2(100) - np.log2(50)), 0, 1)
    g_db *= np.clip((np.log2(20000) - logf) / (np.log2(20000) - np.log2(14000)), 0, 1)
    return (10 ** (g_db / 20)).astype(np.float32), corr


# ───────────────────────────── спектральная обработка ─────────────────────────────

def _noise_at(an: Analysis, centers: np.ndarray) -> np.ndarray:
    cc = an.chunk_centers
    if len(cc) == 1:
        return np.broadcast_to(an.noise_psd[0], (len(centers), F_BINS))
    pos = np.interp(centers, cc, np.arange(len(cc), dtype=float))
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, len(cc) - 1)
    w = (pos - i0)[:, None]
    return an.noise_psd[i0] * (1 - w) + an.noise_psd[i1] * w


def spectral_process(x: np.ndarray, an: Analysis, nr_db: float, eq_lin: np.ndarray,
                     progress=None) -> tuple[np.ndarray, float]:
    """Шумоподавление + де-эссер + EQ за один проход STFT. Возвращает сигнал и долю
    кадров речи, где работал де-эссер."""
    n = len(x)
    win = _sqrt_hann()
    front = N_FFT
    total = n + 2 * N_FFT
    total += (-(total - N_FFT)) % HOP
    xp = np.zeros(total, np.float32)
    xp[front:front + n] = x
    n_frames = (total - N_FFT) // HOP + 1
    out = np.zeros(total, np.float32)
    out_blocks = out.reshape(-1, HOP)
    frames = sliding_window_view(xp, N_FFT)[::HOP]

    floor = 10 ** (-nr_db / 20)
    alpha, xi_min, oversub = 0.98, 10 ** (-25 / 10), 1.5
    g_prev = np.ones(F_BINS)
    gamma_prev = np.ones(F_BINS)

    # де-эссер: снижает 4–10 кГц только в кадрах, где шипящие громче «тела» голоса
    deess_w = np.clip((FREQS - 3500) / 1500, 0, 1)
    deess_w = (0.5 - 0.5 * np.cos(np.pi * deess_w)).astype(np.float32)
    sib_thr = an.sib_thr_db
    deess_hits = 0
    speech_hits = 0

    block = 512
    for b0 in range(0, n_frames, block):
        fr = frames[b0:b0 + block]
        nb = len(fr)
        spec = np.fft.rfft(fr * win, axis=1)
        power = spec.real.astype(np.float64) ** 2 + spec.imag.astype(np.float64) ** 2

        if nr_db > 0:
            centers = np.arange(b0, b0 + nb) * HOP + N_FFT / 2 - front
            noise = _noise_at(an, centers) * oversub + 1e-20
            gains = np.empty((nb, F_BINS))
            for t in range(nb):
                gamma = np.minimum(power[t] / noise[t], 1e3)
                xi = alpha * g_prev * g_prev * gamma_prev + (1 - alpha) * np.maximum(gamma - 1, 0)
                np.maximum(xi, xi_min, out=xi)
                g = xi / (1 + xi)
                gains[t] = g
                g_prev, gamma_prev = g, gamma
            smoothed = gains.copy()
            smoothed[:, 1:-1] = 0.25 * gains[:, :-2] + 0.5 * gains[:, 1:-1] + 0.25 * gains[:, 2:]
            gains = floor + (1 - floor) * smoothed
        else:
            gains = np.ones((nb, F_BINS))

        clean = power * gains * gains
        sib = clean[:, SIB_BINS].sum(axis=1)
        bod = clean[:, BODY_BINS].sum(axis=1)
        sib_db = 10 * np.log10(sib + 1e-20)
        ratio_db = sib_db - 10 * np.log10(bod + 1e-20)
        gr = np.clip((sib_db - sib_thr) * (1 - 1 / 2.5), 0, 6) * np.clip((ratio_db + 3) / 6, 0, 1)
        gr = ndimage.uniform_filter1d(ndimage.maximum_filter1d(gr, 3), 3)
        deess_hits += int((gr > 1).sum())
        speech_hits += int((10 * np.log10(bod + sib + 1e-20) > an.body_ref_db - 30).sum())
        gains = gains * (10 ** (-gr[:, None] * deess_w[None, :] / 20)) * eq_lin

        y = np.fft.irfft(spec * gains, n=N_FFT, axis=1).astype(np.float32) * win
        yb = y.reshape(nb, 4, HOP)
        for j in range(4):
            out_blocks[b0 + j:b0 + j + nb] += yb[:, j, :]
        if progress:
            progress(min(1.0, (b0 + nb) / n_frames))

    out *= 0.5  # сумма окон Ханна при перекрытии 75 % равна 2
    return out[front:front + n], deess_hits / max(speech_hits, 1)


# ───────────────────────────── динамика ─────────────────────────────

FR = 480  # 10 мс


def frame_power(x: np.ndarray, step: int = FR) -> np.ndarray:
    full = len(x) // step
    blk = x[: full * step].reshape(full, step)
    e = np.einsum("ij,ij->i", blk, blk).astype(np.float64) / step
    tail = x[full * step:]
    if len(tail):
        e = np.append(e, float(np.dot(tail, tail)) / step)
    return e


def voice_activity(e: np.ndarray) -> np.ndarray:
    lvl = 10 * np.log10(ndimage.uniform_filter1d(e, 3) + 1e-12)
    valid = lvl > -100
    if not valid.any():
        return np.zeros(len(e), bool)
    noise = np.percentile(lvl[valid], 10)
    speech = np.percentile(lvl[valid], 95)
    thr = max(noise + 6, min(noise + 0.35 * (speech - noise), speech - 20))
    m = lvl > thr
    m = ndimage.binary_opening(m, structure=np.ones(3))   # щелчки короче 30 мс — не речь
    m = ndimage.binary_closing(m, structure=np.ones(15))  # паузы короче 150 мс — речь
    return m


def dilate(mask: np.ndarray, before: int, after: int) -> np.ndarray:
    n = len(mask)
    c = np.concatenate([[0], np.cumsum(mask)])
    idx = np.arange(n)
    lo = np.clip(idx - after, 0, n)
    hi = np.clip(idx + before + 1, 0, n)
    return (c[hi] - c[lo]) > 0


def leveler_gain(e: np.ndarray, speech: np.ndarray) -> np.ndarray:
    """Медленное выравнивание фраз: тихие подтягивает, громкие прижимает (±6–8 дБ)."""
    w = speech.astype(float)
    num = np.maximum(ndimage.uniform_filter1d(e * w, 40), 0)
    den = ndimage.uniform_filter1d(w, 40)
    ok = (den > 0.25) & speech
    if ok.sum() < 20:
        return np.zeros(len(e))
    lvl = 10 * np.log10(num / np.maximum(den, 1e-9) + 1e-12)
    target = np.median(lvl[ok])
    g = np.clip(-0.5 * (lvl - target), -8, 6)
    idx = np.nonzero(ok)[0]
    g_full = np.interp(np.arange(len(e)), idx, g[idx])  # в паузах — плавный переход
    return ndimage.gaussian_filter1d(g_full, 15)


def compressor_gain(x: np.ndarray, speech: np.ndarray) -> tuple[np.ndarray, float]:
    """Мягкий компрессор 3:1 с мягким коленом, атака 3 мс, восстановление 80 мс."""
    step = 48  # 1 мс
    lvl = 10 * np.log10(ndimage.uniform_filter1d(frame_power(x, step), 5) + 1e-12)
    sp = np.repeat(speech, FR // step)[: len(lvl)]
    if len(sp) < len(lvl):
        sp = np.concatenate([sp, np.zeros(len(lvl) - len(sp), bool)])
    if sp.sum() < 200:
        return np.zeros(len(lvl)), 0.0
    thr = np.percentile(lvl[sp], 95) - 4
    ratio, knee = 3.0, 6.0
    over = lvl - thr
    slope = 1 - 1 / ratio
    gr = np.where(over <= -knee / 2, 0.0,
                  np.where(over >= knee / 2, over * slope, slope * (over + knee / 2) ** 2 / (2 * knee)))
    a_att, a_rel = np.exp(-1 / 3), np.exp(-1 / 80)
    smoothed = []
    prev = 0.0
    for v in gr.tolist():
        prev = v + (prev - v) * (a_att if v > prev else a_rel)
        smoothed.append(prev)
    smoothed = np.asarray(smoothed)
    peak_gr = float(np.percentile(smoothed[sp], 99))
    return -smoothed, peak_gr


def expander_gain(gate: np.ndarray, depth_db: float) -> np.ndarray:
    open_ = ndimage.gaussian_filter1d(gate.astype(float), 4)
    return -depth_db * (1 - open_)


def apply_gain_db(x: np.ndarray, g_db: np.ndarray, step: int) -> np.ndarray:
    centers = (np.arange(len(g_db)) + 0.5) * step
    lin = 10 ** (g_db / 20)
    out = np.empty_like(x)
    chunk = 1 << 20
    for s in range(0, len(x), chunk):
        e = min(len(x), s + chunk)
        out[s:e] = x[s:e] * np.interp(np.arange(s, e), centers, lin)
    return out


# ───────────────────────────── щелчки рта ─────────────────────────────

MS = SR // 1000
CLK_N, CLK_HOP = 256, 48  # окно 5.3 мс, шаг 1 мс
_CLK_WIN = signal.get_window("hann", CLK_N).astype(np.float32)
_CLK_F = np.fft.rfftfreq(CLK_N, 1 / SR)
_CLK_BAND = (_CLK_F >= 2000) & (_CLK_F <= 16000)
_SOS_CLICK = signal.butter(4, 3000, "highpass", fs=SR, output="sos")
CLICK_QUIET_DB = -35.0  # тише «громкая речь − 35 дБ» — пауза: щелчок там слышнее всего


def click_score(x: np.ndarray) -> np.ndarray:
    """Для каждого 1-мс кадра: на сколько дБ (медиана по полосам 2–16 кГц) он громче
    более громкого из соседних участков 5–14 мс слева и справа. У щелчка — на 10–30 дБ;
    у голоса, шипящих и шума — около нуля; у начала слова мало: справа тоже громко."""
    frames = sliding_window_view(x, CLK_N)[::CLK_HOP]
    nf = len(frames)
    w, off = 10, 10
    if nf < 2 * (off + w):
        return np.zeros(nf, np.float32)
    score = np.empty(nf, np.float32)
    pad = off + w
    step = 8192
    for s in range(0, nf, step):
        a, b = max(0, s - pad), min(nf, s + step + pad)
        sp = np.fft.rfft(frames[a:b] * _CLK_WIN, axis=1)[:, _CLK_BAND]
        lg = (10 * np.log10(sp.real ** 2 + sp.imag ** 2 + 1e-14)).astype(np.float32)
        med = ndimage.median_filter(lg, size=(w, 1), mode="nearest")
        left = np.concatenate([np.repeat(med[:1], off, 0), med[:-off]])
        right = np.concatenate([med[off:], np.repeat(med[-1:], off, 0)])
        n = min(step, nf - s)
        score[s:s + n] = np.median(lg - np.maximum(left, right), axis=1)[s - a:s - a + n]
    return score


def _click_candidates(score: np.ndarray, offset: int) -> list[tuple[int, float]]:
    """Короткие (до ~8 мс) всплески оценки: (сэмпл, оценка)."""
    lab, _ = ndimage.label(score > 5)
    out = []
    for sl in ndimage.find_objects(lab):
        s, e = sl[0].start, sl[0].stop
        if e - s > 13:  # окно 5 мс размазывает щелчок на ~5 кадров; длиннее — не щелчок
            continue
        k = s + int(np.argmax(score[s:e]))
        out.append((offset + k * CLK_HOP + CLK_N // 2, float(score[k])))
    return out


def click_shape(x: np.ndarray, c: int, others=()) -> dict | None:
    """Форма ВЧ-волны (> 3 кГц) вокруг момента c: насколько пик выше соседних пиков
    (2.5–12 мс), уровень до и после, протяжённость. Соседние кандидаты (others) из
    сравнения исключаются, иначе пара щелчков подряд «прячет» друг друга."""
    a, b = c - 40 * MS, c + 40 * MS
    if a < 0 or b > len(x):
        return None
    seg = x[a:b].astype(np.float64)
    h = signal.sosfiltfilt(_SOS_CLICK, seg)
    ah = np.abs(h)
    m = 40 * MS
    p = m - 2 * MS + int(np.argmax(ah[m - 2 * MS:m + 2 * MS]))
    pk = ah[p] + 1e-12
    q = MS // 4
    keep = np.ones(len(h), bool)
    for o in others:
        j = int(o) - a
        if 2 * MS <= j < len(h) - 2 * MS and abs(j - p) > MS:
            jp = j - MS + int(np.argmax(ah[j - MS:j + MS]))
            keep[max(0, jp - 3 * q):jp + 3 * q] = False

    def part(arr, lo, hi):
        sl = slice(p + lo * q, p + hi * q)
        return arr[sl][keep[sl]]

    def rms(lo, hi):
        v = part(h, lo, hi)
        return float(np.sqrt(np.mean(v ** 2))) + 1e-12 if len(v) else 1e-12

    def peak(lo, hi):
        v = part(ah, lo, hi)
        return float(v.max()) + 1e-12 if len(v) else 1e-12

    db = lambda v: 20 * np.log10(v)  # noqa: E731
    pre, tail = rms(-40, -8), rms(8, 40)
    # протяжённость: пока ВЧ-огибающая выше фона на 6 дБ (не дальше −2…+5 мс);
    # в паузе фон — то, что было до щелчка, и «звон» после него убираем до 8 мс
    env = np.sqrt(np.maximum(ndimage.uniform_filter1d(h ** 2, q), 0))

    def extent(bg, back, fwd):
        i0 = p
        while i0 > p - back and env[i0 - 1] > bg:
            i0 -= 1
        i1 = p
        while i1 < p + fwd and env[i1 + 1] > bg:
            i1 += 1
        return a + i0, a + i1 + 1

    s0, e0 = extent(2 * max(pre, tail), 2 * MS, 5 * MS)
    s1, e1 = extent(2 * pre, 2 * MS, 8 * MS)
    ctx = max(np.sqrt(np.mean(seg[p - 15 * MS:p - 3 * MS] ** 2)),
              np.sqrt(np.mean(seg[p + 3 * MS:p + 15 * MS] ** 2)))
    spk_l, spk_r = db(pk / peak(-48, -10)), db(pk / peak(10, 48))
    return {"spk": min(spk_l, spk_r), "spk1": max(spk_l, spk_r),
            "pre": db(pre / pk), "tail": db(tail / pk), "ctx": db(ctx + 1e-12),
            "s": s0, "e": e0, "s_quiet": s1, "e_quiet": e1}


def is_click(f: dict | None, score: float, quiet_db: float) -> bool:
    """Щелчок — острый всплеск, который выше и соседних импульсов голоса, и фона до и
    после. Взрывные «п/т/к» и начала гласных не проходят: после них звук продолжается."""
    if f is None:
        return False
    if f["ctx"] < quiet_db:
        # Пауза: тихо и до, и после — значит, это не начало слова. Щелчок здесь слышнее
        # всего, а спутать его не с чем; «звон» после щелчка (язык, нёбо) допустим.
        return score >= 5 and f["spk1"] >= 3 and f["tail"] <= -12 and f["pre"] <= -15
    return score >= 8 and f["spk"] >= 4 and f["tail"] <= -20 and f["pre"] <= -20


def lsar_fill(x: np.ndarray, g0: int, g1: int, order: int = 40) -> None:
    """Дорисовывает x[g0:g1] по авторегрессионной модели звука вокруг (LSAR, как в
    реставрации пластинок): голос и фон продолжаются, щелчка нет. Работает на месте."""
    m = g1 - g0
    ctx = max(4 * order, 3 * m, 15 * MS)
    a, b = max(0, g0 - ctx), min(len(x), g1 + ctx)
    seg = x[a:b].astype(np.float64)
    u0, u1 = g0 - a, g1 - a
    r = np.zeros(order + 1)
    for side in (seg[:u0], seg[u1:]):
        if len(side) > order + 8:
            wv = side * np.hanning(len(side))
            r += np.correlate(wv, wv, "full")[len(wv) - 1:len(wv) + order]
    if r[0] <= 0 or u0 < order:
        return
    r[0] *= 1.0001
    coef = solve_toeplitz(r[:order], r[1:order + 1])
    pef = np.concatenate([[1.0], -coef])  # фильтр ошибки предсказания
    rows = np.arange(u0, min(len(seg), u1 + order))  # ошибки, зависящие от пропуска
    cols = np.arange(u0 - order, rows[-1] + 1)
    A = np.zeros((len(rows), len(cols)))
    for k in range(order + 1):
        A[np.arange(len(rows)), rows - k - cols[0]] = pef[k]
    unk = (cols >= u0) & (cols < u1)
    Au, Ak = A[:, unk], A[:, ~unk]
    rhs = -Au.T @ (Ak @ seg[cols[~unk]])
    try:
        fill = solve(Au.T @ Au + 1e-9 * np.eye(m), rhs, assume_a="pos")
    except np.linalg.LinAlgError:
        return
    x[g0:g1] = fill.astype(x.dtype)


def remove_mouth_clicks(x: np.ndarray, passes: int = 3) -> tuple[np.ndarray, int]:
    """Щелчки и причмокивания рта: находим и дорисовываем 1–6 мс звука на их месте.
    Несколько проходов: после починки громкого щелчка становится виден соседний."""
    y = x.copy()
    lv = 10 * np.log10(frame_power(x) + 1e-12)
    # «пауза» — 35 дБ ниже громкой речи или почти на уровне шума записи
    quiet_db = max(float(np.percentile(lv, 90)) + CLICK_QUIET_DB, float(np.percentile(lv, 5)) + 12)
    count = 0
    cands = _click_candidates(click_score(y), 0)
    for _ in range(passes):
        pos = np.array([c for c, _ in cands], dtype=np.int64)
        found = []
        for c, sc in cands:
            near = pos[(np.abs(pos - c) < 15 * MS) & (pos != c)]
            f = click_shape(y, c, near)
            if is_click(f, sc, quiet_db):
                if f["ctx"] < quiet_db:
                    g0, g1 = f["s_quiet"] - MS // 4, min(f["e_quiet"] + MS // 4, f["s_quiet"] + 9 * MS)
                else:
                    g0, g1 = f["s"] - MS // 4, min(f["e"] + MS // 4, f["s"] + 6 * MS)
                found.append((max(0, g0), min(len(y), g1)))
        for g0, g1 in found:
            lsar_fill(y, g0, g1)
        count += len(found)
        if not found:
            break
        # следующий проход — только вокруг починенных мест
        cands = []
        for g0, g1 in found:
            a = max(0, g0 - 30 * MS) // CLK_HOP * CLK_HOP
            cands += _click_candidates(click_score(y[a:min(len(y), g1 + 30 * MS)]), a)
        cands = sorted(set(cands))
    return y, count


# ───────────────────────────── вдохи ─────────────────────────────

@dataclass
class FrameFeatures:
    """Признаки 10-мс кадров (окно 20 мс): кадр i ≈ сэмплы [i·FR, i·FR + 2·FR)."""
    lvl: np.ndarray       # уровень, dBFS
    nacf: np.ndarray      # периодичность 60–500 Гц (1 — чистый тон голоса)
    lag: np.ndarray       # период тона, отсчёты 12 кГц
    centroid: np.ndarray  # «центр тяжести» спектра, Гц
    f10: np.ndarray       # ниже этой частоты лежит 10 % энергии (300 Гц–12 кГц)
    flat: np.ndarray      # спектральная плоскостность 0.3–6 кГц, дБ (0 — шум, −25 — гармоники)
    lohi: np.ndarray      # энергия 80 Гц–1 кГц против 1–8 кГц, дБ (у гласных +5…+25)
    voiced: np.ndarray    # голос: ровный тон хотя бы 50 мс
    speech: np.ndarray    # что нельзя трогать: голос, скрипучий голос, громкие кадры
    sibilant: np.ndarray  # «с», «ш», «щ», «х» и т. п. рядом с речью
    local: np.ndarray     # местный фон (минимум уровня за ±3 с), dBFS
    floor: float          # фон всей записи
    ref: float            # уровень громкой речи


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    lab, _ = ndimage.label(mask)
    return [(sl[0].start, sl[0].stop) for sl in ndimage.find_objects(lab)]


def local_floor(lvl: np.ndarray) -> np.ndarray:
    """Минимум сглаженного (50 мс) уровня за ±3 с: шум комнаты в этом месте."""
    sm = 10 * np.log10(ndimage.uniform_filter1d(10 ** (lvl / 10), 5) + 1e-12)
    return ndimage.minimum_filter1d(sm, 601, mode="nearest") + 2


def frame_features(x: np.ndarray) -> FrameFeatures:
    win = signal.get_window("hann", 2 * FR).astype(np.float32)
    wsum = float((win ** 2).sum())
    freqs = np.fft.rfftfreq(2 * FR, 1 / SR)
    band = (freqs >= 300) & (freqs <= 12000)
    flat_b = (freqs >= 300) & (freqs <= 6000)
    lo_b = (freqs >= 80) & (freqs < 1000)
    hi_b = (freqs >= 1000) & (freqs < 8000)
    frames = sliding_window_view(x, 2 * FR)[::FR]
    nf = len(frames)
    lvl, centroid, f10, flat, lohi = (np.empty(nf) for _ in range(5))
    for s in range(0, nf, 4096):
        p = np.abs(np.fft.rfft(frames[s:s + 4096] * win, axis=1)).astype(np.float64) ** 2 + 1e-14
        sl = slice(s, s + len(p))
        tot = p.sum(axis=1)
        lvl[sl] = 10 * np.log10(tot / wsum)
        centroid[sl] = (p * freqs).sum(axis=1) / tot
        cum = np.cumsum(p[:, band], axis=1)
        f10[sl] = freqs[band][np.argmax(cum >= 0.1 * cum[:, -1:], axis=1)]
        pf = p[:, flat_b]
        flat[sl] = 10 * np.log10(np.exp(np.mean(np.log(pf), axis=1)) / np.mean(pf, axis=1))
        lohi[sl] = 10 * np.log10(p[:, lo_b].sum(axis=1) / p[:, hi_b].sum(axis=1))

    # Тон: автокорреляция на 12 кГц с поправкой на окно (Boersma)
    lp = signal.resample_poly(x, 1, 4).astype(np.float32)
    w12 = signal.get_window("hann", 480)
    acw = np.fft.irfft(np.abs(np.fft.rfft(w12, n=1024)) ** 2)[:200]
    acw = acw / acw[0]
    fr12 = sliding_window_view(lp, 480)[::FR // 4]
    nf = min(nf, len(fr12))
    nacf = np.empty(nf)
    lag = np.empty(nf)
    for s in range(0, nf, 4096):
        f = fr12[s:min(nf, s + 4096)]
        f = f - f.mean(axis=1, keepdims=True)
        ac = np.fft.irfft(np.abs(np.fft.rfft(f * w12, n=1024, axis=1)) ** 2, axis=1)[:, :200]
        r = ((ac / (ac[:, :1] + 1e-12)) / acw)[:, 24:200]
        nacf[s:s + len(f)] = r.max(axis=1)
        lag[s:s + len(f)] = 24 + r.argmax(axis=1)
    lvl, centroid, f10, flat, lohi = (a[:nf] for a in (lvl, centroid, f10, flat, lohi))

    floor = float(np.percentile(lvl, 5))
    # Голос — это ровный тон: 5+ кадров подряд с периодичностью и почти тем же периодом.
    # У вдоха резонанс рта тоже даёт «периодичность», но период скачет от кадра к кадру.
    ok = nacf >= 0.5
    link = np.zeros(nf, bool)
    link[1:] = (np.abs(np.diff(lag)) <= 0.08 * lag[1:]) & ok[1:] & ok[:-1]
    chain = np.zeros(nf, bool)
    for a, b in _runs(link):
        if b - a >= 4:
            chain[a - 1:b] = True
    voiced = (chain | (nacf >= 0.8)) & (lvl > floor + 6) & (centroid > 150)
    ref = float(np.percentile(lvl[voiced], 90)) if voiced.any() else float(lvl.max())
    # Тихий «тон» ниже 68 Гц — гул или вибрация, а не голос (скрипучий голос бывает
    # и ниже, но он громкий)
    voiced &= (lag <= 176) | (lvl > ref - 25)
    voiced = ndimage.binary_opening(voiced, structure=np.ones(3))
    # Скрипучий голос (низкий «фрай» в конце фраз) тона не держит, но спектр у него
    # гармонический и с упором в низ — как у гласной, а не как у шума.
    harmonic = (flat <= -15) & (lohi >= 4) & (lvl > floor + 10) & (centroid > 150)
    harmonic = ndimage.binary_opening(harmonic, structure=np.ones(2))
    speech = voiced | harmonic | (lvl > ref - 9)  # вдох почти никогда не громче «речь − 9 дБ»

    # Шипящие и фрикативные: шум с упором в верх. Одиночное «с» без речи на 150 мс
    # вокруг — не слово, а шум (вдох сквозь зубы), его не защищаем.
    sibilant = (lvl > floor + 6) & ~speech & ((f10 > 2500) | (centroid > 5000))
    for a, b in _runs(sibilant):
        if not speech[max(0, a - 15):a].any() and not speech[b:b + 15].any():
            sibilant[a:b] = False
    return FrameFeatures(lvl, nacf, lag, centroid, f10, flat, lohi, voiced, speech, sibilant,
                         local_floor(lvl), floor, ref)


def find_breaths(feats: FrameFeatures) -> list[tuple[int, int, float]]:
    """Вдохи по 10-мс кадрам: (начало, конец, уровень относительно речи, дБ).

    Вдох — шум без тона, заметно выше фона, с энергией в середине спектра (не гул и не
    «с»), длиной от 120 мс. Между двумя словами — от 200 мс, иначе это согласные внутри
    фразы. Рядом с речью оставляем запас 50 мс, чтобы не задеть «х», «ф» и начало слова."""
    lvl, sib = feats.lvl, feats.sibilant
    # речь — это хотя бы 40 мс подряд; одиночные «голосовые» кадры внутри вдоха не в счёт
    speech = feats.speech.copy()
    for a, b in _runs(speech):
        if b - a < 4 and float(lvl[a:b].max()) < feats.ref - 25:
            speech[a:b] = False
    stop = speech | sib
    cand = (lvl > np.maximum(feats.floor + 8, feats.local + 6)) & ~stop
    cand = ndimage.binary_closing(cand, structure=np.ones(4)) & ~stop
    out = []
    for s, e in _runs(cand):
        dur = e - s
        prev_s = stop[max(0, s - 4):s].any()
        next_s = stop[e:e + 4].any()
        if dur < 12 or dur > 200:
            continue
        if prev_s and next_s and dur < 20:
            continue
        if (prev_s or next_s) and dur < 15:
            continue
        p90 = float(np.percentile(lvl[s:e], 90))
        if p90 < feats.floor + 12 or p90 < float(np.median(feats.local[s:e])) + 12:
            continue  # еле над фоном — это просто фон
        cen = float(np.median(feats.centroid[s:e]))
        if cen > 3800 or cen < 450 or float(np.median(feats.f10[s:e])) > 2000:
            continue  # шипящий или гул, а не вдох
        if float(np.median(feats.flat[s:e])) < -18:
            continue  # гармонический спектр — это голос
        a = s + (5 if prev_s else 0)
        b = e - (5 if next_s else 0)
        if b - a >= 8:
            out.append((a, b, p90 - feats.ref))
    return out


BREATH_TARGET_DB = -45.0  # вдох в готовом звуке: не громче «речь − 45 дБ» и не тише фона
BREATH_FADE = 20 * MS


def remove_breaths(y: np.ndarray, breaths: list[tuple[int, int, float]],
                   feats: FrameFeatures) -> tuple[np.ndarray, float, int]:
    """Вдохи не вырезаются (иначе уедет синхрон с видео), а опускаются до шума комнаты:
    на слух их нет, но и «дыр» тишины нет. Делается после выравнивания и компрессии,
    чтобы те не подняли их обратно. Возвращает сигнал, среднее приглушение и число вдохов."""
    if not breaths:
        return y, 0.0, 0
    lvl = 10 * np.log10(frame_power(y) + 1e-12)
    n = min(len(lvl), len(feats.voiced))
    v = feats.voiced[:n]
    ref = float(np.percentile(lvl[:n][v], 90)) if v.any() else float(lvl.max())
    local = local_floor(lvl)
    out = y.copy()
    reductions = []
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, BREATH_FADE))
    for s, e, _ in breaths:
        if s >= len(lvl):
            continue
        p90 = float(np.percentile(lvl[s:e + 1], 90))
        target = max(float(np.median(local[s:e + 1])) + 3, ref + BREATH_TARGET_DB)
        red = float(np.clip(p90 - target, 0, 40))
        if red < 3:
            continue
        a, b = s * FR + FR // 2, min(len(y), e * FR + FR // 2)
        lo, hi = max(0, a - BREATH_FADE), min(len(y), b + BREATH_FADE)
        w = np.zeros(hi - lo)
        w[a - lo:b - lo] = 1.0
        k = a - lo
        w[:k] = ramp[BREATH_FADE - k:]
        k = hi - b
        w[b - lo:] = ramp[::-1][:k]
        out[lo:hi] *= (10 ** (-red * w / 20)).astype(np.float32)
        reductions.append(red)
    if not reductions:
        return out, 0.0, 0
    return out, float(np.mean(reductions)), len(reductions)


# ───────────────────────────── громкость и лимитер ─────────────────────────────

def true_peak_limit(x: np.ndarray, ceiling: float) -> np.ndarray:
    """Лимитер без задержки (весь файл известен): атака ~3 мс с упреждением, отпускание 80 мс.
    Работает на месте — x изменяется."""
    need = true_peak_envelope(x, skip_below=ceiling * _TP_HEADROOM)
    np.maximum(need, 1e-9, out=need)
    np.divide(np.float32(ceiling), need, out=need)
    np.minimum(need, 1.0, out=need)
    if need.min() >= 1.0:
        return x
    k = int(0.0015 * SR)
    size = 2 * k + 1
    g = ndimage.minimum_filter1d(need, size)
    ndimage.uniform_filter1d(g, size, output=g)
    np.minimum(g, need, out=g)  # страховка от погрешностей округления
    del need

    blk = 32
    nb = int(np.ceil(len(g) / blk))
    padded = np.ones(nb * blk, np.float32)
    padded[: len(g)] = g
    bmin = padded.reshape(nb, blk).min(axis=1)
    rel = float(np.exp(-blk / (SR * 0.080)))
    released = []
    prev = 1.0
    for v in bmin.tolist():
        prev = v if v < prev else v + (prev - v) * rel
        released.append(prev)
    centers = (np.arange(nb) + 0.5) * blk
    released = np.asarray(released)
    chunk = 1 << 20
    for s in range(0, len(x), chunk):
        e = min(len(x), s + chunk)
        smooth = np.interp(np.arange(s, e), centers, released)
        x[s:e] *= np.minimum(smooth, g[s:e])
    return x


def loudness_normalize(x: np.ndarray, target_lufs: float, tp_db: float) -> np.ndarray:
    target = target_lufs - STEREO_OFFSET_DB  # меряем моно, на выходе будет двойное моно
    ceiling = 10 ** ((tp_db - 0.2) / 20)
    gain = target - integrated_loudness(x)
    y = x
    for _ in range(5):
        y = None
        y = true_peak_limit(x * np.float32(10 ** (gain / 20)), ceiling)
        err = target - integrated_loudness(y)
        if abs(err) < 0.05:
            break
        gain += err
    return y


# ───────────────────────────── весь процесс ─────────────────────────────

def process_file(src: str, out_path: str, preset: str = "video", fmt: str = "wav",
                 progress=None, *, room_echo: bool = False) -> dict:
    report = lambda stage, frac: progress(stage, frac) if progress else None  # noqa: E731
    ffmpeg = find_tool("ffmpeg")
    if not ffmpeg:
        raise ProcessingError(ffmpeg_install_hint())
    cfg = PRESETS[preset]
    target_mono = cfg["lufs"] - STEREO_OFFSET_DB
    notes: list[str] = []

    report("Чтение", 0.02)
    st = decode(src, ffmpeg)
    if len(st) < SR // 2:
        raise ProcessingError("Файл слишком короткий (меньше 0.5 с)")
    duration = len(st) / SR
    in_lufs = integrated_loudness(st)
    in_tp = true_peak_db(st)
    x, note = pick_mono(st)
    del st
    if note:
        notes.append(note)

    clip_pos, clip_neg = clip_levels(x)
    if clip_pos or clip_neg:
        report("Восстановление перегруза", 0.06)
        x = declip(x, ffmpeg, clip_pos, clip_neg)
        notes.append("найден перегруз (клиппинг) — срезанные пики восстановлены")

    x = highpass(x)
    report("Щелчки и причмокивания", 0.09)
    x, clicks = remove_mouth_clicks(x)

    room_report = None
    if room_echo:
        from room_echo import reduce_room_echo

        report("Акустика комнаты", 0.11)
        x, room_report = reduce_room_echo(x, SR)

    report("Анализ", 0.13)
    an = analyze(x)

    # Сколько шума давить: ровно столько, чтобы после нормализации он ушёл
    # ниже ~−64 dBFS, но не больше 12 дБ — без «подводного» звука.
    noise_after_norm = an.noise_db + (target_mono - integrated_loudness(x))
    nr_db = float(np.clip(noise_after_norm + 64, 0, 12))
    if nr_db < 3:
        nr_db = 0.0
    else:
        nr_db = max(nr_db, 5.0)
    if not an.pauses_ok:
        nr_db = min(nr_db, 8.0)
        notes.append("в записи почти нет пауз — шумодав мягче обычного")

    if an.speech_frames >= 50:
        eq_lin, eq_bands = design_eq(an)
    else:
        eq_lin, eq_bands = np.ones(F_BINS, np.float32), np.zeros(len(EQ_BANDS))

    report("Шумоподавление", 0.15)
    y, deess_share = spectral_process(
        x, an, nr_db, eq_lin, progress=lambda f: report("Шумоподавление", 0.15 + 0.42 * f))
    del x
    # после шумодава фон тише, и становятся видны мелкие щелчки, прятавшиеся в шуме
    if nr_db > 0:
        y, more = remove_mouth_clicks(y)
        clicks += more

    report("Вдохи", 0.58)
    feats = frame_features(y)
    breath_list = find_breaths(feats)
    breath_frames = np.zeros(len(feats.lvl), bool)
    for s_, e_, _ in breath_list:
        breath_frames[s_:e_] = True

    report("Выравнивание фраз", 0.64)
    e = frame_power(y)
    speech = voice_activity(e)
    breath = np.zeros(len(e), bool)
    breath[: min(len(e), len(breath_frames))] = breath_frames[: len(e)]
    sibilant = np.zeros(len(e), bool)
    sibilant[: min(len(e), len(feats.sibilant))] = feats.sibilant[: len(e)]
    # вдохи не считаем речью: выравниватель не должен их подтягивать
    words = speech & ~breath
    y = apply_gain_db(y, leveler_gain(e, words), FR)

    report("Компрессия", 0.7)
    comp_db, comp_peak = compressor_gain(y, words)
    y = apply_gain_db(y, comp_db, 48)

    report("Вдохи", 0.75)
    y, breath_db, breaths = remove_breaths(y, breath_list, feats)

    # Паузы: остаток шума приглушаем ещё на 0–8 дБ, если после нормализации он слышен.
    # Вдохи уже опущены до шума комнаты — для гейта они пауза, как и всё вокруг;
    # на «с»/«ш» в начале и конце слов гейт открыт.
    gate = dilate((speech & ~breath) | sibilant, before=8, after=25)
    expander_db = 0.0
    if (~gate).sum() > 20:
        e2 = frame_power(y)
        residual = 10 * np.log10(e2[~gate].mean() + 1e-12) + (target_mono - integrated_loudness(y))
        expander_db = float(np.clip(residual + 70, 0, 8))
        if expander_db >= 1:
            y = apply_gain_db(y, expander_gain(gate, expander_db), FR)
        else:
            expander_db = 0.0

    report("Громкость по стандарту", 0.8)
    y = loudness_normalize(y, cfg["lufs"], cfg["tp"])
    out_lufs = integrated_loudness(y) + STEREO_OFFSET_DB
    out_tp = true_peak_db(y)

    report("Сохранение", 0.94)
    encode(y, out_path, fmt, ffmpeg)
    report("Готово", 1.0)

    eq_moves = [(int(f), float(g)) for f, g in zip(EQ_BANDS, eq_bands) if abs(g) >= 1.0]
    return {
        "duration": duration,
        "in_lufs": in_lufs,
        "in_tp": in_tp,
        "out_lufs": out_lufs,
        "out_tp": out_tp,
        "noise_db": an.noise_db,
        "snr_db": an.snr_db,
        "nr_db": nr_db,
        "expander_db": expander_db,
        "comp_db": comp_peak,
        "deess_share": deess_share,
        "clicks": clicks,
        "room_echo": room_report,
        "clicks_per_min": clicks / max(duration / 60, 1e-9),
        "breaths": breaths,
        "breath_db": breath_db,
        "eq": eq_moves,
        "notes": notes,
        "out_path": out_path,
    }


# ───────────────────────────── для пула процессов ─────────────────────────────

_progress_queue = None


def init_worker(queue) -> None:
    global _progress_queue
    _progress_queue = queue


def run_job(job_id: int, src: str, out_path: str, preset: str, fmt: str,
            room_echo: bool = False) -> dict:
    def progress(stage: str, frac: float) -> None:
        if _progress_queue is not None:
            _progress_queue.put((job_id, stage, frac))

    try:
        return {"ok": True, **process_file(src, out_path, preset, fmt, progress, room_echo=room_echo)}
    except ProcessingError as exc:
        return {"ok": False, "error": str(exc)}
    except MemoryError:
        return {"ok": False, "error": "Не хватило памяти — файл слишком длинный"}
    except Exception as exc:  # noqa: BLE001 — показываем пользователю, а не роняем пул
        return {"ok": False, "error": f"Внутренняя ошибка: {exc.__class__.__name__}: {exc}"}
