"""Blind mono room correction for speech with a stable microphone position."""

import numpy as np
from scipy import fft, ndimage, signal


def _room_measurements(x, sr):
    # A room's spectral ripples stay fixed across phrases. Their cepstrum
    # encodes reflection delays. Pitch and phonemes vary between phrases.
    n = fft.next_fast_len(round(1.20 * sr), real=True)
    if len(x) < 3 * n:
        return None
    window = signal.windows.hann(n, sym=False).astype(np.float32)
    hz = fft.rfftfreq(n, 1 / sr)
    high = min(13500, 0.47 * sr)
    band = (np.clip((hz - 65) / 75, 0, 1) *
            np.clip((high - hz) / (high * .10), 0, 1)).astype(np.float32)
    bandwidth = float(band.mean())
    envelope_frame = max(1, round(sr * .01))
    cepstra = []
    starts = []
    for start in range(0, len(x) - n + 1, n):
        frame = x[start:start + n]
        subframes = frame[:n // envelope_frame * envelope_frame].reshape(-1, envelope_frame)
        levels = np.mean(subframes * subframes, axis=1)
        quiet, loud = np.percentile(levels, [15, 85])
        if loud < max(1e-9, quiet * 2.56):
            continue
        magnitude = np.abs(fft.rfft(frame * window))
        peak = magnitude.max()
        # A few sustained harmonics cannot identify a room response.
        if np.count_nonzero(magnitude > peak * .008) < .0025 * n:
            continue
        log_amp = np.log(np.maximum(magnitude, peak * 1e-6))
        fine_structure = log_amp - ndimage.gaussian_filter1d(log_amp, 19)
        cepstrum = fft.irfft(fine_structure * band, n)
        cepstra.append(cepstrum[:round(.46 * sr)].copy())
        starts.append(start)
    if len(cepstra) < 3:
        return None
    return np.stack(cepstra), n, bandwidth, starts


def _discrete_echo(cepstra, sr, bandwidth):
    # The cepstral peak of a delayed copy has half its relative amplitude.
    lo, hi = round(sr * .024), round(sr * .40)
    average = cepstra.mean(axis=0) * (2 / bandwidth)
    delay = lo + int(np.argmax(np.abs(average[lo:hi])))
    mean_gain = float(average[delay])
    gains = cepstra[:, delay] * (2 / bandwidth)
    agreeing = np.sign(mean_gain) * gains > .07
    if abs(mean_gain) < .075 or agreeing.sum() < max(3, .40 * len(gains)):
        return None
    gain = float(np.mean(gains[agreeing]))
    if abs(gain) < .13:
        return None

    # Reject a harmonic series from an unusually stable pitched source.
    pitch_lo, pitch_hi = round(.0025 * sr), round(.015 * sr)
    pitch = pitch_lo + np.argmax(np.abs(average[pitch_lo:pitch_hi]))
    multiple = round(delay / pitch)
    if (multiple >= 2 and abs(delay - multiple * pitch) <= 2 and
            abs(average[pitch]) > abs(gain) * 1.5):
        return None
    return delay, float(np.clip(gain * .9, -.72, .72))


def _late_reflection_filter(cepstra, n, sr):
    # Estimate coherence on disjoint windows. Clip isolated peaks for the
    # decision: a diffuse tail occupies many delays across several bands of lag.
    even = cepstra[::2].mean(axis=0)
    odd = cepstra[1::2].mean(axis=0)

    def coherence(lo, hi):
        a = even[round(lo * sr):round(hi * sr)]
        b = odd[round(lo * sr):round(hi * sr)]
        limit = np.percentile(np.abs(np.concatenate((a, b))), 90)
        a, b = np.clip(a, -limit, limit), np.clip(b, -limit, limit)
        return np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)

    near = coherence(.025, .065)
    late = coherence(.065, .140)
    if near < .45 or late < .28 or late < coherence(.33, .44) + .12:
        return None

    # Use only the reproducible part of the causal, late cepstrum. The
    # minimum-phase inverse approximates direct-dominant, mixed-phase rooms.
    width = max(3, round(sr * .009))
    common = ndimage.uniform_filter1d(even * odd, width)
    total = ndimage.uniform_filter1d((even * even + odd * odd) * .5, width)
    confidence = np.clip(common / np.maximum(total, 1e-12), 0, 1)
    lag = np.arange(len(even)) / sr
    taper = np.clip((lag - .019) / .010, 0, 1) * np.clip((.32 - lag) / .07, 0, 1)
    causal = np.zeros(n, dtype=np.float32)
    causal[:len(even)] = -1.6 * confidence * taper * cepstra.mean(axis=0)
    log_inverse = fft.rfft(causal)
    # Limit boost in spectral nulls and cap attenuation to protect speech.
    response = np.exp(np.clip(log_inverse.real, -.89, .55) + 1j * log_inverse.imag)
    # Compare each phrase with a reference formed entirely from other phrases.
    # If a recording switches rooms mid-section, bypass correction there.
    bounds = slice(round(.025 * sr), round(.14 * sr))
    local = np.empty(len(cepstra), dtype=bool)
    for i, c in enumerate(cepstra[:, bounds]):
        ref = (odd if i % 2 == 0 else even)[bounds]
        score = np.dot(c, ref) / max(np.linalg.norm(c) * np.linalg.norm(ref), 1e-12)
        local[i] = score > .19
    return fft.irfft(response, n)[:round(.44 * sr)].copy(), local


def _dampen_tails(y, sr):
    # A free room decay loses energy fairly steadily in several frequency
    # bands at once. Inspect 180 ms around each frame to separate it from a
    # new syllable, a steady breath or a consonant in just one band.
    hop = round(.01 * sr)
    size = 3 * hop
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, (hop, 2 * hop)), size)[::hop]
    window = signal.windows.hann(size).astype(np.float32)
    hz = fft.rfftfreq(size, 1 / sr)
    edges = (150, 600, 1600, 3500, min(8000, sr / 2))
    bands = [(hz >= low) & (hz < high) for low, high in zip(edges, edges[1:])]
    energy = np.empty((len(frames), len(bands)))
    voiced = np.empty(len(frames))
    voice_band = (hz >= 120) & (hz <= 3200)
    pitch_lags = slice(round(sr / 420), round(sr / 85))
    ac_window = fft.irfft(np.abs(fft.rfft(window)) ** 2, n=size)
    ac_weight = ac_window[pitch_lags] / ac_window[0]
    for start in range(0, len(frames), 256):
        block = slice(start, start + 256)
        power = np.abs(fft.rfft(frames[block] * window, axis=1)) ** 2
        for i, band in enumerate(bands):
            energy[block, i] = np.mean(power[:, band], axis=1)
        ac = fft.irfft(power * voice_band, n=size, axis=1)
        periodicity = ac[:, pitch_lags] / np.maximum(ac[:, :1] * ac_weight, 1e-10)
        voiced[block] = np.clip((periodicity.max(axis=1) - .72) / .19, 0, 1)

    db = ndimage.gaussian_filter1d(10 * np.log10(np.maximum(energy, 1e-11)), 1.15, axis=0)
    time = np.arange(-9., 10.)
    template = time / np.linalg.norm(time)
    slope = -ndimage.correlate1d(db, template, axis=0, mode="nearest")
    mean = ndimage.uniform_filter1d(db, len(time), axis=0, mode="nearest")
    variance = ndimage.uniform_filter1d(db * db, len(time), axis=0, mode="nearest") - mean * mean
    correlation = slope / np.sqrt(len(time) * np.maximum(variance, 1e-9))
    drop_db = slope * (len(time) - 1) / np.linalg.norm(time)
    decay = np.clip((drop_db - 3.5) / 5, 0, 1) * np.clip((correlation - .58) / .25, 0, 1)
    ahead = np.pad(db, ((0, 2), (0, 0)), mode="edge")
    rising = np.maximum(ahead[1:-1], ahead[2:]) - db
    attack = np.clip((rising.max(axis=1) - 1.8) / 3, 0, 1)
    gain_db = -9 * np.median(decay, axis=1) * (1 - attack) * (1 - .76 * voiced)
    gain_db = ndimage.gaussian_filter1d(gain_db, .6)
    centers = (np.arange(len(db)) + .5) * hop
    gain = np.interp(np.arange(len(y)), centers, gain_db)
    return y * np.exp(gain * (np.log(10) / 20)).astype(y.dtype, copy=False)


def _apply_in_matching_phrases(original, corrected, starts, matches, n, sr):
    if np.all(matches):
        return corrected
    # Switch a short distance either side of a phrase boundary to avoid clicks.
    times = [0]
    weights = [float(matches[0])]
    for i in range(1, len(matches)):
        if matches[i] != matches[i - 1]:
            boundary = (starts[i - 1] + starts[i] + n) // 2
            ramp = round(.04 * sr)
            times.extend((boundary - ramp, boundary + ramp))
            weights.extend((float(matches[i - 1]), float(matches[i])))
    mix = np.interp(np.arange(len(original)), times, weights).astype(np.float32)
    out = original.copy()
    full = mix == 1
    out[full] = corrected[full]
    partial = (mix > 0) & ~full
    out[partial] += mix[partial] * (corrected[partial] - original[partial])
    return out


def _correct_section(x, sr):
    measured = _room_measurements(x, sr)
    if measured is None:
        return x, None, False
    cepstra, n, bandwidth, starts = measured
    echo = _discrete_echo(cepstra, sr, bandwidth)
    if echo is not None:
        delay, gain = echo
        # Stable inverse of 1 + g*z^-delay. No change in duration or latency.
        y = x.copy()
        for start in range(delay, len(x), delay):
            end = min(start + delay, len(x))
            y[start:end] -= gain * y[start - delay:end - delay]
        matches = np.sign(gain) * cepstra[:, delay] * (2 / bandwidth) > .07
        y = _apply_in_matching_phrases(x, y, starts, matches, n, sr)
        measured = _room_measurements(y, sr)
        if measured is None:
            return y, echo, False
        cepstra, n, _, starts = measured
    else:
        y = x
    late = _late_reflection_filter(cepstra, n, sr)
    if late is None:
        return y, echo, False
    kernel, matches = late
    if not np.any(matches):
        return y, echo, False
    filtered = signal.oaconvolve(y, kernel, mode="full")[:len(y)]
    corrected = _dampen_tails(filtered, sr)
    return _apply_in_matching_phrases(y, corrected, starts, matches, n, sr), echo, True


def reduce_room_echo(x, sr):
    """Reduce detected room reflections in mono floating-point speech.

    Unchanged sections retain their original samples. Independent sections
    bound analysis memory and adapt to changes in speaker or mic position.
    """
    report = {"applied": False, "reverb_reduced": False}
    if sr < 8000 or len(x) < round(3.6 * sr):
        return x, report
    sections = (len(x) + 30 * sr - 1) // (30 * sr)
    overlap = round(sr * 1.2)
    result = None
    previous_changed = False
    strongest_gain = 0.0
    for i in range(sections):
        start = i * len(x) // sections
        end = min((i + 1) * len(x) // sections + overlap, len(x))
        part = x[start:end]
        cleaned, echo, diffuse = _correct_section(part, sr)
        changed = echo is not None or diffuse
        if echo is not None and abs(echo[1]) > strongest_gain:
            strongest_gain = abs(echo[1])
            report["echo_delay_ms"] = round(echo[0] * 1000 / sr, 1)
        if changed:
            report["applied"] = True
            report["reverb_reduced"] |= diffuse
            if result is None:
                result = x.copy()
        if changed or previous_changed:
            blend = overlap if i else 0
            if blend:
                weight = np.linspace(0, 1, blend, dtype=np.float32)
                previous = result[start:start + blend]
                previous += (cleaned[:blend] - previous) * weight
            result[start + blend:end] = cleaned[blend:]
        previous_changed = changed
    return (x if result is None else result), report
