#!/usr/bin/env python3
"""'Still About You' — fully local synthesis (no samples, no AI vocal model).

Original composition in A minor, ~100 BPM, ~210 s. All sound is synthesized
here with numpy/scipy:
  - Pads: detuned additive saws through a lowpass, slow attack.
  - Guitars: additive plucks (Karplus-Strong-style harmonic decay).
  - Bass: sine + triangle 8th-note pulse on chord roots.
  - Drums: synthesized kick / snare / hats.
  - Vocal: formant-based sung vocal — a harmonic source with vibrato and
    portamento, shaped by vowel formant filters (a/e/i/o/u), one note per
    word, following an original melody in A minor. No real singer's voice
    is cloned or imitated; the vocal is an original synthesized voice.
  - Space: convolution reverb from a generated stereo impulse response.

Lyrics: lyrics.txt (original). Melody: original, written for this song.
"""
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, fftconvolve

SR = 44100
DUR = 210.0
N = int(SR * DUR)
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- helpers
def midi(m):
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def adsr(n, attack=0.02, release=0.08, sustain=0.9):
    env = np.ones(n)
    a = max(1, int(attack * SR))
    r = max(1, int(release * SR))
    env[:a] = np.linspace(0, 1, a)
    env[-r:] = np.linspace(sustain, 0, r)
    env[a:-r or None] = sustain
    return env


def add_at(mix, t0, sig):
    s = int(t0 * SR)
    e = s + len(sig)
    if s >= len(mix) or e <= 0:
        return
    s0, e0 = max(0, s), min(len(mix), e)
    mix[s0:e0] += sig[s0 - s:e0 - s]


def lowpass(x, cutoff):
    sos = butter(2, cutoff, btype="lowpass", fs=SR, output="sos")
    return sosfilt(sos, x)


def bandpass(x, freq, q=8):
    sos = butter(2, [freq * (1 - 1 / (2 * q)), freq * (1 + 1 / (2 * q))],
                 btype="bandpass", fs=SR, output="sos")
    return sosfilt(sos, x)


# ---------------------------------------------------------------- sections
# chord cycle (4.8 s per chord): Am, F, C, G
CHORDS = [
    [45, 48, 52, 57, 60],  # Am
    [41, 45, 48, 53, 57],  # F
    [48, 52, 55, 60, 64],  # C
    [43, 47, 50, 55, 59],  # G
]
CHORD_LEN = 4.8


def chord_at(t):
    return CHORDS[int(t // CHORD_LEN) % 4]


# drum intensity per section (t in seconds)
def drums_level(t):
    if t < 8:
        return 0.0
    if t < 38:
        return 0.45   # verse 1: kick only
    if t < 68:
        return 0.7    # verse 2
    if t < 98:
        return 1.0    # chorus 1
    if t < 128:
        return 0.7    # verse 3
    if t < 158:
        return 1.0    # chorus 2
    if t < 182:
        return 0.4    # bridge: light
    if t < 204:
        return 1.0    # chorus 3
    return 0.0        # outro


# ---------------------------------------------------------------- voices
def saw_harmonics(freq, dur, n_harm=8, decay=0.9):
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for h in range(1, n_harm + 1):
        out += (decay ** (h - 1)) / h * np.sin(2 * np.pi * freq * h * t)
    return out


def pad_note(m, t0, t1):
    dur = t1 - t0
    n = int(dur * SR)
    tone = np.zeros(n)
    for det in (-4, 0, 4):
        f = midi(m) * 2.0 ** (det / 1200.0)
        tone += saw_harmonics(f, dur, n_harm=6) / 3.0
    tone = lowpass(tone, 900)
    env = np.ones(n)
    a, r = int(1.5 * SR), int(2.0 * SR)
    a = min(a, n // 2)
    r = min(r, n - a)
    env[:a] = np.linspace(0, 1, a)
    env[-r:] = np.linspace(1, 0, r)
    return tone * env * 0.02


def pluck_note(m, t0, dur=1.4):
    f = midi(m)
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for h in range(1, 11):
        out += (0.85 ** (h - 1)) / h * np.sin(2 * np.pi * f * h * t)
    env = np.exp(-t * (2.2 + 0.35 * (f / 220.0)))
    return out * env * 0.12


def bass_note(m, t0, dur=0.55):
    f = midi(m - 12)
    n = int(dur * SR)
    t = np.arange(n) / SR
    sig = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * 2 * f * t)
    env = np.exp(-t * 4.0)
    env[: int(0.01 * SR)] = np.linspace(0, 1, int(0.01 * SR))
    return sig * env * 0.18


def kick(t0):
    n = int(0.22 * SR)
    t = np.arange(n) / SR
    f = 130 - 85 * (t / 0.22)
    phase = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(phase) * np.exp(-t * 22) * 0.45


def snare(t0):
    n = int(0.14 * SR)
    noise = rng.standard_normal(n)
    body = np.sin(2 * np.pi * 190 * np.arange(n) / SR)
    sig = 0.6 * lowpass(noise, 1800) * np.exp(-np.arange(n) / SR * 30) + \
        0.25 * body * np.exp(-np.arange(n) / SR * 25)
    return sig * 0.25


def hat(t0, open_=False):
    n = int((0.09 if open_ else 0.04) * SR)
    noise = rng.standard_normal(n)
    sos = butter(2, 8000, btype="highpass", fs=SR, output="sos")
    sig = sosfilt(sos, noise) * np.exp(-np.arange(n) / SR * (25 if open_ else 70))
    return sig * 0.08


# ---------------------------------------------------------------- vocal
FORMANTS = {
    "a": [(730, 1.0), (1090, 0.6), (2440, 0.35)],
    "e": [(530, 1.0), (1840, 0.6), (2480, 0.35)],
    "i": [(270, 1.0), (2290, 0.6), (3010, 0.35)],
    "o": [(570, 1.0), (840, 0.6), (2410, 0.35)],
    "u": [(300, 1.0), (870, 0.6), (2240, 0.35)],
}


def vowel_of(word):
    w = word.lower().strip(".,'!?")
    if "oo" in w or "ou" in w:
        return "u"
    if "ee" in w or "ea" in w:
        return "i"
    for ch in w:
        if ch in "aeiou":
            return ch
    return "a"


VERSE_MEL = [57, 60, 62, 64, 62, 60, 57, 55, 57, 60, 64, 62, 60, 57, 55, 57]
CHORUS_MEL = [64, 67, 69, 67, 64, 62, 64, 67, 69, 71, 69, 67, 64, 62, 60, 64]
BRIDGE_MEL = [57, 60, 62, 64, 65, 64, 62, 60, 59, 60, 62, 64]
OUTRO_MEL = [64, 62, 60, 57]


def section_of(idx):
    # sections in lyric order: V, V, C, V, C, B, C, O
    return ["V", "V", "C", "V", "C", "B", "C", "O"][idx]


def vocal_note(m, t0, dur, prev_m, vowel):
    f0 = midi(m)
    prev_f0 = midi(prev_m) if prev_m else f0
    n = int(dur * SR)
    t = np.arange(n) / SR
    # portamento (30 ms glide) + vibrato ramping in after 120 ms
    glide = np.minimum(1.0, t / 0.03)
    base = prev_f0 + (f0 - prev_f0) * glide
    vib = np.where(t > 0.12, 1 - np.exp(-(t - 0.12) * 12), 0) \
        * 0.35 * np.sin(2 * np.pi * 5.5 * t)
    freq = base * 2.0 ** (vib / 12.0)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    src = np.zeros(n)
    for h in range(1, 11):
        src += (0.8 ** (h - 1)) / h * np.sin(h * phase)
    src += 0.015 * rng.standard_normal(n)  # breath
    env = adsr(n, attack=0.05, release=0.08, sustain=0.9)
    src *= env
    out = np.zeros(n)
    for freq_f, gain in FORMANTS[vowel]:
        out += gain * bandpass(src, freq_f)
    return out * 0.55


def pad_gain(t):
    if t < 8:
        return 0.55
    if t < 68 or 98 <= t < 128:
        return 0.85
    if 158 <= t < 182:
        return 0.7
    if t >= 204:
        return 0.5
    return 1.0


# ---------------------------------------------------------------- build
def main():
    mix = np.zeros(N)
    wet = np.zeros(N)  # reverb send bus

    # --- pads + arpeggio + bass (chord grid) ---
    t = 0.0
    while t < DUR:
        ch = chord_at(t)
        t1 = min(DUR, t + CHORD_LEN)
        for m in ch:
            pn = pad_note(m, t, t1 + 1.0) * pad_gain(t)
            add_at(mix, t, pn)
            add_at(wet, t, pn * 0.4)
        # arpeggio 8ths across the chord tones
        arp = [ch[0] + 12, ch[2] + 12, ch[1] + 12, ch[3], ch[2], ch[4]]
        at = t + (4.0 if t < 4 else 0.0)
        i = 0
        while at < t1:
            note = pluck_note(arp[i % len(arp)], at)
            add_at(mix, at, note)
            add_at(wet, at, note * 0.35)
            at += 0.3
            i += 1
        # bass 8ths on the root
        bt = t
        while bt < t1:
            bn = bass_note(ch[0], bt)
            add_at(mix, bt, bn)
            bt += 0.6
        t = t1

    # --- drums ---
    beat = 0.6  # 100 BPM
    tt = 0.0
    bar = 0
    while tt < DUR:
        lvl = drums_level(tt)
        if lvl > 0:
            b = int(round(tt / beat)) % 4
            if b in (0, 2):
                add_at(mix, tt, kick(tt) * lvl)
            if b in (1, 3) and lvl >= 0.7:
                add_at(mix, tt, snare(tt) * lvl)
                add_at(wet, tt, snare(tt) * 0.25 * lvl)
            if lvl >= 0.7:
                add_at(mix, tt + 0.3, hat(tt) * lvl)
            if b == 3 and lvl >= 1.0:
                add_at(mix, tt + 0.3, hat(tt, open_=True) * lvl)
        tt += beat

    # --- vocal ---
    sections = []
    cur = None
    for raw in open("lyrics.txt", encoding="utf-8"):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("["):
            cur = line.strip("[]")
            sections.append((cur, []))
        else:
            sections[-1][1].append(line)
    line_t = 8.0
    prev_m = None
    for si, (name, lines) in enumerate(sections):
        mel = {"verse": VERSE_MEL, "chorus": CHORUS_MEL,
               "bridge": BRIDGE_MEL, "outro": OUTRO_MEL}[name]
        mi = 0
        for line in lines:
            words = line.split()
            span = 6.2
            per = span / max(1, len(words))
            for wi, w in enumerate(words):
                m = mel[mi % len(mel)]
                mi += 1
                dur = per * 0.92
                note = vocal_note(m, line_t + wi * per, dur, prev_m,
                                  vowel_of(w))
                add_at(mix, line_t + wi * per, note)
                add_at(wet, line_t + wi * per, note * 0.5)
                prev_m = m
            line_t += span

    # --- reverb: convolution with generated stereo impulse ---
    ir_len = int(2.0 * SR)
    ir_t = np.arange(ir_len) / SR
    decay = np.exp(-ir_t * 2.8)
    ir_l = rng.standard_normal(ir_len) * decay
    ir_r = rng.standard_normal(ir_len) * decay
    wet_l = fftconvolve(wet, ir_l, mode="same") * 0.35
    wet_r = fftconvolve(wet, ir_r, mode="same") * 0.35

    stereo = np.stack([mix + wet_l, mix + wet_r], axis=1)
    # gentle master: tanh soft clip + normalize to -1 dB peak
    stereo = np.tanh(stereo * 0.9)
    peak = np.max(np.abs(stereo))
    stereo = stereo / peak * 0.89
    wavfile.write("about_you_answer.wav",
                  SR, (stereo * 32767).astype(np.int16))
    print("wrote about_you_answer.wav, peak", round(float(peak), 3),
          "rms", round(float(np.sqrt(np.mean(stereo ** 2))), 4))


if __name__ == "__main__":
    main()
