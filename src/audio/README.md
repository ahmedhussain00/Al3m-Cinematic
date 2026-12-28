# Original Procedural Soundtrack & SFX — "Earth: The Final Rotation"

## Provenance & Licensing
- **100% original procedural synthesis** generated deterministically (`seed=20261227`) in Python using **NumPy** + **SciPy**, mastered with **FFmpeg EBU R128 `loudnorm`**.
- **Zero copyrighted samples**, zero third-party loops, zero narration, zero speech.
- Free for direct bundling and distribution with *Earth: The Final Rotation* under the repository's terms.

## Technical Specifications
| Property | Value |
|---|---|
| File | `assets/audio/soundtrack.wav` |
| Report | `assets/audio/audio_report.json` |
| Format | 24-bit PCM Stereo WAV (`pcm_s24le`) |
| Sample Rate | `48,000 Hz` |
| Channels | `2` (stereo) |
| Duration | `60.000000 s` (`2,880,000` samples exact) |
| File Size | `17,280,044 bytes` (`17.28 MB`) |
| Integrated Loudness | `-14.4 LUFS` (EBU R128) |
| Loudness Range (LRA) | `12.3 LU` |
| Sample Peak / 4× True Peak | `-1.194 dBFS` / `-1.177 dBFS` (`ebur128: -1.2 dBFS`) |
| Overall RMS | `-16.629 dBFS` |
| Clipped Samples | `0` |
| DC Offset (L / R) | `-0.000035` / `-0.000037` |
| Stereo Correlation (Full) | `+0.4263` (wide stereo, mono-safe) |
| Stereo Correlation (< 120 Hz) | `+0.9675` (zero-phase mono-centered sub) |
| Start Transient (0–20 ms) | `-69.82 dBFS` (click-free fade-in) |
| End Silence (59.85–60.00 s) | `0.0` max abs / `-120.0 dBFS` RMS (absolute digital silence) |

## Musical & DSP Architecture
- **Key center:** D minor / `Dm(add9)` (`D1 = 36.71 Hz`, `A1 = 55.00 Hz`, `D2 = 73.42 Hz`, `F3`, `E4` suspended ninth, tense `Eb2` / `Bb3` rubs during instability and ruins).
- **Mixing buses:**
  - `bus_sub`: strictly mono-centered sub-bass (`24–155 Hz`) for drops, heartbeat ostinato, and drone fundamentals.
  - `bus_score`: alias-free additive stereo supersaws, low brass braams, crystalline glass harmonics, formant choir pads, and felt-piano/sub-bell tones routed through a **4.6 s algorithmic stereo cathedral/space convolution reverb** (`scipy.signal.fftconvolve`).
  - `bus_sfx`: inharmonic FM metallic structural groans, Poisson-scattered concrete/glass debris bursts, thunderclaps, and distant tower collapses routed through a **2.6 s outdoor canyon convolution reverb**.
  - `bus_atmo`: multi-band colored noise beds (wind shear, ocean surf roar, wreckage rumble, cloud-break swoop) swept closed by a **dramatic atmospheric-exit low-pass filter** (`16 kHz → 135 Hz`) during ascent into near-vacuum (46.9–51.4 s).
- **Stereo & Mastering:** zero-phase complementary crossover (`sosfiltfilt` @ 125 Hz) keeping sub-bass phase-coherent while widening mids/highs via Mid/Side processing; gentle `tanh` analog glue saturation; two-pass FFmpeg EBU R128 `loudnorm` (`I=-14.0`, `TP=-1.2`, `LRA=18`) with `alimiter` safety guard; progressive pullback low-pass darkening (55.0–59.6 s); cosine/exponential fade to absolute digital silence by `59.85 s`.

## Synchronized Cue Sheet
| Cue | Window | RMS (dBFS) | Peak (dBFS) | Crest (dB) | Description |
|---|---:|---:|---:|---:|---|
| `01_orbit` | `0.0–10.0 s` | `-22.14` | `-4.58` | `17.56` | Deep D1/A1/D2 cosmic drone, sweeping analog pad, shimmer fifths, crystalline glass pulse, solar-wind whisper, slow swell toward 10 s. |
| `02_city_instability` | `10.0–20.0 s` | `-15.00` | `-1.20` | `13.80` | Atmospheric pressure drop, rising swirling wind shear, FM metallic structural groans, rolling thunder, accelerating heartbeat/timpani ostinato, sharp electric crackle/thunderclap at ~18.6 s, brief breath dip before 20 s. |
| `03_ocean_waves` | `20.0–35.0 s` | `-13.83` | `-1.19` | `12.64` | Massive sub-bass impact drop at 20 s, building multi-band surf roar & doppler rush, gigantic crushing wave break & slam around 27.1 s (sub boom + whitewater burst + concrete/glass debris + metal groan), churning flood rumble & rhythmic brass braams through 35 s. |
| `04_aerial_ruins` | `35.0–45.0 s` | `-18.21` | `-3.21` | `15.00` | Muffled high-altitude howling wind, deep wreckage rumble, haunting dissonant formant choir (`oo`/`oh`/`ah`), two distant collapsing tower impacts (~37.5 s & ~41.5 s), upward harmonic & air riser from 42.3 s. |
| `05_ascent_space` | `45.0–55.0 s` | `-18.55` | `-2.07` | `16.48` | Intense cloud-break air swoop (45–47.5 s), sub punch-through (46.8 s), dramatic atmospheric-exit LPF sweep to near-vacuum, wide `Dm(add9)` resolution + soft choir shimmer over slowing muffled heartbeat sub-pulse. |
| `06_pullback_darkness` | `55.0–60.0 s` | `-25.13` | `-8.76` | `16.37` | Solitary deep felt-piano/sub-bell low harmonic tone (`D2` / `A2` / `D1`), gentle cosmic glass sigh, low-pass darkening, smooth fade to digital silence by `59.85 s`. |

## Regenerating
```bash
python3 src/audio/generate_soundtrack.py
```
Requires Python 3 with `numpy`, `scipy`, and `ffmpeg`/`ffprobe` on `PATH`.
