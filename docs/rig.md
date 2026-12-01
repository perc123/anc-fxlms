# Test rig

## Hardware
| Role | Device | Settings |
|---|---|---|
| Interface | Roland Rubix24 | 48 kHz; direct monitoring off |
| Noise source (KRK A) | KRK Rokit 5 G4 | EQ flat; volume TODO |
| Anti-noise (KRK B) | KRK Rokit 5 G4 | EQ flat; volume TODO (same as A) |
| Error mic (in 1) | Shure SM57 | gain TODO; phantom off |
| Loopback (out 3 → in 2) | jack cable | line level; gain TODO |
| Computer | Mac Pro, macOS TODO | |

## Geometry
- KRK A → mic: TODO m;  KRK B → mic: TODO m;  heights: TODO
- Acoustic causality margin: (d_A − d_B) / 343 m/s × 48 kHz = TODO samples
- Photo: docs/figures/rig.jpg

## Levels
- Test tone: 200 Hz; level at mic about TODO dB SPL (phone meter, approximate)
- In 1 peak in test B: TODO dBFS

## Measured floor
- Ambient noise on in 1: TODO dBFS RMS
- Tone from KRK A: TODO dBFS RMS
- Measured SNR (measurement floor): TODO dB  (Step 5 assumed 60 dB)