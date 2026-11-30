"""LinkedIn clip for post 4: the microphone hid a 9 dB loss.

Plots the published results of configs/step3_phase_error_sweep_snr60.yaml
(docs/results.md, Finding 2): true vs measured steady-state attenuation at a
60 dB sensor SNR, mean of 5 seeds, negative phase-error side.

    python post4_clip.py   -> post4_floor.mp4 + post4_cover.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation

# phase error (deg): (true dB, measured dB); None = diverged
DATA = [
    (0.0, 73.71, 59.65),
    (22.5, 73.06, 59.62),          # negative-phase side shown (the larger loss)
    (45.0, 70.91, 59.50),
    (67.5, 64.77, 58.65),
    (90.0, None, None),
]
FLOOR = 60.0
FPS, HOLD_S, FADE_S, END_S = 30, 2.3, 0.6, 2.2
OUT, COVER = Path("post4_floor.mp4"), Path("post4_cover.png")
TRUE_C, MEAS_C, BAD, GREY = "#1b6e9e", "#1b9e77", "#d95f02", "#9a9a9a"


def main():
    plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(7.2, 9.0), dpi=150)
    fig.text(0.5, 0.955, "My microphone hid a 9 dB loss.", ha="center",
             va="center", fontsize=21, fontweight="bold")
    fig.text(0.5, 0.905, "Same controller, worse speaker-path model.\n"
             "What the air gets vs what the mic reports.",
             ha="center", va="center", fontsize=12, color="#555")
    state_txt = fig.text(0.5, 0.835, "", ha="center", fontsize=16, fontweight="bold")

    ax = fig.add_axes([0.16, 0.25, 0.76, 0.54])
    ax.set_xlim(-0.6, 2.0); ax.set_ylim(0, 82)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["true\n(in the air)", "measured\n(at the mic)"], fontsize=13)
    ax.set_ylabel("noise cancelled (dB)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.axhline(FLOOR, color=GREY, ls="--", lw=1.5)
    ax.text(1.42, FLOOR, "sensor floor\n(60 dB SNR)", ha="left", va="center",
            fontsize=10, color="#666")
    # reference marks at 0 deg
    ref_true, ref_meas = DATA[0][1], DATA[0][2]
    ax.hlines(ref_true, -0.38, 0.38, colors=TRUE_C, lw=1.2, ls=":")
    ax.hlines(ref_meas, 0.62, 1.38, colors=MEAS_C, lw=1.2, ls=":")
    ax.text(-0.42, ref_true, "at 0°", ha="right", va="center", fontsize=9, color="#777")
    bars = ax.bar([0, 1], [ref_true, ref_meas], width=0.62,
                  color=[TRUE_C, MEAS_C], zorder=2)
    lbl_true = ax.text(0, 0, "", ha="center", fontsize=17, fontweight="bold")
    lbl_meas = ax.text(1, 0, "", ha="center", fontsize=17, fontweight="bold")
    div_txt = ax.text(0.5, 30, "", ha="center", va="center", fontsize=28,
                      fontweight="bold", color=BAD)

    fig.text(0.335, 0.165, "loss in the air", ha="center", fontsize=12, color="#555")
    fig.text(0.63, 0.165, "loss the mic sees", ha="center", fontsize=12, color="#555")
    d_true = fig.text(0.335, 0.105, "", ha="center", fontsize=28, fontweight="bold")
    d_meas = fig.text(0.63, 0.105, "", ha="center", fontsize=28, fontweight="bold")
    fig.text(0.5, 0.035, "FxLMS, 125 Hz tone, 5 seeds, simulated 60 dB sensor SNR. "
             "Noise-free, the same runs\nreported 255 dB. Negative phase-error side shown.",
             ha="center", fontsize=8.5, color="#777")

    hold, fade = int(HOLD_S * FPS), int(FADE_S * FPS)
    seg = hold + fade
    n_frames = seg * (len(DATA) - 1) + hold + int(END_S * FPS)

    def vals(i):
        ph, t, m = DATA[i]
        return ph, (0.0 if t is None else t), (0.0 if m is None else m), t is None

    def draw(frame):
        i = min(frame // seg, len(DATA) - 1)
        k = frame - i * seg
        ph_a, ta, ma, da = vals(i)
        if i < len(DATA) - 1 and k >= hold:
            ph_b, tb, mb, db = vals(i + 1)
            u = (k - hold) / fade
            u = u * u * (3 - 2 * u)
        else:
            ph_b, tb, mb, db, u = ph_a, ta, ma, da, 0.0
        t = (1 - u) * ta + u * tb
        m = (1 - u) * ma + u * mb
        diverged = (db if u > 0.5 else da)
        ph = ph_b if u > 0.5 else ph_a

        bars[0].set_height(t); bars[1].set_height(m)
        state_txt.set_text(f"speaker-path model off by {ph:g}°")
        state_txt.set_color(BAD if diverged else "black")
        if diverged:
            for b in bars:
                b.set_color(BAD)
            lbl_true.set_text(""); lbl_meas.set_text("")
            div_txt.set_text("DIVERGED\nboth see it")
            d_true.set_text("—"); d_meas.set_text("—")
            d_true.set_color(BAD); d_meas.set_color(BAD)
        else:
            bars[0].set_color(TRUE_C); bars[1].set_color(MEAS_C)
            div_txt.set_text("")
            lbl_true.set_position((0, t + 1.5)); lbl_true.set_text(f"{t:.1f}")
            lbl_meas.set_position((1, max(m, FLOOR) + 2.5)); lbl_meas.set_text(f"{m:.1f}")
            lt, lm = t - ref_true, m - ref_meas
            d_true.set_text(f"{lt:+.1f} dB" if abs(lt) > 0.05 else "0 dB")
            d_meas.set_text(f"{lm:+.1f} dB" if abs(lm) > 0.05 else "0 dB")
            d_true.set_color(BAD if lt < -3 else TRUE_C)
            d_meas.set_color(MEAS_C)
        return []

    anim = FuncAnimation(fig, draw, frames=n_frames, blit=False)
    anim.save(OUT, writer=FFMpegWriter(fps=FPS, bitrate=4000,
                                       extra_args=["-pix_fmt", "yuv420p"]))
    draw(seg * 3)        # 67.5 deg state: the point of the post
    fig.savefig(COVER, dpi=150)
    print(f"Saved {OUT} and {COVER}")


if __name__ == "__main__":
    main()
