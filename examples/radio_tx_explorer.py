"""
Interactive explorer for the radio model's NN-conditioning noise / reciprocity question
(see the "A* radio-tuned vs uplink-tuned" investigation in chat history).

Three panels, redrawn live as you move a transmitter cursor with the arrow keys:
  Left:   bs_radio_map  — the base station's own downlink map (BS-as-TX, fixed).
  Right:  a same-kind "downlink" map, but for TX = the cursor's current position
          (generate_map(cursor_pos) — one coherent NN/lookup forward pass, so it's
          smooth, just like the left panel, only for a different transmitter).
  Diff:   left - right, so you can watch how much two different transmitters'
          *own* smooth maps disagree, as a function of cursor position — including
          how large a jump one arrow-key step can produce (the per-TX-position
          inconsistency across the array's un-smoothed axis).
  If the cursor lands exactly on the BS's own position, the right panel should
  reduce to (approximately) the left panel if the model were perfectly
  self-consistent/reciprocal; any remaining gap there is pure model noise, not a
  reciprocity effect, since generate_map(bs_pos) == bs_radio_map by construction
  only at that exact pixel -- elsewhere it's probing the same reciprocity question
  manually explored in chat (mean|diff|, correlation shown live in the title).

Usage:
    python examples/radio_tx_explorer.py --map hm_26
    python examples/radio_tx_explorer.py --map hm_26 --bs-x 128 --bs-y 128 --start-x 64 --start-y 64

Arrow keys move the cursor by --step pixels (default 4); Shift not required, hold
an arrow key's matching single press repeatedly. 'r' resets the cursor to the BS
position (so you can directly check the reciprocity question at that one point).
"""

import argparse
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import matplotlib.pyplot as plt

from lunar_mesh_env.algorithms import build_radio_model, hm_path, lookup_maps_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", type=str, default="hm_26")
    p.add_argument("--bs-x", type=float, default=128.0)
    p.add_argument("--bs-y", type=float, default=128.0)
    p.add_argument("--start-x", type=float, default=64.0)
    p.add_argument("--start-y", type=float, default=64.0)
    p.add_argument("--step", type=int, default=4, help="pixels moved per arrow-key press")
    args = p.parse_args()

    maps_path = lookup_maps_path(args.map)
    if maps_path is None:
        raise SystemExit(f"No precomputed radio map for {args.map} -- run examples/precompute_radio_maps.py first.")
    radio_model = build_radio_model(np.load(hm_path(args.map)), maps_path)

    bs_pos = [args.bs_x, args.bs_y]
    cursor = [args.start_x, args.start_y]

    left_map = radio_model.generate_map(tuple(bs_pos), "5.8")
    vmin, vmax = left_map.min(), left_map.max()  # fixed scale, set once from the BS map

    # Uplink map (see radio_tx_explorer's module docstring / chat history): fixed BS-as-RX,
    # scanning TX across the whole map -- one pixel from each of 65536 independently
    # generated slabs, so unlike the other three panels this one is static (doesn't change
    # as the cursor moves) and genuinely noisy, not just a different smooth map.
    bx = int(round(float(np.clip(bs_pos[0], 0, radio_model.width  - 1))))
    by = int(round(float(np.clip(bs_pos[1], 0, radio_model.height - 1))))
    uplink_map = radio_model.maps[:, :, by, bx].astype(np.float32) + radio_model.calibration_offset_db

    fig, axes = plt.subplots(1, 4, figsize=(21, 5.2))
    im_left = axes[0].imshow(left_map, cmap="viridis", vmin=vmin, vmax=vmax, origin="lower")
    axes[0].plot(bs_pos[0], bs_pos[1], "r*", markersize=15)
    axes[0].set_title("BS's own downlink map (fixed, BS-as-TX)")
    plt.colorbar(im_left, ax=axes[0], label="dBm", fraction=0.046)

    right_map = radio_model.generate_map(tuple(cursor), "5.8")
    im_right = axes[1].imshow(right_map, cmap="viridis", vmin=vmin, vmax=vmax, origin="lower")
    axes[1].plot(bs_pos[0], bs_pos[1], "r*", markersize=15)
    (cursor_dot,) = axes[1].plot(cursor[0], cursor[1], "w+", markersize=16, markeredgewidth=2)
    axes[1].set_title("Downlink map if TX were at the cursor")
    plt.colorbar(im_right, ax=axes[1], label="dBm", fraction=0.046)

    diff = left_map - right_map
    dmax = max(np.abs(diff).max(), 1e-6)
    im_diff = axes[2].imshow(diff, cmap="RdBu_r", vmin=-dmax, vmax=dmax, origin="lower")
    axes[2].set_title("Difference (BS map − cursor map)")
    cbar_diff = plt.colorbar(im_diff, ax=axes[2], label="dB", fraction=0.046)

    im_uplink = axes[3].imshow(uplink_map, cmap="viridis", vmin=vmin, vmax=vmax, origin="lower")
    axes[3].plot(bs_pos[0], bs_pos[1], "r*", markersize=15)
    (uplink_cursor_dot,) = axes[3].plot(cursor[0], cursor[1], "w+", markersize=16, markeredgewidth=2)
    axes[3].set_title("Uplink map (fixed, BS-as-RX) + cursor")
    plt.colorbar(im_uplink, ax=axes[3], label="dBm", fraction=0.046)

    instructions = fig.text(
        0.5, 0.015,
        "Arrow keys: move transmitter cursor (step=%d px)   |   r: snap cursor to BS position   |   q: quit"
        % args.step,
        ha="center", fontsize=10, color="dimgray",
    )

    def stats_title():
        mean_abs = np.abs(diff).mean()
        corr = np.corrcoef(left_map.ravel(), right_map.ravel())[0, 1]
        dist = np.hypot(cursor[0] - bs_pos[0], cursor[1] - bs_pos[1])
        fig.suptitle(
            f"map={args.map}  cursor=({cursor[0]:.0f},{cursor[1]:.0f})  "
            f"dist-to-BS={dist:.1f}px  mean|diff|={mean_abs:.2f} dB  corr={corr:.3f}",
            fontsize=12,
        )

    stats_title()
    plt.tight_layout(rect=[0, 0.04, 1, 0.95])

    def redraw():
        nonlocal diff
        right_map = radio_model.generate_map(tuple(cursor), "5.8")
        im_right.set_data(right_map)
        cursor_dot.set_data([cursor[0]], [cursor[1]])
        uplink_cursor_dot.set_data([cursor[0]], [cursor[1]])
        diff = left_map - right_map
        im_diff.set_data(diff)
        dmax = max(np.abs(diff).max(), 1e-6)
        im_diff.set_clim(-dmax, dmax)
        stats_title()
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key == "right":
            cursor[0] = min(255.0, cursor[0] + args.step)
        elif event.key == "left":
            cursor[0] = max(0.0, cursor[0] - args.step)
        elif event.key == "up":
            cursor[1] = min(255.0, cursor[1] + args.step)
        elif event.key == "down":
            cursor[1] = max(0.0, cursor[1] - args.step)
        elif event.key == "r":
            cursor[0], cursor[1] = bs_pos[0], bs_pos[1]
        elif event.key == "q":
            plt.close(fig)
            return
        else:
            return
        redraw()

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()


if __name__ == "__main__":
    main()
