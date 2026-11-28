"""
Click on the map to place a relay and see its radio map, and where on the terrain a relay
would actually help the scripted rovers ("mushrs") reach the base station.

Panels (row 0 at the top, like the Gas Works slide; pixel coords are the env's x, y):
  Left   : terrain, mushr routes, base station, the relay and any pinned positions.
  Middle : radio map for the relay position: downlink (relay = TX, default) or uplink
           (relay = RX, key 'u': what the relay hears from each pixel). The contour is
           the connection threshold.
  Right  : relay suitability heat map. For every candidate pixel p, the fraction of mushr
           route points q that are connected to the BS either directly (q -> BS) or via a
           one-hop relay at p (q -> p AND p -> BS), all with the agent-as-TX convention the
           env uses (maps[tx_y, tx_x, rx_y, rx_x] + calibration offset >= threshold).
           The baseline (direct only) is in the title; the heat map shows what a relay adds.

Mouse : left click in any panel moves the relay there.
Keys  : p pin current position   c clear pins   b jump to the best relay pixel
        u toggle downlink/uplink map   [ ] threshold -/+ 2 dB   q quit

Usage:
    python examples/radio_map_picker.py
    python examples/radio_map_picker.py --scenario conf/scenarios/gasworks.yaml --threshold -82
"""

import argparse
import os
import sys
import time

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import matplotlib.pyplot as plt

from lunar_mesh_env.algorithms import build_radio_model, hm_path, lookup_maps_path
from lunar_mesh_env.scenario import load_scenario

ROUTE_COLORS = ["tab:blue", "tab:purple", "tab:orange", "tab:red"]


def resample(polyline, step=2.0):
    """Points every `step` px of arc length along a polyline."""
    seg = np.hypot(*np.diff(polyline, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    u = np.arange(0.0, cum[-1], step)
    return np.stack([np.interp(u, cum, polyline[:, 0]), np.interp(u, cum, polyline[:, 1])], axis=1)


class Picker:
    def __init__(self, args):
        scn = load_scenario(args.scenario)
        self.map_name = scn["map"]
        maps_path = lookup_maps_path(self.map_name)
        if maps_path is None:
            raise SystemExit(f"No precomputed radio map for {self.map_name} -- run precompute_radio_maps.py first.")
        self.hm = np.load(hm_path(self.map_name))
        model = build_radio_model(self.hm, maps_path)
        self.maps, self.cal = model.maps, float(model.calibration_offset_db)
        self.H, self.W = self.hm.shape
        self.bs = tuple(int(round(v)) for v in (args.bs_pos or scn["bs_pos"] or (self.W // 2, self.H // 2)))
        self.thr = float(args.threshold if args.threshold is not None else
                         (scn["min_dbm_threshold"] if scn["min_dbm_threshold"] is not None else -82.0))
        self.uplink = False
        self.pins = []
        self.pos = (int(args.start_x), int(args.start_y))

        routes = scn["scripted_paths"] or {}
        self.routes = {aid: resample(r.polyline) for aid, r in routes.items()}
        pts, owner = [], []
        for i, p in enumerate(self.routes.values()):
            pts.append(p)
            owner.append(np.full(len(p), i))
        self.route_pts = np.concatenate(pts) if pts else np.zeros((0, 2))
        self.route_owner = np.concatenate(owner) if owner else np.zeros(0, int)

        t0 = time.time()
        print(f"Reading radio maps for {len(self.route_pts)} route points + BS uplink (one-off)...")
        bx, by = self.bs
        qx = np.clip(np.round(self.route_pts[:, 0]).astype(int), 0, self.W - 1)
        qy = np.clip(np.round(self.route_pts[:, 1]).astype(int), 0, self.H - 1)
        self.direct = np.array([float(self.maps[y, x, by, bx]) for x, y in zip(qx, qy)]) + self.cal
        # L[q, y, x]: route point q transmitting, pixel (x, y) receiving
        self.L = np.stack([self.maps[y, x].astype(np.float32) for x, y in zip(qx, qy)]) + self.cal \
            if len(qx) else np.zeros((0, self.H, self.W), np.float32)
        self.bs_up = self.maps[:, :, by, bx].astype(np.float32) + self.cal   # pixel p transmitting, BS receiving
        print(f"  done in {time.time() - t0:.1f}s")

        self.build_figure()
        self.update_heat()
        self.redraw()

    # ------------------------------------------------------------------ data
    def link_down(self, x, y):
        """RSSI map with TX at (x, y), over every receiving pixel."""
        return self.maps[y, x].astype(np.float32) + self.cal

    def link_up(self, x, y):
        """RSSI map with RX at (x, y), over every transmitting pixel."""
        return self.maps[:, :, y, x].astype(np.float32) + self.cal

    def update_heat(self):
        direct_ok = self.direct >= self.thr
        self.baseline = float(direct_ok.mean()) if len(direct_ok) else 0.0
        via = (self.L >= self.thr) & (self.bs_up >= self.thr)[None]
        self.heat = (direct_ok[:, None, None] | via).mean(0) if len(direct_ok) else np.zeros((self.H, self.W))
        self.best = np.unravel_index(int(np.argmax(self.heat)), self.heat.shape)   # (y, x)

    def stats(self):
        x, y = self.pos
        up_bs = float(self.maps[y, x, self.bs[1], self.bs[0]]) + self.cal
        dn_bs = float(self.maps[self.bs[1], self.bs[0], y, x]) + self.cal
        lines = [f"relay ({x},{y}) h={self.hm[y, x]:.1f}m  ->BS {up_bs:.0f} dBm  BS->relay {dn_bs:.0f} dBm "
                 f"(thr {self.thr:.0f})"]
        if len(self.route_pts):
            direct_ok = self.direct >= self.thr
            reach = self.L[:, y, x] >= self.thr
            relay_ok = reach & (up_bs >= self.thr)
            for i, aid in enumerate(self.routes):
                m = self.route_owner == i
                lines.append(f"{aid}: direct {direct_ok[m].mean():.0%}  hears relay {reach[m].mean():.0%}  "
                             f"BS-connected with relay {(direct_ok | relay_ok)[m].mean():.0%}")
        return lines

    # ---------------------------------------------------------------- figure
    def build_figure(self):
        self.fig, self.axes = plt.subplots(1, 3, figsize=(19, 6.5))
        ext = [0, self.W, 0, self.H]
        ax0, ax1, ax2 = self.axes
        ax0.imshow(self.hm, cmap="terrain", extent=ext, origin="lower")
        ax0.set_title("terrain, routes, BS")
        self.im1 = ax1.imshow(np.zeros((self.H, self.W)), cmap="viridis", extent=ext, origin="lower",
                              vmin=-140, vmax=-40)
        self.im2 = ax2.imshow(np.zeros((self.H, self.W)), cmap="magma", extent=ext, origin="lower", vmin=0, vmax=1)
        self.fig.colorbar(self.im1, ax=ax1, fraction=0.046, label="RSSI (dBm)")
        self.fig.colorbar(self.im2, ax=ax2, fraction=0.046, label="route points BS-connected")
        for ax in self.axes:
            for i, p in enumerate(self.routes.values()):
                ax.plot(p[:, 0], p[:, 1], ":", lw=1.4, color=ROUTE_COLORS[i % 4] if ax is ax0 else "white", alpha=.9)
            ax.plot(*self.bs, "^", ms=13, mfc="cyan", mec="black", zorder=5)
            ax.set_xlim(0, self.W)
            # y axis inverted (row 0 at the top) so the view matches the Gas Works slide /
            # satellite photo; coordinates are still the env's (x, row) pixels.
            ax.set_ylim(self.H, 0)
        self.markers = [ax.plot([], [], "o", ms=13, mfc="none", mec="red", mew=2.5, zorder=6)[0] for ax in self.axes]
        self.pin_art = [ax.plot([], [], "s", ms=9, mfc="none", mec="yellow", mew=2, zorder=6)[0] for ax in self.axes]
        self.best_art = ax2.plot([], [], "*", ms=15, mfc="lime", mec="black", zorder=7)[0]
        self.contour = None
        self.title = self.fig.suptitle("", fontsize=10, family="monospace", y=0.995)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.tight_layout(rect=[0, 0, 1, 0.9])

    def redraw(self):
        x, y = self.pos
        rssi = self.link_up(x, y) if self.uplink else self.link_down(x, y)
        self.im1.set_data(rssi)
        self.im2.set_data(self.heat)
        self.axes[1].set_title(("UPLINK: what the relay hears" if self.uplink else "DOWNLINK: relay as TX")
                               + f"  (contour = {self.thr:.0f} dBm)")
        self.axes[2].set_title(f"relay suitability (direct-only baseline {self.baseline:.0%}, "
                               f"best {self.heat.max():.0%} at {self.best[1]},{self.best[0]})")
        if self.contour is not None:
            self.contour.remove()
        self.contour = self.axes[1].contour(rssi, levels=[self.thr], colors="red", linewidths=1.2,
                                            extent=[0, self.W, 0, self.H], origin="lower")
        for m in self.markers:
            m.set_data([x], [y])
        for a in self.pin_art:
            a.set_data([p[0] for p in self.pins], [p[1] for p in self.pins])
        self.best_art.set_data([self.best[1]], [self.best[0]])
        self.title.set_text("\n".join(self.stats()))
        self.fig.canvas.draw_idle()

    # -------------------------------------------------------------- handlers
    def on_click(self, event):
        if event.inaxes in self.axes and event.button == 1 and event.xdata is not None:
            self.pos = (int(np.clip(round(event.xdata), 0, self.W - 1)), int(np.clip(round(event.ydata), 0, self.H - 1)))
            self.redraw()

    def on_key(self, event):
        if event.key == "p":
            self.pins.append(self.pos)
            print("pinned", self.pos, "|", " | ".join(self.stats()))
        elif event.key == "c":
            self.pins.clear()
        elif event.key == "b":
            self.pos = (int(self.best[1]), int(self.best[0]))
        elif event.key == "u":
            self.uplink = not self.uplink
        elif event.key in ("[", "]"):
            self.thr += 2.0 if event.key == "]" else -2.0
            self.update_heat()
        elif event.key == "q":
            plt.close(self.fig)
            return
        self.redraw()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="conf/scenarios/gasworks.yaml")
    p.add_argument("--bs-pos", type=lambda s: tuple(float(v) for v in s.split(",")), default=None,
                   help="override the scenario's BS position, 'x,y'")
    p.add_argument("--threshold", type=float, default=None,
                   help="connection threshold in dBm (default: the scenario's min_dbm_threshold, else -82)")
    p.add_argument("--start-x", type=int, default=79, help="initial relay x (default: hill summit)")
    p.add_argument("--start-y", type=int, default=136)
    args = p.parse_args()
    # Keep a reference: matplotlib holds bound-method callbacks weakly, so a discarded
    # Picker is garbage-collected and its click/key handlers silently disappear.
    picker = Picker(args)
    plt.show()
    del picker


if __name__ == "__main__":
    main()
