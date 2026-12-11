"""Generate a Pi 4B (vc4 / bcm2835) IMX477 tuning file for Slow Lamp.

Reads the Pi's installed vc4 scientific tuning file, turns off adaptive
contrast (ce_enable = 0), replaces the tone curve with standard sRGB,
writes integrated/imx477_lamp.json, and prints the matching 4200 K
ColourGains to paste into integrated/fgc_arnab.py.

Usage (on the Pi 4B):
    python3 arnab_scratchpad/camera_tuning/make_vc4_tuning.py
"""

import json
import sys
from pathlib import Path

VC4_CANDIDATES = [
    Path("/usr/share/libcamera/ipa/rpi/vc4/imx477_scientific.json"),
    Path("/usr/share/libcamera/ipa/rpi/vc4/imx477.json"),
]
TARGET_CT_K = 4200.0


def srgb_oetf(u: float) -> float:
    return 12.92 * u if u <= 0.0031308 else 1.055 * (u ** (1.0 / 2.4)) - 0.055


def interp_ct_curve(ct_curve: list, target_k: float) -> tuple[float, float]:
    pts = [
        (ct_curve[i], ct_curve[i + 1], ct_curve[i + 2])
        for i in range(0, len(ct_curve), 3)
    ]
    pts.sort(key=lambda p: p[0])
    if target_k <= pts[0][0]:
        return pts[0][1], pts[0][2]
    if target_k >= pts[-1][0]:
        return pts[-1][1], pts[-1][2]
    for (k0, r0, b0), (k1, r1, b1) in zip(pts, pts[1:]):
        if k0 <= target_k <= k1:
            t = (target_k - k0) / (k1 - k0)
            return r0 + t * (r1 - r0), b0 + t * (b1 - b0)
    raise ValueError(f"Could not interpolate {target_k} K in ct_curve")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    dst = Path(sys.argv[1]) if len(sys.argv) > 1 else repo_root / "integrated" / "imx477_lamp.json"
    src = Path(sys.argv[2]) if len(sys.argv) > 2 else next((p for p in VC4_CANDIDATES if p.exists()), None)

    if src is None or not src.exists():
        sys.exit(
            "Could not find a vc4 imx477 tuning file in /usr/share/libcamera/ipa/rpi/vc4/.\n"
            "Run: ls /usr/share/libcamera/ipa/rpi/vc4/imx477*"
        )

    with open(src) as f:
        data = json.load(f)

    if data.get("target") != "bcm2835":
        sys.exit(f"Expected target 'bcm2835' in {src}, got {data.get('target')!r}")

    gains = None
    contrast_updated = False

    for alg in data["algorithms"]:
        if "rpi.contrast" in alg:
            alg["rpi.contrast"]["ce_enable"] = 0
            gc = alg["rpi.contrast"]["gamma_curve"]
            alg["rpi.contrast"]["gamma_curve"] = [
                v
                for i in range(0, len(gc), 2)
                for v in (gc[i], int(round(srgb_oetf(gc[i] / 65535.0) * 65535)))
            ]
            contrast_updated = True
        if "rpi.awb" in alg and "ct_curve" in alg["rpi.awb"]:
            r_val, b_val = interp_ct_curve(alg["rpi.awb"]["ct_curve"], TARGET_CT_K)
            gains = (round(1.0 / r_val, 2), round(1.0 / b_val, 2))

    if not contrast_updated:
        sys.exit(f"No rpi.contrast block found in {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w") as f:
        json.dump(data, f, indent=4)

    print(f"Source: {src}")
    print(f"Wrote:  {dst}")
    if gains:
        print(f"\n4200 K ColourGains for Pi 4B — replace line 95 of integrated/fgc_arnab.py with:")
        print(
            f'    config = camera.create_still_configuration('
            f'main={{"format": \'RGB888\', "size": (2028, 1520)}}, '
            f'controls={{"AwbEnable": False, "ColourGains": {gains}}})'
        )
    print(f"\nVerify on the Pi:")
    print(f"  rpicam-hello --tuning-file {dst}")


if __name__ == "__main__":
    main()
