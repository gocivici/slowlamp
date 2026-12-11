import json
from pathlib import Path
import numpy as np

src = Path("/usr/share/libcamera/ipa/rpi/vc4/imx477_scientific.json")
dst = Path(__file__).resolve().parents[2] / "integrated" / "imx477_lamp.json"

with open(src) as f:
    data = json.load(f)

def srgb(u):
    return 12.92 * u if u <= 0.0031308 else 1.055 * (u ** (1 / 2.4)) - 0.055

for alg in data["algorithms"]:
    if "rpi.contrast" in alg:
        alg["rpi.contrast"]["ce_enable"] = 0
        gc = alg["rpi.contrast"]["gamma_curve"]
        alg["rpi.contrast"]["gamma_curve"] = [
            v for i in range(0, len(gc), 2)
            for v in (gc[i], int(round(srgb(gc[i] / 65535.0) * 65535)))
        ]
    if "rpi.awb" in alg:
        ct = np.array(alg["rpi.awb"]["ct_curve"]).reshape(-1, 3)
        r = np.interp(4200, ct[:, 0], ct[:, 1])
        b = np.interp(4200, ct[:, 0], ct[:, 2])
        gains = (round(1 / r, 2), round(1 / b, 2))

with open(dst, "w") as f:
    json.dump(data, f, indent=4)

print(f"Wrote {dst}")
print(f'Line 95: config = camera.create_still_configuration(main={{"format": \'RGB888\', "size": (2028, 1520)}}, controls={{"AwbEnable": False, "ColourGains": {gains}}})')
print(f"Test:    rpicam-hello --tuning-file {dst}")
