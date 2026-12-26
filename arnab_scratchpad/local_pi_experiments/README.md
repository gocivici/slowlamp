# Local Pi 5 Capture Experiments

Standalone headless capture node running on a Raspberry Pi 5 + HQ Camera (`imx477`) — no LEDs, GPIO, animation, or GUI window. Captures every 30 minutes (after a 5-minute boot delay) and saves both the production 5-colour foreground-diff archive (`archive.png`) and full lossless images + whole-image 5-colour palettes for offline analysis.

## Files in This Folder

- [`capture_only.py`](capture_only.py) — headless 30-minute capture & dual 5-colour palette extractor (matches `integrated/fgc_arnab.py` & `integrated/cover.py`).
- [`preview_server.py`](preview_server.py) — live MJPEG focus/framing server on port `8080` (`http://192.168.0.102:8080`) with a live Laplacian sharpness score.
- [`slowlamp-capture.service`](slowlamp-capture.service) — systemd unit installed at `/etc/systemd/system/slowlamp-capture.service` (auto-starts on boot with `--start-delay-min 5 --interval-min 30`).

## Pi Connection

- **Host:** `192.168.0.102` (or `slowlamp.local`, MAC `2c:cf:67:9a:57:d4`)
- **Wi-Fi SSID:** `VM9890967` (regulatory domain `GB`)
- **SSH login:** `slowlamp` / `slowlamp`
- **OS:** Raspberry Pi OS 64-bit (`2025-11-24`) with `python3-opencv`, `python3-picamera2`, `python3-numpy`, `python3-pil`

```bash
ssh slowlamp@192.168.0.102
```

## Camera & Extraction Settings

- **Schedule:** waits **5 minutes** after startup/plug-in, takes the baseline photo, then captures **every 30 minutes**.
- **Camera:** `2028×1520` RGB888, Pi 5 tuning file `/home/slowlamp/slowlamp/imx477_lamp.json` (copy of `integrated/imx477_lamp.json`, adaptive contrast off, sRGB curve), fixed **4200 K** white balance (`ColourGains: (3.04, 1.66)`), 3-exposure Mertens fusion (`1 s`, `0.25 s`, `0.0625 s`, `AnalogueGain: 1.0`).
- **Extraction:** production CIELAB 5-colour extraction (`k=5`, `OVERSAMPLE_FACTOR=3`, `MIN_SPREAD_DIST=12`, highest-chroma vibrant + 4 supplemental) for both foreground diff (`max_channel_diff >= 13`) and whole image (`--whole-max-pixels 200000`).

## Output Folder on the Pi (`/home/slowlamp/slowlamp_captures/`)

| File | Contents |
|---|---|
| `archive.png` | Production 4×3-block PNG archive (5 foreground-diff colours, atomic write; compatible with `cover.py` and `arnab_scratchpad/visualizer/`) |
| `whole_archive.png` | Same 4×3-block PNG format for the 5 whole-image colours |
| `traces.txt` | Production `Trace` text log (compatible with `visualizer/`) |
| `records.jsonl` | Structured JSON log with timestamps, image filenames, and both 5-colour palettes |
| `images/YYYYMMDD_HHMMSS.png` | Full-resolution (`2028×1520`) lossless RGB PNG for every capture |
| `capture.log` | Service stdout/stderr log |

*(Earlier unfocused shots were moved aside to `/home/slowlamp/slowlamp_captures_old_unfocused_*`.)*

## Grabbing the Folder & Checking Images (Over Wi-Fi)

### Check what's on the Pi right now
```bash
# List archives, logs, and captured images
ssh slowlamp@192.168.0.102 "ls -lh ~/slowlamp_captures ~/slowlamp_captures/images"

# Check service status, temperature, power flags, and latest log lines
ssh slowlamp@192.168.0.102 "systemctl is-active slowlamp-capture; vcgencmd measure_temp; vcgencmd get_throttled; tail -n 10 ~/slowlamp_captures/capture.log"
```

### Copy the entire capture folder to your Mac
**Incremental sync (recommended — only downloads new/updated files):**
```bash
rsync -avz --progress slowlamp@192.168.0.102:~/slowlamp_captures/ ~/Desktop/slowlamp_captures/
```

**Simple full copy (`scp`):**
```bash
scp -r slowlamp@192.168.0.102:~/slowlamp_captures ~/Desktop/
```

**Grab just the archives + JSONL (skip the multi-MB images):**
```bash
scp slowlamp@192.168.0.102:~/slowlamp_captures/{archive.png,whole_archive.png,traces.txt,records.jsonl} ~/Desktop/
```

## Live Focus Preview (`http://192.168.0.102:8080`)

Pause the 30-minute capture and start the live MJPEG focus server:
```bash
ssh slowlamp@192.168.0.102 "sudo systemctl stop slowlamp-capture && sudo systemd-run --unit=slowlamp-preview --uid=slowlamp /usr/bin/python3 -u /home/slowlamp/slowlamp/preview_server.py"
```

Stop the live preview and resume the 30-minute capture:
```bash
ssh slowlamp@192.168.0.102 "sudo systemctl stop slowlamp-preview; sudo systemctl start slowlamp-capture"
```

## Updating / Redeploying From This Repo

```bash
scp arnab_scratchpad/local_pi_experiments/capture_only.py arnab_scratchpad/local_pi_experiments/preview_server.py slowlamp@192.168.0.102:~/slowlamp/
scp arnab_scratchpad/local_pi_experiments/slowlamp-capture.service slowlamp@192.168.0.102:/tmp/
ssh slowlamp@192.168.0.102 "sudo mv /tmp/slowlamp-capture.service /etc/systemd/system/slowlamp-capture.service && sudo systemctl daemon-reload && sudo systemctl enable --now slowlamp-capture && sync"
```

## Safe Shutdown & Hardware Notes

- **Clean shutdown before unplugging** (wait ~10 s until the Pi 5 LED turns solid red):
  ```bash
  ssh slowlamp@192.168.0.102 "sync && sudo poweroff"
  ```
- **Power:** Use a direct wall USB-C adapter (5V 3A–5A, no USB dongle/hub). Solid **red** LED on Pi 5 = standby (press the tiny power button next to the LED to wake).
- **Surface:** Always keep a non-conductive layer (cardboard, wood, plastic) underneath the bare Pi PCB — never place it directly on bare metal/aluminium.
- **Verified live (2026-12-26 16:32):** `slowlamp-capture.service` `enabled` & `active`, `35.1°C`, baseline `images/20261226_162536.png` (`3.2 MB`) saved cleanly (`vcgencmd get_throttled` showed historical boot flag `0x50000`, `0` currently).
