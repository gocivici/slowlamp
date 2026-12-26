# Open issues (updated 2026-12-26)

Code checked on `origin/main` at `0fbea03`. Line numbers are in
`integrated/fgc_arnab.py` at that commit unless another file is named.
(Remaining fix details formerly in `notes_for_yumeng.md` are folded in below.)

## Done

- Gamma: `oklab_to_linear_255` returns linear values (`helper_classes.py`
  491-495, called at 863), and `Calibration/test_lut_with_window.py` sends linear.
- Empty captures no longer queue white; they reuse the last trace (550-559),
  so the panel holds its colours when nothing changes.
- Config is now 60-minute hours and 1 fps (note: check `exposure_time` bracket
  at line 88 vs. 7-exposure list on line 87 if switching off test bracket).
- Moon and held frames are now sent twice (914, 941, 1041; one send at 980
  still single — see Panel below).
- Change detector reference now updates on every capture; the hourly record
  compares with the image from an hour earlier.
- White fallback had 4 values, now 3 (`kmeans_lab_medoids_spread.py` 77, 348).
- Calibration replaced by the scripts in `Calibration/`; precheck checks
  clipping per reading; calibration complete (Arnab, 2026-12-02).
- Palette clustering in true Lab (`kmeans_lab_medoids_spread.py` 9, `23a86e3`).
- Blue diff threshold bias fixed (`fgc_arnab.py` 322: per-channel max >= 13
  instead of greyscale + <5, which needed 40/255 for blue; `72ad78c`).
- Full 16-bit drive (`fgc_arnab.py` 869: `rgb_full*257` instead of `*255`;
  `72ad78c`).
- Pi 4B tuning file (`integrated/imx477_lamp_4b.json`, `bcm2835`, `ce_enable: 0`,
  sRGB tone curve) wired into `integrated/config.json` (`0fbea03`).
- White balance fixed at 4200 K (`fgc_arnab.py` 96-97: `ColourGains` (3.04, 1.66);
  `0fbea03`).
- Brightness register locked at calibrated `6` (`fgc_arnab.py` 872-875:
  `animation_plan[:, i] = 6`; `0fbea03`). Note: moon frames are still saved at
  brightness `2` (`moon_shape_extraction/moon_masking.py`) — decide whether to
  keep `2` as a dim display or move to `6`.
- Quiet hours no longer save empty white records (`fgc_arnab.py` 578:
  `and supplemental_counts[0] > 0`; `0fbea03`).
- Empty check moved above `update_color` in `generate_frame_from_trace_tracks`
  (`fgc_arnab.py` 742-749; `0fbea03`).
- `oklab_to_srgb_255` renamed to `oklab_to_linear_255` (`helper_classes.py`
  491-495, `fgc_arnab.py` 863; `0fbea03`).
- Linear RGB clamping in `oklab_to_linear_255` (`helper_classes.py` 491-493:
  replaced `gamut_map_oklab_perceptual` with
  `np.clip(oklab_to_linear_srgb(oklab_vec), 0.0, 1.0)`).

## Colours: camera → PNG → gradient → LED

### Noted for later

- **Ambient smoothing:** `ColorTrack.update_color` (`helper_classes.py` 152) is
  still `alpha = 0.8` instead of `1.0` (Arnab will update later).
- **Colour extraction improvements** (from 2026-12-12 analysis):
  - Pixel counts only cover 5 of 15 oversampled clusters (20-35% of foreground),
    which can undercount real objects up to 50× (`Test-2A/2B`); reassigning all
    foreground pixels to the nearest of the 5 chosen colours in Lab fixes it.
  - Full 3 MP (`2028x1520`) `cv2.kmeans` with `attempts=10` takes ~8.4 s on Mac
    (~30-60 s on Pi 4B); subsampling to ~50k pixels cuts runtime ~30×.
  - Add a 3×3 `MORPH_OPEN` before `MORPH_CLOSE` (`fgc_arnab.py` 325-326) to
    drop single-pixel sensor noise.
- **Privacy:** `display_cv2_window` is `true`; pressing `c` saves a full photo
  (`fgc_arnab.py` 535-540).
- **First fade of a moon replay jumps (`interpolate_two_frames`, 838-840):**
  Fades are spaced using the two keyframes' wall-clock timestamps. At the start
  of a moon replay, the first two keyframes are built in the same second, so all
  interpolated frames come out identical to the second keyframe.
  Replace:
  ```python
  frame_indices = key_frames[:, 0]
  time_arr = np.linspace(frame_indices[0], frame_indices[-1]+1, animation_length)
  ```
  with:
  ```python
  frame_indices = np.array([0.0, 1.0])
  time_arr = np.linspace(0.0, 1.0, animation_length)
  ```

### Settled

- 3-exposure bracket kept as is; exposure lag fix skipped for now (Arnab,
  2026-12-03).
- Mertens fusion kept as is (accepted trade-off). PNG format is fine (lossless,
  8-bit sRGB).
- Panel lit during capture & birth sequence: not a problem because of industrial
  design (Arnab, 2026-12-03).
- Pure black `(0,0,0)` pixels dropped (`imgNoB`, 344): intended (Arnab,
  2026-12-03).
- Narrowband HD108 LED primaries vs sRGB (3x3 matrix): skipped — no colorimeter,
  minor given calibration and white point (Arnab, 2026-12-03).
- Calibration LUT low-end resampling (`slow_lamp_calibrate_single.py` 242):
  ignored (minor).
- Minor, left alone: edge pixels mix object and wall colours; bare `except` in
  kmeans turns errors into white.

## Light simulation

- `light_simulation/record_to_animation_plan.py:324` still has the gamma bug
  (its own `helper_classes.py` is unchanged). Matters only when it drives LEDs.

## Panel

- **Lights off can leave a colour on (`disable_lights`, 120-124):**
  Sends black before clearing `using_HD108_flag`, so the animation thread can
  land a frame after black. Stop drawing first, pause briefly, then send black:
  ```python
  def disable_lights():
      print("Switching off HD108")
      using_HD108_flag.clear()      # stop the animation drawing first
      time.sleep(0.1)               # let a frame already on its way finish
      colors_16bit = [(1, 0, 0, 0)] * num_leds
      send_hd108_colors_with_brightness(colors_16bit)
      send_hd108_colors_with_brightness(colors_16bit)
  ```
- **One moon frame send is still single (980):** Send twice like the other
  moon/held frames so the panel latches reliably.
- **Lights back on can leave the panel dark until next capture (decide):**
  `enable_lights()` only sets `using_HD108_flag`, and frames only send while a
  fade is running. If switched on between fades, the panel stays dark until the
  next capture unless we cache and resend the last frame.

## Moon mode

- **Moon shape barely shows before a replay (decide):** When past nights match,
  the replay overwrites the moon frame on the very next pass of the loop (a few
  milliseconds later). Hold it for a few seconds if the moon shape is meant to
  be visible first.
- **Crashes on a crescent moon (`moon_frames.npz`):** Has 23 frames but only 22
  `trend` values (frame 22, the 16% waning crescent, is missing one). Whenever
  the moon is ~13.6-17.6% lit (roughly once a fortnight), `generate_moon_frame`
  raises `IndexError`, killing the animation thread.
  Fix the generator in `moon_shape_extraction/moon_masking.py:97`:
  ```python
  trend = np.append(np.diff(illumination_ratios) > 0, False)  # last frame is waning
  ```
  and patch the existing file once (if not regenerating):
  ```python
  import numpy as np
  d = dict(np.load("integrated/moon_frames.npz"))
  d["trend"] = np.append(d["trend"], False)  # frame 22 is waning
  np.savez("integrated/moon_frames.npz", **d)
  ```
- **Replays the wrong time of day (`moon_helper.py`):** The archive stamps
  records in UTC, but `find_matched_indices` builds search times from Vancouver
  wall-clock time and treats them as UTC (7-8 hours off). In the default branch,
  replace the `Hour_POSIX` line with:
  ```python
  local = pd.DatetimeIndex(matched_data["Date_norm"]).tz_localize(
      "America/Vancouver", ambiguous=False, nonexistent="shift_forward")
  matched_data["Hour_POSIX"] = (local.tz_convert("UTC").tz_localize(None) - epoch) // pd.Timedelta("1h")
  ```
  Apply the same fix to the `precise_moon_phase` branch below it.
- **Stops changing after 31 December 2026 (deadline):**
  `hourly_moon_table_25-26.csv` ends at midnight on 2026-12-31. After that,
  every lookup hits the last row (45% waning moon forever). Regenerate the CSV
  for future years (e.g. via `ephem.Moon(date).moon_phase`).
- **Rotary recall range (new, not reviewed, 149-162, 931-934):** Steps aren't
  clamped to `0-36`, so a negative or large count could produce an odd slice.

## Keeping it running

- **Won't start if the lights switch is off at boot (146-147):**
  `disable_lights()` runs before `num_leds` and `send_hd108_colors_with_brightness`
  are defined (`NameError` on boot, systemd restarts in a loop). Move the switch
  setup (lines 137-147) down to just after `num_leds = len(led_points)` inside
  `if using_pi and using_HD108:`.
- **An animation crash freezes the panel for good:** If the animation thread
  throws, it dies silently while the camera loop keeps running so systemd never
  restarts the service. Rename to `_animation_loop` and wrap (do together with
  atomic archive saves below):
  ```python
  import os, traceback

  def animation_thread_target():
      try:
          _animation_loop()
      except Exception:
          traceback.print_exc()
          os._exit(1)  # exit whole process so systemd restarts it
  ```
- **A cut-off save can wipe the archive (`cover.py`):** `cover.save` overwrites
  `archive.png` in place, and `get_existing_blocks` has `except: return []`, so
  a truncated write causes the next save to overwrite the entire history.
  1. In `save`, write atomically via a temp file:
     ```python
     tmp = "archive.png.tmp"
     with open(tmp, "wb") as f:
         new_img.save(f, format="PNG")
         f.flush()
         os.fsync(f.fileno())
     os.replace(tmp, "archive.png")
     ```
  2. In `get_existing_blocks`, move an unreadable archive aside instead of
     silently returning empty:
     ```python
     except Exception:
         bad = f"{filename}.unreadable-{int(time.time())}"
         os.replace(filename, bad)
         print(f"Archive unreadable, moved to {bad}")
         return []
     ```
- **Service file names two users (`integrated/slowlamp_app.service`):** Runs as
  `User=slowlamp3` while paths point at `/home/slowlamp4`. Check against the
  copy installed on the lamp.

## Small

- Pixel counts in `archive.png` sit in alpha-0 pixels; don't edit it by hand.
- Start frame could be 16 zero bytes (`[0x00] * 16`, 128 bits per HD108
  datasheet) instead of 8.
