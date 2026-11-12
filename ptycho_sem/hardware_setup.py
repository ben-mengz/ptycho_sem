"""Hardware setup for the SEM + Timepix3 rig, copied from the working Simple_GUI.

Source of truth: C:\\Main\\Projects\\2024_Timepix\\Simple_GUI\\sem_timepix_gui.py
(NI-DAQ wiring, trigger/blanker sequencing, Timepix chip/trigger modes, mask)
and scan_generatorV1.py (SEM external-scan calibration). Values are copied
rather than imported so that folder stays independent and untouched; keep
them in sync if the GUI's wiring changes.
"""

import json
import logging
import os
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# --- NI-DAQ wiring (sem_timepix_gui.py: SEMController / ScanEngine.run_one_scan) ---
# These are the defaults; the SEM "Hardware Setup" page can override them
# (saved to SETTINGS_PATH, loaded at import). Code must read them at call time
# (hardware_setup.AO_CHANNELS), never copy them at import.
NI_DEVICE = "Dev1"
AO_CHANNELS = "Dev1/ao0:1"            # beam deflection, row 0 = Y, row 1 = X
AI_CHANNELS = "Dev1/ai0:1"            # ai0 = InLens, ai1 = SE2 (GUI source notebook)
AI_MIN_V, AI_MAX_V = -2.5, 2.5
PIXEL_CLOCK_CTR = "Dev1/ctr0"         # per-pixel pulse train
PIXEL_CLOCK_TERM = "/Dev1/PFI12"
TPX_TRIGGER_CTR = "Dev1/ctr1"         # relays PFI12's first edge once ...
TPX_TRIGGER_TERM = "/Dev1/PFI13"      # ... to the Timepix hardware trigger input
BLANKER_CTR = "Dev1/ctr2"             # fast beam blanker
BLANKER_TERM = "/Dev1/PFI14"          # HIGH = blanked, LOW = unblanked
REF_CLK_SRC = "/Dev1/PFI0"
REF_CLK_RATE = 20_000_000
CO_OUTPUT_BUF_SIZE = 1_000_000


# --- SEM external-scan calibration (scan_generatorV1.SEMParameters) ---
class SEMParameters:
    ext_Vy0_scale: float = 166.0 / 172.0
    ext_Vx0_scale: float = 495.0 / 506.0
    ext_Vy0_offset: float = 384.0 - 372.0
    ext_Vx0_offset: float = 512.0 - 501.0
    ext_maxVolt_x: float = 10.0
    ext_maxVolt_y: float = 7.5
    default_num_pixel_x: int = 1024
    default_num_pixel_y: int = 768


# --- Probe current ---
# Fixed value, used for the real SEM and the simulator alike: the current SmartSEM
# reports (AP_IPROBE) is not accurate on this instrument, so it is never read.
PROBE_CURRENT_PA = 3.1


# --- Scan defaults (sem_timepix_gui.py DEFAULT_*) ---
DEFAULT_FLYBACK_NX = 2
DEFAULT_FLYBACK_STRENGTH = 20
DEFAULT_FLYBACK_DURATION = 10e-6      # s
DEFAULT_PULSE_WIDTH = 1e-7            # s
DEFAULT_THRESHOLD = 20

# --- Timepix3 (sem_timepix_gui.py) ---
TPX_DEVICE_LOCATOR = "usb:ix:0"
TPX_BIAS_ID, TPX_BIAS_V = "0", 50
STEM_CHIP_MODE = "0:tpx3-dd-toa-tot"
STEM_TRIGGER_MODE = "hardware-start-shutter-duration"
# 4D-STEM (Simple_GUI Fast/Continuous 4D-STEM): the shutter opens AND closes
# with the trigger level on PFI13, held high by ctr1 for the whole frame - no
# SDK-side duration timer, so setShutterDuration() is not used.
STEM_LEVEL_TRIGGER_MODE = "hardware-start-hardware-stop:level"
# Diffraction-pattern mode (entered automatically by live / single diffraction): frame readout, one
# software-triggered shutter per pattern, no circular mask.
DIFF_CHIP_MODE = "0:tpx3-seq-itot-event-vec"
DIFF_TRIGGER_MODE = "software-start-shutter-duration"
DEFAULT_DIFF_THRESHOLD = 20.0         # keV
DEFAULT_DIFF_DWELL_MS = 10.0
DEFAULT_MASK_RADIUS = 30
# Orientation of the Timepix pixel-mask array (setMask/getMask) relative to the
# detector images shown in Nion (diffraction patterns, the Draw Mask canvas). Masks
# are built in image orientation and turned this way before setMask; the readback
# ("Show") is turned back. All options are their own inverse.
MASK_ORIENTATION = "flip_both"
MASK_ORIENTATIONS = {
    "as_drawn": "As drawn",
    "flip_both": "Flip both (180 deg)",
    "swap_xy": "Swap X/Y",
    "flip_ud": "Flip up/down",
    "flip_lr": "Flip left/right",
}
DETECTOR_SIZE = 256
TPX_CLOCK_PERIOD_S = 1.5625e-9


# --- User-editable wiring (SEM "Hardware Setup" page) ---
SETTINGS_FIELDS = [
    ("NI_DEVICE", "NI device"),
    ("AO_CHANNELS", "Beam AO channels (Y, X)"),
    ("AI_CHANNELS", "Analog inputs (InLens, SE2)"),
    ("PIXEL_CLOCK_CTR", "Pixel clock counter"),
    ("PIXEL_CLOCK_TERM", "Pixel clock terminal"),
    ("TPX_TRIGGER_CTR", "Timepix trigger counter"),
    ("TPX_TRIGGER_TERM", "Timepix trigger terminal"),
    ("BLANKER_CTR", "Fast blanker counter"),
    ("BLANKER_TERM", "Fast blanker terminal"),
    ("REF_CLK_SRC", "Reference clock source"),
    ("REF_CLK_RATE", "Reference clock rate (Hz)"),
    ("TPX_DEVICE_LOCATOR", "Timepix device locator"),
    ("MASK_ORIENTATION", "Mask axes (" + "/".join(MASK_ORIENTATIONS) + ")"),
]
DEFAULT_SETTINGS = {name: globals()[name] for name, _label in SETTINGS_FIELDS}
SETTINGS_PATH = Path(os.getenv("APPDATA", str(Path.home()))) / "ptycho_sem" / "hardware_setup.json"


def current_settings() -> dict:
    return {name: globals()[name] for name, _label in SETTINGS_FIELDS}


def _validated(values: dict) -> dict:
    clean = {}
    for name, label in SETTINGS_FIELDS:
        if name not in values:
            continue
        raw = str(values[name]).strip()
        if not raw:
            raise ValueError(f"{label} must not be empty.")
        if name == "REF_CLK_RATE":
            rate = int(float(raw))
            if rate <= 0:
                raise ValueError(f"{label} must be positive.")
            clean[name] = rate
        elif name == "MASK_ORIENTATION":
            if raw not in MASK_ORIENTATIONS:
                raise ValueError(f"{label}: '{raw}' is not one of {', '.join(MASK_ORIENTATIONS)}.")
            clean[name] = raw
        else:
            clean[name] = raw
    return clean


def apply_settings(values: dict) -> None:
    """Use these values for all following hardware calls (not saved)."""
    globals().update(_validated(values))


def save_settings(values: dict) -> Path:
    """Apply and persist; only values differing from the defaults are stored."""
    clean = _validated(values)
    globals().update(clean)
    overrides = {k: v for k, v in current_settings().items() if v != DEFAULT_SETTINGS[k]}
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(overrides, indent=2), encoding="utf-8")
    return SETTINGS_PATH


def reset_settings() -> None:
    """Back to the Simple_GUI defaults (and drop the saved overrides)."""
    globals().update(DEFAULT_SETTINGS)
    if SETTINGS_PATH.exists():
        SETTINGS_PATH.unlink()


def load_saved_settings() -> None:
    if not SETTINGS_PATH.exists():
        return
    try:
        apply_settings(json.loads(SETTINGS_PATH.read_text(encoding="utf-8")))
        logger.info("Loaded hardware setup overrides from %s", SETTINGS_PATH)
    except Exception:
        logger.exception("Ignoring unreadable hardware setup file %s", SETTINGS_PATH)


def hw_params() -> dict:
    """Scan hardware parameters in the dict form ScanModel.map_to_voltages uses."""
    p = SEMParameters
    return {
        "ao_channels": AO_CHANNELS,
        "ai_channels": AI_CHANNELS,
        "co_chan": PIXEL_CLOCK_CTR,
        "co_term": PIXEL_CLOCK_TERM,
        "ref_clk_src": REF_CLK_SRC,
        "ref_clk_rate": REF_CLK_RATE,
        "co_output_buf_size": CO_OUTPUT_BUF_SIZE,
        "ext_max_v_x": p.ext_maxVolt_x,
        "ext_max_v_y": p.ext_maxVolt_y,
        "def_pix_x": p.default_num_pixel_x,
        "def_pix_y": p.default_num_pixel_y,
        "ext_vx_scale": p.ext_Vx0_scale,
        "ext_vy_scale": p.ext_Vy0_scale,
        "ext_vx_offset": p.ext_Vx0_offset,
        "ext_vy_offset": p.ext_Vy0_offset,
    }


def centered_scan_start(ny, nx, step_y, step_x, shift_y_px=0.0, shift_x_px=0.0):
    """Start position (SEM pixels) that centres the scan in the SEM field of
    view, exactly as ScanEngine.prepare does."""
    p = SEMParameters
    start_y = p.default_num_pixel_y / 2 - (ny * step_y) / 2 + shift_y_px
    start_x = p.default_num_pixel_x / 2 - (nx * step_x) / 2 + shift_x_px
    return start_y, start_x


def scan_point_to_volts(row, col, start_y, start_x, step_y, step_x):
    """(row, col) of the displayed scan image -> (y_volt, x_volt), the same
    voltages a full raster would use for that pixel (ScanEngine.point_to_volts)."""
    p = SEMParameters
    y_vpp = (2 * p.ext_maxVolt_y) / p.default_num_pixel_y
    x_vpp = (2 * p.ext_maxVolt_x) / p.default_num_pixel_x
    y = row * step_y
    x = col * step_x
    y_volt = 0.8 * p.ext_Vy0_scale * ((y + start_y + p.ext_Vy0_offset) * y_vpp - p.ext_maxVolt_y)
    x_volt = 0.8 * p.ext_Vx0_scale * ((x + start_x + p.ext_Vx0_offset) * x_vpp - p.ext_maxVolt_x)
    return float(y_volt), float(x_volt)


def check_scan_volts(volts, ny, nx, step_y, step_x) -> None:
    """Refuse a scan whose deflection voltages exceed the AO range (+-ext_maxVolt_x,
    as the AO task is created), before any hardware is touched. NI-DAQ would
    otherwise fail deep in ao_task.write with "data that is too large or too small"."""
    p = SEMParameters
    limit = p.ext_maxVolt_x
    peak = float(np.max(np.abs(volts))) if np.size(volts) else 0.0
    if peak <= limit:
        return
    max_nx = int(p.default_num_pixel_x // max(float(step_x), 1e-12))
    max_ny = int(p.default_num_pixel_y // max(float(step_y), 1e-12))
    raise ValueError(
        f"Scan {int(ny)} x {int(nx)} (NY x NX) at step {step_y:g} / {step_x:g} covers "
        f"{ny * step_y:g} x {nx * step_x:g} SEM px, larger than the SEM field "
        f"{p.default_num_pixel_y} x {p.default_num_pixel_x}; it needs {peak:.2f} V but the "
        f"scan output is limited to +-{limit:g} V. Reduce the points or the step "
        f"(at this step: NX <= {max_nx}, NY <= {max_ny}). Nothing was sent to the hardware."
    )


def mask_to_device(mask, orientation=None):
    """Image-oriented mask -> the array setMask expects (MASK_ORIENTATION). Every
    option is its own inverse, so this also turns a getMask readback back."""
    orientation = MASK_ORIENTATION if orientation is None else orientation
    mask = np.asarray(mask)
    if orientation == "flip_both":
        mask = mask[::-1, ::-1]
    elif orientation == "swap_xy":
        mask = mask.T
    elif orientation == "flip_ud":
        mask = mask[::-1, :]
    elif orientation == "flip_lr":
        mask = mask[:, ::-1]
    return np.ascontiguousarray(mask)


def create_circular_mask(height, width, center_y, center_x, radius):
    """scan_generatorV1.create_circular_mask: 1 inside the circle, 0 outside."""
    yy, xx = np.ogrid[:height, :width]
    return ((yy - center_y) ** 2 + (xx - center_x) ** 2 <= radius ** 2).astype(dtype=np.uint8)


load_saved_settings()
