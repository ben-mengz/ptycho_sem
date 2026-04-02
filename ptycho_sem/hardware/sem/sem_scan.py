"""
sem_scan.py
===========
High-level library for acquiring SE and InLens images on a Zeiss SEM
using a NI-DAQ external scan generator (NI-DAQmx) and optional Timepix3
detector (advssdk).

Typical usage in a Jupyter notebook
------------------------------------
    from sem_scan import SEMConfig, ScanConfig, ScanAcquisition

    sem_cfg = SEMConfig()           # connects to SmartSEM API
    scan_cfg = ScanConfig(          # define scan geometry
        scan_Ny=200, scan_Nx=200,
        scan_Ny_start_pos=375, scan_Nx_start_pos=454,
    )

    acq = ScanAcquisition(sem_cfg, scan_cfg)
    result = acq.run()              # runs the scan, returns SEMResult

    result.show()                   # display SE + InLens images
    result.save("my_scan")          # save .pkl + .tiff images
"""

from __future__ import annotations

import pickle
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Optional hardware imports – gracefully degraded when running offline
# ---------------------------------------------------------------------------
try:
    import nidaqmx
    from nidaqmx.constants import AcquisitionType, Edge, Level
    from nidaqmx.stream_readers import AnalogMultiChannelReader
    from nidaqmx.types import CtrTime
    _NIDAQMX_AVAILABLE = True
except ImportError:
    _NIDAQMX_AVAILABLE = False

try:
    import win32com.client
    _WIN32COM_AVAILABLE = True
except ImportError:
    _WIN32COM_AVAILABLE = False

try:
    from advssdk import advs
    _ADVS_AVAILABLE = True
except ImportError:
    _ADVS_AVAILABLE = False

from .scan_generatorV0 import (
    create_xy_scan_pos_list,
    create_xy_scan_pos_list_volt,
    generate_pulse_list,
)


# ===========================================================================
# Configuration dataclasses
# ===========================================================================

@dataclass
class SEMConfig:
    """
    SEM hardware and calibration parameters.

    Parameters
    ----------
    daq_device : str
        NI-DAQ device name (e.g. 'Dev1').
    ao_channels : str
        Analog output channel string for X/Y beam deflection.
        Channel 0 → Y (slow axis), Channel 1 → X (fast axis).
    ai_channels : str
        Analog input channel string.
        Channel 0 → InLens detector, Channel 1 → SE2 detector.
    co_channel : str
        Counter output channel used as the pixel clock.
    co_pulse_term : str
        Physical terminal for the counter output pulse.
    ref_clk_src : str
        External reference clock source terminal ('' to disable).
    ref_clk_rate : float
        Reference clock frequency in Hz.
    co_output_buf_size : int
        Counter output buffer size.
    ai_voltage_min : float
        Minimum expected AI voltage (V).
    ai_voltage_max : float
        Maximum expected AI voltage (V).
    SEM_ext_Vx0_scale : float
        X voltage scale to match SEM image FOV.
    SEM_ext_Vy0_scale : float
        Y voltage scale to match SEM image FOV.
    SEM_ext_Vx0_offset : float
        X pixel offset to match SEM image FOV.
    SEM_ext_Vy0_offset : float
        Y pixel offset to match SEM image FOV.
    SEM_ext_maxVolt_x : float
        Maximum X deflection voltage (V).
    SEM_ext_maxVolt_y : float
        Maximum Y deflection voltage (V).
    SEM_defaultNumPixel_x : int
        Native SEM pixel count in X (typically 1024 for Zeiss).
    SEM_defaultNumPixel_y : int
        Native SEM pixel count in Y (typically 768 for Zeiss).
    smartsem_com_id : str
        Windows COM ProgID for SmartSEM Remote API.
    beam_blank_before : bool
        Blank beam before acquisition starts.
    beam_unblank_during : bool
        Unblank beam during acquisition.
    beam_blank_after : bool
        Blank beam after acquisition finishes.
    """

    # --- NI-DAQ channels ---
    daq_device: str = "Dev1"
    ao_channels: str = "Dev1/ao0:1"
    ai_channels: str = "Dev1/ai0:1"
    co_channel: str = "Dev1/ctr0"
    co_channel_2: str = "Dev1/ctr1"
    """Counter channel used for the mirrored pixel clock on co_pulse_term_2."""
    co_pulse_term: str = "/Dev1/PFI12"
    co_pulse_term_2: str = "/Dev1/PFI14"
    """Optional second terminal that mirrors the pixel clock ('' to disable)."""
    ref_clk_src: str = "/Dev1/PFI0"
    ref_clk_rate: float = 20_000_000.0   # 20 MHz
    co_output_buf_size: int = 1_000_000
    ai_voltage_min: float = -2.5
    ai_voltage_max: float = 2.5

    # --- Voltage calibration (Zeiss SEM defaults) ---
    SEM_ext_Vx0_scale: float = 495.0 / 506.0
    SEM_ext_Vy0_scale: float = 166.0 / 172.0
    SEM_ext_Vx0_offset: float = 512.0 - 501.0
    SEM_ext_Vy0_offset: float = 384.0 - 372.0
    SEM_ext_maxVolt_x: float = 10.0
    SEM_ext_maxVolt_y: float = 7.5
    SEM_defaultNumPixel_x: int = 1024
    SEM_defaultNumPixel_y: int = 768

    # --- SmartSEM ---
    smartsem_com_id: str = "CZ.EMApiCtrl.1"

    # --- External scan control ---
    ext_scan_channel: int = 1
    """External scan input channel index for DP_EXT_SCAN_SELECT (e.g. 1 → 'Ext 1')."""

    # --- Beam control ---
    beam_blank_before: bool = False
    beam_unblank_during: bool = False
    beam_blank_after: bool = True

    def connect_sem_api(self):
        """
        Connect to the Zeiss SmartSEM Remote API via COM.

        Returns the API object, or None if unavailable.
        """
        if not _WIN32COM_AVAILABLE:
            print("[SEMConfig] win32com not available – SmartSEM API disabled.")
            return None
        try:
            import pythoncom
            pythoncom.CoInitialize()
            api = win32com.client.Dispatch(self.smartsem_com_id)
            ret = api.InitialiseRemoting()
            time.sleep(1.5)
            if ret != 0:
                print(f"[SEMConfig] SmartSEM API initialisation returned {ret}.")
            else:
                print("[SEMConfig] SmartSEM API connected.")
            return api
        except Exception as exc:
            print(f"[SEMConfig] Could not connect to SmartSEM API: {exc}")
            return None


@dataclass
class ScanConfig:
    """
    Scan geometry and timing parameters.

    Parameters
    ----------
    scan_Ny : int
        Number of scan lines (rows).
    scan_Nx : int
        Number of scan pixels per line (columns).
    step_size_Ny : float
        Y step size in native SEM pixels.
    step_size_Nx : float
        X step size in native SEM pixels.
    scan_Ny_start_pos : int
        Y start position in native SEM pixels (top-left of ROI).
    scan_Nx_start_pos : int
        X start position in native SEM pixels (top-left of ROI).
    flyback_Nx : int
        Number of flyback points added at the start of each line.
    flyback_strength_Nx : float
        Maximum flyback distance in native SEM pixels.
    dwell_time : float
        Pixel dwell time in seconds.
    flyback_Nx_duration : float
        Total duration of the flyback in seconds.
    pulse_width : float
        Width of the trigger pulse in seconds.
    defocus : float
        Additional defocus to apply (m). 0 = no change.
    """

    scan_Ny: int = 200
    scan_Nx: int = 200
    step_size_Ny: float = 1.0
    step_size_Nx: float = 1.0
    scan_Ny_start_pos: int = 375
    scan_Nx_start_pos: int = 454
    flyback_Nx: int = 3
    flyback_strength_Nx: float = 50.0
    dwell_time: float = 200e-6
    flyback_Nx_duration: float = 10e-6
    pulse_width: float = 1e-7
    defocus: float = 0.0

    @property
    def total_scan_N(self) -> int:
        return (self.scan_Nx + self.flyback_Nx) * self.scan_Ny

    @property
    def total_acq_duration(self) -> float:
        return (self.dwell_time * self.scan_Ny * self.scan_Nx
                + self.flyback_Nx_duration * self.scan_Ny)


# ===========================================================================
# Result container
# ===========================================================================

@dataclass
class SEMResult:
    """
    Container for a completed SEM scan.

    Attributes
    ----------
    img_inlens : ndarray  (Ny, Nx)   InLens detector image (AI ch 0).
    img_SE : ndarray      (Ny, Nx)   SE2 detector image    (AI ch 1).
    AI_data : ndarray     (2, N)     Raw AI samples.
    params : dict                    All scan/SEM parameters.
    """

    img_inlens: np.ndarray
    img_SE: np.ndarray
    AI_data: np.ndarray
    params: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    def show(
        self,
        cmap: str = "gray",
        figsize: tuple = (12, 5),
        vmin_inlens: Optional[float] = None,
        vmax_inlens: Optional[float] = None,
        vmin_SE: Optional[float] = None,
        vmax_SE: Optional[float] = None,
    ) -> plt.Figure:
        """
        Display InLens and SE images side-by-side.

        Parameters
        ----------
        cmap : str
            Matplotlib colormap (default 'gray').
        figsize : tuple
            Figure size (width, height) in inches.
        vmin_inlens, vmax_inlens : float, optional
            Colour scale limits for the InLens image.
        vmin_SE, vmax_SE : float, optional
            Colour scale limits for the SE image.

        Returns
        -------
        fig : matplotlib.figure.Figure
        """
        fig, axes = plt.subplots(1, 2, figsize=figsize)

        im0 = axes[0].imshow(
            self.img_inlens, cmap=cmap, vmin=vmin_inlens, vmax=vmax_inlens
        )
        axes[0].set_title("InLens")
        axes[0].set_xlabel("X (pixels)")
        axes[0].set_ylabel("Y (pixels)")
        fig.colorbar(im0, ax=axes[0], label="Voltage (V)")

        im1 = axes[1].imshow(
            self.img_SE, cmap=cmap, vmin=vmin_SE, vmax=vmax_SE
        )
        axes[1].set_title("SE2")
        axes[1].set_xlabel("X (pixels)")
        axes[1].set_ylabel("Y (pixels)")
        fig.colorbar(im1, ax=axes[1], label="Voltage (V)")

        fig.tight_layout()
        plt.close(fig)
        return fig

    # ------------------------------------------------------------------
    def save(self, stem: str = "sem_scan", folder: str = ".") -> None:
        """
        Save results to disk.

        Creates:
        - ``<stem>.pkl``           – full parameter + data pickle
        - ``<stem>_inlens.tiff``   – InLens image (float32)
        - ``<stem>_SE.tiff``       – SE image     (float32)

        Parameters
        ----------
        stem : str
            Base filename (no extension).
        folder : str
            Destination folder (created if absent).
        """
        try:
            from PIL import Image as PILImage
            _PIL = True
        except ImportError:
            _PIL = False

        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)

        # --- pickle ---
        pkl_path = out / f"{stem}.pkl"
        payload = dict(self.params)
        payload["AI_data"] = self.AI_data
        payload["img_inlens"] = self.img_inlens
        payload["img_SE"] = self.img_SE
        with open(pkl_path, "wb") as fh:
            pickle.dump(payload, fh)
        print(f"[SEMResult] Saved parameters → {pkl_path}")

        # --- tiff images ---
        if _PIL:
            for name, arr in (("inlens", self.img_inlens), ("SE", self.img_SE)):
                tiff_path = out / f"{stem}_{name}.tiff"
                PILImage.fromarray(arr.astype(np.float32)).save(tiff_path)
                print(f"[SEMResult] Saved image    → {tiff_path}")
        else:
            print("[SEMResult] Pillow not installed – TIFF export skipped. "
                  "Install with: pip install Pillow")

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, pkl_path: str) -> "SEMResult":
        """
        Re-load a previously saved result from a pickle file.

        Parameters
        ----------
        pkl_path : str
            Path to the ``.pkl`` file produced by :meth:`save`.

        Returns
        -------
        SEMResult
        """
        with open(pkl_path, "rb") as fh:
            data = pickle.load(fh)

        img_inlens = data.pop("img_inlens", None)
        img_SE = data.pop("img_SE", None)
        AI_data = data.pop("AI_data", None)

        # Reconstruct images from AI_data if not stored directly
        if img_inlens is None and AI_data is not None:
            ny = data.get("scan_Ny", AI_data.shape[1] // 1)
            nx = data.get("scan_Nx", AI_data.shape[1] // ny)
            img_inlens = AI_data[0].reshape(ny, nx)
            img_SE = AI_data[1].reshape(ny, nx)

        return cls(
            img_inlens=img_inlens,
            img_SE=img_SE,
            AI_data=AI_data if AI_data is not None else np.array([]),
            params=data,
        )


# ===========================================================================
# Acquisition class
# ===========================================================================

class ScanAcquisition:
    """
    Orchestrates a full SE + InLens acquisition run.

    Parameters
    ----------
    sem_cfg : SEMConfig
        Hardware and calibration settings.
    scan_cfg : ScanConfig
        Scan geometry and timing.
    sem_api : optional
        Pre-connected SmartSEM API object. If None, :class:`SEMConfig`
        will attempt to connect automatically.
    verbose : bool
        Print progress messages.

    Example
    -------
    ::

        acq = ScanAcquisition(sem_cfg, scan_cfg)
        result = acq.run()
        result.show()
    """

    def __init__(
        self,
        sem_cfg: SEMConfig,
        scan_cfg: ScanConfig,
        sem_api=None,
        verbose: bool = True,
    ):
        self.sem_cfg = sem_cfg
        self.scan_cfg = scan_cfg
        self.verbose = verbose

    def update_parameters(self, width: int, height: int):
        """Update native resolution parameters."""
        self.sem_cfg.SEM_defaultNumPixel_x = width
        self.sem_cfg.SEM_defaultNumPixel_y = height
        if self.scan_cfg:
            self.scan_cfg.scan_Nx = width
            self.scan_cfg.scan_Ny = height
            self.scan_cfg.scan_Nx_start_pos = 0
            self.scan_cfg.scan_Ny_start_pos = 0

        # Connect to SmartSEM API
        self._sem_api = sem_api or sem_cfg.connect_sem_api()

        # DAQ task handles and scan arrays – populated by prepare()
        self._co_task = None
        self._co_task_2 = None
        self._ao_task = None
        self._ai_task = None
        self._reader = None
        self._My_scan = None
        self._Mx_scan = None
        self._sem_params = {}
        self._prepared = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[ScanAcquisition] {msg}")

    def _read_sem_params(self) -> dict:
        """Read live parameters from SmartSEM; returns empty dict if unavailable."""
        if self._sem_api is None:
            return {}
        try:
            return {
                "SEM_pixelsize": self._sem_api.Get("AP_PIXEL_SIZE")[1],
                "SEM_HT": self._sem_api.Get("AP_ACTUALKV")[1],
                "SEM_WD": self._sem_api.Get("AP_WD")[1],
            }
        except Exception as exc:
            self._log(f"Could not read SEM params: {exc}")
            return {}

    def _apply_defocus(self) -> None:
        """Apply defocus offset if non-zero and API is available."""
        sc = self.scan_cfg
        if sc.defocus == 0.0 or self._sem_api is None:
            return
        try:
            wd_before = self._sem_api.Get("AP_WD")[1]
            wd_after = wd_before + sc.defocus
            ret = self._sem_api.Set("AP_WD", str(wd_after * 1000))  # API wants mm
            if ret[0] != 0:
                self._log(f"_apply_defocus: AP_WD set FAILED (ret={ret[0]})")
            else:
                self._log(f"Defocus applied: WD {wd_before*1e3:.4f} mm → "
                          f"{wd_after*1e3:.4f} mm")
        except Exception as exc:
            self._log(f"Could not apply defocus: {exc}")

    def _beam_blank(self, blank: bool) -> None:
        if self._sem_api is None:
            return
        try:
            val = "Yes" if blank else "No"
            ret = self._sem_api.Set("DP_BEAM_BLANKED", val)
            if ret[0] != 0:
                self._log(f"_beam_blank('{val}') FAILED (ret={ret[0]})")
        except Exception as exc:
            self._log(f"Beam blank command failed: {exc}")

    def set_ext_scan_control(self, enable: bool) -> bool:
        """
        Enable or disable the external scan control on the Zeiss SEM.

        Wraps the SmartSEM API parameter ``DP_EXT_SCAN_CONTROL``.
        This must be called **before** starting an external scan so the SEM
        accepts the beam-deflection voltages from the DAQ card, and called
        again with ``enable=False`` afterwards to return scan control to the
        SEM's internal generator.

        Parameters
        ----------
        enable : bool
            ``True``  → set ``DP_EXT_SCAN_CONTROL`` to ``"On"``
            ``False`` → set ``DP_EXT_SCAN_CONTROL`` to ``"Off"``

        Returns
        -------
        bool
            ``True`` if the command succeeded (API returned 0), ``False``
            otherwise. Always returns ``True`` when the API is not connected
            (offline / simulation mode) so the rest of the workflow is not
            blocked.
        """
        if self._sem_api is None:
            self._log("set_ext_scan_control: SmartSEM API not connected – skipped.")
            return True

        value = "On" if enable else "Off"
        try:
            ret = self._sem_api.Set("DP_EXT_SCAN_CONTROL", value)
            if ret[0] != 0:
                self._log(f"set_ext_scan_control('{value}') FAILED  (ret={ret[0]})")
                return False
            self._log(f"set_ext_scan_control → {value}")
            return True
        except Exception as exc:
            self._log(f"set_ext_scan_control raised: {exc}")
            return False

    def set_ext_scan_select(self, channel: int) -> bool:
        """
        Select which external scan input the SEM should use.

        Wraps the SmartSEM API parameter ``DP_EXT_SCAN_SELECT``.
        The SEM accepts a string of the form ``"Ext N"`` where *N* is the
        external scan channel index (e.g. ``1`` → ``"Ext 1"``).

        Call this **after** :meth:`set_ext_scan_control` has enabled
        external scan control and **before** starting the DAQ output tasks.

        Parameters
        ----------
        channel : int
            External scan channel index (typically ``1`` or ``2`` depending
            on the SEM's hardware configuration).

        Returns
        -------
        bool
            ``True`` if the command succeeded, ``False`` otherwise.
        """
        if self._sem_api is None:
            self._log("set_ext_scan_select: SmartSEM API not connected – skipped.")
            return True

        value = f"Ext {channel}"
        try:
            ret = self._sem_api.Set("DP_EXT_SCAN_SELECT", value)
            if ret[0] != 0:
                self._log(f"set_ext_scan_select('{value}') FAILED  (ret={ret[0]})")
                return False
            self._log(f"set_ext_scan_select → {value}")
            return True
        except Exception as exc:
            self._log(f"set_ext_scan_select raised: {exc}")
            return False

    def set_frozen(self, freeze: bool) -> bool:
        """
        Freeze or unfreeze the SEM image display.

        Parameters
        ----------
        freeze : bool
            ``True``  → ``CMD_FREEZE_ALL``
            ``False`` → ``CMD_UNFREEZE_ALL``

        Returns
        -------
        bool
            ``True`` if the API call succeeded, ``False`` otherwise.
        """
        if self._sem_api is None:
            self._log("set_frozen: SmartSEM API not connected – skipped.")
            return True

        cmd = "CMD_FREEZE_ALL" if freeze else "CMD_UNFREEZE_ALL"
        try:
            ret = self._sem_api.Execute(cmd)
            if ret != 0:
                self._log(f"set_frozen: {cmd} FAILED (ret={ret})")
                return False
            self._log(f"set_frozen: {cmd} executed")
            return True
        except Exception as exc:
            self._log(f"set_frozen: {cmd} raised: {exc}")
            return False

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def build_scan_arrays(self):
        """
        Pre-compute scan position and pulse arrays.

        Returns
        -------
        My_scan : ndarray   Y pixel positions  (Ny, Nx_total)
        Mx_scan : ndarray   X pixel positions  (Ny, Nx_total)
        scan_pos_volt : ndarray  (2, N)  [Y_volt; X_volt] flattened
        list_pulses : ndarray   (N, 2)  [high_time, low_time] per pulse
        """
        sc = self.scan_cfg
        cfg = self.sem_cfg

        My_scan, Mx_scan, _ = create_xy_scan_pos_list(
            scan_Ny=sc.scan_Ny,
            scan_Nx=sc.scan_Nx,
            step_size_Ny=sc.step_size_Ny,
            step_size_Nx=sc.step_size_Nx,
            flyback_Nx=sc.flyback_Nx,
            flyback_strength_Nx=sc.flyback_strength_Nx,
        )

        scan_pos_volt = create_xy_scan_pos_list_volt(
            yy_all=My_scan,
            xx_all=Mx_scan,
            scan_Ny_start_pos=sc.scan_Ny_start_pos,
            scan_Nx_start_pos=sc.scan_Nx_start_pos,
            SEM_ext_Vy0_scale=cfg.SEM_ext_Vy0_scale,
            SEM_ext_Vx0_scale=cfg.SEM_ext_Vx0_scale,
            SEM_ext_Vy0_offset=cfg.SEM_ext_Vy0_offset,
            SEM_ext_Vx0_offset=cfg.SEM_ext_Vx0_offset,
            SEM_ext_maxVolt_x=cfg.SEM_ext_maxVolt_x,
            SEM_ext_maxVolt_y=cfg.SEM_ext_maxVolt_y,
            SEM_defaultNumPixel_x=cfg.SEM_defaultNumPixel_x,
            SEM_defaultNumPixel_y=cfg.SEM_defaultNumPixel_y,
        )

        list_pulses = generate_pulse_list(
            scan_Ny=sc.scan_Ny,
            scan_Nx=sc.scan_Nx,
            flyback_Nx=sc.flyback_Nx,
            flyback_Nx_duration=sc.flyback_Nx_duration,
            dwell_time=sc.dwell_time,
            pulse_width=sc.pulse_width,
        )

        return My_scan, Mx_scan, scan_pos_volt, list_pulses

    # ------------------------------------------------------------------

    def prepare(self) -> None:
        """
        Initialize the scan once: build arrays, configure all DAQ tasks,
        and set up the SEM for external scanning.

        Call this once before a series of :meth:`acquire` calls.
        When finished, call :meth:`close` (or use the ``with`` statement
        which calls it automatically).

        Workflow
        --------
        1. Read live SEM parameters (HT, WD, pixel size).
        2. Apply optional defocus.
        3. Build scan position and pulse arrays.
        4. Create and configure CO, AO, and AI DAQ tasks.
        5. Enable external scan control and select the channel.
        6. Set ``DP_FROZEN = "Live"``.
        """
        if not _NIDAQMX_AVAILABLE:
            raise RuntimeError(
                "nidaqmx is not installed or not importable. "
                "Please install it with: pip install nidaqmx"
            )
        if self._prepared:
            self._log("Already prepared – call close() first to reinitialise.")
            return

        sc = self.scan_cfg
        cfg = self.sem_cfg

        # 1. Read SEM state
        self._sem_params = self._read_sem_params()
        self._log(f"SEM params: {self._sem_params}")

        # 2. Optional defocus
        self._apply_defocus()

        # 3. Build arrays
        self._log("Building scan arrays …")
        self._My_scan, self._Mx_scan, scan_pos_volt, list_pulses = \
            self.build_scan_arrays()
        self._log(
            f"  scan_Ny={sc.scan_Ny}, scan_Nx={sc.scan_Nx}, "
            f"total_scan_N={sc.total_scan_N}, "
            f"est. duration={sc.total_acq_duration:.2f} s"
        )

        ai_rate = 1.0 / min(sc.flyback_Nx_duration / max(sc.flyback_Nx, 1),
                             sc.dwell_time)

        # 4. Create DAQ tasks (kept open between acquisitions)
        self._co_task = nidaqmx.Task()
        self._co_task_2 = nidaqmx.Task() if cfg.co_pulse_term_2 else None
        self._ao_task = nidaqmx.Task()
        self._ai_task = nidaqmx.Task()

        try:
            # --- Counter output (pixel clock on PFI12) ---
            co_time_data = [CtrTime(p[0], p[1]) for p in list_pulses]
            co_ch = self._co_task.co_channels.add_co_pulse_chan_time(
                cfg.co_channel,
                name_to_assign_to_channel="CO_Channel",
                idle_state=Level.HIGH,
                initial_delay=0.05,
            )
            self._co_task.timing.cfg_implicit_timing(
                sample_mode=AcquisitionType.FINITE,
                samps_per_chan=len(co_time_data),
            )
            if cfg.ref_clk_src:
                self._co_task.timing.ref_clk_src = cfg.ref_clk_src
                self._co_task.timing.ref_clk_rate = cfg.ref_clk_rate
            co_ch.co_pulse_term = cfg.co_pulse_term
            self._co_task.out_stream.output_buf_size = cfg.co_output_buf_size
            self._co_task.write(co_time_data)

            # --- Counter output 2 (single frame-gate pulse on PFI14) ---
            # Idle HIGH (beam blanked). Goes LOW for exactly total_acq_duration
            # when triggered by the first rising edge on PFI12, then returns HIGH.
            if self._co_task_2 is not None:
                co_ch_2 = self._co_task_2.co_channels.add_co_pulse_chan_time(
                    cfg.co_channel_2,
                    name_to_assign_to_channel="CO_Channel_2",
                    idle_state=Level.HIGH,
                    initial_delay=0.0,
                    low_time=sc.total_acq_duration,
                    high_time=1e-4,
                )
                self._co_task_2.timing.cfg_implicit_timing(
                    sample_mode=AcquisitionType.FINITE,
                    samps_per_chan=1,
                )
                if cfg.ref_clk_src:
                    self._co_task_2.timing.ref_clk_src = cfg.ref_clk_src
                    self._co_task_2.timing.ref_clk_rate = cfg.ref_clk_rate
                self._co_task_2.triggers.start_trigger.cfg_dig_edge_start_trig(
                    trigger_source=cfg.co_pulse_term,
                    trigger_edge=Edge.RISING,
                )
                co_ch_2.co_pulse_term = cfg.co_pulse_term_2

            # --- Analog output (beam deflection) ---
            self._ao_task.ao_channels.add_ao_voltage_chan(
                cfg.ao_channels,
                name_to_assign_to_channel="AO_Channel",
                min_val=-cfg.SEM_ext_maxVolt_x,
                max_val=cfg.SEM_ext_maxVolt_x,
            )
            self._ao_task.timing.cfg_samp_clk_timing(
                rate=1.0 / sc.dwell_time,
                source=cfg.co_pulse_term,
                active_edge=Edge.FALLING,
                sample_mode=AcquisitionType.FINITE,
                samps_per_chan=sc.total_scan_N,
            )
            if cfg.ref_clk_src:
                self._ao_task.timing.ref_clk_src = cfg.ref_clk_src
                self._ao_task.timing.ref_clk_rate = cfg.ref_clk_rate
            self._ao_task.write(scan_pos_volt)

            # --- Analog input (detectors) ---
            self._ai_task.ai_channels.add_ai_voltage_chan(
                cfg.ai_channels,
                name_to_assign_to_channel="AI_Channel",
                min_val=cfg.ai_voltage_min,
                max_val=cfg.ai_voltage_max,
            )
            self._ai_task.timing.cfg_samp_clk_timing(
                rate=ai_rate,
                source=cfg.co_pulse_term,
                active_edge=Edge.FALLING,
                sample_mode=AcquisitionType.FINITE,
                samps_per_chan=sc.total_scan_N,
            )
            if cfg.ref_clk_src:
                self._ai_task.timing.ref_clk_src = cfg.ref_clk_src
                self._ai_task.timing.ref_clk_rate = cfg.ref_clk_rate
            self._reader = AnalogMultiChannelReader(self._ai_task.in_stream)

        except Exception:
            # Clean up tasks if setup fails partway through
            self.close()
            raise

        # 5. Configure SEM for external scanning
        if cfg.beam_blank_before:
            self._beam_blank(True)
        self.set_ext_scan_control(enable=True)
        self.set_ext_scan_select(channel=cfg.ext_scan_channel)
        self.set_frozen(freeze=False)

        self._prepared = True
        self._log("Prepared – ready to acquire.")

    # ------------------------------------------------------------------

    def acquire(self) -> SEMResult:
        """
        Run a single scan and return the result.

        :meth:`prepare` must be called first. The DAQ tasks are stopped
        and re-armed automatically after each acquisition so that
        :meth:`acquire` can be called again immediately.

        Returns
        -------
        SEMResult
        """
        if not self._prepared:
            raise RuntimeError("Call prepare() before acquire().")

        sc = self.scan_cfg
        cfg = self.sem_cfg

        AI_data = np.zeros((2, sc.total_scan_N), dtype=float)

        if cfg.beam_unblank_during:
            self._beam_blank(False)
            time.sleep(0.2)

        def _read_ai():
            self._ai_task.start()
            self._reader.read_many_sample(
                data=AI_data,
                number_of_samples_per_channel=sc.total_scan_N,
                timeout=sc.total_acq_duration + 5,
            )

        # Arm AI first (waits for clock trigger), then fire AO + CO
        ai_thread = threading.Thread(target=_read_ai)
        ai_thread.start()
        time.sleep(0.1)

        self._ao_task.start()
        if self._co_task_2 is not None:
            self._co_task_2.start()   # armed and waiting for PFI12 trigger
        self._co_task.start()         # first pulse on PFI12 triggers co_task_2

        ai_thread.join()
        self._log("Acquisition complete.")

        self._co_task.wait_until_done(timeout=sc.total_acq_duration + 5)
        if self._co_task_2 is not None:
            self._co_task_2.wait_until_done(timeout=sc.total_acq_duration + 5)

        # Stop all tasks and re-arm for the next call
        self._co_task.stop()
        if self._co_task_2 is not None:
            self._co_task_2.stop()
        self._ao_task.stop()
        self._ai_task.stop()

        # Reshape into images, skipping the first flyback_Nx columns
        ny, nx = self._My_scan.shape
        img_inlens = AI_data[0].reshape(ny, nx)[:, sc.flyback_Nx:]
        img_SE     = AI_data[1].reshape(ny, nx)[:, sc.flyback_Nx:]

        params = {
            **self._sem_params,
            **cfg.__dict__,
            "scan_Ny": sc.scan_Ny,
            "scan_Nx": sc.scan_Nx,
            "step_size_Ny": sc.step_size_Ny,
            "step_size_Nx": sc.step_size_Nx,
            "flyback_Nx": sc.flyback_Nx,
            "flyback_strength_Nx": sc.flyback_strength_Nx,
            "scan_Ny_start_pos": sc.scan_Ny_start_pos,
            "scan_Nx_start_pos": sc.scan_Nx_start_pos,
            "dwell_time": sc.dwell_time,
            "flyback_Nx_duration": sc.flyback_Nx_duration,
            "pulse_width": sc.pulse_width,
            "defocus": sc.defocus,
            "total_acq_duration": sc.total_acq_duration,
            "total_scan_N": sc.total_scan_N,
            "My_scan": self._My_scan,
            "Mx_scan": self._Mx_scan,
        }

        return SEMResult(
            img_inlens=img_inlens,
            img_SE=img_SE,
            AI_data=AI_data,
            params=params,
        )

    # ------------------------------------------------------------------

    def close(self) -> None:
        """
        Stop and close all DAQ tasks and restore the SEM to its normal state.

        Called automatically when using the ``with`` statement.
        Safe to call multiple times or if :meth:`prepare` was not completed.
        """
        if not self._prepared:
            return

        for task_attr in ("_co_task", "_co_task_2", "_ao_task", "_ai_task"):
            task = getattr(self, task_attr, None)
            if task is not None:
                try:
                    task.stop()
                except Exception:
                    pass
                try:
                    task.close()
                except Exception:
                    pass
                setattr(self, task_attr, None)

        # 1. Restore SEM to internal scan control
        self.set_ext_scan_control(enable=False)
        self.set_frozen(freeze=True)
        if self.sem_cfg.beam_blank_after:
            self._beam_blank(False)
            self._log("Beam unblanked for normal SEM operation.")

        # 3. Release the fast blanker — PFI14 goes low
        # After _co_task_2 is closed, PFI14 floats. Fire one minimal pulse
        # with idle_state=LOW so the hardware drives it low (blanker released).
        if self.sem_cfg.co_pulse_term_2:
            try:
                with nidaqmx.Task() as t:
                    ch = t.co_channels.add_co_pulse_chan_time(
                        self.sem_cfg.co_channel_2,
                        idle_state=Level.LOW,
                        initial_delay=0.0,
                        low_time=1e-4,
                        high_time=1e-4,
                    )
                    ch.co_pulse_term = self.sem_cfg.co_pulse_term_2
                    t.timing.cfg_implicit_timing(
                        sample_mode=AcquisitionType.FINITE,
                        samps_per_chan=1,
                    )
                    t.start()
                    t.wait_until_done(timeout=5)
                    t.stop()
            except Exception as exc:
                self._log(f"close: could not drive {self.sem_cfg.co_pulse_term_2} low: {exc}")

        self._prepared = False
        self._log("Closed.")

    # ------------------------------------------------------------------

    def __enter__(self):
        """Enable use as a context manager: ``with ScanAcquisition(...) as acq:``"""
        self.prepare()
        return self

    def __exit__(self, *args):
        self.close()

    # ------------------------------------------------------------------

    def run(self) -> SEMResult:
        """
        Convenience method for a single acquisition.

        Equivalent to calling :meth:`prepare`, :meth:`acquire`,
        and :meth:`close` in sequence. Use the ``with`` statement
        and :meth:`acquire` directly for repeated scans.

        Returns
        -------
        SEMResult
        """
        self.prepare()
        try:
            return self.acquire()
        finally:
            self.close()


# ===========================================================================
# Convenience: quick-scan function
# ===========================================================================

def quick_scan(
    scan_Ny: int = 200,
    scan_Nx: int = 200,
    dwell_time: float = 200e-6,
    scan_Ny_start_pos: int = 375,
    scan_Nx_start_pos: int = 454,
    flyback_Nx: int = 3,
    save_stem: Optional[str] = None,
    show: bool = True,
    **kwargs,
) -> SEMResult:
    """
    Convenience wrapper: connect, scan, display, optionally save.

    Parameters
    ----------
    scan_Ny, scan_Nx : int
        Number of scan lines / pixels per line.
    dwell_time : float
        Pixel dwell time in seconds.
    scan_Ny_start_pos, scan_Nx_start_pos : int
        ROI start position in native SEM pixels.
    flyback_Nx : int
        Number of flyback points per line.
    save_stem : str, optional
        If provided, save results to ``<save_stem>.pkl`` etc.
    show : bool
        Display images after acquisition.
    **kwargs
        Passed to :class:`SEMConfig` for hardware overrides.

    Returns
    -------
    SEMResult
    """
    sem_cfg = SEMConfig(**{k: v for k, v in kwargs.items()
                           if k in SEMConfig.__dataclass_fields__})
    scan_cfg = ScanConfig(
        scan_Ny=scan_Ny,
        scan_Nx=scan_Nx,
        dwell_time=dwell_time,
        scan_Ny_start_pos=scan_Ny_start_pos,
        scan_Nx_start_pos=scan_Nx_start_pos,
        flyback_Nx=flyback_Nx,
    )
    acq = ScanAcquisition(sem_cfg, scan_cfg)
    result = acq.run()

    if show:
        result.show()
    if save_stem:
        result.save(stem=save_stem)

    return result
