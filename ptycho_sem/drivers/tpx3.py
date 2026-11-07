import logging
import threading
import time
import os
from pathlib import Path

import numpy as np

from .. import hardware_setup

logger = logging.getLogger(__name__)
_advssdk_logger = logging.getLogger("advssdk")

try:
    from advssdk import advs
    _ADVS_AVAILABLE = True
    # Suppress noisy per-command INFO traces from the SDK while keeping warnings/errors.
    _advssdk_logger.setLevel(logging.WARNING)
except ImportError:
    # Mock for testing
    class MockDevice:
        def __init__(self): pass
        def open(self, *args): pass
        def close(self): pass
        def finalize(self): pass
        class Board:
            def getBoardIds(self): return [0]
            def powerOn(self, *args): pass
            def powerOff(self, *args): pass
        board = Board()
        class Chip:
            def refresh(self): pass
            def getThresholdIds(self): return [0]
            def setThreshold(self, *args): pass
            def getThreshold(self, *args): pass
            def selectMode(self, *args): pass
        chip = Chip()
        class Trigger:
            def selectMode(self, *args): pass
            def setShutterDuration(self, *args): pass
            def trigger(self): pass
        trigger = Trigger()
        class Config:
            def load(self, *args): pass
        config = Config()
        class Acq:
            def setDataCallback(self, *args): pass
            def getChannelIds(self): return [0]
            def begin(self, *args): pass
            def abort(self, *args): pass
            def end(self, *args): pass
        acq = Acq()

    class MockAdvs:
        def Device(self): return MockDevice()
    advs = MockAdvs()
    _ADVS_AVAILABLE = False

class TPX3Driver:
    """
    Timepix3 via the Advaspec SDK, following the working Simple_GUI
    (sem_timepix_gui.py TimepixController): same connect order, the circular
    pixel mask applied right after config.load() (the only way it reliably
    commits on this hardware), and mask changes done by a full reconnect.
    """
    def __init__(self):
        self.device = None
        self.board_ids = []
        self.acq_ch = None
        self._acquisition_active = False
        self.last_error = None
        self.xml_path = None
        self.threshold_val = None
        self.original_mask = None      # mask as loaded from the XML config
        # Circular mask currently configured (mirrors TimepixController):
        # 1 = masked pixel; invert=False masks the disc, invert=True masks the outside.
        self.mask_enabled = False
        self.mask_radius = hardware_setup.DEFAULT_MASK_RADIUS
        self.mask_center_y = None
        self.mask_center_x = None
        self.mask_invert = False
        # Drawn mask (SEM Control -> Mask -> Draw Mask / Apply Drawn), 1 = masked.
        # When set it is pushed instead of the circle; kept across reconnects.
        self.mask_custom = None
        # "stem" (event readout, hardware-triggered raster) or "diffraction"
        # (frame readout, one software-triggered shutter per pattern), as in
        # Simple_GUI's TimepixController.mode. Switching is a full reconnect.
        self.mode = None
        # STEM trigger variant (TimepixController.stem_trigger_variant):
        # "duration" (STEM_TRIGGER_MODE: BF preview / live) or "level"
        # (STEM_LEVEL_TRIGGER_MODE: 4D-STEM). Kept across mask reconnects.
        self.stem_trigger_variant = "duration"
        self._stem_threshold = None
        self._diff_callback_registered = False
        self._diff_result = {}
        self._diff_done_event = threading.Event()

    def _resolve_config_xml_path(self, config_xml_path: str | None) -> Path | None:
        candidates = []
        if config_xml_path:
            candidates.append(Path(config_xml_path))
        env_xml_path = os.getenv("TPX3_XML_PATH")
        if env_xml_path:
            candidates.append(Path(env_xml_path))
        candidates.extend([
            Path(r"C:\Main\Projects\2024_Timepix\E10-W0128.xml"),
            Path(r"C:\Main\Software\Python\_Projects\2024_Timepix\E10-W0128.xml"),
            Path(r"C:\Main\Software\Python\_Projects\2026_MCP-SEM_Meng\260319_test\E10-W0128.xml"),
        ])
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def initialize(self, config_xml_path: str = None, threshold_val: float = hardware_setup.DEFAULT_THRESHOLD):
        """Connect the Timepix3 (no-op if already connected). Returns False and
        sets ``last_error`` on failure."""
        if self.device:
            return True
        try:
            self._connect(config_xml_path, threshold_val)
            self.last_error = None
            return True
        except Exception as e:
            self.last_error = str(e)
            logger.error(f"Failed to initialize TPX3: {e}")
            self._close_device()
            return False

    def _connect(self, config_xml_path, threshold_val, mode="stem", shutter_duration=None):
        """TimepixController.connect, in the same order. mode="diffraction" uses
        the diffraction chip/trigger modes and never a circular mask."""
        if not _ADVS_AVAILABLE:
            raise RuntimeError("advssdk is not installed on this machine.")
        xml_path = self._resolve_config_xml_path(config_xml_path or self.xml_path)
        if xml_path is None:
            raise RuntimeError("TPX3 config XML (E10-W0128.xml) not found; set TPX3_XML_PATH.")

        self.device = advs.Device()
        if not self.device.enumerate():
            raise RuntimeError("No Timepix device found.")
        self.device.open(hardware_setup.TPX_DEVICE_LOCATOR)

        self.board_ids = self.device.board.getBoardIds()
        for bid in self.board_ids:
            if not self.device.board.isPowered(bid):
                self.device.board.powerOn(bid)
        self.device.chip.refresh()

        with open(xml_path, "rb") as f:
            xml_string = f.read().decode("utf-8")
        self.device.config.load("xml", xml_string)
        self.xml_path = str(xml_path)
        self.threshold_val = threshold_val
        logger.info(f"Loaded TPX3 config XML: {xml_path}")

        try:
            self.original_mask = np.asarray(self.device.config.getMask())
        except Exception:
            self.original_mask = None
        if self.mask_enabled and mode == "stem":
            self._push_circular_mask()

        self.device.bias.setBias(hardware_setup.TPX_BIAS_ID, hardware_setup.TPX_BIAS_V)
        thresholds = self.device.chip.getThresholdIds()
        self.device.chip.setThreshold(thresholds[0], threshold_val)
        if mode == "diffraction":
            self.device.chip.selectMode(hardware_setup.DIFF_CHIP_MODE)
            self.device.trigger.selectMode(hardware_setup.DIFF_TRIGGER_MODE)
        else:
            self.device.chip.selectMode(hardware_setup.STEM_CHIP_MODE)
            self.device.trigger.selectMode(hardware_setup.STEM_LEVEL_TRIGGER_MODE if self.stem_trigger_variant == "level"
                                           else hardware_setup.STEM_TRIGGER_MODE)
        if shutter_duration is not None:
            self.device.trigger.setShutterDuration(shutter_duration)
        self.acq_ch = self.device.acq.getChannelIds()[0]
        self.mode = mode
        logger.info("TPX3 Detector initialized successfully (%s mode%s).", mode,
                    ", level trigger" if mode == "stem" and self.stem_trigger_variant == "level" else "")

    def _push_circular_mask(self):
        """TimepixController.set_mask: build and push the circular mask.
        Deliberately no chip.refresh() afterwards (it would reload the XML mask)."""
        dims = self.device.config.getMaskSize()
        if self.mask_custom is not None:
            mask = np.asarray(self.mask_custom, dtype=np.uint8)
            if mask.shape != (dims.height, dims.width):
                raise RuntimeError(f"Drawn mask is {mask.shape[0]}x{mask.shape[1]} px, the detector "
                                   f"{dims.height}x{dims.width} px.")
            self.device.config.setMask(hardware_setup.mask_to_device(mask))
            return mask
        cy = dims.height / 2 if self.mask_center_y is None else self.mask_center_y
        cx = dims.width / 2 if self.mask_center_x is None else self.mask_center_x
        mask = hardware_setup.create_circular_mask(dims.height, dims.width, cy, cx, self.mask_radius)
        if self.mask_invert:
            mask = (1 - mask).astype(mask.dtype)
        # Built in image orientation (Cy/Cx as seen in Nion); MASK_ORIENTATION turns it
        # to the detector's own pixel order.
        self.device.config.setMask(hardware_setup.mask_to_device(mask))
        return mask

    def reinit_with_mask(self, mask_enabled, mask_radius=hardware_setup.DEFAULT_MASK_RADIUS,
                         mask_center_y=None, mask_center_x=None, mask_invert=False):
        """TimepixController.reinit_with_mask: full disconnect + reconnect with the
        circular mask applied (or, when disabled, the XML's original mask kept)."""
        if self.xml_path is None:
            raise RuntimeError("Timepix is not connected yet - start the preview once first.")
        if self.mode == "diffraction":
            raise RuntimeError("The mask only applies to STEM scanning mode (the Timepix is in diffraction mode).")
        xml_path, threshold_val = self.xml_path, self.threshold_val
        self.mask_enabled = bool(mask_enabled)
        self.mask_radius = float(mask_radius)
        self.mask_center_y = mask_center_y
        self.mask_center_x = mask_center_x
        self.mask_invert = bool(mask_invert)
        self._close_device()
        self._connect(xml_path, threshold_val)

    def reinit_mode(self, mode, shutter_duration=None, threshold_val=None):
        """TimepixController.reinit_mode: full disconnect + reconnect in 'stem' or
        'diffraction' mode. Diffraction: threshold default 20 keV, shutter =
        dwell, no circular mask. STEM: the STEM threshold and mask settings from
        before diffraction mode come back."""
        if mode not in ("stem", "diffraction"):
            raise ValueError("mode must be 'stem' or 'diffraction'")
        if mode == "diffraction":
            if self.mode != "diffraction":
                self._stem_threshold = self.threshold_val
            threshold = hardware_setup.DEFAULT_DIFF_THRESHOLD if threshold_val is None else threshold_val
            shutter = shutter_duration if shutter_duration is not None else hardware_setup.DEFAULT_DIFF_DWELL_MS / 1000.0
        else:
            threshold = threshold_val if threshold_val is not None else (
                self._stem_threshold if self._stem_threshold is not None else hardware_setup.DEFAULT_THRESHOLD)
            shutter = None      # set per scan
        xml_path = self.xml_path
        self._close_device()
        try:
            self._connect(xml_path, threshold, mode=mode, shutter_duration=shutter)
            self.last_error = None
        except Exception as e:
            self.last_error = str(e)
            self._close_device()
            raise

    def set_threshold(self, threshold_val):
        """Change the STEM threshold. As in Simple_GUI (TimepixController.connect)
        the threshold is only set while connecting, so a different value means a
        full reconnect (mode, mask and trigger variant kept). True if it reconnected."""
        threshold_val = float(threshold_val)
        if self.threshold_val is not None and abs(float(self.threshold_val) - threshold_val) < 1e-9:
            return False
        if self.device is None:
            self.threshold_val = threshold_val      # used when it next connects
            return False
        if self.mode == "diffraction":
            raise RuntimeError("Timepix is in diffraction mode - switch back to STEM mode first.")
        xml_path = self.xml_path
        self._close_device()
        try:
            self._connect(xml_path, threshold_val)
            self.last_error = None
        except Exception as e:
            self.last_error = str(e)
            self._close_device()
            raise
        logger.info("TPX3 threshold changed to %g keV (reconnected).", threshold_val)
        return True

    def set_stem_trigger_variant(self, variant):
        """TimepixController.reinit_mode("stem", trigger_variant=...): switch the
        STEM trigger between "duration" and "level". A full reconnect when the
        Timepix is connected; otherwise used when it next connects."""
        if variant not in ("duration", "level"):
            raise ValueError("variant must be 'duration' or 'level'")
        if self.mode == "diffraction":
            raise RuntimeError("Timepix is in diffraction mode - switch back to STEM mode first.")
        if variant == self.stem_trigger_variant:
            return
        self.stem_trigger_variant = variant
        if self.device is None:
            return
        xml_path, threshold_val = self.xml_path, self.threshold_val
        self._close_device()
        try:
            self._connect(xml_path, threshold_val)
            self.last_error = None
        except Exception as e:
            self.last_error = str(e)
            self._close_device()
            raise

    def _ensure_diffraction_callback(self):
        """Register the frame callback once per channel and reuse it
        (TimepixController._ensure_diffraction_callback)."""
        if self._diff_callback_registered:
            return
        self._diff_result = {}
        self._diff_done_event = threading.Event()

        def _cb(addresses, events, itots):
            self._diff_result["data"] = (np.copy(addresses), np.copy(events), np.copy(itots))
            self._diff_done_event.set()

        self.device.acq.setDataCallback(self.acq_ch, _cb)
        self._diff_callback_registered = True

    def acquire_single_diffraction_frame(self, timeout=None):
        """TimepixController.acquire_single_diffraction_frame: one software-
        triggered shutter -> 256x256 per-pixel event counts. Diffraction mode only."""
        if self.device is None:
            raise RuntimeError("Timepix is not connected.")
        if self.mode != "diffraction":
            raise RuntimeError("Timepix is not in diffraction mode.")
        self._ensure_diffraction_callback()
        self._diff_result.clear()
        self._diff_done_event.clear()
        self.device.acq.begin(self.acq_ch)
        try:
            self.device.trigger.trigger()
            got_frame = self._diff_done_event.wait(timeout=10.0 if timeout is None else timeout)
        finally:
            # Always close the attempt, frame or not (GUI: a begun-but-never-
            # aborted acquisition leaves the channel in a bad state).
            try:
                self.device.acq.abort(self.acq_ch)
            except Exception:
                pass
        if not got_frame:
            raise TimeoutError("Timed out waiting for a diffraction frame (beam blanked or no hits?).")
        addresses, events, _itots = self._diff_result["data"]
        size = hardware_setup.DETECTOR_SIZE
        image = np.zeros(size * size, dtype=np.uint32)
        if addresses.size:
            image[addresses] = events
        return image.reshape(size, size)

    def get_mask(self):
        """Read back the mask currently active on the device (1 = masked)."""
        if self.device is None:
            raise RuntimeError("Timepix is not connected.")
        # In image orientation, as drawn (MASK_ORIENTATION is its own inverse).
        return hardware_setup.mask_to_device(np.asarray(self.device.config.getMask()))

    def start_acquisition(self, duration: float, callback_func):
        """Arm the shutter for ``duration`` and begin (hardware-triggered). With
        the level trigger the trigger signal closes the shutter, so no duration."""
        if not self.device: return False

        try:
            if not (self.mode == "stem" and self.stem_trigger_variant == "level"):
                self.device.trigger.setShutterDuration(duration)
            self.device.acq.setDataCallback(self.acq_ch, callback_func)
            self.device.acq.begin(self.acq_ch)
            self._acquisition_active = True
            return True
        except Exception as e:
            logger.error(f"Failed to start TPX3 acquisition: {e}")
            return False

    def end_acquisition(self):
        """End the current acquisition while keeping the detector handle open."""
        if not self.device or self.acq_ch is None or not self._acquisition_active:
            return
        try:
            self.device.acq.abort(self.acq_ch)
        except Exception:
            pass
        try:
            self.device.acq.end(self.acq_ch)
        except Exception:
            pass
        finally:
            self._acquisition_active = False

    def _close_device(self):
        """TimepixController.disconnect (keeps xml_path/mask settings for reconnect)."""
        if self.device is not None:
            try:
                if self.acq_ch is not None:
                    self.device.acq.abort(self.acq_ch)
                    self.device.acq.end(self.acq_ch)
            except Exception:
                pass
            try:
                for bid in reversed(self.board_ids):
                    self.device.board.powerOff(bid)
            except Exception:
                pass
            try:
                self.device.close()
                self.device.finalize()
            except Exception:
                pass
        self.device = None
        self.board_ids = []
        self.acq_ch = None
        self._acquisition_active = False
        self._diff_callback_registered = False
        self.mode = None

    def stop_acquisition(self):
        """Stop and fully disconnect the detector."""
        if not self.device: return
        self._close_device()
        logger.info("TPX3 Detector finalized.")
