import numpy as np
import logging
import typing
import os
import sys
import threading
import time

# Add root to sys.path
root_dir = str(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src import SEMController
from nion.instrumentation import camera_base
from nion.data import DataAndMetadata
from nion.utils import Geometry

logger = logging.getLogger(__name__)

class BFPreviewCameraDevice(camera_base.CameraDevice):
    """
    NionSwift Camera Device for Bright Field (BF) Preview.
    Provides live BF/Masked view without mandatory storage.
    """
    def __init__(self, camera_id: str = "bf_preview", name: str = "BF Preview", controller: SEMController = None, **kwargs):
        self.camera_id = camera_id
        self.camera_name = name
        self.name = name
        self.camera_type = "ronchigram" 
        
        # Initialize unified controller (Handling hardware/simulator automatically)
        device = controller or kwargs.get("device")
        if device is not None:
             self.__device = device
        else:
            from nion.utils import Registry
            existing_controllers = Registry.get_components_by_type("sem_controller")
            if existing_controllers:
                self.__device = existing_controllers[0]
                logger.info(f"BFPreviewCameraDevice: Using existing SEMController from Registry.")
            else:
                self.__device = SEMController()
                self.__device.connect_sem()
        
        # Default Settings
#        self.__sensor_dimensions = Geometry.IntSize(height=250, width=250)
#        self.__readout_area = Geometry.IntRect.from_tlhw(0, 0, 250, 250)
        self.exposure_precision = -6 # Microseconds display in Nion UI
        
        # BF Preview Specific Settings
        self.save_raw_data = False
        self.mask_center = (128, 128) # Initialize center BEFORE type/radius to avoid crash in setters
        
        # Use private attributes for initial state to avoid triggering setters immediately
        self._mask_type = "None"
        self._mask_radius = 128
        self._mask_array = np.ones((256, 256), dtype=np.bool_)
        
        # Use public setters if needed for initial computation
        self.mask_type = 'Annular'
        self.mask_radius = 128
        
        self.exposure_precision = -6 
        self._nx = 500
        self._ny = 500
        self.step_x = 1
        self.step_y = 1
        self.dwell_time = 10e-6
        self.__sensor_dimensions = Geometry.IntSize(height=self._ny, width=self._nx)
        self.__readout_area = Geometry.IntRect.from_tlhw(0, 0, self._ny, self._nx)
        self.frame_number = 0
        self._thresholdVal = 20.0
        # Internal mask state
        self._mask_array = np.ones((256, 256), dtype=np.bool_)
        self._update_mask_array()
        
        # Watchdog for Persistent Hardware
        self._last_request_time = 0.0
        self._reaper_running = True
        self._reaper_thread = threading.Thread(target=self._watchdog_reaper, daemon=True)
        self._reaper_thread.start()
        
        logger.info(f"BFPreviewCameraDevice initialized. Dwell time mapping (20us) active.")

    @property
    def nx(self): return self._nx
    @nx.setter
    def nx(self, value):
        self._nx = int(value)
        self.__sensor_dimensions = Geometry.IntSize(height=self._ny, width=self._nx)
        self.__readout_area = Geometry.IntRect.from_tlhw(0, 0, self._ny, self._nx)

    @property
    def ny(self): return self._ny
    @ny.setter
    def ny(self, value):
        self._ny = int(value)
        self.__sensor_dimensions = Geometry.IntSize(height=self._ny, width=self._nx)
        self.__readout_area = Geometry.IntRect.from_tlhw(0, 0, self._ny, self._nx)

    def _update_mask_array(self):
        """Pre-calculate the 256x256 bitmask based on current type and radius."""
        Y, X = np.ogrid[:256, :256]
        cy, cx = self.mask_center
        dist_sq = (X - cx)**2 + (Y - cy)**2
        
        if self.mask_type == "Circle": # Inside
            self._mask_array = dist_sq <= self.mask_radius**2
        elif self.mask_type == "Annular": # Outside
            self._mask_array = dist_sq > self.mask_radius**2
        else: # None
            self._mask_array = np.ones((256, 256), dtype=np.bool_)
            
        # If we are currently acquiring, push the mask to the processor immediately
        if self.__device and self.__device.bf_preview_processor:
            self.__device.bf_preview_processor.set_mask(self._mask_array)

    @property
    def mask_radius(self):
        return getattr(self, "_mask_radius", 128)

    @mask_radius.setter
    def mask_radius(self, value):
        self._mask_radius = int(value)
        self._update_mask_array()

    @property
    def mask_type(self):
        return getattr(self, "_mask_type", "None")

    @mask_type.setter
    def mask_type(self, value):
        self._mask_type = value
        self._update_mask_array()

    def acquire_bf_preview(self, ny=None, nx=None, mask=None, step_x=None, step_y=None, dwell_time=None,keep_alive=False,**kwargs):
        """Standard BF acquisition using stored nx/ny/steps/dwell if not provided."""
        ny = ny if ny is not None else self._ny
        nx = nx if nx is not None else self._nx
        
        # Merge our persistent settings into kwargs if they aren't already there
        # Use setdefault to honor values passed specifically by the caller (like the stop-apply-start logic)
        if step_x is None: step_x = self.step_x
        if step_y is None: step_y = self.step_y
        if dwell_time is None: dwell_time = self.dwell_time
        
        return self.__device.acquire_bf_preview(ny=ny, nx=nx, mask=mask, step_x=step_x, step_y=step_y, dwell_time=dwell_time,keep_alive=keep_alive,ThresholdVal=kwargs.get('ThresholdVal', self._thresholdVal))

    @property
    def exposure_s(self) -> float:
        """Map Standard Nion Time to internal Dwell Time."""
        return self.dwell_time
    
    @exposure_s.setter
    def exposure_s(self, value: float):
        self.dwell_time = value
        logger.info(f"BF-STEM: Dwell time updated via UI to {value * 1e6:.1f} us")

    @property
    def ThresholdVal(self) -> float:
        """Map Standard Nion Time to internal Dwell Time."""
        return self._thresholdVal
    
    @exposure_s.setter
    def ThresholdVal(self, value: float):
        self._thresholdVal = value
    @property
    def sensor_dimensions(self) -> Geometry.IntSize:
        return self.__sensor_dimensions

    @property
    def readout_area(self) -> Geometry.IntRect:
        return self.__readout_area

    @readout_area.setter
    def readout_area(self, value: Geometry.IntRect):
        self.__readout_area = value

    @property
    def binning_values(self) -> typing.List[int]:
        return [1] # Only binning 1 for now

    def get_frame_data(self, readout_area: Geometry.IntRect, binning_shape: Geometry.IntSize, exposure_s: float, 
                       **kwargs) -> DataAndMetadata.DataAndMetadata:
        """
        Trigger a 4D-STEM scan if not running, and return the CURRENT processed BF/Masked preview.
        """
        ny = readout_area.height // binning_shape.height
        nx = readout_area.width // binning_shape.width
        
        # 0. Activity Heartbeat
        self._last_request_time = time.time()
        
        # 1. Start Acquisition in background thread if not already running
        if getattr(self.__device, 'is_acquiring', False) is False:
            self.__device.is_acquiring = True
            
            # Start background acquisition (Use keep_alive for persistent handles)
            acq_thread = threading.Thread(
                target=self.acquire_bf_preview, 
                args=(ny, nx), 
                kwargs={"mask": self._mask_array, "dwell_time": self.dwell_time, "keep_alive": True,'ThresholdVal': self.ThresholdVal}
            )
            acq_thread.daemon = True
            acq_thread.start()
            
        
        # 2. Return CURRENT state of the accumulation buffer
        img = np.zeros((ny, nx), dtype=np.float32)
        hit_count = 0
        raw_data = None
        
        if self.__device.bf_preview_processor:
            img = self.__device.bf_preview_processor.get_preview()
            hit_count = self.__device.bf_preview_processor.processed_hits
            # If acquisition just finished, we might want the full hit stream
            if not self.__device.is_acquiring:
                result = self.__device.bf_preview_processor.get_frame_data()
                raw_data = result.get("raw_data")

        self.frame_number += 1
        metadata = {
            "hardware_source": {
                "frame_number": self.frame_number,
                "integration_count": 1,
                "hit_count": hit_count,
                "is_acquiring": self.__device.is_acquiring
            },
            "bf_preview": {
                "raw_hits": raw_data 
            }
        }
        return DataAndMetadata.DataAndMetadata(img.astype(np.float32), metadata=metadata)
    
    def _watchdog_reaper(self):
        """
        Background thread that stops the detector hardware if inactive for > 3 seconds.
        This provides a graceful 'Proper Stop' when the user pauses in NionSwift.
        """
        while self._reaper_running:
            # If we were active recently but now quiet, call stop
            if self._last_request_time > 0:
                idle_time = time.time() - self._last_request_time
                if idle_time > 3.0:
                    # Check if we are currently mid-acquisition before killing handles
                    if not self.__device.is_acquiring:
                        if self.__device.device is not None:
                            logger.info("Watchdog: Inactivity detected (>3s). Finalizing detector hardware.")
                            self.__device.stop_epix_streaming()
                            self._last_request_time = 0 # Reset heartbeat
            time.sleep(1.0)

    def close(self):
        """NionSwift lifecycle: cleanup on close."""
        self._reaper_running = False
        self.__device.stop_epix_streaming()

    @property
    def dwell_time_us(self) -> float:
        return self.dwell_time * 1e6
    
    @dwell_time_us.setter
    def dwell_time_us(self, value: float):
        self.dwell_time = value / 1e6
        logger.info(f"Dwell time updated to {value} us")

    @property
    def save_raw_hits(self) -> bool:
        return self.save_raw_data
    
    @save_raw_hits.setter
    def save_raw_hits(self, value: bool):
        self.save_raw_data = value
        self.__device.save_raw_data = value
        logger.info(f"Raw data saving set to {value}")

    @property
    def camera_settings(self):
        return {
            "exposure_ms": self.exposure_s * 1000.0,
            "dwell_time_us": self.dwell_time * 1e6,
            "save_raw_data": self.save_raw_data,
            "mask_type": self.mask_type,
            "mask_radius": self.mask_radius
        }

    def open_configuration_interface(self, api_broker: typing.Any, **kwargs):
        """Standard NionSwift protocol handler. In this implementation, the configuration 
           UI is managed directly by the SEM Agents plugin to allow for richer integration."""
        pass

    # Standard Nion protocol methods
    def acquire_image(self):
        binning = Geometry.IntSize(height=1, width=1)
        data_and_metadata = self.get_frame_data(self.__readout_area, binning, self.exposure_s)
        self.frame_number += 1
        return {
            "data": data_and_metadata.data,
            "properties": {
                "binning": 1,
                "frame_number": self.frame_number
            }
        }

    def get_expected_dimensions(self, frame_parameters):
        return self.sensor_dimensions
        
    def get_expected_calibration(self, frame_parameters):
        from nion.data import Calibration
        # BF Preview uses configurable step_x and step_y
        params = self.__device.get_scanning_params(step_x=self.step_x, step_y=self.step_y)
        if params:
            px_x = params['pixel_size_x']
            px_y = params['pixel_size_y']
            return [Calibration.Calibration(scale=px_y, units='m'), Calibration.Calibration(scale=px_x, units='m')]
        return [Calibration.Calibration(), Calibration.Calibration()]
