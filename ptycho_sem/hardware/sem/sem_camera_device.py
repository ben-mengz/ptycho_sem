import numpy as np
import logging
import typing
import os
import sys

# Add root to sys.path if not present to ensure 'src' is importable
# This helps when NionSwift loads the plugin from the hardware/ folder
root_dir = str(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

try:
    from src import SEMController
except ImportError:
    # Manual fallback if src is not yet in path (should not happen with the logic above)
    from ...src import SEMController

from nion.instrumentation import camera_base
from nion.data import DataAndMetadata
from nion.utils import Geometry, Event
import logging

logger = logging.getLogger(__name__)

class SEMCameraSettings:
    def __init__(self, camera_id: str):
        self.camera_id = camera_id
        self.current_frame_parameters_changed_event = Event.Event()
        self.record_frame_parameters_changed_event = Event.Event()
        self.profile_changed_event = Event.Event()
        self.frame_parameters_changed_event = Event.Event()
        
        # Default parameters
        self.__current_parameters = camera_base.CameraFrameParameters({"exposure_ms": 100, "binning": 1})
        self.__record_parameters = camera_base.CameraFrameParameters({"exposure_ms": 1000, "binning": 1})
        self.modes = ["Run", "Tune", "Snap"]
        self.selected_profile_index = 0

    def initialize(self, **kwargs):
        pass

    def close(self):
        pass

    def get_current_frame_parameters(self):
        return self.__current_parameters

    def get_record_frame_parameters(self):
        return self.__record_parameters

    def get_frame_parameters(self, index):
        return self.__current_parameters

    @property
    def current_frame_parameters(self):
        return self.__current_parameters

    @property
    def record_frame_parameters(self):
        return self.__record_parameters

    def set_selected_profile_index(self, index: int):
        self.selected_profile_index = index
        self.profile_changed_event.fire(index)

    def set_frame_parameters(self, index: int, frame_parameters):
        if index == 0: # Run
             self.__current_parameters = frame_parameters
        elif index == 1: # Tune/Record
             self.__record_parameters = frame_parameters
        self.frame_parameters_changed_event.fire(index, frame_parameters)

    def open_configuration_interface(self, api_broker):
        """Standard Nion interface for custom settings (Masking)."""
        from nion.ui import Dialog
        from nion.utils import Registry
        from nion.ui import Declarative
        u = Declarative.DeclarativeUI()
        # We need the device to update its mask/dwell parameters
        # Try to find it in the Registry if not directly available
        camera_device = None
        for component in Registry.get_components_by_type("camera_module"):
            if getattr(component, "camera_settings", None) == self:
                camera_device = getattr(component, "camera_device", None)
                break
        
        if not camera_device or self.camera_id not in ["bf_preview", "sem_bf_preview"]:
            # Default empty implementation for InLens/SE2 for now
            return

        ui = api_broker.get_ui(version="1.0")
        
        def on_mask_type_changed(text):
            camera_device.mask_type = text
            logger.info(f"BF-STEM: Mask type updated to {text}")

        def on_mask_radius_changed(value):
            camera_device.mask_radius = int(value)
            logger.info(f"BF-STEM: Mask radius updated to {value}")

        # Build the declarative UI description
        row1 = u.create_row(u.create_label(text="Mask Type:"), 
                            u.create_combo_box(items=["None", "Circle", "Annular"], 
                                               selected_item=getattr(camera_device, "mask_type", "None"), 
                                               on_current_text_changed=on_mask_type_changed))
        
        row2 = u.create_row(u.create_label(text="Mask Radius:"), 
                            u.create_slider(value=int(getattr(camera_device, "mask_radius", 128)), 
                                            minimum=1, maximum=256, 
                                            on_value_changed=on_mask_radius_changed))
        
        content = u.create_column(row1, row2, spacing=5, margin=10)
        
        # Display as a modeless dialog using the Declarative UI protocol
        ui.create_modeless_dialog(content, title="BF Preview Settings")

class SEMCameraDevice(camera_base.CameraDevice):
    """
    NionSwift Camera Device implementation for SEM InLens/SE2 detectors.
    Uses the unified src.SEMController as the backend.
    """
    def __init__(self, camera_id: str, channel_index: int, name: str, device: SEMController = None):
        # channel_index: 0 for InLens, 1 for SE2
        self.camera_id = camera_id
        self.camera_name = name
        self.name = name
        self.camera_type = "ronchigram" 
        self.__channel_index = channel_index
        
        # Initialize unified controller (Handling hardware/simulator automatically)
        if device is not None:
             self.__device = device
        else:
            from nion.utils import Registry
            existing_controllers = Registry.get_components_by_type("sem_controller")
            if existing_controllers:
                self.__device = existing_controllers[0]
                logger.info(f"SEMCameraDevice '{name}': Using existing SEMController from Registry.")
            else:
                self.__device = SEMController()
                # Note: connect_sem() should be called either here or in Nion's start_up
                self.__device.connect_sem() 
        
        self.__sensor_dimensions = Geometry.IntSize(height=768, width=1024)
        self.__readout_area = Geometry.IntRect.from_tlhw(0, 0, 768, 1024)
        self.exposure_s = 0.1
        self.frame_number = 0
        
        mode_str = "SIMULATOR" if self.__device.is_simulator else "HARDWARE"
        logger.info(f"SEMCameraDevice '{name}' initialized in {mode_str} mode (Backend: src.SEMController).")

    @property
    def sensor_dimensions(self) -> Geometry.IntSize:
        return self.__sensor_dimensions

    def update_sensor_dimensions(self, width: int, height: int):
        self.__sensor_dimensions = Geometry.IntSize(height=height, width=width)
        self.__readout_area = Geometry.IntRect.from_tlhw(0, 0, height, width)
        logger.info(f"SEMCameraDevice scan area globally updated to {width}x{height}")

    @property
    def readout_area(self) -> Geometry.IntRect:
        return self.__readout_area

    @readout_area.setter
    def readout_area(self, value: Geometry.IntRect):
        self.__readout_area = value

    @property
    def binning_values(self) -> typing.List[int]:
        return [1, 2, 4, 8]

    def close(self):
        # Resource cleanup handled by src.SEMController where possible
        pass

    def get_frame_data(self, readout_area: Geometry.IntRect, binning_shape: Geometry.IntSize, exposure_s: float, 
                       **kwargs) -> DataAndMetadata.DataAndMetadata:
        """
        NionSwift protocol to fetch raw frame data.
        Maps Nion readout parameters to our unified acquire_SE2 call.
        """
        ny = readout_area.height // binning_shape.height
        nx = readout_area.width // binning_shape.width
        # start_y, start_x = readout_area.top, readout_area.left # Used for scan offset
        
        try:
            # Delegate to unified src.SEMController
            # It provides both InLens and SE2 in one call
            img_inlens, img_se2 = self.__device.acquire_SE2(
                ny=int(ny), 
                nx=int(nx), 
                dwell_time=exposure_s / max(ny * nx, 1)
            )
            
            # Select correct data based on channel_index
            data = img_inlens if self.__channel_index == 0 else img_se2
            
        except Exception as e:
            logger.error(f"Nion Bridge Acquisition Error: {e}")
            data = np.zeros((ny, nx), dtype=np.float32)

        self.frame_number += 1
        metadata = {
            "hardware_source": {
                "frame_number": self.frame_number,
                "integration_count": 1
            }
        }
        return DataAndMetadata.DataAndMetadata(data.astype(np.float32), metadata=metadata)

    def acquire_image(self):
        """Standard acquire_image for older Nion hardware source types."""
        binning = Geometry.IntSize(height=1, width=1)
        data_and_metadata = self.get_frame_data(self.readout_area, binning, self.exposure_s)
        self.frame_number += 1
        return {
            "data": data_and_metadata.data,
            "properties": {
                "integration_count": 1,
                "binning": 1,
                "frame_number": self.frame_number
            }
        }

    @property
    def camera_settings(self):
        return {"exposure_ms": self.exposure_s * 1000.0, "binning": 1, "region": [0, 0, 1024, 1024]}

    def get_expected_dimensions(self, frame_parameters):
        return self.sensor_dimensions

    def get_expected_calibration(self, frame_parameters):
        from nion.data import Calibration
        # Standard SE2/InLens imaging uses step=1
        params = self.__device.get_scanning_params(step_x=1, step_y=1)
        if params:
            px_x = params['pixel_size_x']
            px_y = params['pixel_size_y']
            return [Calibration.Calibration(scale=px_y, units='m'), Calibration.Calibration(scale=px_x, units='m')]
        return [Calibration.Calibration(), Calibration.Calibration()]
