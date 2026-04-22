import copy
import typing
from nion.utils import Event
from nion.instrumentation import camera_base

class SEMCameraSettings(camera_base.CameraSettings):
    """
    Standard CameraSettings for SEM detectors.
    Relocated from nionswift_plugin to ptycho_sem.nion.
    """
    def __init__(self, camera_id: str, base_exposure_ms: float = 100.0):
        # these events must be defined
        self.current_frame_parameters_changed_event = Event.Event()
        self.record_frame_parameters_changed_event = Event.Event()
        self.profile_changed_event = Event.Event()
        self.frame_parameters_changed_event = Event.Event()

        # optional event and identifier for settings
        self.settings_changed_event = Event.Event()
        self.settings_id = camera_id

        self.__camera_id = camera_id

        # the list of possible modes should be defined here
        self.modes = ["Run", "Tune", "Snap"]

        # configure profiles (Run, Tune, Snap)
        default_dwell_time = 20e-6
        self.__settings = [
            camera_base.CameraFrameParameters({"exposure_ms": base_exposure_ms, "binning": 1, "dwell_time": default_dwell_time}),
            camera_base.CameraFrameParameters({"exposure_ms": base_exposure_ms * 2, "binning": 1, "dwell_time": default_dwell_time}),
            camera_base.CameraFrameParameters({"exposure_ms": base_exposure_ms * 10, "binning": 1, "dwell_time": default_dwell_time}),
        ]

        self.__current_settings_index = 0
        self.__frame_parameters = copy.deepcopy(self.__settings[self.__current_settings_index])
        self.__record_parameters = copy.deepcopy(self.__settings[-1])
        
        # Reference to the device for UI delegation
        self.camera_device: typing.Optional[typing.Any] = None

    def open_configuration_interface(self, api_broker: typing.Any) -> None:
        """Called by NionSwift UI when the Gear icon is clicked."""
        if self.camera_device and hasattr(self.camera_device, "open_configuration_interface"):
            self.camera_device.open_configuration_interface(api_broker)
        else:
            print(f"DEBUG: SEMCameraSettings.open_configuration_interface called for {self.__camera_id}")

    def initialize(self, **kwargs: typing.Any) -> None:
        pass

    def apply_settings(self, settings_dict: typing.Mapping[str, typing.Any]) -> None:
        if isinstance(settings_dict, dict):
            settings_list = settings_dict.get("settings", list())
            if len(settings_list) == len(self.modes):
                self.__settings = [camera_base.CameraFrameParameters(settings) for settings in settings_list]
            self.__current_settings_index = settings_dict.get("current_settings_index", 0)
            self.__frame_parameters = camera_base.CameraFrameParameters(settings_dict.get("current_settings", self.__settings[0].as_dict()))
            self.__record_parameters = copy.deepcopy(self.__settings[-1])

    def __save_settings(self) -> typing.Mapping[str, typing.Any]:
        return {
            "settings": [settings.as_dict() for settings in self.__settings],
            "current_settings_index": self.__current_settings_index,
            "current_settings": self.__frame_parameters.as_dict()
        }

    def get_frame_parameters_from_dict(self, d: typing.Mapping[str, typing.Any]) -> camera_base.CameraFrameParameters:
        return camera_base.CameraFrameParameters(d)

    def set_current_frame_parameters(self, frame_parameters: camera_base.CameraFrameParameters) -> None:
        self.__frame_parameters = copy.copy(frame_parameters)
        self.settings_changed_event.fire(self.__save_settings())
        self.current_frame_parameters_changed_event.fire(frame_parameters)

    def get_current_frame_parameters(self) -> camera_base.CameraFrameParameters:
        return camera_base.CameraFrameParameters(self.__frame_parameters.as_dict())

    def set_record_frame_parameters(self, frame_parameters: camera_base.CameraFrameParameters) -> None:
        self.__record_parameters = copy.copy(frame_parameters)
        self.record_frame_parameters_changed_event.fire(frame_parameters)

    def get_record_frame_parameters(self) -> camera_base.CameraFrameParameters:
        return self.__record_parameters

    def set_frame_parameters(self, settings_index: int, frame_parameters: camera_base.CameraFrameParameters) -> None:
        assert 0 <= settings_index < len(self.modes)
        frame_parameters = copy.copy(frame_parameters)
        self.__settings[settings_index] = frame_parameters
        if settings_index == self.__current_settings_index:
            self.set_current_frame_parameters(frame_parameters)
        if settings_index == len(self.modes) - 1:
            self.set_record_frame_parameters(frame_parameters)
        self.settings_changed_event.fire(self.__save_settings())
        self.frame_parameters_changed_event.fire(settings_index, frame_parameters)

    def get_frame_parameters(self, settings_index: int) -> camera_base.CameraFrameParameters:
        return copy.copy(self.__settings[settings_index])

    def set_selected_profile_index(self, settings_index: int) -> None:
        assert 0 <= settings_index < len(self.modes)
        if self.__current_settings_index != settings_index:
            self.__current_settings_index = settings_index
            self.set_current_frame_parameters(self.__settings[self.__current_settings_index])
            self.settings_changed_event.fire(self.__save_settings())
            self.profile_changed_event.fire(settings_index)
            
    @property
    def selected_profile_index(self) -> int:
        return self.__current_settings_index
