import numpy as np
from dataclasses import dataclass

@dataclass
class ScanConfig:
    """
    Configuration for scan geometry and timing.
    Supports legacy names (scan_Ny, scan_Nx) for plugin compatibility.
    """
    ny: int = 256
    nx: int = 256
    step_y: float = 1.0
    step_x: float = 1.0
    start_y: int = 0
    start_x: int = 0
    flyback_nx: int = 2            # Simple_GUI DEFAULT_FLYBACK_NX
    flyback_strength: float = 20.0  # Simple_GUI DEFAULT_FLYBACK_STRENGTH
    dwell_time: float = 20e-6
    flyback_duration: float = 10e-6
    pulse_width: float = 1e-7

    def __init__(self, **kwargs):
        # Handle legacy names
        if 'scan_Ny' in kwargs: kwargs['ny'] = kwargs.pop('scan_Ny')
        if 'scan_Nx' in kwargs: kwargs['nx'] = kwargs.pop('scan_Nx')
        
        # Dataclass manual init for fields
        for key, value in kwargs.items():
            setattr(self, key, value)
        
        # Default initialization for missing fields
        if not hasattr(self, 'ny'): self.ny = 256
        if not hasattr(self, 'nx'): self.nx = 256
        if not hasattr(self, 'step_y'): self.step_y = 1.0
        if not hasattr(self, 'step_x'): self.step_x = 1.0
        if not hasattr(self, 'start_y'): self.start_y = 0
        if not hasattr(self, 'start_x'): self.start_x = 0
        if not hasattr(self, 'flyback_nx'): self.flyback_nx = 2
        if not hasattr(self, 'flyback_strength'): self.flyback_strength = 20.0
        if not hasattr(self, 'dwell_time'): self.dwell_time = 20e-6
        if not hasattr(self, 'flyback_duration'): self.flyback_duration = 10e-6
        if not hasattr(self, 'pulse_width'): self.pulse_width = 1e-7

    @property
    def scan_Ny(self): return self.ny
    @property
    def scan_Nx(self): return self.nx

class ScanModel:
    """
    Pure mathematics of the scan path.
    """
    def __init__(self, config: ScanConfig):
        self.cfg = config

    def generate_coordinates(self):
        """Generates pixel coordinates including flyback."""
        total_nx = self.cfg.nx + self.cfg.flyback_nx
        
        # 1. Flyback (X)
        flyback_x_arr = np.linspace(-1, 0, self.cfg.flyback_nx + 1)[0:-1] * self.cfg.flyback_strength
        flyback_x_mat = np.tile(flyback_x_arr, (self.cfg.ny, 1))

        # 2. Main Grid
        mx_arr = np.arange(0, self.cfg.nx) * self.cfg.step_x
        my_arr = np.arange(0, self.cfg.ny) * self.cfg.step_y
        mx_mat, my_mat = np.meshgrid(mx_arr, my_arr)

        # 3. Combine
        x_pos = np.append(flyback_x_mat, mx_mat, axis=1)
        yy_first_col = my_mat[:, [0]]
        yy_flyback = np.tile(yy_first_col, (1, self.cfg.flyback_nx))
        y_pos = np.hstack((yy_flyback, my_mat))

        return y_pos, x_pos

    def map_to_voltages(self, y_pos, x_pos, hw_params: dict):
        """Maps pixel coordinates to DAQ voltages."""
        x_vpp = (2 * hw_params['ext_max_v_x']) / hw_params['def_pix_x']
        y_vpp = (2 * hw_params['ext_max_v_y']) / hw_params['def_pix_y']

        yy_v = 0.8 * hw_params['ext_vy_scale'] * ((y_pos + self.cfg.start_y + hw_params['ext_vy_offset']) * y_vpp - hw_params['ext_max_v_y'])
        xx_v = 0.8 * hw_params['ext_vx_scale'] * ((x_pos + self.cfg.start_x + hw_params['ext_vx_offset']) * x_vpp - hw_params['ext_max_v_x'])
        
        return np.vstack((yy_v.flatten(), xx_v.flatten()))

    def generate_pulses(self):
        """Generates the [high_time, low_time] pulse train."""
        dwell_pulse = [self.cfg.pulse_width, self.cfg.dwell_time - self.cfg.pulse_width]
        
        if self.cfg.flyback_nx == 0:
            return np.asarray(([dwell_pulse] * self.cfg.nx) * self.cfg.ny)
        else:
            flyback_pulse = [self.cfg.pulse_width, (self.cfg.flyback_duration / self.cfg.flyback_nx) - self.cfg.pulse_width]
            return np.asarray(([flyback_pulse] * self.cfg.flyback_nx + [dwell_pulse] * self.cfg.nx) * self.cfg.ny)
