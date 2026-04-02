import numpy as np
import time
from .sem_scan import SEMResult

class SEMSimulator:
    """
    Simulator for SEM acquisition. 
    Provides the same API as SEMDevice/ScanAcquisition.
    """
    def __init__(self, sem_cfg=None, scan_cfg=None, verbose=True):
        self.sem_cfg = sem_cfg
        self.scan_cfg = scan_cfg
        self.verbose = verbose

    def update_parameters(self, width: int, height: int):
        """Update simulated resolution parameters."""
        from .sem_scan import ScanConfig
        if not self.scan_cfg:
            self.scan_cfg = ScanConfig(scan_Nx=width, scan_Ny=height)
        
        self.scan_cfg.scan_Nx = width
        self.scan_cfg.scan_Ny = height
        self.scan_cfg.scan_Nx_start_pos = 0
        self.scan_cfg.scan_Ny_start_pos = 0
        self._log(f"Resolution updated to {width}x{height}")
        
    def _log(self, msg):
        if self.verbose:
            print(f"[SEMSimulator] {msg}")

    def run(self, scan_cfg=None) -> SEMResult:
        """
        Simulate a scan and return a SEMResult.
        """
        if scan_cfg:
            self.scan_cfg = scan_cfg
            
        ny = self.scan_cfg.scan_Ny if self.scan_cfg else 256
        nx = self.scan_cfg.scan_Nx if self.scan_cfg else 256
        dwell = self.scan_cfg.dwell_time if self.scan_cfg else 1e-6
        
        self._log(f"Simulating scan: {ny}x{nx}, dwell={dwell}s")
        
        # Simulate acquisition time
        # For live performance, we might want to simulate a bit of delay
        # but Nion Swift's cycle will handle it.
        # time.sleep(ny * nx * dwell) # This might be too slow for UI tests if ny*nx is large
        
        # Generate synthetic data (noise + some patterns)
        # InLens: Channel 0
        img_inlens = np.random.uniform(-0.1, 0.1, (ny, nx))
        # Add a "nucleus" looking blob
        yy, xx = np.mgrid[0:ny, 0:nx]
        dist = np.sqrt((yy - ny/2)**2 + (xx - nx/2)**2)
        img_inlens += np.exp(-dist**2 / (2 * (ny/4)**2)) * 2.0 # Signal
        
        # SE2: Channel 1
        img_se = np.random.uniform(-0.1, 0.1, (ny, nx))
        img_se += np.exp(-dist**2 / (2 * (ny/6)**2)) * 1.5 # Different spot
        
        # Add some scan line noise
        line_noise = np.random.normal(0, 0.05, (ny, 1))
        img_inlens += line_noise
        img_se += line_noise

        self._log("Scan simulation complete.")
        
        return SEMResult(
            img_inlens=img_inlens,
            img_SE=img_se,
            AI_data=np.array([]), # Raw data not simulated
            params={
                "scan_Ny": ny,
                "scan_Nx": nx,
                "dwell_time": dwell,
                "mode": "Simulation"
            }
        )

    def close(self):
        self._log("Simulator closed.")
