import numpy as np
import time
import logging
from .scan import ScanConfig, ScanModel

logger = logging.getLogger(__name__)

class SEMSimulator:
    """
    Unified Simulator for SEMController.
    Generates synthetic InLens/SE2 and Timepix3-like hit streams.
    """
    def __init__(self, config: ScanConfig = None):
        self.cfg = config or ScanConfig()
        self.is_simulator = True
        self.is_running = False

    def get_sem_state(self):
        """Mock hardware state."""
        return {
            "accelerate_voltage_kev": 15.0,
            "probe_current": 3.1,       # hardware_setup.PROBE_CURRENT_PA
            "wd": 0.008
        }

    def acquire_standard(self, config: ScanConfig, hw_params: dict):
        """Mock standard InLens/SE2 acquisition."""
        self.is_running = True
        ny, nx = config.ny, config.nx
        
        # Simulate acquisition time
        time.sleep(0.5) 
        
        # Generate synthetic data with noise and blobs
        img_inlens = np.random.normal(128, 20, (ny, nx)).astype(np.float32)
        img_se2 = np.random.normal(100, 30, (ny, nx)).astype(np.float32)
        
        # Add a blob to SE2
        yy, xx = np.mgrid[0:ny, 0:nx]
        dist = np.sqrt((yy - ny/2)**2 + (xx - nx/2)**2)
        img_se2 += np.exp(-dist**2 / (2 * (ny/4)**2)) * 100.0
        
        self.is_running = False
        return {"inlens": img_inlens, "se2": img_se2}

    def acquire_streaming(self, config: ScanConfig, hw_params: dict, stream_processor, keep_alive=True):
        """Mock TPX3 hit streaming."""
        self.is_running = True
        ny, nx = config.ny, config.nx
        
        # Mock hits (address, tot, toa)
        num_chunks = 10
        hits_per_chunk = 5000
        
        shutter_start = int(time.time() * 1e9)
        stream_processor.set_shutter_start(shutter_start / 1.5625)
        
        for c in range(num_chunks):
            # Address spread (256x256 detector)
            dtype_hits = np.dtype([('address', '<u4'), ('tot', '<u4'), ('toa', '<u8')])
            hits = np.zeros(hits_per_chunk, dtype=dtype_hits)
            hits['address'] = np.random.randint(0, 256*256, hits_per_chunk)
            
            # Simulated ToA relative to shutter_start (in 1.5625ns ticks)
            # Spread hits across the fake scan duration
            dur_ticks = (nx * ny * config.dwell_time * 1e9) / 1.5625
            hits['toa'] = (shutter_start/1.5625 + c * (dur_ticks/num_chunks) + np.linspace(0, (dur_ticks/num_chunks), hits_per_chunk)).astype(np.uint64)
            hits['tot'] = 50
            
            stream_processor.add_chunk(hits, {'shutterStart': shutter_start/1.5625})
            time.sleep(0.05) # Simulate small delay
            
        self.is_running = False
        return True
