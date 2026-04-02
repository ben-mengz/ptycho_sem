import numpy as np
import time
from .bf_preview_stream_processor import BFPreviewStreamProcessor

class SEMController:
    """
    Simulator for Zeiss SEM imaging and 4D-STEM acquisition.
    Simulates hardware behavior for software debugging and UI development.
    """
    def __init__(self, sem_api_id='SIMULATOR'):
        self.sem_api = "SIMULATOR_API"
        self.sem_api_id = sem_api_id
        self.scan_state = {}
        self.simulated_pixel_size = 1e-9
        self.is_acquiring = False
        self.bf_preview_processor = None
        self.device = None # Mock handle for persistent streaming
        self.last_shutter_start = 12345678.0 # Starting mock time

    def connect_sem(self):
        """Mock hardware connection."""
        print("SIMULATOR: Successfully initialized virtual Zeiss SEM API.")
        return "Successfully connected to Simulator SEM API."

    def get_sem_state(self):
        """Mock current hardware semantic state."""
        return {
            "accelerate_voltage_kev": 30.0,
            "probe_current": 100.0,
            "camera_dwell_time": self.scan_state.get('dwell_time', 200e-6),
            "convergence_angle": 6.5,
        }

    def get_scanning_params(self, step_x=1, step_y=1):
        """
        Mock current scanning configuration with scaled pixel sizes.
        """
        return {
            'pixel_size': self.simulated_pixel_size,
            'pixel_size_x': self.simulated_pixel_size * step_x,
            'pixel_size_y': self.simulated_pixel_size * step_y,
            'width': 1024,
            'height': 768,
            'mag': 1000.0,
            'wd': 0.008
        }

    def setup_scan(self, ny=100, nx=100, **kwargs):
        """Mock scan geometry configuration."""
        self.scan_state = {
            'ny': ny, 
            'nx': nx, 
            'dwell_time': 200e-6,
            'flyback_nx': kwargs.get('flyback_nx', 3),
            'flyback_dur': 1e-05
        }
        return self.scan_state

    def generate_pulses(self, **kwargs):
        """Mock hardware trigger pulse generation."""
        return np.zeros((10, 2))

    def acquire_SE2(self, defocus=0, ny=200, nx=200, **kwargs):
        """
        Generates simulated InLens and SE2 images.
        Returns: (inlens_data, se2_data)
        """
        # Simulated noise background (InLens)
        img_inlens = np.random.normal(128, 20, (ny, nx)).astype(np.float32)
        
        # Simulated image for SE2 with crosshair
        img_se2 = np.random.normal(100, 30, (ny, nx)).astype(np.float32)
        img_se2[ny//2-2:ny//2+2, :] -= 40
        img_se2[:, nx//2-2:nx//2+2] -= 40
        
        print(f"SIMULATOR: Acquired virtual SE2 image ({nx}x{ny}) at {defocus}m defocus.")
        time.sleep(0.2) # Simulate minimal acquisition time
        
        return img_inlens, img_se2

    def acquire_bf_preview(self, ny=150, nx=150, mask=None, step_x=1, step_y=1, dwell_time=200e-6,keep_alive=False,**kwargs):
        """
        Mock BF preview acquisition using the real Stream Processor logic.
        """
        print(f"SIMULATOR: Initializing Stream Processor for BF Preview ({ny}x{nx})...")
        
        # 1. Reuse existing processor if dimensions match for 'Rolling Window'
        dwell_time = dwell_time 
        flyback_dur = self.scan_state.get('flyback_dur', 1e-05)
        flyback_nx = self.scan_state.get('flyback_nx', 3)

        params_match = (
            self.bf_preview_processor is not None and
            self.bf_preview_processor.nx == nx and
            self.bf_preview_processor.ny == ny
        )
        
        if params_match:
            self.bf_preview_processor.reset()
        else:
            self.bf_preview_processor = BFPreviewStreamProcessor(
                ny=ny, nx=nx, 
                flyback_nx=flyback_nx, 
                dwell_time=dwell_time, 
                flyback_dur=flyback_dur, 
                mask=mask
            )
        
        self.is_acquiring = True
        
        # 2. Update Metadata (Increment mock time per run)
        self.last_shutter_start += 1_000_000_000
        shutter_start = self.last_shutter_start
        self.bf_preview_processor.set_shutter_start(shutter_start)
        metadata = {'shutterStart': shutter_start}
        
        # 3. Generate Simulated Detector Hits (Data-Driven Mode Format)
        dtype_hits = np.dtype([('address', '<u4'), ('tot', '<u4'), ('toa', '<u8')])
        
        # Simulate chunks
        num_chunks = 20
        hits_per_chunk = 5000
        
        scan_duration_ticks = ny * (dwell_time * nx + flyback_dur) / 1.5625e-9
        ticks_per_chunk = scan_duration_ticks / num_chunks
        
        print(f"SIMULATOR: Streaming {num_chunks} chunks of hits...")
        for c in range(num_chunks):
            chunk = np.zeros(hits_per_chunk, dtype=dtype_hits)
            # Random addresses across 256x256 detector
            chunk['address'] = np.random.randint(0, 256*256, hits_per_chunk)
            # Simulated ToA spread across the "scan"
            chunk['toa'] = (shutter_start + c * ticks_per_chunk + np.linspace(0, ticks_per_chunk, hits_per_chunk)).astype(np.uint64)
            chunk['tot'] = 50
            
            self.bf_preview_processor.add_chunk(chunk, metadata)
            print(f"DEBUG: Chunk processed. Total Hits: {self.bf_preview_processor.processed_hits}")
            time.sleep(0.1) # Simulate processing/arrival delay
            
        # 4. Retrieve result
        # Return both raw and preview to match the requested behavior
        result = self.bf_preview_processor.get_frame_data()
        self.is_acquiring = False
        
        # In simulator, we 'open' a mock handle if keep_alive is true
        if kwargs.get('keep_alive', False):
            self.device = "SIMULATOR_HANDLE"
        
        return result

    def acquire_4d_stem(self, defocus=0, ny=100, nx=100, step_y=1, step_x=1, **kwargs):
        """
        Mock full 4D-STEM acquisition for simulator.
        Returns a dummy 4D array.
        """
        print(f"SIMULATOR: Performing virtual 4D-STEM acquisition ({nx}x{ny}) at {defocus}m defocus.")
        time.sleep(0.5) # Simulate acquisition time
        
        # Consistent with process_4dstem mock
        # Note: Actual 4D STEM data usually includes flyback, 
        # but here we return the exact scan size requested.
        return np.random.uniform(0, 10, (ny, nx, 256, 256)).astype(np.float32)

    def stop_epix_streaming(self):
        """Mock hardware teardown for simulator."""
        print("SIMULATOR: Finalizing virtual detector hardware handles.")
        self.device = None
        # Note: we keep bf_preview_processor for the rolling window, 
        # just like the real controller.
        print('SIMULATOR: Detector Streaming Stopped.')

    def process_4dstem(self, data_path='sample.advs'):
        """Reuses the reconstruction logic from the real controller if needed."""
        print(f"SIMULATOR: Mock processing of {data_path} complete.")
        # In simulator mode, this could return a dummy 4D stack
        return np.zeros((10, 10, 256, 256), dtype=np.float32)
