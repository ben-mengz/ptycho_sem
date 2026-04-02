import numpy as np
import time
from .sem_scan import ScanAcquisition, SEMConfig, ScanConfig, SEMResult

class SEMDevice:
    """
    Real SEM hardware interface.
    Wraps ScanAcquisition from sem_scan.py.
    """
    def __init__(self, sem_cfg=None, scan_cfg=None, verbose=True):
        self.sem_cfg = sem_cfg if sem_cfg else SEMConfig()
        self.scan_cfg = scan_cfg if scan_cfg else ScanConfig()
        self.verbose = verbose
        
        # Initialize the acquisition engine
        # Note: ScanAcquisition(sem_cfg, scan_cfg) will try to connect to SmartSEM API
        self.acq = ScanAcquisition(self.sem_cfg, self.scan_cfg, verbose=self.verbose)
        self.is_prepared = False

    def update_parameters(self, width: int, height: int):
        """Update hardware and scan parameters."""
        self.acq.update_parameters(width, height)
        # Update local config refs
        self.sem_cfg = self.acq.sem_cfg
        self.scan_cfg = self.acq.scan_cfg
        self.is_prepared = False # Force re-prepare if resolution changes
        self._log(f"Hardware resolution updated {width}x{height}")

    def _log(self, msg):
        if self.verbose:
            print(f"[SEMDevice] {msg}")

    def run(self, scan_cfg=None) -> SEMResult:
        """
        Run a scan using NI-DAQ.
        """
        if scan_cfg:
            self.scan_cfg = scan_cfg
        
        # Prepare hardware tasks if not already done
        if not self.is_prepared:
            self._log("Preparing NI-DAQ tasks...")
            self.acq.prepare()
            self.is_prepared = True
            
        self._log(f"Starting acquisition: {self.scan_cfg.scan_Ny}x{self.scan_cfg.scan_Nx}")
        
        # Standard run method in sem_scan returns the result
        # Note: acq.run() internally prepares if needed, but we do it manually to manage lifecycle
        result = self.acq.run()
        
        self._log("Acquisition complete.")
        return result

    def close(self):
        """
        Release hardware resources.
        """
        if hasattr(self, 'acq'):
            self.acq.close()
            self.is_prepared = False
            self._log("Hardware resources released.")
