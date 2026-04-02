import threading
import sys

import numpy as np
import time
import pickle
import os
import matplotlib.pyplot as plt
import logging
from .bf_preview_stream_processor import BFPreviewStreamProcessor
# Hardware dependencies (handled with try-except for portability)
try:
    import nidaqmx
    from nidaqmx.constants import AcquisitionType, Level, Edge
    from nidaqmx.types import CtrTime
    from nidaqmx.stream_readers import AnalogMultiChannelReader
except ImportError:
    pass

try:
    import win32com.client
except ImportError:
    pass
# Advaspec SDK (handled with try-except for portability)
try:
    from advssdk import advs
except ImportError:
    # Simulator fallback for advs
    class MockDevice:
        def __init__(self): pass
        def set_param(self, *args, **kwargs): pass
        def start_acquisition(self): pass
        def stop_acquisition(self): pass
        def get_data(self): return np.zeros((64, 64))
    
    class MockAdvs:
        def Device(self): return MockDevice()
    
    advs = MockAdvs()
    print("WARNING: advssdk not found. Using MockAdvs simulator fallback.")
class SEMController:
    """
    Unified controller for Zeiss SEM imaging and 4D-STEM acquisition.
    Integrates scan generation, hardware triggers, and data processing.
    """
    @property
    def bf_preview_processor(self):
        if self.is_simulator and self._sim_ctrl:
            return self._sim_ctrl.bf_preview_processor
        return self._bf_preview_processor

    @bf_preview_processor.setter
    def bf_preview_processor(self, value):
        if self.is_simulator and self._sim_ctrl:
            self._sim_ctrl.bf_preview_processor = value
        else:
            self._bf_preview_processor = value

    @property
    def is_acquiring(self):
        if self.is_simulator and self._sim_ctrl:
            return self._sim_ctrl.is_acquiring
        return self._is_acquiring
        
    @is_acquiring.setter
    def is_acquiring(self, value):
        if self.is_simulator and self._sim_ctrl:
            self._sim_ctrl.is_acquiring = value
        else:
            self._is_acquiring = value

    def __init__(self, sem_api_id='CZ.EMApiCtrl.1'):
        self.sem_api = None
        self.sem_api_id = sem_api_id
        
        # Default Hardware Offsets and Scales for DAQ Card (Dev1)
        self.hardware_params = {
            'SEM_ext_Vy0_scale': 166.0 / 172.0,
            'SEM_ext_Vx0_scale': 495.0 / 506.0,
            'SEM_ext_Vy0_offset': 12, # 384.0 - 372.0
            'SEM_ext_Vx0_offset': 11, # 512.0 - 501.0
            'SEM_ext_maxVolt_x': 10,
            'SEM_ext_maxVolt_y': 7.5,
            'SEM_defaultNumPixel_x': 1024,
            'SEM_defaultNumPixel_y': 768
        }
        self.instrument_id = "usim_stem_controller"
        self.drift_tracker = None
        self.scan_state = {}
        self.simulated_pixel_size = 1e-9 # 1nm
        
        # Bright Field (BF) Preview Stream Processor
        self._bf_preview_processor = None
        self.save_raw_data = True
        self._is_acquiring = False
        
        # 4D-STEM Hardware Handles (Persistent across scans if needed)
        self.device = None
        self.boardIds = []
        self.acq_ch = None
        
        # Simulator Fallback State
        self._sim_ctrl = None
        self.is_simulator = False

    def _get_active_impl(self):
        """Internal helper to get the active implementation (Real or Sim)."""
        return self._sim_ctrl if self.is_simulator else self

    def _get_sem_param(self, name, default):
        if self.sem_api:
            try:
                return self.sem_api.Get(name)[1]
            except Exception as e:
                print(f"DEBUG: SEM Get error ({name}): {e}")
        return default

    def _set_sem_param(self, name, value):
        if self.sem_api:
            try:
                self.sem_api.Set(name, value)
            except Exception as e:
                print(f"DEBUG: SEM Set error ({name}): {e}")

    def connect_sem(self):
        """Initializes connection to Zeiss SEM API. Falls back to Simulator if connection fails."""
        try:
            # Attempt real hardware connection
            if 'win32com' not in sys.modules and 'win32com' not in globals():
                raise ImportError("win32com not found. Real hardware only supported on Windows.")
            
            self.sem_api = win32com.client.Dispatch(self.sem_api_id)
            self.sem_api.InitialiseRemoting()
            self.is_simulator = False
            return "Successfully connected to Zeiss SEM API."
        except Exception as e:
            # Fallback to simulator
            print(f"DEBUG: Real Hardware Connection Failed: {e}")
            from .scan_engine_simulator import SEMController as Simulator
            self._sim_ctrl = Simulator()
            self.is_simulator = True
            return "Hardware not detected. Successfully switched to Simulator mode."

    def get_sem_state(self):
        """Fetches current semantic state from the hardware or simulator."""
        if self.is_simulator:
            return self._sim_ctrl.get_sem_state()
        
        # Real Hardware Logic
        state = {
            "accelerate_voltage_kev": None,
            "probe_current":None,
            "camera_dwell_time": self.scan_state.get('dwell_time', None),
            "convergence_angle": None,
        }
        
        if self.sem_api:
            try:
                # EHT Voltage
                ht = self._get_sem_param("AP_ACTUALKV", 20000.0) # Default to 20kV if not found
                state["accelerate_voltage_kev"] = ht / 1000.0
                
                # Probe Current (often in Amps, UI expects pA)
                try:
                    iprb = 71
                    state["probe_current"] = iprb 
                except Exception: pass

                # Convergence angle (if available in the API)
                try:
                    # In some systems it's AP_CONVERGENCE_ANGLE or similar
                    ca = 6.5      #later we build table and let user change
                    state["convergence_angle"] = ca 
                except Exception: pass

            except Exception as e:
                print(f"Error fetching SEM state details: {e}")
                
        return state

    def get_scanning_params(self, step_x=1, step_y=1):
        """
        Fetches current scanning parameters including real-time scaled pixel size.
        Args:
            step_x (int): Horizontal scan step.
            step_y (int): Vertical scan step.
        Returns:
            dict: {pixel_size_x, pixel_size_y, width, height, magnification, wd}
        """
        if self.is_simulator:
            return self._sim_ctrl.get_scanning_params(step_x=step_x, step_y=step_y)
        
        if not self.sem_api:
            # Simulator mode within main controller
            params = {
                'pixel_size': self.simulated_pixel_size,
                'pixel_size_x': self.simulated_pixel_size * step_x,
                'pixel_size_y': self.simulated_pixel_size * step_y,
                'width': 1024,
                'height': 768,
                'mag': 1.0 / (self.simulated_pixel_size * 1000), # dummy mag
                'wd': 0.01
            }
            return params
        
        try:
            base_pixel_size = self._get_sem_param("AP_PIXEL_SIZE", 1e-9)
            print(1)
            print(base_pixel_size)
            params = {
                'pixel_size': base_pixel_size,
                'pixel_size_x': base_pixel_size * step_x,
                'pixel_size_y': base_pixel_size * step_y,
                'width': int(self._get_sem_param("AP_WIDTH", 1024)),
                'height': int(self._get_sem_param("AP_HEIGHT", 768)),
                'mag': self._get_sem_param("AP_MAG", 1000.0),
                'wd': self._get_sem_param("AP_WD", 0.01)
            }
            return params
        except Exception as e:
            print(f"Error fetching SEM params: {e}")
            return None

    def setup_scan(self, ny=100, nx=100,  flyback_nx=3, flyback_strength=50, start_x=None, start_y=None, step_x=1, step_y=1, use_epix=False):
        """
        Configures scan geometry and generates voltage lists for the DAQ card.
        """
        if self.is_simulator and self._sim_ctrl:
            return self._sim_ctrl.setup_scan(ny=ny, nx=nx, flyback_nx=flyback_nx, **{"start_x": start_x, "start_y": start_y})
        
        hp = self.hardware_params
        if start_x is None:
            start_x = 0
        if start_y is None:
            start_y = 0
            
        scan_Nx_start_pos = start_x
        scan_Ny_start_pos = start_y
        
        total_scan_nx = nx + flyback_nx
        total_scan_n = total_scan_nx * ny

        # Flyback generation
        flyback_x_arr = np.linspace(-1, 0, flyback_nx + 1)[0:-1] * flyback_strength
        flyback_x_mat = np.tile(flyback_x_arr, (ny, 1))

        # Main scan grid
        scan_mx_arr = np.arange(0, nx) * step_x
        scan_my_arr = np.arange(0, ny) * step_y
        scan_mx_mat, scan_my_mat = np.meshgrid(scan_mx_arr, scan_my_arr)

        # Combine
        x_pos = np.append(flyback_x_mat, scan_mx_mat, axis=1)
        yy_first_col = scan_my_mat[:, [0]]
        yy_flyback = np.tile(yy_first_col, (1, flyback_nx))
        y_pos = np.hstack((yy_flyback, scan_my_mat))

        # Pixel to Voltage Mapping
        x_vpp = (2 * hp['SEM_ext_maxVolt_x']) / hp['SEM_defaultNumPixel_x']
        y_vpp = (2 * hp['SEM_ext_maxVolt_y']) / hp['SEM_defaultNumPixel_y']

        yy_v = 0.8 * hp['SEM_ext_Vy0_scale'] * ((y_pos + scan_Ny_start_pos + hp['SEM_ext_Vy0_offset']) * y_vpp - hp['SEM_ext_maxVolt_y'])
        xx_v = 0.8 * hp['SEM_ext_Vx0_scale'] * ((x_pos + scan_Nx_start_pos + hp['SEM_ext_Vx0_offset']) * x_vpp - hp['SEM_ext_maxVolt_x'])
        # Use centralized pixel size logic
        scan_params = self.get_scanning_params(step_x=step_x, step_y=step_y)
        px_x = scan_params['pixel_size_x'] if scan_params else 1e-9 * step_x
        px_y = scan_params['pixel_size_y'] if scan_params else 1e-9 * step_y

        if not use_epix:
            self.scan_state.update({
                'ny': ny, 'nx': nx, 'total_n': total_scan_n,
                'flyback_nx': flyback_nx,
                'pts_per_line': total_scan_nx,
                'scan_pos_volt': np.vstack((yy_v.flatten(), xx_v.flatten())),
                'scan_sem_pixel_size_x': px_x,
                'scan_sem_pixel_size_y': px_y,
                'scan_sem_Nx_start_pos': scan_Nx_start_pos,
                'scan_Ny_start_pos': scan_Ny_start_pos,
                'sem_nx': nx,
                'sem_ny': ny,
                'step_sem_x': step_x,
                'step_sem_y': step_y
            })
        else:
            self.scan_state.update({ 'ny': ny, 'nx': nx, 'total_n': total_scan_n,
                'flyback_nx': flyback_nx,
                'pts_per_line': total_scan_nx,
                'scan_pos_volt': np.vstack((yy_v.flatten(), xx_v.flatten())),
                'scan_4d_pixel_size_x': px_x,
                'scan_4d_pixel_size_y': px_y,
                'scan_4d_Nx_start_pos': scan_Nx_start_pos,
                'scan_4d_Ny_start_pos': scan_Ny_start_pos,
                '4d_nx': nx,
                '4d_ny': ny,
                'step_4d_x': step_x,
                'step_4d_y': step_y
            })
        return self.scan_state

    def generate_pulses(self, dwell_time=20*10**-6, flyback_dur=1e-05, pulse_width=1e-07):
        """Generates pulse timings for DAQ Counters."""
        if not self.scan_state:
            raise ValueError("Call setup_scan first.")
        print('DEBUG:pulse generate with dwell_time:', dwell_time)
        
        nx, ny = self.scan_state['nx'], self.scan_state['ny']
        flyback_nx = self.scan_state['flyback_nx']
        
        dwell_pulse = [pulse_width, dwell_time - pulse_width]
        if flyback_nx == 0:
            pulses = np.asarray(([dwell_pulse] * nx) * ny)
        else:
            flyback_pulse = [pulse_width, (flyback_dur / flyback_nx) - pulse_width]
            pulses = np.asarray(([flyback_pulse] * flyback_nx + [dwell_pulse] * nx) * ny)
            
        self.scan_state.update({
            'list_pulses': pulses,
            'dwell_time': dwell_time,
            'flyback_dur': flyback_dur,
            'pulse_width': pulse_width,
            'acq_dur': dwell_time * ny * nx + flyback_dur * ny
        })
        return pulses
    
    def acquire_SE2(self, ny=200, nx=200, step_y=1, step_x=1, center_x=None, center_y=None, dwell_time=20e-6, **kwargs):
        """Acquires SEM images via primary detector (SE2)."""
        if self.is_simulator:
            return self._sim_ctrl.acquire_SE2(ny=ny, nx=nx, **kwargs)
        
        AI_data = self.acquire_data(defocus=0, ny=ny, nx=nx, step_y=1, step_x=1, center_x=center_x, center_y=center_y, dwell_time=dwell_time, **kwargs)
        img_inlens = AI_data[0].reshape(self.scan_state['ny'], self.scan_state['pts_per_line'])
        img_se2 = AI_data[1].reshape(self.scan_state['ny'], self.scan_state['pts_per_line'])
        return img_inlens,img_se2
    
    def acquire_bf_preview(self, ny=500, nx=500, mask=None, step_x=1, step_y=1, dwell_time=20e-6,keep_alive=False,**kwargs):
        """
        Performs 4D-STEM acquisition and returns a 2D preview (BF or Masked).
        mask: optional detector mask for contrast.
        """
        self.save_raw_data=False
        if self.is_simulator:
            return self._sim_ctrl.acquire_bf_preview(ny=ny, nx=nx, mask=mask, step_x=step_x, step_y=step_y, dwell_time=dwell_time,keep_alive=keep_alive)
        
        # 1. Store the mask for the stream processor
        self.scan_state['detector_mask'] = mask
        self.is_acquiring = True
        
        if self.bf_preview_processor:
            self.bf_preview_processor.reset()
        
        # 2. Start Acquisition (this initializes the stream processor)
        # Note: defocus=0 for preview
        AI_data = self.acquire_data(
            defocus=0, ny=ny, nx=nx, 
            step_y=step_y, 
            step_x=step_x, 
            use_epix=True, 
            shutterStart=0, 
            thresholdVal=kwargs.get('thresholdVal', 3.5),
            dwell_time=dwell_time,
            keep_alive=keep_alive
        )
        
        # 3. Clean up hardware sessions (Only if not in persistent streaming mode)
        if not keep_alive:
            self.stop_epix_streaming()
        else:
            self.device.acq.abort(self.acq_ch)
            self.device.acq.end(self.acq_ch)
            print('Acq. finished (Handle kept open for Persistent Streaming)')
            
        print('Acq. finished')
        self.is_acquiring = False
        
        # 4. Return the processed result from the stream processor
        if self.bf_preview_processor:
            return self.bf_preview_processor.get_frame_data()
        print(f"Acquisition duration supposed: {self.scan_state['acq_dur']}")
        return {"raw_data": None, "bf_image": np.zeros((ny, nx), dtype=np.float32)}


    def acquire_4d_stem(self, defocus=0, ny=100, nx=100, step_y=1, step_x=1, center_x=None, center_y=None, dwell_time = 20e-6, **kwargs):
        """
        Full 4D-STEM acquisition.
        1. Configures scan and detector.
        2. Acquires raw hit stream (saved to sample.advs).
        3. Reconstructs 4D datacube from hits.
        """
        self.save_raw_data = True
        if self.is_simulator:
            return self._sim_ctrl.acquire_4d_stem(defocus=defocus, ny=ny, nx=nx, step_y=step_y, step_x=step_x, **kwargs)

        # 1. Perform acquisition (uses epix detector, results saved to file)
        self.acquire_data(
            defocus=defocus, ny=ny, nx=nx, 
            step_y=step_y, step_x=step_x, 
            center_x=center_x, center_y=center_y, 
            use_epix=True, dwell_time=dwell_time,
         thresholdVal=kwargs.get('thresholdVal', 10)
        )
        
        # 2. Cleanup hardware for this session
        self.stop_epix_streaming()
        
        # 3. Process the file into a 4D array
        return self.process_4dstem('sample.advs')


    def stop_epix_streaming(self):
        """Properly stops and finalizes the detector hardware handles."""
        self.sem_api.Set("DP_BEAM_BLANKED", "Yes")
        self.sem_api.Set("DP_EXT_SCAN_CONTROL", "Off")
        self.sem_api.Execute("CMD_FREEZE_ALL")
        if hasattr(self, 'device') and self.device is not None:
            print("Finalizing Detector Hardware Handles...")

#            if self.acq_ch is not None:
#                self.device.acq.abort(self.acq_ch)
#                self.device.acq.end(self.acq_ch)
            for boardId in reversed(self.boardIds):
                self.device.board.powerOff(boardId)
            self.device.close()
            self.device.finalize()
#            except Exception as e:
#                print(f"Error during hardware finalization: {e}")
#            finally:
            self.device = None
            self.boardIds = []
            self.acq_ch = None
        print('Detector Streaming Stopped.')

    def acquire_data(self, defocus=0, ny=500, nx=500, step_y=1, step_x=1, start_x=None, start_y=None, dwell_time=20e-6,use_epix=False, shutterStart=0,thresholdVal=3.5, **kwargs):
        """Performs standard SEM imaging (InLens/SE2)."""
        if self.device is None:
            self.sem_api.Set("DP_BEAM_BLANKED", "Yes")
            self.sem_api.Set("DP_EXT_SCAN_CONTROL", "On")
            self.sem_api.Set("DP_EXT_SCAN_SELECT", "Ext 1")
            self.sem_api.Execute("CMD_UNFREEZE_ALL")

            self.setup_scan(ny=ny, nx=nx, step_y=step_y, step_x=step_x, start_x=start_x, start_y=start_y)
            self.generate_pulses(dwell_time=dwell_time)
            ss = self.scan_state
            
            if use_epix:
                self.set_up_epix(shutterStart, thresholdVal)
            hp = self.hardware_params
        # Defocus control

            wd = self._get_sem_param("AP_WD", 0.01)
            self._set_sem_param("AP_WD", wd + defocus)
            print(f"SEM WD configured with {defocus}m defocus.")
#        AI_min = -2.5 # -2.5
 #       AI_max = 2.5 # 2.5
 #       AI_rate = 1/dwell_time
  #      AI_data = np.zeros((2, ss['total_n']), dtype=float)  # Assuming 2 channels
        
        # Simulator fallback for nidaqmx
        else:
            ss = self.scan_state
            hp = self.hardware_params
        try:
            import nidaqmx
        except ImportError:
            nidaqmx = None
            
        if nidaqmx is None:
            print("DEBUG: nidaqmx not found. Using simulator data.")
            # channel 0: inlens (noise + some features)
            data0 = np.random.normal(128, 20, ss['total_n']).astype(float)
            # channel 1: se2 (noise + some gradient)
            data1 = np.random.normal(100, 30, ss['total_n']).astype(float)
            
            if use_epix and hasattr(self, 'dataFunc'):
                # Mock Hits: address, tot, toa (Matching Real Detector DType)
                dtype_hits = np.dtype([('address', '<u4'), ('tot', '<u4'), ('toa', '<u8')])
                mock_hits = np.zeros(1000, dtype=dtype_hits)
                # Spread hits across detector (256x256) and time
                mock_hits['address'] = np.random.randint(0, 256*256, 1000)
                # Generate ToA values relative to shutterStart
                mock_hits['toa'] = (shutterStart + np.linspace(0, 1e7, 1000)).astype(np.uint64)
                mock_hits['tot'] = np.random.randint(10, 100, 1000)
                
                self.dataFunc(mock_hits, {'shutterStart': shutterStart})
                
            return [data0, data1]

        with nidaqmx.Task() as co_task, nidaqmx.Task() as ao_task:
            co_time_data = [CtrTime(pulse[0], pulse[1]) for pulse in ss['list_pulses']]

            # initialize CO
            co_channel = co_task.co_channels.add_co_pulse_chan_time(
                "Dev1/ctr0", name_to_assign_to_channel = "CO_Channel", idle_state=Level.HIGH, initial_delay=0.05 #, low_time=0.01,high_time=0.01
            )
            co_task.timing.cfg_implicit_timing(sample_mode=AcquisitionType.FINITE, samps_per_chan=len(co_time_data)) # samps_per_chan=len(ctr_time_data) number of pulses for co_task.wait_until_done to work
            co_task.timing.ref_clk_src = "/Dev1/PFI0" #"/Dev1/PFI14" # set external clock source
            co_task.timing.ref_clk_rate = 20000000 # 20MHz from timing box
            co_channel.co_pulse_term = "/Dev1/PFI12"
            co_task.out_stream.output_buf_size = kwargs.get('co_output_buf_size', 1000000)  
            co_task.write(co_time_data)
            
            # initialize AO
            ao_channel = ao_task.ao_channels.add_ao_voltage_chan(
                "Dev1/ao0:1", name_to_assign_to_channel = "AO_Channel", min_val=-hp['SEM_ext_maxVolt_x'], max_val=hp['SEM_ext_maxVolt_x']
            )
            ao_task.timing.cfg_samp_clk_timing(
                rate=1/dwell_time,  # max output rate
                source="/Dev1/PFI12", 
                active_edge=Edge.FALLING,
                sample_mode=AcquisitionType.FINITE,
                samps_per_chan=ss['total_n']
            )
            ao_task.timing.ref_clk_src = "/Dev1/PFI0" #"/Dev1/PFI14" # set external clock source
            ao_task.timing.ref_clk_rate = 20000000 # 20MHz from timing box
            # Write voltages (shape: (num_channels, num_samples))
            ao_samples_written = ao_task.write(ss['scan_pos_volt']) #, auto_start=True
            


            

#            # initialize AI
#            ai_channel = ai_task.ai_channels.add_ai_voltage_chan(
#                "Dev1/ai0:1", name_to_assign_to_channel = "AI_Channel", min_val=AI_min, max_val=AI_max)
#            #ai_task.timing.cfg_samp_clk_timing(
#            #    rate=AI_rate,
#            #    sample_mode=AcquisitionType.FINITE,
#            #    samps_per_chan=total_scan_N)
#            ai_task.timing.ref_clk_src = "/Dev1/PFI0" #"/Dev1/PFI14" # set external clock source
#            ai_task.timing.ref_clk_rate = 20000000 # 20MHz from timing box
#            # External digital trigger (the pulse train)
#            ai_task.timing.cfg_samp_clk_timing(
#                rate=1/np.min([ss['flyback_dur']/ss['flyback_nx'], dwell_time]),  # max output rate
#                source="/Dev1/PFI12", 
#                active_edge=Edge.FALLING,
#                sample_mode=AcquisitionType.FINITE,
#                samps_per_chan=ss['total_n']
#            )
#            reader = AnalogMultiChannelReader(ai_task.in_stream)
#            
#            def acquire_ai():
#                ai_task.start()  # Waits for trigger
#                reader.read_many_sample(
#                    data=AI_data,
#                    number_of_samples_per_channel=ss['total_n'],
#                    timeout=ss['acq_dur'] + 3
#                )
#            
#            # Start AI acquisition in a thread (so we can start pulse afterwards)
#            thread = threading.Thread(target=acquire_ai)
#            thread.start()
#          time.sleep(0.1)  # Short delay ensures AI is armed and ready to trigger

            self.sem_api.Set("DP_BEAM_BLANKED", "No") # make sure SEM beam is unblanked
            if use_epix:

                self.device.acq.setDataCallback(self.acq_ch, self.dataFunc)
                self.device.acq.begin(self.acq_ch)
                ###thread_ePix = threading.Thread(target=ePix_thread)
                ###thread_ePix.start()
#                time.sleep(0.5) # wait for ePix to be ready, needed?
#               time.sleep(0.5) # wait for ePix to be ready, needed?

    

            ao_task.start()
            co_task.start()

            # Wait for acquisition to complete
            ###thread_ePix.join()  # Wait for ePix thread to finish
            ###print("ePix acquisition complete.")
#           thread.join()
#           print("AI acquisition complete.")
#           print("AI data shape:", AI_data.shape)
            
            co_task.wait_until_done(timeout=ss['acq_dur'] + 3)
#            ai_task.wait_until_done(timeout=ss['acq_dur'] + 3)
            co_task.stop()
            ao_task.stop()
#            ai_task.stop()
            if kwargs.get("keep_alive", False):
                pass
            else:
                self.sem_api.Set("DP_BEAM_BLANKED", "Yes") # make sure SEM beam is unblanked
#            time.sleep(0.5) 


        return 

    def set_up_epix(self, shutterStart, thresholdVal):
        """Initializes AdvaSpace SDK (Timepix3) with reuse support."""
        from advssdk import advs
        
        # 1. Reuse existing device if already initialized
        if self.device is not None:
            print("SIMULATOR/HARDWARE: Reusing existing detector handles for persistent streaming.")
        else:
            # Full heavy initialization
#            advs.initialize()
            self.device = advs.Device()
#            self.device.initialize("usb:0")
            self.device.open('usb:ix:0')
            self.boardIds = self.device.board.getBoardIds()
            for boardId in self.boardIds:
                self.device.board.powerOn(boardId)
        
            self.device.chip.refresh()
            # The folling error comes always: "Request to invoke command "TUSB322" failed: Firmware error 74: Failure due to a non-specific system error."
            # Set threshold
            self.device.bias.setBias('0', 50)
            thresholds = self.device.chip.getThresholdIds()

            with open(r"C:\Main\Software\Python\_Projects\2024_Timepix\E10-W0128.xml", "rb") as f:
                xml_string2 = f.read().decode("utf-8")

            self.device.config.load( "xml", xml_string2)
            self.device.chip.setThreshold(thresholds[0], thresholdVal)
            self.device.chip.getThreshold('0')
            self.device.chip.selectMode('0:tpx3-dd-toa-tot')
                #device.trigger.selectMode('software-start-shutter-duration')
            self.device.trigger.selectMode('hardware-start-shutter-duration')
            self.device.trigger.setShutterDuration(self.scan_state['acq_dur'])
        #device.trigger.setShutterDuration(6)
        #device.trigger.selectMode('hardware-start-hardware-stop:level')

            open('sample.advs', 'w').close()
            f = open('sample.advs', 'ab')
            # metadata - contains acquisition metadata including shutter start (with with 1.5625ns resolution)
            def acquisition_callback(acq_data, metadata):
                pass
            # Create a global variable to store metadata
            self.acquisition_metadata = {}
            def dataFunc(acq_data, metadata):
                    ## Print address, toa (in seconds), tot of first hit in the block
                    #print("shutter start: " + str(metadata['shutterStart']*1.5625/10**9))
                    #print(acq_data[0]['address'], acq_data[0]['toa']*1.5625/10**9, acq_data[0]['tot'])
                    #print(acq_data[-1]['address'], acq_data[-1]['toa']*1.5625/10**9, acq_data[-1]['tot'])
                    self.acquisition_metadata = metadata
                    # Feed hits to Stream Processor for immediate 2D view
                    if self.bf_preview_processor:
                        self.bf_preview_processor.add_chunk(acq_data, metadata)
                    
                    # Optionally save to disk (based on user setting)
                    if self.save_raw_data:
                        acq_data.tofile(f)
            self.dataFunc = dataFunc
            self.acq_ch = self.device.acq.getChannelIds()[0]
            self.scan_state['shutterStart'] = shutterStart
        
        # 1. Reuse existing processor if dimensions match to enable 'Rolling Window'
        params_match = (
            self.bf_preview_processor is not None and
            self.bf_preview_processor.nx == self.scan_state['nx'] and
            self.bf_preview_processor.ny == self.scan_state['ny'] and
            self.bf_preview_processor.dwell_time == self.scan_state['dwell_time'] 
        )
        
        if params_match:
            # Persistent mode: only clear hits/counts, keep image buffer
            self.bf_preview_processor.reset()
        else:
            # Change in geometry or first run: create new processor
            self.bf_preview_processor = BFPreviewStreamProcessor(
                ny=self.scan_state['ny'],
                nx=self.scan_state['nx'],
                flyback_nx=self.scan_state['flyback_nx'],
                dwell_time=self.scan_state['dwell_time'],
                flyback_dur=self.scan_state['flyback_dur'],
                mask=self.scan_state.get('detector_mask')
            )
        
        # 2. Update the sync point for the current frame
#        self.bf_preview_processor.set_shutter_start(shutterStart)
    

    def process_4dstem(self,data_path='sample.advs'):
        """Reconstructs scan image from 4D-STEM raw hits."""
        file_stats = os.stat(data_path)
        print(f'File Size in Bytes is {file_stats.st_size}')
        n_hits = int((file_stats.st_size)*8/128) # 1 bit = 8 byte
        with open(data_path, 'rb') as f_raw:
            data_raw = f_raw.read(16 * n_hits)
        
        arr = np.frombuffer(data_raw, dtype=[('address', '<u4'), ('tot', '<u4'), ('toa', '<u8')])
        ToA, address = arr['toa'], arr['address']
        
        indices = np.argsort(ToA)
        toa_s, addr_s = ToA[indices], address[indices]
        N_lines = (self.scan_state['nx']) # 1024
        N_rows = (self.scan_state['ny']) # 768
        N_pixel = N_lines * N_rows # + params['flyback_Nx'] * (N_rows)
        scan_Nx = (self.scan_state['nx'])
        scan_Ny = (self.scan_state['ny'])
        scan_N = scan_Ny * scan_Nx
        scan_Nx_all = scan_Nx + self.scan_state['flyback_nx']
        scan_Ny_all = scan_Ny
        scan_N_all = scan_Ny * scan_Nx_all
        dt = 1.5625e-09
        t_pixel, t_flyback = self.scan_state['dwell_time'], self.scan_state['flyback_dur']
        t_line = t_flyback + t_pixel * self.scan_state['nx']
        t_dstart = self.scan_state['shutterStart'] * dt
        t_total = t_line * scan_Ny_all
        duration_hits_all = (toa_s[-1] - toa_s[0]) * dt # time between first and last hit
        duration_shutter_last_hit = (toa_s[-1]) * dt - t_dstart # time between shutter and last hit
        scan_Nx_incl_flyb = scan_Nx + 1
        if self.scan_state['flyback_nx'] > 0:
            scan_Nx_incl_flyb = scan_Nx + 1
            N_pixel_incl_flyb = scan_Ny * scan_Nx_incl_flyb
            # create numpy array with scan size with each element containing its start and end time
            # in time format (multiple of ns)
            scan_pixel_dt = np.zeros((scan_Ny,scan_Nx_incl_flyb,2))
            # acount for ToA time steps 
            dt_dstart = t_dstart/dt
            dt_pixel = t_pixel/dt
            dt_flyback = t_flyback/dt
            dt_line = t_line/dt
            dt_total = t_total/dt

            i_row = 0; i_line = 0
            for i_row in range(scan_Ny):
                for i_line in range(scan_Nx_incl_flyb):
                    # dt_pstart = dt_dstart + params['flyback_Nx_duration']*(i_row+1) + i_row*dt_line + i_line*dt_pixel 
                    if i_line == 0:
                        dt_pstart = dt_dstart + i_row*dt_line
                        # print('i_line == 0: dt_pstart = ' + str(dt_pstart))
                    else:
                        dt_pstart = dt_dstart + 1*dt_flyback + i_row*dt_line + (i_line - 1)*dt_pixel
                        # print('else dt_pstart = ' + str(dt_pstart)) 
                    # dt_pend = dt_pstart + dt_pixel
                    scan_pixel_dt[i_row,i_line,0] = dt_pstart # start time of each scan pixel
                    #scan_pixel_dt[i_row,i_line,1] = dt_pend

            dt_pixel_matrix = np.ones((scan_pixel_dt.shape[0],scan_pixel_dt.shape[1]))*dt_pixel
            dt_pixel_matrix[:,0] = dt_flyback
            scan_pixel_dt[:,:,1] = scan_pixel_dt[:,:,0] + dt_pixel_matrix # end time of each scan pixel including one flyback pixel at the start of the line
            scan_pixel_dt_flat = scan_pixel_dt.reshape(N_pixel_incl_flyb, 2)

        if self.scan_state['flyback_nx'] > 0:
            # pixel_indices = np.searchsorted(scan_pixel_dt_flat[:, 1], ToA_sorted, side='right') - 1
            pixel_indices = np.searchsorted(scan_pixel_dt_flat[:, 1], toa_s, side='right')
            valid = (pixel_indices >= 0) & (pixel_indices < N_pixel_incl_flyb)
            img_scan = np.zeros((scan_Ny, scan_Nx_incl_flyb), dtype=np.int32)
            np.add.at(img_scan.ravel(), pixel_indices[valid], 1)

        data4d_imgNy = 256
        data4d_imgNx = 256
        data4d_scanNy = scan_Ny
        data4d_scanNx = scan_Nx_incl_flyb

        # Initialize the 4D array
        data4d = np.zeros((data4d_scanNy, data4d_scanNx, data4d_imgNy, data4d_imgNx), dtype=np.float32)
        det_y, det_x = np.unravel_index(addr_s[valid], (data4d_imgNy, data4d_imgNx))
        scan_indices = pixel_indices[valid]
        scan_y, scan_x = np.unravel_index(scan_indices, (data4d_scanNy, data4d_scanNx))
        np.add.at(data4d, (scan_y, scan_x, det_y, det_x), 1)
        data4d = data4d[:,1:,:,:]
        return data4d
        
