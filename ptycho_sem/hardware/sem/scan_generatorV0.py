import numpy as np
#disable for use with laptop:
#import nidaqmx
#from nidaqmx.constants import AcquisitionType, Level, Edge
#from nidaqmx.types import CtrTime

def create_xy_scan_pos_list(scan_Ny=10, scan_Nx=10, step_size_Ny=1, step_size_Nx=1, flyback_Nx=0, flyback_strength_Nx=5):
        """
        Create a list of scan points for a xy scan. This functions includes a flyback for the x-direction, it creates only the position in pixels. This function converts this list of pixel positions into a list of voltages.  

        Parameters:
        scan_Ny: integer
            Number of scan points in y-direction (vertical) relative to the native scan resolution
        scan_Nx: integer
            Number of scan points in x-direction (horizontal) relative to the native scan resolution
        step_size_Nx: float
            Scan step size in x-direction relative to the native scan resolution
        step_size_Ny: float
            Scan step size in y-direction relative to the native scan resolution
        flyback_Nx: integer 
            Number of flyback points along x-direction
        flyback_strength_Nx: float 
            Maximum flyback in x-direction in number of pixels of native scan resolution 
        """
        
        total_scan_Nx = scan_Nx + flyback_Nx  # Total number of scan points to generate in x-direction including the flyback in x-direction
        total_scan_Ny = scan_Ny  # Total number of scan points to generate in y-direction, no flyback is included in y-direction
        total_scan_N = total_scan_Nx * total_scan_Ny  # Total number of scan points 

        flyback_x_arr = np.linspace(-1, 0, flyback_Nx + 1)[0:-1] * flyback_strength_Nx # create a 1D array of flyback points in x-direction
        flyback_x_mat = np.tile(flyback_x_arr, (scan_Ny, 1)) # create a 2D array of flyback points

        # scan points without flyback points
        scan_Mx_arr = np.arange(0, scan_Nx) * step_size_Nx
        scan_My_arr = np.arange(0, scan_Ny) * step_size_Ny
        scan_Mx_mat, scan_My_mat = np.meshgrid(scan_Mx_arr, scan_My_arr)

        # scan points including flyback points
        x_scan_pos_list = np.append(flyback_x_mat, scan_Mx_mat, axis=1)
        yy_first_col = scan_My_mat[:, [0]]
        yy_flyback = np.tile(yy_first_col, (1, flyback_Nx))
        y_scan_pos_list = np.hstack((yy_flyback, scan_My_mat))

        return y_scan_pos_list, x_scan_pos_list, total_scan_N

def create_xy_scan_pos_list_volt(yy_all, xx_all, scan_Ny_start_pos, scan_Nx_start_pos,SEM_ext_Vy0_scale, SEM_ext_Vx0_scale, SEM_ext_Vy0_offset, SEM_ext_Vx0_offset, SEM_ext_maxVolt_x, SEM_ext_maxVolt_y, SEM_defaultNumPixel_x, SEM_defaultNumPixel_y):
    """
    Convert pixel positions to voltages for the XY scan positions.
    Parameters:
    yy_all: ndarray
        Array of Y positions in pixels.
    xx_all: ndarray
        Array of X positions in pixels.
    scan_Ny_start_pos: int
        Starting position for Y-axis in pixels.
    scan_Nx_start_pos: int  
        Starting position for X-axis in pixels.
    SEM_ext_Vy0_scale: float
        Scale factor for Y-axis voltage.
    SEM_ext_Vx0_scale: float
        Scale factor for X-axis voltage.
    SEM_ext_Vy0_offset: float
        Offset for Y-axis voltage.
    SEM_ext_Vx0_offset: float
        Offset for X-axis voltage.
    SEM_ext_maxVolt_x: float
        Maximum voltage for X-axis.
    SEM_ext_maxVolt_y: float
        Maximum voltage for Y-axis.
    SEM_defaultNumPixel_x: int
        Maximum number of pixels for X-axis. E.g. for Zeiss SEM this is typically 1024 pixels.
    SEM_defaultNumPixel_y: int
        Maximum number of pixels for Y-axis. E.g. for Zeiss SEM this is typically 768 pixels.
    Returns:
    xx_all_volt: ndarray
        Array of X positions in volts.
    yy_all_volt: ndarray
        Array of Y positions in volts.
    """
     
    XVoltPerPixel = (2 * SEM_ext_maxVolt_x) / (SEM_defaultNumPixel_x * 1)
    YVoltPerPixel = (2 * SEM_ext_maxVolt_y) / (SEM_defaultNumPixel_y * 1)

    # Convert pixel positions to voltages, 0.8 * SEM_ext_maxVolt_x = 8 Volt: needed for Zeiss SEMs as external scan interface voltage range is -8 to +8V
    yy_all_volt =  0.8 * SEM_ext_Vy0_scale * ((yy_all + scan_Ny_start_pos + SEM_ext_Vy0_offset) * YVoltPerPixel - SEM_ext_maxVolt_y)
    xx_all_volt =  0.8 * SEM_ext_Vx0_scale * ((xx_all + scan_Nx_start_pos + SEM_ext_Vx0_offset) * XVoltPerPixel - SEM_ext_maxVolt_x)

    scan_pos_volt = np.vstack((yy_all_volt.flatten(),xx_all_volt.flatten()))
    
    return scan_pos_volt


def generate_pulse_list(scan_Ny, scan_Nx, flyback_Nx, flyback_Nx_duration, dwell_time, pulse_width):
    """
    Generate a list of pulse durations for the scanning process, includes flyback and dwell time. For the 
    
    Parameters:
    scan_Nx: int
        Number of scan points in x-direction.
    scan_Ny: int
        Number of scan points in y-direction.
    flyback_Nx: int
        Number of flyback points in x-direction.
    flyback_Nx_duration: float
        Duration of the flyback in x-direction.
    dwell_time: float
        Dwell time for each scan point.
    pulse_width: float
        Width of the pulse for each scan point.
    Returns:
    pulse_list: ndarray
        Array of pulse durations for the scanning process.
    """
    
    dwell_pulse = [pulse_width, dwell_time - pulse_width]

    if flyback_Nx == 0:
         list_pulses = np.asarray(([dwell_pulse] * scan_Nx) * scan_Ny)
    if flyback_Nx != 0:
        flyback_pulse = [pulse_width, (flyback_Nx_duration / flyback_Nx) - pulse_width]
        list_pulses = np.asarray(([flyback_pulse] * flyback_Nx + [dwell_pulse] * scan_Nx) * scan_Ny)
    
    return list_pulses

def analog_input():
     
     return 