# ptycho-sem

`ptycho-sem` is a Python control and preview backend for SEM ptychography and
4D-STEM experiments. It brings together scan generation, NI-DAQ timing,
Timepix3 hit-stream acquisition, bright-field preview reconstruction, and
NionSwift detector adapters.

## What It Does

- Generates raster scan coordinates with flyback pixels and pixel-clock timing.
- Maps scan coordinates to NI-DAQ analog output voltages for SEM beam control.
- Acquires standard SEM analog channels such as InLens and SE2.
- Streams Timepix3 / Advaspec hit data for 4D-STEM acquisition.
- Reconstructs a live 2D bright-field preview from detector hit timestamps.
- Registers SEM and BF preview sources in NionSwift.
- Provides a simulator path for development without microscope hardware.

## Project Layout

```text
ptycho_sem/
  core/        scan models, controller, detector abstractions, stream processor
  drivers/     NI-DAQ, Timepix3, and Zeiss SmartSEM adapters
  nion/        NionSwift bridge and camera device adapters
  utils/       offline processing utilities
test/          tests and hardware verification notebooks
```

## Main Entry Points

- `ptycho_sem.SEMController`: unified controller for SEM and 4D-STEM workflows.
- `ptycho_sem.ScanConfig`: scan geometry and timing configuration.
- `ptycho_sem.BFPreviewStreamProcessor`: real-time BF preview reconstruction.
- `ptycho_sem.nion.register_nion_detectors`: NionSwift registration hook.

## Quick Smoke Test

The controller falls back to simulator mode when no detector is passed:

```python
from ptycho_sem import SEMController

ctrl = SEMController()
image = ctrl.acquire_ptycho_preview(ny=64, nx=64)
print(image.shape)
```

For hardware use, create the DAQ and detector explicitly:

```python
from ptycho_sem import SEMController, DAQDriver, AnalogDetector

daq = DAQDriver("Dev1")
ctrl = SEMController(daq, AnalogDetector(daq))
```

## Hardware Notes

The hardware adapters are optional at import time:

- NI-DAQ support requires `nidaqmx`.
- Timepix3 support requires the Advaspec SDK importable as `advssdk`.
- Zeiss SmartSEM control requires `pywin32`/COM and is intended for Windows.
- NionSwift integration requires the Nion packages available in that runtime.

Without those packages, simulator mode can still exercise the core scan and
preview pipeline.
