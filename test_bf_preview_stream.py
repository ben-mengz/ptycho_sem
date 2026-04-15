from ptycho_sem import SEMController

def test_bf_preview_stream():
    ctrl = SEMController()
    ctrl.connect_sem()

    ny, nx = 150, 150
    scan_state = ctrl.setup_scan(ny=ny, nx=nx)
    assert scan_state["scan_Ny"] == ny
    assert scan_state["scan_Nx"] == nx

    result = ctrl.acquire_bf_preview(ny=ny, nx=nx, keep_alive=True)
    assert result["bf_image"].shape == (ny, nx)
    assert result["processed_hits"] > 0

    result2 = ctrl.acquire_bf_preview(ny=ny, nx=nx, keep_alive=True)
    assert result2["bf_image"].shape == (ny, nx)
    assert result2["processed_hits"] > 0

    ctrl.stop_epix_streaming()
    assert ctrl.device is None

if __name__ == "__main__":
    test_bf_preview_stream()
