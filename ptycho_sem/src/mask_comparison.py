import numpy as np
import matplotlib.pyplot as plt
import os
import time
from fast_bf_extraction import extract_bf_image

def main():
    # Paths (Corrected for repo structure)
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "posi047_gold_30µm_1p5ms"))
    data_file = os.path.join(data_dir, "sample.advs")
    param_file = os.path.join(data_dir, "notebook_parameters.pkl")
    
    if not os.path.exists(data_file):
        # Fallback to absolute path check if needed
        data_file = "/Users/zhaomeng/ptycho_sem/posi047_gold_30µm_1p5ms/sample.advs"
        param_file = "/Users/zhaomeng/ptycho_sem/posi047_gold_30µm_1p5ms/notebook_parameters.pkl"
        data_dir = "/Users/zhaomeng/ptycho_sem/posi047_gold_30µm_1p5ms"
    
    if not os.path.exists(data_file):
        print(f"Error: Data file {data_file} not found.")
        return

    # 1. Create Masks
    # Circular mask (Center 128, 128, Radius 64)
    Y, X = np.ogrid[:256, :256]
    center_y, center_x = 128, 128
    radius = 64
    dist_sq = (X - center_x)**2 + (Y - center_y)**2

    mask_inside = dist_sq <= radius**2
    mask_outside = dist_sq > radius**2

    # 2. Extract versions
    print("Extracting Inside Circle (Bright Field: Transmitted Beam)...")
    t1 = time.time()
    img_in = extract_bf_image(data_file, param_file, os.path.join(data_dir, "bf_inside.npy"), mask=mask_inside)
    time_in = time.time() - t1
    print(f"Inside done in {time_in:.2f}s")

    print("\nExtracting Outside Circle (Dark Field: Diffracted Beam)...")
    t2 = time.time()
    img_out = extract_bf_image(data_file, param_file, os.path.join(data_dir, "bf_outside.npy"), mask=mask_outside)
    time_out = time.time() - t2
    print(f"Outside done in {time_out:.2f}s")

    # 3. Plot Comparison
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    im1 = axes[0].imshow(img_in, cmap='magma')
    axes[0].set_title(f"Bright Field (Inside Circle)\n{time_in:.2f}s")
    plt.colorbar(im1, ax=axes[0])
    
    im2 = axes[1].imshow(img_out, cmap='magma')
    axes[1].set_title(f"Dark Field (Outside Circle)\n{time_out:.2f}s")
    plt.colorbar(im2, ax=axes[1])
    
    plt.suptitle("Detector Mask Contrast Comparison")
    
    save_path = os.path.join(data_dir, "mask_comparison_result.png")
    plt.savefig(save_path)
    print(f"\nResult saved to {save_path}")
    plt.show()

if __name__ == "__main__":
    main()
