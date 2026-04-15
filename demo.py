import sys
sys.path.append('core')

import glob
import subprocess
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
from raft_stereo import RAFTStereo
from utils.utils import InputPadder
from PIL import Image
from matplotlib import pyplot as plt

# ===================== CONFIG =====================

DEVICE = 'cuda'

LEFT_GLOB = "1_NOT-CLUTTERD_smoothing-on_holzuntergrund_rgb-quali-max_tiefenbild-quali-max/*left_00_00.png"
RIGHT_GLOB = "1_NOT-CLUTTERD_smoothing-on_holzuntergrund_rgb-quali-max_tiefenbild-quali-max/*right_00_00.png"
OUTPUT_DIR = Path("output/all_models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    "models/raftstereo-middlebury.pth",
    "models/raftstereo-eth3d.pth",
    "models/raftstereo-sceneflow.pth",
]

VALID_ITERS = 64

fx, fy = 1104.37, 1104.37
cx, cy = 640.0, 480.0
rho = 176.75798

gpu_utils = []
gpu_mem = []

def sample_gpu():
    try:
        result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"]
        )
        util, mem = result.decode().strip().split(", ")
        gpu_utils.append(float(util))
        gpu_mem.append(float(mem))
    except:
        pass

class Args:
    def __init__(self):
        self.hidden_dims = [128, 128, 128]
        self.corr_implementation = "reg"
        self.shared_backbone = False
        self.corr_levels = 4
        self.corr_radius = 4
        self.n_downsample = 2
        self.context_norm = "batch"
        self.slow_fast_gru = False
        self.n_gru_layers = 3
        self.mixed_precision = True

def load_image(imfile):
    img = np.array(Image.open(imfile)).astype(np.uint8)
    img = torch.from_numpy(img).permute(2, 0, 1).float()
    return img[None].to(DEVICE)

left_images = sorted(glob.glob(LEFT_GLOB))
right_images = sorted(glob.glob(RIGHT_GLOB))

print(f"Found {len(left_images)} stereo pairs")

for model_path in MODELS:
    model_name = Path(model_path).stem
    print(f"\n===== RUNNING MODEL: {model_name} =====")

    args = Args()

    model = torch.nn.DataParallel(RAFTStereo(args), device_ids=[0])
    model.load_state_dict(torch.load(model_path))
    model = model.module
    model.to(DEVICE)
    model.eval()

    with torch.no_grad():
        for (imfile1, imfile2) in tqdm(list(zip(left_images, right_images))):

            image1 = load_image(imfile1)   # left
            image2 = load_image(imfile2)   # right

            padder = InputPadder(image1.shape, divis_by=32)
            image1_pad, image2_pad = padder.pad(image1, image2)

            sample_gpu()

            # ============================================================
            # 1) Standard left -> right disparity
            # ============================================================
            _, flow_up = model(image1_pad, image2_pad, iters=VALID_ITERS, test_mode=True)
            flow_up = padder.unpad(flow_up).squeeze()
            disp_np = flow_up.cpu().numpy().squeeze()

            # ============================================================
            # 2) Right-view disparity via horizontal flip
            #    model(flip(right), flip(left)) -> flip output back
            # ============================================================
            image1_flip = torch.flip(image1_pad, dims=[3])  # flip width
            image2_flip = torch.flip(image2_pad, dims=[3])

            _, flow_up_flip = model(image2_flip, image1_flip, iters=VALID_ITERS, test_mode=True)
            flow_up_flip = padder.unpad(flow_up_flip).squeeze()
            disp_np_flip = flow_up_flip.cpu().numpy().squeeze()

            # flip disparity back to original image layout
            disp_np_rl = np.flip(disp_np_flip, axis=1)

            file_stem = Path(imfile1).parent.name
            prefix = f"{model_name}_{file_stem}"

            # visualization of left disparity
            plt.imsave(OUTPUT_DIR / f"{prefix}.png", -disp_np, cmap='jet')

            print("\n--- DEBUG RAW ---")
            print(f"L raw min/max:  {np.nanmin(disp_np):.4f} / {np.nanmax(disp_np):.4f}")
            print(f"RL raw min/max: {np.nanmin(disp_np_rl):.4f} / {np.nanmax(disp_np_rl):.4f}")

            # ===== PLY =====
            try:
                import cv2

                # ------------------------------------------------------------
                # Convert raw model outputs to positive disparity
                # Your runs so far indicate raw output is negative, so flip sign.
                # ------------------------------------------------------------
                disp_L = -disp_np.astype(np.float32)
                disp_R = -disp_np_rl.astype(np.float32)

                print("--- DEBUG DISP POSITIVE ---")
                print(f"disp_L min/max: {np.nanmin(disp_L):.4f} / {np.nanmax(disp_L):.4f}")
                print(f"disp_R min/max: {np.nanmin(disp_R):.4f} / {np.nanmax(disp_R):.4f}")

                # RGB
                rgb = np.array(Image.open(imfile1)).astype(np.uint8)
                if rgb.ndim == 2:
                    rgb = np.stack([rgb, rgb, rgb], axis=-1)

                h, w = disp_L.shape
                ys, xs = np.indices((h, w))

                # ------------------------------------------------------------
                # Basic disparity validity
                # ------------------------------------------------------------
                valid_disp = (
                    np.isfinite(disp_L) &
                    np.isfinite(disp_R) &
                    (disp_L > 10.0) &
                    (disp_L < 300.0) &
                    (disp_R > 10.0) &
                    (disp_R < 300.0)
                )

                # ------------------------------------------------------------
                # Left-right consistency:
                # left pixel x corresponds to right pixel x - dL
                # compare dL with right-view disparity at that pixel
                # ------------------------------------------------------------
                x_warp = np.round(xs - disp_L).astype(np.int32)
                x_warp = np.clip(x_warp, 0, w - 1)

                disp_R_warped = disp_R[ys, x_warp]
                lr_error = np.abs(disp_L - disp_R_warped)

                finite_lr = np.isfinite(lr_error)
                if np.any(finite_lr):
                    print("--- DEBUG LR ---")
                    print(f"LR error mean:   {np.nanmean(lr_error[finite_lr]):.4f}")
                    print(f"LR error median: {np.nanmedian(lr_error[finite_lr]):.4f}")
                    print(f"LR error min/max:{np.nanmin(lr_error[finite_lr]):.4f} / {np.nanmax(lr_error[finite_lr]):.4f}")

                lr_thresh = 3.0
                valid_lr = valid_disp & (lr_error < lr_thresh)

                print(f"Valid after LR check: {valid_lr.sum()} / {valid_lr.size} ({100.0 * valid_lr.sum() / valid_lr.size:.2f}%)")

                # ------------------------------------------------------------
                # Depth
                # ------------------------------------------------------------
                z = np.zeros_like(disp_L, dtype=np.float32)
                z[valid_lr] = rho / disp_L[valid_lr]

                valid_depth = valid_lr & np.isfinite(z) & (z > 0.15) & (z < 1.20)

                print(f"Valid after depth filter: {valid_depth.sum()} / {valid_depth.size} ({100.0 * valid_depth.sum() / valid_depth.size:.2f}%)")

                # ------------------------------------------------------------
                # Small cleanup
                # ------------------------------------------------------------
                mask = valid_depth.astype(np.uint8) * 255
                mask = cv2.medianBlur(mask, 3)
                valid = mask.astype(bool)

                # important: do not re-activate invalid depth pixels
                valid = valid & valid_depth

                print(f"Valid after median cleanup: {valid.sum()} / {valid.size} ({100.0 * valid.sum() / valid.size:.2f}%)")

                # ------------------------------------------------------------
                # XYZ
                # ------------------------------------------------------------
                xs_v = xs[valid].astype(np.float32)
                ys_v = ys[valid].astype(np.float32)
                z_v = z[valid].astype(np.float32)

                x_v = (xs_v - cx) * z_v / fx
                y_v = -(ys_v - cy) * z_v / fy

                rgb_v = rgb[valid]

                ply_path = OUTPUT_DIR / f"{prefix}_lrcheck_flip.ply"

                with open(ply_path, "w") as f:
                    f.write("ply\n")
                    f.write("format ascii 1.0\n")
                    f.write(f"element vertex {len(x_v)}\n")
                    f.write("property float x\n")
                    f.write("property float y\n")
                    f.write("property float z\n")
                    f.write("property uchar red\n")
                    f.write("property uchar green\n")
                    f.write("property uchar blue\n")
                    f.write("end_header\n")

                    for X, Y, Z, C in zip(x_v, y_v, z_v, rgb_v):
                        f.write(f"{X:.5f} {Y:.5f} {Z:.5f} {int(C[0])} {int(C[1])} {int(C[2])}\n")

                print("Saved:", ply_path, "| points:", len(x_v))
                if len(z_v) > 0:
                    print(f"Depth range: {z_v.min():.3f} m to {z_v.max():.3f} m")
                else:
                    print("No valid points survived filtering.")

            except Exception as e:
                print("PLY failed:", e)

if len(gpu_utils) > 0:
    print("\n===== GPU STATS =====")
    print(f"Avg GPU Util: {np.mean(gpu_utils):.2f}%")
    print(f"Avg GPU Mem:  {np.mean(gpu_mem):.2f} MB")
    print("=====================")