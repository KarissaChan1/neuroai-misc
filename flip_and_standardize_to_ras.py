#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Standardize a folder of NIfTI volumes to RAS+ or reference orientation and (optionally) fix true L/R flips.
- Uses nibabel's canonical reorientation (no resampling).
- Detects physical left-right mismatches by checking world coordinate monotonicity.
- Can auto-correct LR flips when discovered.

Usage:
  # Standardize to RAS+ orientation:
  python3 flip_and_standardize_to_ras.py --in_dir ./test_data/sample_flair_all_datasets/raw --out_dir ./output/reoriented_ras --atlas ./atlas.nii.gz --orient_mode ras --fix_lr_flips
  
  # Standardize to reference atlas orientation (useful for registration):
  python3 flip_and_standardize_to_ras.py --in_dir ./test_data/sample_flair_all_datasets/raw --out_dir ./output/reoriented_ref --atlas ./atlas.nii.gz --orient_mode ref --fix_lr_flips

Notes:
- "RAS+" means voxel axes increase Right, Anterior, Superior.
- "ref" mode reorients all images to match the reference atlas orientation.
- This script never interpolates; it only permutes/flips axes and updates the affine/header.
"""

import os
import sys
import glob
import argparse
import numpy as np
import nibabel as nib
from nibabel.orientations import aff2axcodes, io_orientation, axcodes2ornt, ornt_transform, apply_orientation, inv_ornt_aff

# --- Pretty printing helpers -------------------------------------------------

class C:
    H = "\033[95m"; B = "\033[94m"; G = "\033[92m"; Y = "\033[93m"; R = "\033[91m"; E = "\033[0m"; D = "\033[90m"

def fmt_tuple(t): return "(" + ", ".join(t) + ")"

def print_header(title):
    print(f"\n{C.H}== {title} =={C.E}")

def print_kv(k, v, pad=26):
    print(f"{C.D}{k:<{pad}}{C.E}{v}")

# --- Core utilities ----------------------------------------------------------

def copy_with_qsform(img, new_affine):
    """Return a new image with qform/sform set to new_affine (keeps dtype)."""
    hdr = img.header.copy()
    hdr.set_qform(new_affine)
    hdr.set_sform(new_affine)
    
    # Handle both integer and floating point dtypes
    orig_dtype = img.get_data_dtype()
    if orig_dtype.kind in ('i', 'u'):  # integer or unsigned integer
        # For integer types, get data without dtype conversion
        data = img.get_fdata()
        # Then convert to original dtype
        data = data.astype(orig_dtype)
    else:
        # For floating point types, preserve the original precision
        data = img.get_fdata(dtype=orig_dtype)
    
    return nib.Nifti1Image(data, new_affine, hdr)

def as_ras(img):
    """Reorient to RAS+ using nibabel (no interpolation). Ensures header q/sform sync."""
    ras = nib.as_closest_canonical(img)
    return copy_with_qsform(ras, ras.affine)

def reorient_like(moving_img, reference_img):
    """
    Reorient moving_img to match the orientation of reference_img.
    No interpolation; only permutes/flips axes.
    """
    # Compute orientation codes for both affines
    ref_ornt = io_orientation(reference_img.affine)      # target orientation
    mov_ornt = io_orientation(moving_img.affine)         # current orientation
    xform    = ornt_transform(mov_ornt, ref_ornt)        # how to get from mov -> ref

    # Handle both integer and floating point dtypes
    orig_dtype = moving_img.get_data_dtype()
    if orig_dtype.kind in ('i', 'u'):  # integer or unsigned integer
        data = moving_img.get_fdata()
        data = data.astype(orig_dtype)
    else:
        data = moving_img.get_fdata(dtype=orig_dtype)
    
    data_o   = apply_orientation(data, xform)            # permute/flip axes
    affine_o = moving_img.affine @ inv_ornt_aff(xform, data.shape)

    # Keep header but update qform/sform to the new affine
    hdr = moving_img.header.copy()
    hdr.set_qform(affine_o)
    hdr.set_sform(affine_o)
    return nib.Nifti1Image(data_o, affine_o, hdr)

def voxel_sizes(aff):
    """Return voxel sizes from affine (magnitudes of first 3 columns)."""
    return tuple(float(np.linalg.norm(aff[:3, i])) for i in range(3))

def det3(aff):
    """Determinant of 3x3 rotation/scale (handedness)."""
    return float(np.linalg.det(aff[:3, :3]))

def world_x_of_right_edge(img):
    """
    Heuristic: take a voxel near the 'right-most' index in the current array.
    Convert to world-space X coordinate. We only use sign / relative side.
    """
    nx, ny, nz = img.shape[:3]
    i = max(0, nx - 2)  # near right edge in array-index terms
    j = ny // 2
    k = nz // 2
    v = np.array([i, j, k, 1.0], dtype=float)
    X = float((img.affine @ v)[0])
    return X
def needs_lr_flip_in_self(img_ras):
    """
    Decide if LR flip is needed by checking monotonicity of world X
    across the image's own x-axis (after RAS reorientation).
    """
    import numpy as np
    nx, ny, nz = img_ras.shape[:3]
    mid = np.array([ny // 2, nz // 2], dtype=float)

    left  = np.array([0,        mid[0], mid[1], 1.0])
    right = np.array([nx - 1.0, mid[0], mid[1], 1.0])

    x_left  = float((img_ras.affine @ left)[0])
    x_right = float((img_ras.affine @ right)[0])

    # If moving along +i decreases world X, the axis is reversed.
    return (x_right < x_left), {"x_left": x_left, "x_right": x_right}
    
def needs_lr_flip_vs_atlas(subject_img, atlas_img):
    """
    Decide if there's a physical L/R mismatch vs. atlas.
    Strategy:
      1) Reorient both to RAS
      2) Check the sign of world-X for a 'right-edge' voxel in subject vs. atlas.
         If signs disagree, likely LR flip in world space.
    """
    subj_ras = as_ras(subject_img)
    atl_ras  = as_ras(atlas_img)

    # World X of a 'right edge' voxel for both
    x_subj = world_x_of_right_edge(subj_ras)
    x_atl  = world_x_of_right_edge(atl_ras)

    sign_subj = np.sign(x_subj)
    sign_atl  = np.sign(x_atl)

    return (sign_subj != sign_atl), {
        "subj_world_x": x_subj,
        "atlas_world_x": x_atl,
        "subj_ornt": aff2axcodes(subj_ras.affine),
        "atlas_ornt": aff2axcodes(atl_ras.affine),
        "subj_det": det3(subj_ras.affine),
        "atlas_det": det3(atl_ras.affine),
        "subj_vox": voxel_sizes(subj_ras.affine),
        "atlas_vox": voxel_sizes(atl_ras.affine),
    }

def flip_axis_0_and_fix_affine(img):
    """
    Flip data along axis 0 (left-right in RAS) and fix the affine accordingly.
    This preserves world-space locations (no resampling).
    """
    # Handle both integer and floating point dtypes
    orig_dtype = img.get_data_dtype()
    if orig_dtype.kind in ('i', 'u'):  # integer or unsigned integer
        # For integer types, get data without dtype conversion
        data = img.get_fdata()
        # Then convert to original dtype
        data = data.astype(orig_dtype)
    else:
        # For floating point types, preserve the original precision
        data = img.get_fdata(dtype=orig_dtype)
    
    nx = data.shape[0]

    # Keep a copy of the pre-flip x-column to compute the translation adjustment
    aff = img.affine.copy()
    xcol = aff[:3, 0].copy()

    # Flip the array and invert x-column direction
    data_flipped = np.flip(data, axis=0)

    new_aff = aff.copy()
    new_aff[:3, 0] *= -1.0
    # Adjust translation so that world coords are preserved
    new_aff[:3, 3] += xcol * (nx - 1)

    # Sync header forms
    hdr = img.header.copy()
    hdr.set_qform(new_aff)
    hdr.set_sform(new_aff)

    return nib.Nifti1Image(data_flipped, new_aff, hdr)

# --- Processing --------------------------------------------------------------

def process_file(path, atlas_img, out_dir, orient_mode='ras', fix_lr_flips=False, dry_run=False):
    bn = os.path.basename(path)
    print_header(bn)

    img0 = nib.load(path)
    ax0 = aff2axcodes(img0.affine)
    det0 = det3(img0.affine)
    vox0 = voxel_sizes(img0.affine)

    print_kv("Input orientation", fmt_tuple(ax0))
    print_kv("Input det(aff[:3,:3])", f"{det0:+.6f}")
    print_kv("Input voxel sizes", f"{vox0}")

    # 1) Reorient based on mode
    if orient_mode == 'ref':
        # Reorient to match reference atlas orientation
        img = reorient_like(img0, atlas_img)
        target_label = f"reference ({fmt_tuple(aff2axcodes(atlas_img.affine))})"
    else:
        # Default: reorient to RAS+
        img = as_ras(img0)
        target_label = "RAS+"
    
    ax1 = aff2axcodes(img.affine)
    det1 = det3(img.affine)
    vox1 = voxel_sizes(img.affine)

    changed = (ax1 != ax0)
    print_kv(f"Reoriented to {target_label}", f"{fmt_tuple(ax1)} {'(changed)' if changed else '(no change)'}")
    print_kv("After reorient det", f"{det1:+.6f}")
    print_kv("After reorient voxel sizes", f"{vox1}")

    # 2) Check LR mismatch in *self* (world X should increase from left->right)
    flip_needed, info = needs_lr_flip_in_self(img)
    print_kv("World X @ left edge",  f"{info['x_left']:.3f}")
    print_kv("World X @ right edge", f"{info['x_right']:.3f}")

    if flip_needed:
        print(f"{C.Y}⚠ X decreases from left→right: applying LR correction (flip axis 0).{C.E}")
        img = flip_axis_0_and_fix_affine(img)
        # Re-check
        flip_needed2, info2 = needs_lr_flip_in_self(img)
        print_kv("Post-fix X @ left",  f"{info2['x_left']:.3f}")
        print_kv("Post-fix X @ right", f"{info2['x_right']:.3f}")
        print_kv("Post-fix orientation", fmt_tuple(aff2axcodes(img.affine)))
        if flip_needed2:
            print(f"{C.R}❌ Still reversed — investigate affine/header manually.{C.E}")
        else:
            print(f"{C.G}✅ LR direction now correct in world space.{C.E}")
    else:
        print(f"{C.G}✅ LR direction correct (no flip needed).{C.E}")

    # 3) Save
    out_path = os.path.join(out_dir, bn)
    if dry_run:
        print(f"{C.B}[dry-run]{C.E} Would save → {out_path}")
    else:
        os.makedirs(out_dir, exist_ok=True)
        nib.save(img, out_path)
        print(f"{C.G}Saved → {out_path}{C.E}")

def main():
    ap = argparse.ArgumentParser(description="Standardize NIfTI images to RAS+ or reference orientation and check/fix LR flips.")
    ap.add_argument("--in_dir",  required=True, help="Input directory with .nii / .nii.gz")
    ap.add_argument("--out_dir", required=True, help="Output directory")
    ap.add_argument("--atlas",   required=True, help="Reference atlas NIfTI")
    ap.add_argument("--orient_mode", choices=['ras', 'ref'], default='ras',
                    help="Orientation mode: 'ras' for RAS+ standard, 'ref' to match reference atlas (default: ras)")
    ap.add_argument("--fix_lr_flips", action="store_true", help="If set, auto-correct detected LR flips")
    ap.add_argument("--dry_run",      action="store_true", help="If set, don't write outputs")
    args = ap.parse_args()

    # Load atlas once, print its basics
    atlas_img = nib.load(args.atlas)
    print_header("Reference atlas")
    print_kv("Atlas path", args.atlas)
    print_kv("Atlas orientation", fmt_tuple(aff2axcodes(atlas_img.affine)))
    print_kv("Atlas det", f"{det3(atlas_img.affine):+.6f}")
    print_kv("Atlas voxel sizes", f"{voxel_sizes(atlas_img.affine)}")

    # Find input files
    pats = [os.path.join(args.in_dir, "*.nii"), os.path.join(args.in_dir, "*.nii.gz")]
    files = sorted([p for pat in pats for p in glob.glob(pat)])
    if not files:
        print(f"{C.R}No NIfTI files found in {args.in_dir}{C.E}")
        sys.exit(1)

    for p in files:
        try:
            process_file(p, atlas_img, args.out_dir, 
                        orient_mode=args.orient_mode,
                        fix_lr_flips=args.fix_lr_flips, 
                        dry_run=args.dry_run)
        except Exception as e:
            print(f"{C.R}✗ Error processing {os.path.basename(p)}: {e}{C.E}")

if __name__ == "__main__":
    main()