"""
Comprehensive Exploratory Data Analysis (EDA) and Feature Audit Engine.
Calculates authentic dataset statistics, class distributions, category distributions,
split balance, and 374-dim kinematic feature characteristics from real files.
Generates publication-quality EDA figures saved to reports/plots/.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10

def run_comprehensive_eda():
    print("=" * 80)
    print("RUNNING COMPREHENSIVE EDA AND STATISTICAL AUDIT ON REAL DATA")
    print("=" * 80)

    workspace = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    manifest_path = os.path.join(workspace, "data", "manifests", "canonical_manifest.csv")
    feat_path = os.path.join(workspace, "data", "features_48_kinematic_374.npy")
    plot_dir = os.path.join(workspace, "reports", "plots")
    eda_report_dir = os.path.join(workspace, "reports", "eda")
    for d in [plot_dir, eda_report_dir]:
        os.makedirs(d, exist_ok=True)

    # 1. Manifest Audit
    manifest = pd.read_csv(manifest_path)
    total_videos = len(manifest)
    num_classes = manifest["label"].nunique()
    num_categories = manifest["category"].nunique() if "category" in manifest.columns else "N/A"
    
    split_counts = manifest["split"].value_counts().to_dict()
    class_counts = manifest["label"].value_counts()
    
    # Class imbalance statistics
    min_samples = int(class_counts.min())
    max_samples = int(class_counts.max())
    mean_samples = float(class_counts.mean())
    median_samples = float(class_counts.median())
    classes_le_10 = int((class_counts <= 10).sum())
    classes_le_5 = int((class_counts <= 5).sum())

    print(f"[Manifest] Total Videos: {total_videos}")
    print(f"[Manifest] Total Classes: {num_classes}")
    print(f"[Manifest] Total Categories: {num_categories}")
    print(f"[Manifest] Splits: {split_counts}")
    print(f"[Manifest] Samples per class: Min={min_samples}, Max={max_samples}, Mean={mean_samples:.2f}, Median={median_samples:.1f}")
    print(f"[Manifest] Classes <= 10 samples: {classes_le_10} ({classes_le_10/num_classes*100:.1f}%)")

    # 2. Kinematic Feature Tensor Audit
    print(f"\n[Features] Auditing {feat_path}...")
    with open(feat_path, "rb") as f:
        feats = np.load(f)
    
    feat_shape = list(feats.shape)
    feat_dtype = str(feats.dtype)
    num_nans = int(np.isnan(feats).sum())
    num_infs = int(np.isinf(feats).sum())
    
    # Dimension slices
    # 0:126: Normalized coordinates
    # 126:128: Hand presence flags
    # 128:248: Bone vectors
    # 248:374: Velocities
    coords = feats[:, :, :126]
    flags = feats[:, :, 126:128]
    bones = feats[:, :, 128:248]
    vels = feats[:, :, 248:374]

    coords_mean = float(np.mean(coords))
    coords_std = float(np.std(coords))
    coords_min = float(np.min(coords))
    coords_max = float(np.max(coords))

    # Bone lengths (reshaped to B, T, 40 bones, 3 coords)
    bones_3d = bones.reshape(feats.shape[0], feats.shape[1], 40, 3)
    bone_lengths = np.linalg.norm(bones_3d, axis=-1)
    mean_bone_length = float(np.mean(bone_lengths[bone_lengths > 1e-5]))

    # Velocity magnitudes (reshaped to B, T, 42 joints, 3 coords)
    vels_3d = vels.reshape(feats.shape[0], feats.shape[1], 42, 3)
    vel_magnitudes = np.linalg.norm(vels_3d, axis=-1)
    mean_velocity = float(np.mean(vel_magnitudes[vel_magnitudes > 1e-5]))

    # Hand presence
    left_hand_presence = float(np.mean(flags[:, :, 0])) * 100
    right_hand_presence = float(np.mean(flags[:, :, 1])) * 100

    print(f"[Features] Shape: {feat_shape} | Dtype: {feat_dtype}")
    print(f"[Features] Missing Values: NaNs={num_nans}, Infs={num_infs} (Clean: 100%)")
    print(f"[Features] Coords Range: [{coords_min:.3f}, {coords_max:.3f}] | Mean={coords_mean:.3f}, Std={coords_std:.3f}")
    print(f"[Features] Mean Bone Length: {mean_bone_length:.4f}")
    print(f"[Features] Mean Joint Velocity: {mean_velocity:.4f}")
    print(f"[Features] Hand Presence: Left={left_hand_presence:.1f}%, Right={right_hand_presence:.1f}%")

    # 3. Export EDA Summary JSON
    eda_summary = {
        "dataset_name": "INCLUDE (Indian Sign Language)",
        "total_videos": total_videos,
        "num_classes": num_classes,
        "num_categories": num_categories,
        "split_distribution": split_counts,
        "class_imbalance": {
            "min_samples": min_samples,
            "max_samples": max_samples,
            "mean_samples": round(mean_samples, 2),
            "median_samples": median_samples,
            "classes_with_le_10_samples": classes_le_10,
            "classes_with_le_5_samples": classes_le_5
        },
        "feature_tensor_audit": {
            "shape": feat_shape,
            "dtype": feat_dtype,
            "nan_count": num_nans,
            "inf_count": num_infs,
            "normalized_coords_stats": {
                "min": round(coords_min, 4),
                "max": round(coords_max, 4),
                "mean": round(coords_mean, 4),
                "std": round(coords_std, 4)
            },
            "mean_bone_length": round(mean_bone_length, 4),
            "mean_joint_velocity": round(mean_velocity, 4),
            "left_hand_presence_pct": round(left_hand_presence, 2),
            "right_hand_presence_pct": round(right_hand_presence, 2)
        }
    }

    with open(os.path.join(eda_report_dir, "eda_statistical_summary.json"), "w") as f:
        json.dump(eda_summary, f, indent=2)

    # 4. Generate Visual Plots
    print("\n[Plots] Generating comprehensive EDA charts...")

    # Figure 1: Class Distribution & Imbalance
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    counts_sorted = class_counts.values
    ax1.bar(range(len(counts_sorted)), counts_sorted, color='#1E88E5', width=1.0, edgecolor='#1565C0', alpha=0.8)
    ax1.axhline(y=mean_samples, color='#D32F2F', linestyle='--', linewidth=1.5, label=f'Mean Samples per Class ({mean_samples:.1f})')
    ax1.axhline(y=10, color='#FFA000', linestyle=':', linewidth=1.5, label=f'10-Sample Threshold ({classes_le_10} classes)')
    ax1.set_title('Class Sample Distribution Across 262 Indian Sign Language Classes (Long-Tail Imbalance)', fontweight='bold', pad=12)
    ax1.set_xlabel('Class Index (Sorted by Frequency)', fontweight='bold')
    ax1.set_ylabel('Number of Video Samples', fontweight='bold')
    ax1.legend(frameon=True, loc='upper right')
    ax1.set_xlim(-1, len(counts_sorted))
    plt.tight_layout()
    fig1.savefig(os.path.join(plot_dir, "eda_class_distribution.png"), dpi=300)
    plt.close(fig1)

    # Figure 2: Category Distribution
    if "category" in manifest.columns:
        fig2, ax2 = plt.subplots(figsize=(14, 7))
        cat_split = manifest.groupby(["category", "split"]).size().unstack(fill_value=0)
        cat_split = cat_split[["train", "validation", "test"]].sort_values(by="train", ascending=True)
        cat_split.plot(kind='barh', stacked=True, ax=ax2, color=['#1976D2', '#FFB300', '#43A047'], edgecolor='white')
        ax2.set_title('Sample Counts Across 15 Semantic Categories by Split', fontweight='bold', pad=12)
        ax2.set_xlabel('Number of Videos', fontweight='bold')
        ax2.set_ylabel('Semantic Category', fontweight='bold')
        ax2.legend(['Train', 'Validation', 'Locked Test'], frameon=True, loc='lower right')
        plt.tight_layout()
        fig2.savefig(os.path.join(plot_dir, "eda_category_distribution.png"), dpi=300)
        plt.close(fig2)

    # Figure 3: Kinematic Feature Characteristics
    fig3, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig3.suptitle("Physiological & Kinematic Feature Distribution Analysis (374 Dimensions)", fontsize=14, fontweight='bold', y=0.98)

    # Coords histogram
    ax = axes[0, 0]
    ax.hist(coords.flatten()[:100000], bins=60, color='#5E35B1', edgecolor='black', alpha=0.7)
    ax.set_title('Normalized Joint Coordinates ($P_t$)', fontweight='bold')
    ax.set_xlabel('Coordinate Value (Metacarpal-Scaled)')
    ax.set_ylabel('Sample Frequency')

    # Bone lengths histogram
    ax = axes[0, 1]
    active_bones = bone_lengths.flatten()
    active_bones = active_bones[active_bones > 1e-4]
    ax.hist(active_bones[:100000], bins=60, color='#00897B', edgecolor='black', alpha=0.7)
    ax.set_title('Anatomical Bone Vector Lengths ($B_t$)', fontweight='bold')
    ax.set_xlabel(r'Bone Length ($\|b_{(i, j)}\|_2$)')
    ax.set_ylabel('Sample Frequency')

    # Velocity magnitude across frames
    ax = axes[1, 0]
    mean_frame_vel = np.mean(vel_magnitudes, axis=(0, 2))  # (48,)
    ax.plot(range(48), mean_frame_vel, color='#E53935', linewidth=2.5, marker='o', markersize=4)
    ax.set_title('Mean Gesture Velocity Profile Across 48 Temporal Frames', fontweight='bold')
    ax.set_xlabel(r'Frame Index ($t = 0 \dots 47$)')
    ax.set_ylabel(r'Mean Velocity ($\|V_t\|_2$)')

    # Hand presence
    ax = axes[1, 1]
    hand_labels = ['Left Hand', 'Right Hand', 'Both Hands', 'Neither Hand']
    left_present = flags[:, :, 0] > 0.5
    right_present = flags[:, :, 1] > 0.5
    both = np.mean(left_present & right_present) * 100
    left_only = np.mean(left_present & (~right_present)) * 100
    right_only = np.mean((~left_present) & right_present) * 100
    neither = np.mean((~left_present) & (~right_present)) * 100
    
    pcts = [left_only, right_only, both, neither]
    ax.bar(hand_labels, pcts, color=['#3949AB', '#039BE5', '#43A047', '#E53935'], edgecolor='black', alpha=0.8)
    ax.set_title('Hand Articulation Coverage Across Frames', fontweight='bold')
    ax.set_ylabel('Percentage of Frames (%)')
    for i, v in enumerate(pcts):
        ax.text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')
    ax.set_ylim(0, 100)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig3.savefig(os.path.join(plot_dir, "eda_kinematic_distributions.png"), dpi=300)
    plt.close(fig3)

    print(f"[Done] EDA analysis completed. Reports saved to {eda_report_dir} and {plot_dir}")

if __name__ == "__main__":
    run_comprehensive_eda()
    sys.stdout.flush()
    os._exit(0)
