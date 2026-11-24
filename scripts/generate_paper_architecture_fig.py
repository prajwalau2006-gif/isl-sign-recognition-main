"""
Generate a publication-quality System Architecture diagram for the IEEE research paper.
"""
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def generate_architecture_diagram():
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis('off')

    # Styles
    box_blue = dict(boxstyle="round,pad=0.5", fc="#EBF8FF", ec="#2B6CB0", lw=1.5)
    box_teal = dict(boxstyle="round,pad=0.5", fc="#E6FFFA", ec="#319795", lw=1.5)
    box_purple = dict(boxstyle="round,pad=0.5", fc="#FAF5FF", ec="#805AD5", lw=1.5)
    box_orange = dict(boxstyle="round,pad=0.5", fc="#FFFAF0", ec="#DD6B20", lw=1.5)
    box_green = dict(boxstyle="round,pad=0.5", fc="#F0FFF4", ec="#38A169", lw=1.5)

    # 1. Video / Camera Input
    ax.text(8, 28, "Live Webcam /\nVideo Input\n(30 FPS / Video)", ha="center", va="center", fontsize=8.5, fontweight="bold", bbox=box_blue)

    # Arrow 1 -> 2
    ax.annotate("", xy=(18, 28), xytext=(14.5, 28), arrowprops=dict(arrowstyle="->", lw=1.5, color="#2D3748"))

    # 2. MediaPipe Landmark Extraction
    ax.text(28, 28, "MediaPipe Tracking\n42 Hand Keypoints\n+ 33 Pose Keypoints\n(Full-frame / Crop Fallback)", ha="center", va="center", fontsize=8, fontweight="bold", bbox=box_teal)

    # Arrow 2 -> 3
    ax.annotate("", xy=(39, 28), xytext=(36.5, 28), arrowprops=dict(arrowstyle="->", lw=1.5, color="#2D3748"))

    # 3. Kinematic Feature Engine
    ax.text(50, 28, "Kinematic Engine\n• Normalized Joints (Pt)\n• Bone Vectors (Bt)\n• Velocity Derivatives (Vt)\n• Inter-hand Vectors", ha="center", va="center", fontsize=8, fontweight="bold", bbox=box_purple)

    # Arrow 3 -> 4
    ax.annotate("", xy=(63.5, 28), xytext=(60, 28), arrowprops=dict(arrowstyle="->", lw=1.5, color="#2D3748"))

    # 4. Neural Network Zoo & Ensemble
    ax.text(76, 28, "Deep Learning Zoo\n• 1D-CNN (Local temporal)\n• BiLSTM + Attention\n• Hierarchical MLP\n• Heterogeneous Ensemble", ha="center", va="center", fontsize=8, fontweight="bold", bbox=box_orange)

    # Arrow 4 -> 5
    ax.annotate("", xy=(87.5, 28), xytext=(85, 28), arrowprops=dict(arrowstyle="->", lw=1.5, color="#2D3748"))

    # 5. Output / Real-time Recognition
    ax.text(94, 28, "262-Class\nProbabilities\nP(c | x)", ha="center", va="center", fontsize=8.5, fontweight="bold", bbox=box_green)

    # Secondary Path (Bottom): Real-time Stream & Language Module
    # Arrow from Stage 3 down to Stream Decoder
    ax.annotate("", xy=(50, 16), xytext=(50, 21), arrowprops=dict(arrowstyle="->", lw=1.5, color="#4A5568", connectionstyle="arc3,rad=0"))
    
    # Bottom Stage 1: Stream Segmentation & Decoding
    ax.text(28, 10, "Temporal Sliding Decoder\n& Dynamic Sign Segmenter\n(Resting-pose energy detection\n& debounce threshold τ ≥ 0.70)", ha="center", va="center", fontsize=8, bbox=box_blue)

    # Arrow right to Prototype Memory
    ax.annotate("", xy=(43, 10), xytext=(39.5, 10), arrowprops=dict(arrowstyle="->", lw=1.5, color="#2D3748"))

    # Bottom Stage 2: Few-Shot Prototype Memory
    ax.text(54, 10, "Prototype Memory\n• Few-shot 'Teach a Sign'\n• Cosine similarity margin\n• Calibrated OOD Rejection", ha="center", va="center", fontsize=8, bbox=box_purple)

    # Arrow right to Language Translation
    ax.annotate("", xy=(68.5, 10), xytext=(65, 10), arrowprops=dict(arrowstyle="->", lw=1.5, color="#2D3748"))

    # Bottom Stage 3: Gloss-to-English & Avatar
    ax.text(82, 10, "Language & Interface\n• Rule-based Gloss-to-English\n• Speech Synthesis (TTS)\n• Two-Way Sign Avatar", ha="center", va="center", fontsize=8, bbox=box_green)

    # Background frame
    rect = patches.FancyBboxPatch((1, 1), 98, 40, boxstyle="round,pad=0.5", ec="#CBD5E0", fc="none", lw=1.2, ls="--")
    ax.add_patch(rect)
    ax.text(3, 39.5, "SignBridge: End-to-End ISL Recognition & Real-Time Communication Architecture", fontsize=9, fontweight="bold", color="#1A365D")

    plt.tight_layout()
    out_dir = os.path.join(r"D:\G Cache\My Drive\ISL_Antigravity_Workspace", "reports", "plots")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "paper_system_architecture.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved architecture figure to: {out_path}")

if __name__ == "__main__":
    generate_architecture_diagram()
