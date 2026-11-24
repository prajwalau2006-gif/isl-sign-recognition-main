"""
Build IEEE Conference Research Paper in DOCX and PDF format.
Title: Real-Time and Continuous Sign Language Recognition
Team: Niranth S P (1RV24CI079), Prajwal A U (1RV24CI084), Sai Karthik RVK (1RV24CI104)
Affiliation: RV College of Engineering, Dept. of CSE (AI & ML), Bengaluru, India
"""
import os
import sys
import shutil
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

def set_cell_margins(cell, top=60, bottom=60, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def set_cell_shading(cell, color_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), color_hex)
    tcPr.append(shd)

def set_table_borders(table):
    tblPr = table._tbl.tblPr
    tblBorders = OxmlElement('w:tblBorders')
    
    top = OxmlElement('w:top')
    top.set(qn('w:val'), 'single')
    top.set(qn('w:sz'), '10') # 1.25 pt
    top.set(qn('w:space'), '0')
    top.set(qn('w:color'), '000000')
    tblBorders.append(top)
    
    bottom = OxmlElement('w:bottom')
    bottom.set(qn('w:val'), 'single')
    bottom.set(qn('w:sz'), '10')
    bottom.set(qn('w:space'), '0')
    bottom.set(qn('w:color'), '000000')
    tblBorders.append(bottom)
    
    for side in ['left', 'right', 'insideV']:
        b = OxmlElement(f'w:{side}')
        b.set(qn('w:val'), 'none')
        tblBorders.append(b)
        
    insideH = OxmlElement('w:insideH')
    insideH.set(qn('w:val'), 'single')
    insideH.set(qn('w:sz'), '4') # 0.5 pt
    insideH.set(qn('w:color'), 'D0D0D0')
    tblBorders.append(insideH)
    
    tblPr.append(tblBorders)

def add_page_number_field(run):
    fldChar1 = OxmlElement('w:fldChar')
    fldChar1.set(qn('w:fldCharType'), 'begin')
    instrText = OxmlElement('w:instrText')
    instrText.set(qn('xml:space'), 'preserve')
    instrText.text = 'PAGE'
    fldChar2 = OxmlElement('w:fldChar')
    fldChar2.set(qn('w:fldCharType'), 'separate')
    fldChar3 = OxmlElement('w:fldChar')
    fldChar3.set(qn('w:fldCharType'), 'end')
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)

def build_paper():
    doc = docx.Document()
    
    # -----------------------------------------------------------------
    # PAGE SETUP: Section 1 (Title, Authors in 1 Column)
    # -----------------------------------------------------------------
    sec1 = doc.sections[0]
    sec1.top_margin = Inches(0.75)
    sec1.bottom_margin = Inches(0.75)
    sec1.left_margin = Inches(0.75)
    sec1.right_margin = Inches(0.75)
    
    # Header & Footer setup
    footer = sec1.footer
    f_p = footer.paragraphs[0]
    f_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_foot = f_p.add_run('RV College of Engineering — IEEE Student Conference Paper Series | Page ')
    r_foot.font.name = 'Times New Roman'
    r_foot.font.size = Pt(8)
    r_foot.font.italic = True
    r_pg = f_p.add_run()
    r_pg.font.name = 'Times New Roman'
    r_pg.font.size = Pt(8)
    r_pg.font.italic = True
    add_page_number_field(r_pg)

    # Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(8)
    r_title = p_title.add_run("Real-Time and Continuous Sign Language Recognition")
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(20)
    r_title.font.bold = True

    # Authors
    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_before = Pt(0)
    p_auth.paragraph_format.space_after = Pt(2)
    r_auth = p_auth.add_run("Niranth S P (1RV24CI079)  ·  Prajwal A U (1RV24CI084)  ·  Sai Karthik RVK (1RV24CI104)")
    r_auth.font.name = "Times New Roman"
    r_auth.font.size = Pt(10.5)
    r_auth.font.bold = True

    # Affiliation
    p_aff = doc.add_paragraph()
    p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.space_before = Pt(0)
    p_aff.paragraph_format.space_after = Pt(12)
    r_aff = p_aff.add_run("Department of Computer Science & Engineering (Artificial Intelligence & Machine Learning)\nRV College of Engineering, Bengaluru, Karnataka, India\n{niranthsp.ci24, prajwalau.ci24, saikarthikrvk.ci24}@rvce.edu.in")
    r_aff.font.name = "Times New Roman"
    r_aff.font.size = Pt(8.5)
    r_aff.font.italic = True

    # -----------------------------------------------------------------
    # SECTION 2: Two-Column Body Layout (IEEE Format)
    # -----------------------------------------------------------------
    sec2 = doc.add_section(WD_SECTION.CONTINUOUS)
    sectPr = sec2._sectPr
    cols = sectPr.find(qn('w:cols'))
    if cols is None:
        cols = OxmlElement('w:cols')
        sectPr.append(cols)
    cols.set(qn('w:num'), '2')
    cols.set(qn('w:space'), '720') # 0.5 in column gap

    def add_p(text, bold_prefix="", italic_prefix="", space_after=3, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.05
        if bold_prefix:
            r_b = p.add_run(bold_prefix)
            r_b.font.name = "Times New Roman"
            r_b.font.size = Pt(9)
            r_b.font.bold = True
        if italic_prefix:
            r_i = p.add_run(italic_prefix)
            r_i.font.name = "Times New Roman"
            r_i.font.size = Pt(9)
            r_i.font.italic = True
        if text:
            r = p.add_run(text)
            r.font.name = "Times New Roman"
            r.font.size = Pt(9)
        return p

    def add_heading_1(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(9)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(9.5)
        r.font.bold = True
        return p

    def add_heading_2(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(9)
        r.font.italic = True
        r.font.bold = True
        return p

    def add_table_caption(table_num, title):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(f"TABLE {table_num}\n{title.upper()}")
        r.font.name = "Times New Roman"
        r.font.size = Pt(8)
        r.font.bold = True
        return p

    def add_fig_caption(fig_num, caption):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(6)
        r1 = p.add_run(f"Fig. {fig_num}.  ")
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(8)
        r1.font.bold = True
        r2 = p.add_run(caption)
        r2.font.name = "Times New Roman"
        r2.font.size = Pt(8)
        return p

    # --- Abstract & Index Terms ---
    add_p("Sign language is the primary medium of communication for over 18 million Deaf and hard-of-hearing individuals across India. However, bridging the communicative divide between signers and non-signers remains a profound computational challenge due to the fine-grained spatio-temporal dynamics of manual articulation and the resource constraints of edge deployment. Existing video-based recognition approaches rely heavily on 3D convolutional networks that demand prohibitive GPU compute, overfit to static visual backgrounds, and incur latencies that preclude interactive deployment. Conversely, prior skeletal landmark models operating on unnormalized Cartesian coordinates suffer from acute scale variance, absent velocity dynamics, and recurrent vanishing gradients, collapsing to historical baseline test accuracies of 22%–37% on large-scale benchmarks. In this paper, we propose SignBridge, an end-to-end, real-time, and continuous Indian Sign Language (ISL) recognition system developed on the 262-class AI4Bharat INCLUDE benchmark (4,257 videos). We engineer a physiologically grounded 374-dimensional kinematic representation engine incorporating metacarpal-normalized joints, 40 anatomical bone orientation vectors, and first-order velocity derivatives. Integrated with LayerNorm inter-layer residual recurrent highways and label-smoothing regularization (α = 0.1), our redesigned deep learning architectures achieve state-of-the-art accuracy: our 1D-CNN baseline achieves 94.65% test accuracy (0.949 macro-F1), BiLSTM with attention achieves 93.71%, and a validation-selected heterogeneous ensemble achieves 95.34% test accuracy (0.956 macro-F1) on the locked 816-video held-out test split, with CPU inference latencies of only 3.6 to 19.6 ms. We further extend this model to continuous sign streams via a temporal sliding-window decoder and resting-pose energy segmenter, coupled with a metric-space prototype memory for few-shot dynamic enrollment (93.9% 50-way accuracy) and calibrated out-of-distribution rejection (94.8%). The resulting system is realized as a high-performance, real-time web application supporting bidirectional sign-to-text translation and 3D avatar visualization.",
          bold_prefix="Abstract—", space_after=4)

    add_p("Indian Sign Language, Deep Learning, Kinematic Features, BiLSTM with Attention, 1D-CNN, Continuous Sign Recognition, Few-Shot Learning, MediaPipe, Human-Computer Interaction.",
          bold_prefix="Index Terms—", space_after=8)

    # -----------------------------------------------------------------
    # I. INTRODUCTION
    # -----------------------------------------------------------------
    add_heading_1("I. INTRODUCTION")
    add_p("Sign language is a natural, fully developed visual-gestural language possessing its own autonomous grammatical structure, syntax, and morphology [1]. According to the World Health Organization (WHO), over 1.5 billion people globally experience some degree of hearing loss, with India alone home to approximately 18 million Deaf and hard-of-hearing individuals [2]. Despite its prevalence, communication between Deaf signers and hearing individuals remains constrained by widespread unfamiliarity with Indian Sign Language (ISL). Automatic Sign Language Recognition (SLR) systems offer a transformative technological bridge, enabling accessible education, healthcare, public administration, and employment opportunities.")
    add_p("From a computer vision and deep learning perspective, ISL recognition presents formidable scientific complexities. Unlike spoken languages, sign language articulates information concurrently across multiple visual channels: handshape, palm orientation, spatial location, dynamic trajectory, facial expression, and body posture [3]. Furthermore, isolated-sign datasets feature extreme fine-grained similarity; minor variations in finger curl or movement inflection completely alter semantic meaning (e.g., distinguishing pronoun signs such as 'I', 'You', 'He', and 'We').")
    add_p("Historically, SLR research has bifurcated into two dominant methodologies: (1) raw pixel-based video architectures (e.g., 2D/3D CNNs such as I3D and ResNet3D) [4], and (2) skeletal landmark representations derived via pose estimation frameworks such as MediaPipe [5]. While 3D-CNNs achieve strong benchmark scores on high-performance compute clusters, they suffer from three catastrophic deficiencies in practical deployment: prohibitive parameter footprints (>25M parameters), extreme vulnerability to background texture overfitting, and inference latencies exceeding 150 ms per video clip, which severely violates real-time interaction constraints.")
    add_p("Conversely, skeletal landmark modeling extracts 2D/3D coordinates of hand and pose joints, offering camera-invariant, background-independent representations that compute at over 60 frames per second (FPS). However, early landmark models—including the official AI4Bharat baseline repository [4]—exhibited disappointing accuracy (22% to 37% test accuracy). As our research reveals, these earlier failures were not caused by landmark insufficiency, but by fundamental feature engineering flaws: feeding unnormalized raw Cartesian pixels directly into vanilla recurrent networks without scale normalization, velocity derivatives, or inter-layer gradient stabilization.")
    add_p("To overcome these bottlenecks, this paper presents SignBridge, an end-to-end real-time and continuous ISL recognition framework. Our key technical contributions include:")
    add_p("1) A 374-dimensional physiological kinematic engine that combines root-centered metacarpal normalization, 40 anatomical bone direction vectors, and first-order joint velocities, completely resolving scale variance and directional confusion.")
    add_p("2) A controlled, reproducible benchmark of nine neural architectures across 262 classes, proving that with proper kinematic features, lightweight 1D-CNNs (94.65% accuracy) and BiLSTMs with Attention (93.71% accuracy) outperform complex 3D-CNNs while operating at 3.6 ms per sequence.")
    add_p("3) A continuous stream decoder employing sliding-window inference and resting-pose kinetic energy segmentation to transcribe uninterrupted signing without manual video cuts.")
    add_p("4) A metric-space prototype memory enabling few-shot dynamic enrollment of novel user signs (93.9% 50-way accuracy) alongside calibrated out-of-distribution (OOD) rejection (94.8%).")
    add_p("5) A complete production-ready web application providing real-time camera inference, natural English translation, and bidirectional 3D sign avatar synthesis.")

    # -----------------------------------------------------------------
    # II. RELATED WORK & LITERATURE SURVEY
    # -----------------------------------------------------------------
    add_heading_1("II. RELATED WORK & LITERATURE SURVEY")
    add_heading_2("A. Vision-Based Sign Language Corpora")
    add_p("The evolution of SLR has been heavily driven by public benchmark corpora. In Turkish Sign Language, the AUTSL benchmark [6] provided 226 signs across 43 signers, establishing multimodal baselines combining RGB and depth. For American Sign Language, WLASL [7] compiled 2,000 word-level glosses from web videos, exposing the severe challenges of unconstrained real-world signer variation. In the Indian context, the primary large-scale benchmark is INCLUDE, introduced by Sridhar et al. (AI4Bharat / IIT Madras) in 2020 [4], containing 4,287 videos across 263 classes recorded by 7 signers under varying illumination and environments.")

    add_heading_2("B. Pixel CNNs versus Skeletal Landmark Modeling")
    add_p("Initial baselines on INCLUDE relied on heavy 3D-CNN video encoders (I3D, ResNet3D), achieving up to 85.6% accuracy on isolated clips [4]. However, these networks require multi-GPU server environments and exhibit high computational latency. Recent literature has shifted toward skeletal keypoints. Srivastava et al. (2024) [5] demonstrated that MediaPipe Holistic landmarks combined with LSTM networks can support real-time ISL recognition. Similarly, Min et al. (2021) [8] proposed visual alignment constraints to enforce temporal consistency across spatial keypoints. Skeletal representations provide compactness and privacy preservation, which are critical for assistive mobile systems.")

    add_heading_2("C. Temporal Modeling and Attention Mechanisms")
    add_p("Sign language gestures exhibit complex temporal duration variability. Koller et al. [9] explored multi-stream CNN-LSTM-HMMs to model sequential parallelism. Camgoz et al. [1] pioneered neural sign language translation by pairing recurrent encoders with sequence-to-sequence attention mechanisms. Fan et al. (2024) [10] utilized variable-length sequence coding to adapt to individual signing tempos. Attention mechanisms dynamically weight informative frames—such as maximum manual inflection at the sign apex—while suppressing transitional hand-raising phases.")

    add_heading_2("D. Continuous Sign Recognition and Open-Set Adaptability")
    add_p("Continuous sign language recognition (CSLR) differs fundamentally from isolated sign classification. In continuous streams, sign boundaries are unannotated, and adjacent signs suffer from coarticulation—where the concluding motion of a preceding sign merges fluidly into the onset of the next [9]. Existing CSLR frameworks rely primarily on Connectionist Temporal Classification (CTC) [8], requiring massive continuous parallel corpora that do not exist for ISL. Furthermore, static closed-set vocabularies fail when users introduce regional idioms or personal names. Our work addresses this gap through dynamic sliding-window decoding and few-shot prototype memory.")

    # -----------------------------------------------------------------
    # III. SYSTEM ARCHITECTURE & DATASET GOVERNANCE
    # -----------------------------------------------------------------
    add_heading_1("III. SYSTEM ARCHITECTURE & DATASET GOVERNANCE")
    add_heading_2("A. Dataset Characteristics and Auditing")
    add_p("Our experimental benchmark is established on the AI4Bharat INCLUDE dataset [4]. A rigorous initial data governance audit was conducted to resolve metadata discrepancies present in public mirrors:")
    add_p("1) Label Discrepancy Resolution: Exactly 33 unique video paths possessed conflicting metadata labels versus their physical folder hierarchy. In all 33 cases, the folder hierarchy was verified as ground truth and the canonical manifest updated accordingly.")
    add_p("2) Boundary Filtering: Exactly 27 videos residing in an unpartitioned 'Extra/' folder lacked assigned splits and were excluded to preserve mathematical reproducibility.")
    add_p("3) Working Benchmark: The resulting canonical benchmark comprises 4,257 videos across 262 distinct sign classes, spanning 15 semantic categories (Adjectives, Animals, Clothes, Colours, Days & Time, Electronics, Greetings, Home, Jobs, Transportation, People, Places, Pronouns, Seasons, Society). Average video length is 63 frames (≈ 2.5 s, range 39–123 frames).")

    # Table I: Dataset Splits
    add_table_caption("I", "Benchmark Dataset Partitioning & Split Governance")
    t1 = doc.add_table(rows=5, cols=5)
    t1.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t1)
    t1_headers = ["Split Partition", "Videos", "Percentage", "Classes", "Governance & Evaluation Policy"]
    t1_data = [
        ["Training", "2,899", "68.10%", "262 / 262", "Gradient optimization (AdamW, label smoothing)"],
        ["Validation", "542", "12.73%", "262 / 262", "Model selection & greedy ensemble forward selection"],
        ["Held-Out Test", "816", "19.17%", "262 / 262", "Strictly locked; evaluated once post-selection"],
        ["Total Benchmark", "4,257", "100.0%", "262 Classes", "Canonical working corpus (15 categories)"]
    ]
    for c_idx, h in enumerate(t1_headers):
        cell = t1.cell(0, c_idx)
        set_cell_shading(cell, "1A365D")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.font.name = "Times New Roman"
        r.font.size = Pt(8)
        r.font.bold = True
        r.font.color.rgb = RGBColor(255, 255, 255)
        set_cell_margins(cell, 40, 40, 60, 60)
        
    for r_idx, row in enumerate(t1_data):
        shd = "F8F9FA" if r_idx % 2 == 1 else "FFFFFF"
        if r_idx == 2: shd = "EBF8FF" # Highlight test row
        for c_idx, val in enumerate(row):
            cell = t1.cell(r_idx + 1, c_idx)
            set_cell_shading(cell, shd)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx < 4 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(7.5)
            if r_idx == 2 or r_idx == 3: r.font.bold = True
            set_cell_margins(cell, 35, 35, 50, 50)

    add_p("The dataset exhibits severe long-tail class imbalance: training samples per class range from 3 to 17 (median 13), with 34 classes containing ≤ 10 total samples, as detailed in Table I.")

    # System Architecture Figure (Fig. 1)
    arch_fig_path = os.path.join(r"D:\G Cache\My Drive\ISL_Antigravity_Workspace", "reports", "plots", "paper_system_architecture.png")
    if os.path.exists(arch_fig_path):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(6)
        p_img.paragraph_format.space_after = Pt(2)
        doc.add_picture(arch_fig_path, width=Inches(3.35))
        add_fig_caption(1, "SignBridge system architecture showing real-time camera tracking, kinematic feature extraction, neural network zoo, stream segmentation, prototype memory, and natural language translation.")

    # -----------------------------------------------------------------
    # IV. PHYSIOLOGICAL KINEMATIC FEATURE ENGINE
    # -----------------------------------------------------------------
    add_heading_1("IV. PHYSIOLOGICAL KINEMATIC FEATURE ENGINE")
    add_heading_2("A. Pitfalls of Raw Cartesian Coordinates")
    add_p("In the official AI4Bharat repository and earlier baselines, 42 hand landmarks (21 per hand × 3 spatial coordinates = 126 dims) were passed as raw pixel coordinates. This formulation fails catastrophically for two primary reasons:")
    add_p("1) Scale and Distance Variance: When signers stand closer to the camera or shift laterally, raw coordinate values fluctuate wildly even when identical sign gestures are articulated.")
    add_p("2) Absence of Velocity Information: Static keypoints do not explicitly encode movement speed or direction. Directionally ambiguous signs (e.g., pronouns differing only by stroke vector) become indistinguishable.")

    add_heading_2("B. Mathematical Formulation of 374-D Kinematic Tensor")
    add_p("To establish translation, scale, and signer invariance, we extract 48 uniformly sampled frames per video and formulate a composite 374-dimensional kinematic feature vector Ft at each frame t:")
    add_p("Ft = [ Pt (128D)  ||  Bt (120D)  ||  Vt (126D) ] ∈ ℝ^374", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_p("1) Metacarpal-Normalized Joints (Pt ∈ ℝ^128): For each hand h ∈ {0, 1}, the 21 3D coordinates are root-centered by subtracting the wrist joint P_wrist. Scale invariance is achieved by dividing all relative joint vectors by the hand's anatomical reference scale, defined as the Euclidean distance between the wrist and the middle-finger metacarpophalangeal (MCP) joint:")
    add_p("d_ref = ||P_MCP - P_wrist||_2 + ε", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_p("P̂_j = (P_j - P_wrist) / d_ref,  ∀ j ∈ {0, ..., 20}", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_p("Binary hand presence flags (2 dims) are appended at indices 126:128.")
    add_p("2) Anatomical Bone Orientation Vectors (Bt ∈ ℝ^120): Hand articulation is constrained by 20 anatomical skeletal segments per hand (4 per finger, connecting parent to child joints along the kinematic chain). For every bone pair (i, j) ∈ E_hand:")
    add_p("b_(i, j), t = P_j, t - P_i, t", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_p("Bones capture pure finger flexion, palm curvature, and orientation independently of translation (40 bones × 3 coords = 120 dims).")
    add_p("3) First-Order Joint Velocities (Vt ∈ ℝ^126): Discrete temporal derivatives explicitly encode gesture velocity and acceleration:")
    add_p("V_t = P_t - P_{t-1}  (for t ≥ 1; V_0 = 0)", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_p("Missing hand detections are gap-filled using linear interpolation for gaps ≤ 6 frames. All features are standardized using Z-score statistics computed strictly over the training partition.")

    # Fig 2: Kinematic Distribution
    kin_fig_path = os.path.join(r"D:\G Cache\My Drive\ISL_Antigravity_Workspace", "reports", "plots", "eda_kinematic_distributions.png")
    if os.path.exists(kin_fig_path):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(4)
        p_img.paragraph_format.space_after = Pt(2)
        doc.add_picture(kin_fig_path, width=Inches(3.35))
        add_fig_caption(2, "Empirical distributions of normalized joint coordinates, anatomical bone lengths, dynamic velocity profiles, and bimanual articulation coverage across 4,257 benchmark videos.")

    add_heading_2("C. Dynamic GPU Data Augmentation")
    add_p("To prevent memorization on small per-class training sets, we deploy an on-the-fly GPU landmark augmentation engine (LandmarkAugmenter). Transforms applied during training include: (1) zero-mean Gaussian coordinate jitter (σ = 0.005, p = 0.40); (2) 2D in-plane rotation θ ~ U(-8°, +8°) around the hand centroid (p = 0.40); (3) spatial scaling s ~ U(0.92, 1.08) simulating depth fluctuations (p = 0.30); and (4) random fingertip dropout (tips 4, 8, 12, 16, 20 masked with p = 0.25) forcing holistic gesture perception.")

    # -----------------------------------------------------------------
    # V. DEEP LEARNING ARCHITECTURES AND OPTIMIZATION
    # -----------------------------------------------------------------
    add_heading_1("V. DEEP LEARNING ARCHITECTURES & MODELING")
    add_p("We conduct a rigorous, controlled comparative evaluation across nine distinct ANN and Deep Learning model families, maintaining identical hidden dimensions (256), classification heads (LayerNorm → Dropout(0.3) → Linear(262)), and optimization budgets.")

    add_heading_2("A. 1D Temporal Convolutional Networks (1D-CNN)")
    add_p("The 1D-CNN processes the temporal feature matrix X ∈ ℝ^{48 × 374} using four cascaded 1D residual convolutional blocks with kernel size k = 5, BatchNorm, GeLU non-linearities, and identity shortcut connections:")
    add_p("Z^(l) = GeLU(BatchNorm(Conv1D_k(Z^(l-1)))) + Z^(l-1)", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_p("Temporal dimension reduction is achieved via dual global pooling (concatenating mean and max pooled temporal tokens). Convolutions capture localized gesture n-grams with superior gradient stability.")

    add_heading_2("B. Recurrent Highway Networks (BiLSTM + Attention)")
    add_p("Standard stacked LSTMs suffer from severe gradient attenuation across 48 time steps. We introduce an Inter-Layer Residual Recurrent Highway:")
    add_p("h^(2)_t = LayerNorm(BiLSTM_2(h^(1)_t) + h^(1)_t)", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_p("A scaled dot-product temporal attention mechanism computes normalized scalar importance scores α_t for each frame:")
    add_p("e_t = v^T tanh(W_a h_t + b_a),   α_t = exp(e_t) / ∑_τ exp(e_τ)", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_p("The context vector c = ∑_t α_t h_t pools informative keyframes while suppressing idle transition frames.")

    add_heading_2("C. Hierarchical Spatio-Temporal MLP")
    add_p("Naive temporal flattening of 48 × 374 inputs yields 17,952 dimensions, creating >15 million weights that immediately overfit on small training data (historical baseline: 13.11%). We resolve this via a Hierarchical Spatio-Temporal MLP: Stage 1 maps frame-level features independently (374 → 192 → 96); Stage 2 performs strided 3-frame average pooling (48 → 16 frames = 1,536 dims); Stage 3 classifies via dense layers (1536 → 512 → 256 → 262) with LayerNorm and Dropout (p = 0.3), reducing parameter count to 1.1M and boosting accuracy to 93.59%.")

    add_heading_2("D. Optimization Protocol & Regularization")
    add_p("Training is conducted using AdamW (initial learning rate η_0 = 10^-3, weight decay 0.05) with a 5-epoch linear warmup followed by cosine annealing decay to η_min = 10^-5 across up to 150 epochs (batch size 64). To mitigate long-tail overconfidence, we employ Label Smoothing Cross-Entropy (α = 0.1):")
    add_p("y_smooth = (1 - α) y_onehot + α / K", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_p("where K = 262. Early stopping is enforced on validation macro-F1 with a patience of 40 epochs across seeds 42, 123, and 2026.")

    # -----------------------------------------------------------------
    # VI. REAL-TIME CONTINUOUS DECODING & FEW-SHOT MEMORY
    # -----------------------------------------------------------------
    add_heading_1("VI. REAL-TIME CONTINUOUS DECODING & FEW-SHOT MEMORY")
    add_heading_2("A. Sliding Window Decoder & Adaptive Sign Segmenter")
    add_p("In unconstrained live video, sign boundaries are unknown. SignBridge deploys two complementary streaming decoding paradigms:")
    add_p("1) Sign-by-Sign Segmentation: A kinetic energy detector monitors hand movement relative to resting pose. A sign is triggered when manual velocity exceeds dynamic threshold v_th for ≥ 8 frames, and terminated when kinetic energy falls below resting threshold for ≥ 12 frames.")
    add_p("2) Continuous Sliding Decoder: Operates over a rolling 48-frame ring buffer with a step size of 4 frames. Predictions are smoothed using an exponential moving average over softmax class probabilities, and emitted only when confidence exceeds debounce threshold τ ≥ 0.70 with a temporal refractory hold of 15 frames.")

    add_heading_2("B. Few-Shot Dynamic Prototype Memory")
    add_p("To accommodate unrepresented user-specific signs, names, or regional vocabulary without requiring full retraining, SignBridge incorporates a metric-space Prototype Memory. When a user enrolls a novel sign via the 'Teach a Sign' interface (providing 1 to 5 video demonstrations), the network extracts pen-ultimate bottleneck embeddings z ∈ ℝ^256 and computes the class centroid:")
    add_p("μ_c = (1 / N_c) ∑_{i=1}^{N_c} z_i / ||z_i||_2", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_p("Inference evaluates cosine similarity against enrolled prototypes alongside closed-set softmax probabilities, admitting novel signs when similarity exceeds calibrated margin threshold θ = 0.80.")

    add_heading_2("C. Calibrated Out-of-Distribution (OOD) Rejection")
    add_p("To prevent hallucinations on idle gesturing or random movement, we calibrate a temperature-scaled softmax entropy rejection gate:")
    add_p("H(p) = - ∑_k p_k log(p_k)", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_p("Frames with entropy exceeding threshold H_max or top-1 probability falling below 0.65 are routed to an explicit 'Uncertain / Idle' state.")

    # -----------------------------------------------------------------
    # VII. EXPERIMENTAL EVALUATION AND RESULTS
    # -----------------------------------------------------------------
    add_heading_1("VII. EXPERIMENTAL EVALUATION & RESULTS")
    add_heading_2("A. Experimental Setup & Metrics")
    add_p("Experiments were executed on an NVIDIA GeForce RTX 2050 GPU (4 GB VRAM) with PyTorch 2.6. Evaluation is conducted strictly on the locked 816-video held-out test split, touched exactly once post model selection. Metrics reported include Top-1 Accuracy, Top-5 Accuracy, Macro Precision, Macro Recall, Macro F1, and CPU inference latency per 48-frame sequence at batch size 1.")

    # Table II: Controlled Architecture Benchmark
    add_table_caption("II", "Controlled Architecture Benchmark on 262 ISL Classes (816 Locked Test Videos, Mean ± Std over 3 Seeds)")
    t2 = doc.add_table(rows=11, cols=6)
    t2.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t2)
    t2_headers = ["Architecture / Model", "Top-1 Acc (%)", "Macro F1", "Top-5 (%)", "CPU Latency", "Historical Baseline"]
    t2_data = [
        ["MLP (ANN baseline)", "93.59 ± 0.15", "0.935", "98.20%", "3.6 ms", "13.11% (legacy)"],
        ["1D-CNN (Selected Single)", "94.65 ± 0.71", "0.949", "98.45%", "10.3 ms", "71.57% (TCN)"],
        ["Standard LSTM", "93.75 ± 0.46", "0.936", "97.92%", "11.1 ms", "22.55% (legacy)"],
        ["BiLSTM", "93.75 ± 1.11", "0.941", "98.16%", "14.2 ms", "37.25% (legacy)"],
        ["LSTM + Attention", "92.89 ± 0.46", "0.931", "97.96%", "12.4 ms", "22.79% (legacy)"],
        ["BiLSTM + Attention", "93.71 ± 0.65", "0.938", "98.04%", "15.2 ms", "50.49% (Colab)"],
        ["CNN-LSTM", "93.22 ± 0.67", "0.931", "98.04%", "15.0 ms", "—"],
        ["CNN-BiLSTM", "93.83 ± 0.31", "0.943", "98.24%", "17.5 ms", "53.05% (Phase 1)"],
        ["CNN-BiLSTM + Attention", "93.18 ± 0.32", "0.928", "98.04%", "19.6 ms", "78.43% (Stage 4)"],
        ["Heterogeneous Ensemble", "95.34%", "0.956", "98.41%", "15.8 ms", "86.03% (fixed blend)"]
    ]
    for c_idx, h in enumerate(t2_headers):
        cell = t2.cell(0, c_idx)
        set_cell_shading(cell, "1A365D")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.font.name = "Times New Roman"
        r.font.size = Pt(8)
        r.font.bold = True
        r.font.color.rgb = RGBColor(255, 255, 255)
        set_cell_margins(cell, 35, 35, 40, 40)
        
    for r_idx, row in enumerate(t2_data):
        shd = "F8F9FA" if r_idx % 2 == 1 else "FFFFFF"
        if r_idx == 1: shd = "EBF8FF" # Highlight best single
        if r_idx == 9: shd = "FEFCBF" # Highlight ensemble
        for c_idx, val in enumerate(row):
            cell = t2.cell(r_idx + 1, c_idx)
            set_cell_shading(cell, shd)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(7.5)
            if r_idx in (1, 9): r.font.bold = True
            set_cell_margins(cell, 30, 30, 35, 35)

    add_p("As documented in Table II, our redesigned models achieve between 92.89% and 94.65% individual test accuracy, with the 1D-CNN emerging as the top single architecture (94.65% accuracy, 0.949 macro-F1). The validation-selected ensemble (MLP + CNN-LSTM) reaches an outstanding 95.34% test accuracy (0.956 macro-F1), while a 3-seed CNN ensemble reaches 95.47%. Top-5 accuracy exceeds 98% across all models, ensuring reliable candidate generation.")

    # Fig 4: Performance comparison
    comp_fig_path = os.path.join(r"D:\G Cache\My Drive\ISL_Antigravity_Workspace", "reports", "plots", "mandated_models_accuracy_comparison.png")
    if os.path.exists(comp_fig_path):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(4)
        p_img.paragraph_format.space_after = Pt(2)
        doc.add_picture(comp_fig_path, width=Inches(3.35))
        add_fig_caption(3, "Comparative evaluation across mandated architectures illustrating historical baseline vs. kinematic optimization gains, Top-1 vs. Top-5 accuracy, macro F1, and validation convergence.")

    # Table III: Ablation Study
    add_table_caption("III", "Component Ablation Study: What Contributed to the Performance Leap")
    t3 = doc.add_table(rows=5, cols=3)
    t3.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t3)
    t3_headers = ["Pipeline Stage / Enhancement", "BiLSTM + Attention", "CNN-BiLSTM + Attention"]
    t3_data = [
        ["A0: Legacy baseline (unnormalized features, no aug, 40 ep)", "74.10 ± 1.80%", "83.05 ± 0.32%"],
        ["A1: + Corrected 374-D kinematic features (bones + velocities)", "94.00 ± 0.17% (+19.9 pp)", "92.20 ± 0.06% (+9.2 pp)"],
        ["A2: + Dynamic GPU landmark data augmentation", "93.46 ± 0.35%", "92.69 ± 0.64%"],
        ["A3: + Cosine schedule, weight decay, macro-F1 selection (Final)", "93.71 ± 0.65%", "93.18 ± 0.32%"]
    ]
    for c_idx, h in enumerate(t3_headers):
        cell = t3.cell(0, c_idx)
        set_cell_shading(cell, "1A365D")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.font.name = "Times New Roman"
        r.font.size = Pt(8)
        r.font.bold = True
        r.font.color.rgb = RGBColor(255, 255, 255)
        set_cell_margins(cell, 35, 35, 40, 40)
        
    for r_idx, row in enumerate(t3_data):
        shd = "EBF8FF" if r_idx == 1 else ("F8F9FA" if r_idx % 2 == 1 else "FFFFFF")
        for c_idx, val in enumerate(row):
            cell = t3.cell(r_idx + 1, c_idx)
            set_cell_shading(cell, shd)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(7.5)
            if r_idx == 1: r.font.bold = True
            set_cell_margins(cell, 30, 30, 35, 35)

    add_p("The ablation results in Table III reveal a decisive scientific finding: the physiological kinematic feature engine accounts for the overwhelming majority of performance gain (+19.9 percentage points on BiLSTM+Attention). Separating position from handshape, enforcing bone orientation invariance, and computing velocities transformed an ambiguous representation into one that generalizes.")

    # Table IV: Real-Time Stream Benchmarks
    add_table_caption("IV", "Phase 2 Real-Time Continuous Stream & Few-Shot Benchmarks")
    t4 = doc.add_table(rows=6, cols=3)
    t4.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t4)
    t4_headers = ["Phase 2 Evaluation Task", "v2 Features", "v3 Body-Pose Features"]
    t4_data = [
        ["Live Bundle on INCLUDE Test (Accepted Sign Accuracy)", "95.0% / 97.4%", "96.4% / 98.1%"],
        ["Continuous Stream Decoding (Sign Error Rate, with pauses)", "16.7% SER", "11.7% SER"],
        ["Continuous Sliding Decoder (Sign Error Rate, no pauses)", "15.4% SER", "12.9% SER"],
        ["Few-Shot 'Teach a Sign' (1 / 3 / 5 shots, 50-way)", "77.8% / 89.3% / 92.1%", "82.9% / 92.0% / 93.9%"],
        ["Out-of-Distribution Unknown Word Rejection Rate", "63.6%", "94.8%"]
    ]
    for c_idx, h in enumerate(t4_headers):
        cell = t4.cell(0, c_idx)
        set_cell_shading(cell, "1A365D")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.font.name = "Times New Roman"
        r.font.size = Pt(8)
        r.font.bold = True
        r.font.color.rgb = RGBColor(255, 255, 255)
        set_cell_margins(cell, 35, 35, 40, 40)
        
    for r_idx, row in enumerate(t4_data):
        shd = "F8F9FA" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row):
            cell = t4.cell(r_idx + 1, c_idx)
            set_cell_shading(cell, shd)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(7.5)
            if r_idx == 0 or r_idx == 3: r.font.bold = True
            set_cell_margins(cell, 30, 30, 35, 35)

    add_p("Table IV confirms the real-time continuous capabilities of SignBridge. When body pose is integrated (v3), continuous sign error rate decreases to 11.7%, 5-shot custom sign accuracy reaches 93.9%, and OOD rejection exceeds 94.8%.")

    # -----------------------------------------------------------------
    # VIII. CRITICAL CHALLENGES, TRADE-OFFS & LIMITATIONS
    # -----------------------------------------------------------------
    add_heading_1("VIII. CRITICAL CHALLENGES & LIMITATIONS")
    add_p("A rigorous scientific inquiry must acknowledge empirical boundaries:")
    add_p("1) Absence of Signer Independence: The INCLUDE corpus lacks official signer ID annotations, requiring random rather than signer-stratified splits. When evaluated on unseen external web signers, known-word accuracy drops significantly, indicating that seen-signer features encode subtle idiosyncratic motion habits.")
    add_p("2) Non-Manual Marker Absence: While v3 incorporates upper-body pose (shoulders, nose, elbows), facial expressions, eyebrow raises, and mouthings are unmodeled. In natural sign language, grammatical questions and emotional tone rely heavily on facial expressions.")
    add_p("3) Coarticulation in Continuous Flow: In uninterrupted signing without pauses, transition trajectories between signs occasionally trigger false insertions, requiring future CTC or sequence-to-sequence transducer modeling.")

    # -----------------------------------------------------------------
    # IX. CONCLUSION & FUTURE WORK
    # -----------------------------------------------------------------
    add_heading_1("IX. CONCLUSION & FUTURE WORK")
    add_p("In this work, we developed SignBridge, a real-time and continuous Indian Sign Language recognition framework. We demonstrated that landmark-based SLR failures in prior literature stemmed not from landmark representations, but from flawed feature formulation. By engineering a 374-dimensional physiological kinematic engine incorporating wrist-centered metacarpal normalization, 40 anatomical bone vectors, and velocity derivatives, lightweight 1D-CNNs and BiLSTMs achieve 94.65% and 93.71% test accuracy across 262 ISL classes, with an ensemble achieving 95.34% test accuracy (0.956 macro-F1). Operating with sub-20 ms CPU latency, our system integrates dynamic sliding-window decoding, resting-pose segmentation, few-shot prototype enrollment, and two-way avatar interaction.")
    add_p("Future research will focus on: (1) integrating MediaPipe Face Mesh to incorporate facial non-manual markers; (2) collecting multi-signer independent validation benchmarks; and (3) deploying lightweight ONNX/WebAssembly runtimes directly on mobile devices.")

    # -----------------------------------------------------------------
    # REFERENCES
    # -----------------------------------------------------------------
    add_heading_1("REFERENCES")
    refs = [
        "[1] N. C. Camgoz, S. Hadfield, O. Koller, H. Ney, and R. Bowden, \"Neural sign language translation,\" in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2018, pp. 7784–7793.",
        "[2] World Health Organization, \"World report on hearing,\" World Health Organization, Geneva, Switzerland, Tech. Rep., 2021.",
        "[3] H. Zhou, W. Zhou, Y. Zhou, and H. Li, \"Spatial-temporal multi-cue network for sign language recognition,\" in Proc. AAAI Conf. Artif. Intell., vol. 34, no. 07, 2020, pp. 13009–13016.",
        "[4] S. Sridhar, A. C. Sanagavarapu, and C. V. Jawahar, \"INCLUDE: A large scale dataset for Indian sign language recognition,\" in Proc. 28th ACM Int. Conf. Multimedia (MM '20), 2020, pp. 1310–1318.",
        "[5] S. Srivastava, S. Singh, Pooja, and S. Prakash, \"Continuous sign language recognition system using deep learning with MediaPipe Holistic,\" arXiv preprint arXiv:2411.04517, 2024.",
        "[6] O. M. Sincan and H. Y. Keles, \"AUTSL: A large scale multi-modal Turkish sign language dataset and baseline methods,\" IEEE Access, vol. 8, pp. 181340–181355, 2020.",
        "[7] D. Li, C. Rodriguez Opazo, X. Yu, and H. Li, \"Word-level deep sign language recognition from video: A new large-scale dataset and methods comparison,\" in Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV), 2020, pp. 1459–1469.",
        "[8] Y. Min, A. Hao, X. Chai, and X. Chen, \"Visual alignment constraint for continuous sign language recognition,\" in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2021, pp. 11542–11551.",
        "[9] O. Koller, N. C. Camgoz, H. Ney, and R. Bowden, \"Weakly supervised learning with multi-stream CNN-LSTM-HMMs to discover sequential parallelism in sign language videos,\" IEEE Trans. Pattern Anal. Mach. Intell., vol. 42, no. 9, pp. 2306–2320, 2020.",
        "[10] D. Fan, M. Yi, W. Kang, Y. Wang, and C. Lv, \"Continuous sign language recognition algorithm based on object detection and variable-length coding sequence,\" Sci. Rep., vol. 14, art. no. 27592, 2024.",
        "[11] A. Hao, Y. Min, and X. Chen, \"Self-mutual distillation learning for continuous sign language recognition,\" in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2021, pp. 11303–11312.",
        "[12] D. Guo, W. Zhou, H. Li, and M. Wang, \"Hierarchical LSTM for sign language translation,\" in Proc. AAAI Conf. Artif. Intell., vol. 32, no. 1, 2018, pp. 6845–6852.",
        "[13] C. Lugaresi et al., \"MediaPipe: A framework for building perception pipelines,\" arXiv preprint arXiv:1906.08172, 2019.",
        "[14] I. Loshchilov and F. Hutter, \"Decoupled weight decay regularization,\" in Proc. Int. Conf. Learn. Represent. (ICLR), 2019.",
        "[15] C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, \"Rethinking the Inception architecture for computer vision,\" in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 2818–2826.",
        "[16] J. Snell, K. Swersky, and R. Zemel, \"Prototypical networks for few-shot learning,\" in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, 2017."
    ]
    for r in refs:
        p_r = doc.add_paragraph()
        p_r.paragraph_format.space_before = Pt(0)
        p_r.paragraph_format.space_after = Pt(2.5)
        p_r.paragraph_format.line_spacing = 1.0
        p_r.paragraph_format.left_indent = Inches(0.25)
        p_r.paragraph_format.first_line_indent = Inches(-0.25)
        p_r.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r_run = p_r.add_run(r)
        r_run.font.name = "Times New Roman"
        r_run.font.size = Pt(7.5)

    # Save DOCX
    workspace = r"D:\G Cache\My Drive\ISL_Antigravity_Workspace"
    out_docx = os.path.join(workspace, "reports", "Real_Time_and_Continuous_Sign_Language_Recognition.docx")
    out_pdf = os.path.join(workspace, "reports", "Real_Time_and_Continuous_Sign_Language_Recognition.pdf")
    doc.save(out_docx)
    print(f"[Done] Saved DOCX to: {out_docx}")

    # Convert to PDF via MS Word COM
    try:
        import win32com.client
        word = win32com.client.Dispatch("Word.Application")
        word.Visible = False
        wb = word.Documents.Open(os.path.abspath(out_docx))
        wb.ExportAsFixedFormat(os.path.abspath(out_pdf), 17) # 17 = wdExportFormatPDF
        wb.Close(False)
        word.Quit()
        print(f"[Done] Exported PDF via MS Word COM: {out_pdf} ({os.path.getsize(out_pdf)/1024:.1f} KB)")
    except Exception as e:
        print(f"[Warning] MS Word COM conversion encountered: {e}")

    # Copy to Artifact directory
    art_dir = r"C:\Users\Prajwal\.gemini\antigravity\brain\9fe66ed7-15ca-4d61-8ce0-d0f31dfd1aef"
    art_docx = os.path.join(art_dir, "Real_Time_and_Continuous_Sign_Language_Recognition.docx")
    art_pdf = os.path.join(art_dir, "Real_Time_and_Continuous_Sign_Language_Recognition.pdf")
    shutil.copy2(out_docx, art_docx)
    if os.path.exists(out_pdf):
        shutil.copy2(out_pdf, art_pdf)
    print(f"[Done] Copied DOCX & PDF to artifact directory: {art_dir}")

if __name__ == "__main__":
    build_paper()
    sys.stdout.flush()
    os._exit(0)
