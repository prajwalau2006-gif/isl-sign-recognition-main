# RESEARCH REFERENCES & LITERATURE CITATIONS
## Indian Sign Language Recognition & Skeletal Deep Learning
**Date:** 2026-11-20 | **Status:** Verified Academic Bibliography

---

## 1. PRIMARY BENCHMARK DATASET

1. **INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition**
   - *Authors:* Advaith Sridhar, Rohith Gandhi Ganesan, Pratyush Kumar, Mitesh M. Khapra
   - *Venue:* Proceedings of the 28th ACM International Conference on Multimedia (ACM MM 2020), pp. 1318–1326
   - *DOI:* [10.1145/3394171.3413528](https://doi.org/10.1145/3394171.3413528)
   - *Significance:* Introduced the 263-class, 15-category INCLUDE dataset of 4,287 videos recorded across 7 signers. Established initial CNN-BiLSTM and XGBoost benchmarks.

2. **OpenHands: Making Sign Language Recognition Accessible with Pose-based Pretrained Models across Languages**
   - *Authors:* Prem Selvaraj, Gokul NC, Pratyush Kumar, Mitesh M. Khapra
   - *Venue:* Findings of the Association for Computational Linguistics (ACL 2022) / arXiv:2110.05877
   - *URL:* [https://arxiv.org/abs/2110.05877](https://arxiv.org/abs/2110.05877)
   - *Significance:* Established SOTA on INCLUDE using pose-based GCNs (SL-GCN: 93.5% top-1 accuracy) and self-supervised pose pretraining across sign languages.

---

## 2. POSE TRANSFORMERS & TEMPORAL DEEP LEARNING

3. **SPOTER: Sign POse-based TransformER for Word-Level Sign Language Recognition**
   - *Authors:* Matyáš Boháček, Marek Hrúz
   - *Venue:* IEEE/CVF Winter Conference on Applications of Computer Vision (WACV Workshops 2022) / arXiv:2210.00893
   - *URL:* [https://arxiv.org/abs/2210.00893](https://arxiv.org/abs/2210.00893)
   - *Significance:* Pioneered lightweight Transformer encoders operating directly on normalized MediaPipe skeletal coordinates, achieving SOTA on WLASL and LSA64.

4. **Continuous Sign Language Recognition System using Deep Learning with MediaPipe Holistic**
   - *Authors:* S. Srivastava, S. Singh, Pooja, S. Prakash
   - *Venue:* arXiv:2411.04517 (2024) / Telecommunication Systems
   - *URL:* [https://arxiv.org/abs/2411.04517](https://arxiv.org/abs/2411.04517)
   - *Significance:* Investigated multi-stream integration of face, body, and hand landmarks for Indian Sign Language recognition using LSTM backbones.

5. **Temporal Convolutional Networks for Action Segmentation and Gesture Recognition**
   - *Authors:* Colin Lea, Michael D. Flynn, Rene Vidal, Austin Reiter, Gregory D. Hager
   - *Venue:* Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR 2017), pp. 156–165
   - *DOI:* [10.1109/CVPR.2017.113](https://doi.org/10.1109/CVPR.2017.113)
   - *Significance:* Foundation for dilated causal 1D convolutions for hierarchical temporal modeling in sequence recognition.

6. **Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition (ST-GCN)**
   - *Authors:* Sijie Yan, Yuanjun Xiong, Dahua Lin
   - *Venue:* Thirty-Second AAAI Conference on Artificial Intelligence (AAAI 2018), pp. 7444–7452
   - *URL:* [https://arxiv.org/abs/1801.07455](https://arxiv.org/abs/1801.07455)
   - *Significance:* Graph convolution paradigm where human joints form graph vertices and natural bones form edges, widely adopted in modern sign language recognition.

---

## 3. COMPUTER VISION & LANDMARK DETECTION

7. **MediaPipe Hands: On-Device Real-Time Hand Tracking**
   - *Authors:* Fan Zhang, Valentin Bazarevsky, Andrey Vakunov, Andrei Tkachenka, George Sung, Chuo-Ling Chang, Matthias Grundmann
   - *Venue:* arXiv:2006.10214 (Google Research, 2020)
   - *URL:* [https://arxiv.org/abs/2006.10214](https://arxiv.org/abs/2006.10214)
   - *Significance:* Real-time 21-joint 3D hand landmark model enabling fast, lightweight pose extraction without massive GPU compute.

8. **BlazePose: On-device Real-time Body Pose Tracking**
   - *Authors:* Valentin Bazarevsky, Ivan Grishchenko, Karthik Raveendran, Tyler Zhu, Fan Zhang, Matthias Grundmann
   - *Venue:* CVPR Workshop on Computer Vision for Augmented and Virtual Reality (2020)
   - *URL:* [https://arxiv.org/abs/2006.10204](https://arxiv.org/abs/2006.10204)
   - *Significance:* 33-keypoint human pose detector running in real time on mobile/edge devices.

---

## 4. ISL BENCHMARK & MULTIMODAL STUDIES

9. **iSign: A Benchmark for Indian Sign Language Processing**
   - *Authors:* Prem Selvaraj et al.
   - *Venue:* Findings of the Association for Computational Linguistics (ACL 2024), pp. 10942–10960
   - *URL:* [https://aclanthology.org/2024.findings-acl.643.pdf](https://aclanthology.org/2024.findings-acl.643.pdf)
   - *Significance:* Comprehensive review and comparison of all modern Indian Sign Language corpora (INCLUDE, ISLVT, CISLR).

10. **AUTSL: A Large Scale Multi-Modal Turkish Sign Language Dataset and Baseline Methods**
    - *Authors:* O. M. Sincan, H. Y. Keles
    - *Venue:* IEEE Access, vol. 8, pp. 181340–181355 (2020)
    - *DOI:* [10.1109/ACCESS.2020.3028072](https://doi.org/10.1109/ACCESS.2020.3028072)
    - *Significance:* Demonstrates the variance between random-split and signer-independent evaluation protocols in sign language recognition.

---
*Compiled for ISL Deep Learning Research Project Documentation*
