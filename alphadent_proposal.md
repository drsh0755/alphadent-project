# AlphaDent: Automated Dental Pathology Detection - Project Proposal

**Computer Vision Final Project**  
**Competition**: [AlphaDent: Teeth Marking (Kaggle)](https://www.kaggle.com/competitions/alpha-dent)  
**Duration**: 8 months remaining  
**Evaluation Metric**: mAP@50 (Mean Average Precision at IoU threshold 0.5)

---

## 1. Executive Summary

This project aims to develop an automated instance segmentation system for detecting and classifying dental pathologies from intraoral photographs. Leveraging the AlphaDent dataset—comprising over 1,200 high-quality DSLR images from 295 patients—we will build a deep learning model capable of identifying 9 distinct tooth pathologies with clinical accuracy. This work addresses a critical need in dental diagnostics, where early and accurate detection directly impacts patient outcomes and treatment planning.

The project will explore state-of-the-art instance segmentation architectures, implement robust data augmentation strategies, and optimize for the competition's mAP@50 metric. Beyond competitive performance, this project will contribute to the growing intersection of AI and healthcare by demonstrating practical applications of computer vision in clinical settings.

---

## 2. Problem Statement and Motivation

### 2.1 The Clinical Challenge

Dental pathologies represent a significant global health concern, affecting billions worldwide. Traditional diagnosis relies heavily on visual inspection by trained professionals, which can be:
- **Subjective**: Prone to inter-observer variability
- **Time-intensive**: Limiting the number of patients that can be screened
- **Expertise-dependent**: Requiring specialized training and experience
- **Inconsistent**: Performance varies with fatigue and workload

### 2.2 The Technical Challenge

This competition presents a computer vision task with several unique challenges:

1. **Instance Segmentation Complexity**: Unlike classification or object detection, instance segmentation requires pixel-precise delineation of each pathology instance
2. **Class Imbalance**: Some pathologies are naturally more prevalent than others
3. **Intra-class Variation**: Pathologies manifest differently across patients, tooth types, and severity levels
4. **Inter-class Similarity**: Certain pathologies may appear visually similar, requiring subtle feature discrimination
5. **Multi-instance Scenarios**: Multiple pathologies can coexist on the same tooth or within the same image

### 2.3 Real-World Impact

Successful automation of dental pathology detection could:
- Enable large-scale screening programs in underserved communities
- Provide decision support systems for general practitioners
- Standardize diagnosis across different healthcare settings
- Reduce diagnostic errors and improve patient outcomes
- Facilitate dental education through automated feedback systems

---

## 3. Dataset Analysis

### 3.1 Dataset Overview

The AlphaDent dataset provides a comprehensive foundation for this project:

- **Training Data**: 1,200+ high-quality DSLR photographs from 295 patients
- **Test Data**: 135 images prepared separately (May 2025) to simulate real-world deployment
- **Annotation Quality**: Carefully marked masks for each pathology instance
- **Format**: YOLO format with normalized polygon coordinates

### 3.2 Class Distribution

The dataset includes 9 dental pathology classes:
1. Class 0: [Specific pathology - to be identified from dataset]
2. Class 1: [Specific pathology - to be identified from dataset]
3. Class 2: [Specific pathology - to be identified from dataset]
4. ...continuing through Class 8

**Action Item**: Conduct exploratory data analysis to:
- Determine exact pathology types for each class
- Analyze class distribution and identify imbalances
- Calculate average instances per image
- Measure annotation quality metrics (mask area distribution, boundary complexity)

### 3.3 Data Characteristics

Key observations requiring attention:
- **Image Quality**: High-resolution DSLR images (specific resolution to be confirmed)
- **Lighting Conditions**: Variable intraoral lighting requiring robust preprocessing
- **Viewing Angles**: Multiple perspectives of the oral cavity
- **Occlusion**: Partial visibility of teeth and pathologies
- **Background Complexity**: Oral cavity presents challenging backgrounds

---

## 4. Proposed Methodology

### 4.1 Technical Approach

Our solution will follow a systematic pipeline:

#### Phase 1: Data Preparation and Augmentation (Weeks 1-2)
- **Exploratory Data Analysis**: Visualize class distributions, annotation statistics, and image characteristics
- **Data Preprocessing**: 
  - Normalize image intensities
  - Handle variable resolutions
  - Color space optimization (RGB, HSV analysis)
- **Data Augmentation Strategy**:
  - Geometric: rotation (±15°), horizontal flip, scaling (0.8-1.2x)
  - Photometric: brightness/contrast adjustment, color jittering
  - Advanced: Mosaic augmentation, MixUp, CutOut
  - Domain-specific: Simulate lighting variations, add realistic noise

#### Phase 2: Baseline Model Development (Weeks 2-4)
- **Architecture Selection**: 
  - Primary: YOLOv8-seg (proven effective in the AlphaDent paper)
  - Alternatives: Mask R-CNN, Cascade Mask R-CNN, SOLOv2
  - Lightweight options: YOLACT, CondInst (for efficiency comparisons)
- **Training Configuration**:
  - Image sizes: 640px and 960px (as per paper recommendations)
  - Optimizer: AdamW with cosine annealing
  - Learning rate: Initial 1e-3 with warm-up
  - Batch size: Adaptive based on GPU memory
  - Epochs: 100+ with early stopping
- **Loss Function**: 
  - Box loss (CIoU)
  - Classification loss (Binary Cross-Entropy)
  - Mask loss (Binary Cross-Entropy with Dice component)

#### Phase 3: Model Optimization (Weeks 4-7)
- **Hyperparameter Tuning**:
  - Grid search over learning rates, weight decay, IoU thresholds
  - Anchor box optimization for tooth pathology dimensions
  - NMS threshold tuning
- **Architecture Modifications**:
  - Attention mechanisms (CBAM, SE blocks)
  - Feature pyramid enhancements
  - Multi-scale training and testing
- **Class Imbalance Handling**:
  - Focal loss implementation
  - Class-weighted sampling
  - Oversampling rare pathologies

#### Phase 4: Ensemble and Post-processing (Weeks 7-8)
- **Model Ensemble**:
  - Multi-scale predictions (640px, 960px, 1280px)
  - Test-time augmentation (TTA)
  - Multiple architecture fusion (YOLOv8 + Mask R-CNN)
- **Post-processing**:
  - Weighted boxes fusion (WBF) for overlapping predictions
  - Confidence threshold optimization per class
  - Polygon simplification to reduce submission size

### 4.2 Implementation Framework

**Primary Tools**:
- **Framework**: PyTorch / Ultralytics YOLOv8
- **Libraries**: 
  - Albumentations (augmentation)
  - OpenCV (image processing)
  - Segmentation-models-pytorch (alternative architectures)
  - COCO API (evaluation metrics)
- **Infrastructure**: 
  - Google Colab Pro / Kaggle Notebooks (GPU access)
  - Weights & Biases (experiment tracking)
  - Git/GitHub (version control)

### 4.3 Evaluation Strategy

**Validation Approach**:
- **K-Fold Cross-Validation**: 5-fold stratified by patient ID to prevent data leakage
- **Patient-level Split**: Ensure images from the same patient don't appear in both train and validation
- **Metric Monitoring**: 
  - Primary: mAP@50 (competition metric)
  - Secondary: mAP@[50:95], per-class AP, inference speed

**Error Analysis**:
- Confusion matrix analysis
- False positive/negative investigation
- Performance stratification by class, image quality, and pathology severity

---

## 5. Expected Challenges and Mitigation Strategies

### 5.1 Technical Challenges

| Challenge | Impact | Mitigation Strategy |
|-----------|--------|---------------------|
| **Small Dataset Size** | Overfitting, poor generalization | - Aggressive data augmentation<br>- Transfer learning from pretrained models<br>- Regularization techniques (dropout, L2) |
| **Class Imbalance** | Poor performance on rare classes | - Focal loss<br>- Oversampling/undersampling<br>- Class-weighted loss functions |
| **Annotation Noise** | Model learns incorrect patterns | - Visual inspection of annotations<br>- Ensemble predictions for robustness |
| **Computational Limits** | Longer training times, limited experiments | - Mixed precision training (FP16)<br>- Gradient accumulation<br>- Efficient architectures |
| **Boundary Precision** | Low IoU scores | - High-resolution training<br>- Edge-aware loss components<br>- Post-processing refinement |

### 5.2 Domain-Specific Challenges

**Intraoral Imaging Variations**:
- **Solution**: Augmentations simulating different lighting, moisture levels, and viewing angles

**Pathology Subjectivity**:
- **Solution**: Focus on clear, unambiguous cases; consult domain literature for diagnostic criteria

**Test Distribution Shift**:
- **Solution**: Robust validation strategy, domain adaptation techniques if needed

---

## 6. Success Metrics and Goals

### 6.1 Quantitative Goals

- **Minimum Viable Performance**: mAP@50 > 0.60
- **Competitive Performance**: mAP@50 > 0.75 (targeting top 25% of leaderboard)
- **Stretch Goal**: mAP@50 > 0.85 (targeting top 10%)

### 6.2 Qualitative Goals

- **Model Interpretability**: Generate attention maps to understand decision-making
- **Clinical Relevance**: Achieve per-class performance suitable for screening applications
- **Efficiency**: Inference time < 500ms per image for real-time feasibility

### 6.3 Learning Objectives

- Master instance segmentation architectures and techniques
- Develop expertise in medical image analysis
- Gain experience with competition-style machine learning
- Build a portfolio-quality project demonstrating end-to-end ML pipeline

---

## 7. Timeline and Milestones

### Week-by-Week Breakdown

| Week | Milestone | Deliverables |
|------|-----------|--------------|
| **1** | Environment Setup & EDA | - Kaggle setup complete<br>- EDA notebook with visualizations<br>- Dataset statistics report |
| **2** | Data Pipeline | - Augmentation pipeline implemented<br>- DataLoader with validation split |
| **3** | Baseline Model | - YOLOv8-seg training code<br>- Initial model trained (mAP > 0.40) |
| **4** | Baseline Optimization | - Hyperparameter tuning<br>- Improved baseline (mAP > 0.55) |
| **5** | Advanced Techniques | - Focal loss implementation<br>- Attention mechanisms tested |
| **6** | Alternative Architectures | - Mask R-CNN implementation<br>- Architecture comparison report |
| **7** | Ensemble Development | - Multi-model ensemble<br>- TTA implementation<br>- Competition submission (mAP > 0.70) |
| **8** | Final Optimization & Report | - Final ensemble tuning<br>- Documentation complete<br>- Final presentation prepared |

---

## 8. Risk Assessment

### High-Risk Items
1. **GPU Access Limitations**: May slow down experimentation
   - *Mitigation*: Use Kaggle notebooks (30h/week GPU), apply for cloud credits
2. **Unforeseen Data Issues**: Annotation errors, format inconsistencies
   - *Mitigation*: Early data validation, maintain data preprocessing flexibility

### Medium-Risk Items
1. **Competitive Baseline**: Other participants may achieve high scores quickly
   - *Mitigation*: Focus on learning and robust methodology over ranking
2. **Time Constraints**: 8-week timeline is aggressive
   - *Mitigation*: Prioritize core features, maintain flexible scope

---

## 9. Ethical Considerations

### 9.1 Data Privacy
- All patient data is anonymized in the AlphaDent dataset
- No attempt will be made to re-identify individuals
- Strict adherence to data usage terms from Kaggle and dataset creators

### 9.2 Clinical Deployment Considerations
While this is an academic project, we acknowledge:
- This model is NOT intended for clinical use without regulatory approval
- Any real-world deployment would require:
  - Clinical validation studies
  - Regulatory approval (FDA, CE marking, etc.)
  - Integration with clinical workflows
  - Ongoing monitoring and model updates

### 9.3 Bias and Fairness
- Monitor model performance across different demographics (if available)
- Be transparent about limitations and potential biases in the dataset
- Avoid overclaiming capabilities in documentation

---

## 10. Deliverables

### 10.1 Code Repository
- **GitHub Repository** with:
  - Well-documented training scripts
  - Inference pipeline
  - Data preprocessing utilities
  - Model weights (if permissible)
  - Requirements.txt and setup instructions

### 10.2 Technical Documentation
- **Jupyter Notebooks**:
  - EDA and data visualization
  - Model training and evaluation
  - Error analysis
  - Final predictions generation
- **README.md**: Project overview, setup, and usage instructions

### 10.3 Final Report
- **Technical Report** (PDF):
  - Methodology details
  - Experimental results
  - Ablation studies
  - Comparison with baseline and state-of-the-art
  - Lessons learned and future work
- **Presentation Slides**: 10-15 minute presentation summarizing the project

### 10.4 Kaggle Submission
- Competition submission with predicted masks
- Public leaderboard score
- Model solution write-up (if top-performing)

---

## 11. References and Resources

### 11.1 Primary References

1. **AlphaDent Dataset Paper**: Sosnin et al., "AlphaDent: A dataset for automated tooth pathology detection," arXiv:2507.22512, 2025.
2. **Competition Link**: https://www.kaggle.com/competitions/alpha-dent
3. **GitHub Repository**: https://github.com/ZFTurbo/AlphaDent

### 11.2 Technical References

**Instance Segmentation Architectures**:
- He et al., "Mask R-CNN," ICCV 2017
- Wang et al., "YOLOv7: Trainable bag-of-freebies," arXiv 2022
- Ultralytics, "YOLOv8 Documentation," 2023

**Medical Image Analysis**:
- Litjens et al., "A survey on deep learning in medical image analysis," Medical Image Analysis, 2017
- Esteva et al., "Dermatologist-level classification of skin cancer with deep neural networks," Nature, 2017

**Dental AI Applications**:
- Chen et al., "A deep learning approach to automatic teeth detection and numbering," Scientific Reports, 2019
- Schwendicke et al., "Deep learning for caries lesion detection in near-infrared light transillumination images," Journal of Dentistry, 2019

### 11.3 Online Resources
- Kaggle Discussion Forum (competition-specific insights)
- Papers with Code (state-of-the-art tracking)
- Ultralytics Documentation (YOLOv8 implementation details)

---

## 12. Conclusion

The AlphaDent teeth marking competition presents an excellent opportunity to apply advanced computer vision techniques to a meaningful real-world problem. By systematically approaching instance segmentation of dental pathologies, this project will not only contribute to competitive machine learning but also advance the broader goal of AI-assisted healthcare.

Through careful dataset analysis, rigorous experimentation with state-of-the-art architectures, and thoughtful evaluation, we aim to develop a robust model that demonstrates both technical excellence and practical applicability. The 8-month competition timeline aligns well with an intensive final project, providing ample opportunity for iterative improvement and deep learning.

Beyond the competition itself, this project will serve as a valuable learning experience in medical image analysis, instance segmentation, and end-to-end machine learning system development—skills increasingly vital in the modern AI landscape.

---

## Appendix A: Preliminary Code Structure

```python
# Proposed project structure
alphadent-project/
├── data/
│   ├── raw/                    # Original competition data
│   ├── processed/              # Preprocessed images
│   └── splits/                 # Train/val/test splits
├── notebooks/
│   ├── 01_eda.ipynb           # Exploratory data analysis
│   ├── 02_baseline.ipynb      # Baseline model
│   ├── 03_experiments.ipynb   # Ablation studies
│   └── 04_inference.ipynb     # Final predictions
├── src/
│   ├── data/
│   │   ├── dataset.py         # Dataset class
│   │   └── augmentation.py    # Augmentation pipeline
│   ├── models/
│   │   ├── yolo.py           # YOLO wrapper
│   │   ├── maskrcnn.py       # Mask R-CNN wrapper
│   │   └── ensemble.py       # Ensemble methods
│   ├── training/
│   │   ├── train.py          # Training script
│   │   └── evaluate.py       # Evaluation utilities
│   └── utils/
│       ├── metrics.py        # mAP calculation
│       └── visualization.py  # Plotting functions
├── configs/
│   ├── baseline.yaml         # Baseline config
│   └── best_model.yaml       # Optimized config
├── weights/                   # Model checkpoints
├── submissions/               # Kaggle submissions
├── requirements.txt
└── README.md
```

---

## Appendix B: Initial Kaggle Submission Format

```python
# Example submission generation code
import pandas as pd
import numpy as np

def generate_submission(predictions, output_path='submission.csv'):
    """
    Convert model predictions to Kaggle submission format
    
    Args:
        predictions: List of dicts with keys:
            - patient_id: str
            - class_id: int (0-8)
            - confidence: float
            - polygon: np.array of shape (N, 2) with normalized coords
    """
    rows = []
    for pred in predictions:
        poly_str = ' '.join([f"{x} {y}" for x, y in pred['polygon']])
        rows.append({
            'patient_id': pred['patient_id'],
            'class_id': pred['class_id'],
            'confidence': pred['confidence'],
            'poly': poly_str
        })
    
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Submission saved to {output_path}")
    print(f"Total predictions: {len(df)}")
    print(f"Unique images: {df['patient_id'].nunique()}")
```

---

**Project Start Date**: [To be determined based on course schedule]  
**Competition Deadline**: 8 months from project start  
**Contact**: [Your name and email]

*This proposal is subject to refinement based on initial exploratory data analysis and feedback from course instructors.*
