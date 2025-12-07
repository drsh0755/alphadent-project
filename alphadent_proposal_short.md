# AlphaDent: Automated Dental Pathology Detection
## Computer Vision Final Project Proposal

**Competition**: [Kaggle AlphaDent: Teeth Marking](https://www.kaggle.com/competitions/alpha-dent)  
**Timeline**: 8 weeks | **Evaluation**: mAP@50

---

## 1. Problem Overview

Develop an instance segmentation model to automatically detect and classify 9 dental pathologies from intraoral photographs. This addresses the need for consistent, scalable dental diagnostics to assist healthcare professionals.

**Key Challenges**:
- Pixel-precise segmentation of multiple pathology instances
- Class imbalance across 9 pathology types
- High intra-class variation and inter-class similarity
- Limited dataset size (1,200 training images from 295 patients)

---

## 2. Dataset

**AlphaDent Dataset**:
- **Training**: 1,200+ DSLR images, 295 patients, 9 pathology classes
- **Test**: 135 images with hidden labels
- **Format**: YOLO polygon annotations (normalized coordinates)
- **Quality**: Professionally labeled with instance-level masks

---

## 3. Methodology

### Phase 1: Data Preparation (Weeks 1-2)
- EDA: class distribution, annotation quality, image characteristics
- Augmentation: rotation, flipping, color jittering, Mosaic, CutOut
- 5-fold cross-validation with patient-level splits

### Phase 2: Baseline Model (Weeks 2-4)
- **Architecture**: YOLOv8-seg (proven in AlphaDent paper)
- **Training**: 100 epochs, image sizes 640px & 960px, AdamW optimizer
- **Loss**: CIoU + BCE (classification) + BCE/Dice (mask)

### Phase 3: Optimization (Weeks 4-7)
- Hyperparameter tuning (learning rate, NMS thresholds)
- Focal loss for class imbalance
- Attention mechanisms (CBAM, SE blocks)
- Alternative architectures: Mask R-CNN comparison

### Phase 4: Ensemble (Weeks 7-8)
- Multi-scale predictions (640px, 960px, 1280px)
- Test-time augmentation (TTA)
- Weighted boxes fusion (WBF)
- Confidence threshold optimization per class

---

## 4. Implementation

**Framework**: PyTorch / Ultralytics YOLOv8  
**Key Libraries**: Albumentations, OpenCV, COCO API  
**Infrastructure**: Kaggle Notebooks, Weights & Biases  
**Validation**: 5-fold CV, patient-level splits, mAP@50 tracking

---

## 5. Goals & Metrics

| Goal | mAP@50 Target |
|------|---------------|
| Minimum Viable | > 0.60 |
| Competitive (Top 25%) | > 0.75 |
| Stretch (Top 10%) | > 0.85 |

**Secondary Metrics**: Per-class AP, inference speed (<500ms/image)

---

## 6. Timeline

| Week | Milestone | Key Deliverable |
|------|-----------|-----------------|
| 1 | Setup & EDA | Dataset analysis notebook |
| 2 | Data Pipeline | Augmentation & dataloaders |
| 3 | Baseline | YOLOv8-seg trained (mAP > 0.40) |
| 4 | Optimization | Improved baseline (mAP > 0.55) |
| 5 | Advanced Techniques | Focal loss, attention blocks |
| 6 | Alternatives | Mask R-CNN comparison |
| 7 | Ensemble | Multi-model fusion (mAP > 0.70) |
| 8 | Final | Documentation & presentation |

---

## 7. Risks & Mitigation

| Risk | Mitigation |
|------|------------|
| Small dataset → overfitting | Aggressive augmentation, transfer learning |
| Class imbalance | Focal loss, oversampling |
| GPU limitations | Use Kaggle notebooks (30h/week) |
| Time constraints | Prioritize core features, flexible scope |

---

## 8. Deliverables

1. **Code Repository** (GitHub):
   - Training/inference scripts
   - Data preprocessing pipeline
   - Model weights
   
2. **Documentation**:
   - EDA notebook
   - Training & evaluation notebooks
   - Technical report (PDF)
   
3. **Presentation**: 10-15 min slides

4. **Kaggle Submission**: Competition entry with mAP@50 score

---

## 9. Project Structure

```
alphadent-project/
├── data/                  # Dataset & splits
├── notebooks/             # EDA, training, inference
├── src/
│   ├── data/             # Dataset, augmentation
│   ├── models/           # YOLOv8, Mask R-CNN
│   ├── training/         # Train & evaluate scripts
│   └── utils/            # Metrics, visualization
├── configs/              # YAML configs
├── weights/              # Model checkpoints
└── submissions/          # Kaggle submissions
```

---

## 10. References

1. Sosnin et al., "AlphaDent: A dataset for automated tooth pathology detection," arXiv:2507.22512, 2025
2. Competition: https://www.kaggle.com/competitions/alpha-dent
3. GitHub: https://github.com/ZFTurbo/AlphaDent
4. He et al., "Mask R-CNN," ICCV 2017
5. Ultralytics YOLOv8 Documentation

---

**Ethics Note**: This is an academic project. Clinical deployment would require regulatory approval, validation studies, and ongoing monitoring. All patient data is anonymized.

---

## Expected Outcomes

- Functional instance segmentation model for dental pathologies
- Competitive performance (mAP@50 > 0.75)
- Hands-on experience with medical image analysis
- Portfolio-quality ML project demonstrating full pipeline
- Understanding of state-of-the-art segmentation techniques
