# Continual Self-Supervised Learning with Distillation (CaSSLe-inspired)

## Overview
This project explores continual self-supervised learning using MAE and RotNet backbones.  
The focus is on **knowledge distillation** to reduce forgetting and improve stability across tasks.  

Datasets: CIFAR-100, ImageNet subsets  
Models: RotNet, MAE  
Pretraining: None / ImageNet / Places  

## Acknowledgment
This project is inspired by **Self-Supervised Models are Continual Learners**.  
The core idea of using self-distillation to mitigate catastrophic forgetting motivated this work.

Method reference:  
[Self-Supervised Models are Continual Learners](https://arxiv.org/pdf/2112.04215)


## Pipeline

**MAE**  
<img src="MAE_pipeline.PNG" alt="MAE" width="600">

**RotNet**  
<img src="RotNet_Pipeline.PNG" alt="RotNet" width="600">

## Method
- Train MAE and RotNet models on continual learning tasks  
- Compare **distillation vs no distillation**  
- Evaluate using **average accuracy** and **forgetting metrics**  
- Analyze the effect of pretraining (ImageNet / Places)  

## Setup (RotNet on ImageNet-100)

- **Tasks:** ImageNet-100 split into 10 sequential tasks of 10 classes each (fixed class order, listed in the notebook).
- **Self-supervised objective:** RotNet, i.e. predict which of 4 rotations (0°, 90°, 180°, 270°) was applied. Each image yields 4 rotated views.
- **Backbone:** ResNet-18 initialised from torchvision's ImageNet weights, with a small MLP rotation head.
- **CaSSLe distillation:** the encoder from the previous task is frozen as a teacher. A trainable predictor `g` (MLP 512 → 1024 → 512 → 512, BatchNorm, Dropout) maps the current features to the teacher's features, with loss `1 − cos(g(f_t(x)), f_{t−1}(x))`, weight λ = 1.
- **Training:** AdamW (head and predictor lr 1e-4, backbone 1e-5, weight decay 0.01), cosine schedule, batch of 16 images × 4 rotations, 224×224 inputs, mixed precision, seed 42, at most 50 epochs per task with early stopping on training loss (patience 1). In practice tasks stop after 10–16 epochs.


## Evaluation protocol

After each task the backbone is frozen and features are extracted for every task seen so far. A small MLP head (Linear–ReLU–Dropout–Linear, 15 epochs) is trained **per task** on that task's 10 classes and evaluated on the ImageNet-100 validation images of those classes (500 per task). The reference point is a randomly initialised ResNet-18 evaluated the same way.

Metrics follow the continual-learning convention:

- **Average accuracy (A):** mean final accuracy over all 10 tasks
- **Forgetting (F):** mean drop from each task's best accuracy to its final accuracy
- **Backward transfer (BT):** mean change in old-task accuracy after learning a new task


### Results

**Accuracy Comparison**  
<img src="Accuracy.png" alt="Accuracy" width="600">

**Forgetting Comparison**  
<img src="Forgetting.png" alt="Forgetting" width="600">
## Key Observations
The experiments highlight that RotNet is a highly promising SSL backbone for continual learning. On CIFAR-100, it shows very low forgetting even without distillation, and on ImageNet-100, CASSEL distillation further improves stability. MAE, while benefiting from distillation, is more prone to forgetting due to its transformer-based architecture. These results suggest that simpler CNN-based SSL models can be highly effective for continual learning, providing a strong baseline and lower computational requirements than transformer-based models. 


