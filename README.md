# GPS: Geometry-aware and Peripheral-background Synergy for Cross-Domain Few-Shot Medical Image Segmentation


## 🗒️Abstract
Few-shot medical image segmentation (FSMIS) aims to generalize to novel classes with minimal annotations, yet its effectiveness is severely hindered by the challenge of domain shift, where substantial inter-domain discrepancies (e.g., MRI to CT) often lead to significant performance degradation. Current cross-domain FSMIS methods primarily rely on volatile appearance-based features or computationally expensive graph-matching, failing to capture stable anatomical representations. In this paper, we observe a crucial yet under-explored phenomenon: while domain-specific textures vary drastically, the geometric topology of organs and their surrounding peripheral-background distributions remain remarkably consistent across divergent domains. Based on this insight, we propose a novel framework termed Geometry-aware and Peripheral-background Synergy (GPS) for cross-domain FSMIS. GPS leverages these stable invariants as "Anatomical Anchors" to steer the model beyond domain-sensitive biases. Specifically, GPS consists of three synergistic modules: (1) a Geometry-Aware Injector module (GAI) that modulates feature responses based on geometric shape priors to distill domain-invariant representations; (2) a Peripheral-aware Prototype Mining (PPM) module that constructs multi-prototypes for both the target organ and its surrounding tissues; and (3) a Prototype Synergy Refinement (PSR) module that exploits foreground-background complementarity for fine-grained segmentation. Extensive experiments on two popular medical image benchmarks demonstrate that our GPS significantly outperforms state-of-the-art methods, exhibiting superior generalization across diverse domains.



## 💡Motivation
<!-- 这是一张图片，ocr 内容为： -->
![](https://cdn.nlark.com/yuque/0/2026/png/35053082/1783408198456-a0916c76-a51d-4fb2-b808-0e988c9af13c.png)

We observe that even in cross-domain scenarios (e.g., CT to MRI) involving unseen classes, there exists strong anatomical consistency between the support and query sets. Specifically, both the geometric topology of the target organ and the distribution of its surrounding background remain highly stable across domains. This key observation motivates us to leverage these ``cross-domain invariants" as anatomical anchors, guiding the model to transcend volatile texture biases and instead capture intrinsic, domain-agnostic representations.



## 🪄Framework of our GPS
<!-- 这是一张图片，ocr 内容为： -->
![](https://cdn.nlark.com/yuque/0/2026/png/35053082/1783419449819-213de707-43b6-4302-b84f-1d35ed0297f3.png)

## 🚩Quick Start
### Dependencies
Pleas install the following dependencies:

```c
dcm2nii
json5==0.8.5
jupyter==1.0.0
nibabel==2.5.1
numpy==1.24.4
opencv_python==4.11.0.86
Pillow>=8.1.1
sacred==0.8.7
scikit_learn==1.3.2
scikit-image==0.18.3
SimpleITK==2.5.2
torch==2.4.1
torchvision==0.19.1
matplotlib==3.7.5
scipy==1.16.0
```

### Datasets and Pre-processing
1. Download Datasets:
+ Abdomen MRI：[Combined Healthy Abdominal Organ Segmentation dataset](https://chaos.grand-challenge.org/)
+ Abdomen CT：[Multi-Atlas Abdomen Labeling Challenge](https://www.synapse.org/#!Synapse:syn3193805/wiki/218292)
+ <font style="color:rgb(31, 35, 40);">Cardiac LGE and b-SSFP</font>：[Multi-sequence Cardiac MRI Segmentation dataset](https://zmiclab.github.io/zxh/0/mscmrseg19/index.html)
+ <font style="color:rgb(31, 35, 40);">Prostate UCLH and NCI</font>：[Cross-institution Male Pelvic Structures](https://zenodo.org/records/7013610)
2. <font style="color:rgb(31, 35, 40);">Data Pre-processing:</font>
+ <font style="color:rgb(31, 35, 40);">Pre-processing is performed according to </font>[<font style="color:rgb(9, 105, 218);">Ouyang et al.</font>](https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation/tree/2f2a22b74890cb9ad5e56ac234ea02b9f1c7a535)<font style="color:rgb(31, 35, 40);"> and we follow the procedure on their GitHub repository.</font>
3. <font style="color:rgb(31, 35, 40);">Directory Structure: The final data should be stored in the `./data` directory. The structure is as follows:</font>

```python
./data
├── ABD
│   ├── ABDOMEN_CT
│   │   ├── sabs_CT_normalized
│   │   └── supervoxels_5000
│   └── ABDOMEN_MR
│       ├── chaos_MR_T2_normalized
│       └── supervoxels_5000
├── Cardiac
│   ├── bSSFP
│   │   ├── cmr_bssFP_normalized
│   │   └── supervoxels_5000
│   ├── LGE
│   │   ├── cmr_LGE_normalized
│   │   └── supervoxels_5000
├── Prostate
│   ├── NCI
│   │   ├── tcia_p3t_normalized
│   │   └── supervoxels_......
│   └── UCLH
│       ├── biopsy_normalized
│       └── supervoxels_.......

```

<font style="color:rgb(31, 35, 40);"></font>

### <font style="color:rgb(31, 35, 40);">Download ResNet Pre-trained Weights</font>
| resnet50-imagenet | [https://download.pytorch.org/models/resnet50-19c8e357.pth](https://download.pytorch.org/models/resnet50-19c8e357.pth) |
| --- | --- |
| resnet50-coco | [https://download.pytorch.org/models/deeplabv3_resnet50_coco-cd0a2569.pth](https://download.pytorch.org/models/deeplabv3_resnet50_coco-cd0a2569.pth) |
| resnet101-imagenet | [https://download.pytorch.org/models/resnet101-63fe2227.pth](https://download.pytorch.org/models/resnet101-63fe2227.pth) |
| resnet101-coco | [https://download.pytorch.org/models/deeplabv3_resnet101_coco-586e9e4e.pth](https://download.pytorch.org/models/deeplabv3_resnet101_coco-586e9e4e.pth) |


1. <font style="color:rgb(31, 35, 40);">Download the </font>[resnet50-coco](https://download.pytorch.org/models/resnet101-63fe2227.pth) <font style="color:rgb(31, 35, 40);">weights in our pre-trained model.</font>
2. <font style="color:rgb(31, 35, 40);">Create a </font>checkpoint <font style="color:rgb(31, 35, 40);">directory and place the downloaded model inside it. The directory structure should look like this:</font>

```python
\checkpoint
└── deeplabv3_resnet50_coco-cd0a2569.pth
```

### 🔥<font style="color:rgb(31, 35, 40);">Training and Inference</font>
有8个训练任务，分别是:

1. Abdomen CT (train)-> MR(inference)
2. Abdomen MR (train)-> CT(inference)
3. Cardiac LGE(train) -> bSSFP(infernce)
4. Cardiac bSSFP (train) -> LGE(inference)
5. Prostate NCI (train) -> UCLH(inference)
6. Prostate UCLH (train) -> NCI (inference)
7. Abdomen CT (train) -> ISIC2018 (inference)
8. Abdomen CT (train) -> Chest-X-Ray (inference)



<font style="color:rgb(31, 35, 40);">The training and inference commands for each task are listed in the table below:</font>

| | **Task** | **<font style="color:rgb(31, 35, 40);">Training Command</font>** | **<font style="color:rgb(31, 35, 40);">Inference Command</font>** |
| --- | --- | --- | --- |
| 1.  | CT-> MR | ./scripts/train_on_ABDOMEN_CT.sh | ./scripts/test_ABDOMEN_CT2MR.sh |
| 2.  | MR->CT | ./scripts/train_on_ABDOMEN_MR.sh | ./scripts/test_ABDOMEN_MR2CT.sh |
| 3.  | LGE -> bSSFP | ./scripts/train_on_Cardiac_LGE.sh | ./scripts/test_Cardiac_LGE2bssFP.sh |
| 4.  | bSSFP -> LGE | ./scripts/train_on_Cardiac_bSSFP.sh | ./scripts/test_Cardiac_bssFP2LGE.sh |
| 5.  | NCI -> UCLH | ./scripts/train_on_Prostate_NCI.sh | ./scripts/test_Prostate_NCI2UCLH.sh |
| 6.  | UCLH -> NCI | ./scripts/train_on_Prostate_UCLH.sh | ./scripts/test_Prostate_UCLH2NCI.sh |
| 7.  | CT -> Chest-X-Ray | the same as 'CT -> MR' | ./scripts/test_ABDOMEN_CT_Chest.sh |
| 8.  | CT -> ISIC | the same as 'CT -> MR' | ./scripts/test_ABDOMEN_CT_2_ISIC.sh |




<font style="color:rgb(31, 35, 40);">Taking CT->MR as an example:</font>

Training：

```python
./scripts/train_on_ABDOMEN_CT.sh # Ensure the file has execution permissions
```

Inference：

```python
./scripts/test_ABDOMEN_CT2MR.sh
```

## 🌹Acknowledgements
<font style="color:rgb(31, 35, 40);">Our code is built upon the works of </font>[<font style="color:rgb(9, 105, 218);">SSL-ALPNet</font>](https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation)<font style="color:rgb(31, 35, 40);">, </font>[<font style="color:rgb(9, 105, 218);">ADNet</font>](https://github.com/sha168/ADNet)<font style="color:rgb(31, 35, 40);"> and </font>[<font style="color:rgb(9, 105, 218);">QNet</font>](https://github.com/ZJLAB-AMMI/Q-Net)<font style="color:rgb(31, 35, 40);">, we appreciate the authors for their excellent contributions!</font>

