<div align=center>
  
# DrmCRG: Dynamic Resolution Modeling for Enhancing Chest X-ray Report Generation
</div>

This repository contains the PyTorch implementation of '[***DrmCRG: Dynamic Resolution Modeling for Enhancing Chest X-ray Report Generation***]'.


<div align=center>

![Python 3.8](https://img.shields.io/badge/Python-3.8-green.svg?style=plastic)
![PyTorch 2.1](https://img.shields.io/badge/PyTorch-2.1-EE4C2C.svg?style=plastic)
[![LICENSE](https://img.shields.io/github/license/vasgaowei/ts-cam.svg)](LICENSE)
</div>




## 1. Contents
- DrmMRG: Dynamic Resolution Modeling for Enhancing Chest X-ray Report Generation
  - [1. Contents](#1-contents)
  - [2. Todo](#2-todo)
  - [3. Introduction](#3-introduction)
  - [4. Results](#4-results)
  - [5. Code Usage](#5-code-usage)
  - [6. Contacts](#6-contacts)

 
## 2. Todo

- [x] Release training and evaluation code
- [ ] Release demo code
- [ ] Release processed data preparation scripts
- [ ] Release pretrained checkpoints
 
## 3. Introduction

Background and Objective: Region-level image-text alignment is essential to improving the accuracy and clinical relevance of the generated content in medical report generation. Clinicians typically employ a resolution-adaptive visual strategy, focusing on suspicious or critical lesion areas with high resolution while processing background or normal areas at lower resolution. This strategy markedly improves diagnostic efficiency and enhances sensitivity in anomaly detection. However, existing large multimodal models generally rely on fixed-resolution image encoding frameworks and lack adaptive resolution modeling for key regions. This limits their ability to capture critical abnormalities. <br>
Methods: To address this issue, this paper proposes an innovative model called DrmMRG. DrmMRG simulates the clinicians' resolution-adaptive visual attention through dynamic resolution modeling. The random multi-view construction and embedding module constructs multi-scale nested views and aligns them to generate image representations. The fine-grained vision-language alignment and control mechanism employs a report generation decoder integrated with control words to overcome issues in pre-trained models of template-like generation and omission of rare information in medical scenarios. The adaptive multitask referencing mechanism selects resolution combinations based on the specific medical task to focus on critical lesions while suppressing the redundant background. Ultimately, the model generates high-quality reports that accurately capture global structural abnormalities while focusing on lesions in key anatomical regions.<br>
Results: Experimental results demonstrate that DrmMRG achieves improved region-level report generation on Chest ImaGenome, with ROUGE-L and BLEU-4 scores of 0.400 and 0.142 respectively, and its clinical-efficacy F1 exceeds the region-level baseline CLALA-Net. On MIMIC-CXR, its global-report metrics remain comparable to those of mainstream methods.<br>
Conclusions: Our method effectively enhances the representation of key regions and improves semantic consistency.<br>


## 4. Results

<div align="center">
<table border="1" cellspacing="0" cellpadding="6" style="border-collapse: collapse; text-align: center;">
  <thead>
    <tr>
      <th rowspan="2">Datasets</th>
      <th rowspan="2">Methods</th>
      <th rowspan="2">Year</th>
      <th colspan="4">NLG</th>
      <th colspan="3">CE</th>
    </tr>
    <tr>
      <th>BLEU-4</th>
      <th>ROUGE-L</th>
      <th>METEOR</th>
      <th>CIDEr</th>
      <th>Precision</th>
      <th>Recall</th>
      <th>F1-score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>MIMIC-CXR</td>
      <td>Ours-Global-4</td>
      <td>-</td>
      <td>0.112</td>
      <td>0.284</td>
      <td>0.135</td>
      <td>0.113</td>
      <td>0.418</td>
      <td>0.294</td>
      <td>0.349</td>
    </tr>
    <tr>
      <td>Chest-ImaGenome</td>
      <td>Ours-Region-3</td>
      <td>-</td>
      <td><strong>0.142</strong></td>
      <td><strong>0.400</strong></td>
      <td><strong>0.157</strong></td>
      <td><strong>0.151</strong></td>
      <td><strong>0.598</strong></td>
      <td><strong>0.480</strong></td>
      <td><strong>0.531</strong></td>
    </tr>
  </tbody>
</table>
</div>

<div align=center>
<img src="img/result_Q.jpg" width="90%">
</div>

## 5. Code Usage

- [**Environment**](./docs/install.md)

- [**Dataset and Checkpoints**](./docs/data.md)

- [**Training and Evaluation**](./docs/train_and_eval.md)

## 6. Contacts
If you have any question about our work or this repository, please open an issue under this repository .





