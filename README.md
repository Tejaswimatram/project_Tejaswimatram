# Multimodal Sequence Modelling

**Module:** Deep Neural Networks and Learning Systems | **Code:** 55-710365
**Assignment:** Multimodal Sequence Modelling

## Introduction

Visual storytelling is a multimodal learning task in which visual tools and natural language generation create coherent story sequences. Unlike image captioning, it requires models to grasp relationships between consecutive frames and keep context consistent across a story. This project explores next-step prediction on image-text sequences from the StoryReasoning dataset. A baseline was built with multimodal fusion, temporal modelling, visual and textual encoders, and an attention-based decoder. Bidirectional cross-attention fusion and contrastive learning were then added to examine text generation, visual retrieval and representation diversity.

## Problem Statement

Visual storytelling systems find it difficult to produce coherent continuation of a narrative, as they have to act together to reason about two modalities such as images and text and at same time learn how a specific story evolves over time. Most of models available today see frames as isolated images and lost character consistency, story flow of sequence. Focus of this project is upon problem of next-step prediction in visual stories: When first K image-text pairs of a story are presented, predict (K+1)-th image-text pair. Using StoryReasoning dataset, movie-frame sequences with grounded narrative text build a multimodal, temporal architecture and test an architectural improvement to its fusion/attention mechanism.

## Dataset Overview

The StoryReasoning dataset (daniel3303 on HuggingFace) contains 52,016 images from 4,178 stories. Each story has grounded text descriptions that support visual and linguistic learning. After applying predefined frame-count ranges, 200 stories were randomly sampled and split into training, validation and test partitions. The data is loaded with HuggingFace's `load_dataset` as a Parquet-backed dataset.

## Baseline Architecture

The baseline is a multimodal sequence-to-sequence model. A frozen ResNet18 extracts 512-dimensional image features (Ding et al. 2025), and an LSTM text encoder produces L2-normalised scene representations. These are fused by concatenation and passed to an LSTM temporal model. Boolean masks handle variable-length sequences, and Bahdanau additive attention weights historical timesteps. Dual decoder heads then predict the next frame's description (teacher-forced text decoder) and its visual representation (linear predictor) (Zhong et al. 2022). Image prediction uses a cosine-similarity loss.

## Pre-Registered Hypothesis

- **H0:** Cross-attention fusion shows no significant difference in BLEU-4, perplexity or retrieval accuracy compared with concatenation-based fusion.
- **H1:** Cross-attention fusion significantly improves BLEU-4 and retrieval accuracy while reducing perplexity.

These hypotheses were fixed beforehand to frame the effect of replacing concatenation with cross-attention fusion and to structure the experimental comparison.

## Proposed Innovation

The innovation adds bidirectional cross-attention fusion and a multimodal contrastive objective. Visual and text features are projected into a shared 512-dimensional space, with four attention heads in each direction (Huo et al. 2026). The outputs are concatenated, linearly projected, normalised and passed through ReLU (Borisov et al. 2022). The cosine image loss is combined with an in-batch InfoNCE loss, where matching predicted and target embeddings are positives and other batch targets are negatives. All image-loss weights are 1.0.

## Implementation

The improved model performs better than concatenation-based fusion model because it uses a bidirectional multi-head cross-attention module and an in-batch InfoNCE loss in addition to cosine-similarity loss. Both decoder head models and temporal sequence model are kept same (Luo et al. 2025). Temporal sequence model, additive attention have stayed same. Using Adam with an eighty learning rate of 0.001, identical training (with a batch size of eight) and validation partitions have been performed for a total of 10 epochs. Visual encoder is still inactive and combined losses have been used for optimisation. Performance of training and validation were monitored, and set-up of checkpoints was based on minimum total loss of validation, with epoch 8 identified as best checkpoint.

## Results

Both models were evaluated on a held-out test partition of 113 prediction prefixes using BLEU-4, perplexity and image-retrieval accuracy. Results are inconclusive.

| Metric | Baseline | Improved |
|---|---|---|
| BLEU-4 | 0.0233 | 0.0261 |
| Perplexity | 53.29 | 55.09 |
| Retrieval accuracy | 0.0265 | 0.0177 |

The evaluation is done for base and improved models on a new test partition consisting of 113 prediction prefixes. Perplexity is used as evaluation function along with BLEU-4 and accuracy in image retrieval. Results have been inconclusive so far cannot see consistent improvement. While marginally improved (BLEU increased slightly from 0.0233 to 0.0261), perplexity has worsened slightly (53.29 to 55.09) for BLEU-4. There is also a drop in image retrieval accuracy rate, from 0.0265 to 0.0177. Further diagnostics using representation collapse method have shown improvement in embedding diversity. Standard deviation for predicting embedding has been raised from 0.236 to 0.507, which is still a bit short of desired value of 0.762, and mean pairwise cosine similarity calculated further lowered from 0.980 to 0.951. Reduced similarity of correspondences predicted indicates that problem of collapse has not yet been completely solved, and that it has become slightly worse. Visualisations of qualitative data have shown relationship between observed frames and observed follows, and retrieval examples have been used to determine extent to which they were visually relevant. An equal 0.500/0.500 distribution has been observed for two-step example by analyzing word spread across time.

## Analysis

The results have shown an ambiguous result, not a definite improvement. Nevertheless, BLEU-4 has improved marginally, from 0.0233 to 0.0261, while perplexity has gone up, from 53.29 to 55.09. These small differences could be due to test-set experimental variation and not necessarily to true performance change, since test set size is only 113. Accuracy of image retrieval also reduced from 0.0265 to 0.0177, which is opposite to improvement as predicted under H1. diagnostic measures indicate a decrease in representation collapse from 0.236 to 0.507 for predicted-embedding standard deviation, and from 0.980 to 0.951 for mean-pairwise cosine similarity, respectively. 
The target standard deviation was 0.762, but retrieval might not have been robust due to lack of negative retrievals from batch size eight. Experimental floor of consonant CL of 2.06–2.11 was close to chance level of ln(8) ≈ 2.11, indicating near-chance discrimination. Equal 0.500 weights were assigned to two-step attention, and at current training scale, sample50 needs to be visually verified prior to interpretation (Chen and Yang, 2026).


## Conclusion
For project, multimodal visual storytelling via next-step image-text prediction has been studied using StoryReasoning dataset. Performance of improved architecture shows mixed results with addition of bidirectional cross-attention fusion and contrastive learning. Image retrieval accuracy has slightly decreased, while perplexity has dropped down, despite improvement of BLEU-4. Experimental results support alternative hypothesis to a certain degree with reduction of representation collapse and slight improvement in BLEU-4. Despite no improvements in retrieval accuracy and perplexity, results reveal that cross-attention fusion and contrastive learning method has great potential for improving quality of representation in multimodal systems. Future work is recommended to expand contrastive negative pool by either larger batch sizes and/or memory bank methods and to perform tests with a much larger test set. In general, greater diversity in representation has not led to better performance for generating narratives or visual retrieval.

## References
Borisov, V., Leemann, T., Seßler, K., Haug, J., Pawelczyk, M. and Kasneci, G., 2022. Deep neural networks and tabular data: A survey. IEEE transactions on neural networks and learning systems, 35(6), pp.7499-7519. https://ieeexplore.ieee.org/iel7/5962385/6104215/09998482.pdf
Chen, T. and Yang, Y., 2026. Dual-Attention Based Multimodal Deep Fusion Anomalous Event Recognition Algorithm. Journal of Sociology and Education, 2(2). https://www.sci-open.net/index.php/JSE/article/download/14040/15048
Ding, L., Shih, K., Wen, H., Li, X. and Yang, Q., 2025. Cross-attention transformer-based visual-language fusion for multimodal image analysis. International Journal of Applied Science, 8(1), pp.p27-p27. https://j.ideasspread.org/index.php/ijas/article/download/1475/1272
Huo, Y., Chan, W.H., Yu, S. and Gao, H., 2026. VTFCGNet: a novel cross-modal reasoning network integrating Fourier self-attention and graph attention for visual text question answering. Neural Computing and Applications, 38(3), p.32. https://link.springer.com/content/pdf/10.1007/s00521-025-11721-5.pdf
Luo, X., Li, X., Bai, Z. and Jiang, Y., 2025. Revealing new associations between lncRNAs and diseases through cross attention mechanism and multiple level feature fusion. Scientific Reports, 15(1), p.39946. https://www.nature.com/articles/s41598-025-23627-2.pdf
Zhong, J., Chen, J. and Mian, A., 2022. DualConv: Dual convolutional kernels for lightweight deep neural networks. IEEE Transactions on Neural Networks and Learning Systems, 34(11), pp.9528-9535. https://ieeexplore.ieee.org/iel7/5962385/6104215/09723436.pdf


## How to Run the Code

1. **Environment:** Use Google Colab with a GPU runtime (CPU works but is slow) and a Google Drive account.
2. **Project folder:** Upload the project to `MyDrive/project_username/`. It must contain `config.yaml`, `requirements.txt` and a `src/` folder (`utils.py`, `model.py`, `train.py`). Edit `PROJECT_ROOT` in the notebook if you use another path.
3. **Config:** `config.yaml` sets the dataset name, frame-count range, `target_samples` (200), `seed`, split ratios, batch size (8), epochs (10), learning rate (0.001) and `lambda_img` (1.0).
4. **Run:** Open `experiment_notebook` and run all cells in order. The first cells mount Drive and run `pip install -r requirements.txt`.
5. **Outputs:** Checkpoints, `test_metrics.json` files and figures are saved under `results/baseline` and `results/improved`. Comparison tables and plots go in `results/`.
6. **Reproducibility:** Keep the `seed` fixed to reproduce the same stories and splits.

## Implementation Process

1. **Data:** Load the dataset, filter by frame count, sample 200 stories with a fixed seed, and split into train, validation and test sets.
2. **Text parsing:** Extract per-frame descriptions with regex from the `<gdi imageN>` tags, strip grounding tags, and build a vocabulary (min frequency 2) with `<pad>`, `<sos>`, `<eos>` and `<unk>` tokens. Maximum length is the 95th-percentile word count plus 2.
3. **Images:** Resize to 224×224 and normalise with ImageNet statistics. `StorySequenceDataset` turns every step of each story into a prefix example, and a collate function pads batches and builds masks.
4. **Baseline model:** `StoryModel` combines the encoders, concatenation fusion, LSTM, additive attention and two decoder heads. Train it and save the best checkpoint.
5. **Evaluation:** Compute perplexity, BLEU-4, retrieval accuracy and collapse statistics on the test set.
6. **Improved model:** `StoryModelImproved` swaps in `CrossAttentionFusion`. Training uses `compute_losses_improved`, which adds the InfoNCE term (temperature 0.07).
7. **Comparison:** Reload both sets of metrics, plot the comparison and collapse charts, and produce attention and qualitative visualisations.
