---
title: "Enhancing human empathy in conversations using transformer-based models"
abstract: |
  Recent Large Language Models have gained much attention due to their performance in many downstream Natural Language Processing tasks and applications. However, they still struggle to identify human emotions, especially in multi-turn conversations accurately. This research aims to evaluate attention-based models' effectiveness in accurately identifying emotions. This work used the DailyDialog dataset, categorized into seven emotion classes. The dataset was cleaned during pre-processing, stopwords and punctuations were removed, and then the class distribution was balanced using random oversampling. Thereafter, the performance of three models (DistilBERT-base-uncased, RoBERTa-base, and BERT-base-cased) was evaluated on this dataset. Our findings demonstrated that RoBERTa-base performed better than other models, surpassing the baselines with 68.50% accuracy and 75.45% F1 score, thus showcasing the state-of-the-art performance of RoBERTa in understanding human emotions in conversations. We also showed that RoBERTa works well with improved contextual awareness, thereby advancing emotion classification in multi-turn dialogues.
summary: |
  Imagine talking to an AI that truly understands you - not just your words, but your emotions, creativity, and unique situation. This research aims to make that a reality by enhancing Large Language Models (LLMs) with human-like emotions such as empathy, linguistic creativity, and situational awareness. Current AI struggles with deep emotional understanding and often responds in a robotic or insensitive manner, especially in crucial areas like mental health support. By training AI on rich emotional data and equipping it with better reasoning abilities, understanding contexts and background, we plan to create AI that can offer more thoughtful, personalized, and supportive conversations. This could transform how we interact with AI systems, making it a trusted companion in our daily life. Whether it's assisting mental health patients, improving customer support, or creating more engaging chatbots, this work has the potential to redefine AI-human collaboration, making it more natural, helpful, and human-like than ever before, thus this work aims to utilize Natural Language Processing(NLP) for social good.
acknowledgements: |
  We thank Neuromatch Inc. for the Impact Scholar Program(ISP), which funded this work and provided the platform for guidance and mentorship.
---

:::{important} Reconstructed paper
This is a reconstruction of a paper originally published on Zenodo. It was converted to this platform without the authors' direct input, and its layout differs from the original. The version of record is at <https://zenodo.org/records/15126395>.
:::

# Introduction

Large Language Models (LLMs) have become more empathetic and capable of recognising emotions via detecting, interpreting, and responding to human emotions using context-aware learning, affective computing, and psychology (Sorin et al., 2024). Emotion recognition focuses on identifying and analyzing emotions from text, visual, or speech inputs to recognize human emotional states. Therefore, classifying these emotions in conversations is critical and enables machines to recognize, understand, and respond with greater empathy and sensitivity within dialogues. Traditional models relied on one-hot encoding for emotion labelling, but these are limited in their ability to recognize overlapping emotional states. This work aims to understand how well transformers and attention-based models can accurately identify emotions in multi-turn text dialogues. Therefore, this study will help identify patterns within AI-based emotional recognition systems, which can help align them with human-like interactions and increase their overall empathic levels.

# Literature Review

Many research studies consider enhancing LLM performance in emotional recognition as it enables AI systems to better recognize human emotions. For example, context-aware learning, in-context learning, and instruction tuning have improved emotion recognition from speech transcriptions, utilizing emotion-specific prompts, Automatic Speech Recognition Error Correction, and reasoning [@li2024].

Additionally, the Emotional Chain-of-Thought method has been shown to enhance emotional generation capabilities, with the Emotional Generation Score assessing its reliability (Z. Li et al., 2024). Also, research on situational awareness allows models to apply training knowledge in unrelated test scenarios. Larger model sizes and data augmentation have improved performance (Berglund et al., 2023). However, several gaps remain. Traditional models using one-hot encoding for emotion labelling face limitations in recognizing overlapping emotions. So, grayscale labels were introduced in models like RoBERTa [@lee2022]. Moreover, recognizing subtle and mixed feelings in multi-turn dialogues remains a challenge [@liu2023; @wang2020]. Additionally, advancements combining speaker and position-aware graph networks to model intra- and inter-speaker contexts [@liang2022] have shown promise but have not fully addressed the complexities of emotion classification in multi-turn dialogues. This study aims to address emotion classification in multi-turn text dialogues.

# Methodology

## Dataset

The daily dialog dataset [@li2017] is an English-to-English multi-turn high-quality dataset composed of 7 emotion categories of English utterances, classified as: no emotion (class 0), anger (class 1), disgust (class 2), fear (class 3), happiness (class 4), sadness (class 5), surprise (class 6) and different acts, for example "inform", "question", "directive", and "commissive". The dataset is divided into three splits: train, validation, and test, with three(3) features, 'dialog', 'act', and 'emotion', in each split. Having observed some class imbalance in the dataset, we found the median value of the majority class. We appended that count to upsample minority classes (e.g., class 2, class 3) by random sampling of the emotions in the minority classes. We also observed that the distribution of the conversation length varies between 2 and 25 utterances, while most dialogues are 3-10 utterances long. The distribution of the different emotion classes is shown in [Figure 1A](#fig-results), and the Speech act distribution is shown in [Figure 1B](#fig-results).

## Experiments

To avoid skewness, each utterance is cleaned against duplicate tokens, the English stop words and punctuations, and then the class distribution is balanced using random oversampling. It acts as a mitigation filter against the influence of no emotion (class 0) over other emotion classes. Three (03) models: 'DistilBERT-base-uncased' [@sanh2020], 'RoBERTa-base' [@liu2019], 'BERT-base-cased' [@devlin2019].

## Models with experimental behaviour:

We used three (03) pre-trained models, 'DistilBERT-base-uncased' [@sanh2020], 'RoBERTa-base' [@liu2019], 'BERT-base-cased' [@devlin2019], with hyperparameter configurations as shown in [](#tbl-hyperparameters).

The training batch size was set to 64. We tried batch sizes 16, 32, 64 and 128 and observed that batch size 128 overfits the model, whereas batch size 64 or less provided comparatively better results. We set a non-zero seed for the random initialization of weights that makes the neural network deterministic, guaranteeing that the same training process will produce identical results when repeated. We applied cased and uncased versions of DistilBERT, RoBERTa-base, BERT-base models, respectively, using the following hyperparameter configurations:

:::{table} Hyperparameter configurations
:label: tbl-hyperparameters
:align: center

| Item | Value |
|:---:|:---:|
| Number of training epochs | 30 |
| Learning rate | 2e-5 |
| Training and evaluation batch size | 64 |
| Weight decay | 0.001 |
| Logging step | 10 |
| Evaluation strategy | epoch |
:::

This work judged model performance analysis using accuracy and F1-score metrics. Training and validation loss behaviours for each model are shown in plots. Training and validation loss plots for DistilBERT-base-uncased, RoBERTa-base-uncased, BERT-base-uncased and BERT-base-cased are shown in Figures [1C](#fig-results), [1D](#fig-results), [1E](#fig-results), and [1F](#fig-results), respectively.

:::{figure} figures/figure-1.jpg
:label: fig-results
:alt: Six panels. 1A, bar chart of the emotion class counts in DailyDialog, dominated by class 0 (72143) then class 4 (11182). 1B, bar chart of the four speech act counts, from 39873 down to 8081. 1C to 1F, training and validation loss over 30 epochs for DistilBERT uncased, RoBERTa-base uncased, BERT-base uncased and BERT-base cased; training loss falls to near zero while validation loss falls to about 1.4 and then rises.
:::

# Results and Discussion

[](#tbl-performance) shows the results obtained for the 3 models, including their cased and uncased versions. The last 5 rows of [](#tbl-performance) show some additional models used in the experiments to compare with the performance of the chosen models.

:::{table} Performance values for all the models.
:label: tbl-performance
:align: center

| Model (50 iterations) | Accuracy (%) | F1 Score (%) | BLUE Score (higher better) | #Tensors saved during Forward Propagation (FP) | #Tensors saved during recomputation of gradient & backpropagation through time (BPTT) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| DistilBERT-base uncased | 59.60 | 60.41 | 6.66 | 80 | 30 |
| DistilBERT-base cased | 53.70 | 63.61 | 9.78 | 114 | 30 |
| RoBERTa-base cased | 43.6 | 53.58 | 9.81 | 136 | 30 |
| RoBERTa-base uncased | 68.50 | 75.45 | 5.86 | 191 | 30 |
| Meta-Llama/Llama-3.2-1B | 59.60 | 60.41 | 6.66 | – | – |
| BERT-base cased | 43.1 | 54.12 | 7.85 | – | – |
| BERT-base uncased | 43.0 | 45.67 | 7.833 | – | – |
| BERT-large cased | 38.8 | 48.84 | 7.068 | – | – |
| BERT- large uncased | 32.22 | 40.14 | 5.86 | – | – |
:::

Our findings show that RoBERTa-base uncased model performed far better than both DistilBERT variants, with an accuracy of 68.50% and an F1 score of 75.45%. DistilBERT-base uncased had an accuracy of 59.60% and an F1 score of 60.41%, while DistilBERT-base cased had an accuracy of 53.70% and an F1 score of 63.61%. These findings indicate the superior performance of RoBERTa-base in emotion classification tasks on the DailyDialog dataset.

As shown in [](#tbl-baselines), our models performed well compared to the existing baselines. The RoBERTa-base uncased model, having an F1 score of 75.45%, surpassed the EmoOne-RoBERTa model, which achieved an F1 score of 61.67%. That was a considerable increase of approximately 13.78 percentage points. In addition, our DistilBERT-base cased model, with an F1 score of 63.61%, outperformed the CoMPM and Pretrained Hierarchical Transformer with F1 scores of 60.34% and 60.14%, respectively. These comparisons point to the strength of our approach in surpassing several state-of-the-art models and standing competitively in the emotion classification task.

:::{table} Performance comparison of various transformer models on the Daily Dialog dataset
:label: tbl-baselines
:align: center

| Model | F1 Score % |
|:---:|:---:|
| RoBERTa-base uncased (this work) | 75.45 |
| EmoOne-RoBERTa [@lee2021graph] | 61.67 |
| CoMPM [@lee2021compm] | 60.34 |
| Pretrained Hierarchical Transformer [@chapuis2020] | 60.14 |
| EmotionIC [@liu2023] | 60.13 |
| TODKAT+HCL [@yang2022] | 59.76 |
:::

# Conclusion

In this work, we used the BERT, DistillBERT and RoBERTa models to recognise and classify emotions in multi-turn dialogues using the DailyDialogue dataset. Our findings depict that the RoBERTa-based Uncased model performs better than DistilBERT variants and existing baselines, achieving 68.50% accuracy and a 75.45% F1 score, validating its superiority in emotion classification. A major limitation is the overfitting observed in the models, which could not be fixed given the computational demands. In the future, we aim to apply datasets like IEMOCAP and MELP with a hierarchical transformer, multimodal approaches, and ethical concerns in empathetic AI. Further research will focus on enhancing model interpretability, addressing cross-cultural emotional contexts with applications in legal and high-stakes decision-making domains.
