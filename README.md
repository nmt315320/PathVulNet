# PathVulNet
Overview

PathVulNet explores gene-dependency prediction from multi-omics data. This prototype accepts expression, mutation, DNA methylation, copy-number variation (CNV), pathway membership, and static gene fingerprints. It uses modality encoders, optional pathway-informed and mixture-of-experts components, and a dependency predictor. Evaluation is cell-line-held-out and reports pooled and per-gene metrics alongside a gene-mean baseline. The prototype additionally offers an exploratory PTEN association scan; it does not validate synthetic lethality.

Multi-omics profiling of pre-training and downstream tasks were all downloaded from the public source. The processed data can be available at https://zenodo.org/records/10944664.
All matrices must refer to the same cell-line identifiers. Gene IDs in dependency measurements must match those in the gene fingerprint table. Inspect exclusion rates when merging modalities.
|File|Required columns|Notes|
|---|----|:---:|
|rna.csv|`sample_id, one column per expression gene`| 0/1; verify missing data treatment|
|mutation.csv|`sample_id, mutation features`|Binary 0/1; verify missing data treatment|
|methylation.csv|`sample_id, methylation features`|Numeric values|
|cnv.csv|`sample_id, copy-number features`|Numeric values|
|dependency.csv|`sample_id, one column per assayed target gene`|Observed CRISPR dependency scores; missing measured values may be NaN|
|cnv.csv|`sample_id, copy-number features`|Numeric values|
|fingerprints.csv|`gene, fixed numeric fingerprint features`|No information from held-out dependency labels|
|metadata.csv|`sample_id,cancer_type,pten_status`|pten_status encoded WT, LoF, or missing; define independently of labels|
|pathways.csv|`;gene,pathway`|Fixed pathway mapping matching expression gene names|

Do not infer fingerprint gene order from a matrix shape or file name. Document expression/mutation/methylation/CNV feature ordering, genome identifiers, DepMap release, CRISPR score definition, and which cell lines were dropped from complete-case alignment.

Run PathVulNet
Download the processed multi-omics profile from the url of zenodo and put them at the right directory.
In the file of train/train_tcga_pancancer_multitask.py, we provide the training functions of PathVulNet pre-traing, cancer dependency prediction with the default hyper-parameters. The examples setting of pre-training and fine-tuning PathVulNet are also displayed in the file. You can follow the examples to run PathVulNet.


Reproducibility caveats

Train-from-scratch prototype: no guaranteed compatibility with an old .pt checkpoint.

Matching test sets, model capacity, tuning budget, and negative controls are required for algorithm claims.

A directionally concordant single-gene effect is not validated double-gene synthetic lethality.

PTEN-genotype association and PLEKHA1–POLL coupling do not establish causal genetic interactions.

Cross-modal reconstruction gains are not automatically dependency prediction gains.

Citation and license

Publication DOI, exact paper citation and open-source license are not assigned in this package. Add the final citation, DOI, maintainers' contact information, and an appropriate license after verifying ownership of the original project and any reused TMO-Net/DeepDEP components.
