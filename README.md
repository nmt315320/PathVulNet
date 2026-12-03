# PathVulNet
Overview

PathVulNet explores gene-dependency prediction from multi-omics data. This prototype accepts expression, mutation, DNA methylation, copy-number variation (CNV), pathway membership, and static gene fingerprints. It uses modality encoders, optional pathway-informed and mixture-of-experts components, and a dependency predictor. Evaluation is cell-line-held-out and reports pooled and per-gene metrics alongside a gene-mean baseline. The prototype additionally offers an exploratory PTEN association scan; it does not validate synthetic lethality.

Multi-omics profiling of pre-training and downstream tasks were all downloaded from the public source. The processed data can be available at https://zenodo.org/records/10944664.
All matrices must refer to the same cell-line identifiers. Gene IDs in dependency measurements must match those in the gene fingerprint table. Inspect exclusion rates when merging modalities.
|File|Required columns|Notes|
|---|----|:---:|
|1|`[![weibo-logo]](http://weibo.com/linpiaochen)`|[![weibo-logo]](http://weibo.com/linpiaochen)|
|2|`[![](/img/zhihu.png "我的知乎，欢迎关注")][zhihu]`|[![](/img/zhihu.png "我的知乎，欢迎关注")][zhihu]|
|3|`[![csdn-logo]][csdn]`|[![csdn-logo]][csdn]|

|File&nbsp;&nbsp;|Required columns &nbsp;&nbsp;|Notes&nbsp;&nbsp;| /b
|rna.csv| &nbsp;&nbsp;sample_id, one column per expression gene| &nbsp;&nbsp;Numeric expression features|
mutation.csv&nbsp;&nbsp;sample_id, mutation features&nbsp;&nbsp;Binary 0/1; verify missing data treatment
methylation.csv&nbsp;&nbsp;sample_id, methylation features&nbsp;&nbsp;Numeric values
cnv.csv&nbsp;&nbsp;sample_id, copy-number features&nbsp;&nbsp;Numeric values
dependency.csv&nbsp;&nbsp;sample_id, one column per assayed target gene&nbsp;&nbsp;Observed CRISPR dependency scores; missing measured values may be NaN
fingerprints.csv&nbsp;&nbsp;gene, fixed numeric fingerprint features&nbsp;&nbsp;No information from held-out dependency labels
metadata.csv&nbsp;&nbsp;sample_id,cancer_type,pten_status&nbsp;&nbsp;pten_status encoded WT, LoF, or missing; define independently of labels
pathways.csv&nbsp;&nbsp;gene,pathway&nbsp;&nbsp;Fixed pathway mapping matching expression gene names

Do not infer fingerprint gene order from a matrix shape or file name. Document expression/mutation/methylation/CNV feature ordering, genome identifiers, DepMap release, CRISPR score definition, and which cell lines were dropped from complete-case alignment.
