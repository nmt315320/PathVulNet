# 安装需要 BiocManager
if (!requireNamespace("BiocManager", quietly = TRUE))
  install.packages("BiocManager")

# 安装 depmap 包
BiocManager::install("depmap")

# 加载包
library(depmap)

# 1. 下载基因表达数据 (TPM)
expression_data <- depmap::depmap_TPM()
head(expression_data)
# 这将返回一个数据框，包含细胞系、基因和表达值。
write.csv(expression_data, "E:/cancer/TMO-Net-master/TCGA_PanCancer_Dataset/expression.csv", row.names = FALSE)
# 2. 下载突变数据 (Mutations)
mutation_data <-  depmap::depmap_mutationCalls()
head(mutation_data)
# 返回长格式（long format）的突变数据，每一行是一个突变事件。
write.csv(mutation_data, "E:/cancer/TMO-Net-master/TCGA_PanCancer_Dataset/mutation.csv", row.names = FALSE)
# 3. 下载拷贝数变异数据 (Copy Number)
cnv_data <- depmap::depmap_copyNumber()
head(cnv_data)
# 返回长格式的拷贝数数据。
write.csv(cnv_data, "E:/cancer/TMO-Net-master/TCGA_PanCancer_Dataset/cnv.csv", row.names = FALSE)
# 4. 下载 CRISPR 基因效应数据 (Dependency)
dependency_data <- depmap_crispr()
head(dependency_data)
# 返回长格式的CRISPR基因效应分数。
write.csv(dependency_data, "E:/cancer/TMO-Net-master/TCGA_PanCancer_Dataset/dependency.csv", row.names = FALSE)
# 准备保存数据的目录
dir.create("omics/", showWarnings = FALSE)
install.packages("tidyverse")
library(tidyr)
library(dplyr)
library(tidyverse)
# 保存表达数据 (宽表格)

expr_wide <- expression_data %>%
  select(depmap_id, gene_name, rna_expression) %>%
  pivot_wider(names_from = gene_name, values_from = rna_expression)
write.csv(expr_wide, "E:/cancer/TMO-Net-master/TCGA_PanCancer_Dataset/omics/expression.csv", row.names = FALSE)

# 保存突变数据 (宽表格)
mut_wide <- mutation_data %>%
  # 1. 构造 is_mutated 列：有记录 = 1
  mutate(is_mutated = 1) %>%
  # 2. 去重（同一细胞系+同基因可能有多条突变）
  distinct(depmap_id, gene_name, .keep_all = TRUE) %>%
  # 3. 只保留需要的三列
  select(depmap_id, gene_name, is_mutated) %>%
  # 4. 转成宽表（空缺处填 0）
  pivot_wider(
    names_from = gene_name,
    values_from = is_mutated,
    values_fill = 0
  )

write.csv(mut_wide, "E:/cancer/TMO-Net-master/TCGA_PanCancer_Dataset/omics/mutation.csv", row.names = FALSE)


cnv_wide <- cnv_data %>%
  select(depmap_id, gene_name, log_copy_number) %>%
  pivot_wider(names_from = gene_name, values_from = log_copy_number, values_fill = NA)
write.csv(cnv_wide, "E:/cancer/TMO-Net-master/TCGA_PanCancer_Dataset/omics/cnv.csv", row.names = FALSE, na = "")

dep_wide <- dependency_data %>%
  select(depmap_id, gene_name, dependency) %>%
  pivot_wider(names_from = gene_name, values_from = dependency)
write.csv(expr_wide, "E:/cancer/TMO-Net-master/TCGA_PanCancer_Dataset/omics/dependency.csv", row.names = FALSE)

genen <- dependency_data %>% distinct(gene_name)
write.csv(genen, "E:/cancer/TMO-Net-master/TCGA_PanCancer_Dataset/gene_names.csv", row.names = FALSE)

all_files <- dmfiles() 
target_file_name <- "Methylation_(1kb_upstream_TSS)_subsetted_NAsdropped.csv"
file_record <- all_files %>%
  filter(name == target_file_name)
if (nrow(file_record) == 0) {
  stop("Error: The methylation file was not found. Please check the file name and your network connection.")
} else {
  print("File found! The record is:")
  print(file_record)
}
