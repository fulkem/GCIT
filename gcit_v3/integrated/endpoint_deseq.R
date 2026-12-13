# Independent 72h endpoint experiment; run separately for each cell line.
# Input: mapped raw counts (gene column) and explicit GEO sample manifest.
args <- commandArgs(trailingOnly=TRUE)
if(length(args)!=4) stop('usage: Rscript endpoint_deseq.R COUNTS SAMPLES CELL_LINE OUT_TSV')
suppressPackageStartupMessages(library(DESeq2))
x <- read.delim(args[1], check.names=FALSE, stringsAsFactors=FALSE)
m <- read.delim(args[2], check.names=FALSE, stringsAsFactors=FALSE)
line <- args[3]; expected <- c(HCT116=2,LS174T=2,SW480=3,SW837=3); accession <- c(HCT116='GSE254832',LS174T='GSE254833',SW480='GSE283752',SW837='GSE283752')
stopifnot(line %in% names(expected), !anyDuplicated(x$gene), !anyDuplicated(m$sample), !anyDuplicated(m$gsm), all(grepl('^GSM[0-9]+$',m$gsm)), all(m$cell_line==line), all(m$time_h==72), all(m$accession==accession[line]), setequal(m$sample,setdiff(names(x),'gene')), setequal(m$condition,c('siKRAS','siControl')), all(table(m$condition)==expected[line]))
y <- as.matrix(x[,m$sample,drop=FALSE]); rownames(y) <- x$gene
stopifnot(all(is.finite(y)), all(y>=0), all(colSums(y)>0))
# RSEM expected counts may be fractional. Do not silently round them; operator must explicitly accept this approximation.
if(any(abs(y-round(y))>1e-8)) {
 if(Sys.getenv('ALLOW_RSEM_ROUNDING')!='YES') stop('fractional counts; verify RSEM provenance then explicitly set ALLOW_RSEM_ROUNDING=YES if appropriate')
 message('RSEM expected counts rounded after mapping; approximation recorded')
}
y <- round(y); storage.mode(y) <- 'integer'; rownames(m) <- m$sample; m$condition <- factor(m$condition,levels=c('siControl','siKRAS'))
dds <- DESeqDataSetFromMatrix(y,m,~condition); dds <- DESeq(dds,quiet=TRUE); res <- as.data.frame(results(dds,contrast=c('condition','siKRAS','siControl'),alpha=.05)); res$gene <- rownames(res); res$cell_line <- line
write.table(res[,c('gene','cell_line','baseMean','log2FoldChange','lfcSE','stat','pvalue','padj')],args[4],sep='\t',quote=FALSE,row.names=FALSE,na='NA'); writeLines(capture.output(sessionInfo()),paste0(args[4],'.sessionInfo.txt'))
