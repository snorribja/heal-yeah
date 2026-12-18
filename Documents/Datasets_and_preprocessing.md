## Datasets and preprocessing

We used single-cell RNA sequencing (scRNA-seq) count matrices and sample metadata from six public studies in the NCBI Gene Expression Omnibus (GEO).

| Species and tissue | Study and GEO accession | Retained samples | Libraries | Cells after QC |
| --- | --- | --- | ---: | ---: |
| Zebrafish heart | Ma et al. (2021), [GSE145980](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE145980) | Wild-type cardiac non-myocytes, uninjured and 2, 7, and 14 days after resection | 7 | 27,930 |
| Zebrafish caudal fin | Hou et al. (2020), [GSE137971](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE137971) | Pre-injury fins and 1, 2, and 4 days after amputation | 8 | 18,674 |
| Zebrafish skin | Küçükaylak et al. (2026), [GSE306419](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE306419) | Unwounded skin and 2, 4, and 6 days after full-thickness wounding | 4 | 29,488 |
| Mouse heart | Wang et al. (2020), [GSE153480](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE153480) | Myocardial infarction at postnatal day 1 (regeneration) or day 8 (scarring), sampled 1 and 3 days after surgery, with age-matched shams | 8 | 17,664 |
| Mouse digit tip | Storer et al. (2020), [GSE135985](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE135985) | Uninjured digits, distal amputation (regeneration) at days 7, 10, and 14, and proximal amputation (scarring) at days 10 and 14 | 9 | 18,785 |
| Mouse skin | Abbasi et al. (2020), [GSE155678](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE155678) | Hic1-lineage tdTomato-positive cells from uninjured skin, large-wound centers (regeneration) and edges (scarring) at days 14 and 18, and small wounds (scarring) at days 8 and 14 | 7 | 16,283 |
| **Total** | | | **43** | **128,824** |

All zebrafish injury libraries went into the regeneration group. For mouse skin, the regeneration label refers to hair follicle regrowth. We left out developmental and Dmp1 lineage-traced digit-tip libraries, along with those collected at days 28 and 56. Each study provided matched controls for the injured cells. Pooled comparisons used three post-injury phases covering days 1–3 (early), 4–10 (intermediate), and 11–21 (late).

Cells passed quality control if they had at least 200 detected genes, at most 20% mitochondrial counts, and no doublet call from Scrublet, which ran separately on each library. We kept the raw counts and made a log-normalized copy by scaling each cell to 10,000 total counts, then applying log(1 + count). The same normalization was applied again after gene matching. [Scanpy and Scrublet references](https://scanpy.scverse.org/en/1.10.x/references.html)

The ZFIN orthology table let us map zebrafish genes to mouse gene symbols. When several zebrafish genes mapped unambiguously to the same mouse gene, we added their raw counts. This left 9,608 features represented in all six studies. The embedding analyses used every cell that passed quality control and 2,000 highly variable genes selected in Scanpy with study as the batch key. [ZFIN orthology table](https://zfin.org/downloads/mouse_orthos.txt)

Six B6 mouse tendon libraries from the Huang lab served as the held-out dataset. Each age group (neonatal and adult) had one library at baseline and one each at 3 and 14 days after injury. The same quality filters left 32,727 cells, with doublet filtering skipped for the small adult baseline library. We aligned the retained cells’ counts to the public gene space.
