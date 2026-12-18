from pathlib import Path
import csv

import anndata as ad
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csr_matrix, vstack
import scanpy as sc


KAGGLE_DATASET = "snorribja/heal-yeah"


class Dataloader:

    def __init__(self, data_path=None, processed_path=None, use_processed=True):
        on_kaggle = Path("/kaggle/input").is_dir()
        if data_path is None:
            if on_kaggle:
                import kagglehub

                dataset_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
                data_path = dataset_path / "data" if (dataset_path / "data").is_dir() else dataset_path
            else:
                data_path = Path("../data")
        self.data_path = Path(data_path)
        if on_kaggle and (self.data_path / "data").is_dir():
            self.data_path = self.data_path / "data"
        self.input_processed_path = self.data_path.parent / "processed"
        if on_kaggle and self.data_path.name != "data":
            self.input_processed_path = self.data_path / "processed"
        if processed_path is None:
            processed_path = Path("/kaggle/working/processed") if on_kaggle else self.input_processed_path
        self.processed_path = Path(processed_path)
        self.use_processed = use_processed

    def _read_processed(self, name, filter_cells=False, alternate_name=None):
        if not self.use_processed:
            return None
        ending = "_filtered" if filter_cells else ""
        names = [name] if alternate_name is None else [name, alternate_name]
        for folder in dict.fromkeys([self.processed_path, self.input_processed_path]):
            for stem in names:
                path = folder / f"{stem}{ending}.h5ad"
                if path.is_file():
                    sample = ad.read_h5ad(path)
                    if bool(sample.uns.get("qc_filtered", False)) != filter_cells:
                        raise ValueError(f"{path}: QC setting does not match the filename; rebuild with use_processed=False")
                    return sample
        return None

    def _matrix(self, folder, prefix="", features="genes.tsv", peaks=False):
        table = pd.read_csv(folder / f"{prefix}{features}", sep="\t", header=None, dtype=str, keep_default_na=False)
        barcodes = pd.read_csv(folder / f"{prefix}barcodes.tsv", sep="\t", header=None, dtype=str, keep_default_na=False)[0]
        counts = csr_matrix(mmread(folder / f"{prefix}matrix.mtx").T)
        if peaks:
            ids = table[0] + ":" + table[1] + "-" + table[2]
            var = pd.DataFrame({"chromosome": table[0].to_numpy(), "start": table[1].astype(int).to_numpy(), "end": table[2].astype(int).to_numpy()}, index=ids)
        else:
            var = pd.DataFrame({"gene_symbol": table[1].to_numpy()}, index=table[0])
            if table.shape[1] >= 3:
                var["feature_types"] = table[2].to_numpy()
            if table.shape[1] == 6:
                var["chromosome"] = table[3].to_numpy()
                var["start"] = table[4].astype(int).to_numpy()
                var["end"] = table[5].astype(int).to_numpy()
        var.index.name = "feature_id"
        return ad.AnnData(counts, obs=pd.DataFrame(index=pd.Index(barcodes, name="cell_id")), var=var)

    def _h5(self, path, peaks=False):
        sample = sc.read_10x_h5(path, gex_only=False)
        sample.var["gene_symbol"] = sample.var_names.to_numpy()
        sample.var_names = pd.Index(sample.var["gene_ids"].astype(str), name="feature_id")
        return sample

    def _annotate(self, sample, sample_id, sample_name, metadata):
        if "barcode" not in sample.obs:
            sample.obs["barcode"] = sample.obs_names.to_numpy()
        sample.obs["sample_id"] = sample_id
        sample.obs["sample_name"] = sample_name
        for field, value in metadata.items():
            sample.obs[field] = value
        sample.obs_names = sample_id + "_" + sample.obs_names
        return sample

    def _rna_qc(self, sample, dataset_id):
        sample.var["mt"] = sample.var["gene_symbol"].str.lower().str.startswith("mt-")
        if not sample.var["mt"].any():
            raise ValueError(f"{dataset_id}: no mitochondrial gene symbols matched mt-")
        sc.pp.calculate_qc_metrics(sample, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
        sample.var.drop(columns=["n_cells_by_counts", "mean_counts", "pct_dropout_by_counts", "total_counts"], inplace=True)
        genes = sample.obs["n_genes_by_counts"]
        counts = sample.obs["total_counts"]
        mt = sample.obs["pct_counts_mt"]
        sample_id = sample.obs["sample_id"].iloc[0]
        min_genes, max_genes, min_counts, max_counts, max_mt = 0, np.inf, 0, np.inf, np.inf
        strict = False
        if dataset_id == "GSE135985":
            min_genes, max_mt = 200, 10
        elif dataset_id == "GSE143888":
            max_genes = {"GSM4276219": 5000, "GSM4276220": 5500, "GSM4276221": 4000, "GSM4276222": 6500, "GSM4276223": 6500}[sample_id]
            max_mt = 20 if sample_id in ["GSM4276221", "GSM4276222"] else 25
            min_genes, strict = 200, True
        elif dataset_id == "GSE145980":
            min_genes, strict = 200, True
        elif dataset_id == "GSE130699":
            min_genes, max_genes, max_mt = 200, genes.quantile(0.99), 25
        elif dataset_id == "GSE153480":
            min_genes, max_genes, max_mt = 200, 6000, 25
            if sample_id == "GSM4644949":
                max_genes = 7500
            elif sample_id == "GSM4644956":
                max_genes = 4000
        elif dataset_id == "GSE108677":
            min_genes = 400
        elif dataset_id == "GSE306419":
            min_genes, max_genes, min_counts, max_counts, max_mt = 200, 4500, 500, 30000, 25
            strict = True
        elif dataset_id == "GSE261907":
            features = np.asarray((sample.X > 0).sum(axis=0)).ravel() >= 5
            counts = pd.Series(np.asarray(sample.X[:, features].sum(axis=1)).ravel(), index=sample.obs_names)
            mito = np.asarray(sample.X[:, features & sample.var["mt"].to_numpy()].sum(axis=1)).ravel()
            mt = 100 * mito / counts.replace(0, np.nan)
            sample.obs["qc_total_counts"] = counts
            sample.obs["qc_pct_counts_mt"] = mt
            min_counts, max_counts, max_mt, strict = 1000, 50000, 10, True
            if sample_id == "GSM8153940":
                max_counts = 500000
        if strict:
            failures = [(genes <= min_genes, "low genes"), (genes >= max_genes, "high genes"), (counts <= min_counts, "low counts"), (counts >= max_counts, "high counts"), (mt >= max_mt, "high mitochondrial percentage")]
        else:
            failures = [(genes < min_genes, "low genes"), (genes > max_genes, "high genes"), (counts <= min_counts, "low counts"), (counts > max_counts, "high counts"), (mt > max_mt, "high mitochondrial percentage")]
        sample.obs["qc_reason"] = ""
        for failed, reason in failures:
            sample.obs.loc[failed, "qc_reason"] += reason + "; "

    def _finish(self, sample, dataset_id, assay, save_data, suffix="counts", filter_cells=False):
        sample.uns["dataset_id"] = dataset_id
        sample.uns["assay"] = assay
        if filter_cells:
            if "RNA" in assay:
                sample.uns["qc_metrics_basis"] = "Full per-sample features before the inner join; see QC_RECOMMENDATIONS.md for the multiome five-cell feature-presence step."
            if "qc_reason" not in sample.obs:
                sample.obs["qc_reason"] = ""
            keep = sample.obs["qc_reason"].eq("")
            summary = sample.obs.groupby("sample_id", observed=True).size().to_frame("input_cells")
            summary["kept_cells"] = sample.obs.loc[keep].groupby("sample_id", observed=True).size().reindex(summary.index, fill_value=0)
            summary["removed_cells"] = summary["input_cells"] - summary["kept_cells"]
            sample.uns["qc_summary"] = summary
            sample.uns["qc_exclusions"] = sample.obs.loc[~keep, ["sample_id", "barcode", "qc_reason"]].copy()
            sample.uns["qc_rules"] = "No verified numeric cell filter applied."
            sample.uns["qc_pending"] = "Only reviewed numeric rules applied; unresolved checks are listed in QC_RECOMMENDATIONS.md."
            if dataset_id == "GSE135985":
                sample.uns["qc_rules"] = "Genes >= 200; mitochondrial counts <= 10%."
                sample.uns["qc_pending"] = "Paper-inspired 10% mitochondrial gate; mitochondrial-only exclusions need review; doublet rule unresolved."
            elif dataset_id == "GSE143888":
                sample.uns["qc_rules"] = "Genes > 200; upper gene limits UA 5000, 11 dpa 5500, 12 dpa 4000, 14/17 dpa 6500 (exclusive); mitochondrial counts < 20% at 12/14 dpa, < 25% otherwise."
                sample.uns["qc_pending"] = "Initial numeric QC reproduced; DoubletFinder calls unavailable."
            elif dataset_id == "GSE145980":
                sample.uns["qc_rules"] = "Genes > 200; no mitochondrial cutoff."
                sample.uns["qc_pending"] = "Residual cardiomyocyte/doublet clusters and three conflicting time-point records unresolved; no mitochondrial cutoff imposed."
            elif dataset_id in ["GSE130699", "GSE142366"] and "RNA" in assay:
                sample.uns["qc_rules"] = "Genes >= 200 and <= each sample's 99th percentile; mitochondrial counts <= 25%."
            elif dataset_id in ["GSE153480", "GSE153481"]:
                sample.uns["qc_rules"] = "Genes >= 200; upper gene limits GSM4644949 7500, GSM4644956 4000, others 6000 (inclusive); mitochondrial counts <= 25%."
            elif dataset_id in ["GSE108677", "GSE155678"] and "RNA" in assay:
                sample.uns["qc_rules"] = "Genes >= 400; no mitochondrial cutoff."
            elif dataset_id == "GSE153479":
                sample.uns["qc_rules"] = "Peak counts 5000-40000 inclusive; blacklist fragments / peak fragments <= 5%."
                sample.uns["qc_pending"] = "TSS enrichment and multiplet clusters unavailable; blacklist/peak-fragment denominator is provisional."
            elif dataset_id in ["GSE142365", "GSE131600", "GSE215986"] or (dataset_id in ["GSE142366", "GSE155678"] and "ATAC" in assay):
                sample.uns["qc_pending"] = "No verified numeric cell filter applied; original QC or identity scores unavailable. See QC_RECOMMENDATIONS.md."
            elif dataset_id == "GSE261907":
                sample.uns["qc_rules"] = "Joint QC: 1000 < RNA counts < 50000 (6 dpa rep 1: < 500000); RNA mitochondrial counts < 10%; 1000 < ATAC counts < 200000 (6 dpa rep 2: < 500000). QC counts use features detected in >= 5 cells."
                if "nucleosome_signal" in sample.obs:
                    sample.uns["qc_rules"] += " Nucleosome signal < 2 where measured."
                sample.uns["qc_pending"] = "Joint RNA/ATAC numeric QC; TSS enrichment, ATAC mitochondrial percentage, and final cluster exclusions unavailable."
                if "nucleosome_signal" not in sample.obs or sample.obs["nucleosome_signal"].isna().any():
                    sample.uns["qc_pending"] += " Nucleosome QC also missing for some cells."
            elif dataset_id == "GSE306419":
                sample.uns["qc_rules"] = "500 < counts < 30000; 200 < genes < 4500; mitochondrial counts < 25%."
                sample.uns["qc_pending"] = "Published numeric rules applied; no doublet or cell-type inference performed."
            sample = sample[keep].copy()
            sample.uns["qc_filtered"] = True
            suffix += "_filtered"
        if "source_study_id" not in sample.obs:
            sample.obs["source_study_id"] = dataset_id
        if "source_sample_id" not in sample.obs and dataset_id != "GSE215986":
            sample.obs["source_sample_id"] = sample.obs["sample_id"]
            if dataset_id == "GSE261907" and "ATAC" in assay:
                sample.obs["source_sample_id"] = sample.obs["atac_geo_sample_id"]
        for column in list(sample.obs.columns):
            if sample.obs[column].isna().all() or sample.obs[column].eq("").all():
                del sample.obs[column]
        sample.strings_to_categoricals()
        if save_data:
            output_path = self.processed_path / f"{dataset_id}_{suffix}.h5ad"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sample.write_h5ad(output_path, compression="gzip")
        return sample

    def load_GSE135985(self, save_data=False, filter_cells=False):
        cached = self._read_processed("GSE135985_counts", filter_cells, "GSE135985_RNA_unique")
        if cached is not None:
            return cached
        dataset_dir = self.data_path / "GSE135985"
        samples = [
            ("GSM4038976_7DPA_processed/1_Processed_7DPA", "regenerating", 7, "adult", "C57BL/6"),
            ("GSM4038977_10DPA_processed/2_Processed_10DPA", "regenerating", 10, "adult", "C57BL/6"),
            ("GSM4038978_14DPA_processed/3_Processed_14DPA", "regenerating", 14, "adult", "C57BL/6"),
            ("GSM4038979_14DPA_set2_processed/4_Processed_14DPA_2", "regenerating", 14, "adult", "C57BL/6"),
            ("GSM4038980_28DPA_processed/5_Processed_28DPA", "regenerating", 28, "adult", "C57BL/6"),
            ("GSM4038981_56DPA_processed", "regenerating", 56, "adult", "C57BL/6"),
            ("GSM4038982_Uninjured_processed/7_Processed_Uninjured1", "uninjured", None, "adult", "C57BL/6"),
            ("GSM4038983_Uninjured_set2_processed/8_Processed_Uninjured2", "uninjured", None, "adult", "C57BL/6"),
            ("GSM4038984_NonRegen_10DPA_processed/9_Processed_NonRegen_10DPA_1", "non_regenerating", 10, "adult", "C57BL/6"),
            ("GSM4038985_NonRegen_10DPA_set2_processed/10_Processed_NonRegen_10DPA_2", "non_regenerating", 10, "adult", "C57BL/6"),
            ("GSM4038986_NonRegen_14DPA_processed/11_Processed_NonRegen_14DPA", "non_regenerating", 14, "adult", "C57BL/6"),
            ("GSM4038987_E11_processed/12_Processed_E11", "developmental", None, "E11", "C57BL/6"),
            ("GSM4038988_E14_processed/13_Processed_E14", "developmental", None, "E14", "C57BL/6"),
            ("GSM4038989_P3_processed/14_Processed_P3", "developmental", None, "P3", "C57BL/6"),
            ("GSM4038990_Dmp1_14DPA_processed/15_Processed_Dmp1_14DPA", "regenerating", 14, "adult", "Dmp1CreERT2;TdTomato"),
            ("GSM4038991_Dmp1_Uninjured_processed/16_Processed_Dmp1_Uninjured", "uninjured", None, "adult", "Dmp1CreERT2;TdTomato"),
        ]

        loaded = []
        for relative_path, condition, days, stage, genotype in samples:
            folder = dataset_dir / relative_path
            sample_id = relative_path.split("_")[0]
            features = "genes.tsv" if (folder / "genes.tsv").is_file() else "features.tsv"
            sample = self._matrix(folder, features=features)
            tissue = "hindlimb" if stage == "E11" else "digit tip"
            if condition == "non_regenerating":
                tissue = "non-regenerative mesenchymal cap"
            time_point = stage
            if condition == "uninjured":
                time_point = "uninjured"
            elif days is not None:
                time_point = f"{days} dpa"
            metadata = dict(condition=condition, days_post_amputation=np.nan if days is None else float(days), developmental_stage=stage, genotype=genotype, tissue=tissue, age_reported="10-12 weeks" if stage == "adult" else stage, time_point=time_point)
            self._annotate(sample, sample_id, folder.name, metadata)
            if filter_cells:
                self._rna_qc(sample, "GSE135985")
            loaded.append(sample)
        return self._finish(ad.concat(loaded, join="inner", merge="first"), "GSE135985", "scRNA-seq", save_data, filter_cells=filter_cells)
