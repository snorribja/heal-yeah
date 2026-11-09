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
        # With unwrapped study folders, the Kaggle dataset mount is already the root.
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
        # Prefer this run's outputs, then any processed files shipped with the source data.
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
        # Calculate before the inner join removes sample-specific genes.
        sample.var["mt"] = sample.var["gene_symbol"].str.lower().str.startswith("mt-")
        if not sample.var["mt"].any():
            raise ValueError(f"{dataset_id}: no mitochondrial gene symbols matched mt-")
        sc.pp.calculate_qc_metrics(sample, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
        # These gene-level summaries describe one sample, not the later combined object.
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
            # Gene bounds reproduce all five paper QC totals; the paper calls them UMI bounds.
            max_genes = {"GSM4276219": 5000, "GSM4276220": 5500, "GSM4276221": 4000, "GSM4276222": 6500, "GSM4276223": 6500}[sample_id]
            max_mt = 20 if sample_id in ["GSM4276221", "GSM4276222"] else 25
            min_genes, strict = 200, True
        elif dataset_id == "GSE145980":
            min_genes, strict = 200, True
        elif dataset_id == "GSE130699":
            # shortcut: top 1% is calculated before unavailable Scrublet calls; revisit when those calls are recovered.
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
            # The author computes QC after retaining features detected in at least five cells.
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

    def _heart_atac(self, dataset_dir):
        sample = self._h5(dataset_dir / "GSM4226355_filtered_peak_bc_matrix.h5", peaks=True)
        metadata = dict(condition="MI", tissue="ventricle", strain="ICR/CD1", developmental_stage="neonatal", age_at_injury="P1", age_at_collection="P4", days_post_surgery=3, days_post_injury=3, time_point="3 days post MI")
        self._annotate(sample, "GSM4226355", "P1D3MI", metadata)
        qc = pd.read_csv(dataset_dir / "GSM4226355_singlecell.csv", index_col="barcode", keep_default_na=False)
        qc = qc.reindex(sample.obs["barcode"])
        qc.index = sample.obs_names
        sample.obs = sample.obs.join(qc.add_prefix("qc_"))
        sample.uns["fragments_file"] = str(Path(dataset_dir.name) / "GSM4226355_fragments.tsv")
        return sample

    def load_GSE142365(self, save_data=False, filter_cells=False):
        cached = self._read_processed("GSE142365_counts", filter_cells, "GSE142365_ATAC_unique")
        if cached is not None:
            return cached
        sample = self._heart_atac(self.data_path / "GSE142365")
        return self._finish(sample, "GSE142365", "snATAC-seq", save_data, filter_cells=filter_cells)

    def _heart_rna(self, filter_cells=False):
        dataset_dir = self.data_path / "GSE142366"
        samples = [
            ("GSM3747856", "P1MID1", 1, 1, "MI"),
            ("GSM3747857", "P2Sham", 1, 1, "sham"),
            ("GSM3747858", "P1MID3", 1, 3, "MI"),
            ("GSM3747859", "P4Sham", 1, 3, "sham"),
            ("GSM3747860", "P8MID1", 8, 1, "MI"),
            ("GSM3747861", "P9Sham", 8, 1, "sham"),
            ("GSM3747862", "P8MID3", 8, 3, "MI"),
            ("GSM3747863", "P11Sham", 8, 3, "sham"),
        ]
        loaded = []
        for sample_id, name, age, days, condition in samples:
            sample = self._matrix(dataset_dir, f"{sample_id}_{name}_filtered_gene_bc_matrices_")
            metadata = dict(condition=condition, tissue="ventricle", strain="ICR/CD1", developmental_stage="neonatal", age_at_surgery=f"P{age}", age_at_collection=f"P{age + days}", days_post_surgery=days, time_point=f"{days} days post {condition}", cell_type_reported="cardiomyocyte nuclei")
            if condition == "MI":
                metadata.update(age_at_injury=f"P{age}", days_post_injury=days)
            self._annotate(sample, sample_id, name, metadata)
            if filter_cells:
                self._rna_qc(sample, "GSE130699")
            loaded.append(sample)
        return ad.concat(loaded, join="inner", merge="first")

    def load_GSE142366(self, save_data=False, filter_cells=False):
        """Return {"RNA": AnnData, "ATAC": AnnData}; bulk RNA is not present locally."""
        rna = self._read_processed("GSE142366_RNA_counts", filter_cells)
        atac = self._read_processed("GSE142366_ATAC_counts", filter_cells)
        if rna is not None and atac is not None:
            return {"RNA": rna, "ATAC": atac}
        del rna, atac
        rna = self._finish(self._heart_rna(filter_cells), "GSE142366", "snRNA-seq", save_data, "RNA_counts", filter_cells)
        atac = self._finish(self._heart_atac(self.data_path / "GSE142366"), "GSE142366", "snATAC-seq", save_data, "ATAC_counts", filter_cells)
        return {"RNA": rna, "ATAC": atac}

    def load_GSE143888(self, save_data=False, filter_cells=False):
        cached = self._read_processed("GSE143888_counts", filter_cells, "GSE143888_RNA_unique")
        if cached is not None:
            return cached
        dataset_dir = self.data_path / "GSE143888"
        samples = [("GSM4276219", "UA_BRI232", None), ("GSM4276220", "11dpa_BRI230", 11), ("GSM4276221", "12dpa_BRI074", 12), ("GSM4276222", "14dpa_BRI206", 14), ("GSM4276223", "17dpa_BRI231", 17)]
        loaded = []
        for sample_id, name, days in samples:
            sample = self._matrix(dataset_dir, f"{sample_id}_{name}_")
            metadata = dict(condition="unamputated" if days is None else "regenerating", tissue="digit tip", strain="FVB/NJ", genotype="wildtype", developmental_stage="adult", age_reported="6 weeks", sex="male", days_post_amputation=np.nan if days is None else float(days), time_point="unamputated" if days is None else f"{days} dpa")
            self._annotate(sample, sample_id, name, metadata)
            if filter_cells:
                self._rna_qc(sample, "GSE143888")
            loaded.append(sample)
        return self._finish(ad.concat(loaded, join="inner", merge="first"), "GSE143888", "scRNA-seq", save_data, filter_cells=filter_cells)

    def _text_matrix(self, path, delimiter, features_in_rows):
        # Read one row at a time so the large text tables stay sparse in memory.
        rows = []
        row_names = []
        with path.open() as stream:
            reader = csv.reader(stream, delimiter=delimiter)
            columns = next(reader)
            if columns[0] == "":
                columns = columns[1:]
            for row in reader:
                row_names.append(row[0])
                values = np.array(row[1:], dtype=float)
                rows.append(csr_matrix(values.reshape(1, -1)))
        matrix = vstack(rows, format="csr")
        cells = row_names
        features = columns
        if features_in_rows:
            matrix = matrix.T.tocsr()
            cells = columns
            features = row_names
        return ad.AnnData(matrix, obs=pd.DataFrame(index=pd.Index(cells, name="cell_id")), var=pd.DataFrame(index=pd.Index(features, name="feature_id")))

    def load_GSE145980(self, save_data=False, filter_cells=False):
        cached = self._read_processed("GSE145980_counts", filter_cells, "GSE145980_RNA_unique")
        if cached is not None:
            return cached
        dataset_dir = self.data_path / "GSE145980"
        samples = [("wildtype", ",", "wild type"), ("kit_mutant", " ", "kita(w34b2);kitb(sa15356)")]
        # GSM4340645/47/49 have contradictory GEO titles and treatment fields.
        records = {"wt_unjuried_1": ("GSM4340637", None), "wt_unjuried_2": ("GSM4340638", None), "wt_2dpi_1": ("GSM4340639", 2), "wt_2dpi_2": ("GSM4340640", 2), "wt_7dpi_1": ("GSM4340641", 7), "wt_7dpi_2": ("GSM4340642", 7), "wt_14dpi": ("GSM4340643", 14), "kit_unjuried": ("GSM4340644", None), "kit_2dpi_1": ("GSM4340645", None), "kit_2dpi_2": ("GSM4340646", 2), "kit_7dpi_1": ("GSM4340647", None), "kit_7dpi_2": ("GSM4340648", 7), "kit_14dpi_1": ("GSM4340649", None), "kit_14dpi_2": ("GSM4340650", 14)}
        loaded = []
        for name, delimiter, genotype in samples:
            sample = self._text_matrix(dataset_dir / f"GSE145980_zebrafish_nonCM_{name}_scRNA_raw_count_matrix.csv", delimiter, True)
            sample.var["gene_symbol"] = sample.var_names
            names = sample.obs_names.str.rsplit("_", n=1).str[0]
            for sample_name in names.unique():
                part = sample[names == sample_name].copy()
                sample_id, days = records[sample_name]
                part.obs["input_cell_id"] = part.obs_names
                part.obs["barcode"] = part.obs_names.str.rsplit("_", n=1).str[-1]
                uninjured = "unjuried" in sample_name
                condition = None
                time_point = None
                if uninjured:
                    condition = "uninjured"
                    time_point = "uninjured"
                elif days is not None:
                    condition = "injured"
                    time_point = f"{days} dpi"
                metadata = dict(genotype=genotype, tissue="heart", developmental_stage="adult", age_reported="4-6 months", condition=condition, days_post_injury=np.nan if days is None else float(days), time_point=time_point, cell_type_reported="cardiac non-cardiomyocytes")
                self._annotate(part, sample_id, sample_name, metadata)
                if filter_cells:
                    self._rna_qc(part, "GSE145980")
                loaded.append(part)
        sample = ad.concat(loaded, join="inner", merge="first")
        sample.uns["feature_id_type"] = "Supplied gene symbols; stable gene IDs unavailable"
        sample.uns["metadata_uncertainties"] = "No stable-ID mapping supplied. GSM4340645, GSM4340647, GSM4340649 have conflicting GEO title/treatment fields; condition and time after injury left missing. Age is reported without injury/collection distinction."
        return self._finish(sample, "GSE145980", "scRNA-seq", save_data, filter_cells=filter_cells)

    def load_GSE153479(self, save_data=False, filter_cells=False):
        cached = self._read_processed("GSE153479_counts", filter_cells, "GSE153479_ATAC_unique")
        if cached is not None:
            return cached
        dataset_dir = self.data_path / "GSE153479"
        sample = self._h5(dataset_dir / "GSE153479_filtered_peak_bc_matrix.h5", peaks=True)
        sample.obs["barcode"] = sample.obs_names
        description = pd.read_csv(dataset_dir / "GSE153479_description.txt", sep="\t", dtype=str)
        expected = {"P1D3MI": ("GSM4644945", 1, "MI"), "P1D3Sham": ("GSM4644946", 1, "sham"), "P8D3MI": ("GSM4644947", 8, "MI"), "P8D3Sham": ("GSM4644948", 8, "sham")}
        suffixes = "-" + sample.obs_names.str.rsplit("-", n=1).str[-1]
        qc = pd.read_csv(dataset_dir / "GSE153479_singlecell.csv", index_col="barcode", keep_default_na=False)
        qc = qc.reindex(sample.obs["barcode"])
        qc.index = sample.obs_names
        sample.obs = sample.obs.join(qc.add_prefix("qc_"))
        loaded = []
        for name, suffix in zip(description["Name"], description["Cell Barcode Suffix"]):
            sample_id, age, condition = expected[name]
            part = sample[suffixes == suffix].copy()
            metadata = dict(condition=condition, tissue="ventricle", strain="ICR/CD1", developmental_stage="neonatal", age_at_surgery=f"P{age}", age_at_collection=f"P{age + 3}", days_post_surgery=3, time_point=f"3 days post {condition}")
            if condition == "MI":
                metadata.update(age_at_injury=f"P{age}", days_post_injury=3)
            loaded.append(self._annotate(part, sample_id, name, metadata))
        result = ad.concat(loaded, join="inner", merge="first")
        result.uns.update(sample.uns)
        result.uns["fragments_file"] = "GSE153479/GSE153479_fragments.tsv"
        if filter_cells:
            if result.obs[["qc_blacklist_region_fragments", "qc_peak_region_fragments"]].isna().any().any():
                raise ValueError("GSE153479: missing barcode-matched blacklist QC")
            result.obs["peak_counts"] = np.asarray(result.X.sum(axis=1)).ravel()
            result.obs["blacklist_fraction"] = result.obs["qc_blacklist_region_fragments"] / result.obs["qc_peak_region_fragments"].replace(0, np.nan)
            result.obs["qc_reason"] = ""
            result.obs.loc[result.obs["peak_counts"] < 5000, "qc_reason"] += "low peak counts; "
            result.obs.loc[result.obs["peak_counts"] > 40000, "qc_reason"] += "high peak counts; "
            result.obs.loc[result.obs["blacklist_fraction"] > 0.05, "qc_reason"] += "high blacklist fraction; "
        return self._finish(result, "GSE153479", "scATAC-seq", save_data, filter_cells=filter_cells)

    def _neonatal_rna(self, dataset_id, filter_cells=False):
        dataset_dir = self.data_path / dataset_id
        samples = [("GSM4644949", "P1_1MI", 1, 1, "MI"), ("GSM4644950", "P1_1Sham", 1, 1, "sham"), ("GSM4644951", "P1_3MI", 1, 3, "MI"), ("GSM4644952", "P1_3Sham", 1, 3, "sham"), ("GSM4644953", "P8_1MI", 8, 1, "MI"), ("GSM4644954", "P8_1Sham", 8, 1, "sham"), ("GSM4644955", "P8_3MI", 8, 3, "MI"), ("GSM4644956", "P8_3Sham", 8, 3, "sham")]
        loaded = []
        for sample_id, name, age, days, condition in samples:
            sample = self._matrix(dataset_dir, f"{sample_id}_{name}_")
            metadata = dict(condition=condition, tissue="ventricle", strain="ICR/CD1", developmental_stage="neonatal", age_at_surgery=f"P{age}", age_at_collection=f"P{age + days}", days_post_surgery=days, time_point=f"{days} days post {condition}")
            if condition == "MI":
                metadata.update(age_at_injury=f"P{age}", days_post_injury=days)
            self._annotate(sample, sample_id, name, metadata)
            if filter_cells:
                self._rna_qc(sample, "GSE153480")
            loaded.append(sample)
        return ad.concat(loaded, join="inner", merge="first")

    def load_GSE153480(self, save_data=False, filter_cells=False):
        cached = self._read_processed("GSE153480_counts", filter_cells, "GSE153480_RNA_unique")
        if cached is not None:
            return cached
        return self._finish(self._neonatal_rna("GSE153480", filter_cells), "GSE153480", "scRNA-seq", save_data, filter_cells=filter_cells)

    def load_GSE153481(self, save_data=False, filter_cells=False):
        """Return the locally supplied RNA subset; ATAC is in GSE153479."""
        cached = self._read_processed("GSE153481_RNA_counts", filter_cells)
        if cached is not None:
            return {"RNA": cached}
        sample = self._neonatal_rna("GSE153481", filter_cells)
        sample.uns["missing_local_assays"] = "ATAC matrices absent in GSE153481; load_GSE153479 provides the ATAC subseries"
        return {"RNA": self._finish(sample, "GSE153481", "scRNA-seq", save_data, "RNA_counts", filter_cells)}

    def _skin_original_rna(self, sample_ids=None, filter_cells=False):
        dataset_dir = self.data_path / "GSE155678"
        samples = [("GSM2910017", "sample_1", "large wound center", 14), ("GSM2910018", "sample_2", "large wound peripheral", 14), ("GSM2910019", "sample_3", "small wound", 14), ("GSM2910020", "sample_4", "uninjured", None), ("GSM3187761", "sample_5", "large wound center", 18), ("GSM3187762", "sample_6", "large wound peripheral", 18), ("GSM3187763", "sample_7", "small wound", 8)]
        loaded = []
        for sample_id, name, condition, days in samples:
            if sample_ids is not None and sample_id not in sample_ids:
                continue
            sample = self._matrix(dataset_dir, f"{sample_id}_{name}_")
            metadata = dict(condition=condition, tissue="skin", genotype="Hic1CreERT2:TDTmt", strain="C57BL/6J", reporter_selection="tdTomato-positive", days_post_injury=np.nan if days is None else float(days), time_point="uninjured" if days is None else f"{days} dpi")
            self._annotate(sample, sample_id, name, metadata)
            if filter_cells:
                self._rna_qc(sample, "GSE108677")
            loaded.append(sample)
        return ad.concat(loaded, join="inner", merge="first")

    def _skin_td_rna(self, sample_ids=None, filter_cells=False):
        dataset_dir = self.data_path / "GSE155678"
        aligned = [("GSM4797739", "D14_LWCpos", "large wound center", 14, "GSM2910017"), ("GSM4797740", "D14_LWPpos", "large wound peripheral", 14, "GSM2910018"), ("GSM4797741", "D14_SWpos", "small wound", 14, "GSM2910019"), ("GSM4797742", "Uninjured_pos", "uninjured", None, "GSM2910020"), ("GSM4797743", "D18_LWCpos", "large wound center", 18, "GSM3187761"), ("GSM4797744", "D18_LWPpos", "large wound peripheral", 18, "GSM3187762"), ("GSM4797745", "D8_SWpos", "small wound", 8, "GSM3187763"), ("GSM4797746", "D14_LWCneg", "large wound center", 14, None), ("GSM4797747", "D14_LWPneg", "large wound peripheral", 14, None)]
        loaded = []
        for sample_id, name, condition, days, original in aligned:
            if sample_ids is not None and sample_id not in sample_ids:
                continue
            ending = "filtered_feature_bc_matrix.h5" if name.endswith("neg") else "filtered_gene_bc_matrices_h5.h5"
            sample = self._h5(dataset_dir / f"{sample_id}_{name}_aligned_to_tdT_{ending}")
            metadata = dict(condition=condition, tissue="skin", genotype="Hic1CreERT2:TDTmt", strain="C57BL/6J", reporter_selection="tdTomato-negative" if name.endswith("neg") else "tdTomato-positive", original_alignment_sample_id=original, reference="tdTomato custom reference", days_post_injury=np.nan if days is None else float(days), time_point="uninjured" if days is None else f"{days} dpi")
            self._annotate(sample, sample_id, name, metadata)
            if filter_cells:
                self._rna_qc(sample, "GSE108677")
            loaded.append(sample)
        td_rna = ad.concat(loaded, join="inner", merge="first")
        td_rna.uns["alignment_note"] = "Positive libraries are alternative alignments of RNA libraries; do not concatenate RNA and RNA_tdTomato"
        return td_rna

    def _skin_atac(self):
        dataset_dir = self.data_path / "GSE155678"
        atac = self._matrix(dataset_dir, "GSM3790766_sample_1_", "peaks.bed", True)
        self._annotate(atac, "GSM3790766", "D14 Large Wound Center", dict(condition="large wound center", tissue="skin wound", genotype="Hic1CreERT2:TDTmt", strain="C57BL/6J", days_post_injury=14, time_point="14 dpi"))
        return atac

    def load_GSE155678(self, save_data=False, filter_cells=False):
        """Keep all original RNA, tdTomato alignments, and ATAC available."""
        rna = self._read_processed("GSE155678_RNA_counts", filter_cells)
        td_rna = self._read_processed("GSE155678_RNA_tdTomato_counts", filter_cells)
        atac = self._read_processed("GSE155678_ATAC_counts", filter_cells)
        if rna is not None and td_rna is not None and atac is not None:
            return {"RNA": rna, "RNA_tdTomato": td_rna, "ATAC": atac}
        del rna, td_rna, atac
        rna = self._finish(self._skin_original_rna(filter_cells=filter_cells), "GSE155678", "scRNA-seq", save_data, "RNA_counts", filter_cells)
        td_rna = self._finish(self._skin_td_rna(filter_cells=filter_cells), "GSE155678", "scRNA-seq", save_data, "RNA_tdTomato_counts", filter_cells)
        atac = self._finish(self._skin_atac(), "GSE155678", "scATAC-seq", save_data, "ATAC_counts", filter_cells)
        return {"RNA": rna, "RNA_tdTomato": td_rna, "ATAC": atac}

    def load_GSE215986(self, save_data=False, filter_cells=False):
        cached = self._read_processed("GSE215986_counts", filter_cells, "GSE215986_ATAC_unique")
        if cached is not None:
            return cached
        path = self.data_path / "GSE215986" / "GSE215986_scATACseq_raw_peak_count_matrix.csv"
        sample = self._text_matrix(path, ",", False)
        sample.obs["barcode"] = sample.obs_names
        sample.obs["input_row"] = np.arange(sample.n_obs) + 2
        # Row suffixes distinguish cells without guessing their biological sample.
        sample.obs_names = sample.obs_names + "_row" + sample.obs["input_row"].astype(str).to_numpy()
        self._annotate(sample, "GSE215986_pooled", "pooled; sample assignment unavailable", dict(tissue="heart", genotype="wild type"))
        sample.uns["metadata_uncertainties"] = "Study includes 0, 2, 7, 14 days post amputation; no barcode-to-sample key supplied. Condition, time point and individual GSM assignment left missing."
        return self._finish(sample, "GSE215986", "scATAC-seq", save_data, filter_cells=filter_cells)

    def load_GSE261907(self, save_data=False, filter_cells=False):
        """Return combined RNA and ATAC keyed by sample ID (incompatible peak sets)."""
        dataset_dir = self.data_path / "GSE261907"
        samples = [("GSM8153932", "0dpa1", 0), ("GSM8153933", "0dpa2", 0), ("GSM8153934", "1dpa1", 1), ("GSM8153935", "1dpa2", 1), ("GSM8153936", "2dpa1", 2), ("GSM8153937", "2dpa2", 2), ("GSM8153938", "4dpa1", 4), ("GSM8153939", "4dpa2", 4), ("GSM8153940", "6dpa1", 6), ("GSM8153941", "6dpa2", 6)]
        rna_cached = self._read_processed("GSE261907_RNA_counts", filter_cells, "GSE261907_RNA_unique")
        atac_cached = {}
        if rna_cached is not None:
            for sample_id, name, days in samples:
                sample = self._read_processed(f"GSE261907_ATAC_{sample_id}_counts", filter_cells, f"GSE261907_ATAC_{sample_id}_unique")
                if sample is None:
                    break
                expected_cells = rna_cached.obs_names[rna_cached.obs["sample_id"] == sample_id]
                if not sample.obs_names.equals(expected_cells):
                    raise ValueError(f"{sample_id}: processed RNA and ATAC cell IDs differ; rebuild with use_processed=False")
                atac_cached[sample_id] = sample
            if len(atac_cached) == len(samples):
                return {"RNA": rna_cached, "ATAC": atac_cached}
        # Rebuild paired modalities together if any part of their cache is missing.
        del rna_cached, atac_cached
        sample = None
        rna, atac = [], {}
        for number, (sample_id, name, days) in enumerate(samples):
            sample = self._matrix(dataset_dir, f"{sample_id}_{name}_", "features.tsv")
            metadata = dict(condition="pre-injury" if days == 0 else "regenerating", tissue="caudal fin", developmental_stage="adult", days_post_amputation=days, time_point=f"{days} dpa", replicate=int(name[-1]), atac_geo_sample_id=f"GSM{8153942 + number}")
            self._annotate(sample, sample_id, name, metadata)
            rna_sample = sample[:, sample.var["feature_types"] == "Gene Expression"].copy()
            peaks = sample[:, sample.var["feature_types"] == "Peaks"].copy()
            fragment_path = dataset_dir / f"GSM{8153942 + number}_{name}_atac_fragments.tsv"
            peaks.uns["fragments_file"] = str(Path(dataset_dir.name) / fragment_path.name)
            peaks.uns["fragment_index_note"] = "Supplied .gz.tbi indices do not index unpacked .tsv files; originals preserved on disk"
            peaks.uns["feature_alignment_note"] = "Sample-specific peak intervals have no shared intersection across all samples; retained separately without re-quantification"
            if filter_cells:
                self._rna_qc(rna_sample, "GSE261907")
                peaks.obs["qc_reason"] = rna_sample.obs["qc_reason"]
                features = np.asarray((peaks.X > 0).sum(axis=0)).ravel() >= 5
                peaks.obs["qc_total_counts"] = np.asarray(peaks.X[:, features].sum(axis=1)).ravel()
                upper = 500000 if sample_id == "GSM8153941" else 200000
                peaks.obs.loc[peaks.obs["qc_total_counts"] <= 1000, "qc_reason"] += "low ATAC counts; "
                peaks.obs.loc[peaks.obs["qc_total_counts"] >= upper, "qc_reason"] += "high ATAC counts; "
                # shortcut: reuse reviewed fragment-length counts; recompute them if the source fragments change.
                metrics_path = self.processed_path / "qc_review" / f"GSE261907_ATAC_{sample_id}_fragment_length_metrics.csv"
                if not metrics_path.is_file():
                    metrics_path = self.input_processed_path / "qc_review" / f"GSE261907_ATAC_{sample_id}_fragment_length_metrics.csv"
                if metrics_path.is_file():
                    metrics = pd.read_csv(metrics_path, index_col="barcode")
                    if not metrics.index.is_unique:
                        raise ValueError(f"{sample_id}: duplicate barcodes in fragment-length metrics")
                    metrics = metrics.reindex(peaks.obs["barcode"])
                    if metrics.isna().any().any() or (metrics["nucleosome_free_fragments"] == 0).any():
                        raise ValueError(f"{sample_id}: unmatched barcodes or undefined nucleosome signal")
                    peaks.obs["nucleosome_signal"] = (metrics["mononucleosome_fragments"] / metrics["nucleosome_free_fragments"]).to_numpy()
                    peaks.obs.loc[peaks.obs["nucleosome_signal"] >= 2, "qc_reason"] += "high nucleosome signal; "
                    rna_sample.obs["nucleosome_signal"] = peaks.obs["nucleosome_signal"]
                rna_sample.obs["qc_reason"] = peaks.obs["qc_reason"]
            rna.append(rna_sample)
            atac[sample_id] = self._finish(peaks, "GSE261907", "snATAC-seq", save_data, f"ATAC_{sample_id}_counts", filter_cells)
            del sample, peaks, rna_sample
        rna_result = ad.concat(rna, join="inner", merge="first")
        rna.clear()
        rna_result = self._finish(rna_result, "GSE261907", "snRNA-seq", save_data, "RNA_counts", filter_cells)
        return {"RNA": rna_result, "ATAC": atac}

    def load_GSE306419(self, save_data=False, filter_cells=False):
        cached = self._read_processed("GSE306419_counts", filter_cells, "GSE306419_RNA_unique")
        if cached is not None:
            return cached
        dataset_dir = self.data_path / "GSE306419"
        samples = [("GSM9199072", "SID169367", None), ("GSM9199073", "SID169368", 2), ("GSM9199074", "SID169369", 4), ("GSM9199075", "SID169370", 6)]
        loaded = []
        for sample_id, name, days in samples:
            sample = self._matrix(dataset_dir, f"{sample_id}_{name}_", "features.tsv")
            metadata = dict(condition="unwounded" if days is None else "wounded", tissue="skin", genotype="wild type", developmental_stage="adult", days_post_injury=np.nan if days is None else float(days), time_point="unwounded" if days is None else f"{days} days post wounding")
            self._annotate(sample, sample_id, name, metadata)
            if filter_cells:
                self._rna_qc(sample, "GSE306419")
            loaded.append(sample)
        return self._finish(ad.concat(loaded, join="inner", merge="first"), "GSE306419", "scRNA-seq", save_data, filter_cells=filter_cells)

    def load_unique_datasets(self, save_data=False, filter_cells=False):
        """Load unique libraries; filter_cells applies the available rules in QC_RECOMMENDATIONS.md."""
        heart_rna = self._read_processed("GSE130699_RNA_unique", filter_cells)
        if heart_rna is None:
            heart_rna = self._finish(self._heart_rna(filter_cells), "GSE130699", "snRNA-seq", False, filter_cells=filter_cells)
        skin_rna = self._read_processed("GSE108677_RNA_mm10_unique", filter_cells)
        if skin_rna is None:
            skin_rna = self._finish(self._skin_original_rna(["GSM2910018", "GSM2910019", "GSM2910020", "GSM3187763"], filter_cells), "GSE108677", "scRNA-seq", False, filter_cells=filter_cells)
        skin_td_rna = self._read_processed("GSE108677_RNA_tdTomato_unique", filter_cells)
        if skin_td_rna is None:
            skin_td_rna = self._finish(self._skin_td_rna(["GSM4797739", "GSM4797743", "GSM4797744", "GSM4797746", "GSM4797747"], filter_cells), "GSE108677", "scRNA-seq", False, filter_cells=filter_cells)
        skin_atac = self._read_processed("GSE131600_ATAC_unique", filter_cells)
        if skin_atac is None:
            skin_atac = self._finish(self._skin_atac(), "GSE131600", "scATAC-seq", False, filter_cells=filter_cells)
        datasets = {
            "GSE135985_RNA": self.load_GSE135985(filter_cells=filter_cells),
            "GSE142365_ATAC": self.load_GSE142365(filter_cells=filter_cells),
            "GSE130699_RNA": heart_rna,
            "GSE143888_RNA": self.load_GSE143888(filter_cells=filter_cells),
            "GSE145980_RNA": self.load_GSE145980(filter_cells=filter_cells),
            "GSE153479_ATAC": self.load_GSE153479(filter_cells=filter_cells),
            "GSE153480_RNA": self.load_GSE153480(filter_cells=filter_cells),
            "GSE108677_RNA_mm10": skin_rna,
            "GSE108677_RNA_tdTomato": skin_td_rna,
            "GSE131600_ATAC": skin_atac,
            "GSE215986_ATAC": self.load_GSE215986(filter_cells=filter_cells),
            "GSE306419_RNA": self.load_GSE306419(filter_cells=filter_cells),
        }
        datasets["GSE108677_RNA_tdTomato"].uns["alignment_note"] = "Selected complete cell sets from three positive libraries and two distinct negative libraries; excluded alternatives are in dataset_overlap_manifest.md"
        multiome = self.load_GSE261907(filter_cells=filter_cells)
        datasets["GSE261907_RNA"] = multiome["RNA"]
        for sample_id, sample in multiome["ATAC"].items():
            datasets[f"GSE261907_ATAC_{sample_id}"] = sample

        study_aliases = {"GSE130699": "GSE142366", "GSE142365": "GSE142366", "GSE153479": "GSE153481", "GSE153480": "GSE153481", "GSE108677": "GSE155678", "GSE131600": "GSE155678"}
        sample_aliases = {"GSM2910018": "GSM4797740", "GSM2910019": "GSM4797741", "GSM2910020": "GSM4797742", "GSM3187763": "GSM4797745", "GSM4797739": "GSM2910017", "GSM4797743": "GSM3187761", "GSM4797744": "GSM3187762"}
        input_folders = {"GSE130699": "GSE142366", "GSE108677": "GSE155678", "GSE131600": "GSE155678"}
        for name, sample in datasets.items():
            study = sample.uns["dataset_id"]
            sample.obs["source_study_id"] = study
            sample.obs["source_sample_id"] = sample.obs["sample_id"].astype(str)
            if study == "GSE261907" and "ATAC" in sample.uns["assay"]:
                sample.obs["source_sample_id"] = sample.obs["atac_geo_sample_id"].astype(str)
            if study == "GSE215986":
                sample.obs["source_sample_id"] = pd.Categorical([None] * sample.n_obs)
            sample.obs["study_accession_aliases"] = study_aliases.get(study, "")
            sample.obs["sample_accession_aliases"] = sample.obs["sample_id"].astype(str).map(sample_aliases).fillna("")
            sample.obs["library_id"] = sample.obs["sample_id"].astype(str)
            if study == "GSE108677":
                for selected in ("GSM4797739", "GSM4797743", "GSM4797744"):
                    sample.obs.loc[sample.obs["sample_id"] == selected, "library_id"] = sample_aliases[selected]
            sample.uns["input_dataset_id"] = input_folders.get(study, study)
            sample.uns["overlap_manifest"] = "dataset_overlap_manifest.md"
            self._finish(sample, study, sample.uns["assay"], False)
            if save_data:
                ending = "unique_filtered" if filter_cells else "unique"
                output_path = self.processed_path / f"{name}_{ending}.h5ad"
                output_path.parent.mkdir(parents=True, exist_ok=True)
                sample.write_h5ad(output_path, compression="gzip")
        return datasets
