"""The scCODA pooled plot with the changes pooled over several reference cell types (fibroblast, endothelial,
mural), so fibroblast gets a value too. Fits the Normal-prior pooled model once per reference that has no saved
draws yet (about half a minute each), then pools the runs. Run from src/final/tests/.
Writes outputs/cell_type_growth/pooled/full_posterior/several_references/ and
outputs/report_figures/sccoda_pooled_several_references.png."""
import sys
sys.path.append("../modules")
import matplotlib
matplotlib.use("Agg")
import sccoda_full_posterior

pooled, runs = sccoda_full_posterior.run_several_references()
sccoda_full_posterior.plot_several_references(pooled, runs)
print("Saved to", sccoda_full_posterior.FIGURE_FOLDER / "sccoda_pooled_several_references.png")
