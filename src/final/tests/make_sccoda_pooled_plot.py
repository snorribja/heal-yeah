"""The scCODA pooled plot of the report (Fig. 3): full posterior of the pooled fit with a Normal(0, 1) prior,
fibroblast as reference. Redraws from the saved table, nothing is refit. Run from src/final/tests/.
Reads outputs/cell_type_growth/pooled/full_posterior/full_posterior_normal.csv (made by sccoda_full_posterior.run())
and writes outputs/report_figures/sccoda_pooled.png."""
import sys
sys.path.append("../modules")
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import sccoda_full_posterior

table = pd.read_csv(sccoda_full_posterior.OUTPUT_FOLDER / "full_posterior_normal.csv")
sccoda_full_posterior.plot(table)
print("Saved to", sccoda_full_posterior.FIGURE_FOLDER / "sccoda_pooled.png")
