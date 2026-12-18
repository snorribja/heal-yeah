import sys
sys.path.append("../modules")
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import sccoda_full_posterior

table = pd.read_csv(sccoda_full_posterior.OUTPUT_FOLDER / "full_posterior_normal.csv")
sccoda_full_posterior.plot(table)
print("Saved to", sccoda_full_posterior.FIGURE_FOLDER / "sccoda_pooled.png")
