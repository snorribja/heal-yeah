import sys
sys.path.append("../modules")
import matplotlib
matplotlib.use("Agg")
import sccoda_full_posterior

pooled, runs = sccoda_full_posterior.run_several_references()
sccoda_full_posterior.plot_several_references(pooled, runs)
print("Saved to", sccoda_full_posterior.FIGURE_FOLDER / "sccoda_pooled_several_references.png")
