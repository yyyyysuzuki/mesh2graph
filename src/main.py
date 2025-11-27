from pathlib import Path
import load_gmsh_to_pyg as lgp
import toolbox as tb

PTH_MSH1 = Path("../data/meshdata.msh1")
data     = lgp.load_gmsh_to_pyg(PTH_MSH1)
tb.plot_pyg_graph(data, data.pos, data.x[:,0], data.x[:,0].min(), data.x[:,0].max(), "../result/ex.png")
print("done")