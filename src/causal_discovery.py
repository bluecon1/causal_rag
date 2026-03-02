from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.GraphUtils import GraphUtils

def run_pc(df):
    data = df.to_numpy()
    cg = pc(data)
    graph = cg.G
    return graph
