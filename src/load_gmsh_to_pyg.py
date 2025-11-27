import torch
from torch_geometric.data import Data

def load_gmsh_to_pyg(path: str) -> Data:
    """
    Gmsh v1 形式 ($NOD / $ELM) の .msh ファイルを
    PyTorch Geometric の Data に変換する．

    - ノード → pos, x
    - 要素から辺をつくって edge_index (無向グラフ)
    """

    with open(path, "r") as f:
        lines = f.read().splitlines()
    
    nodes    = {}
    elements = []
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        # ---$NOD セクション（ノード）---
        if line == "$NOD":
            n_nodes = int(lines[i+1].strip())
            for j in range(n_nodes):
                parts      = lines[i + 2 + j].split()
                nid        = int(parts[0])
                x, y, z    = map(float, parts[1:4])
                nodes[nid] = (x, y, z)
            i += 2 + n_nodes
            continue #while文1行目に戻りlineを更新する目的の一文
        # ---$ELM セクション（要素）---
        if line == "$ELM":
            n_elems = int(lines[i + 1].strip())
            for j in range(n_elems):
                parts    = lines[i + 2 + j].split()
                elm_type = int(parts[1])
                if elm_type != 2:
                    continue
                nnode = int(parts[4])
                node_ids = list(map(int, parts[5:5 + nnode]))
                elements.append(node_ids)
            i += 2 + n_elems
            continue
        
        i += 1
    
    if not nodes:
        raise RuntimeError("No nodes ($NOD section) found in msh file.")
    if not elements:
        raise RuntimeError("No triangle elements (tpype=2) found in msh file.")
    
    # --- ノード ID -> 0 始まり index への変換 ---
    node_ids_sorted = sorted(nodes.keys())
    id2idx          = {nid: idx for idx, nid in enumerate(node_ids_sorted)}


    # --- pos (N,2) と x (N,2) を作成 （ここでは特徴量　＝　座標） ---
    N = len(node_ids_sorted)
    pos = torch.zeros((N, 2), dtype=torch.float32)

    for nid, (x_val, y_val, z_val) in nodes.items():
        idx = id2idx[nid]
        pos[idx, 0] = x_val
        pos[idx, 1] = y_val

    x = pos.clone()

    # --- 要素 index (Ne, 3)　を　0始まりで作成 ---
    elem_index_list = []
    for tri in elements:
        elem_index_list.append([id2idx[nid] for nid in tri])
    element_index = torch.tensor(elem_index_list, dtype=torch.long)

    # --- 要素から辺を作成（無向グラフ）---
    edge_set = set() # --- 重複する辺の発生を許容しながら set で排除している 脱帽 ---
    for a, b, c in element_index.tolist():
        for u, v in ((a,b), (b,c), (c, a)):
            if u == v:
                continue
            edge_set.add((u, v))
    if not edge_set:
        raise RuntimeError("No edges constructed from elements.")
    
    # --- set → tensor (2, E) ---
    edge_list        = sorted(edge_set)
    sender, receiver = zip(*edge_list) 
    edge_index       = torch.tensor([sender, receiver], dtype=torch.long)

    # --- PyG Data を作成 ---
    data = Data(
        x=x,
        pos=pos,
        edge_index=edge_index
    )
    data.elemnt_index = element_index

    return data






        
