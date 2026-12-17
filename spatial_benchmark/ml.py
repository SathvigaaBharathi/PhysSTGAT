"""Five published baselines with externally locked folds and training-only targets."""
import time
import numpy as np
import torch
from torch import nn, optim
from baselines import (
    RandomForestBaseline,
    VanillaRNNBaseline,
    LSTMBaseline,
    IsotropicGCNGRU,
    ConvLSTMBaseline
)

def build_local_patch_graph(p_rows: int, p_cols: int):
    """Builds isotropic 8-neighbor edges for a localized grid patch in < 1 ms."""
    srcs, dsts = [], []
    neighbors = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1)
    ]
    for r in range(p_rows):
        for c in range(p_cols):
            u = r * p_cols + c
            for dr, dc in neighbors:
                nr, nc = r + dr, c + dc
                if 0 <= nr < p_rows and 0 <= nc < p_cols:
                    v = nr * p_cols + nc
                    srcs.append(u)
                    dsts.append(v)
    return torch.tensor([srcs, dsts], dtype=torch.long)



def fit_fold(X_expanded, stations, train_idx, val_idx, train_depths, seed, fold, Y_MEAN, Y_STD, shape):
    device = torch.device("cpu")
    rows, cols = shape
    num_wells = len(stations)
    T, in_features = X_expanded.shape[1:]
    well_node_ids = stations.node_id.to_numpy()
    well_rows = stations.grid_row.to_numpy()
    well_cols = stations.grid_col.to_numpy()
    X_well_seqs = X_expanded[well_node_ids]
    train_positions = {wi: i for i, wi in enumerate(train_idx)}
    Y_train_scaled = (train_depths - Y_MEAN) / Y_STD
    oof_predictions = {name: np.full((num_wells, T), np.nan) for name in (
        "RandomForest", "VanillaRNN", "StandardLSTM", "IsotropicGCN_GRU", "ConvLSTM"
    )}
    patch_rad = 4
    patch_dim = 2 * patch_rad + 1  # 9x9 = 81 pixels
    X_convlstm_patches = []
    for r, c in zip(well_rows, well_cols):
        r_min, r_max = r - patch_rad, r + patch_rad + 1
        c_min, c_max = c - patch_rad, c + patch_rad + 1
        
        r_slice = np.clip(np.arange(r_min, r_max), 0, rows - 1)
        c_slice = np.clip(np.arange(c_min, c_max), 0, cols - 1)
        grid_r, grid_c = np.meshgrid(r_slice, c_slice, indexing='ij')
        node_patch_ids = (grid_r * cols + grid_c).flatten()
        
        p_feat = X_expanded[node_patch_ids].view(patch_dim, patch_dim, T, in_features)
        p_feat = p_feat.permute(2, 3, 0, 1)  # [T, in_features, H=9, W=9]
        X_convlstm_patches.append(p_feat)
    X_convlstm_patches = torch.stack(X_convlstm_patches, dim=0)  # [15, 29, 13, 9, 9]

    # Pre-extract PyG Data for Isotropic GCN (9x9 local patch graph, 81 nodes)
    local_patch_edge_index = build_local_patch_graph(patch_dim, patch_dim)
    target_local_idx = patch_rad * patch_dim + patch_rad  # Center node: 4*9 + 4 = 40
    pyg_well_data_list = []
    for r, c, nid in zip(well_rows, well_cols, well_node_ids):
        r_min, r_max = r - patch_rad, r + patch_rad + 1
        c_min, c_max = c - patch_rad, c + patch_rad + 1
        
        r_slice = np.clip(np.arange(r_min, r_max), 0, rows - 1)
        c_slice = np.clip(np.arange(c_min, c_max), 0, cols - 1)
        grid_r, grid_c = np.meshgrid(r_slice, c_slice, indexing='ij')
        node_patch_ids = (grid_r * cols + grid_c).flatten()
        
        x_sub = X_expanded[node_patch_ids]  # [81, 29, 13]
        pyg_well_data_list.append({
            'x': x_sub,
            'edge_index': local_patch_edge_index,
            'target_idx': target_local_idx
        })

    # 1. Random Forest Tabular Baseline
    # ---------------------------------------------------------------------
    t0 = time.time()
    rf_train_X, rf_train_y = [], []
    for wi in train_idx:
        for t_step in range(T):
            feat = X_well_seqs[wi, t_step, :].numpy()
            rf_train_X.append(feat)
            rf_train_y.append(train_depths[train_positions[wi], t_step])
    rf_train_X = np.array(rf_train_X)
    rf_train_y = np.array(rf_train_y)

    rf = RandomForestBaseline(n_estimators=100, max_depth=8, random_state=seed + fold)
    rf.fit(rf_train_X, rf_train_y)

    for vi in val_idx:
        val_feat = X_well_seqs[vi].numpy()  # [29, 13]
        oof_predictions["RandomForest"][vi] = rf.predict(val_feat)
    print(f"  [OK] RandomForest trained and evaluated ({time.time() - t0:.2f}s)", flush=True)

    # ---------------------------------------------------------------------
    # 2. Vanilla RNN Baseline
    # ---------------------------------------------------------------------
    t0 = time.time()
    torch.manual_seed(seed + fold)
    rnn_model = VanillaRNNBaseline(in_features=in_features, hidden_dim=64, num_layers=2).to(device)
    optimizer = optim.Adam(rnn_model.parameters(), lr=0.01, weight_decay=1e-5)
    criterion = nn.MSELoss()

    train_x_tensor = X_well_seqs[train_idx].to(device)  # [N_tr, 29, 13]
    train_y_tensor = torch.tensor(Y_train_scaled[:, :, None], dtype=torch.float32).to(device)

    rnn_model.train()
    for epoch in range(60):
        optimizer.zero_grad()
        pred = rnn_model(train_x_tensor)
        loss = criterion(pred, train_y_tensor)
        loss.backward()
        optimizer.step()

    rnn_model.eval()
    with torch.no_grad():
        val_x_tensor = X_well_seqs[val_idx].to(device)
        val_pred_scaled = rnn_model(val_x_tensor).cpu().numpy().squeeze(-1)
        oof_predictions["VanillaRNN"][val_idx] = (val_pred_scaled * Y_STD) + Y_MEAN
    print(f"  [OK] VanillaRNN trained and evaluated ({time.time() - t0:.2f}s)", flush=True)

    # ---------------------------------------------------------------------
    # 3. Standard LSTM Baseline
    # ---------------------------------------------------------------------
    t0 = time.time()
    torch.manual_seed(seed + fold)
    lstm_model = LSTMBaseline(in_features=in_features, hidden_dim=64, num_layers=2).to(device)
    optimizer = optim.Adam(lstm_model.parameters(), lr=0.01, weight_decay=1e-5)

    lstm_model.train()
    for epoch in range(60):
        optimizer.zero_grad()
        pred = lstm_model(train_x_tensor)
        loss = criterion(pred, train_y_tensor)
        loss.backward()
        optimizer.step()

    lstm_model.eval()
    with torch.no_grad():
        val_pred_scaled = lstm_model(val_x_tensor).cpu().numpy().squeeze(-1)
        oof_predictions["StandardLSTM"][val_idx] = (val_pred_scaled * Y_STD) + Y_MEAN
    print(f"  [OK] StandardLSTM trained and evaluated ({time.time() - t0:.2f}s)", flush=True)

    # ---------------------------------------------------------------------
    # 4. Isotropic GCN + GRU Baseline
    # ---------------------------------------------------------------------
    t0 = time.time()
    torch.manual_seed(seed + fold)
    gcn_model = IsotropicGCNGRU(in_features=in_features, hidden_dim=64).to(device)
    optimizer = optim.Adam(gcn_model.parameters(), lr=0.005, weight_decay=1e-5)

    gcn_model.train()
    for epoch in range(30):
        optimizer.zero_grad()
        loss = 0.0
        for wi in train_idx:
            pdata = pyg_well_data_list[wi]
            x_in = pdata['x'].to(device)
            eidx = pdata['edge_index'].to(device)
            tgt_idx = pdata['target_idx']
            y_true = torch.tensor(Y_train_scaled[train_positions[wi], :], dtype=torch.float32).to(device)

            pred_seq = gcn_model(x_in, eidx)  # [81, 29, 1]
            pred_well = pred_seq[tgt_idx, :, 0]
            loss += criterion(pred_well, y_true)
        loss = loss / len(train_idx)
        loss.backward()
        optimizer.step()

    gcn_model.eval()
    with torch.no_grad():
        for vi in val_idx:
            pdata = pyg_well_data_list[vi]
            x_in = pdata['x'].to(device)
            eidx = pdata['edge_index'].to(device)
            tgt_idx = pdata['target_idx']
            pred_seq = gcn_model(x_in, eidx).cpu().numpy()
            pred_scaled = pred_seq[tgt_idx, :, 0]
            oof_predictions["IsotropicGCN_GRU"][vi] = (pred_scaled * Y_STD) + Y_MEAN
    print(f"  [OK] IsotropicGCN_GRU trained and evaluated ({time.time() - t0:.2f}s)", flush=True)

    # ---------------------------------------------------------------------
    # 5. ConvLSTM Baseline
    # ---------------------------------------------------------------------
    t0 = time.time()
    torch.manual_seed(seed + fold)
    convlstm_model = ConvLSTMBaseline(in_channels=in_features, hidden_channels=32).to(device)
    optimizer = optim.Adam(convlstm_model.parameters(), lr=0.005, weight_decay=1e-5)

    conv_train_x = X_convlstm_patches[train_idx].to(device)  # [N_tr, 29, 13, 9, 9]
    center_r, center_c = patch_rad, patch_rad
    conv_train_y = torch.tensor(Y_train_scaled[:, :, None, None, None], dtype=torch.float32).to(device)

    convlstm_model.train()
    for epoch in range(25):
        optimizer.zero_grad()
        out_grid = convlstm_model(conv_train_x)  # [N_tr, 29, 1, 9, 9]
        out_center = out_grid[:, :, 0, center_r, center_c]  # [N_tr, 29]
        loss = criterion(out_center, conv_train_y[:, :, 0, 0, 0])
        loss.backward()
        optimizer.step()

    convlstm_model.eval()
    with torch.no_grad():
        conv_val_x = X_convlstm_patches[val_idx].to(device)
        val_out_grid = convlstm_model(conv_val_x).cpu().numpy()  # [N_val, 29, 1, 9, 9]
        val_pred_scaled = val_out_grid[:, :, 0, center_r, center_c]
        oof_predictions["ConvLSTM"][val_idx] = (val_pred_scaled * Y_STD) + Y_MEAN
    print(f"  [OK] ConvLSTM trained and evaluated ({time.time() - t0:.2f}s)", flush=True)

    return {key: value[val_idx] for key, value in oof_predictions.items()}
