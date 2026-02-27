import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

class WSIFeatureDataset(Dataset):
    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        Z = np.load(row["features_path"]).astype(np.float32)   # [N,d]
        P = np.load(row["coords_path"]).astype(np.float32)     # [N,2]
        y = int(row["label"])
        return {
            "Z": torch.from_numpy(Z),
            "P": torch.from_numpy(P),
            "y": torch.tensor(y, dtype=torch.long),
            "slide_id": row["slide_id"]
        }
