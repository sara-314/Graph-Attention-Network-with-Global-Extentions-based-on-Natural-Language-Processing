import torch
from torch import nn
from GATLayer import GATLayer
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool


class singleLayerGlobalNodeGAT(nn.Module):
    def __init__(self, input_features, features, output_features, heads, leaky_relu_slope, dropout, device, seed, model):
        super().__init__()
        self.layer1 = GATLayer(input_features=input_features, output_features=output_features, dropout=dropout, heads = heads, predict=True, leaky_relu_slope=leaky_relu_slope, device=device, seed=seed, model=model)
        self.linear = nn.Linear(in_features=output_features, out_features=1, bias=True)
        self.drop = nn.Dropout(p=dropout)
        self.norm1 = nn.BatchNorm1d(num_features=output_features)

    def forward(self, x, edge_index, batch, ptr, num_graphs):
        
        x, edge_index, ptr, batch, alpha = self.layer1(x, edge_index, ptr, batch, num_graphs, True)
        x = self.norm1(x)
        x = F.elu(x)
        x = self.drop(x)
        # returns the embeddings of the global node
        values, counts = torch.unique_consecutive(batch, return_counts=True)
        indices = torch.cumsum(counts, dim=0)
        indices = indices-1
        x = x[indices]
        x_after = x
        x = self.linear(x)
        x = x.squeeze(-1)

        return x, edge_index, x_after, alpha, batch