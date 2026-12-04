from torch import nn
from GATLayer import GATLayer
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool


class fourLayerGAT(nn.Module):
    def __init__(self, input_features, features, output_features, heads, leaky_relu_slope, dropout, device, seed, model):
        super().__init__()
        self.layer1 = GATLayer(input_features=input_features, output_features=3*features, dropout=dropout, heads = heads, predict=False, leaky_relu_slope=leaky_relu_slope, device=device, seed=seed, model=model)
        self.layer2 = GATLayer(input_features=3*features, output_features=2*features, dropout=dropout, heads = heads, predict = False ,leaky_relu_slope=leaky_relu_slope, device=device, seed=seed, model=model)
        self.layer3 = GATLayer(input_features=2*features, output_features=features, dropout=dropout, heads = heads, predict = False ,leaky_relu_slope=leaky_relu_slope, device=device, seed=seed, model=model)
        self.layer4 = GATLayer(input_features=features, output_features=output_features, dropout=dropout, heads = heads, predict = True ,leaky_relu_slope=leaky_relu_slope, device=device, seed=seed, model=model)

        self.linear = nn.Linear(in_features=output_features, out_features=1, bias=True)
        self.drop = nn.Dropout(p=dropout)
        self.norm1 = nn.BatchNorm1d(num_features=3*features)
        self.norm2 = nn.BatchNorm1d(num_features=2*features)
        self.norm3 = nn.BatchNorm1d(num_features=features)
        self.norm4 = nn.BatchNorm1d(num_features=output_features)



    def forward(self, x, edge_index, batch, ptr, num_graphs):
        
        x, edge_index, ptr, batch, alpha = self.layer1(x, edge_index, ptr, batch, num_graphs, True)
        x = self.norm1(x)
        x = F.elu(x)
        x = self.drop(x)
        x, edge_index, ptr, batch, alpha = self.layer2(x, edge_index, ptr, batch, num_graphs, False)
        x = self.norm2(x)
        x = F.elu(x)
        x = self.drop(x)
        x, edge_index, ptr, batch, alpha = self.layer3(x, edge_index, ptr, batch, num_graphs, False)
        x = self.norm3(x)
        x = F.elu(x)
        x = self.drop(x)
        x, edge_index, ptr, batch, alpha = self.layer4(x, edge_index, ptr, batch, num_graphs, False)
        x = self.norm4(x)
        x = F.elu(x)
        x = self.drop(x)
        
        x = global_mean_pool(x, batch)
        x_after = x
        x = self.linear(x)
        x = x.squeeze(-1)

        return x, edge_index, x_after, alpha, batch