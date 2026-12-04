import torch
from torch import nn
from torch_geometric.utils import softmax
from torch_geometric.utils import to_edge_index
from torch_geometric.utils import sort_edge_index
from torch_geometric.utils import to_undirected
from torch_geometric.utils import add_remaining_self_loops
from torch_geometric.utils import degree
from torch_geometric.utils import coalesce
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import subgraph

# based on the paper "Graph Attention Networks" from Petar Velicovic

# differentiation between baseline layer and prediction layer with predict

# calculate new features along all edges
import warnings
warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")



class GATLayer(nn.Module):

    def __init__(self, input_features, output_features, model, device, seed = None, dropout = 0.1, heads = 3, predict = True, leaky_relu_slope = 0.2):
        super().__init__()

        assert heads >= 1
        assert leaky_relu_slope <= 0.3 and leaky_relu_slope >= 0.01
        assert input_features >= 1 and output_features >= 1

        self.predict = predict
        self.heads = heads
        self.dropout = dropout
        self.model = model
        self.device = device
        self.seed = seed
        
        # The last layer does not concatenate the heads anymore
        if self.predict:
            self.features = output_features
        else:
            assert output_features % self.heads == 0
            self.features = output_features // self.heads

        self.linearW = nn.Linear(in_features = input_features, out_features = self.features*self.heads, bias = False) 
        self.lineara = nn.Linear(in_features = self.features*2, out_features = 1, bias = False) 
        self.leakyRelu = nn.LeakyReLU(negative_slope = leaky_relu_slope)

        self.drop_layer = nn.Dropout(dropout)


    def forward(self, h, edge_index, ptr, batch, num_graphs, layer1):
        # adapting the variables is only necessary in the first layer

        # case not used in test and train files
        #match model:
        #    case "diluted_alpha":
        #       ei_hash = edge_index[0,:] *(h.shape[0] +1) + edge_index[1,:]

        if layer1 == True:
            # adapt edge_index according to model
            edge_index, edge_weight, h, ptr, batch = build_edge_index(self, edge_index=edge_index, h=h, ptr=ptr, batch=batch, num_graphs=num_graphs)

            # add self loops
            edge_index, edge_weight = add_remaining_self_loops(edge_index, edge_weight, 1)

            # sort the edge_index in ascending order of the values of the target to get the result of index_add_ in correct order (node 0 to nodes-1)
            edge_index, edge_weight = sort_edge_index(edge_index, edge_weight)



        # get the start and end nodes of the edges
        source, target = edge_index        

        # x is a nxf'*heads matrix, f' is the number of new features, we get them for every head
        x = self.linearW(h)

        # both are n_edgesxf'*heads matrices, extracting the features of all target and source nodes
        x_source = x[source] #features der sources
        x_target = x[target] #features der targets

        # resahpe to get the correct order when concatenating the features
        x_source = x_source.reshape(edge_index.shape[1], self.heads, self.features)
        x_target = x_target.reshape(edge_index.shape[1], self.heads, self.features)
        # x_concat has shape n_edgesxheadsx2*features, concatenated features per edge
        x_concat = torch.cat([x_source, x_target], dim = -1)
        # a is a n_edgesxheadsx1 matrix
        a = self.lineara(x_concat)
        # e is a n_edgesxheadsx1 matrix
        e = self.leakyRelu(a)
        # e is a n_edgesxheads matrix
        e = e.squeeze(-1)
        # alpha is n_edgesxheads matrix, values per target sum up to 1
        alpha = softmax(src=e, index= target)
        

        # case not used in test and train files
        #match model:
        #    case "diluted_alpha":
        #        new_ei_hash = edge_index[0,:] *(h.shape[0] +1) + edge_index[1,:]
        #        indices = torch.nonzero(torch.isin(new_ei_hash, ei_hash), as_tuple=True)[0]
        #        alpha = torch.zeros(e.shape[0], e.shape[1], device=device)
        #        alpha[indices,:] = softmax(src = e[indices,:], index=target[indices])*0.65
        #        alpha[~indices,:] = softmax(src= e[~indices,:], index=target[~indices])*0.35
        #    case "alpha":
        #        alpha[alpha < 0.001] = 0

        # dropout layer
        alpha = self.drop_layer(alpha)

        if (self.model == "two_ring_aw" or self.model == "diluted_aw") and (edge_weight.shape[0] == alpha.shape[0]):
            edge_weight = edge_weight.unsqueeze(-1)
            alpha = alpha * edge_weight

        # add dimension for broadcasting in multiplication, alpha has shape n_edgesxheadsx1
        alpha = alpha.unsqueeze(-1)

        # x_source is a n_edgesxheadsxf' matrix, has to be summed up per target and contains the weightet features of sources towards the targets
        x_source = x_source * alpha

        # out is a nodesxheadsxf' matrix, which contains the new features per node and head
        out = torch.zeros(h.shape[0], self.heads, self.features, device=self.device)
        out.index_add_(0, target, x_source)

        if self.predict: 
            # new_features is averaged over the heads to get the final features, it is a nxf' matrix
            final_features = out.mean(dim = 1)
        else:
            # new_features needs to be reshaped to concatenate the features along the head
            final_features = out.reshape(h.shape[0], self.heads*self.features)

        # final_features is eihter a nodesxf' or a nodesxf'*heads matrix

        return final_features, edge_index, ptr, batch, alpha
    

    
def build_edge_index(self, edge_index, h, ptr, batch, num_graphs):
        edge_weight = None   

        match self.model:
            case "baseline":
                return edge_index, edge_weight, h, ptr, batch
            case "global":
                edge_index, h, ptr, batch = global_edges(self, edge_index, h, ptr, num_graphs, batch)
            case "sparse":
                edge_index = sparse_edges(self, edge_index, h, batch, num_graphs) 
            case "two_ring":
                edge_index, edge_weight  = two_ring_edges(self, edge_index, h)
            case "diluted":
                edge_index, edge_weight = diluted_edges(self, edge_index, h) 
            case "diluted_aw":
                edge_index, edge_weight = diluted_edges(self, edge_index, h) 
            case "degree":
                edge_index  = degree_edges(self, edge_index, h) 
        return edge_index, edge_weight, h, ptr, batch
    

def global_edges(self, edge_index, h, ptr, num_graphs, batch):
    # add a new global node whose features are all set to zero

    # create features for the new node
    node_features = torch.rand((num_graphs, h.shape[1]), device=self.device)
    #node_features = torch.zeros(num_graphs, h.shape[1], device=device)

    # edge_index update to keep the original edges
    # create a batch for the edges 
    edge_batch = batch[edge_index[0]]

    # add the edge_batch as offset to the edge_index
    edge_index = edge_index + edge_batch



    # pointer update because a new node is added per graph in the batch
    # each element in ptr gets increased by the number of graphs before the element
    ptr_update = torch.arange((num_graphs+1), device=self.device)
    ptr = ptr + ptr_update

    # batch update because a new node is added per graph in the batch
    # for every graph the batch has to be expanded by one node.
    batch_update = torch.arange(num_graphs, device=self.device)
    batch = torch.cat([batch, batch_update])
    batch, batch_idx = torch.sort(batch)

    # adding the new node with its features per graph in the batch
    # add nodes at the end and sort it in the same order as the batch
    h = torch.cat([h, node_features], dim=0)
    h = h[batch_idx, :]

    # get number of nodes per graph
    counts = ptr[1:]-ptr[:-1]

    # get the indices of the global nodes, they were added at the end of the batch so the indices are the last num_graphs indices
    global_idx = ptr[1:] -1

    # the global node is a source for edges towards all other nodes in the graph
    source = [torch.full(size=(counts[i],), fill_value=global_idx[i], device=self.device) for i in range(num_graphs)]
    source = torch.cat(source)
    # every node in the whole batch is a target for one global node
    target = torch.arange(h.shape[0], device=self.device)

    # stack to get the edges
    global_att = torch.stack([source, target], dim = 0)
    # make the edges undirected
    global_att = to_undirected(global_att)
    # add the new edges to the already existing edges
    edge_index = torch.cat([edge_index, global_att], dim = 1)

    return edge_index, h, ptr, batch

def sparse_edges(self, edge_index, h, batch, num_graphs):
    # remove 10% of random edges from undirected edge_index.
    # assumption of undirected edges

    nodes = h.shape[0]

    # label edges to the graphs
    edge_batch = batch[edge_index[0]]

    # amount of edges per graph
    output, counts = torch.unique(edge_batch, return_counts = True)
    
    # only 90% of the edges per graph will be selected
    amounts = counts - (counts//20)
    if num_graphs>1:
        # get offset for the edges that remain
        offsets = torch.cumsum(counts, dim= 0)
        # offset for every edge for addition
        offset = [torch.full(size=(amounts[i+1],), fill_value=offsets[i], device=self.device) for i in range(num_graphs-1)]
        offset = torch.cat(offset)

    # choose 90% of the edges per graph
    idx = [torch.randperm(counts[i], device=self.device)[:amounts[i]] for i in range(num_graphs)]
    idx = torch.cat(idx)

    if num_graphs>1:
    # add offset to the edges
        idx[amounts[0]:] = idx[amounts[0]:] + offset
    else: 
        idx[amounts[0]:] = idx[amounts[0]:]

    # select the edges
    edge_index = edge_index[ : , idx]

    # delete all edges that are directional
    source, target = edge_index

    edge_idx = source * (nodes+1) + target
    reverse_idx = target * (nodes+1) + source

    valid_idx = torch.isin(reverse_idx, edge_idx)
    edge_index = edge_index[:,valid_idx]

    return edge_index

def two_ring_edges(self, edge_index, h):
    # two ring neighbors
    # conversion to adjacency matrix because it is more efficient and faster
    nodes = h.shape[0]
    # create edge_weights needed for the adjacency matrix
    weights = torch.ones(edge_index.shape[1], device=self.device)
    # create one adjacency matrix for all graphs in this batch
    adj_mat = torch.sparse_coo_tensor(indices=edge_index,values=weights, size = (nodes, nodes), device=self.device)
    # adj_mat squared is non-zero for self attention and all neighbors two edges away
    two_ring = torch.sparse.mm(adj_mat, adj_mat)
    # convert to edge_index again for the forward function.
    edge_index, edge_weight = to_edge_index(two_ring)
    edge_index, edge_weight = coalesce(edge_index, edge_weight)


    return edge_index, edge_weight

def diluted_edges(self, edge_index, h):
    # one and two ring neighbors
    # conversion to adjacency matrix because it is more efficient and faster
    nodes = h.shape[0]
    # create edge_weights needed for the adjacency matrix
    weights = torch.ones(edge_index.shape[1], device=self.device)
    # create one adjacency matrix for all graphs in this batch
    adj_mat = torch.sparse_coo_tensor(indices=edge_index,values=weights, size = (nodes, nodes), device=self.device)
    # adj_mat squared is non-zero for self attention and all neighbors two edges away
    two_ring = torch.sparse.mm(adj_mat, adj_mat)
    # add both attentions
    two_ring_adj_mat = two_ring + adj_mat
    # convert to edge_index again for the forward function.
    edge_index, edge_weight = to_edge_index(two_ring_adj_mat)

    edge_index, edge_weight = coalesce(edge_index, edge_weight)


    return edge_index, edge_weight

def degree_edges(self, edge_index, h):
    # one and two ring neighbors with weight greater than 1
    # conversion to adjacency matrix because it is more efficient and faster

    nodes = h.shape[0]
    # degree of all nodes in the batch
    degs = degree(edge_index[0,:], num_nodes=nodes)

    # boolean mask 
    mask3 = degs>3
    # indices of all nodes with degree > 3
    nodes_idx = torch.nonzero(mask3, as_tuple=True)[0]

    # create edge_index for two-hop neighbours 
    two_edges, two_weights = diluted_edges(self, edge_index=edge_index, h=h)
    # select subgraph consisting only of nodes with degree > 3 and distance >= 3

    mask_u = torch.isin(two_edges[0], nodes_idx)
    mask_v = torch.isin(two_edges[1], nodes_idx)
    mask = mask_u & mask_v

    two_edges = two_edges[:, mask]

    return edge_index



