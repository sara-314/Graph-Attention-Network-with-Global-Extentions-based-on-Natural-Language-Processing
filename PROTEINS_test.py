import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from datetime import datetime
from singleLayerGAT import singleLayerGAT
from twoLayerGAT import twoLayerGAT
from threeLayerGAT import threeLayerGAT
from fourLayerGAT import fourLayerGAT
from singleLayerGlobalNodeGAT import singleLayerGlobalNodeGAT



def init_model(model_features, device, name, layer=None, seed=None):
    #initialization of the model
    # for reproducability
    torch.manual_seed(0)

    # set variables dependent on the model
    # features need to be divisible by heads
    match layer:

        case None:
            model = singleLayerGAT(input_features=model_features, features=9, output_features=5, heads=3, leaky_relu_slope=0.2, dropout=0.1, device=device, seed=seed, model=name).to(device)
        case "twoLayer":
            model = twoLayerGAT(input_features=model_features, features=9, output_features=5, heads=3, leaky_relu_slope=0.2, dropout=0.1, device=device, seed=seed, model=name).to(device)
        case "threeLayer":
            model = threeLayerGAT(input_features=model_features, features=9, output_features=5, heads=3, leaky_relu_slope=0.2, dropout=0.1, device=device, seed=seed, model=name).to(device)
        case "fourLayer":
            model = fourLayerGAT(input_features=model_features, features=9, output_features=5, heads=3, leaky_relu_slope=0.2, dropout=0.1, device=device, seed=seed, model=name).to(device)
        case "singleLayerGlobalNode":
            model = singleLayerGlobalNodeGAT(input_features=model_features, features=9, output_features=5, heads=3, leaky_relu_slope=0.2, dropout=0.1, device=device, seed=seed, model=name).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=5e-4) # models use Adam, but I have read that AdamW is the corrected and therefore better version

    return model, optimizer

# evaluation function for my model
@torch.no_grad()
def evaluate(model,criterion, loader, device):
    model.eval()
    # empty tensor to collect data from all batches
    total_samples = 0
    out_list = []
    probabilities_list = []
    total_loss = 0.0
    x_after_list = []
    edges_list = []
    batch_list = []
    alpha_list = []

    counter = 0

    for batch in loader:
        batch = batch.to(device)

        out, edges, x_after, alpha, new_batch = model(batch.x, batch.edge_index, batch.batch, batch.ptr, batch.num_graphs)
        loss = criterion(out, batch.y.float())
        total_loss += loss.item() * batch.y.size(0)
        total_samples += batch.y.size(0)
        probs = torch.sigmoid(out)

        new_batch = new_batch + (counter)*32
        edges = edges + (counter) * 32

        counter += 1


        out_list.append(out.to(device))
        probabilities_list.append(probs.to(device))
        x_after_list.append(x_after.to(device))
        edges_list.append(edges.to(device))
        batch_list.append(new_batch.to(device))
        alpha_list.append(alpha.to(device))

    out_tensor = torch.cat(out_list, dim=0).to(device)
    probabilities_tensor = torch.cat(probabilities_list, dim=0).to(device)
    x_after_tensor = torch.cat(x_after_list, dim=0).to(device)
    edges_tensor = torch.cat(edges_list, dim=1).to(device)
    batch_tensor = torch.cat(batch_list, dim=0).to(device)
    alpha_tensor = torch.cat(alpha_list, dim=0).to(device)

    # Binary prediction
    pred_labels = (probabilities_tensor >= 0.5).long()

    epoch_loss = total_loss / total_samples

    return pred_labels, edges_tensor, x_after_tensor, alpha_tensor, out_tensor, probabilities_tensor, epoch_loss, batch_tensor


# set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

name_dataset = "PROTEINS"
root_dataset = f'/tmp/{name_dataset}'

# load dataset
dataset = TUDataset(root=root_dataset, name=name_dataset, use_node_attr=True)

# train-test-validation split: 80/10/10 



# Direkt den internen Gesamttensor beschneiden
dataset._data.x = dataset._data.x[:, :1]
# load split, shuffle made in file "dataInput.py"
split = torch.load(f"{name_dataset}_split.pt")



test_set =dataset.copy(split["test_idx"])
#test_set =dataset.copy(split["val_idx"])


test_loader = DataLoader(dataset=test_set, batch_size=32, shuffle=False) # dataset with indices

# create weight vector for unbalanced class distrubution in the train set for the loss function
y = test_set.y
#number of positiv / negativ samples in the dataset
pos_num = (y == 1).sum().item()
neg_num = (y == 0).sum().item()
#ratio between neg and pos percentage because we can only pass on a weighting for positive samples
pos_weight = torch.tensor([neg_num/pos_num], device=device)

# set constant variables
criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

model_features = dataset.num_node_features


models = ["baseline", 'global', 'sparse', 'two_ring', "diluted", "diluted", "diluted_aw", "degree", "twoLayer", "threeLayer", "fourLayer", "twoLayer_global", "singleLayer_global_node"]

predictions = []
logits = [] #out
probabilities = []
losses = []
x_afters = []
edges = []
batches = []
alphas = []


#evaluating the newly created models
names = ["baseline", 'global', 'sparse', 'two_ring', "diluted", "diluted_aw", "degree"]

for name in (names):

    model_predictions = []
    model_logits = []
    model_probabilities = []
    model_losses = []
    model_x_afters = []
    model_edges = []
    model_batches = []
    model_alphas = []

    for i in range(10):

        model, optimizer = init_model(model_features, device, name=name, seed=i)
        filename = ...
        # load file
        checkpoint = torch.load(filename)
        # set model state
        model.load_state_dict(checkpoint["model_state_dict"])

        predicted_labels, new_edge, new_x_after, new_alpha, new_out, new_probability, new_loss, new_batch = evaluate(model, criterion, test_loader, device) 

        model_predictions.append(predicted_labels)
        model_logits.append(new_out)
        model_probabilities.append(new_probability)
        model_losses.append(new_loss)
        model_x_afters.append(new_x_after)
        model_edges.append(new_edge)
        model_batches.append(new_batch)
        model_alphas.append(new_alpha)

    predictions.append(model_predictions)
    logits.append(model_logits)
    probabilities.append(model_probabilities)
    losses.append(model_losses)
    x_afters.append(model_x_afters)
    edges.append(model_edges)
    batches.append(model_batches)
    alphas.append(model_alphas)
    

#evaluating the multi-layer models
layers = ["twoLayer", "threeLayer", "fourLayer"]
name = "baseline"
for layer in (layers):

    model_predictions = []
    model_logits = []
    model_probabilities = []
    model_losses = []
    model_x_afters = []
    model_edges = []
    model_batches = []
    model_alphas = []

    for i in range(10):
        model, optimizer = init_model(model_features, device, layer=layer, name=name, seed=i)
        filename = ...

        # load file
        checkpoint = torch.load(filename)
        # set model state
        model.load_state_dict(checkpoint["model_state_dict"])

        predicted_labels, new_edge, new_x_after, new_alpha, new_out, new_probability, new_loss, new_batch = evaluate(model, criterion, test_loader, device) 

        model_predictions.append(predicted_labels)
        model_logits.append(new_out)
        model_probabilities.append(new_probability)
        model_losses.append(new_loss)
        model_x_afters.append(new_x_after)
        model_edges.append(new_edge)
        model_batches.append(new_batch)
        model_alphas.append(new_alpha)

    predictions.append(model_predictions)
    logits.append(model_logits)
    probabilities.append(model_probabilities)
    losses.append(model_losses)
    x_afters.append(model_x_afters)
    edges.append(model_edges)
    batches.append(model_batches)
    alphas.append(model_alphas)
    

#evaluating several global models
model_predictions = []
model_logits = []
model_probabilities = []
model_losses = []
model_x_afters = []
model_edges = []
model_batches = []
model_alphas = []
name = "global"

for i in range(10):
    model, optimizer = init_model(model_features, device, layer="twoLayer", name=name, seed=i)
    filename = ...

    # load file
    checkpoint = torch.load(filename)
    # set model state
    model.load_state_dict(checkpoint["model_state_dict"])

    predicted_labels, new_edge, new_x_after, new_alpha, new_out, new_probability, new_loss, new_batch = evaluate(model, criterion, test_loader, device) 

    model_predictions.append(predicted_labels)
    model_logits.append(new_out)
    model_probabilities.append(new_probability)
    model_losses.append(new_loss)
    model_x_afters.append(new_x_after)
    model_edges.append(new_edge)
    model_batches.append(new_batch)
    model_alphas.append(new_alpha)

predictions.append(model_predictions)
logits.append(model_logits)
probabilities.append(model_probabilities)
losses.append(model_losses)
x_afters.append(model_x_afters)
edges.append(model_edges)
batches.append(model_batches)
alphas.append(model_alphas)
    

model_predictions = []
model_logits = []
model_probabilities = []
model_losses = []
model_x_afters = []
model_edges = []
model_batches = []
model_alphas = []
name = "global"

for i in range(10):
    model, optimizer = init_model(model_features, device, layer="singleLayerGlobalNode", name=name, seed=i)
    filename = ...
    # load file
    checkpoint = torch.load(filename)
    # set model state
    model.load_state_dict(checkpoint["model_state_dict"])

    predicted_labels, new_edge, new_x_after, new_alpha, new_out, new_probability, new_loss, new_batch = evaluate(model, criterion, test_loader, device) 

    model_predictions.append(predicted_labels)
    model_logits.append(new_out)
    model_probabilities.append(new_probability)
    model_losses.append(new_loss)
    model_x_afters.append(new_x_after)
    model_edges.append(new_edge)
    model_batches.append(new_batch)
    model_alphas.append(new_alpha)

predictions.append(model_predictions)
logits.append(model_logits)
probabilities.append(model_probabilities)
losses.append(model_losses)
x_afters.append(model_x_afters)
edges.append(model_edges)
batches.append(model_batches)
alphas.append(model_alphas)



#saving all evaluation output
#all computed variables are lists of length 11, each entry consisting of 10 lists consisting of a tensor
save_dict = {

    # Predictions
    "true_labels": y,
    "predicted_labels": predictions,
    "logits": logits,
    "probabilities": probabilities,
    "losses": losses,

    # Graph
    "x": test_set.x,
    "node_slices": test_set.slices['x'], #first node of each graph
    "x_after": x_afters,
    "edges": edges,
    "batch": batches,
    "alpha": alphas,

    # Metadata
    "timestamp": datetime.now().isoformat(),

}

print("done")

torch.save(save_dict, "PROTEINS_model_results.pt")
