import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torchmetrics.classification import BinaryAccuracy
from singleLayerGAT import singleLayerGAT
from twoLayerGAT import twoLayerGAT
from threeLayerGAT import threeLayerGAT
from fourLayerGAT import fourLayerGAT
from singleLayerGlobalNodeGAT import singleLayerGlobalNodeGAT

from tqdm import tqdm


def init_model(model_features, device, name, layer=None, seed=None):
    #Inizialization of the model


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


# training function for the model
def train(model, optimizer,criterion, loader, device):
    model.train()
    total_loss = 0

    for batch in loader:
        batch = batch.to(device)

        optimizer.zero_grad()

        out, edges, x_after, alpha, new_batch = model(batch.x, batch.edge_index, batch.batch, batch.ptr, batch.num_graphs)
        loss = criterion(out, batch.y.float())

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs
    return total_loss / len(loader.dataset)



# evaluation function for the model
@torch.no_grad()
def evaluate(model, bin_accuracy, loader, device):
    model.eval()


    total_loss = 0


    for batch in loader:
        batch = batch.to(device)

        out, edges, x_after, alpha, new_batch = model(batch.x, batch.edge_index, batch.batch, batch.ptr, batch.num_graphs)

        probs = torch.sigmoid(out)

        bin_accuracy.update(probs, batch.y)

    # accuracy of the binary model for this dataset
    accuracy = bin_accuracy.compute()

    bin_accuracy.reset()


    return accuracy



num_epochs = 600

# set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


name_dataset = "PROTEINS_full"
print(f"Dataset: {name_dataset}")
root_dataset = f'/tmp/{name_dataset}'

# load dataset
dataset = TUDataset(root=root_dataset, name=name_dataset, use_node_attr=True)

# train-test-validation split: 80/10/10 


# Direkt den internen Gesamttensor beschneiden
dataset._data.x = dataset._data.x[:, :29]

# load split, shuffle made in file "dataInput.py"
split = torch.load(f"{name_dataset}_split.pt")


# split the dataset
train_set = dataset[split["train_idx"]]
val_set = dataset[split["val_idx"]]


# create weight vector for unbalanced class distrubution in the train set for the loss function
y = train_set.y
#number of positiv / negativ samples in the dataset
pos_num = (y == 1).sum().item()
neg_num = (y == 0).sum().item()
#ratio between neg and pos percentage because we can only pass on a weighting for positive samples
pos_weight = torch.tensor([neg_num/pos_num], device=device)

train_loader = DataLoader(dataset=train_set, batch_size=32, shuffle=True, num_workers=0) # dataset with indices, shuffled before
val_set_loader = DataLoader(val_set, 32, False, num_workers=0)


# set constant variables
criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
bin_accuracy = BinaryAccuracy(threshold=0.5).to(device=device) 
model_features = dataset.num_node_features


#training the newly created models
names = ["baseline", 'global', 'sparse', 'two_ring', "diluted", "diluted_aw", "degree"]

for name in (names):
    for i in range(10):
        torch.manual_seed(i)

        model, optimizer = init_model(model_features, device, name=name, seed=i)
        best_acc = 0
        filename = ...

        # training and validation of the model
        for epoch in tqdm(range(num_epochs)):
            # train model
            loss = train(model, optimizer,criterion, train_loader, device)
            # test model with the validation set
            acc = evaluate(model, bin_accuracy, val_set_loader, device) 
            if acc >= best_acc:
                torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "loss": loss}, filename)

print("models done")

#training models with several layers for comparison
layers = ["twoLayer", "threeLayer", "fourLayer"]

for layer in (layers):
    for i in range(10):
        torch.manual_seed(i)

        model, optimizer = init_model(model_features, device, layer=layer, name="baseline", seed=i)
        best_acc = 0
        filename = ...
        
    # training and validation of the model
        for epoch in tqdm(range(num_epochs)):
            # train model
            loss = train(model, optimizer,criterion, train_loader, device)
            # test model with the validation set
            acc = evaluate(model, bin_accuracy, val_set_loader, device) 
            if acc >= best_acc:
                torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "loss": loss}, filename)


print("layers done")

# training several variations of the global model
for i in range(10):
    torch.manual_seed(i)

    model, optimizer = init_model(model_features, device, layer="twoLayer", name="global", seed=i)
    best_acc = 0
    filename = ...

    # training and validation of the model
    for epoch in tqdm(range(num_epochs)):
        # train model
        loss = train(model, optimizer,criterion, train_loader, device)
        # test model with the validation set
        acc = evaluate(model, bin_accuracy, val_set_loader, device) 
        if acc >= best_acc:
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "loss": loss}, filename)

print("global 1 done")


for i in range(10):
    torch.manual_seed(i)

    model, optimizer = init_model(model_features, device, layer="singleLayerGlobalNode", name="global", seed=i)
    best_acc = 0
    filename = ...

    # training and validation of the model
    for epoch in tqdm(range(num_epochs)):
        # train model
        loss = train(model, optimizer,criterion, train_loader, device)
        # test model with the validation set
        acc = evaluate(model, bin_accuracy, val_set_loader, device) 
        if acc >= best_acc:
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "loss": loss}, filename)
