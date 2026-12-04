import torch
from torch_geometric.datasets import TUDataset
import random



# loading and preparing the data
generator = torch.Generator()
generator.manual_seed(0) # for reproducability
random.seed(0)

# load dataset
dataset = TUDataset(root='/tmp/PROTEINS_full', name="PROTEINS_full", use_node_attr=True)

# train-test-validation split: 80/10/10 -> 891/111/111

# get indices to split the dataset
training, test, validation = torch.utils.data.random_split(dataset, [891, 111, 111], generator)

Pf_train_idx = training.indices
Pf_test_idx = test.indices
Pf_val_idx = validation.indices

# shuffle train_idx
random.shuffle(Pf_train_idx)

# save split to a file to load the data in other files for my models
torch.save({"train_idx": Pf_train_idx, "test_idx": Pf_test_idx, "val_idx": Pf_val_idx}, "PROTEINS_full_split.pt")


# load dataset
dataset = TUDataset(root='/tmp/PROTEINS', name="PROTEINS", use_node_attr=True)

# train-test-validation split: 80/10/10 -> 891/111/111

# same split and shuffle as for PROTEINS_full

# save split to a file to load the data in other files for my models
torch.save({"train_idx": Pf_train_idx, "test_idx": Pf_test_idx, "val_idx": Pf_val_idx}, "PROTEINS_split.pt")



# load dataset
dataset = TUDataset(root='/tmp/FRANKENSTEIN', name="FRANKENSTEIN", use_node_attr=True)

# train-test-validation split: 80/10/10 -> 3469/434/434

# get indices to split the dataset
training, test, validation = torch.utils.data.random_split(dataset, [3469, 434, 434], generator)

F_train_idx = training.indices
F_test_idx = test.indices
F_val_idx = validation.indices

# shuffle train_idx
random.shuffle(F_train_idx)

# save split to a file to load the data in other files for my models
torch.save({"train_idx": F_train_idx, "test_idx": F_test_idx, "val_idx": F_val_idx}, "FRANKENSTEIN_split.pt")


# load dataset
dataset = TUDataset(root='/tmp/AIDS', name="AIDS", use_node_attr=True)

# train-test-validation split: 80/10/10 -> 1600/200/200

# get indices to split the dataset
training, test, validation = torch.utils.data.random_split(dataset, [1600, 200, 200], generator)

A_train_idx = training.indices
A_test_idx = test.indices
A_val_idx = validation.indices

# shuffle train_idx
random.shuffle(A_train_idx)

# save split to a file to load the data in other files for my models
torch.save({"train_idx": A_train_idx, "test_idx": A_test_idx, "val_idx": A_val_idx}, "AIDS_split.pt")




