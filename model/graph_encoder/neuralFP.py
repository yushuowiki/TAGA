import time
import torch
import torch.nn as nn
import numpy as np
import random
import torch.nn.functional as F
from tqdm import tqdm
import json
import os
from rdkit import Chem
# from torch.utils.tensorboard import SummaryWriter
# from transformers import get_cosine_schedule_with_warmup
from .neuralfingerprint.mol_graph import graph_from_smiles_tuple, degrees, graph_from_smiles
from .neuralfingerprint.features import num_atom_features, num_bond_features
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

# set seed
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# test graph encoder
class GraphClassifier(nn.Module):
    def __init__(self, config):
        super(GraphClassifier, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(config.fp_length, config.h1_size),  
            nn.ReLU(),
            nn.BatchNorm1d(config.h1_size),
            nn.Linear(config.h1_size, 2)  
        )
    
    def forward(self, fp_score):
        return self.classifier(fp_score)

# Focal Loss (test dataset inbalence)
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, target):
        ce_loss = F.cross_entropy(logits, target, reduction='none')
        pt = torch.exp(-ce_loss)  # pt is the probability of the true class
        
        focal_term = ((1 - pt) ** self.gamma) / (1 + pt)  
        
        if self.alpha is not None:
            alpha_weight = self.alpha[target]
            loss = alpha_weight * focal_term * ce_loss
        else:
            loss = focal_term * ce_loss
            
        return loss.mean()

# data filter ver1
def load_data(file_path):
    """
    load *_train.jsonl for valid SMILESs and labels
    """
    train_smiles = []
    labels = []

    positive_count = 0
    negative_count = 0
    
    raw_smiles = []
    raw_labels = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            smiles = data['smiles']
            label_str = data['conversations'][1]['value']  
            
            label = 1 if label_str == 'Yes' else 0
            
            raw_smiles.append(smiles)
            raw_labels.append(label)
    
    # filter
    valid_smiles = []
    valid_labels = []
    # valid_data_lines = []
    invalid_count = 0
    
    for i, smiles in enumerate(raw_smiles):
        try:
            # reconstruct the molecule
            molgraph = graph_from_smiles(smiles)

            valid_smiles.append(smiles)
            valid_labels.append(raw_labels[i])
        except:
            invalid_count += 1
            continue
    
    canonical_smiles_list = []
    remained_smiles = []
    remained_labels = []
    # remained_data_lines = []
    
    for i, smiles in enumerate(valid_smiles):
        try:        
            mol = Chem.MolFromSmiles(smiles)
            # atom_num_dist.append(len(mol.GetAtoms())) 
            canonical_smiles_list.append(Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=True))
            remained_smiles.append(smiles)
            remained_labels.append(valid_labels[i])
            # remained_data_lines.append(valid_data_lines[i])
        except:
            # print("not successfully processed smiles: ", smiles)
            invalid_count += 1
            pass
    
    # restrict the atom number
    final_smiles = []
    final_labels = []
    # final_data_lines = [] # save filtered data
    
    for i, smiles in enumerate(remained_smiles):
        try:
            if len(Chem.MolFromSmiles(smiles).GetAtoms()) < 101:
                final_smiles.append(smiles)
                final_labels.append(remained_labels[i])
                # final_data_lines.append(remained_data_lines[i]) 
        except:
            # print(" invalid SMILES: ", smiles)
            invalid_count += 1
            pass
    
    for label in final_labels:
        if label == 1:
            positive_count += 1
        else:
            negative_count += 1
    
    train_smiles = final_smiles
    labels = final_labels

    # save filtered data
    # filtered_data = final_data_lines
    # output_file = file_path.replace('.jsonl', '_filtered.jsonl')
    # with open(output_file, 'w', encoding='utf-8') as f:
    #     for data in filtered_data:
    #         f.write(json.dumps(data, ensure_ascii=False) + '\n')
    
    return train_smiles, labels


class GraphConvNet(nn.Module):
    def __init__(self, config): 
        super(GraphConvNet, self).__init__()
        
        self.conv_width = 150 # [5, 20]
        self.fp_length = 32 # [16, 128]
        self.fp_depth = 3 # [2,3]
        # self.init_scale = config.init_scale # 0.018315 # exp(-4)
        self.max_atoms = 110

        self.num_hidden_features = [self.conv_width] * self.fp_depth
        all_layer_sizes = [num_atom_features()] + self.num_hidden_features

        self.layer_output_weights = nn.ParameterList()
        self.layer_output_biases = nn.ParameterList()
        
        self.layer_biases = nn.ParameterList()
        self.layer_self_filters = nn.ParameterList()
        self.layer_degree_filters = nn.ModuleList()
        
        in_and_out_sizes = list(zip(all_layer_sizes[:-1], all_layer_sizes[1:]))
        
        for layer, (N_prev, N_cur) in enumerate(in_and_out_sizes):

            self.layer_output_weights.append(nn.Parameter(torch.randn(N_prev, self.fp_length)))
            self.layer_output_biases.append(nn.Parameter(torch.randn(1, self.fp_length)))
            
            self.layer_biases.append(nn.Parameter(torch.randn(1, N_cur)))
            self.layer_self_filters.append(nn.Parameter(torch.randn(N_prev, N_cur)))
            
            degree_pd = nn.ParameterDict()
            for degree in degrees:
                degree_pd[str(degree)] = nn.Parameter(
                    torch.randn(N_prev + num_bond_features(), N_cur)
                )
            self.layer_degree_filters.append(degree_pd)

            
        last_size = all_layer_sizes[-1]
        self.layer_output_weights.append(nn.Parameter(torch.randn(last_size, self.fp_length)))
        self.layer_output_biases.append(nn.Parameter(torch.randn(1, self.fp_length)))

    def forward(self, smiles):

        array_rep = self.array_rep_from_smiles(tuple(smiles), device=next(self.parameters()).device)
        atom_features = array_rep['atom_features']
        bond_features = array_rep['bond_features']
        
        all_layer_fps = []
        atom_activations = []
        all_pre_softmax = []
        
        num_layers = len(self.num_hidden_features)
        for layer in range(num_layers):

            pre_softmax, atom_outputs = self.write_to_fingerprint(atom_features, layer)
            
            layer_output = self.sum_and_stack(atom_outputs, array_rep['atom_list'])
            all_layer_fps.append(layer_output)
            atom_activations.append(atom_outputs)
            all_pre_softmax.append(pre_softmax)
            
            atom_features = self.update_layer(atom_features, bond_features, array_rep, layer)
        
        pre_softmax, atom_outputs = self.write_to_fingerprint(atom_features, num_layers)
        layer_output = self.sum_and_stack(atom_outputs, array_rep['atom_list'])
        all_layer_fps.append(layer_output)
        atom_activations.append(atom_outputs)
        all_pre_softmax.append(pre_softmax)
        
        fp_features = self.group_atom_features(pre_softmax, array_rep['atom_list'])
        
        fp_score = sum(all_layer_fps)

        batch_size = len(fp_features)
        feature_dim = fp_features[0].shape[1]

        padded_fp_features = torch.zeros(batch_size, self.max_atoms, feature_dim)

        for i, mol_features in enumerate(fp_features):
            num_atoms = mol_features.shape[0]
            atoms_to_use = min(num_atoms, self.max_atoms)
            padded_fp_features[i, :atoms_to_use, :] = mol_features[:atoms_to_use, :]
        
        padded_fp_features = padded_fp_features.transpose(1, 2)
        
        return fp_score, padded_fp_features 

    def write_to_fingerprint(self, atom_features, layer):
        cur_out_weights = self.layer_output_weights[layer]
        cur_out_bias = self.layer_output_biases[layer]
        
        pre_softmax = cur_out_bias + torch.matmul(atom_features, cur_out_weights)
        atom_outputs = torch.softmax(pre_softmax, dim=1)
        
        return pre_softmax, atom_outputs

    def update_layer(self, atom_features, bond_features, array_rep, layer):
        layer_bias = self.layer_biases[layer]
        layer_self_weights = self.layer_self_filters[layer]
        
        self_activations = torch.matmul(atom_features, layer_self_weights)
        neighbour_activations = self.matmult_neighbors(
            array_rep, atom_features, bond_features, layer)
        
        total_activations = neighbour_activations + self_activations + layer_bias
        return torch.relu(total_activations)

    def matmult_neighbors(self, array_rep, atom_features, bond_features, layer):
        activations_by_degree = []
        for degree in degrees:
            atom_neighbors_list = array_rep[('atom_neighbors', degree)]
            bond_neighbors_list = array_rep[('bond_neighbors', degree)]
            
            if len(atom_neighbors_list) > 0:
                atom_neighbors = atom_features[atom_neighbors_list]
                bond_neighbors = bond_features[bond_neighbors_list]
                
                neighbor_features = torch.cat([atom_neighbors, bond_neighbors], dim=2)
                summed_neighbors = torch.sum(neighbor_features, dim=1)
                
                weights = self.layer_degree_filters[layer][str(degree)]
                activations = torch.matmul(summed_neighbors, weights)
                activations_by_degree.append(activations)
                
        return torch.cat(activations_by_degree, dim=0)
    def _load_state_dict(self, model_file, strict=False):
        print("Loading from {} ...".format(model_file))
        state_dict = torch.load(model_file, map_location=torch.device('cpu'))
        # print(state_dict)
        print(self.load_state_dict(state_dict,strict=strict))
        print("Loaded GraphConvNet done")

    @staticmethod
    def sum_and_stack(atom_outputs, atom_list):
        """
        atom_outputs: [num of atoms, c]
        atom_list: [[m1 atom indexs], [m2 atom indexs], ...]
        return: [num of mocule, c]
        """
        molecule_fps = []
        for molecule_atoms in atom_list:

            molecule_fp = torch.sum(atom_outputs[molecule_atoms], dim=0, keepdim=True)
            molecule_fps.append(molecule_fp)
        return torch.cat(molecule_fps, dim=0)

    @staticmethod
    def group_atom_features(atom_features, atom_list):
        """
        return atom_features grouped by molecule
        """
        grouped_features = []
        for molecule_atoms in atom_list:
            # 选择该分子的所有原子特征
            molecule_features = atom_features[molecule_atoms]
            grouped_features.append(molecule_features)
        return grouped_features

    @staticmethod
    def array_rep_from_smiles(smiles, device='cpu'):
        molgraph = graph_from_smiles_tuple(smiles)
        arrayrep = {
            'atom_features': torch.tensor(molgraph.feature_array('atom'), dtype=torch.float32).to(device),
            'bond_features': torch.tensor(molgraph.feature_array('bond'), dtype=torch.float32).to(device),
            'atom_list': molgraph.neighbor_list('molecule', 'atom'),  # Keep as list
            'rdkit_ix': molgraph.rdkit_ix_array() # For plotting only.
        }
        
        for degree in degrees:
            arrayrep[('atom_neighbors', degree)] = torch.tensor(
                molgraph.neighbor_list(('atom', degree), 'atom'), dtype=torch.long).to(device)
            arrayrep[('bond_neighbors', degree)] = torch.tensor(
                molgraph.neighbor_list(('atom', degree), 'bond'), dtype=torch.long).to(device)
                
        return arrayrep

def validate_model(model, classifier, val_dataloader, device):
    """
    evaluate graph model
    """
    model.eval()
    classifier.eval()
    correct = 0
    total = 0
    val_loss = 0.0
    
    positive_correct = 0
    positive_total = 0
    negative_correct = 0
    negative_total = 0
    
    # criterion = nn.BCEWithLogitsLoss()

    # bio

    hiv_positive_count = 1215
    hiv_negative_count = 31477

    bace_positive_count = 480
    bace_negative_count = 730

    # pha

    bbbp_positive_count = 1369
    bbbp_negative_count = 262

    positive_count = hiv_positive_count + bace_positive_count # + bbbp_positive_count
    negative_count = hiv_negative_count + bace_negative_count # + bbbp_negative_count

    total_count = positive_count + negative_count
    weights = [(total_count/negative_count, total_count/positive_count)]  
    class_weights = torch.tensor(weights[0], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    # # 3. Focal loss
    # criterion = FocalLoss(alpha=None, gamma=2.0)
    
    with torch.no_grad():
        for batch_smiles, batch_labels in val_dataloader:
            # batch_labels = batch_labels.float().to(device) BCEloss
            batch_labels = batch_labels.long().to(device)
            
            # logits, _ = model(batch_smiles)
            # logits = logits.to(device)
            fp_score, _ = model(batch_smiles)  
            logits = classifier(fp_score)      
            logits = logits.to(device)
            
            loss = criterion(logits, batch_labels)
            val_loss += loss.item()
            
            # （BCE）
            # probabilities = torch.sigmoid(logits)
            # predictions = (probabilities > 0.5).float() # 自定义阈值

            # ce
            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1) # 选择概率最大的类别
            
            correct += (predictions == batch_labels).sum().item()
            total += batch_labels.size(0)
            
            positive_mask = (batch_labels == 1)
            negative_mask = (batch_labels == 0)
            
            positive_correct += (predictions[positive_mask] == batch_labels[positive_mask]).sum().item()
            negative_correct += (predictions[negative_mask] == batch_labels[negative_mask]).sum().item()
            
            positive_total += positive_mask.sum().item()
            negative_total += negative_mask.sum().item()
    
    model.train()
    classifier.train()
    
    val_acc = correct / total if total > 0 else 0
    avg_val_loss = val_loss / len(val_dataloader)
    
    positive_acc = positive_correct / positive_total if positive_total > 0 else 0
    negative_acc = negative_correct / negative_total if negative_total > 0 else 0
    
    
    return val_acc, avg_val_loss, positive_acc, negative_acc

# train

# if __name__ == "__main__":
#     set_seed(42)

#     # config
#     class Config:
#         def __init__(self):
#             self.init_scale = 0.018315
#             self.h1_size = 100
#             self.fp_length = 32
#             self.L2_reg = 0.135335
#             self.lr = 0.0001
#             self.max_atoms = 110
    
#     config = Config()
    
#     # set device
#     device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#     print(f"Using device: {device}")
    
#     # load data
#     print("load single cls train data...")
#     # hiv_train_smiles, hiv_train_labels = load_data("your_data_path/hiv_train.jsonl")
#     # bace_train_smiles, bace_train_labels = load_data("your_data_path/bace_train.jsonl")
#     # bbbp_train_smiles, bbbp_train_labels = load_data("your_data_path/bbbp_train.jsonl")
#     # bio
#     hiv_train_smiles, hiv_train_labels = load_data("your_data_path/hiv_train.jsonl")
#     bace_train_smiles, bace_train_labels = load_data("your_data_path/bace_train.jsonl")
#     # pha
#     bbbp_train_smiles, bbbp_train_labels = load_data("your_data_path/bbbp_train.jsonl")
    
#     # load eval data
#     print("load single cls eval data...")
#     # hiv_val_smiles, hiv_val_labels = load_data("your_data_path/hiv_valid.jsonl")
#     # bace_val_smiles, bace_val_labels = load_data("your_data_path/bace_valid.jsonl")
#     # bbbp_val_smiles, bbbp_val_labels = load_data("your_data_path/bbbp_valid.jsonl")
#     hiv_val_smiles, hiv_val_labels = load_data("your_data_path/hiv_valid.jsonl")
#     bace_val_smiles, bace_val_labels = load_data("your_data_path/bace_valid.jsonl")
#     bbbp_val_smiles, bbbp_val_labels = load_data("your_data_path/bbbp_valid.jsonl")
    
    
#     model = GraphConvNet(config).to(device)
#     classifier = GraphClassifier(config).to(device) 
    
#     class SMILESDataset(torch.utils.data.Dataset):
#         def __init__(self, smiles_list, labels_list):
#             self.smiles_list = smiles_list
#             self.labels_list = labels_list
        
#         def __len__(self):
#             return len(self.smiles_list)
        
#         def __getitem__(self, idx):
#             return self.smiles_list[idx], self.labels_list[idx]


#     # dataloader
#     train_dataset = SMILESDataset(all_train_smiles, all_train_labels)
#     val_dataset = SMILESDataset(all_val_smiles, all_val_labels)
    
#     train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     val_dataloader = DataLoader(val_dataset, batch_size=16, shuffle=False)

#     num_epochs = 100
#     best_val_acc = 0.0
#     best_pos_acc = 0.0
#     patience = 10
#     patience_counter = 0

#     # optimizer = torch.optim.Adam(list(model.parameters()) + list(classifier.parameters()), lr=config.lr, weight_decay=0.0)
#     optimizer = torch.optim.Adam([
#     {'params': model.parameters(), 'lr': config.lr},
#     {'params': classifier.parameters(), 'lr': config.lr}
#     ], weight_decay=0.0)
    

#     hiv_positive_count = 1215
#     hiv_negative_count = 31477
    
#     # BBBP
#     bbbp_positive_count = 1369
#     bbbp_negative_count = 262
    
#     # BACE
#     bace_positive_count = 480
#     bace_negative_count = 730
    
#     # get merge count
#     positive_count = hiv_positive_count + bace_positive_count #+ bbbp_positive_count
#     negative_count = hiv_negative_count + bace_negative_count #+ bbbp_negative_count
    
#     total_count = positive_count + negative_count
#     weights = [(total_count/negative_count, total_count/positive_count)]
#     class_weights = torch.tensor(weights[0], dtype=torch.float32).to(device)
#     criterion = nn.CrossEntropyLoss(weight=class_weights)
    
#     scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, min_lr=1e-7, verbose=True)
    
#     # TensorBoard writer
#     writer = SummaryWriter(log_dir='./runs/neuralFP_multi_dataset_experiment')
    
#     # model save path
#     # save_path = 'your_project_path/model/graph_encoder/models'
#     save_path = 'your_projrct_path/model/graph_encoder/models'
#     if not os.path.exists(save_path):
#         os.makedirs(save_path, exist_ok=True)
    
#     # ================================= train ==================================
    # model.train()
    # for epoch in range(num_epochs):
    #     total_loss = 0
    #     total = 0

    #     all_train_probs = []
    #     all_train_labels = []
        
    #     # tqdm
    #     pbar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
    #     for batch_smiles, batch_labels in pbar:
    #         batch_labels = batch_labels.long().to(device)
    #         optimizer.zero_grad()
            
    #         # forward
    #         # logits, _ = model(batch_smiles)
    #         # logits = logits.to(device)

    #         #singel classfier
    #         fp_score, _ = model(batch_smiles)
    #         logits = classifier(fp_score) 
    #         logits = logits.to(device)
            
    #         # compute loss  
    #         loss = criterion(logits, batch_labels)
            
    #         # backward
    #         loss.backward()
    #         optimizer.step()
            
    #         total_loss += loss.item()
            
    #         # compute AUC-ROC
    #         with torch.no_grad():
    #             probabilities = torch.softmax(logits, dim=1)

    #             all_train_probs.append(probabilities[:, 1])  
    #             all_train_labels.append(batch_labels)
                

    #             total += batch_labels.size(0)
            
    #         # updated tqdm bar
    #         if len(all_train_probs) > 1:  
    #             all_probs = torch.cat(all_train_probs, dim=0).cpu().numpy()
    #             all_labels = torch.cat(all_train_labels, dim=0).cpu().numpy()
    #             from sklearn.metrics import roc_auc_score
    #             try:
    #                 train_auc = roc_auc_score(all_labels, all_probs)
    #                 pbar.set_postfix({
    #                     'loss': f'{loss.item():.4f}',
    #                     'auc': f'{train_auc:.4f}'
    #                 })
    #             except:
    #                 pbar.set_postfix({
    #                     'loss': f'{loss.item():.4f}',
    #                     'auc': 'N/A'
    #                 })
    #         else:
    #             pbar.set_postfix({
    #                 'loss': f'{loss.item():.4f}',
    #                 'auc': 'N/A'
    #             })
        
    #     # avg AUC-ROC
    #     avg_loss = total_loss / len(train_dataloader)
        
    #     # final AUC-ROC
    #     all_train_probs = torch.cat(all_train_probs, dim=0).cpu().numpy()
    #     all_train_labels = torch.cat(all_train_labels, dim=0).cpu().numpy()
    #     train_auc = roc_auc_score(all_train_labels, all_train_probs)

        
    #     # eval
    #     val_auc, val_loss = validate_model(model, classifier, val_dataloader, device)
        
    #     scheduler.step(val_auc)
    #     current_lr = optimizer.param_groups[0]['lr']
        
    #     # TensorBoard
    #     writer.add_scalar('Loss/train', avg_loss, epoch)
    #     writer.add_scalar('Loss/val', val_loss, epoch)
    #     writer.add_scalar('AUC_ROC/train', train_auc, epoch)
    #     writer.add_scalar('AUC_ROC/val', val_auc, epoch)
    #     writer.add_scalar('LearningRate', current_lr, epoch)
        
    #     # output
    #     print(f"Epoch {epoch + 1}/{num_epochs}: "
    #         f"Train Loss={avg_loss:.4f}, Train AUC={train_auc:.4f}, "
    #         f"Val Loss={val_loss:.4f}, Val AUC={val_auc:.4f}, "
    #         f"LR={current_lr:.6f}")
        
    #     # save the best model 
    #     if val_auc > best_val_acc:
    #         best_val_acc = val_auc 
    #         patience_counter = 0
    #         torch.save(model.state_dict(), os.path.join(save_path, "graphconv_best_hiv.pt"))
    #         torch.save(classifier.state_dict(), os.path.join(save_path, "classifier_besta_hiv.pt"))
    #         print("Saved the best model...")
    #     else:
    #         patience_counter += 1
    #         if patience_counter >= patience:
    #             print(f"AUC-ROC showed no improvement within the {patience} epoch, triggering the early stop mechanism.")
    #             break
        
    #     # save each 10 epoch（without classifier）
    #     if (epoch + 1) % 5 == 0:
    #         torch.save(model.state_dict(), 
    #                 os.path.join(save_path, f"graphconv_hiv_epoch_{epoch+1}.pt"))
    #         torch.save(classifier.state_dict(),
    #                 os.path.join(save_path, f"classifier_hiv_epoch_{epoch+1}.pt"))
    
    # writer.close()
    
    # test_datasets = {
    #     "hiv": "your_data_path/hiv_test_gimet.jsonl",
    #     # "bace": "your_data_path/bace_test.jsonl",
    #     # "bbbp": "your_data_path/bbbp_test.jsonl"
    # }

    # for dataset_name, test_file in test_datasets.items():
    #     if os.path.exists(test_file):
    #         if dataset_name == "hiv":
    #             test_smiles, test_labels = save_filter_data(test_file)
    #         else:
    #             test_smiles, test_labels = load_data(test_file)
    #         test_dataset = SMILESDataset(test_smiles, test_labels)
    #         test_dataloader = DataLoader(test_dataset, batch_size=16, shuffle=False)
            
    #         # load best model
    #         model.load_state_dict(torch.load(os.path.join(save_path, "graphconv_best_hiv.pt")), strict=False)
    #         classifier.load_state_dict(torch.load(os.path.join(save_path, "classifier_besta_hiv.pt")), strict=False)
    #         test_auc, _ = validate_model(model, classifier, test_dataloader, device)
    #         print(f"{dataset_name}AUC: {test_auc:.4f}")