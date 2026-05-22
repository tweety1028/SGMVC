import torch
from network import Network
from metric import valid
from torch.utils.data import Dataset
import argparse
from loss import Loss
from dataloader import load_data
import os
import sys
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np
import random

EPS = sys.float_info.epsilon
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["OMP_NUM_THREADS"] = '1'

Dataname = 'Caltech-2V'
parser = argparse.ArgumentParser(description='train')
parser.add_argument('--dataset', default=Dataname)
parser.add_argument('--batch_size', default=256, type=int)
parser.add_argument("--temperature_f", default=0.5)
parser.add_argument("--temperature_l", default=1.0)
parser.add_argument("--learning_rate", default=0.0001)
parser.add_argument("--weight_decay", default=0.)
parser.add_argument("--workers", default=8)
parser.add_argument("--mse_epochs", default=200)
parser.add_argument("--con_epochs", default=50)
parser.add_argument("--tune_epochs", default=50)
parser.add_argument("--feature_dim", default=512)
parser.add_argument("--high_feature_dim", default=128)
parser.add_argument("--k", default=10)
args = parser.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


if args.dataset == "Caltech-2V":
    args.con_epochs = 100
    seed = 5

def setup_seed(seed):
    # torch.manual_seed(seed)
    # torch.cuda.manual_seed_all(seed)
    # # np.random.seed(seed)
    # # random.seed(seed)
    # torch.backends.cudnn.deterministic = True
    np.random.seed(seed)
    random.seed(seed)

    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_knn_graph(data, k):
    #data:all data
    num_samples = data.size(0)
    graph = torch.zeros(num_samples, num_samples, dtype=torch.int32, device=data.device)

    for i in range(num_samples):
        distance = torch.sum((data - data[i])**2, dim=1)
        _, small_indices = torch.topk(distance, k, largest=False)  # +1 to exclude self from neighbors
        # Fill 1 in the graph for the k nearest neighbors
        graph[i, small_indices[1:]] = 1

    # Ensure the graph is symmetric
    result_graph = torch.max(graph, graph.t())

    return result_graph

def get_W(mv_data, k):
    data_loader2 = torch.utils.data.DataLoader(
        dataset,
        batch_size=data_size,
        shuffle=False,
        drop_last=False,
    )
    W = []
    for _, (xs, _, _) in enumerate(data_loader2):
        for i in range(view):
            result_graph = get_knn_graph(xs[i], k)
            W.append(result_graph)
    return W

dataset, dims, view, data_size, class_num = load_data(args.dataset)

data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )

def pretrain(epoch):   #通用步骤
    tot_loss = 0.
    criterion = torch.nn.MSELoss()
    for batch_idx, (xs, _, _) in enumerate(data_loader):
        for v in range(view):
            xs[v] = xs[v].to(device)
        optimizer.zero_grad()
        _, _, xrs, _ = model(xs)
        loss_list = []
        for v in range(view):
            loss_list.append(criterion(xs[v], xrs[v]))
        loss = sum(loss_list)
        loss.backward()
        optimizer.step()
        tot_loss += loss.item()
    print('Epoch {}'.format(epoch), 'Loss:{:.6f}'.format(tot_loss / len(data_loader)))

def contrastive_train(model, epoch, lam1, lam2, neib):
    tot_loss = 0.
    mes = torch.nn.MSELoss()
    for batch_idx, (xs, _, sample_idx) in enumerate(data_loader):
        for v in range(view):
            xs[v] = xs[v].to(device)
        optimizer.zero_grad()
        hs, qs, xrs, zs = model(xs)
        loss_list = []
        for v in range(view):
            w1 = neib[v][sample_idx][:, sample_idx]
            for w in range(v+1, view):
                w2 = neib[w][sample_idx][:, sample_idx]
                neibidx = (w1 & w2).to(device)
                loss_list.append(lam1 * criterion.forward_feature(hs[v], hs[w], neibidx))
                noise_hsv = hs[v] + torch.randn_like(hs[v]) * 0.01     #0.01
                noise_hsw = hs[v] + torch.randn_like(hs[v]) * 0.01
                loss_list.append(lam2 * -2 * F.cosine_similarity(model.predictor(noise_hsv), model.predictor(noise_hsw)).mean())
        #     loss_list.append(mes(xs[v], xrs[v]))
        loss = sum(loss_list)
        loss.backward()
        optimizer.step()
        tot_loss += loss.item()
    print('Epoch {}'.format(epoch), 'Loss:{:.6f}'.format(tot_loss/len(data_loader)))
    return tot_loss / len(data_loader)

for lam1 in [100]:
    for lam2 in [10]:
        accs = []
        nmis = []
        purs = []

        if not os.path.exists('./models'):
            os.makedirs('./models')
        T = 1
        maxacc = 0
        maxnmi = 0
        maxari = 0
        maxpur = 0
        drawloss = []
        for i in range(T):
            print("ROUND:{}".format(i+1))
            setup_seed(seed)
            model = Network(view, dims, args.feature_dim, args.high_feature_dim, class_num, device)
            print(model)
            print("Dataset:{}".format(args.dataset))
            print("Datasize:" + str(data_size))
            model = model.to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            criterion = Loss(args.batch_size, class_num, args.temperature_f, args.temperature_l, device).to(device)
            epoch = 1

            while epoch <= args.mse_epochs:
                pretrain(epoch)
                epoch += 1

            W = get_W(dataset, k=args.k)
            while epoch <= args.mse_epochs + args.con_epochs:
                drawloss = contrastive_train(model, epoch, lam1, lam2, W)
                if epoch == args.mse_epochs + args.con_epochs:

                    acc, nmi, ari, pur = valid(model, device, dataset, view, data_size, class_num, eval_h=False)

                epoch += 1
