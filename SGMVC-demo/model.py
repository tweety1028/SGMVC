from dataloader import *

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

# def get_W(mv_data, k):
#     W = []
#     mv_data_loader, num_views, num_samples, _ = get_all_multiview_data(mv_data)
#     for _, (sub_data_views, _, _) in enumerate(mv_data_loader):
#         for i in range(num_views):
#             result_graph = get_knn_graph(sub_data_views[i], k)
#             W.append(result_graph)
#     return W

def psedo_labeling(model, dataset, batch_size):
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )
    commonZ_list = []
    for batch_idx, (xs, y, _) in enumerate(loader):
        with torch.no_grad():
            xrs, zs = model(xs)
            commonz = model.fusion(zs)
            commonZ_list.append(commonz)
    commonZ = torch.cat(commonZ_list, dim=0)
    psedo_labels = model.clustering(commonZ)
    model.psedo_labels = psedo_labels

import torch

def get_knn_graph(data, k):
    num_samples = data.size(0)
    graph = torch.zeros(num_samples, num_samples, dtype=torch.int32, device=data.device)

    for i in range(num_samples):
        distance = torch.sum((data - data[i])**2, dim=1)
        _, small_indices = torch.topk(distance, k+1, largest=False)  # +1 to include self
        # Fill 1 in the graph for the k nearest neighbors
        graph[i, small_indices[1:]] = 1

    # Ensure the graph is symmetric
    result_graph = torch.max(graph, graph.t())
    return result_graph

def psedo_labeling(model, dataset, batch_size):
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )
    commonZ_list = []
    for batch_idx, (xs, y, _) in enumerate(loader):
        with torch.no_grad():
            hs, qs, xrs, zs = model(xs)
            u = model.forward_fusion(hs)
            commonZ_list.append(u)
    commonZ = torch.cat(commonZ_list, dim=0)
    psedo_labels = model.clustering(commonZ)
    return psedo_labels

def find_positive_samples(y_matrix, knn_graph):
    num_samples = y_matrix.size(0)
    positive_samples = torch.zeros(num_samples, num_samples, dtype=torch.int32)

    # Iterate over each sample to find its positive samples
    for i in range(num_samples):
        current_samples = torch.where(knn_graph[i] == 1)[0]
        current_labels = y_matrix[i][current_samples]

        # Start with samples that are both neighbors and have the same label
        positive_samples[i][current_samples] = (current_labels == 1) & (knn_graph[i] == 1)

        # Recursively find positive samples
        while True:
            new_samples = torch.where(knn_graph[current_samples] == 1)[0]
            new_labels = y_matrix[current_samples][new_samples]

            if torch.any(new_labels == 1):
                positive_samples[i][new_samples] = 1
                current_samples = torch.unique(torch.cat([current_samples, new_samples]))
                current_labels = y_matrix[i][current_samples]
            else:
                break

    return positive_samples

# # Example usage
# data = torch.randn(100, 5)  # 100 samples, 5 features
# k = 4
# psedo_labels = psedo_labeling(model, dataset, batch_size)
# y_matrix = (psedo_labels.view(-1, 1) == psedo_labels.view(1, -1)).int()
# knn_graph = get_knn_graph(data, k)
#
# positive_samples = find_positive_samples(y_matrix, knn_graph)
# print("Positive Samples Matrix:\n", positive_samples)