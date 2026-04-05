import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, BatchNorm, AttentionalAggregation, global_mean_pool, global_max_pool


class EmotionGCN(nn.Module):
    """
    Graph Convolutional Network (GCN) model for facial emotion recognition.

    This model processes facial landmark graphs using stacked GCN layers,
    applies both mean and max pooling to capture global node features,
    and concatenates additional expression-level features before classification.

    Architecture:
        - Three GCNConv layers with BatchNorm and ReLU activations
        - Global mean and max pooling to aggregate node features
        - Concatenation with expression features (e.g., handcrafted descriptors)
        - Two fully connected layers with dropout for classification

    Args:
        num_node_features (int): Number of input features per node (default: 3).
        num_classes (int): Number of emotion classes to predict (default: 7).
        expr_feature_dim (int): Dimension of additional expression features (default: 5).

    Forward Input:
        data (torch_geometric.data.Data):
            - x: Node feature matrix of shape [num_nodes, num_node_features]
            - edge_index: Graph connectivity (COO format)
            - batch: Batch vector assigning nodes to graphs
            - expr: Expression features of shape [batch_size, expr_feature_dim]

    Forward Output:
        torch.Tensor: Logits of shape [batch_size, num_classes]
    """

    def __init__(self, num_node_features=3, num_classes=7, expr_feature_dim=5): 
        super(EmotionGCN, self).__init__()


        # ----- GCN Backbone -----
        self.conv1 = GCNConv(num_node_features, 64)
        self.bn1 = nn.BatchNorm1d(64)

        self.conv2 = GCNConv(64, 128)
        self.bn2 = nn.BatchNorm1d(128)

        self.conv3 = GCNConv(128, 256)
        self.bn3 = nn.BatchNorm1d(256)

        self.expr_bn = nn.BatchNorm1d(expr_feature_dim)
        # ----- Classifier (512 + expression features) -----
        self.fc1 = nn.Linear(512 + expr_feature_dim, 128)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, data):
        
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # ----- GCN Layers -----
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)

        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)

        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.relu(x)

        # ----- Mean + Max Pooling -----
        x_mean = global_mean_pool(x, batch)  # Shape: [batch_size, 256]
        x_max = global_max_pool(x, batch)    # Shape: [batch_size, 256]
        x = torch.cat([x_mean, x_max], dim=1)  # Shape: [batch_size, 512]

        # ----- Concatenate Expression Features -----
        # expr_features should be shape [batch_size, 5]
        expr_features = self.expr_bn(data.expr)
        x = torch.cat([x, expr_features], dim=1)

        # ----- Fully Connected Head -----
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x 