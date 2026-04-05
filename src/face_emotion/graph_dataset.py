import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

# Expression Feature Engineering
def compute_expression_features(landmarks):
    """
    Compute handcrafted geometric expression features from facial landmarks.

    Features are normalized by inter-ocular distance to maintain
    scale invariance across faces.

    Args:
        landmarks (torch.Tensor): Tensor of shape [468, 3]
                                  containing normalized landmark coordinates.

    Returns:
        torch.Tensor: Tensor of shape [5] containing:
            - mouth_open: Vertical mouth opening
            - mouth_width: Horizontal mouth expansion
            - eye_open: Average eye openness
            - brow_height: Eyebrow-to-eye distance
            - jaw_drop: Chin-to-nose distance
    """

    def dist(a, b):
        """Compute Euclidean distance between two landmarks."""
        return torch.norm(landmarks[a] - landmarks[b])

    # Inter-ocular distance for scale normalization
    inter_ocular = dist(33, 263)
    if inter_ocular == 0:
        inter_ocular = torch.tensor(1.0)

    # Mouth features
    mouth_open = dist(13, 14) / inter_ocular
    mouth_width = dist(61, 291) / inter_ocular

    # Eye openness
    left_eye_open = dist(159, 145) / inter_ocular
    right_eye_open = dist(386, 374) / inter_ocular
    eye_open = (left_eye_open + right_eye_open) / 2.0

    # Brow height relative to eye
    left_brow_eye = dist(70, 159) / inter_ocular
    right_brow_eye = dist(300, 386) / inter_ocular
    brow_height = (left_brow_eye + right_brow_eye) / 2.0

    # Jaw drop (useful for surprise/fear separation)
    jaw_drop = dist(1, 152) / inter_ocular

    return torch.stack([
        mouth_open,
        mouth_width,
        eye_open,
        brow_height,
        jaw_drop
    ])


# Landmark Graph Dataset
class LandmarkGraphDataset(Dataset):
    """
    Custom PyTorch Dataset for facial emotion classification using
    landmark-based graph representation.

    Each sample returns a PyG `Data` object containing:
        - x: Node features (landmarks)
        - edge_index: Graph connectivity
        - y: Emotion label
        - expr: Handcrafted geometric expression features

    Args:
        features (list or Tensor): Landmark tensors [N_samples, 468, 3]
        labels (list or Tensor): Corresponding emotion labels
        edge_index (Tensor): Graph connectivity matrix
        train (bool): Whether dataset is used for training (enables augmentation)
        minority_classes (list): List of class indices for stronger augmentation
        use_iris (bool): Whether to keep iris landmarks (if present)
    """

    def __init__(self,
                 features,
                 labels,
                 edge_index,
                 train=True,
                 minority_classes=None,
                 use_iris=False):

        self.features = features
        self.labels = labels
        self.edge_index = edge_index
        self.train = train
        self.minority_classes = minority_classes
        self.use_iris = use_iris

    def __len__(self):
        """Return total number of samples."""
        return len(self.features)

    def __getitem__(self, idx):
        """
        Retrieve one sample and apply augmentation + feature computation.

        Returns:
            torch_geometric.data.Data
        """

        # Clone to avoid modifying original tensor
        x = self.features[idx].clone().float()
        y = self.labels[idx].clone().long()

        # Remove iris landmarks if not used
        if not self.use_iris and x.shape[0] >= 468:
            x = x[:468]

        # Apply dynamic augmentation during training only
        if self.train:
            x = self.augment(x, y)

        # Compute handcrafted expression features AFTER augmentation
        expr = compute_expression_features(x)

        return Data(
            x=x,
            edge_index=self.edge_index,
            y=y,
            expr=expr.unsqueeze(0)  # Shape [1, 5] for batching
        )

    # Data Augmentation
    def augment(self, x, label):
        """
        Enhanced geometry-preserving augmentations.
        Stronger augmentation for underperforming classes.
        """
        
        is_minority = label.item() in self.minority_classes
        
        # Adjust probabilities and strengths based on class
        if is_minority:
            noise_prob = 0.7
            noise_scale = 0.008
            rotate_prob = 0.5
            rotate_range = 8  # degrees
            scale_prob = 0.5
            scale_range = (0.97, 1.03)
        else:
            noise_prob = 0.3
            noise_scale = 0.003
            rotate_prob = 0.2
            rotate_range = 3
            scale_prob = 0.2
            scale_range = (0.99, 1.01)
        
        # 1. Gaussian noise
        if torch.rand(1) < noise_prob:
            x = x + torch.randn_like(x) * noise_scale
        
        # 2. Small in-plane rotation (Z-axis)
        if torch.rand(1) < rotate_prob:
            angle = torch.empty(1).uniform_(-rotate_range, rotate_range).item()
            angle = torch.deg2rad(torch.tensor(angle))
            
            cos_a, sin_a = torch.cos(angle), torch.sin(angle)
            R = torch.tensor([
                [cos_a, -sin_a],
                [sin_a,  cos_a]
            ])
            
            x[:, :2] = torch.matmul(x[:, :2], R.T)
        
        # 3. Uniform scaling
        if torch.rand(1) < scale_prob:
            scale = torch.empty(1).uniform_(*scale_range).item()
            x = x * scale
        
        # 4. NEW: Horizontal flip (50% chance for minority)
        if is_minority and torch.rand(1) < 0.3:
            x[:, 0] = -x[:, 0]  # Flip X coordinate
            # Note: This works because face is centered at origin
        
        # 5. NEW: Small translation (helps with slight misalignments)
        if is_minority and torch.rand(1) < 0.3:
            translation = torch.randn(2) * 0.02  # Small XY shift
            x[:, :2] = x[:, :2] + translation
        
        return x