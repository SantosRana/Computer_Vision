
from face_emotion.face_landmark import *
from face_emotion.preprocessing import *
from face_emotion.graph_dataset import *
import torch.nn.functional as F 

# 1. Predict emotion from a single image using the trained EmotionGCN model.
def predict_emotion(image_path, model, extractor, edge_index, device):
    """Predict emotion from a single image using the trained EmotionGCN model.      
    Args:
        image_path (str): Path to the input image.
        model (nn.Module): Trained EmotionGCN model.
        extractor (callable): Mediapipe landmark extractor.
        edge_index (torch.Tensor): Edge index for the graph.
        device (torch.device): Device to run the model on.
    Returns:
        int: Predicted emotion class index.
        np.ndarray: Probabilities for each emotion class.
    """
    
    # Extract landmarks
    landmarks = extract_landmarks(image_path, extractor)

    if landmarks is None:
        print("No face detected.")
        return None

    # Normalize (same as training)
    node_features = process_and_normalize_landmarks(landmarks)

    if node_features is None:
        print("Too many missing landmarks.")
        return None

    node_features = node_features[:468]

    # Compute expression features
    expr = compute_expression_features(node_features)  # shape [5]
    expr = torch.tensor(expr, dtype=torch.float32).unsqueeze(0)  # [1,5]

    # 4️⃣ Create PyG Data object
    data = Data(
        x=node_features.float(),
        edge_index=edge_index,
        expr=expr
    )

    # Create batch vector manually (single graph)
    data.batch = torch.zeros(node_features.size(0), dtype=torch.long)

    data = data.to(device)

    # 5️⃣ Forward pass
    with torch.no_grad():
        logits = model(data)
        probs = F.softmax(logits, dim=1)
        pred = torch.argmax(probs, dim=1)

    return pred.item(), probs.squeeze().cpu().numpy()

