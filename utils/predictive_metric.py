import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import mean_absolute_error
from utils.metric_utils import extract_time
from tqdm.auto import tqdm
from torch.utils.data import Dataset, DataLoader


class PredictiveDataset(Dataset):
    """Dataset for predictive score training."""
    
    def __init__(self, data, time_data, max_seq_len, dim):
        self.data = data
        self.time_data = time_data
        self.max_seq_len = max_seq_len
        self.dim = dim
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # Prepare input: all features except last, output: last feature shifted by 1
        X = self.data[idx][:-1, :(self.dim-1)]  # Input features
        Y = self.data[idx][1:, (self.dim-1):self.dim]  # Target (next step)
        T = self.time_data[idx] - 1  # Time length
        
        return X, Y, T


class Predictor(nn.Module):
    """Post-hoc RNN predictor for one-step ahead prediction."""
    
    def __init__(self, hidden_dim, input_dim):
        super(Predictor, self).__init__()
        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
        
        # Initialize weights
        nn.init.xavier_uniform_(self.fc.weight)
        for name, param in self.gru.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
    
    def forward(self, x, lengths):
        """
        Args:
            x: padded sequences [batch_size, max_seq_len, input_dim]
            lengths: actual sequence lengths [batch_size]
        
        Returns:
            y_hat: predictions [batch_size, max_seq_len, 1]
        """
        # Handle variable-length sequences
        # lengths must be on CPU for pack_padded_sequence
        if isinstance(lengths, list):
            lengths_tensor = torch.tensor(lengths, dtype=torch.int64)
        else:
            lengths_tensor = torch.as_tensor(lengths, dtype=torch.int64)
        
        # Ensure lengths are on CPU
        lengths_tensor = lengths_tensor.cpu()
        
        sorted_lengths, sorted_idx = lengths_tensor.sort(0, descending=True)
        x_sorted = x[sorted_idx]
        
        # Pack sequences (lengths must be CPU tensor)
        packed_x = nn.utils.rnn.pack_padded_sequence(
            x_sorted, sorted_lengths, batch_first=True, enforce_sorted=True
        )
        
        # GRU forward pass
        packed_outputs, _ = self.gru(packed_x)
        
        # Unpack sequences
        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            packed_outputs, batch_first=True
        )
        
        # Unsort to original order
        _, unsorted_idx = sorted_idx.sort(0)
        outputs = outputs[unsorted_idx]
        
        # Predict
        y_hat = self.fc(outputs)
        
        return y_hat


def pad_sequences(sequences, maxlen, dtype=torch.float32):
    """Pad sequences to the same length."""
    batch_size = len(sequences)
    dim = sequences[0].shape[1]
    padded = torch.zeros(batch_size, maxlen, dim, dtype=dtype)
    lengths = []
    for i, seq in enumerate(sequences):
        length = min(len(seq), maxlen)
        lengths.append(length)
        padded[i, :length] = torch.as_tensor(seq[:length], dtype=dtype)
    return padded, lengths


def predictive_score_metrics(
    ori_data,
    generated_data,
    device=None,
    iterations=5000,
    seed=None,
    epochs=None,
    batch_size=128,
):
    """Report the performance of Post-hoc RNN one-step ahead prediction.
    
    Args:
        ori_data: original data
        generated_data: generated synthetic data
    
    Returns:
        predictive_score: MAE of the predictions on the original data
    """
    # Set seed for reproducible evaluation
    import random
    import os
    print(f"[DEBUG] Setting seed to {seed}")
    
    # Set all possible seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # Force deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Disable TF32 for maximum precision
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    
    # Force deterministic algorithms
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)
    
    # Test random state after seed setting
    test_rand = torch.randn(3)
    print(f"[DEBUG] Test random after seed: {test_rand.tolist()}")
    
    ori_data = np.asarray(ori_data)
    generated_data = np.asarray(generated_data)
    no, seq_len, dim = ori_data.shape
    
    # Extract time information
    ori_time, ori_max_seq_len = extract_time(ori_data)
    generated_time, generated_max_seq_len = extract_time(generated_data)
    max_seq_len = max([ori_max_seq_len, generated_max_seq_len])
    
    # Network parameters
    hidden_dim = int(dim / 2)
    batch_size = int(batch_size)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize predictor
    predictor = Predictor(hidden_dim, dim - 1).to(device)
    criterion = nn.L1Loss()
    optimizer = optim.Adam(predictor.parameters())
    
    # Debug: Check initial model weights
    first_param = next(predictor.parameters())
    print(f"[DEBUG] Initial model weights (first 3): {first_param.flatten()[:3].tolist()}")
    
    # Create dataset and dataloader for reproducible training
    train_dataset = PredictiveDataset(generated_data, generated_time, max_seq_len, dim)
    
    # Create generator for reproducible shuffling
    generator = torch.Generator()
    generator.manual_seed(seed)  # Use provided seed for reproducibility
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        generator=generator,
        drop_last=False
    )
    
    # Training using synthetic dataset
    predictor.train()
    batch_count = 0
    
    # Calculate how many epochs we need
    batches_per_epoch = len(train_loader)
    if epochs is not None:
        # epoch mode: one epoch = every synthetic training record once
        iterations = int(epochs) * batches_per_epoch
    num_epochs = (iterations + batches_per_epoch - 1) // batches_per_epoch  # Ceiling division
    
    with tqdm(total=iterations, desc="Training predictor") as pbar:
        for epoch in range(num_epochs):
            for batch_idx, (X_mb, Y_mb, T_mb) in enumerate(train_loader):
                if batch_count >= iterations:
                    break
                
                # Debug: Log first batch info
                if batch_count == 0:
                    print(f"[DEBUG] First batch - X shape: {[x.shape for x in X_mb[:3]]}")
                    if len(X_mb) > 0:
                        print(f"[DEBUG] First batch - X[0] first 3 values: {X_mb[0].flatten()[:3].tolist()}")
                    
                # Pad sequences
                X_mb_padded, X_mb_len = pad_sequences(X_mb, max_seq_len - 1)
                Y_mb_padded, Y_mb_len = pad_sequences(Y_mb, max_seq_len - 1)
                
                # Ensure lengths match
                assert X_mb_len == Y_mb_len, "Input and output lengths should match"
                
                # Forward pass
                X_mb_tensor = X_mb_padded.to(device)
                Y_mb_tensor = Y_mb_padded.to(device)
                
                y_pred = predictor(X_mb_tensor, X_mb_len)
                
                # Compute loss (only on valid positions)
                loss = 0
                for i, length in enumerate(X_mb_len):
                    loss += criterion(y_pred[i, :length], Y_mb_tensor[i, :length])
                loss = loss / len(X_mb_len)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                batch_count += 1
                pbar.update(1)
                
            if batch_count >= iterations:
                break
    
    # Test on original data
    predictor.eval()
    idx = np.random.permutation(len(ori_data))
    test_idx = idx[:no]
    
    X_mb = [ori_data[i][:-1, :(dim-1)] for i in test_idx]
    T_mb = [ori_time[i] - 1 for i in test_idx]
    Y_mb = [ori_data[i][1:, (dim-1):dim] for i in test_idx]
    
    # Pad sequences
    X_mb_padded, X_mb_len = pad_sequences(X_mb, max_seq_len - 1)
    Y_mb_padded, Y_mb_len = pad_sequences(Y_mb, max_seq_len - 1)
    
    # Prediction
    with torch.no_grad():
        X_mb_tensor = X_mb_padded.to(device)
        pred_Y_curr = predictor(X_mb_tensor, X_mb_len)
        pred_Y_curr = pred_Y_curr.cpu().numpy()
    
    # Compute MAE
    MAE_temp = 0
    for i in range(no):
        length = X_mb_len[i]
        y_true = Y_mb[i][:length]
        y_pred = pred_Y_curr[i, :length, 0]
        MAE_temp += mean_absolute_error(y_true.flatten(), y_pred.flatten())
    
    predictive_score = MAE_temp / no
    
    return predictive_score
