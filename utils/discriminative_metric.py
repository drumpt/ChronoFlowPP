import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import accuracy_score
from utils.metric_utils import train_test_divide, extract_time
from tqdm.auto import tqdm


class Discriminator(nn.Module):
    def __init__(self, hidden_dim, dim):
        super(Discriminator, self).__init__()
        self.gru = nn.GRU(input_size=dim, hidden_size=hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

        nn.init.xavier_uniform_(self.fc.weight)
        for name, param in self.gru.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)

    def forward(self, x, lengths):
        # 가변 길이 처리
        lengths_tensor = torch.as_tensor(lengths, dtype=torch.int64, device='cpu')
        sorted_lengths, sorted_idx = lengths_tensor.sort(0, descending=True)
        x_sorted = x[sorted_idx].to(x.device)
        
        packed_x = nn.utils.rnn.pack_padded_sequence(
            x_sorted, sorted_lengths, batch_first=True, enforce_sorted=True
        )
        _, hidden = self.gru(packed_x)
        
        # 마지막 레이어의 hidden state 추출 및 역정렬
        last_hidden = hidden[-1]
        _, unsorted_idx = sorted_idx.sort(0)
        last_hidden = last_hidden[unsorted_idx].to(x.device)
        
        logit = self.fc(last_hidden)
        prob = torch.sigmoid(logit)
        return logit, prob


def batch_generator(data, time, batch_size):
    no = len(data)
    idx = np.random.permutation(no)
    train_idx = idx[:batch_size]
    X_mb = list(data[i] for i in train_idx)
    T_mb = list(time[i] for i in train_idx)
    return X_mb, T_mb


def pad_sequences(sequences, maxlen, dtype=torch.float32):
    batch_size = len(sequences)
    dim = sequences[0].shape[1]
    padded = torch.zeros(batch_size, maxlen, dim, dtype=dtype)
    lengths = []
    for i, seq in enumerate(sequences):
        length = min(len(seq), maxlen)
        lengths.append(length)
        padded[i, :length] = torch.as_tensor(seq[:length], dtype=dtype)
    return padded, lengths


def discriminative_score_metrics(
    ori_data,
    generated_data,
    scaler=None,
    device=None,
    iterations=2000,
    batch_size=128,
    epochs=None,
):
    ori_data = np.asarray(ori_data)
    generated_data = np.asarray(generated_data)
    no, seq_len, dim = ori_data.shape

    ori_normalized = ori_data
    gen_normalized = generated_data

    ori_time, ori_max_seq_len = extract_time(ori_normalized)
    generated_time, generated_max_seq_len = extract_time(gen_normalized)
    max_seq_len = max([ori_max_seq_len, generated_max_seq_len])

    hidden_dim = int(dim / 2)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    discriminator = Discriminator(hidden_dim, dim).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(discriminator.parameters())

    train_x, train_x_hat, test_x, test_x_hat, train_t, train_t_hat, test_t, test_t_hat = \
        train_test_divide(ori_normalized, gen_normalized, ori_time, generated_time)

    print(f"Real Data Mean: {np.mean(train_x):.4f}, Std: {np.std(train_x):.4f}")
    print(f"Fake Data Mean: {np.mean(train_x_hat):.4f}, Std: {np.std(train_x_hat):.4f}")

    if epochs is not None:
        # epoch mode: one epoch = every real (and fake) training record once
        iterations = int(epochs) * int(np.ceil(max(len(train_x), len(train_x_hat)) / batch_size))
    discriminator.train()
    for _ in tqdm(range(iterations), desc="Training"):
        X_mb, T_mb = batch_generator(train_x, train_t, batch_size)
        X_hat_mb, T_hat_mb = batch_generator(train_x_hat, train_t_hat, batch_size)

        X_mb_padded, X_mb_len = pad_sequences(X_mb, max_seq_len)
        X_hat_mb_padded, X_hat_mb_len = pad_sequences(X_hat_mb, max_seq_len)

        y_logit_real, _ = discriminator(X_mb_padded.to(device), X_mb_len)
        loss_real = criterion(y_logit_real, torch.ones_like(y_logit_real))

        y_logit_fake, _ = discriminator(X_hat_mb_padded.to(device), X_hat_mb_len)
        loss_fake = criterion(y_logit_fake, torch.zeros_like(y_logit_fake))

        loss = loss_real + loss_fake
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    discriminator.eval()
    with torch.no_grad():
        test_x_padded, test_x_len = pad_sequences(test_x, max_seq_len)
        test_x_hat_padded, test_x_hat_len = pad_sequences(test_x_hat, max_seq_len)

        _, y_pred_real = discriminator(test_x_padded.to(device), test_x_len)
        _, y_pred_fake = discriminator(test_x_hat_padded.to(device), test_x_hat_len)

        y_pred_real = y_pred_real.cpu().numpy()
        y_pred_fake = y_pred_fake.cpu().numpy()

    y_pred_final = np.concatenate((y_pred_real, y_pred_fake), axis=0)
    y_label_final = np.concatenate((np.ones_like(y_pred_real), np.zeros_like(y_pred_fake)), axis=0)
    
    acc = accuracy_score(y_label_final, (y_pred_final > 0.5))
    real_acc = accuracy_score(np.ones_like(y_pred_real), (y_pred_real > 0.5))
    fake_acc = accuracy_score(np.zeros_like(y_pred_fake), (y_pred_fake > 0.5))

    discriminative_score = np.abs(0.5 - acc)
    return discriminative_score, fake_acc, real_acc