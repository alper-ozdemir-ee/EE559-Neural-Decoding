import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr
import seaborn as sns
import random

PROCESSED_DIR = "processed_data"
HISTORY_BINS = 10
BATCH_SIZE = 1024
LEARNING_RATE = 0.001
EPOCHS = 50
EARLY_STOP_PATIENCE = 5
TEST_SIZE = 0.15
VAL_SIZE = 0.15
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(1)


def load_and_window_data(processed_dir, history_bins):
    all_X = []
    all_Y = []

    files = [f for f in os.listdir(processed_dir) if f.endswith(".npy")]

    for filename in files:
        filepath = os.path.join(processed_dir, filename)
        data_dict = np.load(filepath, allow_pickle=True).item()

        for key in data_dict:
            matrix = data_dict[key]

            neural_data = matrix[:96, :].T
            velocity_data = matrix[96:, :].T

            num_bins = neural_data.shape[0]

            if num_bins <= history_bins:
                continue

            for t in range(history_bins, num_bins):

                window = neural_data[t - history_bins : t, :]
                window = window.T

                target = velocity_data[t, :]

                all_X.append(window)
                all_Y.append(target)

    return np.array(all_X, dtype=np.float32), np.array(all_Y, dtype=np.float32)


class ReachingDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.from_numpy(X)
        self.Y = torch.from_numpy(Y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


class VelocityDecoderCNN(nn.Module):
    def __init__(self, input_channels=96, output_dim=2):
        super().__init__()

        self.conv_block = nn.Sequential(
            nn.Conv1d(input_channels, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, output_dim)
        )

    def forward(self, x):
        x = self.conv_block(x)
        x = self.global_pool(x)
        return self.head(x)


def calculate_angle_error_percent(preds_tensor, targets_tensor, scaler):
    preds_np = preds_tensor.detach().cpu().numpy()
    targets_np = targets_tensor.detach().cpu().numpy()

    preds_real = scaler.inverse_transform(preds_np)
    targets_real = scaler.inverse_transform(targets_np)

    theta_pred = np.arctan2(preds_real[:, 1], preds_real[:, 0])
    theta_target = np.arctan2(targets_real[:, 1], targets_real[:, 0])

    diff = np.abs(theta_pred - theta_target)
    diff = np.where(diff > np.pi, 2 * np.pi - diff, diff)

    mean_diff_rad = np.mean(diff)
    percent_error = (mean_diff_rad / np.pi) * 100.0

    return percent_error


if __name__ == "__main__":

    X_raw, Y_raw = load_and_window_data(PROCESSED_DIR, HISTORY_BINS)

    X_temp, X_test, y_temp, y_test = train_test_split(
        X_raw, Y_raw, test_size=TEST_SIZE, shuffle=True
    )

    relative_val_size = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val_size, shuffle=True
    )

    scaler_X = StandardScaler()

    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)

    X_train = scaler_X.fit_transform(X_train_flat).reshape(X_train.shape)
    X_val = scaler_X.transform(X_val_flat).reshape(X_val.shape)
    X_test = scaler_X.transform(X_test_flat).reshape(X_test.shape)

    scaler_Y = StandardScaler()
    y_train = scaler_Y.fit_transform(y_train)
    y_val = scaler_Y.transform(y_val)
    y_test = scaler_Y.transform(y_test)

    train_loader = DataLoader(
        ReachingDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(ReachingDataset(X_val, y_val), batch_size=BATCH_SIZE)
    test_loader = DataLoader(ReachingDataset(X_test, y_test), batch_size=BATCH_SIZE)

    model = VelocityDecoderCNN().to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    train_losses = []
    val_losses = []

    best_val_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        running_angle_err = 0.0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_angle_err += calculate_angle_error_percent(
                outputs, targets, scaler_Y
            )

        avg_train_loss = running_loss / len(train_loader)
        avg_train_angle = running_angle_err / len(train_loader)
        train_losses.append(avg_train_loss)

        model.eval()
        running_val_loss = 0.0
        running_val_angle = 0.0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)

                loss = criterion(outputs, targets)
                running_val_loss += loss.item()
                running_val_angle += calculate_angle_error_percent(
                    outputs, targets, scaler_Y
                )

        avg_val_loss = running_val_loss / len(val_loader)
        avg_val_angle = running_val_angle / len(val_loader)
        val_losses.append(avg_val_loss)

        scheduler.step(avg_val_loss)

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] | "
            f"Loss: {avg_train_loss:.4f} / {avg_val_loss:.4f} | "
            f"Angle Err: {avg_train_angle:.2f}% / {avg_val_angle:.2f}%"
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), "cnn_baseline_model.pth")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOP_PATIENCE:
                break

    if os.path.exists("cnn_baseline_model.pth"):
        model.load_state_dict(torch.load("cnn_baseline_model.pth"))

    model.eval()
    predictions = []
    actuals = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)

            predictions.append(outputs.cpu().numpy())
            actuals.append(targets.numpy())

    predictions = np.concatenate(predictions)
    actuals = np.concatenate(actuals)

    predictions = scaler_Y.inverse_transform(predictions)
    actuals = scaler_Y.inverse_transform(actuals)

    from mlp_v2 import perform_extended_analysis

    perform_extended_analysis(predictions, actuals)

    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.title("CNN Learning Curve")
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)
    os.makedirs("Plots", exist_ok=True)
    plt.savefig(os.path.join("Plots", "mlp_learning_curve.png"))
    os.makedirs("Plots", exist_ok=True)
    plt.savefig(os.path.join("Plots", "cnn_learning_curve.png"))
