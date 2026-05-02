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


def perform_extended_analysis(predictions, actuals):
    print("\n" + "=" * 50)
    print("      MLP FINAL PERFORMANCE REPORT")
    print("=" * 50)

    r2_x = r2_score(actuals[:, 0], predictions[:, 0])
    r2_y = r2_score(actuals[:, 1], predictions[:, 1])

    pcc_x, _ = pearsonr(actuals[:, 0], predictions[:, 0])
    pcc_y, _ = pearsonr(actuals[:, 1], predictions[:, 1])

    rmse_x = np.sqrt(mean_squared_error(actuals[:, 0], predictions[:, 0]))
    rmse_y = np.sqrt(mean_squared_error(actuals[:, 1], predictions[:, 1]))

    print(f"\n[1] LINEAR TRAJECTORY METRICS")
    print(f"--------------------------------------------------")
    print(f"Metric   |   Vx (X-Axis)    |   Vy (Y-Axis)")
    print(f"---------|------------------|-----------------")
    print(f"R²       |      {r2_x:.3f}       |     {r2_y:.3f}")
    print(f"PCC (r)  |      {pcc_x:.3f}       |     {pcc_y:.3f}")
    print(f"RMSE     |    {rmse_x:.1f} mm/s    |   {rmse_y:.1f} mm/s")

    angles_true = np.arctan2(actuals[:, 1], actuals[:, 0])
    angles_pred = np.arctan2(predictions[:, 1], predictions[:, 0])

    speed_true = np.linalg.norm(actuals, axis=1)
    mask = speed_true > 10.0

    valid_angles_true = angles_true[mask]
    valid_angles_pred = angles_pred[mask]

    if len(valid_angles_true) > 0:

        error_rads = valid_angles_pred - valid_angles_true
        error_rads = (error_rads + np.pi) % (2 * np.pi) - np.pi
        abs_error_deg = np.degrees(np.abs(error_rads))

        mean_abs_err = np.mean(abs_error_deg)
        std_abs_err = np.std(abs_error_deg)

        print(f"\n[2] DIRECTIONAL METRICS (Speed > 10mm/s)")
        print(f"--------------------------------------------------")
        print(f"Avg Absolute Error (MAE): {mean_abs_err:.2f}°")
        print(f"Spread (Std Deviation):   {std_abs_err:.2f}°")
    else:
        mean_abs_err, std_abs_err = 0, 0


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

                window = neural_data[t - history_bins : t, :].flatten()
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


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

    def forward(self, x):
        return x + self.block(x)


class VelocityDecoderMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()

        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, 1024), nn.LayerNorm(1024), nn.ReLU()
        )

        self.res_blocks = nn.Sequential(
            ResidualBlock(1024),
            ResidualBlock(1024),
            nn.LayerNorm(1024),
            nn.Linear(1024, 512),
            nn.ReLU(),
            ResidualBlock(512),
            ResidualBlock(512),
            nn.LayerNorm(512),
            nn.Linear(512, 256),
            nn.ReLU(),
            ResidualBlock(256),
            ResidualBlock(256),
        )

        self.head = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.LayerNorm(128),
            nn.Linear(128, output_dim),
        )

    def forward(self, x):
        x = self.input_layer(x)
        x = self.res_blocks(x)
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
    X_train = scaler_X.fit_transform(X_train)
    X_val = scaler_X.transform(X_val)
    X_test = scaler_X.transform(X_test)

    scaler_Y = StandardScaler()

    y_train = scaler_Y.fit_transform(y_train)
    y_val = scaler_Y.transform(y_val)
    y_test = scaler_Y.transform(y_test)

    train_loader = DataLoader(
        ReachingDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(ReachingDataset(X_val, y_val), batch_size=BATCH_SIZE)
    test_loader = DataLoader(ReachingDataset(X_test, y_test), batch_size=BATCH_SIZE)

    input_dim = X_train.shape[1]
    output_dim = 2

    model = VelocityDecoderMLP(input_dim, output_dim).to(device)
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

            angle_err = calculate_angle_error_percent(outputs, targets, scaler_Y)
            running_angle_err += angle_err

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

                angle_err = calculate_angle_error_percent(outputs, targets, scaler_Y)
                running_val_angle += angle_err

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
            torch.save(model.state_dict(), "mlp_baseline_model.pth")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                break

    if os.path.exists("mlp_baseline_model.pth"):
        model.load_state_dict(torch.load("mlp_baseline_model.pth"))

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

    perform_extended_analysis(predictions, actuals)

    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.title("MLP Learning Curve")
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)
    os.makedirs("Plots", exist_ok=True)
    plt.savefig(os.path.join("Plots", "mlp_learning_curve.png"))
