from datasets import load_dataset
import chess
import numpy as np
from pprint import pprint

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import wandb as wb

ds = load_dataset("Lichess/fishnet-evals", split="train", streaming=True)

def maskToPlane(mask):
    return np.array([(mask >> i) & 1 for i in range(64)], dtype=np.float32).reshape(8, 8)

#output is 24x8x8
def createBoardRepresentation(board: chess.Board):
    t = np.zeros((24, 8, 8), dtype=np.float32)

    # 0-11: pieces
    attacks = [0, 0]
    for sq, p in board.piece_map().items():
        t[p.piece_type - 1 + (0 if p.color else 6), sq // 8, sq % 8] = 1
        attacks[0 if p.color else 1] |= board.attacks_mask(sq)

    # 12: side to move
    t[12] = 1.0 if board.turn else 0.0

    # 13-16: castling rights (white K, white Q, black K, black Q)
    t[13] = board.has_kingside_castling_rights(chess.WHITE)
    t[14] = board.has_queenside_castling_rights(chess.WHITE)
    t[15] = board.has_kingside_castling_rights(chess.BLACK)
    t[16] = board.has_queenside_castling_rights(chess.BLACK)

    # 17: en passant square
    if board.ep_square is not None:
        t[17, board.ep_square // 8, board.ep_square % 8] = 1

    # 18: pieces giving check
    t[18] = maskToPlane(board.checkers_mask())

    # 19-20: origin and target squares of legal moves
    fromMask = toMask = 0
    for m in board.legal_moves:
        fromMask |= 1 << m.from_square
        toMask |= 1 << m.to_square
    t[19] = maskToPlane(fromMask)
    t[20] = maskToPlane(toMask)

    # 21-22: squares attacked by white and by black
    t[21] = maskToPlane(attacks[0])
    t[22] = maskToPlane(attacks[1])

    # 23: halfmove clock, scaled
    t[23] = min(board.halfmove_clock, 100) / 100.0

    return t

def labelFromRow(cp, mate):
    if mate is not None:
        return 1.0 if mate > 0 else -1.0
    return float(np.tanh(cp / 400.0))

class ChessDataset(Dataset):
    def __init__(self, ds, transform=None):
        self.ds = ds
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        e = self.ds[idx]
        board = chess.Board(e["fen"])
        t = createBoardRepresentation(board)
        if self.transform:
            t = self.transform(t)
        return t, labelFromRow(e["cp"], e["mate"])

class Model(nn.Module):
    def __init__(self, layers=4, kernelSize=3, kernels=32):
        super(Model, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(24, kernels, kernelSize),
            nn.ReLU(),
            nn.MaxPool2d(2),
            *[nn.Sequential(
                nn.Conv2d(kernels, kernels, kernelSize),
                nn.ReLU(),
                nn.MaxPool2d(2)
            ) for _ in range(layers)]
        )
        self.fc = nn.Sequential(
            nn.Linear(kernels * 4 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
    
    def forward(self, x):
        x = self.conv(x)
        x = x.view(-1, self.num_flat_features(x))
        return self.fc(x)

    def num_flat_features(self, x):
        size = x.size()[1:]  # all dimensions except the batch dimension
        num_features = 1
        for s in size:
            num_features *= s
        return num_features

EPOCHS = 10
STEPS = 1000
WEIGHT_DECAY = 0.0001
LEARNING_RATE = 0.001

if __name__ == "__main__":
    wb.init(project="chessEval")
    model = Model(layers=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, amsgrad=True)
    criterion = nn.BCEWithLogitsLoss()

    dataset = ChessDataset(ds, transform=None)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    for epoch in range(100):
        running_loss = 0.0
        for i, data in enumerate(dataloader, 0):
            inputs, labels = data

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels.unsqueeze(1))
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if i % 10 == 9:
                print(f"[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 10:.3f}")
                running_loss = 0.0
        print(f"Epoch {epoch} complete")