import os
import socket
import json
import time
import urllib.request
import warnings
os.environ["HF_HUB_VERBOSITY"] = "error"
warnings.filterwarnings("ignore", message=".*unauthenticated.*")

import numpy as np
import chess
import torch
import torch.nn as nn
from torch.utils.data import IterableDataset, DataLoader
import torch.nn.functional as F
from datasets import load_dataset
import wandb as wb

LAYERS = 8
KERNELS = 128
MEMORY_TEMP = 0.1
SLOTS = 2048

SCALE = 400.0
BATCH = 256
LR = 1e-3
INITIAL_LR = 1e-7
WARMUP_STEPS = 200
GRAD_CLIP = 1.5
WEIGHT_DECAY = 1e-4
EPOCHS = 20
STEPS_PER_EPOCH = 2000
VAL_STEPS = 100
VAL_SEED = 0
WORKERS = 8
TRAIN_FILES = [f"standard_rated_2024_{m:02d}.parquet" for m in range(1, 13)]
VAL_FILES = [f"standard_rated_2025_{m:02d}.parquet" for m in (1, 2, 3)]

def maskToPlane(mask):
    b = np.array([mask], dtype="<u8").view(np.uint8)
    return np.unpackbits(b, bitorder="little").reshape(8, 8).astype(np.float32)

# output is 24x8x8
def createBoardRepresentation(board: chess.Board):
    t = np.zeros((24, 8, 8), dtype=np.float32)

    # 0-11: pieces
    attacks = [0, 0]
    for sq, p in board.piece_map().items():
        t[p.piece_type - 1 + (0 if p.color else 6), sq // 8, sq % 8] = 1
        attacks[0 if p.color else 1] |= int(board.attacks_mask(sq))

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
    return float(np.tanh(cp / SCALE))

def sendBoardToEvalServer(board: chess.Board, host='127.0.0.1', port=65432, modelName=None):
    board_tensor = createBoardRepresentation(board)
    
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect((host, port))
        if modelName:
            s.sendall(modelName.encode('utf-8').ljust(256, b'\x00'))
        s.sendall(b'\x00')
        s.sendall(board_tensor.tobytes())
        
        data = s.recv(4)
        score = np.frombuffer(data, dtype=np.float32)[0]
    
    return score

def mutateModelOnServer(modelName, amount=0.0001, host='127.0.0.1', port=65432):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect((host, port))
        s.sendall(modelName.encode('utf-8').ljust(256, b'\x00'))
        s.sendall(b'\x01')
        s.sendall(np.array([amount], dtype=np.float32).tobytes())
        
        data = s.recv(4)
        success = np.frombuffer(data, dtype=np.float32)[0]
    
    return bool(success)

def copyModelOnServer(srcName, dstName, host='127.0.0.1', port=65432):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect((host, port))
        s.sendall(srcName.encode('utf-8').ljust(256, b'\x00'))
        s.sendall(b'\x02')
        s.sendall(dstName.encode('utf-8').ljust(256, b'\x00'))
        
        data = s.recv(4)
        success = np.frombuffer(data, dtype=np.float32)[0]
    
    return bool(success)

MONITOR_URL = 'http://91.98.145.193:8088'

def postToMonitor(path, payload, baseUrl=None):
    baseUrl = baseUrl or os.environ.get('MONITOR_URL', MONITOR_URL)
    if not baseUrl:
        return False
    payload.setdefault('time', time.strftime('%H:%M:%S'))
    try:
        req = urllib.request.Request(baseUrl.rstrip('/') + path,
                                     data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=2):
            pass
        return True
    except Exception:
        return False

class ChessStream(IterableDataset):
    def __init__(self, files, shuffle, seed=None):
        self.files = files
        self.shuffle = shuffle
        self.seed = seed

    def __iter__(self):
        # HF splits shards across dataloader workers by itself
        ds = load_dataset("Lichess/fishnet-evals", data_files=self.files,
                          split="train", streaming=True)
        if self.shuffle:
            ds = ds.shuffle(seed=self.seed, buffer_size=20000)
        for e in ds:
            board = chess.Board(e["fen"])
            x = torch.from_numpy(createBoardRepresentation(board))
            y = torch.tensor(labelFromRow(e["cp"], e["mate"]), dtype=torch.float32)
            yield x, y

class Model(nn.Module):
    def __init__(self, layers=4, kernels=64):
        super().__init__()
        blocks = [nn.Conv2d(24, kernels, 3, padding=1), nn.BatchNorm2d(kernels), nn.ReLU()]
        for _ in range(layers - 1):
            blocks += [nn.Conv2d(kernels, kernels, 3, padding=1), nn.BatchNorm2d(kernels), nn.ReLU()]
        self.conv = nn.Sequential(*blocks)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(kernels * 64, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.fc(self.conv(x)).squeeze(1)


class LearnableMemory(nn.Module):
    def __init__(self, numSlots, embeddingDim):
        super().__init__()

        self.keys = nn.Parameter(
            torch.randn(numSlots, embeddingDim) * 0.02
        )

        self.values = nn.Parameter(
            torch.randn(numSlots, embeddingDim) * 0.02
        )

        self.lastPerplexity = 0.0
        self.lastQueryPerplexity = 0.0
        self.lastSharpness = 0.0

    def forward(self, query):
        query = F.normalize(query - query.mean(-1, keepdim=True), dim=-1)
        keys = F.normalize(self.keys - self.keys.mean(-1, keepdim=True), dim=-1)

        # soft lookup so keys receive gradients; expected usage gives slot perplexity
        weights = torch.softmax((query @ keys.T) / MEMORY_TEMP, dim=-1)
        with torch.no_grad():
            usage = weights.mean(0)
            usageEntropy = -(usage * usage.clamp_min(1e-12).log()).sum()
            self.lastPerplexity = torch.exp(usageEntropy).item()
            queryEntropy = -(weights * weights.clamp_min(1e-12).log()).sum(-1).mean()
            self.lastQueryPerplexity = torch.exp(queryEntropy).item()
            self.lastSharpness = weights.max(-1).values.mean().item()

        return weights @ self.values


class ModelMemory(nn.Module):
    def __init__(self, layers=4, kernels=64, slots=4096):
        super().__init__()

        self.inputGate = nn.Parameter(torch.zeros(24, 8, 8))

        self.conv = nn.ModuleList()
        inChannels = 24

        for _ in range(layers):
            self.conv.append(nn.Conv2d(inChannels, kernels, 3, padding=1))
            self.conv.append(nn.BatchNorm2d(kernels))
            inChannels = kernels

        self.memory = LearnableMemory(slots, kernels * 64)

        self.fc1 = nn.Linear(kernels * 64, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 1)
        
    def forward(self, x):
        # Input gate
        x = x * (2.0 * torch.sigmoid(self.inputGate))

        # Convolution
        for i in range(0, len(self.conv), 2):
            x = self.conv[i](x)
            x = self.conv[i + 1](x)
            x = F.relu(x)

        # Feature memory
        xFlat = x.flatten(start_dim=1)
        mem2 = self.memory(xFlat)
        gate2 = 2.0 * torch.sigmoid(mem2)
        x = xFlat * gate2 + mem2

        # Prediction
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = torch.tanh(self.fc3(x))
        
        return x.squeeze(1)

class ModelMemoryLopped(nn.Module):
    def __init__(self, layers=4, kernels=64, slots=4096, preLoopBlock = 2, postLoopBlock = 2):
        super().__init__()

        self.inputGate = nn.Parameter(torch.zeros(24, 8, 8))
        self.secondInputGate = nn.Parameter(torch.zeros(24, 8, 8))
        self.preLoopBlock = preLoopBlock
        self.postLoopBlock = postLoopBlock

        self.conv = nn.ModuleList()
        inChannels = 24

        self.convPreLoopBlock = nn.ModuleList()
        preChannels = 24
        for i in range(preLoopBlock):
            outChannels = 24 if i == preLoopBlock - 1 else kernels
            self.convPreLoopBlock.append(nn.Conv2d(preChannels, outChannels, 3, padding=1))
            preChannels = outChannels

        for _ in range(layers):
            self.conv.append(nn.Conv2d(inChannels, kernels, 3, padding=1))
            self.conv.append(nn.BatchNorm2d(kernels))
            inChannels = kernels

        self.secondPassBN = nn.ModuleList([
            nn.BatchNorm2d(kernels) for _ in range(layers)
        ])

        self.convFinal = nn.Conv2d(kernels, 24, 3, padding=1)

        self.convPostLoopBlock = nn.ModuleList([
            nn.Conv2d(inChannels, kernels, 3, padding=1) for _ in range(postLoopBlock)
        ])

        self.memory = LearnableMemory(slots, kernels * 64)

        self.fc1 = nn.Linear(kernels * 64, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 1)
        
    def forward(self, x):
        # Input gate
        x = x * (2.0 * torch.sigmoid(self.inputGate))

        # Convolution pre loop
        for block in range(self.preLoopBlock):
            x = self.convPreLoopBlock[block](x)
            x = F.relu(x)

        # Convolution
        for i in range(0, len(self.conv), 2):
            x = self.conv[i](x)
            x = self.conv[i + 1](x)
            x = F.relu(x)

        x = self.convFinal(x)
        x = F.relu(x)

        # Second input gate
        x = x * (2.0 * torch.sigmoid(self.secondInputGate))

        # Loop the output of the conv one more time
        for block, i in enumerate(range(0, len(self.conv), 2)):
            x = self.conv[i](x)
            x = self.secondPassBN[block](x)
            x = F.relu(x)

        # Conv post loop
        for block in range(self.postLoopBlock):
            x = self.convPostLoopBlock[block](x)
            x = F.relu(x)
        
        # Feature memory
        xFlat = x.flatten(start_dim=1)
        mem2 = self.memory(xFlat)
        gate2 = 2.0 * torch.sigmoid(mem2)
        x = xFlat * gate2 + mem2

        # Prediction
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = torch.tanh(self.fc3(x))
        
        return x.squeeze(1)


def batchMetrics(p, y):
    # signAcc: right winning side, only on decisive positions (|y| > 0.05)
    # tolAcc: prediction within 0.1 of the label
    p, y = p.detach(), y.detach()
    decisive = y.abs() > 0.05
    if decisive.any():
        signAcc = (torch.sign(p[decisive]) == torch.sign(y[decisive])).float().mean().item()
    else:
        signAcc = 0.0
    tolAcc = ((p - y).abs() < 0.1).float().mean().item()
    # cpErr: mean absolute error in centipawns, only non-mate positions with |cp| < 1000
    inRange = y.abs() < float(np.tanh(1000 / SCALE))
    if inRange.any():
        dp = SCALE * torch.atanh(p[inRange].clamp(-0.999, 0.999))
        dy = SCALE * torch.atanh(y[inRange].clamp(-0.999, 0.999))
        cpErr = (dp - dy).abs().mean().item()
    else:
        cpErr = 0.0
    return signAcc, tolAcc, cpErr

def evalModel(model, device):
    model.eval()
    # fixed seed: same shuffled val positions every epoch
    loader = DataLoader(ChessStream(VAL_FILES, shuffle=True, seed=VAL_SEED),
                        batch_size=BATCH, num_workers=0)
    lossSum, signSum, tolSum, cpSum, n = 0.0, 0.0, 0.0, 0.0, 0
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            if i >= VAL_STEPS:
                break
            x, y = x.to(device), y.to(device)
            p = model(x)
            s, t, c = batchMetrics(p, y)
            lossSum += nn.functional.mse_loss(p, y).item()
            signSum += s
            tolSum += t
            cpSum += c
            n += 1
    model.train()
    n = max(n, 1)
    return lossSum / n, signSum / n, tolSum / n, cpSum / n

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wb.init(project="chessEval", config={
        "scale": SCALE, "batch": BATCH, "lr": LR, "weightDecay": WEIGHT_DECAY,
        "initialLr": INITIAL_LR, "warmupSteps": WARMUP_STEPS, "gradClip": GRAD_CLIP,
        "stepsPerEpoch": STEPS_PER_EPOCH, "trainFiles": TRAIN_FILES, "valFiles": VAL_FILES,
        "valSteps": VAL_STEPS, "valSeed": VAL_SEED, "layers": LAYERS, "kernels": KERNELS, "slots": SLOTS,
    })
    # uploads all .py files next to this script to the run
    wb.run.log_code(root=os.path.dirname(os.path.abspath(__file__)),
                    include_fn=lambda p: p.endswith(".py"))

    model = ModelMemory(layers=LAYERS, kernels=KERNELS, slots=SLOTS).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    buffers = sum(b.numel() for b in model.buffers())  # BatchNorm running stats
    sizeMb = (sum(p.numel() * p.element_size() for p in model.parameters())
              + sum(b.numel() * b.element_size() for b in model.buffers())) / 1024**2
    wb.config.update({
        "params/trainable": trainable,
        "params/nonTrainable": frozen,
        "params/buffers": buffers,
        "params/total": trainable + frozen,
        "params/sizeMb": round(sizeMb, 2),
    })
    print(f"trainable {trainable:,} | non-trainable {frozen:,} | buffers {buffers:,} | {sizeMb:.1f} MB")

    wb.watch(model, log="gradients", log_freq=500)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    crit = nn.MSELoss()

    loader = DataLoader(ChessStream(TRAIN_FILES, shuffle=True), batch_size=BATCH,
                        num_workers=WORKERS, pin_memory=True)
    it = iter(loader)

    globalStep = 0
    for epoch in range(EPOCHS):
        running, runSign, runTol, runCp = 0.0, 0.0, 0.0, 0.0
        runMemFeat, runQueryFeat, runSharpFeat = 0.0, 0.0, 0.0
        for step in range(STEPS_PER_EPOCH):
            x, y = next(it)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            p = model(x)
            loss = crit(p, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            lr = LR if globalStep >= WARMUP_STEPS else INITIAL_LR + (LR - INITIAL_LR) * globalStep / WARMUP_STEPS
            for group in opt.param_groups:
                group["lr"] = lr
            opt.step()

            s, t, c = batchMetrics(p, y)
            running += loss.item()
            runSign += s
            runTol += t
            runCp += c
            runMemFeat += model.memory.lastPerplexity
            runQueryFeat += model.memory.lastQueryPerplexity
            runSharpFeat += model.memory.lastSharpness
            globalStep += 1
            if step % 50 == 49:
                wb.log({"train/loss": running / 50,
                        "train/signAcc": runSign / 50,
                        "train/tolAcc": runTol / 50,
                        "train/cpErr": runCp / 50,
                        "train/memPerplexityFeature": runMemFeat / 50,
                        "train/memQueryPerplexityFeature": runQueryFeat / 50,
                        "train/memSharpnessFeature": runSharpFeat / 50,
                        "epoch": epoch}, step=globalStep)
                running, runSign, runTol, runCp = 0.0, 0.0, 0.0, 0.0
                runMemFeat, runQueryFeat, runSharpFeat = 0.0, 0.0, 0.0

        valLoss, valSign, valTol, valCp = evalModel(model, device)
        wb.log({"val/loss": valLoss, "val/signAcc": valSign, "val/tolAcc": valTol,
                "val/cpErr": valCp}, step=globalStep)
        print(f"epoch {epoch + 1} val loss {valLoss:.4f} signAcc {valSign:.3f} "
              f"tolAcc {valTol:.3f} cpErr {valCp:.0f}")

        torch.save(model.state_dict(), "model.pt")
        wb.save("model.pt")

if __name__ == "__main__":
    main()