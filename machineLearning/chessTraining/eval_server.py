# tcp socket based evaluation server
# client sends chess board position in tensor format
# server returns evaluation score

import socket
import shutil
import numpy as np
import torch
from main import Model, LAYERS, KERNELS
import time

MODEL_PATH = "model.pt"
modelCache = {}

def loadModel(modelPath=MODEL_PATH):
    if modelPath not in modelCache:
        model = Model(layers=LAYERS, kernels=KERNELS)
        model.load_state_dict(torch.load(modelPath, map_location="cpu"))
        model.eval()
        modelCache[modelPath] = model
    return modelCache[modelPath]

model = loadModel()

def evaluateBoard(board):
    model.eval()
    with torch.no_grad():
        output = model(torch.tensor(board).unsqueeze(0))
    return output.item()

def mutateModel(modelPath, amount: float = 0.0001):
    model = loadModel(modelPath)
    for param in model.parameters():
        noise = torch.randn_like(param) * amount
        param.data.add_(noise)
    torch.save(model.state_dict(), modelPath)
    return model

def copyModel(srcPath, dstPath):
    shutil.copy(srcPath, dstPath)
    modelCache.pop(dstPath, None)
    return True

def main():
    HOST = '127.0.0.1'
    PORT = 65432

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((HOST, PORT))
        s.listen()
        while True:
            conn, addr = s.accept()
            with conn:
                modelName = conn.recv(256).decode('utf-8').strip('\x00')
                if modelName:
                    global model
                    model = loadModel(modelName)
                
                firstByte = conn.recv(1)
                if not firstByte:
                    continue
                
                if firstByte == b'\x01':
                    amountData = conn.recv(4)
                    amount = np.frombuffer(amountData, dtype=np.float32)[0]
                    mutateModel(modelName, amount)
                    conn.sendall(np.array([1.0], dtype=np.float32).tobytes())
                elif firstByte == b'\x02':
                    dstName = conn.recv(256).decode('utf-8').strip('\x00')
                    copyModel(modelName, dstName)
                    conn.sendall(np.array([1.0], dtype=np.float32).tobytes())
                else:
                    data = firstByte + conn.recv(24 * 8 * 8 * 4 - 1)
                    board = np.frombuffer(data, dtype=np.float32).reshape((24, 8, 8))
                    score = evaluateBoard(board)
                    conn.sendall(np.array([score], dtype=np.float32).tobytes())

if __name__ == '__main__':
    main()