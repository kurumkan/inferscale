from torch.utils.data import DataLoader
from dataset import train_dataset, val_dataset, test_dataset
import torch

train_loader = DataLoader(
    train_dataset, batch_size=64, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=64, shuffle=False
)

test_loader = DataLoader(
    test_dataset, batch_size=64, shuffle=False
)

model = torch.nn.Sequential(
    # 3 входных кагала, 16 фильтров и столько же выходных карт признаков
    # каждый фильтр обработает каналы отдельно получится 16 * 3 карт которые смержатся в 16 карт признаков в выходе
    torch.nn.Conv2d(3, 16, kernel_size=3, padding=1),
    torch.nn.ReLU(),
    # макспул сократил размер каждой карты(вдвое) но не количество карт
    torch.nn.MaxPool2d(kernel_size=2, stride=2),
    torch.nn.Conv2d(16, 32, kernel_size=3, padding=1),
    torch.nn.ReLU(),
    torch.nn.MaxPool2d(kernel_size=2, stride=2),
    torch.nn.Conv2d(32, 64, kernel_size=3, padding=1),
    torch.nn.ReLU(),
    torch.nn.MaxPool2d(kernel_size=2, stride=2),
    torch.nn.Flatten(),
    torch.nn.Linear(16384, 128),
    torch.nn.ReLU(),

    # не помогло
    # torch.nn.Dropout(p=0.5), # случайное обнуление выходных значений нейронов во время обучения - чтобы избежать оверфиттинга
        
    # не помогло - возможно потеряли слишком много признаков   
    # torch.nn.AdaptiveAvgPool2d((1, 1)), # вычисляем ср значение по ВСЕЙ(адаптив пулинг) карте, (1,1) - размерность выходной карты
    # torch.nn.Flatten(),
    # torch.nn.Linear(64, 128),
    # torch.nn.ReLU(),
    
    torch.nn.Linear(128, 1)
)
