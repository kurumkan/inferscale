from pathlib import Path
from PIL import Image, UnidentifiedImageError
from torchvision.transforms import transforms
import random
from collections import defaultdict
from torch.utils.data import Dataset

random.seed(42)
data_dir = Path("./foundations/cnn/data")

broken_files = []
categories = defaultdict(list)

for file_path in sorted(data_dir.rglob("*")):
    # Пропускаем директории, работаем только с файлами
    if not file_path.is_file():
        continue
    try:
        with Image.open(file_path) as img:
            img.load()
        pet_type = file_path.parent.name    
        categories[pet_type].append((file_path, 0 if pet_type == 'cats' else 1))            
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        broken_files.append((file_path, str(e)))


def split_dataset(data):
    n = len(data)
    train_end = (int)(0.8 * n)
    validation_end = (int)(0.9 * n)
    train_data = data[0:train_end]
    validation_data = data[train_end:validation_end]
    test_data = data[validation_end:]
    return train_data, validation_data, test_data

class CatsDogsDataset(Dataset):
    def __init__(self, data, transform):
        self.data = data
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        file_path, label = self.data[index]
        img = Image.open(file_path).convert("RGB")
        return self.transform(img), label

random.shuffle(categories['cats'])
random.shuffle(categories['dogs'])

cats_train, cats_validation, cats_test = split_dataset(categories['cats'])
dogs_train, dogs_validation, dogs_test = split_dataset(categories['dogs'])

train_data = cats_train + dogs_train
val_data = cats_validation + dogs_validation
test_data = cats_test + dogs_test

random.shuffle(train_data)
random.shuffle(val_data)
random.shuffle(test_data)

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

# доп трансформации к тренинг сету чтобы избежать переобучения
train_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor()
])

train_dataset = CatsDogsDataset(train_data, train_transform)
val_dataset = CatsDogsDataset(val_data, transform)
test_dataset = CatsDogsDataset(test_data, transform)

if __name__ == "__main__":
    print(f"Найдено поврежденных или неподходящих файлов: {len(broken_files)}")
    for path, error in broken_files:
        print(f" - {path}: {error}")
            
    image, label = train_dataset[0]
    print(image.shape)
    print(label)
    print(len(train_dataset))        