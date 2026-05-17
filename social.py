import os
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# ------------------------------------
# CONFIG
# ------------------------------------
IMAGES_PATH = r"C:/Users/GANESH/Downloads/archive (6)/Images"
CAPTIONS_FILE = r"C:/Users/GANESH/Downloads/archive (6)/captions.txt"
EMBED_SIZE = 256
HIDDEN_SIZE = 256
NUM_EPOCHS = 5
BATCH_SIZE = 32
LEARNING_RATE = 0.001
MAX_LEN = 40

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------
# LOAD CAPTIONS SAFELY
# ------------------------------------
import pandas as pd

def load_captions(path):
    """
    Loads captions from a file and returns a cleaned dataframe with columns: file, caption.
    Handles separators ',', '|', '\t', ';' automatically.
    Removes empty or missing captions and strips extra spaces.
    """
    separators = [',', '|', '\t', ';']
    df = None

    for sep in separators:
        try:
            df_try = pd.read_csv(path, sep=sep, names=['file', 'caption'], engine='python')
            if df_try.shape[1] >= 2:
                df = df_try
                break
        except Exception:
            continue

    if df is None:
        raise ValueError(f"Could not read captions file: {path}")

    # Drop missing captions
    df = df.dropna(subset=['caption', 'file'])
    # Ensure strings and strip spaces
    df['file'] = df['file'].astype(str).str.strip()
    df['caption'] = df['caption'].astype(str).str.strip()
    
    return df


captions_df = load_captions(CAPTIONS_FILE)
unique_images = captions_df['file'].unique()

# ------------------------------------
# BUILD VOCAB
# ------------------------------------
class Vocabulary:
    def __init__(self):
        self.word2idx = {"<PAD>":0, "<SOS>":1, "<EOS>":2, "<UNK>":3}
        self.idx2word = {0:"<PAD>", 1:"<SOS>", 2:"<EOS>", 3:"<UNK>"}
        self.index = 4
    
    def add_sentence(self, sentence):
        if not isinstance(sentence, str):
            sentence = str(sentence)
            sentence = sentence.strip()
            if len(sentence) == 0:
                return
            for word in sentence.lower().split():
                if word not in self.word2idx:
                    self.word2idx[word] = self.index
                    self.idx2word[self.index] = word
                    self.index += 1

    def numericalize(self, text):
        return [
            self.word2idx.get(word, self.word2idx["<UNK>"]) 
            for word in text.lower().split()
        ]

vocab = Vocabulary()
for cap in captions_df["caption"]:
    vocab.add_sentence(cap)

# ------------------------------------
# DATASET
# ------------------------------------
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
])

from PIL import Image
import os

class FlickrDataset(Dataset):
    def __init__(self, dataframe, images_path):
        self.df = dataframe
        self.images_path = images_path

        # Keep only rows where image file exists
        self.df['file'] = self.df['file'].astype(str).str.strip()
        self.df['caption'] = self.df['caption'].astype(str).str.strip()
        self.df = self.df[self.df['file'].apply(lambda x: os.path.isfile(os.path.join(images_path, x)))]
        self.df = self.df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.images_path, row["file"])
        img = Image.open(img_path).convert("RGB")
        img = transform(img)

        caption = [vocab.word2idx["<SOS>"]]
        caption += vocab.numericalize(row["caption"])
        caption.append(vocab.word2idx["<EOS>"])

        return img, torch.tensor(caption)


dataset = FlickrDataset(captions_df, IMAGES_PATH)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=lambda x: zip(*x))

# ------------------------------------
# ENCODER CNN
# ------------------------------------
from torchvision import models
import torch.nn as nn

class EncoderCNN(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        # Load pretrained InceptionV3 (with aux_logits=True)
        self.model = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1)
        # Replace the final fully connected layer
        self.model.fc = nn.Linear(self.model.fc.in_features, embed_size)

    def forward(self, images):
        # Note: InceptionV3 returns tuple if aux_logits=True during training
        out = self.model(images)
        if isinstance(out, tuple):
            out = out[0]  # main output only
        return out

# ------------------------------------
# DECODER LSTM
# ------------------------------------
class DecoderLSTM(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, batch_first=True)
        self.linear = nn.Linear(hidden_size, vocab_size)

    def forward(self, features, captions):
        embeddings = self.embed(captions)
        inputs = torch.cat((features.unsqueeze(1), embeddings), dim=1)
        h, _ = self.lstm(inputs)
        out = self.linear(h)
        return out

# ------------------------------------
# INIT MODELS
# ------------------------------------
encoder = EncoderCNN(EMBED_SIZE).to(device)
decoder = DecoderLSTM(EMBED_SIZE, HIDDEN_SIZE, len(vocab.word2idx)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(list(decoder.parameters()) + 
                       list(encoder.model.fc.parameters()), lr=LEARNING_RATE)

# ------------------------------------
# TRAIN
# ------------------------------------
print("Training started...")

for epoch in range(NUM_EPOCHS):
    for imgs, caps in tqdm(loader):
        imgs = torch.stack(list(imgs)).to(device)
        caps = list(caps)

        caps_padded = torch.nn.utils.rnn.pad_sequence(caps, batch_first=True).to(device)

        features = encoder(imgs)
        outputs = decoder(features, caps_padded[:, :-1])

        loss = criterion(outputs.reshape(-1, len(vocab.word2idx)),
                         caps_padded.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Loss = {loss.item():.4f}")

# ------------------------------------
# SAVE MODELS
# ------------------------------------
torch.save(encoder.state_dict(), "encoder.pth")
torch.save(decoder.state_dict(), "decoder.pth")

print("Models saved as encoder.pth & decoder.pth")
