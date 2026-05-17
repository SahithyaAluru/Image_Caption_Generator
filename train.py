# train.py
import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import pickle
from tqdm import tqdm

# -------------------- CONFIG --------------------
IMAGES_PATH = r"C:/Users/GANESH/Downloads/archive (6)/Images"
CAPTIONS_FILE = r"C:/Users/GANESH/Downloads/archive (6)/captions.txt"
ENCODER_PATH = "encoder.pth"
DECODER_PATH = "decoder.pth"
VOCAB_PATH = "vocab.pkl"

EMBED_SIZE = 256
HIDDEN_SIZE = 512
BATCH_SIZE = 32
NUM_EPOCHS = 8
LR = 1e-4
MAX_LEN = 40
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ------------------------------------------------

# ---------- safe caption loader (auto separator) ----------
def load_captions(path):
    seps = [',', '|', '\t', ';']
    for sep in seps:
        try:
            df_try = pd.read_csv(path, sep=sep, names=['file','caption'], engine='python')
            if df_try.shape[1] >= 2:
                df = df_try.dropna(subset=['file','caption'])
                df['file'] = df['file'].astype(str).str.strip()
                df['caption'] = df['caption'].astype(str).str.strip()
                return df
        except Exception:
            continue
    raise ValueError("Cannot parse captions file")

captions_df = load_captions(CAPTIONS_FILE)

# ---------------- Vocab ----------------
class Vocabulary:
    def __init__(self, min_freq=1):
        self.word2idx = {"<PAD>":0, "<SOS>":1, "<EOS>":2, "<UNK>":3}
        self.idx2word = {0:"<PAD>", 1:"<SOS>", 2:"<EOS>", 3:"<UNK>"}
        self.freq = {}
        self.index = 4
        self.min_freq = min_freq

    def add_sentence(self, sentence):
        for w in str(sentence).lower().split():
            self.freq[w] = self.freq.get(w, 0) + 1

    def build(self):
        for w, f in sorted(self.freq.items()):
            if f >= self.min_freq and w not in self.word2idx:
                self.word2idx[w] = self.index
                self.idx2word[self.index] = w
                self.index += 1

    def numericalize(self, text):
        return [ self.word2idx.get(w, self.word2idx["<UNK>"]) for w in str(text).lower().split() ]

vocab = Vocabulary()
for c in captions_df['caption']:
    vocab.add_sentence(c)
vocab.build()
vocab_size = len(vocab.word2idx)
print("Vocab size:", vocab_size)

# save vocab
with open(VOCAB_PATH, "wb") as f:
    pickle.dump(vocab, f)

# ---------------- Dataset ----------------
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

class FlickrDataset(Dataset):
    def __init__(self, df, images_path, vocab, transform=None):
        self.df = df.reset_index(drop=True)
        self.images_path = images_path
        self.vocab = vocab
        self.transform = transform
        # filter non-existing files
        self.df = self.df[self.df['file'].apply(lambda x: os.path.isfile(os.path.join(images_path, x)))]
        self.df = self.df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.images_path, row['file'])
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        caption_ids = [vocab.word2idx["<SOS>"]] + vocab.numericalize(row['caption']) + [vocab.word2idx["<EOS>"]]
        return img, torch.tensor(caption_ids, dtype=torch.long)

def collate_fn(batch):
    imgs, caps = zip(*batch)
    imgs = torch.stack(imgs, 0)
    lengths = [len(c) for c in caps]
    caps_padded = nn.utils.rnn.pad_sequence(caps, batch_first=True, padding_value=vocab.word2idx["<PAD>"])
    return imgs, caps_padded, lengths

dataset = FlickrDataset(captions_df, IMAGES_PATH, vocab, transform=transform)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

# ---------------- Models ----------------
class EncoderResNet(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        in_feats = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_feats, embed_size)
    def forward(self, images):
        return self.backbone(images)

class DecoderLSTM(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, batch_first=True)
        self.linear = nn.Linear(hidden_size, vocab_size)

    def forward(self, features, captions):
        # captions: [batch, seq_len]
        embeddings = self.embed(captions)  # [b, L, emb]
        inputs = torch.cat((features.unsqueeze(1), embeddings), dim=1)  # prepend image feature
        h, _ = self.lstm(inputs)
        out = self.linear(h)
        return out

    def sample(self, features, max_len=MAX_LEN):
        result = []
        states = None
        inputs = features.unsqueeze(1)  # [1,1,emb]
        for _ in range(max_len):
            h, states = self.lstm(inputs, states)
            out = self.linear(h.squeeze(1))  # [1, vocab]
            pred = out.argmax(1).item()
            if pred == vocab.word2idx["<EOS>"]:
                break
            result.append(vocab.idx2word.get(pred, "<UNK>"))
            inputs = self.embed(torch.tensor([pred], device=features.device)).unsqueeze(1)
        return " ".join(result)

# init models
encoder = EncoderResNet(EMBED_SIZE).to(DEVICE)
decoder = DecoderLSTM(EMBED_SIZE, HIDDEN_SIZE, vocab_size).to(DEVICE)

# optimizer & loss (ignore padding index)
criterion = nn.CrossEntropyLoss(ignore_index=vocab.word2idx["<PAD>"])
params = list(decoder.parameters()) + list(encoder.backbone.fc.parameters())
optimizer = optim.Adam(params, lr=LR)

# ---------------- Training loop ----------------
print("Starting training on device:", DEVICE)
for epoch in range(NUM_EPOCHS):
    encoder.train(); decoder.train()
    pbar = tqdm(loader)
    total_loss = 0.0
    for imgs, caps_padded, lengths in pbar:
        imgs = imgs.to(DEVICE)
        caps_padded = caps_padded.to(DEVICE)
        # features
        features = encoder(imgs)  # [b, embed]
        outputs = decoder(features, caps_padded[:, :-1])  # predict next token for each input token
        targets = caps_padded  # shape [b, L]
        loss = criterion(outputs.reshape(-1, vocab_size), targets.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pbar.set_description(f"Epoch {epoch+1}/{NUM_EPOCHS} Loss:{total_loss/len(loader):.4f}")

    # save intermediate checkpoints
    torch.save(encoder.state_dict(), ENCODER_PATH)
    torch.save(decoder.state_dict(), DECODER_PATH)
    print(f"Epoch {epoch+1} completed. Avg Loss: {total_loss/len(loader):.4f}")
print("Training finished. Models & vocab saved.")
