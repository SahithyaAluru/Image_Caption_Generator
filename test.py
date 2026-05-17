import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import pickle
import argparse
import torch.nn.functional as F
import random
import pandas as pd
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# ---------------- CONFIG ----------------
ENCODER_PATH = "encoder.pth"
DECODER_PATH = "decoder.pth"
VOCAB_PATH = "vocab.pkl"
CAPTIONS_PATH = r"C:/Users/GANESH/Downloads/archive (6)/captions.txt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMBED_SIZE = 256
HIDDEN_SIZE = 512
MAX_LEN = 40

smooth = SmoothingFunction().method1

# -------------------------------------------------------

# ---------------- Vocabulary must be defined BEFORE loading pickle ----------------
class Vocabulary:
    def __init__(self, min_freq=1):
        self.word2idx = {}
        self.idx2word = {}
        self.freq = {}
        self.index = 0
        self.min_freq = min_freq

    def __setstate__(self, state):
        self.__dict__.update(state)

    def add_sentence(self, text):
        pass

    def numericalize(self, text):
        pass

# Load vocabulary
with open(VOCAB_PATH, "rb") as f:
    vocab = pickle.load(f)

# ---------------- Argument Parser ----------------
parser = argparse.ArgumentParser()
parser.add_argument("--image", type=str, required=False,
                    default=r"C:/Users/GANESH/Downloads/archive (6)/Images/17273391_55cfc7d3d4.jpg")
parser.add_argument("--beam", type=int, default=5)
args = parser.parse_args()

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

    # GREEDY (fallback)
    def sample_greedy(self, features, max_len=MAX_LEN):
        result = []
        states = None
        inputs = features.unsqueeze(1)

        for _ in range(max_len):
            h, states = self.lstm(inputs, states)
            out = self.linear(h.squeeze(1))
            pred = out.argmax(1).item()

            if pred == vocab.word2idx.get("<EOS>", -1):
                break

            result.append(vocab.idx2word.get(pred, "<UNK>"))

            inputs = self.embed(torch.tensor([pred], device=DEVICE)).unsqueeze(1)

        return " ".join(result)

# ---------------- Beam Search ----------------
def beam_search(decoder, features, vocab, beam_width=5, max_len=40):
    sequences = [([vocab.word2idx["<SOS>"]], 0.0, None)]
    k = beam_width

    for _ in range(max_len):
        all_candidates = []

        for seq, score, states in sequences:
            last = seq[-1]

            if last == vocab.word2idx["<EOS>"]:
                all_candidates.append((seq, score, states))
                continue

            inp = torch.tensor([last], device=features.device)
            emb = decoder.embed(inp).unsqueeze(1)
            h, new_states = decoder.lstm(emb, states)
            out = decoder.linear(h.squeeze(1))

            log_probs = F.log_softmax(out, dim=1)
            topk = torch.topk(log_probs, k)

            for prob, idx in zip(topk.values[0], topk.indices[0]):
                candidate = seq + [idx.item()]
                candidate_score = score + prob.item()
                all_candidates.append((candidate, candidate_score, new_states))

        sequences = sorted(all_candidates, key=lambda x: x[1], reverse=True)[:k]

    best_seq = sequences[0][0]

    # Convert IDs → Words
    words = []
    for idx in best_seq:
        word = vocab.idx2word.get(idx, "<UNK>")
        if word not in ["<SOS>", "<EOS>", "<PAD>"]:
            words.append(word)

    return " ".join(words)

# ---------------- Social Media Caption Enhancer ----------------
def make_social_caption(text):
    text = text.replace("<SOS>", "").strip()

    # If "man" appears, decorate with adjectives
    if "man" in text:
        adjectives = ["handsome", "amazing", "awesome", "majestic", "beautiful"]
        adj = random.choice(adjectives)
        text = text.replace("man", f"{adj} man")

    # Emojis
    emoji_pool = ["🔥", "✨", "💫", "📸", "😍", "🤩", "🌄", "💯", "🙌", "🌟"]
    emojis = " ".join(random.sample(emoji_pool, 2))

    # Capitalize first letter
    text = text.capitalize()

    return f"{text}! {emojis}"

# ---------------- BLEU SCORE FUNCTIONS ----------------
def load_references(image_name):
    df = pd.read_csv(CAPTIONS_PATH, names=["image", "caption"], sep=",", engine="python")
    df["image"] = df["image"].str.strip()
    refs = df[df["image"] == image_name]["caption"].tolist()
    return refs

def compute_bleu(reference_texts, predicted_text):
    references = [ref.lower().split() for ref in reference_texts]
    candidate = predicted_text.lower().split()

    bleu1 = sentence_bleu(references, candidate, weights=(1, 0, 0, 0), smoothing_function=smooth)
    bleu2 = sentence_bleu(references, candidate, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth)
    bleu3 = sentence_bleu(references, candidate, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smooth)

    return bleu1, bleu2, bleu3

# ---------------- Load trained models ----------------
encoder = EncoderResNet(EMBED_SIZE).to(DEVICE)
decoder = DecoderLSTM(EMBED_SIZE, HIDDEN_SIZE, len(vocab.word2idx)).to(DEVICE)

encoder.load_state_dict(torch.load(ENCODER_PATH, map_location=DEVICE))
decoder.load_state_dict(torch.load(DECODER_PATH, map_location=DEVICE))

encoder.eval()
decoder.eval()

# ---------------- Image preprocessing ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# ---------------- Prediction Function ----------------
def predict_caption(image_path, beam_width=5):
    img = Image.open(image_path).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        features = encoder(img_t)

        # Use Beam Search
        caption = beam_search(decoder, features, vocab, beam_width=beam_width)

        # Make it social-media friendly
        pretty_caption = make_social_caption(caption)

        return pretty_caption, caption


# ---------------- MAIN ----------------
if __name__ == "__main__":
    pretty_caption, raw_caption = predict_caption(args.image, beam_width=args.beam)

    print("\nPredicted Social Caption:\n", pretty_caption)
    print("\nRaw Model Caption:\n", raw_caption)

    image_name = args.image.split("/")[-1]
    refs = load_references(image_name)

    if len(refs) == 0:
        print("\n⚠ No reference captions found for BLEU scoring!")
    else:
        bleu1, bleu2, bleu3 = compute_bleu(refs, raw_caption)
        print("\n------ BLEU SCORES ------")
        print("BLEU-1:", bleu1)
        print("BLEU-2:", bleu2)
        print("BLEU-3:", bleu3)
