import json
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def load_coco_annotations(annotation_file):
    with open(annotation_file, 'r') as f:
        data = json.load(f)
    captions = {}
    for ann in data['annotations']:
        img_id = ann['image_id']
        caption = ann['caption'].lower()
        if img_id not in captions:
            captions[img_id] = []
        captions[img_id].append("startseq " + caption + " endseq")
    return captions

def build_tokenizer(captions):
    all_caps = [c for caps in captions.values() for c in caps]
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(all_caps)
    vocab_size = len(tokenizer.word_index) + 1
    return tokenizer, vocab_size

def max_caption_length(captions):
    return max(len(c.split()) for caps in captions.values() for c in caps)
