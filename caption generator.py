import numpy as np
import pickle

from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array

model = load_model("caption_model.h5")
tokenizer = pickle.load(open("tokenizer.pkl", "rb"))

max_length = 34

cnn = ResNet50(weights='imagenet')
cnn = Model(inputs=cnn.inputs, outputs=cnn.layers[-2].output)

def extract_feature(image_path):
    image = load_img(image_path, target_size=(224,224))
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = preprocess_input(image)

    return cnn.predict(image, verbose=0)

def word_for_id(integer, tokenizer):
    for word, index in tokenizer.word_index.items():
        if index == integer:
            return word
    return None

def generate_caption(image_path):

    photo = extract_feature(image_path)

    in_text = "startseq"

    for i in range(max_length):

        seq = tokenizer.texts_to_sequences([in_text])[0]
        seq = pad_sequences([seq], maxlen=max_length)

        yhat = model.predict([photo, seq], verbose=0)
        yhat = np.argmax(yhat)

        word = word_for_id(yhat, tokenizer)

        if word is None:
            break

        in_text += " " + word

        if word == "endseq":
            break

    return in_text.replace("startseq","").replace("endseq","")