# text_generator.py
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re


# Load dataset
with open('dataset/shakespeare.txt', 'r', encoding='utf-8') as file:
text = file.read()


# Preprocessing
text = text.lower()
text = re.sub(r'[^a-zA-Z0-9\s]', '', text)


# Tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])
total_words = len(tokenizer.word_index) + 1


# Create input sequences
input_sequences = []
seq_length = 20 # you can experiment
words = text.split()
for i in range(seq_length, len(words)):
seq = words[i-seq_length:i+1]
input_sequences.append(seq)


# Convert to sequences of integers
input_sequences = tokenizer.texts_to_sequences(input_sequences)
input_sequences = np.array(input_sequences)


X, y = input_sequences[:,:-1], input_sequences[:,-1]
y = tf.keras.utils.to_categorical(y, num_classes=total_words)


# Model Building
model = Sequential()
model.add(Embedding(total_words, 100, input_length=seq_length))
model.add(LSTM(256, return_sequences=True))
model.add(LSTM(256))
model.add(Dense(total_words, activation='softmax'))


model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])


# Train model
callbacks = [
tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3),
tf.keras.callbacks.ModelCheckpoint('best_model.h5', save_best_only=True)
]


history = model.fit(X, y, epochs=20, batch_size=128, validation_split=0.1, callbacks=callbacks)


f.write(generated)