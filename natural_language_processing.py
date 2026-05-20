from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Step 1 — Build vocabulary from training data
vocab_size = 400  # keep the 400 most common words

tokenizer = Tokenizer(num_words=vocab_size)
tokenizer.fit_on_texts(train_texts)  # learns vocabulary

# Step 2 — Encode texts to binary vectors
X_train = tokenizer.texts_to_matrix(train_texts, mode='binary')
X_test  = tokenizer.texts_to_matrix(test_texts,  mode='binary')

# Step 3 — Build the model (standard DNN — BoW output is just 1s and 0s)
model = Sequential([
    Dense(64, activation='relu', input_shape=(vocab_size,)),
    Dense(32, activation='relu'),
    Dense(num_labels, activation='sigmoid')   # ← sigmoid for multi-label
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',               # ← binary CE for multi-label
    metrics=['accuracy']
)

model.fit(X_train, y_train, epochs=10, batch_size=32)

# In code:
vocabulary = ['apples', 'bananas', 'oranges', 'grapes']
sentence   = 'I love apples and bananas'

words = sentence.lower().split()
bow = [1 if word in words else 0 for word in vocabulary]
print(bow)  # [1, 1, 0, 0]