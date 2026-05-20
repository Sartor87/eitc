import tensorflow as tf
import tensorflow_datasets as tfds
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

# Ensure TensorFlow 2.x is used
assert tf.__version__.startswith('2.')

# Load the Iris dataset with defined splits for training and testing
(ds_train, ds_test), ds_info = tfds.load(
    'iris',
    split=['train[:80%]', 'train[80%:]'],
    as_supervised=True,  # Load the dataset as (feature, label) pairs
    with_info=True       # Retrieve the metadata of the dataset
)

# Function to preprocess the dataset by one-hot encoding the labels
def preprocess(features, label):
    label = tf.one_hot(label, depth=3)  # 3 classes in the Iris dataset
    return features, label

# Prepare the train and test datasets
train_data = ds_train.map(preprocess).batch(32).prefetch(tf.data.AUTOTUNE)
test_data = ds_test.map(preprocess).batch(32).prefetch(tf.data.AUTOTUNE)

# Define a simple neural network for classification
model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu', input_shape=(4,)),  # Input shape is 4 for the four Iris features
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')  # Softmax for multi-class classification
])

# Compile the model with optimizer, loss function, and metrics
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model on the training data and validate on the test data
history = model.fit(train_data, epochs=50, validation_data=test_data)

# Evaluate the model's performance on the test dataset
loss, accuracy = model.evaluate(test_data)
print(f"Test loss: {loss}")
print(f"Test accuracy: {accuracy}")

# Use the model to make predictions on a new sample
sample_data = tf.constant([[5.1, 3.3, 1.7, 0.5]])  # Example measurements of an iris flower

# Make the predictions
predictions = model.predict(sample_data)
predicted_class = tf.argmax(predictions, axis=1).numpy()

print(f"Predicted class: {predicted_class}")


# Load dataset
iris = datasets.load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target.reshape(-1, 1), random_state=42
)

# One-hot encode target values
enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
y_train_onehot = enc.fit_transform(y_train)
y_test_onehot = enc.transform(y_test)

model.fit(
    X_train, y_train_onehot,
    epochs=10,
    validation_data=(X_test, y_test_onehot)
)
# Save as a TensorFlow SavedModel by saving to a directory (no file extension)
# It will save the model architecture, weights, and training configuration in a format that can be reloaded later for inference or further training.
model.save("my_model")

linear_classifier = tf.estimator.LinearClassifier(feature_columns=[tf.feature_column.numeric_column('features', shape=(4,))], n_classes=3)
# The hidden units argument in deep neural networks plays a important role in allowing for customization of the network’s size and shape. 
# Deep neural networks are composed of multiple layers, each consisting of a set of hidden units. 
# These hidden units are responsible for capturing and representing the complex relationships between the input and output data.
dnn_classifier = tf.estimators.DNNClassifier(feature_columns=[tf.feature_column.numeric_column('features', shape=(4,))], hidden_units=[128, 64], n_classes=3)

print("Linear Classifier:")
print(linear_classifier.evaluate(input_fn=lambda: tf.data.Dataset.from_tensor_slices((X_test, y_test_onehot)).batch(32)))
print("DNN Classifier:")
print(dnn_classifier.evaluate(input_fn=lambda: tf.data.Dataset.from_tensor_slices((X_test, y_test_onehot)).batch(32)))