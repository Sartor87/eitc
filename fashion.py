import tensorflow as tf
import numpy as np 

# Load Fashion-MNIST dataset 
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.fashion_mnist.load_data() 

# Flatten 28x28 to 784 pixels and normalize 
X_train = X_train.reshape(-1, 784).astype(np.float32) / 255.0 
X_test = X_test.reshape(-1, 784).astype(np.float32) / 255.0 

# Cast labels to int 
y_train = y_train.astype(np.int32) 
y_test = y_test.astype(np.int32)

# Flatten 28x28 images to 784 pixels
feature_columns = [tf.feature_column.numeric_column('pixels', shape=784)]

# Linear classifier with 10 classes
linear_classifier = tf.estimator.LinearClassifier(
    feature_columns=feature_columns,
    n_classes=10
)

# Switch to DNN - add hidden layers with 256, 128, and 64 units respectively. Hidden layers allow the model to 
# learn more complex patterns in the data, which can lead to 
# improved performance on tasks that require non-linear decision boundaries.
# dnn_classifier = tf.estimator.DNNClassifier(
#     feature_columns=feature_columns,
#     hidden_units=[256, 128, 64],
#     n_classes=10
# )

# Input function
train_input_fn = tf.compat.v1.estimator.inputs.numpy_input_fn(
    x={'pixels': X_train},
    y=y_train,
    batch_size=100,
    num_epochs=None,
    shuffle=True
)

# Making predictions with DNN
# predict_input_fn = tf.compat.v1.estimator.inputs.numpy_input_fn(
#     x={'pixels': X_predict},
#     num_epochs=1,
#     shuffle=False  # preserve order
# )

# predictions = dnn_classifier.predict(input_fn=predict_input_fn)

# for pred in predictions:
#     print(pred['classes'])

# Train
linear_classifier.train(input_fn=train_input_fn, steps=1000)

# Evaluate
eval_input_fn = tf.compat.v1.estimator.inputs.numpy_input_fn(
    x={'pixels': X_test},
    y=y_test,
    num_epochs=1,
    shuffle=False
)
results = linear_classifier.evaluate(input_fn=eval_input_fn)