FROM docker.io/tensorflow/tensorflow:2.18.0-gpu-jupyter
RUN pip install scikit-learn
RUN pip install tensorflow-datasets
RUN pip install pandas