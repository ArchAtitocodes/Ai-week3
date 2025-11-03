import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

st.title('MNIST Digit Classifier - Streamlit Demo')

st.markdown('Upload an image of a digit (28x28 or larger). This demo expects a Keras model saved as mnist_model.h5 in the same folder.')

uploaded = st.file_uploader('Upload PNG/JPG', type=['png','jpg','jpeg'])
if uploaded is None:
    st.info('No image uploaded. You can use the sample button to test with a random digit from keras datasets.')
    if st.button('Use sample'):
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        img = x_test[0]
        st.image(img, width=150)
        if st.button('Predict sample'):
            model = tf.keras.models.Sequential([
                tf.keras.layers.Reshape((28,28,1), input_shape=(28,28)),
                tf.keras.layers.Conv2D(32,3,activation='relu'),
                tf.keras.layers.MaxPooling2D(),
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(128, activation='relu'),
                tf.keras.layers.Dense(10, activation='softmax')
            ])
            # Random weights - for demo only
            pred = model.predict(img.reshape(1,28,28))
            st.write('Predicted digit (demo, untrained):', int(pred.argmax()))
else:
    img = Image.open(uploaded).convert('L').resize((28,28))
    st.image(img, width=150)
    arr = np.array(img).astype('float32') / 255.0
    arr = arr.reshape(1,28,28,1)
    try:
        model = tf.keras.models.load_model('mnist_model.h5')
        pred = model.predict(arr)
        st.write('Predicted digit:', int(pred.argmax()))
    except Exception as e:
        st.error('Failed to load mnist_model.h5. Place a trained Keras model (mnist_model.h5) in the app folder.')
