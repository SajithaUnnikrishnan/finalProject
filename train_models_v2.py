import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"TensorFlow detected {len(gpus)} GPU(s):")
    for gpu in gpus:
        print(f"  {gpu}")
else:
    print("TensorFlow did not detect any GPU devices.")