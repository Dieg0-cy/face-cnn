from importlib.metadata import files
import os 
import pandas as pd
import zipfile 
from sympy import root
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print(os.getcwd())

def extract_dataset(zip_file: str, extract_path: str):
    if not os.path.exists(extract_path):
        print("Extracting dataset...")
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
    else:
        print("Dataset already extracted.")

def build_dataframe(data_root: str):
    """
    Walks dataset directory and builds a dataframe of image paths and labels.
    """
    data = []

    for root, _, files in os.walk(data_root):
        if "Faces" in root:
            for file in files:
                if file.lower().endswith(".jpg"):
                    name = os.path.splitext(file)[0].split("_")
                    label = "_".join(name[:-1]) if len(name) > 1 else name[0]
                    full_path = os.path.join(root, file)
                    data.append({"path": full_path, "label": label})
    
    df = pd.DataFrame(data)
    print(f"Found {len(df)} images.")
    return df

def get_loaders(df:pd.DataFrame, img_size=(224, 224), batch_size=32, val_split=0.2, seed=123):
    train_datagen = ImageDataGenerator(rescale=1./255, 
                             validation_split=0.2, 
                             rotation_range = 20, 
                             width_shift_range=0.2,
                             height_shift_range=0.2,
                             zoom_range=0.2,
                             horizontal_flip=True,
                             shear_range=0.1, 
                             fill_mode='nearest',
                             brightness_range=[0.9, 1.1])
    
    val_gen = ImageDataGenerator(rescale=1./255, validation_split=val_split)

    train_data = train_datagen.flow_from_dataframe(
        dataframe = df, 
        x_col = 'path', 
        y_col = 'label', 
        target_size = img_size, 
        batch_size = batch_size,
        seed = seed,
    )

    val_data= val_gen.flow_from_dataframe(
        dataframe = df, 
        x_col = 'path', 
        y_col = 'label', 
        target_size = img_size, 
        batch_size = batch_size,
        shuffle=False, 
        seed = seed, 
        subset = "validation"    
    )

    return train_data, val_data
