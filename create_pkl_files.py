import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import pickle
import os
import numpy as np
import random

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# 1. Load the CLIP model and processor
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", use_fast=True)

# Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# 2. Define paths to your segregated data
# These paths are relative to the current script location (CTMWA-EXPERIMENTAL/)
image_dir = 'images'  # Path to your images folder
text_dir = 'texts'    # Path to your texts folder
label_file = 'labelResultAll.txt'  # Path to your label file (in the main CTMWA-EXPERIMENTAL directory)

# 3. Load labels from labelResultAll.txt
labels_dict = {}
with open(label_file, 'r') as f:
    first_line = True  # Flag to skip the header
    for line in f:
        if first_line:
            first_line = False
            continue  # Skip the header row

        parts = line.strip().split('\t')
        if len(parts) >= 4: # ID + 3 label columns
            img_id = parts[0]
            text_col, image_col, multimodal_col = parts[1], parts[2], parts[3]

            # Split the comma-separated values within each column
            # Extract the first part of each column
            text_label_str = text_col.split(',')[0]
            image_label_str = image_col.split(',')[0]
            multimodal_label_str = multimodal_col.split(',')[0]

            # Convert string labels to integers (assuming: negative=0, neutral=1, positive=2)
            label_map = {'negative': 0, 'neutral': 1, 'positive': 2}
            try:
                text_label = label_map[text_label_str]
                image_label = label_map[image_label_str]
                multimodal_label = label_map[multimodal_label_str] 
            except KeyError as e:
                print(f"Warning: Unknown label '{e.args[0]}' for instance {img_id}. Skipping.")
                continue

            labels_dict[img_id] = {
                't_label': text_label,
                'v_label': image_label,
                'm_label': multimodal_label  
            }

# 4. Get list of all image IDs present in both text_dir and labels_dict
# Assuming image files are named <ID>.jpg and text files are named <ID>.txt
all_ids = set()
for filename in os.listdir(image_dir):
    if filename.endswith('.jpg'):
        img_id = filename[:-4] # Remove .jpg extension
        all_ids.add(img_id)

# Filter IDs that also have a corresponding text file and label
valid_ids = []
for img_id in all_ids:
    text_file_path = os.path.join(text_dir, f"{img_id}.txt")
    if os.path.exists(text_file_path) and img_id in labels_dict:
        valid_ids.append(img_id)

print(f"Found {len(valid_ids)} valid instances.")

# 5. Split data into train/val/test (8:1:1)
ids_list = valid_ids
random.shuffle(ids_list)

n = len(ids_list)
train_end = int(0.8 * n)
val_end = int(0.9 * n)

train_ids = ids_list[:train_end]
val_ids = ids_list[train_end:val_end]
test_ids = ids_list[val_end:]

# Create lists to store problematic IDs
problematic_images = []
problematic_texts = []

# Create lists to store features and IDs for valid instances
image_features_list = []
text_features_list = []
valid_id_list = []  # <-- This will hold ONLY the IDs that were successfully processed

for img_id in ids_list:
    try:
        # Process Image
        img_path = os.path.join(image_dir, f"{img_id}.jpg")
        image = Image.open(img_path).convert("RGB") # This will fail if the file is corrupted
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            image_feature = model.get_image_features(**inputs)

        # Process Text
        text_file_path = os.path.join(text_dir, f"{img_id}.txt")
        with open(text_file_path, 'r', encoding='utf-8') as f:
            text = f.read().strip()
        inputs = processor(text=text, return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
        with torch.no_grad():
            text_feature = model.get_text_features(**inputs)

        # If we reach here, both image and text were processed successfully
        image_features_list.append(image_feature.cpu().numpy())
        text_features_list.append(text_feature.cpu().numpy())
        valid_id_list.append(img_id) # <-- Add the ID to the VALID list

    except Exception as e:
        print(f"Skipping instance {img_id} due to error: {e}")
        continue  # Skip to the next instance

# After the loop, update your all_features arrays and id_list
all_image_features = np.vstack(image_features_list) # Shape: [N_valid, 512]
all_text_features = np.vstack(text_features_list) # Shape: [N_valid, 512]
all_ids_array = np.array(valid_id_list) # <-- Use valid_id_list here

# Update the valid_ids list to reflect only the instances that were successfully processed
valid_ids = valid_id_list

# 7. Create and save .pkl files for train, val, test
# Ensure the data/mvsa_mul directory exists
os.makedirs('data/mvsa_mul', exist_ok=True)

def save_dataset_pkl(ids, features_text, features_image, labels_dict, filename):
    # Create lists for the specific split
    split_text_features = []
    split_image_features = []
    split_labels = []
    split_ids = []

    # Create a set for faster lookup
    ids_set = set(ids)

    # Iterate through the global valid_id_list and corresponding features
    for i, img_id in enumerate(valid_id_list): # <-- Use valid_id_list here
        if img_id in ids_set:
            split_text_features.append(features_text[i])
            split_image_features.append(features_image[i])
            split_labels.append(labels_dict[img_id]['m_label']) # Use multimodal label
            split_ids.append(img_id)

    # Convert to numpy arrays
    split_text_features = np.array(split_text_features).astype(np.float32)
    split_image_features = np.array(split_image_features).astype(np.float32)
    split_labels = np.array(split_labels)
    split_ids = np.array(split_ids)

    # Create dictionary for pickle
    data_dict = {
        'text': split_text_features,
        'image': split_image_features,
        'label': split_labels,
        'id': split_ids
    }

    # Save to file
    with open(filename, 'wb') as f:
        pickle.dump(data_dict, f)
    print(f"Saved {filename} with {len(split_ids)} instances.")

# Save train, val, test sets
save_dataset_pkl(train_ids, all_text_features, all_image_features, labels_dict, 'data/mvsa_mul/train_1.pkl')
save_dataset_pkl(val_ids, all_text_features, all_image_features, labels_dict, 'data/mvsa_mul/val_1.pkl')
save_dataset_pkl(test_ids, all_text_features, all_image_features, labels_dict, 'data/mvsa_mul/test_1.pkl')

# 8. Create the Meta Set (for 'query' data_type)
# Manually select 128 instances from the training set for meta annotation.
# Since you don't have manual annotations, we'll use the existing unimodal labels from labelResultAll.txt.
# In a real scenario, you would manually re-annotate these 128 instances.

meta_ids = train_ids[:128] # Take first 128 from train set for simplicity

# Create meta set data
meta_text_features = []
meta_image_features = []
meta_t_labels = []
meta_v_labels = []
meta_m_labels = []
meta_ids_array = []

# We need to map the meta_ids back to their indices in valid_id_list
for img_id in meta_ids:
    try:
        idx = valid_id_list.index(img_id)
        meta_text_features.append(all_text_features[idx])
        meta_image_features.append(all_image_features[idx])
        meta_t_labels.append(labels_dict[img_id]['t_label'])
        meta_v_labels.append(labels_dict[img_id]['v_label'])
        meta_m_labels.append(labels_dict[img_id]['m_label'])
        meta_ids_array.append(img_id)
    except ValueError:
        print(f"Warning: Meta instance {img_id} was not found in valid_id_list. Skipping.")
        continue  # Skip if the meta instance was not successfully processed

# Convert to numpy arrays
meta_text_features = np.array(meta_text_features).astype(np.float32)
meta_image_features = np.array(meta_image_features).astype(np.float32)
meta_t_labels = np.array(meta_t_labels)
meta_v_labels = np.array(meta_v_labels)
meta_m_labels = np.array(meta_m_labels)
meta_ids_array = np.array(meta_ids_array)

# Create dictionary for pickle (for 'query' type)
meta_data_dict = {
    'text': meta_text_features,
    'image': meta_image_features,
    't_label': meta_t_labels,
    'v_label': meta_v_labels,
    'm_label': meta_m_labels, # Multimodal label
    'id': meta_ids_array
}

# Save to file
with open('data/mvsa_mul/query_1.pkl', 'wb') as f:
    pickle.dump(meta_data_dict, f)
print(f"Saved data/mvsa_mul/query_1.pkl with {len(meta_ids_array)} meta instances.") # Note: len(meta_ids_array) might be less than 128 if some were skipped

print("All .pkl files created successfully!")

# Add this at the end of the script, after "All .pkl files created successfully!"
print("\n" + "="*50)
print("Problematic Images:")
for img_id in problematic_images:
    print(f"  {img_id}")

print("\nProblematic Texts:")
for text_id in problematic_texts:
    print(f"  {text_id}")
print("="*50)