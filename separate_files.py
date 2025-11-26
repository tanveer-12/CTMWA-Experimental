import os
import shutil

# Define the source directory (where your raw data is)
source_dir = 'MVSA-mulitple/data'  # This is relative to your current directory (CTMWA-EXPERIMENTAL)

# Define the destination directories
image_dir = 'images'
text_dir = 'texts'

# Create the destination directories if they don't exist
os.makedirs(image_dir, exist_ok=True)
os.makedirs(text_dir, exist_ok=True)

# Get a list of all files in the source directory
all_files = os.listdir(source_dir)

# Iterate through each file
for filename in all_files:
    # Check if it's an image file
    if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff')):
        src_path = os.path.join(source_dir, filename)
        dst_path = os.path.join(image_dir, filename)
        shutil.move(src_path, dst_path)  # Move the file
        print(f"Moved image: {filename}")

    # Check if it's a text file
    elif filename.lower().endswith('.txt'):
        src_path = os.path.join(source_dir, filename)
        dst_path = os.path.join(text_dir, filename)
        shutil.move(src_path, dst_path)  # Move the file
        print(f"Moved text: {filename}")

print("File separation complete!")