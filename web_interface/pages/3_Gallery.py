import streamlit as st
import os
import yaml
import glob
from PIL import Image

st.set_page_config(page_title="Gallery", page_icon="🖼️", layout="wide")

st.title("🖼️ Image Gallery")

def load_config():
    if os.path.exists("config.yaml"):
        with open("config.yaml", "r") as f:
            return yaml.safe_load(f)
    return {}

config = load_config()

# 1. Locate Work Root
work_root = config.get("work_root", "work_dir")
if not os.path.isabs(work_root):
    work_root = os.path.abspath(work_root)

if not os.path.exists(work_root):
    st.error(f"Work Root does not exist: `{work_root}`")
    st.stop()

# 2. Select Run
runs = sorted([d for d in os.listdir(work_root) if os.path.isdir(os.path.join(work_root, d)) and d.startswith("run")], reverse=True)
if not runs:
    st.warning(f"No runs found in `{work_root}`.")
    st.stop()

selected_run = st.sidebar.selectbox("Select Run", runs)
run_path = os.path.join(work_root, selected_run)

# 3. Source Selection
source_mode = st.sidebar.radio("View Mode", ["Case Data", "Evaluation Results"])

folder_path = None

if source_mode == "Case Data":
    # 3a. Select Case
    cases = sorted([d for d in os.listdir(run_path) if os.path.isdir(os.path.join(run_path, d)) and d.startswith("case")])
    if not cases:
        st.warning(f"No cases found in `{selected_run}`.")
        st.stop()

    selected_case = st.sidebar.selectbox("Select Case", cases)
    case_path = os.path.join(run_path, selected_case)

    # 3b. Select Folder (Category)
    subdirs = [d for d in os.listdir(case_path) if os.path.isdir(os.path.join(case_path, d))]
    # Filter/Sort?
    image_folders = sorted(subdirs)
    
    default_idx = 0
    if "frames_raw" in image_folders:
        default_idx = image_folders.index("frames_raw")
    elif image_folders:
        default_idx = 0
    else:
        st.warning(f"No subfolders found in {selected_case}")
        st.stop()

    selected_folder = st.sidebar.selectbox("Select Folder", image_folders, index=default_idx)
    folder_path = os.path.join(case_path, selected_folder)

else: # Evaluation Results
    # Look for work_dir/{run_id}/eval
    eval_root = os.path.join(run_path, "eval")
    if not os.path.isdir(eval_root):
        st.warning(f"No 'eval' folder found in `{selected_run}`.")
        st.stop()
        
    # Models often are subfolders here, e.g. eval/deeplabv3p/qual
    models = [d for d in os.listdir(eval_root) if os.path.isdir(os.path.join(eval_root, d))]
    
    if not models:
        st.warning("No model evaluation folders found.")
        st.stop()
        
    selected_model = st.sidebar.selectbox("Select Model", sorted(models))
    model_path = os.path.join(eval_root, selected_model)
    
    # Check for 'qual' subfolder which usually holds images
    qual_path = os.path.join(model_path, "qual")
    if os.path.isdir(qual_path):
        folder_path = qual_path
        st.caption(f"Showing qualitative results from `{selected_model}/qual`")
    else:
        # Fallback to model root
        folder_path = model_path
        st.caption(f"Showing results from `{selected_model}` root")

# 5. Load Images
image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
files = []
for ext in image_extensions:
    files.extend(glob.glob(os.path.join(folder_path, ext)))

files = sorted(files)

if not files or not folder_path:
    st.info(f"No images found in selected location.")
    # Maybe it's a metadata folder or something else? show file list?
    st.write("Files present:")
    all_files = os.listdir(folder_path)
    st.write(all_files)
else:
    st.write(f"Found **{len(files)}** images in `{os.path.basename(folder_path)}`")
    
    # Pagination
    page_size = st.sidebar.slider("Images per page", 5, 100, 20)
    total_pages = (len(files) - 1) // page_size + 1
    page = st.sidebar.number_input("Page", 1, total_pages, 1)
    
    start_idx = (page - 1) * page_size
    end_idx = start_idx + page_size
    
    current_batch = files[start_idx:end_idx]
    
    # Display Grid
    # We want to display the filename as caption
    cols = st.columns(4)
    for i, img_path in enumerate(current_batch):
        with cols[i % 4]:
            filename = os.path.basename(img_path)
            try:
                # Use PIL to resize thumb? st.image does it but sending large images is slow.
                # For local app it's fine.
                image = Image.open(img_path)
                st.image(image, caption=filename, use_container_width=True)
            except Exception as e:
                st.error(f"Error loading {filename}: {e}")

