import os
import shutil
import glob
from datetime import datetime

# Configuration
SOURCE_DIR = 'ImageSegmentation'
WORK_DIR = 'work_dir'

def organize_dataset():
    # 1. Check if Source exists
    if not os.path.exists(SOURCE_DIR):
        print(f"Error: Source directory '{SOURCE_DIR}' does not exist.")
        return

    # 2. Define run directory
    today_str = datetime.now().strftime('%Y-%m-%d')
    run_dir_name = f"run1_{today_str}"
    run_dir_path = os.path.join(WORK_DIR, run_dir_name)

    print(f"Processing data from '{SOURCE_DIR}' to '{run_dir_path}'...")

    # 3. Check if run directory exists. If yes, delete it (replace). Then create it.
    if os.path.exists(run_dir_path):
        print(f"  - Destination '{run_dir_path}' already exists. Replacing it...")
        shutil.rmtree(run_dir_path)
    
    os.makedirs(run_dir_path)
    print(f"  - Created directory '{run_dir_path}'")

    # 4. Copy .json metadata files
    json_files = glob.glob(os.path.join(SOURCE_DIR, '*.json'))
    for json_file in json_files:
        filename = os.path.basename(json_file)
        dest_path = os.path.join(run_dir_path, filename)
        shutil.copy2(json_file, dest_path)
        print(f"  - Copied metadata: {filename}")

    # 5. Iterate through case files
    case_folders = sorted(glob.glob(os.path.join(SOURCE_DIR, 'case*')))
    
    if not case_folders:
        print("  ! No case folders found in source directory.")

    for case_path in case_folders:
        case_name = os.path.basename(case_path)
        if not os.path.isdir(case_path):
            continue

        print(f"  Processing {case_name}...")
        
        # Create destination case folder structure
        dest_case_path = os.path.join(run_dir_path, case_name)
        os.makedirs(dest_case_path, exist_ok=True)
        
        frames_raw_path = os.path.join(dest_case_path, 'frames_raw')
        mask_multiclass_path = os.path.join(dest_case_path, 'mask_multiclass')
        supervisely_export_path = os.path.join(dest_case_path, 'supervisely_export')
        
        os.makedirs(frames_raw_path, exist_ok=True)
        os.makedirs(mask_multiclass_path, exist_ok=True)
        os.makedirs(supervisely_export_path, exist_ok=True)

        # Source paths
        src_img_path = os.path.join(case_path, 'img')
        src_mask_path = os.path.join(case_path, 'masks_machine')
        src_ann_path = os.path.join(case_path, 'ann')

        # Copy img -> frames_raw
        if os.path.exists(src_img_path):
            _copy_files(src_img_path, frames_raw_path)
        else:
             print(f"    ! Warning: 'img' folder not found in {case_name}")

        # Copy masks_machine -> mask_multiclass
        if os.path.exists(src_mask_path):
            _copy_files(src_mask_path, mask_multiclass_path)
        else:
            print(f"    ! Warning: 'masks_machine' folder not found in {case_name}")

        # Copy ann -> supervisely_export/ann
        dest_ann_path = os.path.join(supervisely_export_path, 'ann')
        if os.path.exists(src_ann_path):
            # copytree requires destination to NOT exist (unless dirs_exist_ok=True in 3.8+)
            # Since we wiped run_dir, it shouldn't exist, but just in case of weird retry logic:
            if os.path.exists(dest_ann_path):
                shutil.rmtree(dest_ann_path)
            shutil.copytree(src_ann_path, dest_ann_path)
            print(f"    - Copied 'ann' folder to {os.path.join('supervisely_export', 'ann')}")
        else:
            print(f"    ! Warning: 'ann' folder not found in {case_name}")

    print("Organization complete.")

def _copy_files(src_dir, dest_dir):
    files = os.listdir(src_dir)
    count = 0
    for f in files:
        src_f = os.path.join(src_dir, f)
        dest_f = os.path.join(dest_dir, f)
        if os.path.isfile(src_f):
            shutil.copy2(src_f, dest_f)
            count += 1
    print(f"    - Copied {count} files to {os.path.basename(dest_dir)}")

if __name__ == "__main__":
    organize_dataset()
